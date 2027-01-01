// tests/models/qwen4exp/kernels/qsa_prompt_lora_parity.cpp - the QSA LoRA staging route against itself,
// one width at a time: the q/k/v products are computed in FP32, each LoRA delta lands after its projection,
// and the rows are narrowed once into the BF16 pointers the attention reads; the out projection gets the
// same treatment with its input widened from the attention's FP16 rows (qsa.cpp, both layouts).
//
// Every field here is stateless row-wise - a projection, a delta, one narrowing, nothing carried between
// rows - so the chunk and the one-row sequence must match BITWISE, not within bars. The fixture fills one
// input row across the width so both modes see the same delta, and it uploads a base with a distinct row
// before each shape: qsa.cpp adds the delta onto the projection rows, so the base is part of the contract,
// and a batched write that mixed base rows would show up. Every row of the width is compared, not one.
// Checked: the aliased BF16 rows equal a direct narrowing of the same FP32 rows for BOTH shapes (the alias
// points at the staging and the narrow covers the right count), and the chunk equals the stepped sequence
// for the q/k/v products and for the out rows.
//
// Synthetic weights, no pack, no engine. Exit 77 without a GPU.
#include "basalt/model/loop/kernels.hpp"
#include "basalt/models/qwen4exp/prefill/kernels.hpp"   // r_narrow
#include "basalt/models/qwen4exp/shape.hpp"
#include <cuda_fp16.h>
#include <cuda_runtime.h>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <string>
#include <vector>

namespace {
constexpr int RANK = 128;
constexpr int64_t KVD = 512;   // the qsa.cpp staging dim for K and V (T * 512)
const basalt::models::qwen4exp::Shape& SHAPE = basalt::models::qwen4exp::kA3b;

void check(cudaError_t e, const char* what) {
    if (e == cudaSuccess) return;
    std::fprintf(stderr, "%s: %s\n", what, cudaGetErrorString(e));
    std::fflush(stderr);
    std::exit(1);
}

void fill(std::vector<float>& v, uint64_t seed, float lo, float hi) {
    uint64_t s = seed * 2654435761u + 1024u;
    for (float& x : v) {
        s ^= s << 13; s ^= s >> 7; s ^= s << 17;
        x = lo + (hi - lo) * ((s >> 11) & 0xFFFFu) / 65536.0f;
    }
}

// one row across the width: the sweep compares the same input in both modes
void fill_rows(std::vector<float>& v, int64_t rows, int64_t cols, uint64_t seed, float lo, float hi) {
    std::vector<float> one((size_t) cols);
    fill(one, seed, lo, hi);
    for (int64_t r = 0; r < rows; ++r) std::memcpy(&v[(size_t) r * cols], one.data(), one.size() * sizeof(float));
}

// each row its own values, so a batched write that mixed base rows cannot hide behind identical rows
void fill_rows_distinct(std::vector<float>& v, int64_t rows, int64_t cols, uint64_t seed) {
    std::vector<float> one((size_t) cols);
    for (int64_t r = 0; r < rows; ++r) {
        fill(one, seed + (uint64_t) r * 17u, -1.f, 1.f);
        std::memcpy(&v[(size_t) r * cols], one.data(), one.size() * sizeof(float));
    }
}

// the base the delta lands on, uploaded before both shapes: qsa.cpp adds the delta onto the projection
// rows, so a delta written into an untouched staging buffer is not the case the engine runs. One host
// scratch serves all four fields and both shapes: no device buffer is added and no memset is needed.
// The upload goes on the compute stream and is waited for there: a copy the host alone has waited for
// is not ordered against kernels queued on a non-blocking stream, and this buffer is refilled for the
// next field straight away, so the wait is what keeps the refill from overtaking the copy.
void stage_base(float* dst, std::vector<float>& host, int64_t rows, int64_t cols, uint64_t seed, cudaStream_t s,
                const char* what) {
    host.resize((size_t) rows * cols);
    fill_rows_distinct(host, rows, cols, seed);
    check(cudaMemcpyAsync(dst, host.data(), host.size() * 4, cudaMemcpyHostToDevice, s), what);
    check(cudaStreamSynchronize(s), what);
}

struct Loras {
    basalt::kernels::LoopLora q, k, v, o;
    float* tmp = nullptr;
};

// the deltas only: the FP32 staging rows are written, nothing is narrowed yet
void lora_qkv(Loras& l, const float* mixed, float* q_st, float* k_st, float* v_st, int64_t n, cudaStream_t s,
              const char* what) {
    std::string ke;
    if (!basalt::kernels::loop_lora_rows(l.q, mixed, (int) SHAPE.embd, q_st, (int) 2 * SHAPE.value(), (int) n, l.tmp, s, ke)) {
        std::fprintf(stderr, "%s q: %s\n", what, ke.c_str()); std::exit(1); }
    if (!basalt::kernels::loop_lora_rows(l.k, mixed, (int) SHAPE.embd, k_st, (int) KVD, (int) n, l.tmp, s, ke)) {
        std::fprintf(stderr, "%s k: %s\n", what, ke.c_str()); std::exit(1); }
    if (!basalt::kernels::loop_lora_rows(l.v, mixed, (int) SHAPE.embd, v_st, (int) KVD, (int) n, l.tmp, s, ke)) {
        std::fprintf(stderr, "%s v: %s\n", what, ke.c_str()); std::exit(1); }
    check(cudaGetLastError(), what);
}

// one narrowing of the three products, from FP32 to the BF16 view the attention reads
void narrow_qkv(float* q_st, float* k_st, float* v_st, int64_t n, cudaStream_t s, const char* what) {
    basalt::prefill::r_narrow((uint16_t*) q_st, n * 2 * SHAPE.value(), s);
    basalt::prefill::r_narrow((uint16_t*) k_st, n * KVD, s);
    basalt::prefill::r_narrow((uint16_t*) v_st, n * KVD, s);
    check(cudaGetLastError(), what);
}

// the out route: widen the attention rows H2D, delta into the FP32 rows; the caller narrows and copies
void lora_o(Loras& l, const float* attn_f32_host, float* attn_f32, float* bo_f32, int64_t n, cudaStream_t s,
            const char* what) {
    check(cudaMemcpyAsync(attn_f32, attn_f32_host, (size_t) n * SHAPE.value() * sizeof(float), cudaMemcpyHostToDevice, s), "up widened");
    std::string ke;
    if (!basalt::kernels::loop_lora_rows(l.o, attn_f32, (int) SHAPE.value(), bo_f32, (int) SHAPE.value(), (int) n, l.tmp, s, ke)) {
        std::fprintf(stderr, "%s o: %s\n", what, ke.c_str()); std::exit(1); }
    check(cudaGetLastError(), what);
}

// the aliased BF16 rows must equal a direct narrowing of the same FP32 rows (both on the device)
int64_t alias_bad(const uint16_t* alias_dev, const float* pre_dev, int64_t rows, int64_t cols, float* scratch,
                  cudaStream_t s) {
    check(cudaMemcpyAsync(scratch, pre_dev, (size_t) rows * cols * sizeof(float), cudaMemcpyDeviceToDevice, s), "copy pre");
    basalt::prefill::r_narrow((uint16_t*) scratch, rows * cols, s);
    check(cudaStreamSynchronize(s), "sync narrow");
    std::vector<uint16_t> narrow((size_t) rows * cols), alias((size_t) rows * cols);
    check(cudaMemcpy(narrow.data(), scratch, narrow.size() * 2, cudaMemcpyDeviceToHost), "back narrow");
    check(cudaMemcpy(alias.data(), alias_dev, alias.size() * 2, cudaMemcpyDeviceToHost), "back alias");
    int64_t bad = 0;
    for (size_t i = 0; i < narrow.size(); ++i) if (narrow[i] != alias[i]) ++bad;
    return bad;
}
}  // namespace

int main(int argc, char** argv) {
    std::setvbuf(stdout, nullptr, _IONBF, 0);
    const bool selftest = argc > 1 && std::strcmp(argv[1], "--selftest") == 0;
    cudaDeviceProp prop;
    if (cudaGetDeviceProperties(&prop, 0) != cudaSuccess) { std::printf("NO GPU: exit 77\n"); return 77; }
    const int64_t N = SHAPE.embd, ZV = SHAPE.value();
    std::printf("qsa_prompt_lora_parity shape kA3b  N=%lld ZV=%lld KV=%lld  gpu=%s\n", (long long) N, (long long) ZV,
                (long long) KVD, prop.name);
    const int64_t w_max = selftest ? 2 : 257;
    const int64_t q_rows = 2 * ZV, k_rows = KVD;
    float *mixed = nullptr, *q_st = nullptr, *k_st = nullptr, *v_st = nullptr, *attn_f32 = nullptr, *bo_f32 = nullptr,
          *pre_q = nullptr, *pre_k = nullptr, *pre_v = nullptr, *pre_o = nullptr, *scratch = nullptr;
    uint16_t *attn_h = nullptr, *bo = nullptr;
    check(cudaMalloc((void**) &mixed, (size_t) w_max * N * 4), "m mixed");
    check(cudaMalloc((void**) &q_st, (size_t) w_max * q_rows * 4), "m q staging");
    check(cudaMalloc((void**) &k_st, (size_t) w_max * k_rows * 4), "m k staging");
    check(cudaMalloc((void**) &v_st, (size_t) w_max * k_rows * 4), "m v staging");
    check(cudaMalloc((void**) &attn_f32, (size_t) w_max * ZV * 4), "m attn widened");
    check(cudaMalloc((void**) &bo_f32, (size_t) w_max * ZV * 4), "m bo staging");
    check(cudaMalloc((void**) &attn_h, (size_t) w_max * ZV * 2), "m attn fp16");
    check(cudaMalloc((void**) &bo, (size_t) w_max * ZV * 2), "m bo");
    check(cudaMalloc((void**) &pre_q, (size_t) w_max * q_rows * 4), "m pre q");
    check(cudaMalloc((void**) &pre_k, (size_t) w_max * k_rows * 4), "m pre k");
    check(cudaMalloc((void**) &pre_v, (size_t) w_max * k_rows * 4), "m pre v");
    check(cudaMalloc((void**) &pre_o, (size_t) w_max * ZV * 4), "m pre o");
    check(cudaMalloc((void**) &scratch, (size_t) w_max * (q_rows > k_rows ? q_rows : k_rows) * 4), "m scratch");
    Loras l;
    check(cudaMalloc((void**) &l.tmp, (size_t) w_max * RANK * 4), "m tmp");
    const int64_t in_of[4] = {N, N, N, ZV}, out_of[4] = {2 * ZV, KVD, KVD, ZV};
    basalt::kernels::LoopLora* loras[4] = {&l.q, &l.k, &l.v, &l.o};
    for (int i = 0; i < 4; ++i) {
        std::vector<float> a((size_t) RANK * in_of[i], 0.f), b((size_t) out_of[i] * RANK, 0.f);
        fill(a, 71u + 7u * i, -0.02f, 0.02f);
        fill(b, 97u + 7u * i, -0.02f, 0.02f);
        float* pa = nullptr; float* pb = nullptr;
        check(cudaMalloc((void**) &pa, a.size() * 4), "m lora a");
        check(cudaMalloc((void**) &pb, b.size() * 4), "m lora b");
        check(cudaMemcpy(pa, a.data(), a.size() * 4, cudaMemcpyHostToDevice), "up lora a");
        check(cudaMemcpy(pb, b.data(), b.size() * 4, cudaMemcpyHostToDevice), "up lora b");
        loras[i]->a = pa; loras[i]->b = pb;
        loras[i]->in = (int) in_of[i]; loras[i]->out = (int) out_of[i]; loras[i]->rank = RANK;
    }
    std::printf("  CHK loras uploaded (rank %d, four targets)\n", RANK);
    cudaStream_t s = nullptr;
    check(cudaStreamCreateWithFlags(&s, cudaStreamNonBlocking), "stream");

    int64_t checks = 0, fails = 0;
    const std::vector<int64_t> widths = selftest ? std::vector<int64_t>{2} : std::vector<int64_t>{2, 7, 256, 257};
    std::vector<float> base_h;
    base_h.reserve((size_t) w_max * q_rows);   // the widest base row count: one scratch for all four fields
    for (int64_t w : widths) {
        std::vector<float> mixed_h((size_t) w * N), attn_f((size_t) w * ZV);
        fill_rows(mixed_h, w, N, 31u, -1.f, 1.f);
        fill_rows(attn_f, w, ZV, 43u, -2.f, 2.f);
        std::vector<uint16_t> attn_h_h((size_t) w * ZV);
        for (int64_t i = 0; i < w * ZV; ++i) attn_h_h[i] = __float2half_rn(attn_f[i]);
        check(cudaMemcpyAsync(mixed, mixed_h.data(), mixed_h.size() * 4, cudaMemcpyHostToDevice, s), "up mixed");
        check(cudaMemcpyAsync(attn_h, attn_h_h.data(), attn_h_h.size() * 2, cudaMemcpyHostToDevice, s), "up attn");
        // the base under both shapes, the same rows: uploaded before the chunk and again before the
        // stepped sequence, so neither mode computes on the other mode's result
        stage_base(q_st, base_h, w, q_rows, 131u, s, "up base q");
        stage_base(k_st, base_h, w, k_rows, 137u, s, "up base k");
        stage_base(v_st, base_h, w, k_rows, 149u, s, "up base v");
        stage_base(bo_f32, base_h, w, ZV, 151u, s, "up base o");
        // chunk: deltas into FP32, snapshots, one narrowing, the BF16 rows read back
        lora_qkv(l, mixed, q_st, k_st, v_st, w, s, "chunk_qkv");
    check(cudaStreamSynchronize(s), "sync");
        check(cudaMemcpyAsync(pre_q, q_st, (size_t) w * q_rows * 4, cudaMemcpyDeviceToDevice, s), "snap pre q");
        check(cudaMemcpyAsync(pre_k, k_st, (size_t) w * k_rows * 4, cudaMemcpyDeviceToDevice, s), "snap pre k");
        check(cudaMemcpyAsync(pre_v, v_st, (size_t) w * k_rows * 4, cudaMemcpyDeviceToDevice, s), "snap pre v");
        narrow_qkv(q_st, k_st, v_st, w, s, "chunk_narrow_qkv");
    check(cudaStreamSynchronize(s), "sync");
        std::vector<uint16_t> q_c((size_t) w * q_rows), k_c((size_t) w * k_rows), v_c((size_t) w * k_rows);
        check(cudaMemcpy(q_c.data(), q_st, q_c.size() * 2, cudaMemcpyDeviceToHost), "back chunk q");
        check(cudaMemcpy(k_c.data(), k_st, k_c.size() * 2, cudaMemcpyDeviceToHost), "back chunk k");
        check(cudaMemcpy(v_c.data(), v_st, v_c.size() * 2, cudaMemcpyDeviceToHost), "back chunk v");
        lora_o(l, attn_f.data(), attn_f32, bo_f32, w, s, "chunk_o");
    check(cudaStreamSynchronize(s), "sync");
        check(cudaMemcpyAsync(pre_o, bo_f32, (size_t) w * ZV * 4, cudaMemcpyDeviceToDevice, s), "snap pre o");
        basalt::prefill::r_narrow((uint16_t*) bo_f32, w * ZV, s);
        check(cudaMemcpyAsync(bo, bo_f32, (size_t) w * ZV * 2, cudaMemcpyDeviceToDevice, s), "chunk bo copy");
        check(cudaStreamSynchronize(s), "sync chunk");
        std::vector<uint16_t> o_c((size_t) w * ZV);
        check(cudaMemcpy(o_c.data(), bo, o_c.size() * 2, cudaMemcpyDeviceToHost), "back chunk o");
        const int64_t bad_q = alias_bad((const uint16_t*) q_st, pre_q, w, q_rows, scratch, s);
        const int64_t bad_k = alias_bad((const uint16_t*) k_st, pre_k, w, k_rows, scratch, s);
        const int64_t bad_v = alias_bad((const uint16_t*) v_st, pre_v, w, k_rows, scratch, s);
        const int64_t bad_o = alias_bad(bo, pre_o, w, ZV, scratch, s);
        checks += 4;   // the chunk shape's four aliasing checks
        // stepped: the same rows, one at a time, each row into its own staging slot, the base restored
        stage_base(q_st, base_h, w, q_rows, 131u, s, "up base q step");
        stage_base(k_st, base_h, w, k_rows, 137u, s, "up base k step");
        stage_base(v_st, base_h, w, k_rows, 149u, s, "up base v step");
        stage_base(bo_f32, base_h, w, ZV, 151u, s, "up base o step");
        check(cudaMemcpyAsync(attn_f32, attn_f.data(), (size_t) w * ZV * 4, cudaMemcpyHostToDevice, s), "up widened step");
        std::vector<uint16_t> q_s((size_t) w * q_rows), k_s((size_t) w * k_rows), v_s((size_t) w * k_rows), o_s((size_t) w * ZV);
        for (int64_t r = 0; r < w; ++r) {   // one row per launch, each into its own slot; the stream orders
                                            // them the way the engine orders its decode windows
            lora_qkv(l, mixed + r * N, q_st + r * q_rows, k_st + r * k_rows, v_st + r * k_rows, 1, s, "step_qkv");
            std::string ke;
            if (!basalt::kernels::loop_lora_rows(l.o, attn_f32 + r * ZV, (int) ZV, bo_f32 + r * ZV, (int) ZV, 1, l.tmp, s, ke)) {
                std::fprintf(stderr, "step o row %lld: %s\n", (long long) r, ke.c_str()); std::exit(1); }
        }
        check(cudaStreamSynchronize(s), "sync step rows");
        // the same staging gate as the chunk, run once over the whole width: snapshot, narrow, read back.
        // Narrowing the whole array in place compacts the BF16 rows to the front, so the aliasing check
        // below sees the same contiguous layout it sees for the chunk.
        check(cudaMemcpyAsync(pre_q, q_st, (size_t) w * q_rows * 4, cudaMemcpyDeviceToDevice, s), "snap pre q step");
        check(cudaMemcpyAsync(pre_k, k_st, (size_t) w * k_rows * 4, cudaMemcpyDeviceToDevice, s), "snap pre k step");
        check(cudaMemcpyAsync(pre_v, v_st, (size_t) w * k_rows * 4, cudaMemcpyDeviceToDevice, s), "snap pre v step");
        narrow_qkv(q_st, k_st, v_st, w, s, "step_narrow_qkv");
        check(cudaStreamSynchronize(s), "sync step narrow");
        check(cudaMemcpy(q_s.data(), q_st, q_s.size() * 2, cudaMemcpyDeviceToHost), "back step q");
        check(cudaMemcpy(k_s.data(), k_st, k_s.size() * 2, cudaMemcpyDeviceToHost), "back step k");
        check(cudaMemcpy(v_s.data(), v_st, v_s.size() * 2, cudaMemcpyDeviceToHost), "back step v");
        check(cudaMemcpyAsync(pre_o, bo_f32, (size_t) w * ZV * 4, cudaMemcpyDeviceToDevice, s), "snap pre o step");
        basalt::prefill::r_narrow((uint16_t*) bo_f32, w * ZV, s);
        check(cudaMemcpyAsync(bo, bo_f32, (size_t) w * ZV * 2, cudaMemcpyDeviceToDevice, s), "step bo copy");
        check(cudaStreamSynchronize(s), "sync step");
        check(cudaMemcpy(o_s.data(), bo, o_s.size() * 2, cudaMemcpyDeviceToHost), "back step o");
        // the single-row shape gets the same staging gate as the chunk: its own slots and its own narrow
        const int64_t sq_q = alias_bad((const uint16_t*) q_st, pre_q, w, q_rows, scratch, s);
        const int64_t sq_k = alias_bad((const uint16_t*) k_st, pre_k, w, k_rows, scratch, s);
        const int64_t sq_v = alias_bad((const uint16_t*) v_st, pre_v, w, k_rows, scratch, s);
        const int64_t sq_o = alias_bad(bo, pre_o, w, ZV, scratch, s);
        checks += 4;
        int64_t bq = 0, bk = 0, bv = 0, bo_ = 0;
        for (int64_t i = 0; i < w * q_rows; ++i) if (q_c[i] != q_s[i]) ++bq;
        for (int64_t i = 0; i < w * k_rows; ++i) { if (k_c[i] != k_s[i]) ++bk; if (v_c[i] != v_s[i]) ++bv; }
        for (int64_t i = 0; i < w * ZV; ++i) if (o_c[i] != o_s[i]) ++bo_;
        // the base and the staging are part of the case now, so an unequal row is a defect and not a
        // report-only signal: n=w and n=1 must land the same BF16 rows on the same base
        checks += 4;
        std::printf("  w=%lld chunk_vs_stepped q=%lld k=%lld v=%lld o=%lld total=%lld  alias_chunk q=%lld k=%lld v=%lld o=%lld"
                    " alias_step q=%lld k=%lld v=%lld o=%lld %s\n",
                    (long long) w, (long long) bq, (long long) bk, (long long) bv, (long long) bo_, (long long) (bq + bk + bv + bo_),
                    (long long) bad_q, (long long) bad_k, (long long) bad_v, (long long) bad_o,
                    (long long) sq_q, (long long) sq_k, (long long) sq_v, (long long) sq_o,
                    (bad_q || bad_k || bad_v || bad_o || sq_q || sq_k || sq_v || sq_o) ? "FAIL"
                    : (bq || bk || bv || bo_ ? "MISMATCH" : ""));
        std::fflush(stdout);
        if (bad_q || bad_k || bad_v || bad_o || sq_q || sq_k || sq_v || sq_o) fails += 1;
        if (bq || bk || bv || bo_) fails += 1;
    }
    check(cudaStreamDestroy(s), "destroy stream");
    std::printf("CHECKS %lld FAILED %lld\n", (long long) checks, (long long) fails);
    std::printf("%s\n", fails ? "FAILED" : "PASS");
    return fails ? 1 : 0;
}
