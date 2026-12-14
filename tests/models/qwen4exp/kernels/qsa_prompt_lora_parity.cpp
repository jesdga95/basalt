// tests/models/qwen4exp/kernels/qsa_prompt_lora_parity.cpp - the QSA LoRA staging route against itself,
// one width at a time: the q/k/v products are computed in FP32, each LoRA delta lands after its projection,
// and the rows are narrowed once into the BF16 pointers the attention reads; the out projection gets the
// same treatment with its input widened from the attention's FP16 rows (qsa.cpp, both layouts).
//
// Every field here is stateless row-wise - a projection, a delta, one narrowing, nothing carried between
// rows - so the chunk and the one-row sequence must match BITWISE, not within bars. The fixture fills one
// row across the width so both modes see the same input. Checked: the aliased BF16 rows equal a direct
// narrowing of the same FP32 rows (the alias points at the staging and the narrow covers the right count),
// and the chunk equals the stepped sequence for the q/k/v products and for the out rows.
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

struct Loras {
    basalt::kernels::LoopLora q, k, v, o;
    float* tmp = nullptr;
};

void upload(const std::vector<float>& h, float* dst, const char* what) {
    check(cudaMemcpy(dst, h.data(), h.size() * sizeof(float), cudaMemcpyHostToDevice), what);
}

// the route's staging: LoRA into the FP32 rows, one narrowing, the BF16 view aliased to the same span
void stage_qkv(Loras& l, const float* mixed, float* q_st, float* k_st, float* v_st, uint16_t* q_alias, uint16_t* k_alias,
               uint16_t* v_alias, int64_t n, cudaStream_t s, const char* what) {
    std::string ke;
    if (!basalt::kernels::loop_lora_rows(l.q, mixed, (int) SHAPE.embd, q_st, (int) 2 * SHAPE.value(), (int) n, l.tmp, s, ke)) {
        std::fprintf(stderr, "%s q: %s\n", what, ke.c_str()); std::exit(1); }
    if (!basalt::kernels::loop_lora_rows(l.k, mixed, (int) SHAPE.embd, k_st, (int) KVD, (int) n, l.tmp, s, ke)) {
        std::fprintf(stderr, "%s k: %s\n", what, ke.c_str()); std::exit(1); }
    if (!basalt::kernels::loop_lora_rows(l.v, mixed, (int) SHAPE.embd, v_st, (int) KVD, (int) n, l.tmp, s, ke)) {
        std::fprintf(stderr, "%s v: %s\n", what, ke.c_str()); std::exit(1); }
    basalt::prefill::r_narrow(q_alias, n * 2 * SHAPE.value(), s);
    basalt::prefill::r_narrow(k_alias, n * KVD, s);
    basalt::prefill::r_narrow(v_alias, n * KVD, s);
    check(cudaGetLastError(), what);
}

// the out route: widen the attention's FP16 rows, delta into the FP32 rows, narrow once, copy the BF16 bits
void stage_o(Loras& l, const uint16_t* attn_h, float* attn_f32, float* bo_f32, uint16_t* bo, int64_t n, cudaStream_t s,
             const char* what) {
    for (int64_t i = 0; i < n * SHAPE.value(); ++i)
        attn_f32[i] = __half2float(*reinterpret_cast<const __half*>(attn_h + i));
    std::string ke;
    if (!basalt::kernels::loop_lora_rows(l.o, attn_f32, (int) SHAPE.value(), bo_f32, (int) SHAPE.value(), (int) n, l.tmp, s, ke)) {
        std::fprintf(stderr, "%s o: %s\n", what, ke.c_str()); std::exit(1); }
    basalt::prefill::r_narrow((uint16_t*) bo_f32, n * SHAPE.value(), s);
    check(cudaMemcpyAsync(bo, bo_f32, (size_t) n * SHAPE.value() * sizeof(uint16_t), cudaMemcpyDeviceToDevice, s), "copy bo");
    check(cudaGetLastError(), what);
}

// the aliased BF16 rows must equal a direct narrowing of the same FP32 rows
int64_t alias_bad(const uint16_t* alias_dev, const float* pre_dev, int64_t rows, int64_t cols, float* scratch,
                  cudaStream_t s) {
    check(cudaMemcpy(scratch, pre_dev, (size_t) rows * cols * sizeof(float), cudaMemcpyDeviceToDevice), "copy pre");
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
    uint16_t *attn_h = nullptr, *q_alias = nullptr, *k_alias = nullptr, *v_alias = nullptr, *bo = nullptr;
    check(cudaMalloc((void**) &mixed, (size_t) w_max * N * 4), "m mixed");
    check(cudaMalloc((void**) &q_st, (size_t) w_max * q_rows * 4), "m q staging");
    check(cudaMalloc((void**) &k_st, (size_t) w_max * k_rows * 4), "m k staging");
    check(cudaMalloc((void**) &v_st, (size_t) w_max * k_rows * 4), "m v staging");
    check(cudaMalloc((void**) &attn_f32, (size_t) w_max * ZV * 4), "m attn widened");
    check(cudaMalloc((void**) &bo_f32, (size_t) w_max * ZV * 4), "m bo staging");
    check(cudaMalloc((void**) &attn_h, (size_t) w_max * ZV * 2), "m attn fp16");
    check(cudaMalloc((void**) &q_alias, (size_t) w_max * q_rows * 2), "m q alias");
    check(cudaMalloc((void**) &k_alias, (size_t) w_max * k_rows * 2), "m k alias");
    check(cudaMalloc((void**) &v_alias, (size_t) w_max * k_rows * 2), "m v alias");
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
    for (int64_t w : widths) {
        std::vector<float> mixed_h((size_t) w * N), attn_f((size_t) w * ZV);
        fill_rows(mixed_h, w, N, 31u, -1.f, 1.f);
        fill_rows(attn_f, w, ZV, 43u, -2.f, 2.f);
        std::vector<uint16_t> attn_h_h((size_t) w * ZV);
        for (int64_t i = 0; i < w * ZV; ++i) attn_h_h[i] = __float2half_rn(attn_f[i]);
        check(cudaMemcpy(mixed, mixed_h.data(), mixed_h.size() * 4, cudaMemcpyHostToDevice), "up mixed");
        check(cudaMemcpy(attn_h, attn_h_h.data(), attn_h_h.size() * 2, cudaMemcpyHostToDevice), "up attn");

        // chunk: the whole width through the staging, the aliased rows read back
        stage_qkv(l, mixed, q_st, k_st, v_st, q_alias, k_alias, v_alias, w, s, "chunk_qkv");
        stage_o(l, attn_h, attn_f32, bo_f32, bo, w, s, "chunk_o");
        check(cudaStreamSynchronize(s), "sync chunk");
        std::vector<uint16_t> q_c((size_t) w * q_rows), k_c((size_t) w * k_rows), v_c((size_t) w * k_rows), o_c((size_t) w * ZV);
        check(cudaMemcpy(q_c.data(), q_alias, q_c.size() * 2, cudaMemcpyDeviceToHost), "back chunk q");
        check(cudaMemcpy(k_c.data(), k_alias, k_c.size() * 2, cudaMemcpyDeviceToHost), "back chunk k");
        check(cudaMemcpy(v_c.data(), v_alias, v_c.size() * 2, cudaMemcpyDeviceToHost), "back chunk v");
        check(cudaMemcpy(o_c.data(), bo, o_c.size() * 2, cudaMemcpyDeviceToHost), "back chunk o");

        // stepped: the same rows one at a time, the same staging pointers
        std::vector<uint16_t> q_s((size_t) w * q_rows), k_s((size_t) w * k_rows), v_s((size_t) w * k_rows), o_s((size_t) w * ZV);
        for (int64_t r = 0; r < w; ++r) {
            stage_qkv(l, mixed + r * N, q_st, k_st, v_st, q_alias, k_alias, v_alias, 1, s, "step_qkv");
            stage_o(l, attn_h + r * ZV, attn_f32, bo_f32, bo, 1, s, "step_o");
            check(cudaStreamSynchronize(s), "sync step");
            std::vector<uint16_t> qq((size_t) q_rows), kk((size_t) k_rows), vv((size_t) k_rows), oo((size_t) ZV);
            check(cudaMemcpy(qq.data(), q_alias, qq.size() * 2, cudaMemcpyDeviceToHost), "back step q");
            check(cudaMemcpy(kk.data(), k_alias, kk.size() * 2, cudaMemcpyDeviceToHost), "back step k");
            check(cudaMemcpy(vv.data(), v_alias, vv.size() * 2, cudaMemcpyDeviceToHost), "back step v");
            check(cudaMemcpy(oo.data(), bo, oo.size() * 2, cudaMemcpyDeviceToHost), "back step o");
            for (int64_t i = 0; i < q_rows; ++i) if (qq[i] != q_c[(size_t) r * q_rows + i]) ++fails;
            for (int64_t i = 0; i < k_rows; ++i) { if (kk[i] != k_c[(size_t) r * k_rows + i]) ++fails; if (vv[i] != v_c[(size_t) r * k_rows + i]) ++fails; }
            for (int64_t i = 0; i < ZV; ++i) if (oo[i] != o_c[(size_t) r * ZV + i]) ++fails;
        }
        checks += 4;

        // the aliased rows equal a direct narrowing of the same FP32 rows (chunk)
        check(cudaMemcpy(pre_q, q_st, (size_t) w * q_rows * 4, cudaMemcpyDeviceToHost), "copy pre q");
        check(cudaMemcpy(pre_k, k_st, (size_t) w * k_rows * 4, cudaMemcpyDeviceToHost), "copy pre k");
        check(cudaMemcpy(pre_v, v_st, (size_t) w * k_rows * 4, cudaMemcpyDeviceToHost), "copy pre v");
        check(cudaMemcpy(pre_o, bo_f32, (size_t) w * ZV * 4, cudaMemcpyDeviceToHost), "copy pre o");
        const int64_t bad_q = alias_bad(q_alias, pre_q, w, q_rows, scratch, s);
        const int64_t bad_k = alias_bad(k_alias, pre_k, w, k_rows, scratch, s);
        const int64_t bad_v = alias_bad(v_alias, pre_v, w, k_rows, scratch, s);
        const int64_t bad_o = alias_bad(bo, pre_o, w, ZV, scratch, s);
        checks += 4;
        std::printf("  w=%lld chunk_vs_stepped bad=%lld  alias_bad q=%lld k=%lld v=%lld o=%lld %s\n", (long long) w,
                    (long long) fails, (long long) bad_q, (long long) bad_k, (long long) bad_v, (long long) bad_o,
                    (bad_q || bad_k || bad_v || bad_o) ? "FAIL" : "");
        std::fflush(stdout);
        if (bad_q || bad_k || bad_v || bad_o) fails += 1;
    }
    check(cudaStreamDestroy(s), "destroy stream");
    std::printf("CHECKS %lld FAILED %lld\n", (long long) checks, (long long) fails);
    std::printf("%s\n", fails ? "FAILED" : "PASS");
    return fails ? 1 : 0;
}