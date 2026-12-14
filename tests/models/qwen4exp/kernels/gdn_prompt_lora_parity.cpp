// tests/models/qwen4exp/kernels/gdn_prompt_lora_parity.cpp - the prompt's GDN LoRA route, one width at a time.
//
// The route (src/models/qwen4exp/prefill/gdn.cpp) keeps the qkv and z products, the norm's output and the out
// projection's rows in FP32, adds each LoRA after its projection, and narrows back to BF16 once at the end.
// This pins what every parity test in this directory pins: a token's bits do not depend on the chunk's width.
// Every row of a width-w sweep holds the SAME token, so rows 1..w-1 must reproduce row 0 bit for bit - of the
// recurrence's three outputs (the rows before its norm, the FP16 rows the out projection quantizes, the FP32
// rows the out LoRA reads), of the int8 plane those FP16 rows round into, of the deltas the LoRAs add, and of
// the narrowing.  Synthetic weights, no pack, no engine: the route's launch sequence and nothing else.
#include "basalt/kernels/gdn_prompt.hpp"
#include "basalt/kernels/gdn_window.hpp"
#include "basalt/model/loop/kernels.hpp"
#include "basalt/models/qwen4exp/prefill/kernels.hpp"   // r_narrow
#include "basalt/prefill/i8_gemm.hpp"
#include "basalt/models/qwen4exp/shape.hpp"
#include <cuda_runtime.h>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <string>
#include <vector>

namespace {
constexpr int SS = 128, HK = 16, TAPS = 4;   // the GDN geometry these kernels take (kernels/gdn_prompt.hpp)
constexpr float EPS = 1e-6f;
const basalt::models::qwen4exp::Shape& SHAPE = basalt::models::qwen4exp::kA3b;   // the looped adapter's shape

void check(cudaError_t e, const char* what) {
    if (e == cudaSuccess) return;
    std::fprintf(stderr, "%s: %s\n", what, cudaGetErrorString(e));
    std::fflush(stderr);
    std::exit(1);
}

// a deterministic fixture, so two runs of one width agree whatever the card held before
void fill(std::vector<float>& v, uint64_t seed, float lo, float hi) {
    uint64_t s = seed * 2654435761u + 1024u;
    for (float& x : v) {
        s ^= s << 13; s ^= s >> 7; s ^= s << 17;
        x = lo + (hi - lo) * ((s >> 11) & 0xFFFFu) / 65536.0f;
    }
}
// one token's row copied to w rows: the sweep's point is that the other rows reproduce it
std::vector<float> rows(const std::vector<float>& one, int64_t w) {
    std::vector<float> many((size_t) w * one.size());
    for (int64_t r = 0; r < w; ++r)
        std::memcpy(&many[(size_t) r * one.size()], one.data(), one.size() * sizeof(float));
    return many;
}

int64_t fails = 0, checks = 0;
template <class T>
void whole_rows(const char* field, int64_t w, const std::vector<T>& wide, const std::vector<T>& ref, int64_t row) {
    ++checks;
    const int64_t n = (int64_t) wide.size() / row;
    int64_t hit = 0;
    for (int64_t r = 1; r < n; ++r)
        if (std::memcmp(&wide[(size_t) r * row], &ref[0], (size_t) row * sizeof(T)) != 0) { ++hit; break; }
    std::printf("  %s w=%lld rows=%lld bad_rows=%lld\n", field, (long long) w, (long long) (n - 1), (long long) hit);
    std::fflush(stdout);
    if (hit) ++fails;
}

struct Out {   // everything one width wrote, back on the host
    std::vector<float> qkv, z, yn, scales;
    std::vector<uint16_t> y, y16, narrow;
    std::vector<int8_t> codes;
};
struct Ctx {   // the route's buffers, sized for the widest sweep
    int64_t w_max = 0;
    float *qkv = nullptr, *z = nullptr, *mixed = nullptr, *gate = nullptr, *beta = nullptr, *gamma = nullptr,
          *conv_w = nullptr, *state = nullptr, *hist = nullptr, *yn = nullptr, *bo = nullptr, *tmp = nullptr;
    uint16_t *y = nullptr, *y16 = nullptr;
    uint8_t* plane = nullptr;   // the codes, then the scales inside it (prefill/i8_gemm.hpp)
    void* work = nullptr;
    basalt::kernels::LoopLora lora[3];
};

// one width, in the route's order; the state and the history are re-uploaded so every width starts alike
void run(int64_t w, Ctx& c, const std::vector<std::vector<float>>& one, cudaStream_t s, Out& out) {
    const int HV = SHAPE.gdn_v, C = SHAPE.conv(), ZV = SHAPE.value(), N = SHAPE.embd;
    const int64_t K = (int64_t) HV * SS;
    auto up = [&](const std::vector<float>& h, float* dst, const char* what) {
        check(cudaMemcpy(dst, h.data(), h.size() * sizeof(float), cudaMemcpyHostToDevice), what); };
    up(one[0], c.state, "up state"); up(one[1], c.hist, "up hist");
    up(one[2], c.gamma, "up gamma"); up(one[3], c.conv_w, "up conv_w");
    up(rows(one[4], w), c.gate, "up gate"); up(rows(one[5], w), c.beta, "up beta");
    up(rows(one[6], w), c.mixed, "up mixed");
    up(rows(one[7], w), c.qkv, "up qkv"); up(rows(one[8], w), c.z, "up z");
    up(rows(one[9], w), c.bo, "up bo");
    std::printf("  CHK w=%lld uploaded\n", (long long) w); std::fflush(stdout);
    std::string ke;
    if (!basalt::kernels::loop_lora_rows(c.lora[0], c.mixed, N, c.qkv, C, w, c.tmp, s, ke)) {
        std::fprintf(stderr, "lora qkv w=%lld: %s\n", (long long) w, ke.c_str()); std::exit(1); }
    std::printf("  CHK w=%lld lora qkv\n", (long long) w); std::fflush(stdout);
    if (!basalt::kernels::loop_lora_rows(c.lora[1], c.mixed, N, c.z, ZV, w, c.tmp, s, ke)) {
        std::fprintf(stderr, "lora z w=%lld: %s\n", (long long) w, ke.c_str()); std::exit(1); }
    std::printf("  CHK w=%lld lora z\n", (long long) w); std::fflush(stdout);
    // the FP32 recurrence: its closing norm writes the FP16 rows the projection quantizes and the FP32 rows
    // the out LoRA reads; the kernel's plane branch writes one of them instead of both, so the plane comes next
    basalt::kernels::gdn_recurrence(c.state, c.hist, c.qkv, c.conv_w, c.gate, c.beta, c.z, c.gamma, EPS, c.work,
                                    c.y, c.y16, w, s, basalt::kernels::GdnGate::Silu, c.yn, nullptr, nullptr, HV,
                                    nullptr, nullptr);
    check(cudaGetLastError(), "gdn_recurrence");
    std::printf("  CHK w=%lld recurrence\n", (long long) w); std::fflush(stdout);
    basalt::prefill::i8::quantize(c.y16, basalt::prefill::i8::In::F16, w, K, K, c.plane, s);
    check(cudaGetLastError(), "i8::quantize");
    std::printf("  CHK w=%lld plane\n", (long long) w); std::fflush(stdout);
    if (!basalt::kernels::loop_lora_rows(c.lora[2], c.yn, ZV, c.bo, N, w, c.tmp, s, ke)) {
        std::fprintf(stderr, "lora out w=%lld: %s\n", (long long) w, ke.c_str()); std::exit(1); }
    std::printf("  CHK w=%lld lora out\n", (long long) w); std::fflush(stdout);
    basalt::prefill::r_narrow((uint16_t*) c.bo, w * N, s);   // the FP32 span back to BF16, once
    check(cudaGetLastError(), "r_narrow");
    check(cudaStreamSynchronize(s), "sync");
    std::printf("  CHK w=%lld narrow\n", (long long) w); std::fflush(stdout);
    out.qkv.assign((size_t) w * C, 0.f); out.z.assign((size_t) w * ZV, 0.f); out.yn.assign((size_t) w * ZV, 0.f);
    out.y.assign((size_t) w * ZV, 0); out.y16.assign((size_t) w * ZV, 0); out.narrow.assign((size_t) w * N, 0);
    out.codes.assign((size_t) w * K, 0); out.scales.assign((size_t) w, 0.f);
    check(cudaMemcpy(out.qkv.data(), c.qkv, out.qkv.size() * 4, cudaMemcpyDeviceToHost), "back qkv");
    check(cudaMemcpy(out.z.data(), c.z, out.z.size() * 4, cudaMemcpyDeviceToHost), "back z");
    check(cudaMemcpy(out.yn.data(), c.yn, out.yn.size() * 4, cudaMemcpyDeviceToHost), "back yn");
    check(cudaMemcpy(out.y.data(), c.y, out.y.size() * 2, cudaMemcpyDeviceToHost), "back y");
    check(cudaMemcpy(out.y16.data(), c.y16, out.y16.size() * 2, cudaMemcpyDeviceToHost), "back y16");
    check(cudaMemcpy(out.narrow.data(), c.bo, out.narrow.size() * 2, cudaMemcpyDeviceToHost), "back narrow");
    check(cudaMemcpy(out.codes.data(), c.plane, out.codes.size(), cudaMemcpyDeviceToHost), "back codes");
    check(cudaMemcpy(out.scales.data(), basalt::prefill::i8::plane_scales((void*) c.plane, w, K), w * 4,
                    cudaMemcpyDeviceToHost), "back scales");
}
}  // namespace

int main(int argc, char** argv) {
    std::setvbuf(stdout, nullptr, _IONBF, 0);
    const bool selftest = argc > 1 && std::strcmp(argv[1], "--selftest") == 0;
    cudaDeviceProp prop;
    if (cudaGetDeviceProperties(&prop, 0) != cudaSuccess) { std::printf("NO GPU: exit 77\n"); return 77; }
    const int HV = SHAPE.gdn_v, C = SHAPE.conv(), ZV = SHAPE.value(), N = SHAPE.embd;
    const int64_t K = (int64_t) HV * SS;
    if (!basalt::kernels::gdn_prompt_supported(SS, HK, HV, TAPS)) {
        std::printf("GEOMETRY NOT SUPPORTED: exit 77\n"); return 77; }
    std::printf("gdn_prompt_lora_parity  shape kA3b  N=%d C=%d ZV=%d HV=%d  gpu=%s\n", N, C, ZV, HV, prop.name);
    // one token's inputs, in the order run() uploads them
    std::vector<std::vector<float>> one(10);
    one[0].assign((size_t) SS * HV * SS, 0.f); fill(one[0], 53u, -0.2f, 0.2f);   // the delta-net's state
    one[1].assign((size_t) 3 * C, 0.f);        fill(one[1], 59u, -1.f, 1.f);     // its conv history
    one[2].assign(HV, 0.f);                    fill(one[2], 43u, 0.5f, 1.5f);    // the closing norm's gamma
    one[3].assign((size_t) C * TAPS, 0.f);     fill(one[3], 47u, -0.5f, 0.5f);   // the conv's weights
    one[4].assign(HV, 0.f);                    fill(one[4], 37u, 0.05f, 3.f);    // gate[t][h]
    one[5].assign(HV, 0.f);                    fill(one[5], 41u, 0.05f, 3.f);    // beta[t][h]
    one[6].assign(N, 0.f);                     fill(one[6], 31u, -1.f, 1.f);     // the LoRAs' input rows
    one[7].assign(C, 0.f);                     fill(one[7], 11u, -2.f, 2.f);     // the qkv product's base
    one[8].assign(ZV, 0.f);                    fill(one[8], 23u, -2.f, 2.f);     // the z product's base
    one[9].assign(N, 0.f);                     fill(one[9], 61u, -1.f, 1.f);     // the out product's base
    const int rank = 128;
    const int64_t in_of[3] = {N, N, ZV}, out_of[3] = {C, ZV, N};
    Ctx c;
    c.w_max = selftest ? 2 : 257;
    check(cudaMalloc((void**) &c.state, (size_t) SS * HV * SS * 4), "m state");
    check(cudaMalloc((void**) &c.hist, (size_t) 3 * C * 4), "m hist");
    check(cudaMalloc((void**) &c.gamma, (size_t) HV * 4), "m gamma");
    check(cudaMalloc((void**) &c.conv_w, (size_t) C * TAPS * 4), "m conv_w");
    check(cudaMalloc((void**) &c.gate, (size_t) c.w_max * HV * 4), "m gate");
    check(cudaMalloc((void**) &c.beta, (size_t) c.w_max * HV * 4), "m beta");
    check(cudaMalloc((void**) &c.mixed, (size_t) c.w_max * N * 4), "m mixed");
    check(cudaMalloc((void**) &c.qkv, (size_t) c.w_max * C * 4), "m qkv");
    check(cudaMalloc((void**) &c.z, (size_t) c.w_max * ZV * 4), "m z");
    check(cudaMalloc((void**) &c.bo, (size_t) c.w_max * N * 4), "m bo");
    check(cudaMalloc((void**) &c.yn, (size_t) c.w_max * ZV * 4), "m yn");
    check(cudaMalloc((void**) &c.tmp, (size_t) c.w_max * rank * 4), "m tmp");
    check(cudaMalloc((void**) &c.y, (size_t) c.w_max * ZV * 2), "m y");
    check(cudaMalloc((void**) &c.y16, (size_t) c.w_max * ZV * 2), "m y16");
    check(cudaMalloc((void**) &c.plane, basalt::prefill::i8::plane_bytes(c.w_max, K)), "m plane");
    check(cudaMalloc(&c.work, basalt::kernels::gdn_work_bytes(c.w_max, HV)), "m work");
    std::printf("  CHK buffers for w up to %lld\n", (long long) c.w_max); std::fflush(stdout);
    // the three pairs: a is [rank, in], b is [out, rank] (kernels::LoopLora's shape), nonzero b
    for (int i = 0; i < 3; ++i) {
        std::vector<float> a((size_t) rank * in_of[i], 0.f), b((size_t) out_of[i] * rank, 0.f);
        fill(a, 71u + 7u * i, -0.02f, 0.02f); fill(b, 97u + 7u * i, -0.02f, 0.02f);
        check(cudaMalloc((void**) &c.lora[i].a, a.size() * 4), "m lora a");
        check(cudaMalloc((void**) &c.lora[i].b, b.size() * 4), "m lora b");
        check(cudaMemcpy((void*) c.lora[i].a, a.data(), a.size() * 4, cudaMemcpyHostToDevice), "up lora a");
        check(cudaMemcpy((void*) c.lora[i].b, b.data(), b.size() * 4, cudaMemcpyHostToDevice), "up lora b");
        c.lora[i].in = in_of[i]; c.lora[i].out = out_of[i]; c.lora[i].rank = rank;
    }
    std::printf("  CHK loras uploaded (rank %d, three targets)\n", rank); std::fflush(stdout);
    cudaStream_t s = nullptr;
    check(cudaStreamCreateWithFlags(&s, cudaStreamNonBlocking), "stream");
    Out ref;
    run(1, c, one, s, ref);   // the reference: one token, the same launches
    const std::vector<int64_t> widths = selftest ? std::vector<int64_t>{2} : std::vector<int64_t>{2, 7, 256, 257};
    for (int64_t w : widths) {
        Out o;
        run(w, c, one, s, o);
        whole_rows("qkv", w, o.qkv, ref.qkv, C);
        whole_rows("z", w, o.z, ref.z, ZV);
        whole_rows("y", w, o.y, ref.y, ZV);
        whole_rows("y16", w, o.y16, ref.y16, ZV);
        whole_rows("yn", w, o.yn, ref.yn, ZV);
        whole_rows("codes", w, o.codes, ref.codes, K);
        whole_rows("scales", w, o.scales, ref.scales, 1);
        whole_rows("narrow", w, o.narrow, ref.narrow, N);
    }
    check(cudaStreamDestroy(s), "destroy stream");
    std::printf("CHECKS %lld FAILED %lld\n", (long long) checks, (long long) fails);
    std::printf("%s\n", fails ? "FAILED" : "PASS");
    std::fflush(stdout);
    return fails ? 1 : 0;
}
