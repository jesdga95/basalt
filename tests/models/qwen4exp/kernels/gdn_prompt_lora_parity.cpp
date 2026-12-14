// tests/models/qwen4exp/kernels/gdn_prompt_lora_parity.cpp - the prompt's GDN LoRA route against the
// per-token sequence the verify window runs, one width at a time.
//
// The route (src/models/qwen4exp/prefill/gdn.cpp) keeps the qkv and z products, the norm's output and the out
// projection's rows in FP32, adds each LoRA after its projection, and narrows back to BF16 once at the end.
// This is the property the engine's prompt-to-decode parity rests on, taken at kernel level: the same w tokens
// run as ONE chunk of width w against the SAME tokens run one at a time with the delta-net's state and conv
// history carried between the calls (what a decode pass does). Row r of the chunk must equal the r-th
// single-token call bit for bit - the products with their LoRA deltas, the recurrence's three outputs (the
// rows before its norm, the FP16 rows the out projection quantizes, the FP32 rows the out LoRA reads), the
// int8 plane those FP16 rows round into and its scales, the out LoRA's delta and the narrowing.  Synthetic
// weights, no pack, no engine: the route's launch sequence and nothing else.  Exit 77 without a GPU.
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

// a deterministic fixture, so the two modes see the same tokens whatever the card held before
void fill(std::vector<float>& v, uint64_t seed, float lo, float hi) {
    uint64_t s = seed * 2654435761u + 1024u;
    for (float& x : v) {
        s ^= s << 13; s ^= s >> 7; s ^= s << 17;
        x = lo + (hi - lo) * ((s >> 11) & 0xFFFFu) / 65536.0f;
    }
}

int64_t fails = 0, checks = 0;
template <class T>
void every_row(const char* field, int64_t w, const std::vector<T>& chunk, const std::vector<T>& seq, int64_t row) {
    ++checks;
    int64_t hit = 0;
    for (int64_t r = 0; r < w; ++r)
        if (std::memcmp(&chunk[(size_t) r * row], &seq[(size_t) r * row], (size_t) row * sizeof(T)) != 0) { ++hit; break; }
    std::printf("  %s w=%lld rows=%lld bad_rows=%lld\n", field, (long long) w, (long long) w, (long long) hit);
    std::fflush(stdout);
    if (hit) ++fails;
}

struct Out {   // everything a width wrote, back on the host, one row per token
    std::vector<float> qkv, z, yn, scales;
    std::vector<uint16_t> y, y16, narrow;
    std::vector<int8_t> codes;
};
struct Fix {   // w_max distinct tokens, each row a token: the chunk mode takes the first w, the step mode one at a time
    std::vector<float> qkv, z, mixed, bo, gate, beta, gamma, conv_w, state0, hist0;
    int64_t C = 0, ZV = 0, N = 0, HV = 0;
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

// upload `count` rows of `stride` floats starting at host row `row`
void up(const std::vector<float>& h, int64_t stride, int64_t row, int64_t count, float* dst, const char* what) {
    check(cudaMemcpy(dst, h.data() + (size_t) row * stride, (size_t) count * stride * sizeof(float),
                    cudaMemcpyHostToDevice), what);
}

struct Launch {   // the route's launches for `n` rows, read from row 0 of the host-side buffers
    Ctx& c; int64_t n; cudaStream_t s; Fix& f;
    void operator()() {
        std::string ke;
        if (!basalt::kernels::loop_lora_rows(c.lora[0], c.mixed, f.N, c.qkv, f.C, n, c.tmp, s, ke)) {
            std::fprintf(stderr, "lora qkv n=%lld: %s\n", (long long) n, ke.c_str()); std::exit(1); }
        if (!basalt::kernels::loop_lora_rows(c.lora[1], c.mixed, f.N, c.z, f.ZV, n, c.tmp, s, ke)) {
            std::fprintf(stderr, "lora z n=%lld: %s\n", (long long) n, ke.c_str()); std::exit(1); }
        // the FP32 recurrence: its closing norm writes the FP16 rows the projection quantizes and the FP32
        // rows the out LoRA reads; its plane branch writes one of them instead of both, so the plane comes next
        basalt::kernels::gdn_recurrence(c.state, c.hist, c.qkv, c.conv_w, c.gate, c.beta, c.z, c.gamma, EPS, c.work,
                                        c.y, c.y16, n, s, basalt::kernels::GdnGate::Silu, c.yn, nullptr, nullptr,
                                        f.HV, nullptr, nullptr);
        check(cudaGetLastError(), "gdn_recurrence");
        basalt::prefill::i8::quantize(c.y16, basalt::prefill::i8::In::F16, n, f.HV * SS, f.HV * SS, c.plane, s);
        check(cudaGetLastError(), "i8::quantize");
        if (!basalt::kernels::loop_lora_rows(c.lora[2], c.yn, f.ZV, c.bo, f.N, n, c.tmp, s, ke)) {
            std::fprintf(stderr, "lora out n=%lld: %s\n", (long long) n, ke.c_str()); std::exit(1); }
        basalt::prefill::r_narrow((uint16_t*) c.bo, n * f.N, s);   // the FP32 span back to BF16, once
        check(cudaGetLastError(), "r_narrow");
        check(cudaStreamSynchronize(s), "sync");
    }
};

// the host copy-back of `count` rows, into `out`'s row `into`
template <class T>
void back(const char* what, const void* src, std::vector<T>& out, int64_t into, int64_t count, int64_t row) {
    check(cudaMemcpy(out.data() + (size_t) into * row, src, (size_t) count * row * sizeof(T),
                    cudaMemcpyDeviceToHost), what);
}

// mode 'c': one launch of w rows from the fresh state.  mode 's': w launches of one row, the state and the
// history carried between them (the same bytes the next decode pass would find), which is what a chunk of
// width w has to reproduce.
void run(int64_t w, char mode, Ctx& c, Fix& f, cudaStream_t s, Out& out) {
    const int64_t K = (int64_t) f.HV * SS;
    out.qkv.assign((size_t) w * f.C, 0.f); out.z.assign((size_t) w * f.ZV, 0.f); out.yn.assign((size_t) w * f.ZV, 0.f);
    out.y.assign((size_t) w * f.ZV, 0); out.y16.assign((size_t) w * f.ZV, 0); out.narrow.assign((size_t) w * f.N, 0);
    out.codes.assign((size_t) w * K, 0); out.scales.assign((size_t) w, 0.f);
    up(f.state0, (size_t) SS * f.HV * SS, 0, 1, c.state, "up state");
    up(f.hist0, 3 * f.C, 0, 1, c.hist, "up hist");
    up(f.gamma, f.HV, 0, 1, c.gamma, "up gamma"); up(f.conv_w, (int64_t) f.C * TAPS, 0, 1, c.conv_w, "up conv_w");
    Launch l{c, (mode == 'c') ? w : 1, s, f};
    if (mode == 'c') {
        up(f.gate, f.HV, 0, w, c.gate, "up gate"); up(f.beta, f.HV, 0, w, c.beta, "up beta");
        up(f.mixed, f.N, 0, w, c.mixed, "up mixed");
        up(f.qkv, f.C, 0, w, c.qkv, "up qkv"); up(f.z, f.ZV, 0, w, c.z, "up z");
        up(f.bo, f.N, 0, w, c.bo, "up bo");
        l();   // the whole chunk at once
        back("back qkv", c.qkv, out.qkv, 0, w, f.C); back("back z", c.z, out.z, 0, w, f.ZV);
        back("back yn", c.yn, out.yn, 0, w, f.ZV); back("back y", c.y, out.y, 0, w, f.ZV);
        back("back y16", c.y16, out.y16, 0, w, f.ZV); back("back narrow", c.bo, out.narrow, 0, w, f.N);
        back("back codes", c.plane, out.codes, 0, w, K);
        back("back scales", basalt::prefill::i8::plane_scales((void*) c.plane, w, K), out.scales, 0, w, 1);
        std::printf("  CHK w=%lld chunk\n", (long long) w); std::fflush(stdout);
        return;
    }
    for (int64_t r = 0; r < w; ++r) {   // one token per launch, the state left where the last one put it
        up(f.gate, f.HV, r, 1, c.gate, "up gate"); up(f.beta, f.HV, r, 1, c.beta, "up beta");
        up(f.mixed, f.N, r, 1, c.mixed, "up mixed");
        up(f.qkv, f.C, r, 1, c.qkv, "up qkv"); up(f.z, f.ZV, r, 1, c.z, "up z");
        up(f.bo, f.N, r, 1, c.bo, "up bo");
        l();
        back("back qkv", c.qkv, out.qkv, r, 1, f.C); back("back z", c.z, out.z, r, 1, f.ZV);
        back("back yn", c.yn, out.yn, r, 1, f.ZV); back("back y", c.y, out.y, r, 1, f.ZV);
        back("back y16", c.y16, out.y16, r, 1, f.ZV); back("back narrow", c.bo, out.narrow, r, 1, f.N);
        back("back codes", c.plane, out.codes, r, 1, K);
        back("back scales", basalt::prefill::i8::plane_scales((void*) c.plane, 1, K), out.scales, r, 1, 1);
    }
    std::printf("  CHK w=%lld stepped\n", (long long) w); std::fflush(stdout);
}
}  // namespace

int main(int argc, char** argv) {
    std::setvbuf(stdout, nullptr, _IONBF, 0);
    const bool selftest = argc > 1 && std::strcmp(argv[1], "--selftest") == 0;
    cudaDeviceProp prop;
    if (cudaGetDeviceProperties(&prop, 0) != cudaSuccess) { std::printf("NO GPU: exit 77\n"); return 77; }
    Fix f;
    f.HV = SHAPE.gdn_v; f.C = SHAPE.conv(); f.ZV = SHAPE.value(); f.N = SHAPE.embd;
    const int64_t K = (int64_t) f.HV * SS;
    if (!basalt::kernels::gdn_prompt_supported(SS, HK, f.HV, TAPS)) {
        std::printf("GEOMETRY NOT SUPPORTED: exit 77\n"); return 77; }
    std::printf("gdn_prompt_lora_parity  shape kA3b  N=%lld C=%lld ZV=%lld HV=%lld  gpu=%s\n",
                (long long) f.N, (long long) f.C, (long long) f.ZV, (long long) f.HV, prop.name);
    Ctx c;
    c.w_max = selftest ? 2 : 257;
    const int rank = 128;
    const int64_t in_of[3] = {f.N, f.N, f.ZV}, out_of[3] = {f.C, f.ZV, f.N};
    check(cudaMalloc((void**) &c.state, (size_t) SS * f.HV * SS * 4), "m state");
    check(cudaMalloc((void**) &c.hist, (size_t) 3 * f.C * 4), "m hist");
    check(cudaMalloc((void**) &c.gamma, (size_t) f.HV * 4), "m gamma");
    check(cudaMalloc((void**) &c.conv_w, (size_t) f.C * TAPS * 4), "m conv_w");
    check(cudaMalloc((void**) &c.gate, (size_t) c.w_max * f.HV * 4), "m gate");
    check(cudaMalloc((void**) &c.beta, (size_t) c.w_max * f.HV * 4), "m beta");
    check(cudaMalloc((void**) &c.mixed, (size_t) c.w_max * f.N * 4), "m mixed");
    check(cudaMalloc((void**) &c.qkv, (size_t) c.w_max * f.C * 4), "m qkv");
    check(cudaMalloc((void**) &c.z, (size_t) c.w_max * f.ZV * 4), "m z");
    check(cudaMalloc((void**) &c.bo, (size_t) c.w_max * f.N * 4), "m bo");
    check(cudaMalloc((void**) &c.yn, (size_t) c.w_max * f.ZV * 4), "m yn");
    check(cudaMalloc((void**) &c.tmp, (size_t) c.w_max * rank * 4), "m tmp");
    check(cudaMalloc((void**) &c.y, (size_t) c.w_max * f.ZV * 2), "m y");
    check(cudaMalloc((void**) &c.y16, (size_t) c.w_max * f.ZV * 2), "m y16");
    check(cudaMalloc((void**) &c.plane, basalt::prefill::i8::plane_bytes(c.w_max, K)), "m plane");
    check(cudaMalloc(&c.work, basalt::kernels::gdn_work_bytes(c.w_max, f.HV)), "m work");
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
    // w_max distinct tokens; the chunk mode takes the first w of them, the step mode runs them one by one
    f.gamma.assign(f.HV, 0.f); fill(f.gamma, 43u, 0.5f, 1.5f);
    f.conv_w.assign((size_t) f.C * TAPS, 0.f); fill(f.conv_w, 47u, -0.5f, 0.5f);
    f.state0.assign((size_t) SS * f.HV * SS, 0.f); fill(f.state0, 53u, -0.2f, 0.2f);
    f.hist0.assign((size_t) 3 * f.C, 0.f); fill(f.hist0, 59u, -1.f, 1.f);
    f.gate.assign((size_t) c.w_max * f.HV, 0.f); fill(f.gate, 37u, 0.05f, 3.f);
    f.beta.assign((size_t) c.w_max * f.HV, 0.f); fill(f.beta, 41u, 0.05f, 3.f);
    f.mixed.assign((size_t) c.w_max * f.N, 0.f); fill(f.mixed, 31u, -1.f, 1.f);
    f.qkv.assign((size_t) c.w_max * f.C, 0.f); fill(f.qkv, 11u, -2.f, 2.f);
    f.z.assign((size_t) c.w_max * f.ZV, 0.f); fill(f.z, 23u, -2.f, 2.f);
    f.bo.assign((size_t) c.w_max * f.N, 0.f); fill(f.bo, 61u, -1.f, 1.f);
    cudaStream_t s = nullptr;
    check(cudaStreamCreateWithFlags(&s, cudaStreamNonBlocking), "stream");
    const std::vector<int64_t> widths = selftest ? std::vector<int64_t>{2} : std::vector<int64_t>{2, 7, 256, 257};
    for (int64_t w : widths) {
        Out chunk, stepped;
        run(w, 'c', c, f, s, chunk);
        run(w, 's', c, f, s, stepped);
        every_row("qkv", w, chunk.qkv, stepped.qkv, f.C);
        every_row("z", w, chunk.z, stepped.z, f.ZV);
        every_row("y", w, chunk.y, stepped.y, f.ZV);
        every_row("y16", w, chunk.y16, stepped.y16, f.ZV);
        every_row("yn", w, chunk.yn, stepped.yn, f.ZV);
        every_row("codes", w, chunk.codes, stepped.codes, K);
        every_row("scales", w, chunk.scales, stepped.scales, 1);
        every_row("narrow", w, chunk.narrow, stepped.narrow, f.N);
    }
    check(cudaStreamDestroy(s), "destroy stream");
    std::printf("CHECKS %lld FAILED %lld\n", (long long) checks, (long long) fails);
    std::printf("%s\n", fails ? "FAILED" : "PASS");
    std::fflush(stdout);
    return fails ? 1 : 0;
}
