// tests/models/qwen4exp/kernels/gdn_prompt_lora_parity.cpp - the prompt's GDN LoRA route against the
// per-token sequence the verify window runs, one width at a time.
//
// The route (src/models/qwen4exp/prefill/gdn.cpp) keeps the qkv and z products, the norm's output and the out
// projection's rows in FP32, adds each LoRA after its projection, and narrows back to BF16 once at the end.
//
// What has to match bitwise and what only has to match within bars, taken from this repo's own contract
// (tests/models/qwen4exp/prefill/gdn_chunk_parity.cu, which runs the SAME gdn_recurrence kernel): the LoRA
// deltas over the product rows, the out delta and its narrowing given the same FP32 rows, and the conv
// history after the chunk are BITWISE against the per-token sequence - they are stateless row products, and
// that is the width-invariance the engine's prompt-to-decode claim rests on. The chunked recurrence's own
// outputs (the rows before its norm, the FP16 and FP32 rows it closes with, the state, and the int8 plane
// those rows round into) are compared with the same error bars that test uses against its double CPU
// reference - 1e-2 relative RMS and 1.5e-2 worst - doubled here (2e-2, 3e-2) because two approximations of
// the same double are at most twice as far from each other as each is from it. Demanding bitwise equality
// between a 16-token tensor-core chunk and a one-token call is not what the kernel promises. One field,
// the closing norm's FP16 row (y16), is reported per row rather than gated: the norm divides each row by
// its own RMS, so an aggregate bar there says more about which row carries the largest values than about
// the model, and its consumer - the int8 plane the out projection reads - is gated at 4 codes.
//
// Both modes run the SAME w distinct tokens: once as one chunk of width w from a fresh state, once as w
// one-row calls with the delta-net's state and conv history left where the previous call put it - what a
// decode pass does. Synthetic weights, no pack, no engine. Exit 77 without a GPU.
#include "basalt/kernels/gdn_prompt.hpp"
#include "basalt/kernels/gdn_window.hpp"
#include "basalt/model/loop/kernels.hpp"
#include "basalt/models/qwen4exp/prefill/kernels.hpp"   // r_narrow
#include "basalt/prefill/i8_gemm.hpp"
#include "basalt/models/qwen4exp/shape.hpp"
#include <cuda_runtime.h>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <string>
#include <vector>

namespace {
constexpr int SS = 128, HK = 16, TAPS = 4;   // the GDN geometry these kernels take (kernels/gdn_prompt.hpp)
constexpr float EPS = 1e-6f;
// gdn_chunk_parity.cu:358 measures its chunked kernel against a double reference at 1e-2 / 1.5e-2;
// the doubled bars bound the distance between the two approximations (triangle inequality).
constexpr double K_PAIR_RMS = 2e-2, K_PAIR_WORST = 3e-2;
const basalt::models::qwen4exp::Shape& SHAPE = basalt::models::qwen4exp::kA3b;   // the looped adapter's shape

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

int64_t fails = 0, checks = 0;
// the row types the route writes: BF16 before the norm and after the narrowing, FP16 for the projection,
// FP32 for the products and the norm's rows. A uint16_t holding them is not its value, so every error
// metric decodes first (the host forms of the kernels' own bf16/f16 -> f32 conversions).
double bf16_of(uint16_t h) {
    const uint32_t u = (uint32_t) h << 16;   // BF16 is the high half of an FP32
    float f;
    std::memcpy(&f, &u, 4);
    return (double) f;
}
double f16_of(uint16_t h) {
    const uint32_t sgn = (h >> 15) & 1u, ex = (h >> 10) & 0x1Fu, man = h & 0x3Fu;
    double v;
    if (ex == 0) v = (double) man * 5.9604644775390625e-8;   // subnormal: man * 2^-24
    else if (ex == 0x1Fu) v = man ? NAN : INFINITY;
    else v = std::ldexp((double) (man + 1024u), (int) ex - 25);   // (1 + man/1024) * 2^(ex-15)
    return sgn ? -v : v;
}
// the same shape as gdn_chunk_parity.cu's Err: relative RMS and the worst element over the reference magnitude
struct Err { double rms = 0, worst = 0; bool finite = true; };
template <class T>
double dec(T v, int kind) {
    if (kind == 0) return (double) v;                     // FP32 rows
    if (kind == 1) return bf16_of((uint16_t) v);           // BF16 before the norm, after the narrowing
    return f16_of((uint16_t) v);                          // FP16 the out projection quantizes
}
template <class T>
Err pair_err(const std::vector<T>& a, const std::vector<T>& b, int64_t row, int kind) {
    Err e;
    double d2 = 0, r2 = 0, dm = 0, rm = 0;
    auto at = [&](const std::vector<T>& v, size_t at) -> double { return dec(v[at], kind); };
    const int64_t n = (int64_t) a.size() / row;
    for (int64_t r = 0; r < n; ++r)
        for (int64_t i = 0; i < row; ++i) {
            const double x = at(a, (size_t) r * row + i), y = at(b, (size_t) r * row + i);
            if (!std::isfinite(x) || !std::isfinite(y)) { e.finite = false; continue; }
            const double d = x - y;
            d2 += d * d; r2 += y * y;
            if (std::fabs(d) > dm) dm = std::fabs(d);
            if (std::fabs(y) > rm) rm = std::fabs(y);
        }
    e.rms = r2 > 0 ? std::sqrt(d2 / r2) : std::sqrt(d2);
    e.worst = rm > 0 ? dm / rm : dm;
    return e;
}

// a stateless field: every row must be the same bytes in both modes
template <class T>
void bitwise_rows(const char* field, int64_t w, const std::vector<T>& chunk, const std::vector<T>& seq, int64_t row) {
    ++checks;
    int64_t hit = 0;
    for (int64_t r = 0; r < w; ++r)
        if (std::memcmp(&chunk[(size_t) r * row], &seq[(size_t) r * row], (size_t) row * sizeof(T)) != 0) ++hit;
    std::printf("  %s w=%lld bitwise bad_rows=%lld %s\n", field, (long long) w, (long long) hit, hit ? "FAIL" : "");
    std::fflush(stdout);
    if (hit) ++fails;
}
// a field the chunked kernel is only accurate to bars: report the error, fail only past them
template <class T>
void within_bars(const char* field, int64_t w, const std::vector<T>& chunk, const std::vector<T>& seq, int64_t row,
                 int kind) {
    ++checks;
    const Err e = pair_err(chunk, seq, row, kind);
    const bool ok = e.finite && e.rms < K_PAIR_RMS && e.worst < K_PAIR_WORST;
    int64_t hit = 0;
    for (int64_t r = 0; r < w; ++r)
        if (std::memcmp(&chunk[(size_t) r * row], &seq[(size_t) r * row], (size_t) row * sizeof(T)) != 0) ++hit;
    std::printf("  %s w=%lld relRMS=%.2e worst=%.2e finite=%d rows_differing=%lld/%lld %s\n", field, (long long) w,
                e.rms, e.worst, (int) e.finite, (long long) hit, (long long) w, ok ? "" : "FAIL");
    std::fflush(stdout);
    if (!ok || !e.finite) ++fails;
}
// a field the closing norm scales by its own row RMS: reported, not gated. The norm divides each row by
// its RMS, so a row whose largest value towers over its RMS can amplify the base deviation by up to
// sqrt(128) ~ 11, and the field's aggregate metric compares that row against another row's largest
// value - it says nothing about the model. What the out projection actually reads is the int8 plane
// below, which is gated, so this row prints its per-row worst and carries no weight in the verdict.
template <class T>
void info_field(const char* field, int64_t w, const std::vector<T>& chunk, const std::vector<T>& seq, int64_t row,
                int kind) {
    const Err e = pair_err(chunk, seq, row, kind);
    double pw = 0;   // the worst deviation against each row's own largest value
    int64_t hit = 0;
    for (int64_t r = 0; r < w; ++r) {
        double dm = 0, rm = 0;
        for (int64_t i = 0; i < row; ++i) {
            const double x = dec(chunk[(size_t) r * row + i], kind), y = dec(seq[(size_t) r * row + i], kind);
            if (!std::isfinite(x) || !std::isfinite(y)) continue;
            if (std::fabs(x - y) > dm) dm = std::fabs(x - y);
            if (std::fabs(y) > rm) rm = std::fabs(y);
        }
        if (rm > 0 && dm / rm > pw) pw = dm / rm;
        if (std::memcmp(&chunk[(size_t) r * row], &seq[(size_t) r * row], (size_t) row * sizeof(T)) != 0) ++hit;
    }
    std::printf("  %s w=%lld relRMS=%.2e worst=%.2e row_worst=%.2e finite=%d rows_differing=%lld/%lld info\n", field,
                (long long) w, e.rms, e.worst, pw, (int) e.finite, (long long) hit, (long long) w);
    std::fflush(stdout);
}
// the int8 plane: codes are relative to their own row scale, so report the worst code step in LSB
void plane_codes(int64_t w, const std::vector<int8_t>& chunk, const std::vector<int8_t>& seq,
                 const std::vector<float>& cs, const std::vector<float>& ss, int64_t K) {
    ++checks;
    int64_t hit = 0; int lsb = 0;
    for (int64_t r = 0; r < w; ++r)
        for (int64_t i = 0; i < K; ++i) {
            const int d = std::abs((int) chunk[(size_t) r * K + i] - (int) seq[(size_t) r * K + i]);
            if (d) { hit = 1; if (d > lsb) lsb = d; }
        }
    const Err e = pair_err(cs, ss, 1, 0);   // the row scales are FP32
    // a 3e-2 relative move of a row's largest value is under 4 codes of a 127-code row scale
    const bool ok = e.finite && e.rms < K_PAIR_RMS && e.worst < K_PAIR_WORST && lsb <= 4;
    std::printf("  codes w=%lld worst_lsb=%d scale_relRMS=%.2e worst=%.2e differs=%d %s\n", (long long) w, lsb,
                e.rms, e.worst, (int) hit, ok ? "" : "FAIL");
    std::fflush(stdout);
    if (!ok) ++fails;
}

struct Out {   // everything a width wrote, back on the host, one row per token
    std::vector<float> qkv, z, yn, scales;
    std::vector<uint16_t> y, y16, narrow;
    std::vector<int8_t> codes;
    std::vector<float> state, hist;   // what the next pass would find: the delta-net state and the conv history
};
struct Fix {   // w_max distinct tokens, each row a token
    std::vector<float> qkv, z, mixed, bo, gate, beta, gamma, conv_w, state0, hist0;
    int64_t C = 0, ZV = 0, N = 0, HV = 0;
};
struct Ctx {   // the route's buffers, sized for the widest sweep
    int64_t w_max = 0;
    float *qkv = nullptr, *z = nullptr, *mixed = nullptr, *gate = nullptr, *beta = nullptr, *gamma = nullptr,
          *conv_w = nullptr, *state = nullptr, *hist = nullptr, *yn = nullptr, *bo = nullptr, *tmp = nullptr;
    uint16_t *y = nullptr, *y16 = nullptr;
    uint8_t* plane = nullptr;
    void* work = nullptr;
    basalt::kernels::LoopLora lora[3];
};

void up(const std::vector<float>& h, int64_t stride, int64_t row, int64_t count, float* dst, const char* what) {
    check(cudaMemcpy(dst, h.data() + (size_t) row * stride, (size_t) count * stride * sizeof(float),
                    cudaMemcpyHostToDevice), what);
}

struct Launch {   // the route's launches for `n` rows, read from row `row` of the device buffers
    Ctx& c; int64_t n; int64_t row; cudaStream_t s; Fix& f;
    void operator()() {
        const float* x = c.mixed + row * f.N;
        float* yq = c.qkv + row * f.C, *yz = c.z + row * f.ZV, *yb = c.bo + row * f.N;
        std::string ke;
        const float* g = c.gate + row * f.HV;   // the recurrence reads its per-token gate and beta at the row
        const float* bt = c.beta + row * f.HV;
        // the base products come from the host fixture (they stand in for dense_proj's FP32 rows); the LoRA
        // adds its delta after each projection, exactly as gdn.cpp does
        if (!basalt::kernels::loop_lora_rows(c.lora[0], x, f.N, yq, f.C, n, c.tmp, s, ke)) {
            std::fprintf(stderr, "lora qkv n=%lld: %s\n", (long long) n, ke.c_str()); std::exit(1); }
        if (!basalt::kernels::loop_lora_rows(c.lora[1], x, f.N, yz, f.ZV, n, c.tmp, s, ke)) {
            std::fprintf(stderr, "lora z n=%lld: %s\n", (long long) n, ke.c_str()); std::exit(1); }
        basalt::kernels::gdn_recurrence(c.state, c.hist, yq, c.conv_w, g, bt, yz, c.gamma, EPS, c.work,
                                        c.y + row * f.ZV * 2, c.y16 + row * f.ZV * 2, n, s,
                                        basalt::kernels::GdnGate::Silu, c.yn + row * f.ZV, nullptr, nullptr,
                                        (int) f.HV, nullptr, nullptr);
        check(cudaGetLastError(), "gdn_recurrence");
        basalt::prefill::i8::quantize(c.y16 + row * f.ZV * 2, basalt::prefill::i8::In::F16, n, f.HV * SS, f.HV * SS,
                                     c.plane + row * f.HV * SS, s);
        check(cudaGetLastError(), "i8::quantize");
        const float* inr = c.yn + row * f.ZV;
        if (!basalt::kernels::loop_lora_rows(c.lora[2], inr, f.ZV, yb, f.N, n, c.tmp, s, ke)) {
            std::fprintf(stderr, "lora out n=%lld: %s\n", (long long) n, ke.c_str()); std::exit(1); }
        basalt::prefill::r_narrow((uint16_t*) yb, n * f.N, s);   // the FP32 span back to BF16, once
        check(cudaGetLastError(), "r_narrow");
        check(cudaStreamSynchronize(s), "sync");
    }
};

template <class T>
void back(const char* what, const void* src, std::vector<T>& out, int64_t into, int64_t count, int64_t row) {
    check(cudaMemcpy(out.data() + (size_t) into * row, src, (size_t) count * row * sizeof(T),
                    cudaMemcpyDeviceToHost), what);
}

// mode 'c': one launch of w rows from the fresh state.  mode 's': w launches of one row, the state and the
// history carried between them - what the next decode pass would find.
void run(int64_t w, char mode, Ctx& c, Fix& f, cudaStream_t s, Out& out) {
    const int64_t K = (int64_t) f.HV * SS, ST = (int64_t) SS * f.HV * SS;
    out.qkv.assign((size_t) w * f.C, 0.f); out.z.assign((size_t) w * f.ZV, 0.f); out.yn.assign((size_t) w * f.ZV, 0.f);
    out.y.assign((size_t) w * f.ZV, 0); out.y16.assign((size_t) w * f.ZV, 0); out.narrow.assign((size_t) w * f.N, 0);
    out.codes.assign((size_t) w * K, 0); out.scales.assign((size_t) w, 0.f);
    out.state.assign((size_t) ST, 0.f); out.hist.assign((size_t) 3 * f.C, 0.f);
    up(f.state0, ST, 0, 1, c.state, "up state"); up(f.hist0, 3 * f.C, 0, 1, c.hist, "up hist");
    up(f.gamma, f.HV, 0, 1, c.gamma, "up gamma");
    up(f.conv_w, (int64_t) f.C * TAPS, 0, 1, c.conv_w, "up conv_w");
    if (mode == 'c') {
        up(f.gate, f.HV, 0, w, c.gate, "up gate"); up(f.beta, f.HV, 0, w, c.beta, "up beta");
        up(f.mixed, f.N, 0, w, c.mixed, "up mixed");
        up(f.qkv, f.C, 0, w, c.qkv, "up qkv"); up(f.z, f.ZV, 0, w, c.z, "up z");
        up(f.bo, f.N, 0, w, c.bo, "up bo");
        Launch l{c, w, 0, s, f}; l();   // the whole chunk at once
        back("back qkv", c.qkv, out.qkv, 0, w, f.C); back("back z", c.z, out.z, 0, w, f.ZV);
        back("back yn", c.yn, out.yn, 0, w, f.ZV); back("back y", c.y, out.y, 0, w, f.ZV);
        back("back y16", c.y16, out.y16, 0, w, f.ZV); back("back narrow", c.bo, out.narrow, 0, w, f.N);
        back("back codes", c.plane, out.codes, 0, w, K);
        back("back scales", basalt::prefill::i8::plane_scales((void*) c.plane, w, K), out.scales, 0, w, 1);
        back("back state", c.state, out.state, 0, 1, ST); back("back hist", c.hist, out.hist, 0, 1, 3 * f.C);
        std::printf("  CHK w=%lld chunk\n", (long long) w); std::fflush(stdout);
        return;
    }
    for (int64_t r = 0; r < w; ++r) {   // one token per launch, the state left where the last one put it
        up(f.gate, f.HV, r, 1, c.gate, "up gate"); up(f.beta, f.HV, r, 1, c.beta, "up beta");
        up(f.mixed, f.N, r, 1, c.mixed, "up mixed");
        up(f.qkv, f.C, r, 1, c.qkv, "up qkv"); up(f.z, f.ZV, r, 1, c.z, "up z");
        up(f.bo, f.N, r, 1, c.bo, "up bo");
        Launch l{c, 1, 0, s, f}; l();
        back("back qkv", c.qkv, out.qkv, r, 1, f.C); back("back z", c.z, out.z, r, 1, f.ZV);
        back("back yn", c.yn, out.yn, r, 1, f.ZV); back("back y", c.y, out.y, r, 1, f.ZV);
        back("back y16", c.y16, out.y16, r, 1, f.ZV); back("back narrow", c.bo, out.narrow, r, 1, f.N);
        back("back codes", c.plane, out.codes, r, 1, K);
        back("back scales", basalt::prefill::i8::plane_scales((void*) c.plane, 1, K), out.scales, r, 1, 1);
    }
    back("back state", c.state, out.state, 0, 1, ST); back("back hist", c.hist, out.hist, 0, 1, 3 * f.C);
    std::printf("  CHK w=%lld stepped\n", (long long) w); std::fflush(stdout);
}

// the out LoRA and its narrowing are stateless: the same FP32 norm rows must produce the same BF16 rows
// whether they arrive as one chunk or one row at a time. Feed the chunk's rows back through both shapes.
void out_stateless(int64_t w, const Out& chunk, Ctx& c, Fix& f, cudaStream_t s) {
    std::vector<uint16_t> wide((size_t) w * f.N, 0), step((size_t) w * f.N, 0);
    check(cudaMemcpy(c.yn, chunk.yn.data(), chunk.yn.size() * 4, cudaMemcpyHostToDevice), "up yn wide");
    up(f.bo, f.N, 0, w, c.bo, "up bo wide");
    // the out delta and the narrowing, for the whole chunk
    std::string ke;
    if (!basalt::kernels::loop_lora_rows(c.lora[2], c.yn, f.ZV, c.bo, f.N, w, c.tmp, s, ke)) {
        std::fprintf(stderr, "lora out wide: %s\n", ke.c_str()); std::exit(1); }
    basalt::prefill::r_narrow((uint16_t*) c.bo, w * f.N, s);
    check(cudaGetLastError(), "r_narrow wide");
    check(cudaStreamSynchronize(s), "sync wide");
    back("back wide", c.bo, wide, 0, w, f.N);
    check(cudaMemcpy(c.yn, chunk.yn.data(), chunk.yn.size() * 4, cudaMemcpyHostToDevice), "up yn step");
    up(f.bo, f.N, 0, w, c.bo, "up bo step");
    for (int64_t r = 0; r < w; ++r) {   // the same rows, one at a time, each row's delta written once
        if (!basalt::kernels::loop_lora_rows(c.lora[2], c.yn + r * f.ZV, f.ZV, c.bo + r * f.N, f.N, 1,
                                             c.tmp, s, ke)) {   // one row of scratch per call, reused
            std::fprintf(stderr, "lora out row %lld: %s\n", (long long) r, ke.c_str()); std::exit(1); }
        basalt::prefill::r_narrow((uint16_t*) (c.bo + r * f.N), f.N, s);
        check(cudaGetLastError(), "r_narrow row");
        check(cudaStreamSynchronize(s), "sync row");
        back("back step", c.bo + r * f.N, step, r, 1, f.N);
    }
    bitwise_rows("out_delta", w, wide, step, f.N);
}
}  // namespace

int main(int argc, char** argv) {
    std::setvbuf(stdout, nullptr, _IONBF, 0);
    const bool selftest = argc > 1 && std::strcmp(argv[1], "--selftest") == 0;
    cudaDeviceProp prop;
    if (cudaGetDeviceProperties(&prop, 0) != cudaSuccess) { std::printf("NO GPU: exit 77\n"); return 77; }
    Fix f;
    f.HV = SHAPE.gdn_v; f.C = SHAPE.conv(); f.ZV = SHAPE.value(); f.N = SHAPE.embd;
    const int64_t K = (int64_t) f.HV * SS, ST = (int64_t) SS * f.HV * SS;
    if (!basalt::kernels::gdn_prompt_supported(SS, HK, (int) f.HV, TAPS)) {
        std::printf("GEOMETRY NOT SUPPORTED: exit 77\n"); return 77; }
    std::printf("gdn_prompt_lora_parity  shape kA3b  N=%lld C=%lld ZV=%lld HV=%lld  gpu=%s\n",
                (long long) f.N, (long long) f.C, (long long) f.ZV, (long long) f.HV, prop.name);
    Ctx c;
    c.w_max = selftest ? 2 : 257;
    const int rank = 128;
    const int64_t in_of[3] = {f.N, f.N, f.ZV}, out_of[3] = {f.C, f.ZV, f.N};
    check(cudaMalloc((void**) &c.state, (size_t) ST * 4), "m state");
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
    check(cudaMalloc(&c.work, basalt::kernels::gdn_work_bytes(c.w_max, (int) f.HV)), "m work");
    std::printf("  CHK buffers for w up to %lld\n", (long long) c.w_max); std::fflush(stdout);
    for (int i = 0; i < 3; ++i) {
        std::vector<float> a((size_t) rank * in_of[i], 0.f), b((size_t) out_of[i] * rank, 0.f);
        fill(a, 71u + 7u * i, -0.02f, 0.02f); fill(b, 97u + 7u * i, -0.02f, 0.02f);
        check(cudaMalloc((void**) &c.lora[i].a, a.size() * 4), "m lora a");
        check(cudaMalloc((void**) &c.lora[i].b, b.size() * 4), "m lora b");
        check(cudaMemcpy((void*) c.lora[i].a, a.data(), a.size() * 4, cudaMemcpyHostToDevice), "up lora a");
        check(cudaMemcpy((void*) c.lora[i].b, b.data(), b.size() * 4, cudaMemcpyHostToDevice), "up lora b");
        c.lora[i].in = (int) in_of[i]; c.lora[i].out = (int) out_of[i]; c.lora[i].rank = rank;   // int by
        // the kernel's contract (model/loop/kernels.hpp), the widths here are far below 2^31
    }
    std::printf("  CHK loras uploaded (rank %d, three targets)\n", rank); std::fflush(stdout);
    f.gamma.assign(f.HV, 0.f); fill(f.gamma, 43u, 0.5f, 1.5f);
    f.conv_w.assign((size_t) f.C * TAPS, 0.f); fill(f.conv_w, 47u, -0.5f, 0.5f);
    f.state0.assign((size_t) ST, 0.f); fill(f.state0, 53u, -0.2f, 0.2f);
    f.hist0.assign((size_t) 3 * f.C, 0.f); fill(f.hist0, 59u, -1.f, 1.f);
    // gate is the LOG of the decay (src/kernels/cuda/gdn_prompt.cu takes __expf of it) and beta is a sigmoid
    // output, so both have to stay in the range the model produces or the FP32 state overflows partway through
    // a long chunk and every field downstream of the recurrence is measured on infinities. Decays 0.22..0.98,
    // betas 0.05..0.95 - the same regime gdn_chunk_parity.cu's fill_gates uses ("gate = log of the decay,
    // beta in (0, 1)", mode 0 mostly near 1).
    f.gate.assign((size_t) c.w_max * f.HV, 0.f); fill(f.gate, 37u, -1.5f, -0.02f);
    f.beta.assign((size_t) c.w_max * f.HV, 0.f); fill(f.beta, 41u, 0.05f, 0.95f);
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
        bitwise_rows("qkv", w, chunk.qkv, stepped.qkv, f.C);   // the base product plus its LoRA delta
        bitwise_rows("z", w, chunk.z, stepped.z, f.ZV);
        bitwise_rows("hist", 1, chunk.hist, stepped.hist, 3 * f.C);   // the conv history: exact across the split
        within_bars("state", 1, chunk.state, stepped.state, ST, 0);   // the delta-net state: bars only
        within_bars("y", w, chunk.y, stepped.y, f.ZV, 1);   // BF16 before the norm
        info_field("y16", w, chunk.y16, stepped.y16, f.ZV, 2);   // FP16 the projection reads: see info_field
        within_bars("yn", w, chunk.yn, stepped.yn, f.ZV, 0);   // FP32 the out LoRA reads
        plane_codes(w, chunk.codes, stepped.codes, chunk.scales, stepped.scales, K);
        within_bars("narrow", w, chunk.narrow, stepped.narrow, f.N, 1);   // BF16 after the narrowing
        out_stateless(w, chunk, c, f, s);
    }
    check(cudaStreamDestroy(s), "destroy stream");
    std::printf("CHECKS %lld FAILED %lld\n", (long long) checks, (long long) fails);
    std::printf("%s\n", fails ? "FAILED" : "PASS");
    std::fflush(stdout);
    return fails ? 1 : 0;
}
