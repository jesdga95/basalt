// tests/models/qwen4exp/kernels/gr_wide_window_test.cpp - fused_gr_read_multi on a window wider than one multi read
// (kFusedGrMaxT tokens), the batch window of a shape with no hc_fused_read (GPU, synthetic, no model).
//
// For every built-in shape, on the read variant fused_gr_check picks for the card, with the bf16 matrices and with their
// 8-bit copies (hc8_adopt), windows of 9, 21 and kVerifyMaxT tokens are read in one call. Every token's outputs (R', lo, rs, the injection, mixed) must be bitwise
// the one-token read of the same token, so a token's output does not depend on the window's width or its column in
// it; a captured graph of the widest window (with PDL, as the decode windows run) must give the same bits.
//
//     build/gr_wide_window_test
#include "basalt/kernels/pdl.hpp"
#include "basalt/models/qwen4exp/kernels/fused_gr.hpp"
#include "basalt/models/qwen4exp/kernels/hc_fused.hpp"
#include "basalt/models/qwen4exp/kernels/verify_kernels.hpp"
#include "basalt/models/qwen4exp/shape.hpp"

#include <cuda_runtime.h>

#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <random>
#include <vector>

namespace K = basalt::kernels;
namespace Q = basalt::models::qwen4exp;

namespace {

int g_fail = 0;

void check(cudaError_t e, const char* what) {
    if (e != cudaSuccess) {
        std::printf("CUDA error at %s: %s\n", what, cudaGetErrorString(e));
        std::exit(1);
    }
}

uint16_t bf16(float x) {
    uint32_t u;
    std::memcpy(&u, &x, 4);
    return (uint16_t) ((u + 0x7FFF + ((u >> 16) & 1)) >> 16);
}

constexpr int HC = 4;
constexpr int TMAX = K::kVerifyMaxT;

// One shape's fixture: random inputs for TMAX tokens and the outputs of a read, per token.
struct Fixture {
    int N, LR, D;
    std::vector<float> R, bo, inj;
    float *dR = nullptr, *dRout = nullptr, *dbo = nullptr, *dinj = nullptr, *dn = nullptr;
    float *dlo = nullptr, *drs = nullptr, *dio = nullptr, *dmix = nullptr, *dxn = nullptr;
    uint16_t *dwd = nullptr, *dwu = nullptr, *dwi = nullptr;
    const void *kd = nullptr, *ku = nullptr, *ki = nullptr;   // the 8-bit copies' keys
};

struct Outputs {
    std::vector<float> R, lo, rs, io, mix;
};

Fixture make(const Q::Shape& s, uint32_t seed) {
    Fixture f;
    f.N = s.embd;
    f.LR = s.lr;
    f.D = f.N * HC;
    std::mt19937 rng(seed);
    std::normal_distribution<float> nd(0.f, 1.f);
    auto fill = [&](std::vector<float>& v, size_t n, float sc) {
        v.resize(n);
        for (auto& x : v) x = sc * nd(rng);
    };
    fill(f.R, (size_t) TMAX * f.D, 1.0f);
    fill(f.bo, (size_t) TMAX * f.N, 0.5f);
    fill(f.inj, (size_t) TMAX * HC, 1.0f);
    std::vector<float> wn;
    fill(wn, (size_t) f.D, 0.3f);
    for (auto& x : wn) x += 1.0f;
    std::vector<uint16_t> wd((size_t) f.LR * f.D), wu((size_t) f.D * f.LR), wi((size_t) HC * f.D);
    for (auto& x : wd) x = bf16(0.02f * nd(rng));
    for (auto& x : wu) x = bf16(0.05f * nd(rng));
    for (auto& x : wi) x = bf16(0.02f * nd(rng));

    const size_t T = TMAX;
    check(cudaMalloc(&f.dR, T * f.D * 4), "R");
    check(cudaMalloc(&f.dRout, T * f.D * 4), "R_out");
    check(cudaMalloc(&f.dbo, T * f.N * 4), "bo");
    check(cudaMalloc(&f.dinj, T * HC * 4), "inj");
    check(cudaMalloc(&f.dn, (size_t) f.D * 4), "norm");
    check(cudaMalloc(&f.dlo, T * f.LR * 4), "lo");
    check(cudaMalloc(&f.drs, T * HC * 4), "rs");
    check(cudaMalloc(&f.dio, T * HC * 4), "inject_out");
    check(cudaMalloc(&f.dmix, T * f.N * 4), "mixed");
    check(cudaMalloc(&f.dxn, T * f.D * 4), "xn");
    check(cudaMalloc(&f.dwd, wd.size() * 2), "w_down");
    check(cudaMalloc(&f.dwu, wu.size() * 2), "w_up");
    check(cudaMalloc(&f.dwi, wi.size() * 2), "w_inject");
    check(cudaMemcpy(f.dbo, f.bo.data(), f.bo.size() * 4, cudaMemcpyHostToDevice), "copy bo");
    check(cudaMemcpy(f.dinj, f.inj.data(), f.inj.size() * 4, cudaMemcpyHostToDevice), "copy inj");
    check(cudaMemcpy(f.dn, wn.data(), wn.size() * 4, cudaMemcpyHostToDevice), "copy norm");
    check(cudaMemcpy(f.dwd, wd.data(), wd.size() * 2, cudaMemcpyHostToDevice), "copy w_down");
    check(cudaMemcpy(f.dwu, wu.data(), wu.size() * 2, cudaMemcpyHostToDevice), "copy w_up");
    check(cudaMemcpy(f.dwi, wi.data(), wi.size() * 2, cudaMemcpyHostToDevice), "copy w_inject");
    f.kd = K::hc8_adopt(f.dwd, f.LR, f.D);
    f.ku = K::hc8_adopt(f.dwu, f.D, f.LR);
    f.ki = K::hc8_adopt(f.dwi, HC, f.D);
    if (!f.kd || !f.ku || !f.ki) {
        std::printf("FAIL: the 8-bit copies could not be made\n");
        std::exit(1);
    }
    return f;
}

// The arguments of tokens [t0, t0 + n): token t reads its own R, pending write, and output rows.
std::vector<K::FusedGrArgs> args(const Fixture& f, bool hc8, int t0, int n) {
    std::vector<K::FusedGrArgs> a((size_t) n);
    for (int c = 0; c < n; ++c) {
        const size_t t = (size_t) (t0 + c);
        K::FusedGrArgs& x = a[(size_t) c];
        x.R = f.dR + t * f.D;
        x.R_out = f.dRout + t * f.D;
        x.apply = true;
        x.bo_prev = f.dbo + t * f.N;
        x.inj_prev = f.dinj + t * HC;
        x.w_norm = f.dn;
        x.w_down = (const uint16_t*) (hc8 ? f.kd : (const void*) f.dwd);
        x.w_up = (const uint16_t*) (hc8 ? f.ku : (const void*) f.dwu);
        x.w_inject = (const uint16_t*) (hc8 ? f.ki : (const void*) f.dwi);
        x.eps = 1e-6f;
        x.lo = f.dlo + t * f.LR;
        x.rs = f.drs + t * HC;
        x.inject_out = f.dio + t * HC;
        x.mixed = f.dmix + t * f.N;
    }
    return a;
}

void reset(const Fixture& f, cudaStream_t st) {
    check(cudaMemcpyAsync(f.dR, f.R.data(), f.R.size() * 4, cudaMemcpyHostToDevice, st), "reset R");
    // the outputs as NaN, so a row the read leaves unwritten cannot pass for a written one
    check(cudaMemsetAsync(f.dRout, 0xFF, (size_t) TMAX * f.D * 4, st), "poison R_out");
    check(cudaMemsetAsync(f.dlo, 0xFF, (size_t) TMAX * f.LR * 4, st), "poison lo");
    check(cudaMemsetAsync(f.drs, 0xFF, (size_t) TMAX * HC * 4, st), "poison rs");
    check(cudaMemsetAsync(f.dio, 0xFF, (size_t) TMAX * HC * 4, st), "poison inject");
    check(cudaMemsetAsync(f.dmix, 0xFF, (size_t) TMAX * f.N * 4, st), "poison mixed");
}

Outputs read(const Fixture& f, int n, cudaStream_t st) {
    check(cudaStreamSynchronize(st), "read sync");
    Outputs o;
    auto get = [&](std::vector<float>& v, const float* d, size_t per) {
        v.resize((size_t) n * per);
        check(cudaMemcpy(v.data(), d, v.size() * 4, cudaMemcpyDeviceToHost), "read back");
    };
    get(o.R, f.dRout, (size_t) f.D);
    get(o.lo, f.dlo, (size_t) f.LR);
    get(o.rs, f.drs, HC);
    get(o.io, f.dio, HC);
    get(o.mix, f.dmix, (size_t) f.N);
    return o;
}

bool same(const Outputs& a, const Outputs& b) {
    auto eq = [](const std::vector<float>& x, const std::vector<float>& y) {
        return x.size() == y.size() && std::memcmp(x.data(), y.data(), x.size() * 4) == 0;
    };
    return eq(a.R, b.R) && eq(a.lo, b.lo) && eq(a.rs, b.rs) && eq(a.io, b.io) && eq(a.mix, b.mix);
}

void release(const Fixture& f) {
    for (void* p : {(void*) f.dR, (void*) f.dRout, (void*) f.dbo, (void*) f.dinj, (void*) f.dn, (void*) f.dlo,
                    (void*) f.drs, (void*) f.dio, (void*) f.dmix, (void*) f.dxn, (void*) f.dwd, (void*) f.dwu,
                    (void*) f.dwi})
        check(cudaFree(p), "free");
}

void run_shape(int index, const char* name) {
    Q::active_shape_index_ref() = index;
    K::fused_gr_check();   // the variant production runs on this card, for this shape
    const Fixture f = make(Q::kShapes[index], 0x51u + (uint32_t) index);
    cudaStream_t st = nullptr;
    check(cudaStreamCreateWithFlags(&st, cudaStreamNonBlocking), "stream");
    for (const bool hc8 : {false, true}) {
        // the reference: every token read alone
        reset(f, st);
        for (int t = 0; t < TMAX; ++t) {
            const auto a = args(f, hc8, t, 1);
            K::fused_gr_read_multi(a.data(), 1, f.dxn + (size_t) t * f.D, st);
        }
        const Outputs alone = read(f, TMAX, st);
        bool ok = true;
        for (const int n : {K::kFusedGrMaxT + 1, 21, TMAX}) {
            reset(f, st);
            const auto a = args(f, hc8, 0, n);
            K::fused_gr_read_multi(a.data(), n, f.dxn, st);
            Outputs wide = read(f, n, st), want = alone;
            want.R.resize((size_t) n * f.D);
            want.lo.resize((size_t) n * f.LR);
            want.rs.resize((size_t) n * HC);
            want.io.resize((size_t) n * HC);
            want.mix.resize((size_t) n * f.N);
            if (!same(wide, want)) {
                std::printf("FAIL: %s %s: a %d-token window differs from one-token reads\n", name, hc8 ? "hc8" : "bf16", n);
                ok = false;
            }
        }
        // the widest window captured as a graph, as the decode windows run
        reset(f, st);
        const auto a = args(f, hc8, 0, TMAX);
        cudaGraph_t g = nullptr;
        cudaGraphExec_t ge = nullptr;
        check(cudaStreamBeginCapture(st, cudaStreamCaptureModeThreadLocal), "capture begin");
        {
            K::PdlScope pdl(true, true);   // the reads after the first wait on the one before
            K::fused_gr_read_multi(a.data(), TMAX, f.dxn, st);
        }
        check(cudaStreamEndCapture(st, &g), "capture end");
        check(cudaGraphInstantiate(&ge, g, nullptr, nullptr, 0), "instantiate");
        check(cudaGraphLaunch(ge, st), "replay");
        if (!same(read(f, TMAX, st), alone)) {
            std::printf("FAIL: %s %s: the captured %d-token window differs from one-token reads\n", name, hc8 ? "hc8" : "bf16", TMAX);
            ok = false;
        }
        check(cudaGraphExecDestroy(ge), "graph exec destroy");
        check(cudaGraphDestroy(g), "graph destroy");
        std::printf("  %-14s %-4s windows of %d, 21 and %d tokens, and a captured %d-token window: %s\n", name,
                    hc8 ? "hc8" : "bf16", K::kFusedGrMaxT + 1, TMAX, TMAX, ok ? "bitwise the one-token reads" : "FAIL");
        if (!ok) ++g_fail;
    }
    check(cudaStreamDestroy(st), "stream destroy");
    release(f);
}

}  // namespace

int main() {
    int devices = 0;
    if (cudaGetDeviceCount(&devices) != cudaSuccess || devices == 0) {
        std::printf("no GPU: skipped\n");
        return 77;
    }
    run_shape(Q::kFlashShape, "Flash-Next");
    run_shape(Q::kMoeShape, "Qwen4-MoE");
    run_shape(Q::kA3bShape, "Qwen4-35B-A3B");
    std::printf("gr_wide_window_test: %d failures\n", g_fail);
    return g_fail ? 1 : 0;
}
