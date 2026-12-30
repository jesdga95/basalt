// tests/kernels/expert_tier_fetch_rows_parity.cpp - deterministic active-path parity across ExpertTier::fetch vs
// ExpertTier::fetch_rows (with and without warm exclusion) on mixed-rate v8 STQ PAIR1 W18 experts.
//
// Runs the same CSR decode window through three opposite GPU/CPU split assignments (and a serial CPU reference),
// computing the GPU-fetched experts with exl3_expert_grouped_v8 and the remaining misses on the CPU pool via
// start_cpu_rows/finish_cpu across repeated fetch_scratch reuse cycles, verifying every output row matches.
#include "basalt/core/expert_tier.hpp"
#include "basalt/core/loader.hpp"
#include "basalt/kernels/cpu/exl3_cpu.hpp"
#include "basalt/kernels/cpu/native_expert.hpp"
#include "basalt/kernels/exl3_kernels.hpp"
#include "basalt/platform/file.hpp"

#include <cuda_runtime.h>

#include <algorithm>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstring>
#include <fstream>
#include <memory>
#include <random>
#include <string>
#include <vector>

namespace k = basalt::kernels;
namespace cpu = basalt::kernels::cpu;
using namespace basalt;

static int g_fail = 0;
#define CHECK(c)                                                              \
    do {                                                                      \
        if (!(c)) {                                                           \
            std::fprintf(stderr, "FAIL %s:%d: %s\n", __FILE__, __LINE__, #c); \
            ++g_fail;                                                         \
        }                                                                     \
    } while (0)

namespace {

constexpr int kLayers = 4, kExperts = 48, kDim = 256, kFF = 256, kT = 4, kNu = 4, kNe = 9;
constexpr float kSentinel = -1.2345e30f;

int pair1_w18(int n) { return cpu::kStqPairW18TypeBase + (n - cpu::kStqPairW18MinN) / 2; }

void put_f16(uint8_t* p, float x) {
    uint32_t u;
    std::memcpy(&u, &x, 4);
    const uint32_t s = (u >> 16) & 0x8000u;
    const int e = (int) ((u >> 23) & 0xff) - 127 + 15;
    const uint32_t m = u & 0x7fffffu;
    uint16_t h = 0;
    if (e <= 0) h = (uint16_t) s;
    else if (e >= 31) h = (uint16_t) (s | 0x7c00u);
    else h = (uint16_t) (s | ((uint32_t) e << 10) | (m >> 13));
    std::memcpy(p, &h, 2);
}

void fill_stq_blob(const k::NativeExpertLayout& lay, int h, int ff, uint8_t* dst, std::mt19937& rng) {
    const size_t vec_b = cpu::exl3_vec_bytes(h, ff);
    const size_t tr = lay.bytes - vec_b;
    for (size_t i = 0; i < tr; ++i) dst[i] = (uint8_t) rng();
    uint8_t* vp = dst + tr;
    const int vn[6] = {h, ff, h, ff, ff, h};
    std::uniform_real_distribution<float> su(0.004f, 0.02f), sv(0.6f, 1.6f);
    for (int m = 0; m < 6; ++m)
        for (int i = 0; i < vn[m]; ++i, vp += 2)
            put_f16(vp, ((rng() & 1) ? -1.f : 1.f) * (m % 2 ? sv(rng) : su(rng)));
}

struct GpuBufs {
    float *d_x = nullptr, *d_out = nullptr;
    void* d_scr = nullptr;
    unsigned long long* d_ptr = nullptr;
    int32_t *d_st = nullptr, *d_ng = nullptr, *d_dst = nullptr, *d_tok = nullptr, *d_gui = nullptr, *d_di = nullptr;
    uint32_t *d_vo = nullptr, *d_do = nullptr;
    cudaStream_t st = nullptr;

    bool init(const std::vector<float>& hx) {
        if (cudaStreamCreate(&st) != cudaSuccess) return false;
        if (cudaMalloc(&d_x, hx.size() * sizeof(float)) != cudaSuccess) return false;
        if (cudaMalloc(&d_out, (size_t) kNe * kDim * sizeof(float)) != cudaSuccess) return false;
        if (cudaMalloc(&d_scr, k::exl3_expert_scratch_bytes(kNe, kDim, kFF)) != cudaSuccess) return false;
        if (cudaMalloc(&d_ptr, (size_t) kNu * sizeof(unsigned long long)) != cudaSuccess) return false;
        if (cudaMalloc(&d_st, (size_t) (kNu + 1) * sizeof(int32_t)) != cudaSuccess) return false;
        if (cudaMalloc(&d_ng, sizeof(int32_t)) != cudaSuccess) return false;
        if (cudaMalloc(&d_dst, (size_t) kNe * sizeof(int32_t)) != cudaSuccess) return false;
        if (cudaMalloc(&d_tok, (size_t) kNe * sizeof(int32_t)) != cudaSuccess) return false;
        if (cudaMalloc(&d_gui, (size_t) kNu * sizeof(int32_t)) != cudaSuccess) return false;
        if (cudaMalloc(&d_di, (size_t) kNu * sizeof(int32_t)) != cudaSuccess) return false;
        if (cudaMalloc(&d_vo, (size_t) kNu * sizeof(uint32_t)) != cudaSuccess) return false;
        if (cudaMalloc(&d_do, (size_t) kNu * sizeof(uint32_t)) != cudaSuccess) return false;
        return cudaMemcpy(d_x, hx.data(), hx.size() * sizeof(float), cudaMemcpyHostToDevice) == cudaSuccess;
    }

    ~GpuBufs() {
        cudaFree(d_x); cudaFree(d_out); cudaFree(d_scr); cudaFree(d_ptr);
        cudaFree(d_st); cudaFree(d_ng); cudaFree(d_dst); cudaFree(d_tok);
        cudaFree(d_gui); cudaFree(d_di); cudaFree(d_vo); cudaFree(d_do);
        if (st) cudaStreamDestroy(st);
    }
};

bool run_fetched_gpu(const core::ExpertTier::Lookup& lk, const core::ExpertTierSpec::Layer& ly, const int* ids,
                     const int* start, const int* tok, const int* row, GpuBufs& g, std::vector<float>& gpu_out) {
    const size_t vec_b = cpu::exl3_vec_bytes(kDim, kFF);
    unsigned long long ptr[kNu];
    int32_t gstart[kNu + 1], dst[kNe], tok_g[kNe], gui[kNu], di[kNu];
    uint32_t vo[kNu], dn_off[kNu];
    int gu_t[kNu], d_t[kNu];
    size_t up_off[kNu];
    int ng = 0, ne = 0;
    for (int i = 0; i < kNu; ++i) {
        if (!lk.dev[i]) continue;
        const int e = ids[i];
        const int gt = ly.expert_gu_type[(size_t) e], dt = ly.expert_d_type[(size_t) e];
        const k::NativeExpertLayout lb = k::exl3_expert_layout(gt, dt, kDim, kFF);
        ptr[ng] = (unsigned long long) lk.dev[i];
        gstart[ng] = ne;
        vo[ng] = (uint32_t) (lb.bytes - vec_b);
        dn_off[ng] = (uint32_t) lb.down_off;
        gu_t[ng] = gt;
        d_t[ng] = dt;
        up_off[ng] = lb.up_off;
        for (int j = start[i]; j < start[i + 1]; ++j) {
            dst[ne] = row[j];
            tok_g[ne] = tok[j];
            ++ne;
        }
        ++ng;
    }
    if (ng == 0) return true;
    gstart[ng] = ne;
    k::Exl3RateBucket gub[kNu], db[kNu];
    int n_gu = 0, n_d = 0, gp = 0, dp = 0;
    bool dg[kNu] = {}, dd[kNu] = {};
    for (int i = 0; i < ng; ++i) {
        if (!dg[i]) {
            const int off = gp;
            for (int j = i; j < ng; ++j)
                if (!dg[j] && gu_t[j] == gu_t[i]) { dg[j] = true; gui[gp++] = j; }
            gub[n_gu++] = {gu_t[i], off, gp - off, up_off[i]};
        }
        if (!dd[i]) {
            const int off = dp;
            for (int j = i; j < ng; ++j)
                if (!dd[j] && d_t[j] == d_t[i]) { dd[j] = true; di[dp++] = j; }
            db[n_d++] = {d_t[i], off, dp - off, 0};
        }
    }
    std::vector<float> sentinel((size_t) kNe * kDim, kSentinel);
    auto cpy = [&](void* d, const void* h, size_t n) {
        return cudaMemcpyAsync(d, h, n, cudaMemcpyHostToDevice, g.st) == cudaSuccess;
    };
    if (!cpy(g.d_out, sentinel.data(), sentinel.size() * sizeof(float)) ||
        !cpy(g.d_ptr, ptr, (size_t) ng * sizeof(unsigned long long)) ||
        !cpy(g.d_st, gstart, (size_t) (ng + 1) * sizeof(int32_t)) ||
        !cpy(g.d_ng, &ng, sizeof(int32_t)) ||
        !cpy(g.d_dst, dst, (size_t) ne * sizeof(int32_t)) ||
        !cpy(g.d_tok, tok_g, (size_t) ne * sizeof(int32_t)) ||
        !cpy(g.d_vo, vo, (size_t) ng * sizeof(uint32_t)) ||
        !cpy(g.d_do, dn_off, (size_t) ng * sizeof(uint32_t)) ||
        !cpy(g.d_gui, gui, (size_t) ng * sizeof(int32_t)) ||
        !cpy(g.d_di, di, (size_t) ng * sizeof(int32_t)))
        return false;
    k::exl3_expert_grouped_v8(kDim, kFF, g.d_ptr, g.d_st, g.d_ng, g.d_dst, g.d_tok, g.d_vo, g.d_do,
                              g.d_gui, gub, n_gu, g.d_di, db, n_d, ne, g.d_x, g.d_scr, g.d_out, g.st, 0.f);
    gpu_out.resize((size_t) kNe * kDim);
    return cudaMemcpyAsync(gpu_out.data(), g.d_out, gpu_out.size() * sizeof(float), cudaMemcpyDeviceToHost, g.st) ==
               cudaSuccess &&
           cudaStreamSynchronize(g.st) == cudaSuccess;
}

void compare_outputs(const char* label, const std::vector<float>& a, const std::vector<float>& b,
                     double& max_abs_out, double& max_rel_out) {
    CHECK(a.size() == b.size());
    for (size_t r = 0; r < a.size() / kDim; ++r) {
        double sq = 0.0;
        for (int c = 0; c < kDim; ++c) {
            const float va = a[r * kDim + (size_t) c], vb = b[r * kDim + (size_t) c];
            CHECK(std::isfinite(va) && std::isfinite(vb));
            CHECK(va != kSentinel && vb != kSentinel);
            sq += (double) va * (double) va;
        }
        const double rms = std::sqrt(sq / kDim);
        const double denom = std::max(1e-3, rms);
        for (int c = 0; c < kDim; ++c) {
            const double d = std::abs((double) a[r * kDim + (size_t) c] - (double) b[r * kDim + (size_t) c]);
            max_abs_out = std::max(max_abs_out, d);
            max_rel_out = std::max(max_rel_out, d / denom);
        }
    }
    if (max_abs_out > 5e-4 || max_rel_out > 5e-3) {
        std::fprintf(stderr, "FAIL %s: max_abs=%.6g max_rel=%.6g\n", label, max_abs_out, max_rel_out);
        ++g_fail;
    }
}

}  // namespace

int main() {
    int n_dev = 0;
    if (cudaGetDeviceCount(&n_dev) != cudaSuccess || n_dev < 1) return 77;
    if (!cpu::cpu_kernels_ok()) return 77;

    const int ty_xl = pair1_w18(56), ty_sm = pair1_w18(46);
    const k::NativeExpertLayout l_xl = k::exl3_expert_layout(ty_xl, ty_xl, kDim, kFF);
    const k::NativeExpertLayout l_sm = k::exl3_expert_layout(ty_sm, ty_sm, kDim, kFF);
    CHECK(l_xl.bytes > l_sm.bytes);

    const std::string path = std::string(BASALT_TEST_TMPDIR) + "/expert_tier_fetch_rows_parity.bin";
    std::vector<uint8_t> data;
    std::vector<core::ExpertTierSpec::Layer> layers(kLayers);
    std::mt19937 rng(0x5152u);
    for (int l = 0; l < kLayers; ++l) {
        auto& ly = layers[(size_t) l];
        ly.gu_type = ty_xl;
        ly.d_type = ty_xl;
        ly.offset = data.size();
        ly.blob_bytes = l_xl.bytes;
        ly.expert_gu_type.resize(kExperts);
        ly.expert_up_type.resize(kExperts);
        ly.expert_d_type.resize(kExperts);
        ly.expert_offset.resize(kExperts);
        ly.expert_bytes.resize(kExperts);
        uint64_t rel = 0;
        for (int e = 0; e < kExperts; ++e) {
            const bool xl = (e % 8) == 0;
            const int ty = xl ? ty_xl : ty_sm;
            const k::NativeExpertLayout& lay = xl ? l_xl : l_sm;
            ly.expert_gu_type[(size_t) e] = ty;
            ly.expert_up_type[(size_t) e] = ty;
            ly.expert_d_type[(size_t) e] = ty;
            ly.expert_offset[(size_t) e] = rel;
            ly.expert_bytes[(size_t) e] = lay.bytes;
            const size_t base = data.size();
            data.resize(base + (size_t) lay.bytes);
            fill_stq_blob(lay, kDim, kFF, data.data() + base, rng);
            rel += lay.bytes;
        }
    }
    {
        std::ofstream os(path, std::ios::binary | std::ios::trunc);
        os.write(reinterpret_cast<const char*>(data.data()), (std::streamsize) data.size());
        CHECK(os.good());
    }
    const int fd = platform::open_fd_utf8(path);
    CHECK(fd >= 0);
    if (fd < 0) return 1;

    std::vector<float> hx((size_t) kT * kDim);
    std::uniform_real_distribution<float> ux(-1.f, 1.f);
    for (float& v : hx) v = ux(rng);

    float* h_rows = nullptr;
    CHECK(cudaHostAlloc(&h_rows, (size_t) kNe * kDim * sizeof(float), cudaHostAllocPortable) == cudaSuccess);

    GpuBufs g;
    CHECK(g.init(hx));

    core::ExpertTierSpec spec;
    spec.area = "basalt test";
    spec.name = "v8-fetch-rows-parity";
    spec.n_layers = kLayers;
    spec.n_expert = kExperts;
    spec.top_k = kNu;
    spec.n_embd = kDim;
    spec.n_ff = kFF;
    spec.layers = layers;
    spec.path = path;
    spec.fd = fd;
    spec.range = core::FileRange(path, 0, data.size());
    spec.diag_tier_vram = 24;
    spec.diag_tier_ram = 24;
    spec.keep_homes = true;
    spec.fetch_scratch = 2;   // fits at most 2 experts per layer (both SM+SM and XL+XL), keeping the split exact
    spec.admit_uses = 1000000;

    // 24 and 32 are XL (n=56) RAM misses with nt=4 and nt=3; 25 and 26 are SM (n=46) RAM misses with nt=1 each.
    const int32_t ids[kNu] = {24, 25, 26, 32};
    const int start[kNu + 1] = {0, 4, 5, 6, 9};
    const int tok[kNe] = {0, 1, 2, 3, 0, 1, 0, 2, 3};
    const int row[kNe] = {0, 1, 2, 3, 4, 5, 6, 7, 8};

    // Serial CPU reference for all layers x 9 entries.
    std::vector<std::vector<float>> ref_out(kLayers, std::vector<float>((size_t) kNe * kDim, kSentinel));
    for (int l = 0; l < kLayers; ++l) {
        const auto& ly = layers[(size_t) l];
        for (int i = 0; i < kNu; ++i) {
            const int e = ids[i];
            cpu::NativeFmt nf;
            std::string ferr;
            CHECK(cpu::native_fmt(ly.expert_gu_type[(size_t) e], ly.expert_d_type[(size_t) e], kDim, kFF, nf, ferr, 0.f));
            const uint8_t* blob = data.data() + ly.offset + ly.expert_offset[(size_t) e];
            std::vector<float> mid(kFF);
            for (int j = start[i]; j < start[i + 1]; ++j) {
                const float* xp[1] = {hx.data() + (size_t) tok[j] * kDim};
                const float* hp[1] = {mid.data()};
                float* fp[1] = {mid.data()};
                float* op[1] = {ref_out[(size_t) l].data() + (size_t) row[j] * kDim};
                cpu::stq_gu_rows(cpu::exl3_isa(), nf, blob, xp, 1, fp, 0, kFF);
                cpu::stq_down_rows(cpu::exl3_isa(), nf, blob, hp, 1, op, 0, kDim);
            }
        }
    }

    enum class Mode { FetchNull, FetchRows, FetchRowsWarm };
    auto run_mode = [&](Mode mode, std::vector<std::vector<float>>& out) {
        auto tier = std::make_unique<core::ExpertTier>(spec);
        core::LoadPlan plan;
        core::ExpertTier::Reserve res;
        std::string err;
        bool ok = tier->open(res, h_rows, plan, err);
        if (ok) {
            core::Loader loader;
            ok = loader.run(plan, err) && tier->attach(err);
        }
        if (!ok) std::fprintf(stderr, "open/attach failed: %s\n", err.c_str());
        CHECK(ok);
        if (!ok) return;
        out.assign(kLayers, std::vector<float>((size_t) kNe * kDim, kSentinel));
        const std::vector<int> warm = {24};
        const char* mode_label = mode == Mode::FetchNull ? "fetch_null vs serial_ref"
                               : mode == Mode::FetchRows ? "fetch_rows vs serial_ref"
                                                         : "fetch_rows_warm vs serial_ref";
        double round_abs = 0, round_rel = 0;
        // Run 3 rounds across all 4 layers (12 dispatches) to exercise fetch_scratch reuse across layers/windows.
        for (int round = 0; round < 3 && ok; ++round) {
            tier->begin_token(kT);
            for (int l = 0; l < kLayers && ok; ++l) {
                core::ExpertTier::Lookup lk;
                CHECK(tier->lookup(l, ids, kNu, lk, err));
                int nf = 0;
                if (mode == Mode::FetchNull) {
                    nf = tier->fetch(l, lk, nullptr, nullptr);
                    CHECK(nf == 2);
                    CHECK(!lk.fetched[0] && lk.fetched[1] && lk.fetched[2] && !lk.fetched[3]);
                } else if (mode == Mode::FetchRows) {
                    nf = tier->fetch_rows(l, lk, start, nullptr);
                    CHECK(nf == 2);
                    CHECK(lk.fetched[0] && !lk.fetched[1] && !lk.fetched[2] && lk.fetched[3]);
                } else {
                    nf = tier->fetch_rows(l, lk, start, &warm);
                    CHECK(nf >= 1 && nf <= 2);
                    CHECK(!lk.fetched[0] && lk.host[0] != nullptr);
                    CHECK(lk.fetched[3] && lk.dev[3] != nullptr);
                }
                std::fill_n(h_rows, (size_t) kNe * kDim, kSentinel);
                tier->start_cpu_rows(l, hx.data(), lk, start, tok, row, h_rows);
                std::vector<float> gpu_out;
                if (nf > 0) {
                    CHECK(tier->await_fetch(g.st, err));
                    CHECK(run_fetched_gpu(lk, layers[(size_t) l], ids, start, tok, row, g, gpu_out));
                    tier->release_fetch(g.st);
                }
                tier->finish_cpu();
                std::fill(out[(size_t) l].begin(), out[(size_t) l].end(), kSentinel);
                for (int i = 0; i < kNu; ++i) {
                    const float* src_base = lk.dev[i] ? gpu_out.data() : h_rows;
                    for (int j = start[i]; j < start[i + 1]; ++j) {
                        std::memcpy(out[(size_t) l].data() + (size_t) row[j] * kDim,
                                    src_base + (size_t) row[j] * kDim, (size_t) kDim * sizeof(float));
                    }
                }
                // Check every round immediately so scratch-reuse errors in rounds 0-1 cannot be masked by round 2.
                compare_outputs(mode_label, out[(size_t) l], ref_out[(size_t) l], round_abs, round_rel);
            }
        }
        tier->settle();
    };

    std::vector<std::vector<float>> out_null, out_rows, out_warm;
    run_mode(Mode::FetchNull, out_null);
    run_mode(Mode::FetchRows, out_rows);
    run_mode(Mode::FetchRowsWarm, out_warm);

    if (g_fail == 0) {
        double ab_abs = 0, ab_rel = 0, aw_abs = 0, aw_rel = 0, ref_abs = 0, ref_rel = 0;
        for (int l = 0; l < kLayers; ++l) {
            compare_outputs("fetch_null vs fetch_rows", out_null[(size_t) l], out_rows[(size_t) l], ab_abs, ab_rel);
            compare_outputs("fetch_null vs fetch_rows_warm", out_null[(size_t) l], out_warm[(size_t) l], aw_abs, aw_rel);
            compare_outputs("fetch_rows vs serial_ref", out_rows[(size_t) l], ref_out[(size_t) l], ref_abs, ref_rel);
        }
        std::printf("expert_tier_fetch_rows_parity: fetch vs fetch_rows max_abs=%.3e max_rel=%.3e | "
                    "warm max_abs=%.3e max_rel=%.3e | vs_ref max_abs=%.3e max_rel=%.3e\n",
                    ab_abs, ab_rel, aw_abs, aw_rel, ref_abs, ref_rel);
    }

    cudaFreeHost(h_rows);
    platform::close_fd(fd);
    std::printf("expert_tier_fetch_rows_parity: %s\n", g_fail ? "FAILED" : "ok");
    return g_fail ? 1 : 0;
}
