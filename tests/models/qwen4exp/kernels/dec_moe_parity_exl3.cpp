// tests/models/qwen4exp/kernels/dec_moe_parity_exl3.cpp - the decode MoE peer's EXL3 and STQ-PAIR1 product
// (dec_moe_peer_exl3.cuh, the EXL peer kernel variant) against native_expert_grouped and a double-precision CPU
// reference at Qwen4's real geometries.
#include "dec_moe_parity.hpp"

#include "basalt/kernels/cpu/exl3_cpu.hpp"
#include "basalt/kernels/exl3_kernels.hpp"
#include "basalt/kernels/f16_bits.hpp"
#include "basalt/platform/clock.hpp"

#include <algorithm>
#include <atomic>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstring>
#include <random>
#include <string>
#include <utility>
#include <vector>

namespace dec_moe_parity_test {

namespace {

namespace cpu = basalt::kernels::cpu;

inline void put_f16(uint8_t* p, float v) {
    const uint16_t b = K::f16_from_f32(v);
    std::memcpy(p, &b, 2);
}
inline double get_f16(const uint8_t* p, int i) {
    uint16_t b;
    std::memcpy(&b, p + 2 * i, 2);
    return (double) K::f32_from_f16(b);
}

// The reference: the trellis decoded to inner matrices (exl3_cpu's dequantizer), then H (inner (H (suh * x))) * svh
// and the SwiGLU expert in double.
void hadamard_d(double* v, int n) {
    for (int b0 = 0; b0 < n; b0 += 128) {
        for (int len = 1; len < 128; len <<= 1)
            for (int i = 0; i < 128; i += len << 1)
                for (int j = i; j < i + len; ++j) {
                    const double a = v[b0 + j], c = v[b0 + j + len];
                    v[b0 + j] = a + c;
                    v[b0 + j + len] = a - c;
                }
        for (int i = 0; i < 128; ++i) v[b0 + i] /= std::sqrt(128.0);
    }
}
void matrix_d(const std::vector<float>& inner, const uint8_t* suh, const uint8_t* svh, int n_in, int n_out,
              const double* x, double* y) {
    std::vector<double> xr((size_t) n_in);
    for (int i = 0; i < n_in; ++i) xr[(size_t) i] = x[i] * get_f16(suh, i);
    hadamard_d(xr.data(), n_in);
    for (int r = 0; r < n_out; ++r) {
        double s = 0;
        const float* w = inner.data() + (size_t) r * n_in;
        for (int i = 0; i < n_in; ++i) s += (double) w[i] * xr[(size_t) i];
        y[r] = s;
    }
    hadamard_d(y, n_out);
    for (int r = 0; r < n_out; ++r) y[r] *= get_f16(svh, r);
}

struct Ref {
    int H = 0, FF = 0;
    std::vector<float> g, u, d;
    void decode(int gt, int dt, const uint8_t* blob, size_t up_off, size_t down_off) {
        g.assign((size_t) H * FF, 0.f);
        u.assign((size_t) H * FF, 0.f);
        d.assign((size_t) H * FF, 0.f);
        if (cpu::stq_pair_supported(gt)) {
            cpu::stq_dequant_inner(gt, blob, H, FF, g.data());
            cpu::stq_dequant_inner(gt, blob + up_off, H, FF, u.data());
            cpu::stq_dequant_inner(dt, blob + down_off, FF, H, d.data());
        } else {
            cpu::exl3_dequant_inner(gt, blob, H, FF, g.data());
            cpu::exl3_dequant_inner(gt, blob + up_off, H, FF, u.data());
            cpu::exl3_dequant_inner(dt, blob + down_off, FF, H, d.data());
        }
    }
    void run(const uint8_t* blob, size_t vec_off, const float* x, double* y) const {
        const uint8_t* v = blob + vec_off;
        std::vector<double> xd(x, x + H), gg((size_t) FF), uu((size_t) FF), hh((size_t) FF);
        matrix_d(g, v, v + 2 * H, H, FF, xd.data(), gg.data());
        matrix_d(u, v + 2 * (H + FF), v + 2 * (2 * H + FF), H, FF, xd.data(), uu.data());
        for (int r = 0; r < FF; ++r) hh[(size_t) r] = gg[(size_t) r] / (1.0 + std::exp(-gg[(size_t) r])) * uu[(size_t) r];
        matrix_d(d, v + 4 * (H + FF), v + 4 * (H + FF) + 2 * FF, FF, H, hh.data(), y);
    }
};

// Any bit stream is a valid trellis; signed vectors, suh small and svh near 1, as in real packs.
std::vector<uint8_t> exl3_blobs(const K::NativeExpertLayout& L, int nx, std::mt19937& rng) {
    const int H = (int) L.n_embd, FF = (int) L.n_ff;
    const size_t vecb = cpu::exl3_vec_bytes(H, FF);
    const size_t tr = L.bytes - vecb;
    std::vector<uint8_t> b((size_t) nx * L.bytes);
    std::uniform_real_distribution<float> su(0.004f, 0.02f), sv(0.6f, 1.6f);
    for (int x = 0; x < nx; ++x) {
        uint8_t* p = b.data() + (size_t) x * L.bytes;
        for (size_t i = 0; i < tr; ++i) p[i] = (uint8_t) rng();
        uint8_t* v = p + tr;
        const int n[6] = {H, FF, H, FF, FF, H};
        for (int m = 0; m < 6; ++m)
            for (int i = 0; i < n[m]; ++i, v += 2) put_f16(v, ((rng() & 1) ? -1.f : 1.f) * (m % 2 ? sv(rng) : su(rng)));
    }
    return b;
}

struct Err { double max_abs = 0, rel = 0, max_rel = 0; size_t nonfinite = 0; };
Err err_of(const float* got, const double* ref, size_t n) {
    Err e;
    double s = 0, dsum = 0;
    for (size_t i = 0; i < n; ++i) dsum += std::fabs(ref[i]);
    const double floor_ = 0.05 * dsum / (double) n + 1e-30;
    for (size_t i = 0; i < n; ++i) {
        if (!std::isfinite(got[i])) { ++e.nonfinite; continue; }
        const double diff = std::fabs((double) got[i] - ref[i]);
        e.max_abs = std::max(e.max_abs, diff);
        e.max_rel = std::max(e.max_rel, diff / std::max(std::fabs(ref[i]), floor_));
        s += diff;
    }
    e.rel = s / (dsum + 1e-30);
    return e;
}
bool err_ok(const Err& e) { return e.nonfinite == 0 && e.rel < 1e-4 && e.max_rel < 1e-3; }

// One grouped case: groups of (blob index, its entries' token ids), T tokens, K routed slots a token.
struct Spec {
    int T = 0, K = 0;
    std::vector<std::pair<int, std::vector<int>>> groups;
};

struct RingFiles {
    std::vector<int32_t> ids, kind, tok_of_entry, dst_tid, entry_expert, entry_token;
    int n = 0, n_tok = 0, ne = 0;
};

// Lays the spec's peer entries into ring entry tids: the nxt free slot of each token, kind 2; the rest kind 0.
RingFiles lay_ring(const Spec& sp, int ne_experts) {
    RingFiles r;
    r.n = sp.T * sp.K;
    r.n_tok = sp.T;
    r.ids.assign((size_t) r.n, 0);
    r.kind.assign((size_t) r.n, 0);
    std::vector<int> used((size_t) sp.T, 0);
    for (const auto& g : sp.groups)
        for (int t : g.second) {
            const int tid = t * sp.K + used[(size_t) t]++;
            if (used[(size_t) t] > sp.K) { std::fprintf(stderr, "test spec: token %d routes too many peer experts\n", t); std::exit(2); }
            r.ids[(size_t) tid] = g.first;
            r.kind[(size_t) tid] = 2;
            r.dst_tid.push_back(tid);
            r.tok_of_entry.push_back(t);
            r.entry_expert.push_back(g.first);
            r.entry_token.push_back(t);
            ++r.ne;
        }
    for (int i = 0; i < r.n; ++i)
        if (r.kind[(size_t) i] == 0) r.ids[(size_t) i] = (i % std::max(1, ne_experts));
    return r;
}


// Direct peer window (no route kernel): the host writes the ring, the peer kernel computes a ring on `dev`.
// Returns the rows at the peer entries' tids in `out` (device -> host).
bool run_direct_window(int dev, int H, int FF, int n_expert, const K::NativeExpertLayout& L,
                       const std::vector<uint8_t>& blobs_host, const float* x_host, const RingFiles& ring,
                       std::vector<float>& rows_host, int steps = 1, bool bench = false, bool warm = false) {
    const int nx = n_expert;
    cudaStream_t s;
    ck(cudaSetDevice(dev), "direct window dev");
    int sms = 0, coop = 0;
    ck(cudaDeviceGetAttribute(&sms, cudaDevAttrMultiProcessorCount, dev), "sms");
    ck(cudaDeviceGetAttribute(&coop, cudaDevAttrCooperativeLaunch, dev), "coop");
    (void) sms; (void) coop;
    ck(cudaStreamCreateWithFlags(&s, cudaStreamNonBlocking), "stream");
    uint8_t* d_blobs = dmal<uint8_t>(blobs_host.size());
    ck(cudaMemcpy(d_blobs, blobs_host.data(), blobs_host.size(), cudaMemcpyHostToDevice), "blobs");
    float* d_x = dmal<float>((size_t) ring.n_tok * H);
    ck(cudaMemcpy(d_x, x_host, (size_t) ring.n_tok * H * 4, cudaMemcpyHostToDevice), "x");
    const size_t xq_stride = (size_t) ring.n_tok * (H / 32) * 36;
    void* d_scr = dmal<uint8_t>(K::native_expert_scratch_bytes(L, K::kDmCap));
    float* d_out = dmal<float>((size_t) K::kDmCap * H);
    std::vector<unsigned long long> ptab((size_t) 2 * n_expert, 0ull);
    for (int e = 0; e < nx; ++e) {
        ptab[(size_t) e] = (unsigned long long) (d_blobs + (size_t) e * L.bytes);
        ptab[(size_t) n_expert + e] = ptab[(size_t) e];
    }
    unsigned long long* d_ptab = dmal<unsigned long long>(ptab.size());
    ck(cudaMemcpy(d_ptab, ptab.data(), ptab.size() * 8, cudaMemcpyHostToDevice), "ptab");
    std::vector<K::NativeExpertLayout> lays(4, L);
    K::NativeExpertLayout* d_lay = dmal<K::NativeExpertLayout>(lays.size());
    ck(cudaMemcpy(d_lay, lays.data(), lays.size() * sizeof(L), cudaMemcpyHostToDevice), "lay");
    void* pscr = dmal<uint8_t>(K::dec_moe_peer_scratch_bytes(H, FF, true));
    unsigned int* parr = dmal<unsigned int>(16);
    int8_t* d_rq = nullptr;
    float* d_rs = nullptr;
    if (warm) {
        std::vector<int8_t> rq((size_t) 2 * n_expert * H);
        std::vector<float> rs((size_t) 2 * n_expert * (H / 32), 1e-3f);
        for (size_t i = 0; i < rq.size(); ++i) rq[i] = (int8_t) (1 + (i % 63));
        d_rq = dmal<int8_t>(rq.size());
        d_rs = dmal<float>(rs.size());
        ck(cudaMemcpy(d_rq, rq.data(), rq.size(), cudaMemcpyHostToDevice), "rq");
        ck(cudaMemcpy(d_rs, rs.data(), rs.size() * 4, cudaMemcpyHostToDevice), "rs");
    }

    // mapped ring files for the peer
    K::DmRing* h_rings = hmap<K::DmRing>((size_t) std::max(1, steps));
    uint8_t* h_xq = hmap<uint8_t>(xq_stride);
    float* h_xf = hmap<float>((size_t) std::max(1, steps) * (size_t) ring.n_tok * H);
    float* h_rows = hmap<float>((size_t) K::kDmCap * H);
    uint32_t* h_words = hmap<uint32_t>(64);
    uint32_t* h_diag = hmap<uint32_t>(K::kDmDiagWords);
    unsigned long long* h_stage = hmap<unsigned long long>((size_t) std::max(1, steps) * 16);
    for (int st = 0; st < steps; ++st) {
        K::DmRing& R = h_rings[st];
        R.n_tok = ring.n_tok; R.layer = 0; R.n_vram = 0; R.n_peer = ring.ne; R.n_cpu = 0;
        for (int i = 0; i < ring.n; ++i) { R.ids[i] = ring.ids[(size_t) i]; R.kind[i] = ring.kind[(size_t) i]; }
    }
    for (int st = 0; st < std::max(1, steps); ++st)
        std::memcpy(h_xf + (size_t) st * ring.n_tok * H, x_host, (size_t) ring.n_tok * H * 4);
    std::atomic_thread_fence(std::memory_order_seq_cst);

    const int pblocks = K::dec_moe_peer_blocks(false, false, true);
    if (pblocks <= 0) { std::printf("  EXL3 peer: the peer kernel cannot run on device %d\n", dev); return false; }
    if (bench) std::printf("  (peer device %d, %d blocks)\n", dev, pblocks);
    ck(cudaMemsetAsync(parr, 0, 64, s), "arrive");
    K::DmPeerArgs pa;
    pa.rings_m = h_rings; pa.xq_m = h_xq; pa.xq_stride = xq_stride;
    pa.xf_m = (const uint8_t*) h_xf; pa.xf_stride = (size_t) ring.n_tok * H * 4;
    pa.seq_m = h_words + 16; pa.done_m = h_words + 32; pa.rows_m = h_rows;
    pa.ptr = d_ptab; pa.lay = d_lay; pa.n_expert = n_expert; pa.k = ring.n / ring.n_tok;
    pa.n_embd = H; pa.n_ff = FF; pa.steps = steps; pa.scratch = pscr; pa.arrive = parr; pa.diag_m = h_diag;
    pa.stage_stamps_m = steps > 1 ? h_stage : nullptr;
    if (warm) { pa.rq = d_rq; pa.rs = d_rs; }
    if (!K::dec_moe_peer_launch(pa, pblocks, s, false, true)) { std::printf("  EXL3 peer launch failed\n"); return false; }

    double ring_us = 0;
    if (steps == 1) {
        std::atomic_thread_fence(std::memory_order_seq_cst);
        *(volatile uint32_t*) (h_words + 16) = 1u | ((uint32_t) ring.n_tok << 16) | (1u << 28) | (1u << 27);
        const auto t0 = std::chrono::steady_clock::now();
        while (*(volatile uint32_t*) (h_words + 32) < 1u) {
            if (std::chrono::duration<double>(std::chrono::steady_clock::now() - t0).count() > 10.0) {
                std::printf("  EXL3 peer window timed out; diag %s\n", K::dec_moe_peer_diag(h_diag).c_str());
                cudaStreamSynchronize(s);
                return false;
            }
        }
    } else {
        std::vector<double> rt;
        for (int r = 0; r < steps; ++r) {
            const auto t0 = std::chrono::steady_clock::now();
            *(volatile uint32_t*) (h_words + 16) = ((uint32_t) r + 1u) | ((uint32_t) ring.n_tok << 16) | (1u << 28) | (1u << 27);
            while (*(volatile uint32_t*) (h_words + 32) < (uint32_t) r + 1u) {}
            rt.push_back(std::chrono::duration<double, std::micro>(std::chrono::steady_clock::now() - t0).count());
        }
        std::sort(rt.begin() + 1, rt.end());
        ring_us = rt.empty() ? 0.0 : rt[rt.size() / 2];
    }
    ck(cudaStreamSynchronize(s), "direct window sync");
    const std::string ab = K::dec_moe_peer_diag(h_diag);
    if (!ab.empty()) { std::printf("  EXL3 peer window aborted: %s\n", ab.c_str()); return false; }

    // native grouped reference on the same device, same blobs and x
    int n_groups_actual = 0;
    {
        Groups G;
        std::vector<uint8_t> seen((size_t) n_expert, 0);
        for (int i = 0; i < ring.n; ++i) {
            if (ring.kind[(size_t) i] != 2 || seen[(size_t) ring.ids[(size_t) i]]) continue;
            const int e = ring.ids[(size_t) i];
            seen[(size_t) e] = 1;
            G.ptr.push_back((unsigned long long) (d_blobs + (size_t) e * L.bytes));
            G.start.push_back((int32_t) G.dst.size());
            for (int j = i; j < ring.n; ++j)
                if (ring.kind[(size_t) j] == 2 && ring.ids[(size_t) j] == e) {
                    G.dst.push_back(j);
                    G.tok.push_back(j / (ring.n / ring.n_tok));
                }
        }
        G.start.push_back((int32_t) G.dst.size());
        n_groups_actual = (int) G.ptr.size();
        G.upload();
        K::exl3_expert_grouped(L, G.d_ptr, G.d_start, G.d_n, G.d_dst, G.d_tok, K::kDmCap, K::kDmCap, d_x, d_scr,
                               d_out, s, 0);
        ck(cudaStreamSynchronize(s), "native grouped");
    }
    std::vector<float> nat = down(d_out, (size_t) K::kDmCap * H);
    rows_host.assign((size_t) K::kDmCap * H, 0.f);
    std::memcpy(rows_host.data(), h_rows, rows_host.size() * 4);
    if (bench) {
        const double bytes = (double) L.bytes;
        const double entries = (double) ring.ne;
        const double flops = 3.0 * 2.0 * (double) H * (double) FF * entries;
        const double us = ring_us;
        std::printf("  microbench EXL3 peer ring (%s, %d entries of %d expert%s): %.1f us/ring, %.1f GB/s expert bytes, %.2f TFLOP/s\n",
                    cpu::stq_pair_supported(L.gu_type) ? "PAIR1" : "EXL3",
                    (int) entries, n_groups_actual, n_groups_actual == 1 ? "" : "s", us, us > 0 ? bytes / us / 1e3 : 0.0,
                    us > 0 ? flops / us / 1e6 : 0.0);
        if (steps > 1) {
            double ph[9] = {};
            for (int st = 1; st < steps; ++st) {
                const unsigned long long* q = h_stage + (size_t) st * 16;
                ph[0] += (double) (q[8] - q[7]) / 1e3 / (steps - 1);
                ph[1] += (double) (q[9] - q[8]) / 1e3 / (steps - 1);
                ph[2] += (double) (q[0] - q[9]) / 1e3 / (steps - 1);
                for (int i = 0; i < 6; ++i)
                    ph[3 + i] += (double) (q[i + 1] - q[i]) / 1e3 / (steps - 1);
            }
            std::printf("    phases us: wait+header %.1f xfcopy+group %.1f grouptail %.1f pre-sync %.1f in %.1f gate/up %.1f mid %.1f "
                        "down %.1f out %.1f\n", ph[0], ph[1], ph[2], ph[3], ph[4], ph[5], ph[6], ph[7], ph[8]);
        }
    }
    // bitwise vs native, and error vs the double reference
    size_t ndiff = 0;
    for (int i = 0; i < ring.n; ++i) {
        if (ring.kind[(size_t) i] != 2) continue;
        for (int c = 0; c < H; ++c)
            ndiff += std::memcmp(&rows_host[(size_t) i * H + c], &nat[(size_t) i * H + c], 4) != 0;
    }
    report("EXL3 peer rows vs native_expert_grouped", 0, ndiff, (size_t) ring.ne * H);
    return true;
}

// Runs the double reference over a direct-window result.
void check_cpu_ref(int H, int FF, const K::NativeExpertLayout& L, const std::vector<uint8_t>& blobs_host,
                   const float* x_host, const RingFiles& ring, const std::vector<float>& rows_host, const char* what) {
    const size_t vec_off = L.bytes - cpu::exl3_vec_bytes(H, FF);
    // decode each distinct expert once
    std::vector<Ref> by_exp;
    std::vector<int> idx_of((size_t) 4096, -1);
    for (int i = 0; i < ring.n; ++i) {
        if (ring.kind[(size_t) i] != 2) continue;
        const int e = ring.ids[(size_t) i];
        if (e < 0 || e >= (int) idx_of.size()) continue;
        if (idx_of[(size_t) e] < 0) {
            idx_of[(size_t) e] = (int) by_exp.size();
            by_exp.push_back(Ref{H, FF, {}, {}, {}});
            by_exp.back().decode(L.gu_type, L.d_type, blobs_host.data() + (size_t) e * L.bytes, L.up_off, L.down_off);
        }
    }
    Err worst;
    size_t nonfinite = 0;
    for (int i = 0; i < ring.n; ++i) {
        if (ring.kind[(size_t) i] != 2) continue;
        const int e = ring.ids[(size_t) i];
        if (e < 0 || e >= (int) idx_of.size() || idx_of[(size_t) e] < 0) continue;
        const int t = i / (ring.n / ring.n_tok);
        std::vector<double> y((size_t) H, 0.0);
        by_exp[(size_t) idx_of[(size_t) e]].run(blobs_host.data() + (size_t) e * L.bytes, vec_off,
                                                x_host + (size_t) t * H, y.data());
        const Err er = err_of(&rows_host[(size_t) i * H], y.data(), (size_t) H);
        worst.max_abs = std::max(worst.max_abs, er.max_abs);
        worst.rel = std::max(worst.rel, er.rel);
        worst.max_rel = std::max(worst.max_rel, er.max_rel);
        nonfinite += er.nonfinite;
    }
    worst.nonfinite = nonfinite;
    const bool ok = err_ok(worst);
    std::printf("  %s vs CPU double: max abs %.3e rel %.3e max element rel %.3e, %zu non-finite %s\n", what,
                worst.max_abs, worst.rel, worst.max_rel, worst.nonfinite, ok ? "ok" : "FAIL");
    if (!ok) ++g_fail;
}

// One direct-window case at a geometry and rate: checks bitwise against native and against the CPU reference.
void one_case(int dev, const char* lab, int H, int FF, int gt, int dt, int T, int K, const Spec& sp, int n_expert,
              std::mt19937& rng) {
    (void) K;
    const auto L = K::native_expert_layout(gt, dt, H, FF);
    const auto blobs = exl3_blobs(L, n_expert, rng);
    std::normal_distribution<float> nd(0.f, 1.f);
    std::vector<float> x((size_t) T * H);
    for (auto& v : x) v = nd(rng);
    for (int t = 0; t < T; ++t) x[(size_t) t * H + (H / 3)] = 8.f + (float) t;
    const RingFiles ring = lay_ring(sp, n_expert);
    std::vector<float> rows;
    if (!run_direct_window(dev, H, FF, n_expert, L, blobs, x.data(), ring, rows)) { ++g_fail; return; }
    check_cpu_ref(H, FF, L, blobs, x.data(), ring, rows, lab);
}

}  // namespace

void exl3_peer_checks(bool bench) {
    (void) bench;
    int ndev = 0;
    ck(cudaGetDeviceCount(&ndev), "device count");
    std::printf("EXL3 peer parity: %d device(s)\n", ndev);
    std::mt19937 rng(0xE713);
    const auto exl3_type = [](int k2) { return cpu::kExl3TypeBase + k2; };
    const auto pair_type = [](int n) { return cpu::stq_pair_type_from_n(n); };
    const auto pair_w18_type = [](int n) { return cpu::kStqPairW18TypeBase + (n - cpu::kStqPairW18MinN) / 2; };

    const int dev = 0;   // the peer kernel runs on the card it is given; device 0 is always present
    // A3B geometry (2048 x 512): the packed EXL3 6-bit rate, a narrow and a wide pair rate, and the other mul1 rates
    {
        const int H = 2048, FF = 512;
        auto spec3 = [] {
            Spec s;
            s.T = 3; s.K = 8;
            s.groups = {{0, {0, 1, 2}}, {1, {0, 1}}, {2, {0}}};
            return s;
        };
        for (int k2 : {2, 3, 4, 5, 6, 7, 8, 10, 12, 14, 16}) {
            char lab[64];
            std::snprintf(lab, sizeof lab, "EXL3 k2=%d 2048x512", k2);
            one_case(dev, lab, H, FF, exl3_type(k2), exl3_type(k2), 3, 8, spec3(), 4, rng);
        }
        for (int n : {16, 18, 20, 22, 24, 26, 28, 30, 32, 34, 36, 38, 40, 42, 44, 46, 48, 50, 52, 54, 56, 58, 60, 62, 64}) {
            char lab[64];
            std::snprintf(lab, sizeof lab, "PAIR1 W16 n=%d 2048x512", n);
            one_case(dev, lab, H, FF, pair_type(n), pair_type(n), 3, 8, spec3(), 4, rng);
        }
        for (int n : {44, 46, 48, 50, 52, 54, 56, 58, 60, 62, 64}) {
            char lab[64];
            std::snprintf(lab, sizeof lab, "PAIR1 W18 n=%d 2048x512", n);
            one_case(dev, lab, H, FF, pair_w18_type(n), pair_w18_type(n), 3, 8, spec3(), 4, rng);
        }
        one_case(dev, "PAIR1 W16 n=40 / W18 n=48 2048x512", H, FF, pair_type(40), pair_w18_type(48), 3, 8,
                 spec3(), 4, rng);
        // a wide group: one expert with 32 entries (four chunks of 8), T = 32
        {
            Spec s;
            s.T = 32; s.K = 8;
            std::vector<int> toks;
            for (int t = 0; t < 32; ++t) toks.push_back(t);
            s.groups = {{0, toks}};
            const int gt = exl3_type(12), dt = exl3_type(12);
            const auto L = K::native_expert_layout(gt, dt, H, FF);
            const auto blobs = exl3_blobs(L, 4, rng);
            std::normal_distribution<float> nd(0.f, 1.f);
            std::vector<float> x((size_t) 32 * H);
            for (auto& v : x) v = nd(rng);
            const RingFiles ring = lay_ring(s, 4);
            std::vector<float> rows;
            if (!run_direct_window(dev, H, FF, 4, L, blobs, x.data(), ring, rows)) ++g_fail;
            check_cpu_ref(H, FF, L, blobs, x.data(), ring, rows, "EXL3 k2=12 2048x512 group of 32");
        }
    }
    // experts wider than 512, whose down rows run one band an item: Flash-Next's geometry (2560 x 640: five warps a row) at every
    // rate, and rows of 8 and 9 input blocks (four warps and two bands for PAIR1, eight warps)
    {
        Spec s;
        s.T = 3; s.K = 8;
        s.groups = {{0, {0, 1, 2}}, {1, {0, 1}}, {2, {0}}};
        const auto wide = [&](const char* family, int rate, int type, int H, int FF) {
            char lab[64];
            std::snprintf(lab, sizeof lab, "%s %d %dx%d", family, rate, H, FF);
            one_case(dev, lab, H, FF, type, type, 3, 8, s, 4, rng);
        };
        for (int k2 : {2, 3, 4, 5, 6, 7, 8, 10, 12, 14, 16}) wide("EXL3 k2", k2, exl3_type(k2), 2560, 640);
        for (int n = 16; n <= 64; n += 2) wide("PAIR1 W16 n", n, pair_type(n), 2560, 640);
        for (int n = 44; n <= 64; n += 2) wide("PAIR1 W18 n", n, pair_w18_type(n), 2560, 640);
        for (int FF : {1024, 1152}) {
            wide("EXL3 k2", 12, exl3_type(12), 2048, FF);
            wide("PAIR1 W16 n", 40, pair_type(40), 2048, FF);
            wide("PAIR1 W18 n", 64, pair_w18_type(64), 2048, FF);
        }
    }
    // a wide group at 2560 x 640 as well (the NWARP=5 wide path)
    {
        const int H = 2560, FF = 640;
        Spec s;
        s.T = 12; s.K = 8;
        std::vector<int> toks;
        for (int t = 0; t < 12; ++t) toks.push_back(t);
        s.groups = {{0, toks}, {1, {0, 1, 2}}};
        one_case(dev, "EXL3 k2=12 2560x640 group of 12", H, FF, exl3_type(12), exl3_type(12), 12, 8, s, 4, rng);
    }
    // batching independence: a token's row alone and in a group of 3 are the same bits
    {
        const int H = 2048, FF = 512;
        const int gt = exl3_type(12), dt = exl3_type(12);
        const auto L = K::native_expert_layout(gt, dt, H, FF);
        const auto blobs = exl3_blobs(L, 4, rng);
        std::normal_distribution<float> nd(0.f, 1.f);
        std::vector<float> x((size_t) 3 * H);
        for (auto& v : x) v = nd(rng);
        Spec one;
        one.T = 3; one.K = 8; one.groups = {{0, {1}}};
        RingFiles r1 = lay_ring(one, 4);
        Spec many;
        many.T = 3; many.K = 8; many.groups = {{0, {0, 1, 2}}, {1, {0, 1}}};
        RingFiles r2 = lay_ring(many, 4);
        std::vector<float> a, b;
        if (run_direct_window(dev, H, FF, 4, L, blobs, x.data(), r1, a) && run_direct_window(dev, H, FF, 4, L, blobs, x.data(), r2, b)) {
            const int t1 = r1.dst_tid.empty() ? 0 : r1.dst_tid[0];
            const int t2 = [&] { for (size_t i = 0; i < r2.dst_tid.size(); ++i) if (r2.entry_expert[i] == 0 && r2.entry_token[i] == 1) return r2.dst_tid[i]; return 0; }();
            size_t d = 0;
            for (int c = 0; c < H; ++c) d += std::memcmp(&a[(size_t) t1 * H + c], &b[(size_t) t2 * H + c], 4) != 0;
            report("EXL3 peer row alone vs in a group", 0, d, (size_t) H);
        } else ++g_fail;
    }
    // microbench: one expert of 8 entries at 2048 x 512, 32 rings back to back in one window
    {
        const int H = 2048, FF = 512;
        const int gt = exl3_type(12), dt = exl3_type(12);
        const auto L = K::native_expert_layout(gt, dt, H, FF);
        const auto blobs = exl3_blobs(L, 4, rng);
        std::normal_distribution<float> nd(0.f, 1.f);
        std::vector<float> x((size_t) 8 * H);
        for (auto& v : x) v = nd(rng);
        Spec s;
        s.T = 8; s.K = 8;
        std::vector<int> toks;
        for (int t = 0; t < 8; ++t) toks.push_back(t);
        s.groups = {{0, toks}};
        const RingFiles ring = lay_ring(s, 4);
        std::vector<float> rows;
        const int bench_dev = ndev >= 2 ? 1 : dev;   // the peer card where one exists
        run_direct_window(bench_dev, H, FF, 4, L, blobs, x.data(), ring, rows, 32, true);
        // the same ring's parts: one expert one entry with one token's rows (the fixed ring cost), then four experts
        Spec s1;
        s1.T = 1; s1.K = 8; s1.groups = {{0, {0}}};
        const auto ring1 = lay_ring(s1, 4);
        std::vector<float> x1(x.begin(), x.begin() + H);
        run_direct_window(bench_dev, H, FF, 4, L, blobs, x1.data(), ring1, rows, 32, true);
        Spec s4;
        s4.T = 1; s4.K = 8; s4.groups = {{0, {0}}, {1, {0}}, {2, {0}}, {3, {0}}};
        const auto ring4 = lay_ring(s4, 4);
        run_direct_window(bench_dev, H, FF, 4, L, blobs, x1.data(), ring4, rows, 32, true);
        Spec s4t;
        s4t.T = 4; s4t.K = 8; s4t.groups = {{0, {0}}};
        const auto ring4t = lay_ring(s4t, 4);
        std::vector<float> x4(x.begin(), x.begin() + 4 * H);
        run_direct_window(bench_dev, H, FF, 4, L, blobs, x4.data(), ring4t, rows, 32, true);
        Spec s4x4;
        s4x4.T = 4; s4x4.K = 8; s4x4.groups = {{0, {0}}, {1, {1}}, {2, {2}}, {3, {3}}};
        const auto ring4x4 = lay_ring(s4x4, 4);
        run_direct_window(bench_dev, H, FF, 4, L, blobs, x4.data(), ring4x4, rows, 32, true);
    }
    // route kernel -> peer window on two cards (the device-planned tail's publication of float rows)
    if (ndev >= 2) {
        const int H = 2048, FF = 512, T = 3, K = 8, n = T * K;
        const int gt = exl3_type(12), dt = exl3_type(12);
        const auto L = K::native_expert_layout(gt, dt, H, FF);
        const int NX = 8, NE = 8;
        const auto blobs = exl3_blobs(L, NX, rng);
        std::normal_distribution<float> nd(0.f, 1.f);
        std::vector<float> x((size_t) T * H);
        for (auto& v : x) v = nd(rng);
        ck(cudaSetDevice(1), "dev1");
        uint8_t* b1 = dmal<uint8_t>(blobs.size());
        ck(cudaMemcpy(b1, blobs.data(), blobs.size(), cudaMemcpyHostToDevice), "blobs1");
        unsigned long long* ptab1 = dmal<unsigned long long>(NE);
        std::vector<unsigned long long> pt((size_t) NE, 0ull);
        for (int e = 0; e < NX; ++e) pt[(size_t) e] = (unsigned long long) (b1 + (size_t) e * L.bytes);
        ck(cudaMemcpy(ptab1, pt.data(), pt.size() * 8, cudaMemcpyHostToDevice), "ptab1");
        std::vector<K::NativeExpertLayout> lays4(4, L);
        K::NativeExpertLayout* d_lay1 = dmal<K::NativeExpertLayout>(4);
        ck(cudaMemcpy(d_lay1, lays4.data(), 4 * sizeof(L), cudaMemcpyHostToDevice), "lay1");
        void* pscr = dmal<uint8_t>(K::dec_moe_peer_scratch_bytes(H, FF, true));
        unsigned int* parr = dmal<unsigned int>(16);
        cudaStream_t s1;
        ck(cudaStreamCreateWithFlags(&s1, cudaStreamNonBlocking), "s1");
        ck(cudaSetDevice(0), "dev0");
        uint8_t* b0 = dmal<uint8_t>(blobs.size());
        ck(cudaMemcpy(b0, blobs.data(), blobs.size(), cudaMemcpyHostToDevice), "blobs0");
        float* d_x = dmal<float>((size_t) T * H);
        ck(cudaMemcpy(d_x, x.data(), x.size() * 4, cudaMemcpyHostToDevice), "x0");
        // residency: experts 0..NX-1 on both cards (same blobs); ids mix
        std::vector<int32_t> res0(NE), res1(NE);
        for (int e = 0; e < NE; ++e) {
            res0[e] = e < 2 ? e : -1;
            res1[e] = e >= 2 ? e : -1;
        }
        int32_t* d_res0 = dmal<int32_t>(NE);
        int32_t* d_res1 = dmal<int32_t>(NE);
        ck(cudaMemcpy(d_res0, res0.data(), NE * 4, cudaMemcpyHostToDevice), "res0");
        ck(cudaMemcpy(d_res1, res1.data(), NE * 4, cudaMemcpyHostToDevice), "res1");
        // ids: token t routes to peer experts 2,3,4,5 in slots, plus CUDA0 experts 0,1
        std::vector<int32_t> ids((size_t) n);
        for (int t = 0; t < T; ++t)
            for (int j = 0; j < K; ++j) ids[(size_t) (t * K + j)] = (j < 3) ? (2 + (t + j) % NX) : (j % 2);
        int32_t* d_ids = dmal<int32_t>(n);
        ck(cudaMemcpy(d_ids, ids.data(), (size_t) n * 4, cudaMemcpyHostToDevice), "ids");
        K::DmPlan* d_plan = dmal<K::DmPlan>(1);
        void* d_xq = dmal<uint8_t>((size_t) T * (H / 32) * 36);
        unsigned int* d_ctr = dmal<unsigned int>(4);
        K::DmRing* h_rings = hmap<K::DmRing>(1);
        float* h_x = hmap<float>((size_t) T * H);
        uint8_t* h_xq = hmap<uint8_t>((size_t) T * (H / 32) * 36);
        uint32_t* h_words = hmap<uint32_t>(64);
        float* h_peer = hmap<float>((size_t) K::kDmCap * H);
        uint32_t* h_diag = hmap<uint32_t>(K::kDmDiagWords);
        const size_t xq_stride = (size_t) T * (H / 32) * 36;
        // peer window first (waits for the route's doorbell)
        std::memset(h_words, 0, 256);
        std::memset(h_diag, 0, K::kDmDiagWords * 4);
        ck(cudaSetDevice(1), "dev1");
        const int pblocks = K::dec_moe_peer_blocks(false, false, true);
        ck(cudaMemsetAsync(parr, 0, 64, s1), "arrive");
        K::DmPeerArgs pa;
        pa.rings_m = h_rings; pa.xq_m = h_xq; pa.xq_stride = xq_stride;
        pa.xf_m = (const uint8_t*) h_x; pa.xf_stride = (size_t) T * H * 4;
        pa.seq_m = h_words + 16; pa.done_m = h_words + 32; pa.rows_m = h_peer;
        pa.ptr = ptab1; pa.lay = d_lay1; pa.n_expert = NE; pa.k = K; pa.n_embd = H; pa.n_ff = FF;
        pa.steps = 1; pa.scratch = pscr; pa.arrive = parr; pa.diag_m = h_diag;
        if (!K::dec_moe_peer_launch(pa, pblocks, s1, false, true)) ++g_fail;
        ck(cudaSetDevice(0), "dev0");
        K::DmRouteArgs ra;
        ra.ids = d_ids; ra.x = d_x; ra.n_tok = T; ra.k = K; ra.n_embd = H; ra.n_expert = NE; ra.layer = 0;
        ra.res0 = d_res0; ra.res1 = d_res1; ra.cache_base = b0; ra.blob = (long long) L.bytes;
        ra.plan = d_plan; ra.xq = d_xq; ra.ring_m = h_rings; ra.x_m = h_x; ra.xq_m = h_xq;
        ra.host_seq_m = h_words; ra.peer_seq_m = h_words + 16; ra.ring = 1; ra.ctr = d_ctr;
        ra.peer_f32 = true;
        K::dec_moe_route(ra, nullptr);
        ck(cudaStreamSynchronize(nullptr), "route");
        ck(cudaSetDevice(1), "dev1");
        ck(cudaStreamSynchronize(s1), "peer window");
        const std::string ab = K::dec_moe_peer_diag(h_diag);
        if (!ab.empty()) { std::printf("  EXL3 route window aborted: %s\n", ab.c_str()); ++g_fail; }
        // compare the peer's rows with native_expert_grouped on device 1 for the peer's entries (from the ring)
        ck(cudaSetDevice(0), "dev0");
        const K::DmRing R = h_rings[0];
        RingFiles rf;
        rf.n = n; rf.n_tok = T; rf.ids.assign(R.ids, R.ids + n); rf.kind.assign(R.kind, R.kind + n);
        for (int i = 0; i < n; ++i) if (rf.kind[(size_t) i] == 2) rf.ne++;
        if (rf.ne == 0) { std::printf("  EXL3 route window: no peer entries\n"); ++g_fail; }
        else {
            ck(cudaSetDevice(1), "dev1");
            void* scr1 = dmal<uint8_t>(K::native_expert_scratch_bytes(L, K::kDmCap));
            float* out1 = dmal<float>((size_t) K::kDmCap * H);
            float* dx1 = dmal<float>((size_t) T * H);
            ck(cudaMemcpy(dx1, x.data(), x.size() * 4, cudaMemcpyHostToDevice), "x1");
            Groups G;
            std::vector<uint8_t> seen((size_t) NE, 0);
            for (int i = 0; i < n; ++i) {
                if (rf.kind[(size_t) i] != 2 || seen[(size_t) rf.ids[(size_t) i]]) continue;
                const int e = rf.ids[(size_t) i];
                seen[(size_t) e] = 1;
                G.ptr.push_back((unsigned long long) (b1 + (size_t) e * L.bytes));
                G.start.push_back((int32_t) G.dst.size());
                for (int j = i; j < n; ++j)
                    if (rf.kind[(size_t) j] == 2 && rf.ids[(size_t) j] == e) { G.dst.push_back(j); G.tok.push_back(j / K); }
            }
            G.start.push_back((int32_t) G.dst.size());
            G.upload();
            cudaStream_t sref;
            ck(cudaStreamCreateWithFlags(&sref, cudaStreamNonBlocking), "sref");
            K::exl3_expert_grouped(L, G.d_ptr, G.d_start, G.d_n, G.d_dst, G.d_tok, K::kDmCap, K::kDmCap, dx1,
                                   scr1, out1, sref, 0);
            ck(cudaStreamSynchronize(sref), "native1");
            const auto nat = down(out1, (size_t) K::kDmCap * H);
            size_t ndiff = 0;
            for (int i = 0; i < n; ++i) {
                if (rf.kind[(size_t) i] != 2) continue;
                for (int c = 0; c < H; ++c)
                    ndiff += std::memcmp(&h_peer[(size_t) i * H + c], &nat[(size_t) i * H + c], 4) != 0;
            }
            report("EXL3 route window peer rows vs native", 0, ndiff, (size_t) rf.ne * H);
            std::vector<float> rows(h_peer, h_peer + (size_t) K::kDmCap * H);
            check_cpu_ref(H, FF, L, blobs, x.data(), rf, rows, "EXL3 route window");
            cudaFree(scr1);
            cudaFree(out1);
            cudaFree(dx1);
            cudaStreamDestroy(sref);
        }
        ck(cudaSetDevice(0), "dev0");
        cudaFree(b0); cudaFree(d_x); cudaFree(d_res0); cudaFree(d_res1); cudaFree(d_ids); cudaFree(d_plan);
        cudaFree(d_xq); cudaFree(d_ctr);
        ck(cudaSetDevice(1), "dev1");
        cudaFree(b1); cudaFree(ptab1); cudaFree(d_lay1); cudaFree(pscr); cudaFree(parr);
        cudaStreamDestroy(s1);
        cudaFreeHost(h_rings); cudaFreeHost(h_x); cudaFreeHost(h_xq); cudaFreeHost(h_words); cudaFreeHost(h_peer);
        cudaFreeHost(h_diag);
        ck(cudaSetDevice(0), "dev0");
    } else {
        std::printf("  route -> peer window: one card, skipped\n");
    }
    std::printf("EXL3 peer parity: %s\n", g_fail ? "FAILED" : "ok");
}

}  // namespace dec_moe_parity_test
