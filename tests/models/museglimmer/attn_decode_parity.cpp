// tests/models/museglimmer/attn_decode_parity.cpp - decode attention parity across F16, F8, I8 and N4 caches: plain
// windows, branching draft trees (aligned and unaligned boundaries, ring wrap, w0 = 0, and 64K global context), and
// multi-segment batched windows (including strided pooled cells). Verifies exact bit-for-bit equality against running
// each row alone (rows = 1), emits deterministic per-case 64-bit FNV-1a output hashes for cross-revision checks, and
// checks numerical accuracy (max abs, relative RMS, and max pointwise relative error with a 1e-2 denominator floor)
// against a double-precision CPU reference. Exits 77 without a GPU.
#include "basalt/models/museglimmer/kernels.hpp"

#include <cuda_fp16.h>
#include <cuda_fp8.h>
#include <cuda_runtime.h>

#include <algorithm>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <random>
#include <stdexcept>
#include <string>
#include <vector>

namespace mg = basalt::models::museglimmer;

namespace {

int g_failures = 0;

void ck(cudaError_t e) {
    if (e != cudaSuccess) {
        std::printf("FAIL cuda: %s\n", cudaGetErrorString(e));
        std::exit(1);
    }
}

struct CacheHost {
    mg::KvType type = mg::KvType::F16;
    int64_t cap = 0, stride = 0;
    int n_kv = 2;
    std::vector<uint8_t> k, v;
    std::vector<float> kf_deq, vf_deq;   // exact fp16-dequantized values [cap][n_kv][HD]
};

void encode_cell(const float* src, int n_kv, mg::KvType type, uint8_t* dst, float* deq) {
    constexpr int HD = mg::kHeadDim;
    if (type == mg::KvType::F16) {
        __half* out = reinterpret_cast<__half*>(dst);
        for (int i = 0; i < n_kv * HD; ++i) {
            const __half h = __float2half_rn(src[i]);
            out[i] = h;
            deq[i] = __half2float(h);
        }
        return;
    }
    if (type == mg::KvType::F8) {
        for (int i = 0; i < n_kv * HD; ++i) {
            const __nv_fp8_storage_t c = __nv_cvt_float_to_fp8(src[i], __NV_SATFINITE, __NV_E4M3);
            dst[i] = (uint8_t) c;
            deq[i] = __half2float(__half(__nv_cvt_fp8_to_halfraw(c, __NV_E4M3)));
        }
        return;
    }
    if (type == mg::KvType::N4) {
        static constexpr float kE2M1[8] = {0.f, 0.5f, 1.f, 1.5f, 2.f, 3.f, 4.f, 6.f};
        uint8_t* sc = dst + (size_t) n_kv * (HD / 2);
        for (int h = 0; h < n_kv; ++h) {
            for (int g = 0; g < HD / mg::kKvGroup4; ++g) {
                float amax = 0.f;
                for (int i = 0; i < mg::kKvGroup4; ++i)
                    amax = std::max(amax, std::fabs(src[h * HD + g * mg::kKvGroup4 + i]));
                const __nv_fp8_storage_t sb =
                    __nv_cvt_float_to_fp8(std::max(amax, 6.0f * 0.001953125f) / 6.0f, __NV_SATFINITE, __NV_E4M3);
                sc[h * (HD / mg::kKvGroup4) + g] = (uint8_t) sb;
                const float sd = __half2float(__half(__nv_cvt_fp8_to_halfraw(sb, __NV_E4M3)));
                const float inv = sd > 0.f ? 1.0f / sd : 0.f;
                for (int i = 0; i < mg::kKvGroup4; i += 2) {
                    uint8_t nib[2] = {};
                    for (int k = 0; k < 2; ++k) {
                        const float v = std::max(-6.f, std::min(6.f, src[h * HD + g * mg::kKvGroup4 + i + k] * inv));
                        const float a = std::fabs(v);
                        int best = 0;
                        for (int c = 1; c < 8; ++c) {
                            const float dc = std::fabs(kE2M1[c] - a), db = std::fabs(kE2M1[best] - a);
                            if (dc < db || (dc == db && (c & 1) == 0)) best = c;
                        }
                        nib[k] = (uint8_t) (best | (std::signbit(v) ? 8 : 0));
                        deq[h * HD + g * mg::kKvGroup4 + i + k] = (std::signbit(v) ? -1.f : 1.f) * kE2M1[best] * sd;
                    }
                    dst[h * (HD / 2) + g * (mg::kKvGroup4 / 2) + i / 2] = (uint8_t) (nib[0] | (nib[1] << 4));
                }
            }
        }
        return;
    }
    __half* sc = reinterpret_cast<__half*>(dst + (size_t) n_kv * HD);
    for (int h = 0; h < n_kv; ++h) {
        for (int g = 0; g < HD / mg::kKvGroup; ++g) {
            float amax = 0.f;
            for (int i = 0; i < mg::kKvGroup; ++i) amax = std::max(amax, std::fabs(src[h * HD + g * mg::kKvGroup + i]));
            const __half sh = __float2half_rn(amax / 127.0f);
            sc[h * (HD / mg::kKvGroup) + g] = sh;
            const float sd = __half2float(sh);
            const float inv = sd > 0.f ? 1.0f / sd : 0.f;
            for (int i = 0; i < mg::kKvGroup; ++i) {
                const int idx = h * HD + g * mg::kKvGroup + i;
                const int q = std::max(-127, std::min(127, (int) std::nearbyintf(src[idx] * inv)));
                dst[idx] = (uint8_t) (int8_t) q;
                deq[idx] = __half2float(__float2half_rn((float) q * sd));
            }
        }
    }
}

CacheHost make_cache(mg::KvType type, int64_t cap, int64_t stride_bytes, uint32_t seed) {
    constexpr int KV = 2, HD = mg::kHeadDim;
    CacheHost c;
    c.type = type;
    c.cap = cap;
    c.n_kv = KV;
    const int64_t cb = mg::kv_cell_bytes(type, KV, HD);
    c.stride = stride_bytes > 0 ? stride_bytes : cb;
    c.k.assign((size_t) cap * (size_t) c.stride, 0);
    c.v.assign((size_t) cap * (size_t) c.stride, 0);
    c.kf_deq.resize((size_t) cap * KV * HD);
    c.vf_deq.resize((size_t) cap * KV * HD);
    std::mt19937 rng(seed);
    std::normal_distribution<float> nd(0.f, 0.5f);
    std::vector<float> tmp((size_t) KV * HD);
    for (int64_t p = 0; p < cap; ++p) {
        for (float& x : tmp) x = nd(rng);
        encode_cell(tmp.data(), KV, type, c.k.data() + (size_t) p * (size_t) c.stride, &c.kf_deq[(size_t) p * KV * HD]);
        for (float& x : tmp) x = nd(rng);
        encode_cell(tmp.data(), KV, type, c.v.data() + (size_t) p * (size_t) c.stride, &c.vf_deq[(size_t) p * KV * HD]);
    }
    return c;
}

float bf16_to_f32(uint16_t bits) {
    const uint32_t u = (uint32_t) bits << 16;
    float f = 0.f;
    std::memcpy(&f, &u, 4);
    return f;
}

uint64_t fnv1a64(const void* data, size_t bytes) {
    const uint8_t* p = static_cast<const uint8_t*>(data);
    uint64_t h = 14695981039346656037ull;
    for (size_t i = 0; i < bytes; ++i) h = (h ^ p[i]) * 1099511628211ull;
    return h;
}

// Double-precision CPU reference for row r over its cache (and optional tree table).
void cpu_ref_row(const CacheHost& ch, int window, const float* q_row, const float* g_row, int pos, const int32_t* tt,
                 std::vector<float>& out_f32) {
    constexpr int H = 32, KV = 2, HD = mg::kHeadDim, G = H / KV;
    out_f32.resize((size_t) H * HD);
    const int64_t lo = window > 0 ? std::max<int64_t>(0, (int64_t) pos - window + 1) : 0;
    const int64_t n = (int64_t) pos - lo + 1;
    std::vector<double> scores((size_t) n);
    for (int h = 0; h < H; ++h) {
        const int kh = h / G;
        const float* qr = q_row + (size_t) h * HD;
        double mx = -1e300;
        for (int64_t j = 0; j < n; ++j) {
            const int64_t key = lo + j;
            const int64_t cell = mg::tree_cell(tt, key) % ch.cap;
            const float* kr = &ch.kf_deq[((size_t) cell * KV + (size_t) kh) * HD];
            double dot = 0.0;
            for (int i = 0; i < HD; ++i) dot += (double) qr[i] * (double) kr[i];
            scores[(size_t) j] = dot;
            mx = std::max(mx, dot);
        }
        double denom = 0.0;
        for (double& s : scores) denom += (s = std::exp(s - mx));
        for (int i = 0; i < HD; ++i) {
            double acc = 0.0;
            for (int64_t j = 0; j < n; ++j) {
                const int64_t key = lo + j;
                const int64_t cell = mg::tree_cell(tt, key) % ch.cap;
                acc += scores[(size_t) j] * (double) ch.vf_deq[((size_t) cell * KV + (size_t) kh) * HD + i];
            }
            const size_t at = (size_t) h * HD + i;
            const double val = acc / denom / (1.0 + std::exp(-(double) g_row[at]));
            out_f32[at] = (float) val;
        }
    }
}

struct CaseSpec {
    const char* name;
    mg::KvType kv_type;
    int window;
    int64_t cap;
    int64_t stride;
    std::vector<int> seg_lens;
    std::vector<int32_t> pos;
    bool is_tree;
    int64_t tree_w0;
    std::vector<int> tree_parent;
    bool check_cpu;
};

void run_case(const CaseSpec& cs, uint32_t seed) {
    constexpr int H = 32, KV = 2, HD = mg::kHeadDim;
    const int rows = (int) cs.pos.size();
    const int nseg = (int) cs.seg_lens.size();
    std::mt19937 rng(seed);
    std::normal_distribution<float> nd(0.f, 0.25f);
    std::vector<float> q((size_t) rows * H * HD), gate((size_t) rows * H * HD);
    for (float& x : q) x = nd(rng);
    for (float& x : gate) x = nd(rng) * 4.f;

    std::vector<CacheHost> hosts((size_t) nseg);
    std::vector<void*> d_k((size_t) nseg, nullptr), d_v((size_t) nseg, nullptr);
    for (int s = 0; s < nseg; ++s) {
        hosts[(size_t) s] = make_cache(cs.kv_type, cs.cap, cs.stride, seed + 100u * (uint32_t) (s + 1));
        ck(cudaMalloc(&d_k[(size_t) s], hosts[(size_t) s].k.size()));
        ck(cudaMalloc(&d_v[(size_t) s], hosts[(size_t) s].v.size()));
        ck(cudaMemcpy(d_k[(size_t) s], hosts[(size_t) s].k.data(), hosts[(size_t) s].k.size(), cudaMemcpyHostToDevice));
        ck(cudaMemcpy(d_v[(size_t) s], hosts[(size_t) s].v.data(), hosts[(size_t) s].v.size(), cudaMemcpyHostToDevice));
    }

    std::vector<int32_t> tree_h;
    int32_t* d_tree = nullptr;
    if (cs.is_tree) {
        tree_h.assign((size_t) rows * mg::kTreeSlots, -999999);
        int start = 0;
        for (int len : cs.seg_lens) {
            const int32_t base = cs.pos[(size_t) start];
            for (int t = 0; t < len; ++t) {
                int32_t* row = &tree_h[(size_t) (start + t) * mg::kTreeSlots];
                row[0] = cs.tree_parent[(size_t) start] == -2 ? INT32_MAX : base;
                for (int u = t; u >= 0; u = cs.tree_parent[(size_t) (start + u)])
                    row[1 + cs.pos[(size_t) (start + u)] - base] = base + u;
            }
            start += len;
        }
        ck(cudaMalloc(&d_tree, tree_h.size() * 4));
        ck(cudaMemcpy(d_tree, tree_h.data(), tree_h.size() * 4, cudaMemcpyHostToDevice));
    }

    float *dq = nullptr, *dg = nullptr, *dscr = nullptr;
    int32_t* dpos = nullptr;
    uint16_t* dact = nullptr;
    const size_t scr_bytes = mg::attn_scratch_floats(rows, H, HD) * 4;
    const size_t act_bytes = (size_t) rows * H * HD * 2;
    ck(cudaMalloc(&dq, q.size() * 4));
    ck(cudaMalloc(&dg, gate.size() * 4));
    ck(cudaMalloc(&dpos, (size_t) rows * 4));
    ck(cudaMalloc(&dscr, scr_bytes));
    ck(cudaMalloc(&dact, act_bytes));
    ck(cudaMemcpy(dq, q.data(), q.size() * 4, cudaMemcpyHostToDevice));
    ck(cudaMemcpy(dg, gate.data(), gate.size() * 4, cudaMemcpyHostToDevice));
    ck(cudaMemcpy(dpos, cs.pos.data(), (size_t) rows * 4, cudaMemcpyHostToDevice));

    int64_t max_pos = 0;
    for (int32_t p : cs.pos) max_pos = std::max<int64_t>(max_pos, p);
    const int64_t max_keys = cs.window > 0 ? (int64_t) cs.window : (max_pos + 1);

    mg::Attn a;
    a.q = dq, a.pos = dpos, a.gate = dg, a.ld_gate = (int64_t) H * HD;
    a.sh.n_head = H, a.sh.n_kv = KV, a.sh.hd = HD, a.sh.rot = 0, a.sh.window = cs.window;
    a.kv_type = cs.kv_type;
    a.max_keys = max_keys;
    a.max_chunks = mg::attn_max_chunks(a.sh, 84);   // 63 for a full layer, on any card
    a.scratch = dscr;
    a.act = dact;
    a.tree = d_tree;
    const int64_t kv_cs = (cs.stride > 0 || cs.kv_type == mg::KvType::I8 || cs.kv_type == mg::KvType::N4) ? hosts[0].stride : 0;
    if (nseg > 1) {
        a.kv.at.n = nseg;
        int cur = 0;
        for (int s = 0; s < nseg; ++s) {
            a.kv.at.row0[s] = cur;
            cur += cs.seg_lens[(size_t) s];
            a.kv.c[s] = {d_k[(size_t) s], d_v[(size_t) s], cs.cap, kv_cs, kv_cs};
        }
        a.kv.at.row0[nseg] = cur;
    } else {
        a.kv.at.n = 0;
        a.kv.c[0] = {d_k[0], d_v[0], cs.cap, kv_cs, kv_cs};
    }

    // Poison scratch and output with 0xFF (BF16 -NaN) before each launch so stale or unwritten elements always fail.
    ck(cudaMemset(dscr, 0xFF, scr_bytes));
    ck(cudaMemset(dact, 0xFF, act_bytes));
    mg::attn_decode(a, rows, nullptr);
    ck(cudaDeviceSynchronize());
    std::vector<uint16_t> got((size_t) rows * H * HD);
    ck(cudaMemcpy(got.data(), dact, got.size() * 2, cudaMemcpyDeviceToHost));

    // Bitwise reference: run every row alone into freshly poisoned buffers.
    ck(cudaMemset(dscr, 0xFF, scr_bytes));
    ck(cudaMemset(dact, 0xFF, act_bytes));
    std::vector<uint16_t> solo((size_t) rows * H * HD);
    for (int r = 0; r < rows; ++r) {
        int seg = 0, acc = 0;
        for (int s = 0; s < nseg; ++s) {
            if (r < acc + cs.seg_lens[(size_t) s]) { seg = s; break; }
            acc += cs.seg_lens[(size_t) s];
        }
        mg::Attn one = a;
        one.q = dq + (size_t) r * H * HD;
        one.pos = dpos + r;
        one.gate = dg + (size_t) r * H * HD;
        one.act = dact + (size_t) r * H * HD;
        one.tree = d_tree ? d_tree + (size_t) r * mg::kTreeSlots : nullptr;
        one.kv.at.n = 0;
        one.kv.c[0] = {d_k[(size_t) seg], d_v[(size_t) seg], cs.cap, kv_cs, kv_cs};
        mg::attn_decode(one, 1, nullptr);
    }
    ck(cudaDeviceSynchronize());
    ck(cudaMemcpy(solo.data(), dact, solo.size() * 2, cudaMemcpyDeviceToHost));

    const uint64_t out_hash = fnv1a64(got.data(), got.size() * sizeof(uint16_t));
    int bit_diffs = 0;
    int nonfinite = 0;
    for (size_t i = 0; i < got.size(); ++i) {
        if (got[i] != solo[i]) ++bit_diffs;
        if (!std::isfinite(bf16_to_f32(got[i])) || !std::isfinite(bf16_to_f32(solo[i]))) ++nonfinite;
    }

    constexpr double kRelFloor = 1e-2;
    double max_abs = 0.0, max_rel = 0.0, sum_sq = 0.0, ref_sq = 0.0;
    if (cs.check_cpu) {
        std::vector<float> ref_row;
        for (int r = 0; r < rows; r += std::max(1, rows / 4)) {
            int seg = 0, acc = 0;
            for (int s = 0; s < nseg; ++s) {
                if (r < acc + cs.seg_lens[(size_t) s]) { seg = s; break; }
                acc += cs.seg_lens[(size_t) s];
            }
            const int32_t* tt = cs.is_tree ? &tree_h[(size_t) r * mg::kTreeSlots] : nullptr;
            cpu_ref_row(hosts[(size_t) seg], cs.window, &q[(size_t) r * H * HD], &gate[(size_t) r * H * HD], cs.pos[(size_t) r], tt, ref_row);
            for (size_t i = 0; i < ref_row.size(); ++i) {
                const double gval = (double) bf16_to_f32(got[(size_t) r * H * HD + i]);
                const double rval = (double) ref_row[i];
                const double e = std::fabs(gval - rval);
                max_abs = std::max(max_abs, e);
                max_rel = std::max(max_rel, e / std::max(std::fabs(rval), kRelFloor));
                sum_sq += e * e;
                ref_sq += rval * rval;
            }
        }
    }
    const double rms_rel = cs.check_cpu ? std::sqrt(sum_sq / std::max(ref_sq, 1e-300)) : 0.0;
    const bool ok = bit_diffs == 0 && nonfinite == 0 && (!cs.check_cpu || (rms_rel < 5e-3 && max_abs < 3e-2 && max_rel < 2e-2));
    if (cs.check_cpu) {
        std::printf("%s %-48s | fnv=%016llx | bit_diffs=%d nonfinite=%d | cpu_max=%.3g cpu_rms_rel=%.3g cpu_max_rel=%.3g (floor=1e-2)\n",
                    ok ? "ok  " : "FAIL", cs.name, (unsigned long long) out_hash, bit_diffs, nonfinite, max_abs, rms_rel, max_rel);
    } else {
        std::printf("%s %-48s | fnv=%016llx | bit_diffs=%d nonfinite=%d | cpu=skipped\n",
                    ok ? "ok  " : "FAIL", cs.name, (unsigned long long) out_hash, bit_diffs, nonfinite);
    }
    if (!ok) ++g_failures;

    ck(cudaFree(dq));
    ck(cudaFree(dg));
    ck(cudaFree(dpos));
    ck(cudaFree(dscr));
    ck(cudaFree(dact));
    if (d_tree) ck(cudaFree(d_tree));
    for (int s = 0; s < nseg; ++s) {
        ck(cudaFree(d_k[(size_t) s]));
        ck(cudaFree(d_v[(size_t) s]));
    }
}

// Build a realistic branching DFlash-2 tree of N <= 16 nodes at w0.
void fill_tree(CaseSpec& cs, int N, int64_t w0) {
    cs.is_tree = true;
    cs.tree_w0 = w0;
    cs.seg_lens = {N};
    // Mixed deep chain + multi-branch bush at depths 1, 2, 3
    const int base_par[16] = {-1, 0, 1, 2, 0, 1, 4, 2, 3, 5, 6, 7, 0, 4, 8, 9};
    cs.tree_parent.assign(base_par, base_par + N);
    cs.pos.resize((size_t) N);
    std::vector<int> dep((size_t) N, 0);
    for (int t = 1; t < N; ++t) dep[(size_t) t] = dep[(size_t) cs.tree_parent[(size_t) t]] + 1;
    for (int t = 0; t < N; ++t) cs.pos[(size_t) t] = (int32_t) (w0 + dep[(size_t) t]);
}

void bench_decode(const char* label, mg::KvType kt, int window, int64_t ctx, int rows) {
    constexpr int H = 32, KV = 2, HD = mg::kHeadDim;
    const int64_t cb = mg::kv_cell_bytes(kt, KV, HD);
    const int64_t cap = window > 0 ? 4128 : (ctx + rows + 64);
    float *dq = nullptr, *dg = nullptr, *dscr = nullptr;
    int32_t* dpos = nullptr;
    uint16_t* dact = nullptr;
    uint8_t *dk = nullptr, *dv = nullptr;
    ck(cudaMalloc(&dq, (size_t) rows * H * HD * sizeof(float)));
    ck(cudaMalloc(&dg, (size_t) rows * H * HD * sizeof(float)));
    ck(cudaMalloc(&dpos, (size_t) rows * sizeof(int32_t)));
    ck(cudaMalloc(&dscr, mg::attn_scratch_floats(rows, H, HD) * sizeof(float)));
    ck(cudaMalloc(&dact, (size_t) rows * H * HD * sizeof(uint16_t)));
    ck(cudaMalloc(&dk, (size_t) cap * (size_t) cb));
    ck(cudaMalloc(&dv, (size_t) cap * (size_t) cb));
    ck(cudaMemset(dq, 0, (size_t) rows * H * HD * sizeof(float)));
    ck(cudaMemset(dg, 0, (size_t) rows * H * HD * sizeof(float)));
    ck(cudaMemset(dk, 0, (size_t) cap * (size_t) cb));
    ck(cudaMemset(dv, 0, (size_t) cap * (size_t) cb));
    std::vector<int32_t> pos((size_t) rows);
    for (int r = 0; r < rows; ++r) pos[(size_t) r] = (int32_t) (ctx - rows + r);
    ck(cudaMemcpy(dpos, pos.data(), (size_t) rows * sizeof(int32_t), cudaMemcpyHostToDevice));
    mg::Attn a;
    a.q = dq, a.pos = dpos, a.gate = dg, a.ld_gate = (int64_t) H * HD;
    a.sh.n_head = H, a.sh.n_kv = KV, a.sh.hd = HD, a.sh.rot = window > 0 ? 64 : 0, a.sh.window = window;
    a.kv_type = kt;
    a.max_keys = window > 0 ? window : ctx;
    int dev = 0, sms = 0;
    ck(cudaGetDevice(&dev));
    ck(cudaDeviceGetAttribute(&sms, cudaDevAttrMultiProcessorCount, dev));
    a.max_chunks = mg::attn_max_chunks(a.sh, sms);
    a.scratch = dscr, a.act = dact;
    a.kv.c[0] = {dk, dv, cap, cb, cb};
    for (int i = 0; i < 10; ++i) mg::attn_decode(a, rows, nullptr);
    ck(cudaDeviceSynchronize());
    cudaEvent_t e0, e1;
    ck(cudaEventCreate(&e0));
    ck(cudaEventCreate(&e1));
    constexpr int kIters = 100;
    ck(cudaEventRecord(e0));
    for (int i = 0; i < kIters; ++i) mg::attn_decode(a, rows, nullptr);
    ck(cudaEventRecord(e1));
    ck(cudaEventSynchronize(e1));
    float ms = 0.0f;
    ck(cudaEventElapsedTime(&ms, e0, e1));
    const double us = (double) ms * 1000.0 / kIters;
    const int64_t active_keys = window > 0 ? std::min<int64_t>(ctx, window) : ctx;
    const double bytes = 2.0 * (double) active_keys * (double) cb + (double) rows * H * HD * (4.0 + 4.0 + 2.0);
    std::printf("bench %-34s: %7.2f us | %7.1f GB/s\n", label, us, bytes / (us * 1e3));
    ck(cudaEventDestroy(e0));
    ck(cudaEventDestroy(e1));
    ck(cudaFree(dq));
    ck(cudaFree(dg));
    ck(cudaFree(dpos));
    ck(cudaFree(dscr));
    ck(cudaFree(dact));
    ck(cudaFree(dk));
    ck(cudaFree(dv));
}

}  // namespace

int main(int argc, char** argv) {
    int devices = 0;
    if (cudaGetDeviceCount(&devices) != cudaSuccess || devices == 0) {
        std::printf("skip: no GPU\n");
        return 77;
    }
    bool fast = false;
    bool do_bench = false;
    for (int i = 1; i < argc; ++i) {
        if (std::strcmp(argv[i], "--fast") == 0) fast = true;
        if (std::strcmp(argv[i], "--bench") == 0) do_bench = true;
    }
    if (do_bench) {
        for (mg::KvType kt : {mg::KvType::N4, mg::KvType::I8, mg::KvType::F8, mg::KvType::F16}) {
            const char* kn = mg::kv_name(kt);
            char lbl[64];
            std::snprintf(lbl, sizeof lbl, "%s SWA 2K r=1 (RG=1)", kn);
            bench_decode(lbl, kt, 2048, 3000, 1);
            std::snprintf(lbl, sizeof lbl, "%s GLB 16K r=1", kn);
            bench_decode(lbl, kt, 0, 16384, 1);
            std::snprintf(lbl, sizeof lbl, "%s GLB 64K r=1", kn);
            bench_decode(lbl, kt, 0, 65536, 1);
            std::snprintf(lbl, sizeof lbl, "%s GLB 64K r=16 (RG=8)", kn);
            bench_decode(lbl, kt, 0, 65536, 16);
        }
    }
    auto invalid = [](auto call) {
        try {
            call();
            ++g_failures;
        } catch (const std::invalid_argument&) {}
    };
    auto measure = [](const char* name, size_t bytes, auto call) {
        cudaEvent_t start, stop;
        ck(cudaEventCreate(&start));
        ck(cudaEventCreate(&stop));
        for (int i = 0; i < 50; ++i) call();
        ck(cudaEventRecord(start));
        for (int i = 0; i < 1000; ++i) call();
        ck(cudaEventRecord(stop));
        ck(cudaEventSynchronize(stop));
        float ms = 0;
        ck(cudaEventElapsedTime(&ms, start, stop));
        const double us = ms * 1000.0 / 1000;
        std::printf("bench %s: %.3f us | %.2f GB/s\n", name, us, bytes / (us * 1e3));
        ck(cudaEventDestroy(start));
        ck(cudaEventDestroy(stop));
    };
    {
        constexpr int width = 6656;
        std::vector<float> input(32 * width), result(13 * width);
        std::mt19937 gen(37);
        for (float& x : input) x = (float) gen();
        float *src = nullptr, *dst = nullptr;
        int32_t *positions = nullptr, host[52];
        ck(cudaMalloc(&src, input.size() * 4));
        ck(cudaMalloc(&dst, result.size() * 4));
        ck(cudaMalloc(&positions, sizeof host));
        ck(cudaMemcpy(src, input.data(), input.size() * 4, cudaMemcpyHostToDevice));
        mg::KeptRows rows;
        for (int i = 0; i < 13; ++i) {
            rows.row[i] = 2 * i + i / 3;
            rows.pos[i] = 16384 + i;
        }
        auto gather = [&](int w) { mg::gather_f32_rows(src, dst, w, 32, rows, 13, positions, positions + 13, nullptr); };
        gather(width);
        ck(cudaMemcpy(result.data(), dst, result.size() * 4, cudaMemcpyDeviceToHost));
        ck(cudaMemcpy(host, positions, sizeof host, cudaMemcpyDeviceToHost));
        for (int i = 0; i < 13; ++i) {
            if (std::memcmp(&input[(size_t) rows.row[i] * width], &result[(size_t) i * width], width * 4)) ++g_failures;
            if (host[i] != rows.pos[i]) ++g_failures;
            for (int j = 0; j < 3; ++j)
                if (host[13 + 3 * i + j] != rows.pos[i]) ++g_failures;
        }
        if (do_bench) measure("gather_f32_rows", 13 * (2 * width + 4) * 4, [&] { gather(width); });
        invalid([&] { gather(0); });
        invalid([&] { gather(-4); });
        rows.row[12] = 32;
        invalid([&] { gather(width); });
        ck(cudaFree(src));
        ck(cudaFree(dst));
        ck(cudaFree(positions));
    }
    // PooledKv packs layers side by side at each position. Leave padding and an unused segment
    // intact, wrap the ring and compare the entire allocation against solo and host copies.
    {
        constexpr int bytes[] = {512, 272, 256, 144};
        constexpr int cap = 16, stride = 4, layers = 4, pitch = 1216;
        mg::TreeCompactBatch batch;
        batch.kv_stride = stride;
        batch.n_layers = layers;
        batch.n_slots = 3;
        std::mt19937 gen(49);
        std::vector<uint8_t> expected(stride * 2 * cap * pitch), output(expected.size());
        for (auto& x : expected) x = (uint8_t) gen();
        uint8_t *gpu = nullptr, *solo = nullptr;
        ck(cudaMalloc(&gpu, expected.size()));
        ck(cudaMalloc(&solo, expected.size()));
        ck(cudaMemcpy(gpu, expected.data(), expected.size(), cudaMemcpyHostToDevice));
        ck(cudaMemcpy(solo, gpu, expected.size(), cudaMemcpyDeviceToDevice));
        mg::SegKv seg[layers * stride];
        for (int l = 0, offset = 0; l < layers; offset += bytes[l++]) {
            batch.cell_bytes[l] = bytes[l];
            for (int i = 0; i < stride; ++i) {
                auto* k = gpu + 2 * i * cap * pitch + offset;
                seg[l * stride + i] = {k, k + cap * pitch, cap, pitch, pitch};
            }
        }
        mg::SegKv* dev = nullptr;
        ck(cudaMalloc(&dev, sizeof seg));
        ck(cudaMemcpy(dev, seg, sizeof seg, cudaMemcpyHostToDevice));
        batch.dev_kv = dev;
        for (int i = 0; i < batch.n_slots; ++i) {
            mg::TreeCompact one;
            one.n = layers;
            const int slot = batch.seg_idx[i] = i == 2 ? 3 : i;
            one.w0 = batch.w0[i] = 14 - i;
            one.len = batch.len[i] = 4;
            one.path[0] = 0;
            one.path[1] = batch.path[i][1] = 2;
            one.path[2] = batch.path[i][2] = 5;
            one.path[3] = batch.path[i][3] = 7;
            for (int l = 0, offset = 0; l < layers; offset += bytes[l++]) {
                one.cell_bytes[l] = bytes[l];
                auto* k = solo + 2 * slot * cap * pitch + offset;
                one.c[l] = {k, k + cap * pitch, cap, pitch, pitch};
                for (int side : {0, 1}) {
                    auto* base = expected.data() + (2 * slot + side) * cap * pitch + offset;
                    for (int j = 1; j < one.len; ++j)
                        std::memcpy(base + (one.w0 + j) % cap * pitch, base + (one.w0 + one.path[j]) % cap * pitch, bytes[l]);
                }
            }
            mg::tree_compact(one, nullptr);
        }
        mg::tree_compact_batch(batch, nullptr);
        for (auto* ptr : {gpu, solo}) {
            ck(cudaMemcpy(output.data(), ptr, output.size(), cudaMemcpyDeviceToHost));
            if (expected != output) ++g_failures;
        }
        if (do_bench)
            measure("tree_compact_batch", 3 * 3 * 2 * 2 * (512 + 272 + 256 + 144), [&] { mg::tree_compact_batch(batch, nullptr); });
        auto bad = batch;
        bad.n_slots = -1;
        invalid([&] { mg::tree_compact_batch(bad, nullptr); });
        bad = batch;
        bad.cell_bytes[2] = 7;
        invalid([&] { mg::tree_compact_batch(bad, nullptr); });
        bad = batch;
        bad.seg_idx[0] = stride;
        invalid([&] { mg::tree_compact_batch(bad, nullptr); });
        bad = batch;
        bad.len[1] = 33;
        invalid([&] { mg::tree_compact_batch(bad, nullptr); });
        ck(cudaFree(dev));
        ck(cudaFree(gpu));
        ck(cudaFree(solo));
    }
    if (do_bench) return g_failures ? 1 : 0;
    uint32_t seed = 1000;
    for (mg::KvType kt : {mg::KvType::F16, mg::KvType::F8, mg::KvType::I8, mg::KvType::N4}) {
        const char* kn = mg::kv_name(kt);
        // 1. Plain chain windows: rows = 3 (RG=4 partial), 4 (RG=4), 16 (RG=4 SWA and RG=8 global)
        {
            CaseSpec c{"", kt, 2048, 4128, 0, {16}, {}, false, 0, {}, true};
            std::string nm = std::string("chain SWA 16r ") + kn;
            c.name = nm.c_str();
            for (int r = 0; r < 16; ++r) c.pos.push_back(3000 + r);
            run_case(c, seed++);
        }
        {
            CaseSpec c{"", kt, 0, 5000, 0, {16}, {}, false, 0, {}, true};
            std::string nm = std::string("chain GLB 16r (5K, RG=8) ") + kn;
            c.name = nm.c_str();
            for (int r = 0; r < 16; ++r) c.pos.push_back(4980 + r);
            run_case(c, seed++);
        }
        {   // rows on both sides of 63 x 96 keys, where 63 chunks lengthen and 64 do not yet
            CaseSpec c{"", kt, 0, 6100, 0, {16}, {}, false, 0, {}, true};
            std::string nm = std::string("chain GLB 16r (63 x 96 keys, RG=8) ") + kn;
            c.name = nm.c_str();
            for (int r = 0; r < 16; ++r) c.pos.push_back(6040 + r);
            run_case(c, 9000u);
        }
        {
            CaseSpec c{"", kt, 0, 600, 0, {3}, {}, false, 0, {}, true};
            std::string nm = std::string("chain GLB 3r partial ") + kn;
            c.name = nm.c_str();
            c.pos = {500, 501, 502};
            run_case(c, seed++);
        }
        // 2. Branching trees: w0=0 (no prefix), w0=5 (partial tile), w0=16 (aligned), SWA ring wrap, GLB 5K unaligned
        {
            CaseSpec c{"", kt, 0, 64, 0, {}, {}, true, 0, {}, true};
            std::string nm = std::string("tree GLB w0=0 16r ") + kn;
            c.name = nm.c_str();
            fill_tree(c, 16, 0);
            run_case(c, seed++);
        }
        {
            CaseSpec c{"", kt, 0, 64, 0, {}, {}, true, 0, {}, true};
            std::string nm = std::string("tree GLB w0=5 12r ") + kn;
            c.name = nm.c_str();
            fill_tree(c, 12, 5);
            run_case(c, seed++);
        }
        {
            CaseSpec c{"", kt, 0, 64, 0, {}, {}, true, 0, {}, true};
            std::string nm = std::string("tree GLB w0=16 8r ") + kn;
            c.name = nm.c_str();
            fill_tree(c, 8, 16);
            run_case(c, seed++);
        }
        {
            CaseSpec c{"", kt, 2048, 4128, 0, {}, {}, true, 0, {}, true};
            std::string nm = std::string("tree SWA ring-wrap w0=4120 16r ") + kn;
            c.name = nm.c_str();
            fill_tree(c, 16, 4120);
            run_case(c, seed++);
        }
        {
            CaseSpec c{"", kt, 0, 5000, 0, {}, {}, true, 0, {}, true};
            std::string nm = std::string("tree GLB unaligned w0=4900 16r (RG=8) ") + kn;
            c.name = nm.c_str();
            fill_tree(c, 16, 4900);
            run_case(c, seed++);
        }
        for (int shape : {0, 1, 2}) {
            const int len = shape == 1 ? 10 : 8;
            CaseSpec c{"", kt, 0, 256, 0, {}, {}, true, 0, {}, true};
            const std::string label = std::string(shape == 2 ? "mixed trees " : shape ? "3x10 trees " : "4x8 trees ") + kn;
            c.name = label.c_str();
            for (int s = 0; s < (shape == 1 ? 3 : 4); ++s) {
                CaseSpec one = c;
                fill_tree(one, len, 29 + 17 * s);
                if (shape == 2 && s % 2) {
                    one.tree_parent[0] = -2;
                    for (int j = 1; j < len; ++j) {
                        one.tree_parent[(size_t) j] = j - 1;
                        one.pos[(size_t) j] = one.pos[0] + j;
                    }
                }
                c.seg_lens.push_back(len);
                c.pos.insert(c.pos.end(), one.pos.begin(), one.pos.end());
                c.tree_parent.insert(c.tree_parent.end(), one.tree_parent.begin(), one.tree_parent.end());
            }
            run_case(c, 900u + (uint32_t) shape);
        }
        // 3. Multi-segment batched windows (unaligned segs 5+7+4, multi-group split 10+6, 1-row-per-seg, strided pooled cs)
        {
            const int64_t strided = mg::kv_cell_bytes(kt, 2, mg::kHeadDim) + 64;
            CaseSpec c{"", kt, 0, 5000, strided, {5, 7, 4}, {}, false, 0, {}, true};
            std::string nm = std::string("batch 3-seg 5+7+4 strided (RG=8) ") + kn;
            c.name = nm.c_str();
            for (int r = 0; r < 5; ++r) c.pos.push_back(4900 + r);
            for (int r = 0; r < 7; ++r) c.pos.push_back(120 + r);
            for (int r = 0; r < 4; ++r) c.pos.push_back(4200 + r);
            run_case(c, seed++);
        }
        {
            CaseSpec c{"", kt, 0, 5000, 0, {10, 6}, {}, false, 0, {}, true};
            std::string nm = std::string("batch 2-seg 10+6 split (RG=8) ") + kn;
            c.name = nm.c_str();
            for (int r = 0; r < 10; ++r) c.pos.push_back(4920 + r);
            for (int r = 0; r < 6; ++r) c.pos.push_back(3100 + r);
            run_case(c, seed++);
        }
        {
            CaseSpec c{"", kt, 2048, 4128, 0, {10, 6}, {}, false, 0, {}, true};
            std::string nm = std::string("batch 2-seg 10+6 SWA split (RG=4) ") + kn;
            c.name = nm.c_str();
            for (int r = 0; r < 10; ++r) c.pos.push_back(4122 + r);
            for (int r = 0; r < 6; ++r) c.pos.push_back(2500 + r);
            run_case(c, seed++);
        }
        {
            CaseSpec c{"", kt, 2048, 4128, 0, {1, 1, 1, 1, 1, 1, 1, 1}, {10, 500, 2050, 3000, 4127, 77, 1500, 2500}, false, 0, {}, true};
            std::string nm = std::string("batch 8-seg 1r-each SWA (RG=1) ") + kn;
            c.name = nm.c_str();
            run_case(c, seed++);
        }
        {
            CaseSpec c{"", kt, 0, 256, 0, {1, 1, 1, 1, 1, 1}, {10, 20, 40, 55, 64, 130}, false, 0, {}, true};
            std::string nm = std::string("batch 6-seg 1r-each GLB 1..9t (RG=1) ") + kn;
            c.name = nm.c_str();
            run_case(c, seed++);
        }
        {
            CaseSpec c{"", kt, 0, 5000, 0, {1}, {4980}, false, 0, {}, true};
            std::string nm = std::string("solo 1r GLB 5K ") + kn;
            c.name = nm.c_str();
            run_case(c, seed++);
        }
    }
    // 4. Production 64K global trees and a single plain row.
    if (!fast) {
        CaseSpec c{"tree GLB 64K aligned w0=65536 16r int8", mg::KvType::I8, 0, 65600, 0, {}, {}, true, 0, {}, false};
        fill_tree(c, 16, 65536);
        run_case(c, seed++);
        CaseSpec c2{"tree GLB 64K unaligned w0=65540 16r int8", mg::KvType::I8, 0, 65600, 0, {}, {}, true, 0, {}, false};
        fill_tree(c2, 16, 65540);
        run_case(c2, seed++);
        CaseSpec c3{"tree GLB 64K unaligned w0=65540 16r fp16", mg::KvType::F16, 0, 65600, 0, {}, {}, true, 0, {}, false};
        fill_tree(c3, 16, 65540);
        run_case(c3, seed++);
        CaseSpec c4{"tree GLB 64K unaligned w0=65540 16r nvfp4", mg::KvType::N4, 0, 65600, 0, {}, {}, true, 0, {}, false};
        fill_tree(c4, 16, 65540);
        run_case(c4, seed++);
        CaseSpec c5{"solo 1r GLB 64K fp16", mg::KvType::F16, 0, 65600, 0, {1}, {65535}, false, 0, {}, true};
        run_case(c5, seed++);
    }
    // The pair uses single-warp groups. Each row alone can share the tile copies across warps.
    CaseSpec pair{"batch 2-seg 1r-each GLB fp16", mg::KvType::F16, 0, 4200, 0, {1, 1}, {10, 4096}, false, 0, {}, true};
    run_case(pair, seed++);

    std::printf("%s\n", g_failures ? "FAILED" : "all ok");
    return g_failures ? 1 : 0;
}
