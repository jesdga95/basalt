// tests/models/qwen4exp/kernels/qsa_shadow_parity.cpp - GPU parity suite for qwen4exp dual-write FP16 shadow KV
// (--kv-sink M, --kv-tail N) across both G=8 (Qwen4-35B-A3B / MoE) and G=12 (Qwen3.8-Flash-Next) shapes:
//   S1: Short context (ctx <= M + N): INT8+shadow bit-exact vs pure FP16; NVFP4/K8V5/K8V4+shadow vs rotated FP16 ref.
//   S2: Mixed shadow + quantized (ctx > idx_top_k, M=64, N=512): exact FP64 mixed oracle across prefill & decode kernels.
//   S3: Multi-chunk prefill (T > tail_cap) with shadow_chunk + kv_shadow_commit + follow-up decode (0 ring overwrite).
//   S4: Batched 4-slot heterogeneous QsaSegSlot (verify_attn_nvfp4, verify_attn INT8, attn_chunk_v2, k8v5) bit-exact vs solo.
//   S5: CUDA graph capture & replay across rewind (valid_from bump) and legacy snapshot invalidate ({0, pos}).
#include "basalt/models/qwen4exp/kernels/kv_k8v5.hpp"
#include "basalt/models/qwen4exp/kernels/kv_q4.hpp"
#include "basalt/models/qwen4exp/kernels/kv_q8.hpp"
#include "basalt/models/qwen4exp/kernels/kv_shadow.hpp"
#include "basalt/models/qwen4exp/kernels/native_qsa.hpp"
#include "basalt/models/qwen4exp/kernels/qsa.hpp"
#include "basalt/models/qwen4exp/kernels/qsa_dec_attn.hpp"
#include "basalt/models/qwen4exp/kernels/qsa_dec_fused.hpp"
#include "basalt/models/qwen4exp/kernels/qsa_decode_attn.hpp"
#include "basalt/models/qwen4exp/kernels/qsa_prompt_attn.hpp"
#include "basalt/models/qwen4exp/kernels/qsa_seg.hpp"
#include "basalt/models/qwen4exp/shape.hpp"
#include "nvfp4_oracle.hpp"

#include <cuda_bf16.h>
#include <cuda_fp16.h>
#include <cuda_runtime.h>

#include <algorithm>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <numeric>
#include <random>
#include <vector>

namespace k = basalt::kernels;
namespace q4 = basalt::models::qwen4exp;

namespace {

constexpr int NKV = 2;
constexpr int HD = 256;
constexpr int PAGE = 4;

int g_fail = 0;

void ck(cudaError_t e, const char* w) {
    if (e != cudaSuccess) {
        std::fprintf(stderr, "CUDA error at %s: %s\n", w, cudaGetErrorString(e));
        std::exit(2);
    }
}

template <typename T> T* dalloc(size_t n) {
    T* p = nullptr;
    ck(cudaMalloc(&p, n * sizeof(T) + 256), "cudaMalloc");
    ck(cudaMemset(p, 0, n * sizeof(T) + 256), "cudaMemset");
    return p;
}
template <typename T> void up(T* d, const std::vector<T>& h) {
    ck(cudaMemcpy(d, h.data(), h.size() * sizeof(T), cudaMemcpyHostToDevice), "H2D");
}
template <typename T> std::vector<T> down(const T* d, size_t n) {
    std::vector<T> h(n);
    ck(cudaMemcpy(h.data(), d, n * sizeof(T), cudaMemcpyDeviceToHost), "D2H");
    return h;
}
uint16_t f2h(float x) { const __half_raw r = __float2half(x); return r.x; }
float h2f(uint16_t u) { __half_raw r; r.x = u; return __half2float(__half(r)); }
uint16_t f2bf(float x) { const __nv_bfloat16_raw r = __float2bfloat16(x); return r.x; }
float bf2f(uint16_t u) { __nv_bfloat16_raw r; r.x = u; return __bfloat162float(__nv_bfloat16(r)); }
void fwht256_host(double* x) {
    for (int s = 1; s < 256; s *= 2)
        for (int i = 0; i < 256; i += 2 * s)
            for (int j = 0; j < s; ++j) {
                const double a = x[i + j], b = x[i + j + s];
                x[i + j] = a + b; x[i + j + s] = a - b;
            }
    for (int i = 0; i < 256; ++i) x[i] *= (1.0 / 16.0);
}
k::QsaShapes make_shapes(int nh) {
    k::QsaShapes s;
    s.n_head = nh; s.n_head_kv = NKV; s.head_dim = HD; s.n_rot = 64;
    s.idx_n_head = 4; s.idx_dim = 128; s.idx_block = PAGE; s.idx_top_k = 2048; s.page_size = PAGE;
    return s;
}

double rel_err(const std::vector<float>& got, const std::vector<float>& ref, double* max_abs = nullptr) {
    double e2 = 0.0, r2 = 0.0, ma = 0.0;
    for (size_t i = 0; i < got.size(); ++i) {
        if (!std::isfinite(got[i])) return 1e9;
        const double d = (double) got[i] - (double) ref[i];
        e2 += d * d;
        r2 += (double) ref[i] * (double) ref[i];
        ma = std::max(ma, std::fabs(d));
    }
    if (max_abs) *max_abs = ma;
    return std::sqrt(e2 / std::max(r2, 1e-30));
}

bool check_rel(const char* label, const std::vector<float>& got, const std::vector<float>& ref, double tol) {
    double ma = 0.0;
    const double rel = rel_err(got, ref, &ma);
    const bool ok = rel <= tol;
    if (!ok) ++g_fail;
    std::printf("  %-52s rel=%.3e max=%.3e  %s\n", label, rel, ma, ok ? "ok" : "FAIL");
    return ok;
}

bool check_exact(const char* label, const std::vector<float>& a, const std::vector<float>& b) {
    size_t diff = 0;
    for (size_t i = 0; i < a.size(); ++i) diff += (std::memcmp(&a[i], &b[i], 4) != 0);
    const bool ok = diff == 0;
    if (!ok) ++g_fail;
    std::printf("  %-52s diff=%zu/%zu  %s\n", label, diff, a.size(), ok ? "ok" : "FAIL");
    return ok;
}

// Host dequantizers for exact FP64 mixed oracle
struct QuantHost {
    int fmt = 0;   // 0=fp16, 1=int8, 6=nvfp4, 7=k8v5, 3=k8v4
    int ctx = 0;
    std::vector<int32_t> table;
    std::vector<uint16_t> kf16, vf16;
    std::vector<int8_t> kq, vq;
    std::vector<uint16_t> ks, vs;
    std::vector<k::block_q4_0> kq4, vq4;
    std::vector<uint8_t> kq80, vq51;
    // Shadow FP16 (in same rotation basis as main pool): exact stored rows [cell][kv][HD]
    std::vector<uint16_t> sh_k, sh_v;
    int sink_len = 0, tail_len = 0, sink_valid = 0, valid_from = 0;

    void row_quant(bool is_v, int cell, int kv, double* out) const {
        const int phys = table[cell / PAGE];
        const size_t row = ((size_t) phys * NKV + kv) * PAGE + (cell % PAGE);
        if (fmt == 0) {
            const uint16_t* p = (is_v ? vf16 : kf16).data() + row * HD;
            for (int d = 0; d < HD; ++d) out[d] = h2f(p[d]);
        } else if (fmt == 1 || (fmt == 3 && !is_v)) {
            const int8_t* q = (is_v ? vq : kq).data() + row * HD;
            const uint16_t* sc = (is_v ? vs : ks).data() + row * 4;
            for (int d = 0; d < HD; ++d) out[d] = (double) q[d] * h2f(sc[d / 64]);
        } else if (fmt == 6) {
            const k::block_q4_0* b = (is_v ? vq4 : kq4).data() + row * 8;
            for (int i = 0; i < 8; ++i)
                for (int j = 0; j < 32; ++j) out[i * 32 + j] = nvfp4::value_of(b[i], j);
        } else if (fmt == 3 && is_v) {
            const k::block_q4_0* b = vq4.data() + row * 8;
            for (int i = 0; i < 8; ++i) {
                const double sc = h2f(b[i].d);
                for (int j = 0; j < 16; ++j) {
                    const uint8_t byte = b[i].qs[j];
                    out[i * 32 + j] = sc * ((int) (byte & 0x0f) - 8);
                    out[i * 32 + j + 16] = sc * ((int) (byte >> 4) - 8);
                }
            }
        } else if (fmt == 7 && !is_v) {
            const uint8_t* p = kq80.data() + row * 272;
            for (int i = 0; i < 8; ++i) {
                uint16_t db = 0;
                std::memcpy(&db, p + i * 34, 2);
                const double sc = h2f(db);
                const int8_t* qs = reinterpret_cast<const int8_t*>(p + i * 34 + 2);
                for (int j = 0; j < 32; ++j) out[i * 32 + j] = sc * qs[j];
            }
        } else if (fmt == 7 && is_v) {
            const uint8_t* p = vq51.data() + row * 192;
            for (int i = 0; i < 8; ++i) {
                uint16_t db = 0, mb = 0;
                uint32_t qh = 0;
                std::memcpy(&db, p + i * 24, 2);
                std::memcpy(&mb, p + i * 24 + 2, 2);
                std::memcpy(&qh, p + i * 24 + 4, 4);
                const double d = h2f(db), m = h2f(mb);
                const uint8_t* qs = p + i * 24 + 8;
                for (int j = 0; j < 16; ++j) {
                    const int lo = (qs[j] & 0x0f) | (((qh >> j) & 1u) << 4);
                    const int hi = (qs[j] >> 4) | (((qh >> (j + 16)) & 1u) << 4);
                    out[i * 32 + j] = d * lo + m;
                    out[i * 32 + j + 16] = d * hi + m;
                }
            }
        }
    }

    void row_mixed(bool is_v, int cell, int q_pos, int kv, double* out) const {
        const bool in_sink = sink_valid > 0 && cell >= 0 && cell < sink_valid;
        const bool in_tail = tail_len > 0 && cell >= valid_from && cell > q_pos - tail_len && cell <= q_pos;
        if (in_sink || in_tail) {
            const uint16_t* p = (is_v ? sh_v : sh_k).data() + ((size_t) cell * NKV + kv) * HD;
            for (int d = 0; d < HD; ++d) out[d] = h2f(p[d]);
            return;
        }
        row_quant(is_v, cell, kv, out);
    }
};

std::vector<float> cpu_ref_attn(const std::vector<float>& q_rot_host, const QuantHost& qh, const std::vector<int32_t>& ids,
                                const std::vector<int32_t>& steps, int cap, int nh, int n_q, bool inv_wht_out) {
    const int G = nh / NKV;
    const double scale = 1.0 / std::sqrt((double) HD);
    std::vector<float> out((size_t) n_q * nh * HD, 0.0f);
    double kv_k[HD], kv_v[HD], acc[HD];
    for (int r = 0; r < n_q; ++r) {
        const int q_pos = steps[(size_t) r * k::kStepCount + k::kStepPos];
        const int wd = steps[(size_t) r * k::kStepCount + k::kStepWidth];
        const int32_t* rid = ids.data() + (size_t) r * cap;
        for (int h = 0; h < nh; ++h) {
            const int kv = h / G;
            const float* qh_row = q_rot_host.data() + ((size_t) r * nh + h) * HD;
            std::vector<double> scores((size_t) wd);
            double mx = -1e300;
            for (int i = 0; i < wd; ++i) {
                qh.row_mixed(false, rid[i], q_pos, kv, kv_k);
                double dot = 0.0;
                for (int d = 0; d < HD; ++d) dot += (double) qh_row[d] * kv_k[d];
                scores[(size_t) i] = dot * scale;
                mx = std::max(mx, scores[(size_t) i]);
            }
            double sum = 0.0;
            std::fill(acc, acc + HD, 0.0);
            for (int i = 0; i < wd; ++i) {
                const double w = std::exp(scores[(size_t) i] - mx);
                sum += w;
                qh.row_mixed(true, rid[i], q_pos, kv, kv_v);
                for (int d = 0; d < HD; ++d) acc[d] += w * kv_v[d];
            }
            for (int d = 0; d < HD; ++d) acc[d] /= sum;
            if (inv_wht_out) fwht256_host(acc);
            float* dst = out.data() + ((size_t) r * nh + h) * HD;
            for (int d = 0; d < HD; ++d) dst[d] = (float) acc[d];
        }
    }
    return out;
}

std::vector<float> apply_gate_host(const std::vector<float>& attn, const std::vector<float>& qfull, int nh, int n_q) {
    std::vector<float> out((size_t) n_q * nh * HD);
    for (int r = 0; r < n_q; ++r)
        for (int h = 0; h < nh; ++h) {
            const float* a = attn.data() + ((size_t) r * nh + h) * HD;
            const float* g = qfull.data() + ((size_t) r * nh + h) * (2 * HD) + HD;
            float* o = out.data() + ((size_t) r * nh + h) * HD;
            for (int d = 0; d < HD; ++d) o[d] = a[d] / (1.0f + std::exp(-g[d]));
        }
    return out;
}

struct DevFixture {
    int fmt = 0, ctx = 0, pages = 0, sink_len = 0, tail_len = 0, tail_cap = 0;
    k::QsaAttnPools pools;
    int32_t* d_meta = nullptr;
    int32_t* d_table = nullptr;
    uint16_t *d_kf16 = nullptr, *d_vf16 = nullptr;
    int8_t *d_kq = nullptr, *d_vq = nullptr;
    uint16_t *d_ks = nullptr, *d_vs = nullptr;
    uint8_t *d_kq4 = nullptr, *d_vq4 = nullptr;
    uint8_t *d_kq80 = nullptr, *d_vq51 = nullptr;
    uint16_t *d_sh_k = nullptr, *d_sh_v = nullptr;
    QuantHost host;

    void init(int fmt_, int ctx_, int sink_len_, int tail_len_, const std::vector<float>& K_raw,
              const std::vector<float>& V_raw, const k::QsaShapes& s, cudaStream_t cs, uint32_t seed,
              bool use_bf16_fp4 = false) {
        fmt = fmt_;
        ctx = ctx_;
        pages = (ctx + PAGE - 1) / PAGE;
        sink_len = sink_len_;
        tail_len = tail_len_;
        tail_cap = k::kv_shadow_tail_cap(tail_len);
        const size_t rows = (size_t) pages * NKV * PAGE;
        std::mt19937 rng(seed);
        host.fmt = fmt;
        host.ctx = ctx;
        host.sink_len = sink_len;
        host.tail_len = tail_len;
        host.sink_valid = sink_len;
        host.valid_from = 0;
        host.table.resize(pages);
        std::iota(host.table.begin(), host.table.end(), 0);
        std::shuffle(host.table.begin(), host.table.end(), rng);
        d_table = dalloc<int32_t>(pages);
        up(d_table, host.table);
        pools = k::QsaAttnPools{};
        pools.page_table = d_table;

        // Allocate shadow
        if (sink_len > 0 || tail_len > 0) {
            const size_t sh_rows = (size_t) (sink_len + tail_cap) * NKV * HD;
            d_sh_k = dalloc<uint16_t>(sh_rows);
            d_sh_v = dalloc<uint16_t>(sh_rows);
            d_meta = dalloc<int32_t>(2);
            const std::vector<int32_t> m0 = {sink_len, 0};
            up(d_meta, m0);
            pools.shadow.k = d_sh_k;
            pools.shadow.v = d_sh_v;
            pools.shadow.meta = d_meta;
            pools.shadow.sink_len = sink_len;
            pools.shadow.tail_len = tail_len;
            pools.shadow.tail_mask = tail_cap > 0 ? tail_cap - 1 : 0;
        }

        // Upload K/V and rotate in matching basis on GPU, then append via real production kernels
        float* d_k = dalloc<float>(K_raw.size());
        float* d_v = dalloc<float>(V_raw.size());
        up(d_k, K_raw);
        up(d_v, V_raw);
        const bool rot_k = (fmt == 6 || fmt == 7);
        const bool rot_v = (fmt == 6 || fmt == 7 || fmt == 3);
        if (fmt == 0) {
            d_kf16 = dalloc<uint16_t>(rows * HD);
            d_vf16 = dalloc<uint16_t>(rows * HD);
            pools.k_pool = d_kf16;
            pools.v_pool = d_vf16;
            int32_t* d_st = dalloc<int32_t>(k::kStepCount);
            std::vector<int32_t> st(k::kStepCount);
            for (int p = 0; p < ctx; ++p) {
                k::qsa_step_fill(st.data(), p, s);
                up(d_st, st);
                k::kv_append_step(d_kf16, d_vf16, d_table, d_st, d_k + (size_t) p * NKV * HD,
                                  d_v + (size_t) p * NKV * HD, s, cs);
            }
            ck(cudaStreamSynchronize(cs), "fp16 append");
            cudaFree(d_st);
            host.kf16 = down(d_kf16, rows * HD);
            host.vf16 = down(d_vf16, rows * HD);
        } else if (fmt == 1) {
            d_kq = dalloc<int8_t>(rows * HD);
            d_vq = dalloc<int8_t>(rows * HD);
            d_ks = dalloc<uint16_t>(rows * 4);
            d_vs = dalloc<uint16_t>(rows * 4);
            pools.k_q = d_kq;
            pools.v_q = d_vq;
            pools.k_scale = d_ks;
            pools.v_scale = d_vs;
            int32_t* d_st = dalloc<int32_t>(k::kStepCount);
            std::vector<int32_t> st(k::kStepCount);
            for (int p = 0; p < ctx; ++p) {
                k::qsa_step_fill(st.data(), p, s);
                up(d_st, st);
                k::kv_append_q8_step(d_kq, d_vq, d_ks, d_vs, d_table, d_st, d_k + (size_t) p * NKV * HD,
                                     d_v + (size_t) p * NKV * HD, s, cs);
            }
            if (pools.shadow.enabled()) k::kv_shadow_append_f32(pools.shadow, 0, ctx, d_k, d_v, s, cs);
            ck(cudaStreamSynchronize(cs), "int8 append");
            cudaFree(d_st);
            host.kq = down(d_kq, rows * HD);
            host.vq = down(d_vq, rows * HD);
            host.ks = down(d_ks, rows * 4);
            host.vs = down(d_vs, rows * 4);
        } else if (fmt == 6) {
            d_kq4 = dalloc<uint8_t>(rows * k::kv_q4_bytes_per_head(HD));
            d_vq4 = dalloc<uint8_t>(rows * k::kv_q4_bytes_per_head(HD));
            pools.k_q4 = d_kq4;
            pools.v_q4 = d_vq4;
            pools.kv_fp4 = true;
            if (use_bf16_fp4) {
                std::vector<uint16_t> kb(K_raw.size()), vb(V_raw.size());
                for (size_t i = 0; i < K_raw.size(); ++i) {
                    kb[i] = f2bf(K_raw[i]);
                    vb[i] = f2bf(V_raw[i]);
                }
                uint16_t* d_kb = dalloc<uint16_t>(kb.size());
                uint16_t* d_vb = dalloc<uint16_t>(vb.size());
                up(d_kb, kb);
                up(d_vb, vb);
                k::kv_append_fp4_bf16(d_kq4, d_vq4, d_table, 0, ctx, d_kb, d_vb, s, cs, nullptr, nullptr,
                                      pools.shadow.enabled() ? &pools.shadow : nullptr);
                // Also compute rotated FP32 on GPU from BF16-rounded values for host shadow oracle
                std::vector<float> kf(K_raw.size()), vf(V_raw.size());
                for (size_t i = 0; i < K_raw.size(); ++i) {
                    kf[i] = bf2f(kb[i]);
                    vf[i] = bf2f(vb[i]);
                }
                up(d_k, kf);
                up(d_v, vf);
                k::fwht256_inplace_cuda(d_k, (int64_t) ctx * NKV, cs);
                k::fwht256_inplace_cuda(d_v, (int64_t) ctx * NKV, cs);
                ck(cudaStreamSynchronize(cs), "fp4 bf16 append");
                cudaFree(d_kb);
                cudaFree(d_vb);
            } else {
                k::fwht256_inplace_cuda(d_k, (int64_t) ctx * NKV, cs);
                k::fwht256_inplace_cuda(d_v, (int64_t) ctx * NKV, cs);
                k::kv_append_q4(d_kq4, d_vq4, d_table, 0, ctx, d_k, d_v, s, cs, nullptr, nullptr, true);
                if (pools.shadow.enabled()) k::kv_shadow_append_f32(pools.shadow, 0, ctx, d_k, d_v, s, cs);
                ck(cudaStreamSynchronize(cs), "fp4 f32 append");
            }
            host.kq4 = down(reinterpret_cast<const k::block_q4_0*>(d_kq4), rows * 8);
            host.vq4 = down(reinterpret_cast<const k::block_q4_0*>(d_vq4), rows * 8);
        } else if (fmt == 7) {
            d_kq80 = dalloc<uint8_t>(rows * 272);
            d_vq51 = dalloc<uint8_t>(rows * 192);
            pools.k_q80 = d_kq80;
            pools.v_q51 = d_vq51;
            k::fwht256_inplace_cuda(d_k, (int64_t) ctx * NKV, cs);
            k::fwht256_inplace_cuda(d_v, (int64_t) ctx * NKV, cs);
            k::kv_append_k8v5(d_kq80, d_vq51, d_table, 0, ctx, d_k, d_v, s, cs);
            if (pools.shadow.enabled()) k::kv_shadow_append_f32(pools.shadow, 0, ctx, d_k, d_v, s, cs);
            ck(cudaStreamSynchronize(cs), "k8v5 append");
            host.kq80 = down(d_kq80, rows * 272);
            host.vq51 = down(d_vq51, rows * 192);
        } else if (fmt == 3) {
            d_kq = dalloc<int8_t>(rows * HD);
            d_ks = dalloc<uint16_t>(rows * 4);
            d_vq4 = dalloc<uint8_t>(rows * k::kv_q4_bytes_per_head(HD));
            pools.k_q = d_kq;
            pools.k_scale = d_ks;
            pools.v_q4 = d_vq4;
            k::fwht256_inplace_cuda(d_v, (int64_t) ctx * NKV, cs);
            int32_t* d_st = dalloc<int32_t>(k::kStepCount);
            std::vector<int32_t> st(k::kStepCount);
            for (int p = 0; p < ctx; ++p) {
                k::qsa_step_fill(st.data(), p, s);
                up(d_st, st);
                k::kv_append_q8_step(d_kq, d_kq, d_ks, d_ks, d_table, d_st, d_k + (size_t) p * NKV * HD,
                                     d_k + (size_t) p * NKV * HD, s, cs);
            }
            k::kv_append_q4(d_vq4, d_vq4, d_table, 0, ctx, d_v, d_v, s, cs, nullptr, nullptr, false);
            if (pools.shadow.enabled()) k::kv_shadow_append_f32(pools.shadow, 0, ctx, d_k, d_v, s, cs);
            ck(cudaStreamSynchronize(cs), "k8v4 append");
            cudaFree(d_st);
            host.kq = down(d_kq, rows * HD);
            host.ks = down(d_ks, rows * 4);
            host.vq4 = down(reinterpret_cast<const k::block_q4_0*>(d_vq4), rows * 8);
        }
        (void) rot_k;
        (void) rot_v;
        const auto hk = down(d_k, K_raw.size()), hv = down(d_v, V_raw.size());
        host.sh_k.resize(hk.size());
        host.sh_v.resize(hv.size());
        for (size_t i = 0; i < hk.size(); ++i) {
            host.sh_k[i] = f2h(hk[i]);
            host.sh_v[i] = f2h(hv[i]);
        }
        cudaFree(d_k);
        cudaFree(d_v);
    }

    void set_meta(int sink_v, int valid_f, cudaStream_t cs = nullptr) {
        host.sink_valid = sink_v;
        host.valid_from = valid_f;
        if (d_meta != nullptr) {
            const int32_t m[2] = {sink_v, valid_f};
            if (cs) ck(cudaMemcpyAsync(d_meta, m, sizeof m, cudaMemcpyHostToDevice, cs), "meta async");
            else ck(cudaMemcpy(d_meta, m, sizeof m, cudaMemcpyHostToDevice), "meta sync");
        }
    }

    ~DevFixture() {
        for (void* p : {(void*) d_meta, (void*) d_table, (void*) d_kf16, (void*) d_vf16, (void*) d_kq, (void*) d_vq,
                        (void*) d_ks, (void*) d_vs, (void*) d_kq4, (void*) d_vq4, (void*) d_kq80, (void*) d_vq51,
                        (void*) d_sh_k, (void*) d_sh_v})
            if (p) cudaFree(p);
    }
};

void build_sel(int p, int cap, const k::QsaShapes& s, int32_t* step_out, int32_t* ids_out, std::mt19937& rng) {
    k::qsa_step_fill(step_out, p, s);
    const int wd = step_out[k::kStepWidth];
    if (wd == p + 1) {
        for (int i = 0; i < wd; ++i) ids_out[i] = i;
        return;
    }
    // Always include sink blocks [0..16), some mid blocks, and recent tail blocks so shadow+quant both fire!
    const int n_blk = (p + 1) / PAGE;
    std::vector<int> chosen;
    for (int b = 0; b < std::min(16, n_blk); ++b) chosen.push_back(b);
    for (int b = std::max(16, n_blk - 160); b < n_blk; ++b) chosen.push_back(b);
    std::vector<int> mid;
    for (int b = 16; b < std::max(16, n_blk - 160); ++b) mid.push_back(b);
    std::shuffle(mid.begin(), mid.end(), rng);
    const int need_blk = 512;
    for (int b : mid) {
        if ((int) chosen.size() >= need_blk) break;
        chosen.push_back(b);
    }
    std::sort(chosen.begin(), chosen.end());
    std::vector<int> cells;
    for (int b : chosen)
        for (int c = 0; c < PAGE; ++c) cells.push_back(b * PAGE + c);
    for (int c = n_blk * PAGE; c <= p; ++c) cells.push_back(c);
    std::sort(cells.begin(), cells.end());
    cells.resize(wd);
    for (int i = 0; i < wd; ++i) ids_out[i] = cells[i];
    for (int i = wd; i < cap; ++i) ids_out[i] = 0;
}

void run_shape_suite(int nh, cudaStream_t cs) {
    q4::active_shape_index_ref() = (nh == 16) ? q4::kA3bShape : q4::kFlashShape;
    const k::QsaShapes s = make_shapes(nh);
    const int cap = (int) k::qsa_selection_width(k::kTopkMaxCells, s);
    const size_t sf = k::qsa_decode_attn_scratch_floats(cap, s);
    std::printf("\n=== Shape nh=%d (G=%d) ===\n", nh, nh / NKV);

    std::mt19937 rng(100 + nh);
    std::normal_distribution<float> nd(0.f, 0.8f);

    // ---- S1: Short context (ctx = 384 <= M + N, M = 64, N = 512) ----
    std::printf("[S1] Short context (ctx=384 <= M=64 + N=512)\n");
    {
        const int CTX = 384, NQ = 16;
        std::vector<float> K((size_t) CTX * NKV * HD), V((size_t) CTX * NKV * HD);
        for (auto& x : K) x = nd(rng);
        for (auto& x : V) x = nd(rng);
        std::vector<float> Q((size_t) NQ * nh * HD), Qfull((size_t) NQ * nh * 2 * HD);
        for (auto& x : Q) x = nd(rng);
        for (auto& x : Qfull) x = nd(rng);

        std::vector<int32_t> h_steps((size_t) NQ * k::kStepCount), h_ids((size_t) NQ * cap);
        for (int r = 0; r < NQ; ++r)
            build_sel(CTX - NQ + r, cap, s, h_steps.data() + r * k::kStepCount, h_ids.data() + r * cap, rng);

        float* d_q = dalloc<float>(Q.size());
        float* d_qrot = dalloc<float>(Q.size());
        float* d_qf = dalloc<float>(Qfull.size());
        int32_t* d_steps = dalloc<int32_t>(h_steps.size());
        int32_t* d_ids = dalloc<int32_t>(h_ids.size());
        float* d_scr = dalloc<float>(sf * NQ);
        float* d_out = dalloc<float>((size_t) NQ * nh * HD);
        float* d_gat = dalloc<float>((size_t) NQ * nh * HD);
        uint16_t* d_out16 = dalloc<uint16_t>((size_t) NQ * nh * HD);
        up(d_q, Q);
        up(d_qrot, Q);
        k::fwht256_inplace_cuda(d_qrot, (int64_t) NQ * nh, cs);
        up(d_qf, Qfull);
        up(d_steps, h_steps);
        up(d_ids, h_ids);
        ck(cudaStreamSynchronize(cs), "S1 setup");
        const auto Q_rot = down(d_qrot, Q.size());

        DevFixture fp16_ref, int8_sh, fp4_sh, k8v5_sh, k8v4_sh;
        fp16_ref.init(0, CTX, 0, 0, K, V, s, cs, 1);
        int8_sh.init(1, CTX, 64, 512, K, V, s, cs, 2);
        fp4_sh.init(6, CTX, 64, 512, K, V, s, cs, 3, true);
        k8v5_sh.init(7, CTX, 64, 512, K, V, s, cs, 4);
        k8v4_sh.init(3, CTX, 64, 512, K, V, s, cs, 5);

        // INT8 + shadow vs pure FP16 on qsa_decode_attn_batch -> 0.00e+00 bit-exact!
        k::qsa_decode_attn_batch(d_q, fp16_ref.pools, d_ids, d_steps, cap, s, d_scr, d_out, NQ, cs);
        ck(cudaStreamSynchronize(cs), "fp16 dec");
        const auto ref_fp16 = down(d_out, (size_t) NQ * nh * HD);

        k::qsa_decode_attn_batch(d_q, int8_sh.pools, d_ids, d_steps, cap, s, d_scr, d_out, NQ, cs);
        ck(cudaStreamSynchronize(cs), "int8 sh dec");
        check_exact("S1 INT8+shadow decode_attn vs FP16", down(d_out, (size_t) NQ * nh * HD), ref_fp16);

        k::qsa_dec_attn(d_q, int8_sh.pools, d_ids, d_steps, cap, s, d_scr, d_out, NQ, cs, d_qf, d_gat);
        ck(cudaStreamSynchronize(cs), "int8 sh dec_attn");
        check_rel("S1 INT8+shadow qsa_dec_attn vs FP64", down(d_gat, (size_t) NQ * nh * HD),
                  apply_gate_host(ref_fp16, Qfull, nh, NQ), 1.5e-3);

        // NVFP4 + shadow (BF16 dual-write in registers!)
        const auto ref_fp4 = cpu_ref_attn(Q_rot, fp4_sh.host, h_ids, h_steps, cap, nh, NQ, true);
        k::qsa_dec_attn(d_qrot, fp4_sh.pools, d_ids, d_steps, cap, s, d_scr, d_out, NQ, cs, d_qf, d_gat, nullptr,
                        nullptr, true);
        ck(cudaStreamSynchronize(cs), "fp4 sh dec_attn");
        check_rel("S1 NVFP4+shadow qsa_dec_attn vs rotated FP64", down(d_gat, (size_t) NQ * nh * HD),
                  apply_gate_host(ref_fp4, Qfull, nh, NQ), 2.0e-3);

        // K8V5 + shadow & K8V4 + shadow
        const auto ref_k8v5 = cpu_ref_attn(Q_rot, k8v5_sh.host, h_ids, h_steps, cap, nh, NQ, true);
        k::qsa_decode_attn_batch(d_qrot, k8v5_sh.pools, d_ids, d_steps, cap, s, d_scr, d_out, NQ, cs);
        k::fwht256_inplace_cuda(d_out, (int64_t) NQ * nh, cs);
        ck(cudaStreamSynchronize(cs), "k8v5 sh dec");
        check_rel("S1 K8V5+shadow decode_attn vs rotated FP64", down(d_out, (size_t) NQ * nh * HD), ref_k8v5, 1.0e-3);

        const auto ref_k8v4 = cpu_ref_attn(Q, k8v4_sh.host, h_ids, h_steps, cap, nh, NQ, true);
        k::qsa_decode_attn_batch(d_q, k8v4_sh.pools, d_ids, d_steps, cap, s, d_scr, d_out, NQ, cs);
        k::fwht256_inplace_cuda(d_out, (int64_t) NQ * nh, cs);
        ck(cudaStreamSynchronize(cs), "k8v4 sh dec");
        check_rel("S1 K8V4+shadow decode_attn vs V-rot FP64", down(d_out, (size_t) NQ * nh * HD), ref_k8v4, 1.0e-3);

        // Gather fallback parity (kv_gather_q8_step / kv_gather_q4_step / kv_gather_k8v5_step)
        uint16_t* d_gk = dalloc<uint16_t>((size_t) cap * NKV * HD);
        uint16_t* d_gv = dalloc<uint16_t>((size_t) cap * NKV * HD);
        k::kv_gather_q8_step(int8_sh.d_kq, int8_sh.d_vq, int8_sh.d_ks, int8_sh.d_vs, int8_sh.d_table, d_ids, d_steps,
                             cap, s, d_gk, d_gv, cs, &int8_sh.pools.shadow);
        ck(cudaStreamSynchronize(cs), "gather q8");
        const auto gk = down(d_gk, (size_t) (CTX - NQ + 1) * NKV * HD);
        size_t gdiff = 0;
        for (size_t i = 0; i < gk.size(); ++i) gdiff += (gk[i] != int8_sh.host.sh_k[i]);
        if (gdiff != 0) ++g_fail;
        std::printf("  %-52s diff=%zu/%zu  %s\n", "S1 kv_gather_q8_step shadow bit-exact", gdiff, gk.size(),
                    gdiff == 0 ? "ok" : "FAIL");

        for (void* p : {(void*) d_q, (void*) d_qrot, (void*) d_qf, (void*) d_steps, (void*) d_ids, (void*) d_scr,
                        (void*) d_out, (void*) d_gat, (void*) d_out16, (void*) d_gk, (void*) d_gv})
            cudaFree(p);
    }

    // ---- S2: Mixed shadow + quantized (ctx = 3072 > idx_top_k = 2048, M = 64, N = 512) ----
    std::printf("[S2] Mixed shadow+quant (ctx=3072, M=64, N=512)\n");
    {
        const int CTX = 3072, NQ = 16;
        std::vector<float> K((size_t) CTX * NKV * HD), V((size_t) CTX * NKV * HD);
        for (auto& x : K) x = nd(rng);
        for (auto& x : V) x = nd(rng);
        std::vector<float> Q((size_t) NQ * nh * HD), Qfull((size_t) NQ * nh * 2 * HD);
        for (auto& x : Q) x = nd(rng);
        for (auto& x : Qfull) x = nd(rng);

        // Queries span [CTX - NQ, CTX), selecting sink + middle quantized + tail shadow
        std::vector<int32_t> h_steps((size_t) NQ * k::kStepCount), h_ids((size_t) NQ * cap);
        for (int r = 0; r < NQ; ++r)
            build_sel(CTX - NQ + r, cap, s, h_steps.data() + r * k::kStepCount, h_ids.data() + r * cap, rng);

        float* d_q = dalloc<float>(Q.size());
        float* d_qrot = dalloc<float>(Q.size());
        float* d_qf = dalloc<float>(Qfull.size());
        uint16_t* d_qb = dalloc<uint16_t>(Q.size());
        uint16_t* d_qfb = dalloc<uint16_t>(Qfull.size());
        std::vector<uint16_t> h_qb(Q.size()), h_qfb(Qfull.size());
        for (size_t i = 0; i < Q.size(); ++i) h_qb[i] = f2bf(Q[i]);
        for (size_t i = 0; i < Qfull.size(); ++i) h_qfb[i] = f2bf(Qfull[i]);
        up(d_q, Q);
        up(d_qrot, Q);
        k::fwht256_inplace_cuda(d_qrot, (int64_t) NQ * nh, cs);
        up(d_qf, Qfull);
        up(d_qb, h_qb);
        up(d_qfb, h_qfb);
        int32_t* d_steps = dalloc<int32_t>(h_steps.size());
        int32_t* d_ids = dalloc<int32_t>(h_ids.size());
        up(d_steps, h_steps);
        up(d_ids, h_ids);
        float* d_scr = dalloc<float>(sf * NQ);
        float* d_out = dalloc<float>((size_t) NQ * nh * HD);
        float* d_gat = dalloc<float>((size_t) NQ * nh * HD);
        uint16_t* d_out16 = dalloc<uint16_t>((size_t) NQ * nh * HD);
        const uint64_t ub = k::qsa_prompt_union_scratch_bytes(NQ) + 512;
        uint8_t* d_uscr = dalloc<uint8_t>(ub);
        ck(cudaStreamSynchronize(cs), "S2 setup");
        const auto Q_rot = down(d_qrot, Q.size());

        DevFixture fp4_sh, int8_sh, k8v5_sh, k8v4_sh;
        fp4_sh.init(6, CTX, 64, 512, K, V, s, cs, 21);
        int8_sh.init(1, CTX, 64, 512, K, V, s, cs, 22);
        k8v5_sh.init(7, CTX, 64, 512, K, V, s, cs, 23);
        k8v4_sh.init(3, CTX, 64, 512, K, V, s, cs, 24);

        const auto ref_fp4 = cpu_ref_attn(Q_rot, fp4_sh.host, h_ids, h_steps, cap, nh, NQ, true);
        const auto ref_fp4_g = apply_gate_host(ref_fp4, Qfull, nh, NQ);
        const auto ref_int8 = cpu_ref_attn(Q, int8_sh.host, h_ids, h_steps, cap, nh, NQ, false);
        const auto ref_int8_g = apply_gate_host(ref_int8, Qfull, nh, NQ);
        const auto ref_k8v5 = cpu_ref_attn(Q_rot, k8v5_sh.host, h_ids, h_steps, cap, nh, NQ, true);
        const auto ref_k8v4 = cpu_ref_attn(Q, k8v4_sh.host, h_ids, h_steps, cap, nh, NQ, true);

        // Decode/verify paths
        k::qsa_dec_attn(d_qrot, fp4_sh.pools, d_ids, d_steps, cap, s, d_scr, d_out, NQ, cs, d_qf, d_gat, nullptr,
                        nullptr, true);
        ck(cudaStreamSynchronize(cs), "S2 fp4 dec");
        check_rel("S2 NVFP4 qsa_dec_attn mixed", down(d_gat, ref_fp4_g.size()), ref_fp4_g, 2.5e-3);

        k::qsa_dec_attn(d_q, int8_sh.pools, d_ids, d_steps, cap, s, d_scr, d_out, NQ, cs, d_qf, d_gat);
        ck(cudaStreamSynchronize(cs), "S2 int8 dec");
        check_rel("S2 INT8 qsa_dec_attn mixed", down(d_gat, ref_int8_g.size()), ref_int8_g, 2.0e-3);

        k::qsa_decode_attn_batch(d_qrot, k8v5_sh.pools, d_ids, d_steps, cap, s, d_scr, d_out, NQ, cs);
        k::fwht256_inplace_cuda(d_out, (int64_t) NQ * nh, cs);
        ck(cudaStreamSynchronize(cs), "S2 k8v5 dec");
        check_rel("S2 K8V5 decode_attn mixed", down(d_out, ref_k8v5.size()), ref_k8v5, 1.0e-3);

        k::qsa_decode_attn_batch(d_q, k8v4_sh.pools, d_ids, d_steps, cap, s, d_scr, d_out, NQ, cs);
        k::fwht256_inplace_cuda(d_out, (int64_t) NQ * nh, cs);
        ck(cudaStreamSynchronize(cs), "S2 k8v4 dec");
        check_rel("S2 K8V4 decode_attn mixed", down(d_out, ref_k8v4.size()), ref_k8v4, 1.0e-3);

        // Prefill paths per shape
        if (nh == 16) {
            if (k::qsa_prompt_union_nvfp4_ready()) {
                const bool launched = k::qsa_prompt_attn_union_bf16(d_qb, fp4_sh.pools, d_ids, d_steps, cap, s, d_qfb,
                                                                    d_out16, NQ, d_uscr, ub, cs);
                ck(cudaStreamSynchronize(cs), "S2 G=8 fp4 prompt");
                const auto o16 = down(d_out16, ref_fp4_g.size());
                std::vector<float> of(o16.size());
                for (size_t i = 0; i < o16.size(); ++i) of[i] = h2f(o16[i]);
                if (!launched) ++g_fail;
                check_rel("S2 G=8 NVFP4 prompt_union_bf16 mixed", of, ref_fp4_g, 5.0e-3);
            }
            const bool u_ok = k::qsa_prompt_attn_union(d_q, int8_sh.pools, d_ids, d_steps, cap, s, d_out, nullptr,
                                                       nullptr, NQ, d_uscr, ub, cs);
            ck(cudaStreamSynchronize(cs), "S2 G=8 int8 prompt");
            if (!u_ok) ++g_fail;
            check_rel("S2 G=8 INT8 prompt_union mixed", down(d_out, ref_int8.size()), ref_int8, 2.5e-3);
        } else {
            const bool g_fp4 = k::qsa_prompt_attn_gated(d_q, fp4_sh.pools, d_ids, d_steps, cap, s, d_qf, d_out16, NQ, cs);
            ck(cudaStreamSynchronize(cs), "S2 G=12 fp4 prompt");
            if (!g_fp4) ++g_fail;
            const auto o16 = down(d_out16, ref_fp4_g.size());
            std::vector<float> of(o16.size());
            for (size_t i = 0; i < o16.size(); ++i) of[i] = h2f(o16[i]);
            check_rel("S2 G=12 NVFP4 prompt_gated mixed", of, ref_fp4_g, 3.0e-3);

            const bool g_i8 = k::qsa_prompt_attn_gated(d_q, int8_sh.pools, d_ids, d_steps, cap, s, d_qf, d_out16, NQ, cs);
            ck(cudaStreamSynchronize(cs), "S2 G=12 int8 prompt");
            if (!g_i8) ++g_fail;
            const auto o16i = down(d_out16, ref_int8_g.size());
            std::vector<float> ofi(o16i.size());
            for (size_t i = 0; i < o16i.size(); ++i) ofi[i] = h2f(o16i[i]);
            check_rel("S2 G=12 INT8 prompt_gated mixed", ofi, ref_int8_g, 2.5e-3);

            const bool b_k8v5 = k::qsa_prompt_attn_batch(d_qrot, k8v5_sh.pools, d_ids, d_steps, cap, s, d_out, NQ, cs);
            k::fwht256_inplace_cuda(d_out, (int64_t) NQ * nh, cs);
            ck(cudaStreamSynchronize(cs), "S2 G=12 k8v5 prompt");
            if (!b_k8v5) ++g_fail;
            check_rel("S2 G=12 K8V5 prompt_batch mixed", down(d_out, ref_k8v5.size()), ref_k8v5, 2.0e-3);

            const bool b_k8v4 = k::qsa_prompt_attn_batch(d_q, k8v4_sh.pools, d_ids, d_steps, cap, s, d_out, NQ, cs);
            k::fwht256_inplace_cuda(d_out, (int64_t) NQ * nh, cs);
            ck(cudaStreamSynchronize(cs), "S2 G=12 k8v4 prompt");
            if (!b_k8v4) ++g_fail;
            check_rel("S2 G=12 K8V4 prompt_batch mixed", down(d_out, ref_k8v4.size()), ref_k8v4, 2.0e-3);
        }

        for (void* p : {(void*) d_q, (void*) d_qrot, (void*) d_qf, (void*) d_qb, (void*) d_qfb, (void*) d_steps,
                        (void*) d_ids, (void*) d_scr, (void*) d_out, (void*) d_gat, (void*) d_out16, (void*) d_uscr})
            cudaFree(p);
    }

    // ---- S3: Multi-chunk prefill (T = 1536 > tail_cap = 1024) + shadow_chunk + kv_shadow_commit ----
    std::printf("[S3] Multi-chunk prefill (T=1536 > tail_cap=1024) + commit + decode\n");
    {
        const int T = 1536, TOTAL = 2 * T + 4, M = 64, N = 512, TCAP = k::kv_shadow_tail_cap(N);
        std::vector<float> K((size_t) TOTAL * NKV * HD), V((size_t) TOTAL * NKV * HD);
        for (auto& x : K) x = nd(rng);
        for (auto& x : V) x = nd(rng);
        // Build fixture with ring populated for chunk 0 [0, T), then run chunk 1 [T, 2T) via shadow_chunk + commit!
        DevFixture fx;
        fx.init(6, TOTAL, M, N, K, V, s, cs, 33);
        // Zero ring and replay chunk 0 then chunk 1 cleanly using shadow_chunk + kv_shadow_commit
        ck(cudaMemset(fx.d_sh_k, 0, (size_t) (M + TCAP) * NKV * HD * sizeof(uint16_t)), "zero sh_k");
        ck(cudaMemset(fx.d_sh_v, 0, (size_t) (M + TCAP) * NKV * HD * sizeof(uint16_t)), "zero sh_v");
        float* d_k = dalloc<float>(K.size());
        float* d_v = dalloc<float>(V.size());
        up(d_k, K);
        up(d_v, V);
        k::fwht256_inplace_cuda(d_k, (int64_t) TOTAL * NKV, cs);
        k::fwht256_inplace_cuda(d_v, (int64_t) TOTAL * NKV, cs);
        uint16_t* d_ck = dalloc<uint16_t>((size_t) T * NKV * HD);
        uint16_t* d_cv = dalloc<uint16_t>((size_t) T * NKV * HD);

        // Chunk 0: [0, T) -> append to chunk, commit to ring
        k::kv_shadow_append_f32(fx.pools.shadow, 0, T, d_k, d_v, s, cs, d_ck, d_cv);
        k::kv_shadow_commit(fx.pools.shadow, d_ck, d_cv, 0, T, s, cs);

        // Chunk 1: [T, 2T) -> append to chunk, attend over boundary queries [T, T+8) & [2T-8, 2T) BEFORE commit!
        k::kv_shadow_append_f32(fx.pools.shadow, T, T, d_k + (size_t) T * NKV * HD, d_v + (size_t) T * NKV * HD, s, cs,
                                d_ck, d_cv);
        k::QsaAttnPools cpools = fx.pools;
        cpools.shadow.chunk_k = d_ck;
        cpools.shadow.chunk_v = d_cv;
        cpools.shadow.chunk_pos0 = T;

        const std::vector<int> qpos = {T, T + 1, T + 255, T + 512, 2 * T - 2, 2 * T - 1};
        const int NQ = (int) qpos.size();
        std::vector<float> Q((size_t) NQ * nh * HD), Qfull((size_t) NQ * nh * 2 * HD);
        for (auto& x : Q) x = nd(rng);
        for (auto& x : Qfull) x = nd(rng);
        std::vector<int32_t> h_steps((size_t) NQ * k::kStepCount), h_ids((size_t) NQ * cap);
        for (int r = 0; r < NQ; ++r)
            build_sel(qpos[r], cap, s, h_steps.data() + r * k::kStepCount, h_ids.data() + r * cap, rng);
        float* d_q = dalloc<float>(Q.size());
        float* d_qf = dalloc<float>(Qfull.size());
        int32_t* d_steps = dalloc<int32_t>(h_steps.size());
        int32_t* d_ids = dalloc<int32_t>(h_ids.size());
        float* d_scr = dalloc<float>(sf * NQ);
        float* d_out = dalloc<float>((size_t) NQ * nh * HD);
        float* d_gat = dalloc<float>((size_t) NQ * nh * HD);
        up(d_q, Q);
        k::fwht256_inplace_cuda(d_q, (int64_t) NQ * nh, cs);
        up(d_qf, Qfull);
        up(d_steps, h_steps);
        up(d_ids, h_ids);
        ck(cudaStreamSynchronize(cs), "S3 prep");
        const auto Q_rot = down(d_q, Q.size());

        k::qsa_dec_attn(d_q, cpools, d_ids, d_steps, cap, s, d_scr, d_out, NQ, cs, d_qf, d_gat, nullptr, nullptr, true);
        // Commit chunk 1 -> then append 4 decode tokens at [2T, 2T+4) straight to ring and attend!
        k::kv_shadow_commit(fx.pools.shadow, d_ck, d_cv, T, T, s, cs);
        ck(cudaStreamSynchronize(cs), "S3 chunk1");
        const auto ref_c1 = apply_gate_host(cpu_ref_attn(Q_rot, fx.host, h_ids, h_steps, cap, nh, NQ, true), Qfull, nh, NQ);
        check_rel("S3 chunk1 pre-commit mixed (0 overwrite)", down(d_gat, ref_c1.size()), ref_c1, 2.5e-3);

        // Post-commit decode at 2T..2T+3
        k::kv_shadow_append_f32(fx.pools.shadow, 2 * T, 4, d_k + (size_t) (2 * T) * NKV * HD,
                                d_v + (size_t) (2 * T) * NKV * HD, s, cs);
        std::vector<int32_t> d_st_h((size_t) 4 * k::kStepCount), d_id_h((size_t) 4 * cap);
        for (int r = 0; r < 4; ++r)
            build_sel(2 * T + r, cap, s, d_st_h.data() + r * k::kStepCount, d_id_h.data() + r * cap, rng);
        up(d_steps, d_st_h);
        up(d_ids, d_id_h);
        k::qsa_dec_attn(d_q, fx.pools, d_ids, d_steps, cap, s, d_scr, d_out, 4, cs, d_qf, d_gat, nullptr, nullptr, true);
        ck(cudaStreamSynchronize(cs), "S3 post-commit decode");
        std::vector<float> Qr4(Q_rot.begin(), Q_rot.begin() + (size_t) 4 * nh * HD);
        std::vector<float> Qf4(Qfull.begin(), Qfull.begin() + (size_t) 4 * nh * 2 * HD);
        const auto ref_dec = apply_gate_host(cpu_ref_attn(Qr4, fx.host, d_id_h, d_st_h, cap, nh, 4, true), Qf4, nh, 4);
        check_rel("S3 post-commit follow-up decode", down(d_gat, ref_dec.size()), ref_dec, 2.5e-3);

        for (void* p : {(void*) d_k, (void*) d_v, (void*) d_ck, (void*) d_cv, (void*) d_q, (void*) d_qf,
                        (void*) d_steps, (void*) d_ids, (void*) d_scr, (void*) d_out, (void*) d_gat})
            cudaFree(p);
    }

    // ---- S4: Batched 4-slot heterogeneous QsaSegSlot bit-exact vs solo ----
    std::printf("[S4] Batched 4-slot heterogeneous QsaSegSlot bit-exact vs solo\n");
    for (int fmt : {6, 1, 7}) {
        const int NS = 4;
        const int lens[NS] = {1, 4, 2, 8};
        const int ctxs[NS] = {300, 1200, 2600, 3050};
        const int metas[NS][2] = {{64, 0}, {64, 0}, {64, 2400}, {0, 2900}};
        int R = 0;
        for (int i = 0; i < NS; ++i) R += lens[i];

        std::vector<DevFixture> fx(NS);
        std::vector<k::QsaSegSlot> hs(NS);
        for (int i = 0; i < NS; ++i) {
            std::vector<float> K((size_t) (ctxs[i] + lens[i]) * NKV * HD);
            std::vector<float> V((size_t) (ctxs[i] + lens[i]) * NKV * HD);
            for (auto& x : K) x = nd(rng);
            for (auto& x : V) x = nd(rng);
            fx[i].init(fmt, ctxs[i] + lens[i], 64, 512, K, V, s, cs, (uint32_t) (400 + fmt * 10 + i));
            fx[i].set_meta(metas[i][0], metas[i][1]);
            hs[i].k_q = fx[i].d_kq; hs[i].v_q = fx[i].d_vq; hs[i].k_scale = fx[i].d_ks; hs[i].v_scale = fx[i].d_vs;
            hs[i].k_q4 = fx[i].d_kq4; hs[i].v_q4 = fx[i].d_vq4; hs[i].k_q80 = fx[i].d_kq80; hs[i].v_q51 = fx[i].d_vq51;
            hs[i].kv_fp4 = (fmt == 6); hs[i].page_table = fx[i].d_table; hs[i].shadow = fx[i].pools.shadow;
            hs[i].max_cells = ctxs[i] + lens[i];
        }
        k::QsaSegSlot* d_slots = dalloc<k::QsaSegSlot>(NS);
        up(d_slots, hs);
        std::vector<k::QsaSeg> rows(R), segs(R, k::QsaSeg{-1, 0, 0, 0});
        std::vector<int32_t> h_steps((size_t) R * k::kStepCount), h_ids((size_t) R * cap);
        std::vector<int> row_slot(R);
        for (int i = 0, r0 = 0; i < NS; r0 += lens[i], ++i) {
            segs[i] = {i, r0, lens[i], 0};
            for (int j = 0; j < lens[i]; ++j) {
                const int r = r0 + j;
                rows[r] = {i, r0, lens[i], 0}; row_slot[r] = i;
                build_sel(ctxs[i] + j, cap, s, h_steps.data() + r * k::kStepCount, h_ids.data() + r * cap, rng);
            }
        }
        k::QsaSeg *d_rows = dalloc<k::QsaSeg>(R), *d_segs = dalloc<k::QsaSeg>(R);
        up(d_rows, rows); up(d_segs, segs);
        std::vector<float> Q((size_t) R * nh * HD), Qfull((size_t) R * nh * 2 * HD);
        for (auto& x : Q) x = nd(rng);
        for (auto& x : Qfull) x = nd(rng);
        float *d_q = dalloc<float>(Q.size()), *d_qf = dalloc<float>(Qfull.size()), *d_scr = dalloc<float>(sf * R);
        int32_t *d_steps = dalloc<int32_t>(h_steps.size()), *d_ids = dalloc<int32_t>(h_ids.size());
        float *d_solo = dalloc<float>((size_t) R * nh * HD), *d_bat = dalloc<float>((size_t) R * nh * HD);
        float *d_gs = dalloc<float>((size_t) R * nh * HD), *d_gb = dalloc<float>((size_t) R * nh * HD);
        up(d_q, Q); up(d_qf, Qfull); up(d_steps, h_steps); up(d_ids, h_ids);

        const k::QsaSegTable tab{d_slots, d_rows, d_segs, R, R};
        if (fmt == 7) {
            for (int r = 0; r < R; ++r)
                k::qsa_decode_attn_batch(d_q + (size_t) r * nh * HD, fx[row_slot[r]].pools, d_ids + (size_t) r * cap,
                                         d_steps + r * k::kStepCount, cap, s, d_scr + sf * r,
                                         d_solo + (size_t) r * nh * HD, 1, cs);
            k::qsa_decode_attn_seg_k8v5(d_q, tab, d_ids, d_steps, cap, s, d_scr, d_bat, R, cs);
            ck(cudaStreamSynchronize(cs), "S4 k8v5");
            check_exact("S4 batched 4-slot K8V5 vs solo", down(d_bat, (size_t) R * nh * HD),
                        down(d_solo, (size_t) R * nh * HD));
        } else {
            const bool rot = (fmt == 6);
            for (int r = 0; r < R; ++r)
                k::qsa_dec_attn(d_q + (size_t) r * nh * HD, fx[row_slot[r]].pools, d_ids + (size_t) r * cap,
                                d_steps + r * k::kStepCount, cap, s, d_scr + sf * r, d_solo + (size_t) r * nh * HD, 1,
                                cs, d_qf + (size_t) r * nh * 2 * HD, d_gs + (size_t) r * nh * HD, nullptr, nullptr, rot);
            k::qsa_dec_attn_seg(d_q, tab, fmt, d_ids, d_steps, cap, s, d_scr, d_bat, R, cs, d_qf, d_gb, nullptr, rot);
            ck(cudaStreamSynchronize(cs), "S4 seg");
            check_exact(fmt == 6 ? "S4 batched 4-slot NVFP4 vs solo" : "S4 batched 4-slot INT8 vs solo",
                        down(d_gb, (size_t) R * nh * HD), down(d_gs, (size_t) R * nh * HD));
        }
        for (void* p : {(void*) d_slots, (void*) d_rows, (void*) d_segs, (void*) d_q, (void*) d_qf, (void*) d_steps,
                        (void*) d_ids, (void*) d_scr, (void*) d_solo, (void*) d_bat, (void*) d_gs, (void*) d_gb})
            cudaFree(p);
    }

    // ---- S5: CUDA graph capture & replay across rewind and legacy snapshot invalidate ----
    std::printf("[S5] CUDA graph replay across rewind & snapshot invalidate\n");
    for (int fmt : {6, 1}) {
        const int CTX = 1600, M = 64, N = 512, TCAP = k::kv_shadow_tail_cap(N), REWIND_POS = 600;
        std::vector<float> K((size_t) CTX * NKV * HD), V((size_t) CTX * NKV * HD);
        for (auto& x : K) x = nd(rng);
        for (auto& x : V) x = nd(rng);
        // Deliberately inject huge values into cells [1024, 1500) so ring slots [0..476) hold overwritten data!
        for (int p = 1024; p < 1500; ++p)
            for (int d = 0; d < NKV * HD; ++d) {
                K[(size_t) p * NKV * HD + d] = 12.0f;
                V[(size_t) p * NKV * HD + d] = -12.0f;
            }
        DevFixture fx;
        fx.init(fmt, CTX, M, N, K, V, s, cs, (uint32_t) (500 + fmt));

        std::vector<float> Q((size_t) nh * HD), Qfull((size_t) nh * 2 * HD);
        for (auto& x : Q) x = nd(rng);
        for (auto& x : Qfull) x = nd(rng);
        std::vector<int32_t> h_st(k::kStepCount), h_id(cap);
        build_sel(REWIND_POS, cap, s, h_st.data(), h_id.data(), rng);

        float *d_q = dalloc<float>(Q.size()), *d_qf = dalloc<float>(Qfull.size()), *d_scr = dalloc<float>(sf);
        float *d_out = dalloc<float>((size_t) nh * HD), *d_gat = dalloc<float>((size_t) nh * HD);
        int32_t *d_st = dalloc<int32_t>(k::kStepCount), *d_id = dalloc<int32_t>(cap);
        up(d_q, Q);
        if (fmt == 6) k::fwht256_inplace_cuda(d_q, nh, cs);
        up(d_qf, Qfull); up(d_st, h_st); up(d_id, h_id);
        ck(cudaStreamSynchronize(cs), "S5 prep");
        const auto Q_eff = down(d_q, Q.size());

        // Capture ONCE into a CUDA graph
        cudaGraph_t graph = nullptr;
        cudaGraphExec_t exec = nullptr;
        ck(cudaStreamBeginCapture(cs, cudaStreamCaptureModeThreadLocal), "S5 begin cap");
        k::qsa_dec_attn(d_q, fx.pools, d_id, d_st, cap, s, d_scr, d_out, 1, cs, d_qf, d_gat, nullptr, nullptr, fmt == 6);
        ck(cudaStreamEndCapture(cs, &graph), "S5 end cap");
        ck(cudaGraphInstantiate(&exec, graph, 0), "S5 inst");
        cudaGraphDestroy(graph);

        // Replay 1: Rewind from CTX=1600 -> REWIND_POS=600 (ring_floor = 1600 - 1024 = 576 -> valid_from = 576!)
        const int ring_floor = CTX - TCAP;
        fx.set_meta(M, ring_floor, cs);
        ck(cudaGraphLaunch(exec, cs), "S5 replay rewind");
        ck(cudaStreamSynchronize(cs), "S5 sync rewind");
        const auto ref_rw = apply_gate_host(cpu_ref_attn(Q_eff, fx.host, h_id, h_st, cap, nh, 1, fmt == 6), Qfull, nh, 1);
        check_rel(fmt == 6 ? "S5 NVFP4 graph replay after rewind" : "S5 INT8 graph replay after rewind",
                  down(d_gat, ref_rw.size()), ref_rw, 2.5e-3);

        // Replay 2: Legacy snapshot invalidate {0, REWIND_POS + 1} (no graph re-capture!)
        fx.set_meta(0, REWIND_POS + 1, cs);
        ck(cudaGraphLaunch(exec, cs), "S5 replay inv");
        ck(cudaStreamSynchronize(cs), "S5 sync inv");
        const auto ref_inv = apply_gate_host(cpu_ref_attn(Q_eff, fx.host, h_id, h_st, cap, nh, 1, fmt == 6), Qfull, nh, 1);
        check_rel(fmt == 6 ? "S5 NVFP4 graph replay after invalidate" : "S5 INT8 graph replay after invalidate",
                  down(d_gat, ref_inv.size()), ref_inv, 2.5e-3);

        cudaGraphExecDestroy(exec);
        for (void* p : {(void*) d_q, (void*) d_qf, (void*) d_st, (void*) d_id, (void*) d_scr, (void*) d_out, (void*) d_gat})
            cudaFree(p);
    }
}

}  // namespace

int main() {
    cudaStream_t cs = nullptr;
    ck(cudaStreamCreate(&cs), "stream");
    run_shape_suite(16, cs);   // G=8 (Qwen4-35B-A3B / Qwen4-MoE)
    run_shape_suite(24, cs);   // G=12 (Qwen3.8-Flash-Next)
    cudaStreamDestroy(cs);
    std::printf("\nqwen4exp_qsa_shadow_parity: %s (%d failures)\n", g_fail == 0 ? "PASS" : "FAIL", g_fail);
    return g_fail == 0 ? 0 : 1;
}
