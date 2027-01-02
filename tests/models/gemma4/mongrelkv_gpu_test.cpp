// tests/models/gemma4/mongrelkv_gpu_test.cpp - real Blackwell SM120 CUDA tests for Gemma 4 MongrelKV hydration,
// FP64 proportional RoPE rebasing, and empty-SWA prefix/interior masking (zero prior-tenant leakage or dilution).
#include "basalt/core/mongrelkv.hpp"
#include "basalt/core/mongrelkv_upload.hpp"
#include "basalt/models/gemma4/kernels.hpp"

#include <mongrelkv.h>

#include <cuda_runtime.h>

#include <algorithm>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstring>
#include <limits>
#include <string>
#include <vector>

using namespace basalt::core;
using namespace basalt::models::gemma4;

namespace {

int g_failures = 0;

void check(bool cond, const std::string& msg) {
    if (!cond) {
        ++g_failures;
        std::fprintf(stderr, "FAIL: %s\n", msg.c_str());
    }
}

bool cuda_ok(cudaError_t e, const char* what) {
    if (e != cudaSuccess) {
        ++g_failures;
        std::fprintf(stderr, "CUDA FAIL (%s): %s\n", what, cudaGetErrorString(e));
        return false;
    }
    return true;
}

// Reference FP32 attention for one query head over keys in [lo, hi] skipping [skip_lo, skip_hi).
void cpu_attn_ref(const float* q_head, const std::vector<float>& k_all, const std::vector<float>& v_all,
                  int n_kv, int hd, int kv_head, int lo, int hi, int skip_lo, int skip_hi, float* out_head) {
    double m = -std::numeric_limits<double>::infinity();
    std::vector<double> scores;
    std::vector<int> keys;
    for (int t = lo; t <= hi; ++t) {
        if (t >= skip_lo && t < skip_hi) continue;
        const float* kt = k_all.data() + ((size_t) t * n_kv + kv_head) * hd;
        double s = 0.0;
        for (int d = 0; d < hd; ++d) s += (double) q_head[d] * (double) kt[d];
        scores.push_back(s);
        keys.push_back(t);
        if (s > m) m = s;
    }
    std::fill(out_head, out_head + hd, 0.0f);
    if (keys.empty()) return;
    double l = 0.0;
    std::vector<double> acc(hd, 0.0);
    for (size_t idx = 0; idx < keys.size(); ++idx) {
        const double w = std::exp(scores[idx] - m);
        l += w;
        const float* vt = v_all.data() + ((size_t) keys[idx] * n_kv + kv_head) * hd;
        for (int d = 0; d < hd; ++d) acc[d] += w * (double) vt[d];
    }
    for (int d = 0; d < hd; ++d) out_head[d] = (float) (acc[d] / l);
}

void test_global_mkkv_rope_hydration(KvType kv_type, float tol) {
    const int n_head = 4, n_kv = 2, hd = 256, rot = 64;
    const int pos_offset = 6;
    const int n_page = 8;
    const int total = pos_offset + n_page + 2;  // 16 positions total

    LayerShape sh{n_head, n_kv, hd, rot, /*window=*/0, /*one=*/false};
    const int rb = kv_row_bytes(hd, kv_type);

    // Deterministic host K/V for all `total` positions (already RoPE'd at [0..pos_offset) and [pos_offset+n_page..total)).
    // For [pos_offset, pos_offset+n_page), simulate an MKKV page encoded at [0..n_page) and rebased by +pos_offset!
    std::vector<float> k_ref((size_t) total * n_kv * hd);
    std::vector<float> v_ref((size_t) total * n_kv * hd);
    for (int t = 0; t < total; ++t) {
        for (int h = 0; h < n_kv; ++h) {
            for (int d = 0; d < hd; ++d) {
                const size_t idx = ((size_t) t * n_kv + h) * hd + d;
                k_ref[idx] = std::sin(0.07f * (float) (t + 1) + 0.03f * (float) (d + h * 17)) * 0.5f;
                v_ref[idx] = std::cos(0.05f * (float) (t + 1) + 0.02f * (float) (d + h * 11)) * 0.5f;
            }
        }
    }

    // Rebase [pos_offset, pos_offset+n_page) with proportional RoPE delta = +pos_offset
    StagedMkkvPage sp;
    sp.n_tokens = (uint32_t) n_page;
    sp.n_kv_heads = (uint16_t) n_kv;
    StagedMkkvLayer page_layer;
    page_layer.layer_id = 5;
    page_layer.head_dim = (uint16_t) hd;
    page_layer.is_global = true;
    const size_t span = (size_t) n_page * n_kv * hd;
    const size_t off0 = (size_t) pos_offset * n_kv * hd;
    page_layer.k_f32.assign(k_ref.begin() + (std::ptrdiff_t) off0, k_ref.begin() + (std::ptrdiff_t) (off0 + span));
    page_layer.v_f32.assign(v_ref.begin() + (std::ptrdiff_t) off0, v_ref.begin() + (std::ptrdiff_t) (off0 + span));
    sp.layers.push_back(std::move(page_layer));

    std::string rerr;
    check(mongrelkv_rebase_mkkv_rope(sp, (int64_t) pos_offset, MK_ROPE_PROPORTIONAL, (size_t) (rot * 2),
                                     1000000.0, 1.0, false, 0.0, rerr),
          "global RoPE rebase failed: " + rerr);
    std::copy(sp.layers[0].k_f32.begin(), sp.layers[0].k_f32.end(), k_ref.begin() + (std::ptrdiff_t) off0);

    // Pack all cells using mongrelkv_pack_gemma4_head (exact runtime KV representation)
    const Gemma4KvPacking pack_fmt = kv_type == KvType::F16 ? Gemma4KvPacking::F16
                                   : kv_type == KvType::F8  ? Gemma4KvPacking::F8
                                                            : Gemma4KvPacking::F4;
    std::vector<uint8_t> k_packed((size_t) total * n_kv * rb);
    std::vector<uint8_t> v_packed((size_t) total * n_kv * rb);
    for (int t = 0; t < total; ++t) {
        for (int h = 0; h < n_kv; ++h) {
            const size_t src_off = ((size_t) t * n_kv + h) * hd;
            const size_t dst_off = ((size_t) t * n_kv + h) * rb;
            std::string perr;
            check(mongrelkv_pack_gemma4_head(k_ref.data() + src_off, hd, pack_fmt, /*apply_hadamard256=*/kv_type == KvType::F4,
                                             k_packed.data() + dst_off, perr), "pack K: " + perr);
            check(mongrelkv_pack_gemma4_head(v_ref.data() + src_off, hd, pack_fmt, /*apply_hadamard256=*/false,
                                             v_packed.data() + dst_off, perr), "pack V: " + perr);
        }
    }

    // Query at last position (total - 1). For KvType::F4 (hd == 256), prep_kernel applies
    // the orthonormal 256-point Walsh-Hadamard transform to both Q and K (attn.cu:173).
    std::vector<float> q_host((size_t) n_head * hd);
    for (size_t i = 0; i < q_host.size(); ++i) q_host[i] = std::sin(0.11f * (float) (i + 1)) * 0.4f;
    std::vector<float> q_dev = q_host;
    if (kv_type == KvType::F4 && hd == 256) {
        for (int h = 0; h < n_head; ++h) {
            float* qh = q_dev.data() + (size_t) h * hd;
            for (int len = 1; len < 256; len <<= 1) {
                for (int base = 0; base < 256; base += 2 * len) {
                    for (int j = 0; j < len; ++j) {
                        const float a = qh[base + j];
                        const float b = qh[base + j + len];
                        qh[base + j] = a + b;
                        qh[base + j + len] = a - b;
                    }
                }
            }
            for (int d = 0; d < 256; ++d) qh[d] *= 0.0625f;
        }
    }
    const int32_t pos_host = total - 1;

    void *d_k = nullptr, *d_v = nullptr;
    float *d_q = nullptr, *d_out = nullptr, *d_scratch = nullptr;
    int32_t* d_pos = nullptr;
    const size_t scratch_n = attn_scratch_floats(1, n_head, hd);
    check(cuda_ok(cudaMalloc(&d_k, k_packed.size()), "malloc k"), "malloc k");
    check(cuda_ok(cudaMalloc(&d_v, v_packed.size()), "malloc v"), "malloc v");
    check(cuda_ok(cudaMalloc(&d_q, q_dev.size() * sizeof(float)), "malloc q"), "malloc q");
    check(cuda_ok(cudaMalloc(&d_out, q_host.size() * sizeof(float)), "malloc out"), "malloc out");
    check(cuda_ok(cudaMalloc(&d_scratch, scratch_n * sizeof(float)), "malloc scratch"), "malloc scratch");
    check(cuda_ok(cudaMalloc(&d_pos, sizeof(int32_t)), "malloc pos"), "malloc pos");
    cudaMemcpy(d_k, k_packed.data(), k_packed.size(), cudaMemcpyHostToDevice);
    cudaMemcpy(d_v, v_packed.data(), v_packed.size(), cudaMemcpyHostToDevice);
    cudaMemcpy(d_q, q_dev.data(), q_dev.size() * sizeof(float), cudaMemcpyHostToDevice);
    cudaMemcpy(d_pos, &pos_host, sizeof(int32_t), cudaMemcpyHostToDevice);

    Attn a;
    a.q = d_q;
    a.pos = d_pos;
    a.sh = sh;
    a.kv_type = kv_type;
    a.kv.c[0] = {d_k, d_v, total, 0, 0, 0, 0};
    a.max_keys = total;
    a.scratch = d_scratch;
    a.out = d_out;
    attn_decode(a, 1, nullptr);
    check(cuda_ok(cudaDeviceSynchronize(), "sync global decode"), "sync global decode");

    std::vector<float> out_gpu(q_host.size());
    cudaMemcpy(out_gpu.data(), d_out, out_gpu.size() * sizeof(float), cudaMemcpyDeviceToHost);

    double max_err = 0.0;
    const int grp = n_head / n_kv;
    for (int h = 0; h < n_head; ++h) {
        std::vector<float> ref(hd);
        cpu_attn_ref(q_host.data() + (size_t) h * hd, k_ref, v_ref, n_kv, hd, h / grp, 0, total - 1, 0, 0, ref.data());
        for (int d = 0; d < hd; ++d) {
            const float g = out_gpu[(size_t) h * hd + d];
            check(std::isfinite(g), "global output must be finite");
            max_err = std::max(max_err, std::abs((double) g - (double) ref[d]));
        }
    }
    check(max_err < tol, "global MKKV hydration attention error " + std::to_string(max_err) + " >= " + std::to_string(tol));

    cudaFree(d_k);
    cudaFree(d_v);
    cudaFree(d_q);
    cudaFree(d_out);
    cudaFree(d_scratch);
    cudaFree(d_pos);
}

void test_empty_swa_skip(int skip_lo, int skip_hi, bool test_prompt_kernel) {
    const int n_head = 4, n_kv = 2, hd = 256, rot = 64, window = 32;
    const int cap = 64;
    const int total = skip_hi + 4;  // 4 live continuation tokens past the empty SWA span
    LayerShape sh{n_head, n_kv, hd, rot, window, /*one=*/false};
    const int rb = kv_row_bytes(hd, KvType::F16);

    // Plant finite valid KV outside [skip_lo, skip_hi), and adversarial NaN + huge canary values INSIDE [skip_lo, skip_hi)!
    std::vector<float> k_ref((size_t) total * n_kv * hd, 0.0f);
    std::vector<float> v_ref((size_t) total * n_kv * hd, 0.0f);
    std::vector<uint8_t> k_packed((size_t) cap * n_kv * rb, 0);
    std::vector<uint8_t> v_packed((size_t) cap * n_kv * rb, 0);

    for (int t = 0; t < total; ++t) {
        const int cell = t % cap;
        for (int h = 0; h < n_kv; ++h) {
            const size_t src_off = ((size_t) t * n_kv + h) * hd;
            const size_t dst_off = ((size_t) cell * n_kv + h) * rb;
            if (t >= skip_lo && t < skip_hi) {
                // Adversarial prior-tenant poison: mix of huge +1e4 canary and FP16 NaN (0x7E00)!
                for (int d = 0; d < hd; ++d) {
                    const uint16_t poison = ((t + d) & 1) ? 0x7E00u : 0x7000u;
                    std::memcpy(k_packed.data() + dst_off + d * 2, &poison, 2);
                    std::memcpy(v_packed.data() + dst_off + d * 2, &poison, 2);
                }
            } else {
                for (int d = 0; d < hd; ++d) {
                    k_ref[src_off + d] = std::sin(0.09f * (float) (t + 1) + 0.03f * (float) (d + h * 13)) * 0.4f;
                    v_ref[src_off + d] = std::cos(0.07f * (float) (t + 1) + 0.04f * (float) (d + h * 7)) * 0.6f;
                }
                std::string perr;
                check(mongrelkv_pack_gemma4_head(k_ref.data() + src_off, hd, Gemma4KvPacking::F16, false,
                                                 k_packed.data() + dst_off, perr), "pack SWA K: " + perr);
                check(mongrelkv_pack_gemma4_head(v_ref.data() + src_off, hd, Gemma4KvPacking::F16, false,
                                                 v_packed.data() + dst_off, perr), "pack SWA V: " + perr);
            }
        }
    }

    const int n_rows = test_prompt_kernel ? 4 : 1;
    const int pos0 = skip_hi;
    std::vector<float> q_host((size_t) n_rows * n_head * hd);
    for (size_t i = 0; i < q_host.size(); ++i) q_host[i] = std::sin(0.17f * (float) (i + 1)) * 0.35f;
    std::vector<int32_t> pos_host(n_rows);
    for (int r = 0; r < n_rows; ++r) pos_host[r] = test_prompt_kernel ? (pos0 + r) : (total - 1);

    void *d_k = nullptr, *d_v = nullptr;
    float *d_q = nullptr, *d_out = nullptr, *d_scratch = nullptr;
    int32_t* d_pos = nullptr;
    const size_t scratch_n = attn_scratch_floats(n_rows, n_head, hd);
    cudaMalloc(&d_k, k_packed.size());
    cudaMalloc(&d_v, v_packed.size());
    cudaMalloc(&d_q, q_host.size() * sizeof(float));
    cudaMalloc(&d_out, q_host.size() * sizeof(float));
    cudaMalloc(&d_scratch, scratch_n * sizeof(float));
    cudaMalloc(&d_pos, (size_t) n_rows * sizeof(int32_t));
    cudaMemcpy(d_k, k_packed.data(), k_packed.size(), cudaMemcpyHostToDevice);
    cudaMemcpy(d_v, v_packed.data(), v_packed.size(), cudaMemcpyHostToDevice);
    cudaMemcpy(d_q, q_host.data(), q_host.size() * sizeof(float), cudaMemcpyHostToDevice);
    cudaMemcpy(d_pos, pos_host.data(), (size_t) n_rows * sizeof(int32_t), cudaMemcpyHostToDevice);

    SegKv seg{d_k, d_v, cap, 0, 0, (int32_t) skip_lo, (int32_t) skip_hi};
    if (test_prompt_kernel) {
        AttnPrompt ap;
        ap.q = d_q;
        ap.pos0 = pos0;
        ap.sh = sh;
        ap.kv_type = KvType::F16;
        ap.kv = seg;
        ap.out = d_out;
        attn_prompt(ap, n_rows, nullptr);
    } else {
        Attn a;
        a.q = d_q;
        a.pos = d_pos;
        a.sh = sh;
        a.kv_type = KvType::F16;
        a.kv.c[0] = seg;
        a.max_keys = window;
        a.scratch = d_scratch;
        a.out = d_out;
        attn_decode(a, n_rows, nullptr);
    }
    check(cuda_ok(cudaDeviceSynchronize(), "sync swa skip"), "sync swa skip");

    std::vector<float> out_gpu(q_host.size());
    cudaMemcpy(out_gpu.data(), d_out, out_gpu.size() * sizeof(float), cudaMemcpyDeviceToHost);

    double max_err = 0.0;
    const int grp = n_head / n_kv;
    for (int r = 0; r < n_rows; ++r) {
        const int p = pos_host[r];
        const int lo = std::max(0, p - window + 1);
        for (int h = 0; h < n_head; ++h) {
            std::vector<float> ref(hd);
            cpu_attn_ref(q_host.data() + ((size_t) r * n_head + h) * hd, k_ref, v_ref, n_kv, hd, h / grp,
                         lo, p, skip_lo, skip_hi, ref.data());
            for (int d = 0; d < hd; ++d) {
                const float g = out_gpu[((size_t) r * n_head + h) * hd + d];
                check(std::isfinite(g), "SWA skip leaked NaN/Inf from poisoned skipped slots");
                max_err = std::max(max_err, std::abs((double) g - (double) ref[d]));
            }
        }
    }
    check(max_err < 2e-3, "SWA skip attention error " + std::to_string(max_err) +
                              " (skip=[" + std::to_string(skip_lo) + "," + std::to_string(skip_hi) + "), prompt=" +
                              std::to_string(test_prompt_kernel) + ")");

    cudaFree(d_k);
    cudaFree(d_v);
    cudaFree(d_q);
    cudaFree(d_out);
    cudaFree(d_scratch);
    cudaFree(d_pos);
}

void test_gpu_contiguous_and_wrap_split_upload_clear() {
    cudaStream_t stream = nullptr;
    check(cuda_ok(cudaStreamCreate(&stream), "create upload test stream"), "create stream");

    auto run_upload_case = [&](const char* label, bool is_ring, int64_t cap, int64_t pos0, int64_t n_tok,
                               size_t row_b, int64_t stride_mult) {
        const int64_t stride = stride_mult == 0 ? 0 : (int64_t) (row_b * (size_t) stride_mult);
        const size_t pitch = stride == 0 ? row_b : (size_t) stride;
        const size_t total_cells = (size_t) (is_ring ? cap : std::max<int64_t>(cap, pos0 + n_tok));
        const size_t dev_bytes = total_cells * pitch;
        constexpr uint8_t kCanary = 0xA5u;

        std::vector<uint8_t> src((size_t) n_tok * row_b);
        for (int64_t t = 0; t < n_tok; ++t) {
            for (size_t b = 0; b < row_b; ++b) {
                src[(size_t) t * row_b + b] = static_cast<uint8_t>(((t * 37 + (int64_t) b * 13 + 7) & 0xFF));
            }
        }
        // Build exact per-token reference host image initialized with kCanary
        std::vector<uint8_t> expected(dev_bytes, kCanary);
        for (int64_t t = 0; t < n_tok; ++t) {
            const int64_t cell = is_ring ? ((pos0 + t) % cap) : (pos0 + t);
            std::memcpy(expected.data() + (size_t) cell * pitch, src.data() + (size_t) t * row_b, row_b);
        }

        uint8_t* d_buf = nullptr;
        check(cuda_ok(cudaMalloc(&d_buf, dev_bytes), label), label);
        check(cuda_ok(cudaMemsetAsync(d_buf, kCanary, dev_bytes, stream), label), label);
        check(cuda_ok(mongrelkv_upload_kv_rows_async(d_buf, stride, cap, is_ring, pos0, src.data(), n_tok, row_b, stream),
                      label),
              label);
        check(cuda_ok(cudaStreamSynchronize(stream), label), label);

        std::vector<uint8_t> got(dev_bytes, 0u);
        check(cuda_ok(cudaMemcpy(got.data(), d_buf, dev_bytes, cudaMemcpyDeviceToHost), label), label);
        check(got == expected, std::string("GPU upload parity mismatch: ") + label);
        cudaFree(d_buf);
    };

    // Full linear (packed & strided pooled)
    run_upload_case("full_packed", false, 256, 17, 64, 512, 0);
    run_upload_case("full_strided_pooled", false, 256, 17, 64, 512, 5);
    // SWA ring: no-wrap, wraparound, over-capacity wraparound (both packed & strided pooled)
    run_upload_case("ring_nowrap_packed", true, 64, 10, 20, 256, 0);
    run_upload_case("ring_nowrap_pooled", true, 64, 10, 20, 256, 4);
    run_upload_case("ring_wrap_packed", true, 64, 50, 30, 256, 0);
    run_upload_case("ring_wrap_pooled", true, 64, 50, 30, 256, 4);
    run_upload_case("ring_overcap_packed", true, 64, 50, 150, 256, 0);
    run_upload_case("ring_overcap_pooled", true, 64, 50, 150, 256, 4);
    run_upload_case("ring_exactcap_offset_pooled", true, 64, 27, 64, 256, 3);

    // Sparse SWA ring clear: partial no-wrap, partial wrap, full-ring (>= cap), packed & strided pooled
    auto run_clear_case = [&](const char* label, int64_t cap, int64_t pos0, int64_t n_tok, size_t row_b,
                              int64_t stride_mult) {
        const int64_t stride = stride_mult == 0 ? 0 : (int64_t) (row_b * (size_t) stride_mult);
        const size_t pitch = stride == 0 ? row_b : (size_t) stride;
        const size_t dev_bytes = (size_t) cap * pitch;
        constexpr uint8_t kCanary = 0x5Au;

        std::vector<uint8_t> expected(dev_bytes, kCanary);
        const int64_t clear_n = std::min<int64_t>(n_tok, cap);
        for (int64_t t = 0; t < clear_n; ++t) {
            const int64_t cell = (pos0 + t) % cap;
            std::memset(expected.data() + (size_t) cell * pitch, 0, row_b);
        }

        uint8_t* d_buf = nullptr;
        check(cuda_ok(cudaMalloc(&d_buf, dev_bytes), label), label);
        check(cuda_ok(cudaMemsetAsync(d_buf, kCanary, dev_bytes, stream), label), label);
        check(cuda_ok(mongrelkv_clear_kv_ring_async(d_buf, stride, cap, pos0, n_tok, row_b, stream), label), label);
        check(cuda_ok(cudaStreamSynchronize(stream), label), label);

        std::vector<uint8_t> got(dev_bytes, 0xFFu);
        check(cuda_ok(cudaMemcpy(got.data(), d_buf, dev_bytes, cudaMemcpyDeviceToHost), label), label);
        check(got == expected, std::string("GPU clear ring parity mismatch: ") + label);
        cudaFree(d_buf);
    };

    run_clear_case("clear_nowrap_packed", 64, 8, 12, 256, 0);
    run_clear_case("clear_nowrap_pooled", 64, 8, 12, 256, 4);
    run_clear_case("clear_wrap_packed", 64, 55, 20, 256, 0);
    run_clear_case("clear_wrap_pooled", 64, 55, 20, 256, 4);
    run_clear_case("clear_full_packed", 64, 19, 100, 256, 0);
    run_clear_case("clear_full_pooled", 64, 19, 100, 256, 4);

    // End-to-end wire-backed direct parallel pack (with on-the-fly RoPE) + contiguous upload -> attn_decode parity
    {
        const int n_head = 4, n_kv = 2, hd = 256, rot = 64, pos_offset = 6, n_page = 8, total = pos_offset + n_page + 2;
        LayerShape sh{n_head, n_kv, hd, rot, 0, false};
        const int rb = kv_row_bytes(hd, KvType::F16);
        const size_t cell_b = (size_t) n_kv * (size_t) rb;

        std::vector<float> k_ref((size_t) total * n_kv * hd), v_ref((size_t) total * n_kv * hd);
        for (size_t i = 0; i < k_ref.size(); ++i) {
            k_ref[i] = std::sin(0.05f * (float) (i + 1)) * 0.45f;
            v_ref[i] = std::cos(0.04f * (float) (i + 1)) * 0.45f;
        }
        // Encode [pos_offset, pos_offset + n_page) as MKKV v1 BF16 wire page
        StagedMkkvPage enc_src;
        enc_src.scope = MK_SCOPE_FA_5_11_17_23;
        enc_src.n_tokens = (uint32_t) n_page;
        enc_src.n_kv_heads = (uint16_t) n_kv;
        const size_t off0 = (size_t) pos_offset * n_kv * hd;
        const size_t span = (size_t) n_page * n_kv * hd;
        for (uint16_t lid : {uint16_t(5), uint16_t(11), uint16_t(17), uint16_t(23)}) {
            StagedMkkvLayer l;
            l.layer_id = lid;
            l.head_dim = (uint16_t) hd;
            l.is_global = true;
            l.quant = MK_MKKV_QUANT_BF16;
            l.k_f32.assign(k_ref.begin() + (std::ptrdiff_t) off0, k_ref.begin() + (std::ptrdiff_t) (off0 + span));
            l.v_f32.assign(v_ref.begin() + (std::ptrdiff_t) off0, v_ref.begin() + (std::ptrdiff_t) (off0 + span));
            enc_src.layers.push_back(std::move(l));
        }
        std::vector<uint8_t> wire;
        std::string err;
        check(mongrelkv_encode_mkkv_page(enc_src, false, MK_MKKV_QUANT_BF16, false, wire, err), "encode e2e wire");
        mk_mkkv_page_t cp{};
        check(mk_mkkv_parse(wire.data(), wire.size(), 0, &cp) == MK_OK, "parse e2e wire");
        StagedMkkvPage wp;
        wp.version = cp.version;
        wp.scope = cp.scope;
        wp.n_kv_heads = cp.n_kv_heads;
        wp.n_tokens = cp.n_tokens;
        wp.raw_wire = wire;
        for (size_t i = 0; i < cp.n_layers; ++i) {
            StagedMkkvLayer sl;
            sl.layer_id = cp.layers[i].layer_id;
            sl.head_dim = cp.layers[i].head_dim;
            sl.is_global = cp.layers[i].is_global != 0u;
            sl.quant = cp.layers[i].quant;
            sl.k_data_off = (size_t) (cp.layers[i].k_data - wire.data());
            sl.k_data_len = cp.layers[i].k_data_len;
            sl.v_data_off = (size_t) (cp.layers[i].v_data - wire.data());
            sl.v_data_len = cp.layers[i].v_data_len;
            wp.layers.push_back(std::move(sl));
        }
        mk_mkkv_page_free(&cp);

        // Direct wire pack with on-the-fly RoPE for layer 0
        std::vector<uint8_t> k_page_packed((size_t) n_page * cell_b), v_page_packed((size_t) n_page * cell_b);
        Gemma4RopeRebaseConfig rcfg{pos_offset, MK_ROPE_PROPORTIONAL, (size_t) (rot * 2), 1000000.0, 1.0};
        check(mongrelkv_pack_gemma4_mkkv_layer(wp, 0u, Gemma4KvPacking::F16, false, &rcfg,
                                               k_page_packed.data(), v_page_packed.data(), err),
              "direct e2e wire pack: " + err);

        // Rebase reference host copy so CPU attention matches the quantized+rebased page
        StagedMkkvPage ref_mat = wp;
        check(mongrelkv_materialize_mkkv_f32(ref_mat, err), "ref mat");
        check(mongrelkv_rebase_mkkv_rope(ref_mat, pos_offset, MK_ROPE_PROPORTIONAL, (size_t) (rot * 2), 1000000.0, 1.0,
                                         false, 0.0, err),
              "ref rebase");
        std::copy(ref_mat.layers[0].k_f32.begin(), ref_mat.layers[0].k_f32.end(), k_ref.begin() + (std::ptrdiff_t) off0);
        std::copy(ref_mat.layers[0].v_f32.begin(), ref_mat.layers[0].v_f32.end(), v_ref.begin() + (std::ptrdiff_t) off0);

        std::vector<uint8_t> k_all((size_t) total * cell_b), v_all((size_t) total * cell_b);
        for (int t = 0; t < total; ++t) {
            for (int h = 0; h < n_kv; ++h) {
                const size_t soff = ((size_t) t * n_kv + h) * hd;
                const size_t doff = (size_t) t * cell_b + (size_t) h * rb;
                mongrelkv_pack_gemma4_head(k_ref.data() + soff, hd, Gemma4KvPacking::F16, false, k_all.data() + doff, err);
                mongrelkv_pack_gemma4_head(v_ref.data() + soff, hd, Gemma4KvPacking::F16, false, v_all.data() + doff, err);
            }
        }
        // Upload full prefix/suffix then overwrite [pos_offset, pos_offset+n_page) with pooled strided mongrelkv_upload_kv_rows_async!
        const int64_t pool_cs = (int64_t) (cell_b * 3u);
        uint8_t *d_pool_k = nullptr, *d_pool_v = nullptr;
        float *d_q = nullptr, *d_out = nullptr, *d_scr = nullptr;
        int32_t* d_pos = nullptr;
        cudaMalloc(&d_pool_k, (size_t) total * (size_t) pool_cs);
        cudaMalloc(&d_pool_v, (size_t) total * (size_t) pool_cs);
        cudaMalloc(&d_q, (size_t) n_head * hd * sizeof(float));
        cudaMalloc(&d_out, (size_t) n_head * hd * sizeof(float));
        cudaMalloc(&d_scr, attn_scratch_floats(1, n_head, hd) * sizeof(float));
        cudaMalloc(&d_pos, sizeof(int32_t));
        check(cuda_ok(mongrelkv_upload_kv_rows_async(d_pool_k, pool_cs, total, false, 0, k_all.data(), total, cell_b, stream),
                      "e2e base K"),
              "e2e base K");
        check(cuda_ok(mongrelkv_upload_kv_rows_async(d_pool_v, pool_cs, total, false, 0, v_all.data(), total, cell_b, stream),
                      "e2e base V"),
              "e2e base V");
        check(cuda_ok(mongrelkv_upload_kv_rows_async(d_pool_k, pool_cs, total, false, pos_offset, k_page_packed.data(),
                                                     n_page, cell_b, stream),
                      "e2e page K"),
              "e2e page K");
        check(cuda_ok(mongrelkv_upload_kv_rows_async(d_pool_v, pool_cs, total, false, pos_offset, v_page_packed.data(),
                                                     n_page, cell_b, stream),
                      "e2e page V"),
              "e2e page V");
        std::vector<float> q_host((size_t) n_head * hd);
        for (size_t i = 0; i < q_host.size(); ++i) q_host[i] = std::sin(0.13f * (float) (i + 1)) * 0.4f;
        const int32_t pos_val = total - 1;
        cudaMemcpyAsync(d_q, q_host.data(), q_host.size() * sizeof(float), cudaMemcpyHostToDevice, stream);
        cudaMemcpyAsync(d_pos, &pos_val, sizeof(int32_t), cudaMemcpyHostToDevice, stream);
        Attn a;
        a.q = d_q;
        a.pos = d_pos;
        a.sh = sh;
        a.kv_type = KvType::F16;
        a.kv.c[0] = {d_pool_k, d_pool_v, total, pool_cs, pool_cs, 0, 0};
        a.max_keys = total;
        a.scratch = d_scr;
        a.out = d_out;
        attn_decode(a, 1, stream);
        check(cuda_ok(cudaStreamSynchronize(stream), "e2e attn sync"), "e2e attn sync");
        std::vector<float> out_gpu(q_host.size());
        cudaMemcpy(out_gpu.data(), d_out, out_gpu.size() * sizeof(float), cudaMemcpyDeviceToHost);
        double max_err = 0.0;
        for (int h = 0; h < n_head; ++h) {
            std::vector<float> ref(hd);
            cpu_attn_ref(q_host.data() + (size_t) h * hd, k_ref, v_ref, n_kv, hd, h / (n_head / n_kv), 0, total - 1,
                         0, 0, ref.data());
            for (int d = 0; d < hd; ++d) max_err = std::max(max_err, std::abs((double) out_gpu[(size_t) h * hd + d] - ref[d]));
        }
        check(max_err < 2e-3, "e2e wire->direct-pack->pooled-upload attn error: " + std::to_string(max_err));
        cudaFree(d_pool_k);
        cudaFree(d_pool_v);
        cudaFree(d_q);
        cudaFree(d_out);
        cudaFree(d_scr);
        cudaFree(d_pos);
    }

    cudaStreamDestroy(stream);
}

}  // namespace

int main() {
    int count = 0;
    if (cudaGetDeviceCount(&count) != cudaSuccess || count == 0) {
        std::printf("gemma4_mongrelkv_gpu_test: no CUDA device, skipping (77)\n");
        return 77;
    }
    test_global_mkkv_rope_hydration(KvType::F16, 2e-3f);
    test_global_mkkv_rope_hydration(KvType::F8, 3e-2f);
    test_global_mkkv_rope_hydration(KvType::F4, 8e-2f);

    // Empty-SWA skip for pos_offset == 0 (both decode and prompt tensor-core kernels)
    test_empty_swa_skip(0, 12, /*test_prompt_kernel=*/false);
    test_empty_swa_skip(0, 12, /*test_prompt_kernel=*/true);
    // Empty-SWA skip for pos_offset > 0 (interior span [6, 18), prefix [0, 6) preserved, zero dilution!)
    test_empty_swa_skip(6, 18, /*test_prompt_kernel=*/false);
    test_empty_swa_skip(6, 18, /*test_prompt_kernel=*/true);

    // Contiguous & wrap-split upload/clear parity (packed + strided pooled + ring overcap + e2e wire->attn)
    test_gpu_contiguous_and_wrap_split_upload_clear();

    if (g_failures > 0) {
        std::fprintf(stderr, "gemma4_mongrelkv_gpu_test: %d failure(s)\n", g_failures);
        return 1;
    }
    std::printf("gemma4_mongrelkv_gpu_test: ALL PASSED on Blackwell CUDA\n");
    return 0;
}
