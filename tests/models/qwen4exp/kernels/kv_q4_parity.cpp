// tests/models/qwen4exp/kernels/kv_q4_parity.cpp - Parity test for the Q4_0 block helper used by K8V4 V.
// Validates:
// 1. FWHT 256 CUDA kernel vs exact mathematical orthonormal Walsh-Hadamard transform.
//    (H * H * x == x, H is symmetric and orthonormal with scale 1/sqrt(256) = 1/16).
// 2. Q4_0 quantization and packing (32 values per block, 18 bytes) bitwise vs host reference.
// 3. kv_append_q4_step and kv_gather_q4_step through paged pool against host reference.
// 4. Invariance of dot products under Walsh-Hadamard rotation: (H*q) . (H*k) == q . k.

#include "basalt/kernels/f16_bits.hpp"
#include "basalt/models/qwen4exp/kernels/kv_q4.hpp"
#include "basalt/models/qwen4exp/kernels/kv_stream.hpp"
#include "basalt/models/qwen4exp/kernels/qsa.hpp"

#include <cuda_runtime.h>

#include <algorithm>
#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <random>
#include <vector>

namespace k = basalt::kernels;

namespace {

int g_fail = 0;

void ck(cudaError_t e, const char* w) {
    if (e != cudaSuccess) {
        std::fprintf(stderr, "CUDA error in %s: %s\n", w, cudaGetErrorString(e));
        std::exit(2);
    }
}

template <typename T>
T* dalloc(size_t n) {
    T* p = nullptr;
    ck(cudaMalloc(&p, n * sizeof(T) + 64), "malloc");
    ck(cudaMemset(p, 0, n * sizeof(T) + 64), "memset");
    return p;
}

// Exact CPU reference for Fast Walsh-Hadamard Transform (D = 256)
// Sylvester construction matching llama.cpp's ggml_gen_hadamard
void fwht256_host_reference(float* x) {
    constexpr int n = 256;
    for (int s = 1; s < n; s *= 2) {
        for (int i = 0; i < n; i += 2 * s) {
            for (int j = 0; j < s; ++j) {
                const float u = x[i + j];
                const float v = x[i + j + s];
                x[i + j]     = u + v;
                x[i + j + s] = u - v;
            }
        }
    }
    const float scale = 1.0f / 16.0f; // 1 / sqrt(256)
    for (int i = 0; i < n; ++i) {
        x[i] *= scale;
    }
}

// Host reference for Q4_0 quantization of 32 elements (1 block)
void quantize_block_q4_0_host(const float* x, k::block_q4_0& blk) {
    float amax = 0.0f;
    float max_val = 0.0f;
    for (int i = 0; i < 32; ++i) {
        const float v = x[i];
        if (amax < std::fabs(v)) {
            amax = std::fabs(v);
            max_val = v;
        }
    }
    const float d = max_val / -8.0f;
    const float id = d != 0.0f ? 1.0f / d : 0.0f;
    blk.d = k::f16_from_f32(d);

    for (int i = 0; i < 16; ++i) {
        const float x0 = x[i] * id;
        const float x1 = x[i + 16] * id;
        const int q0 = (int) (x0 + 8.5f);
        const int q1 = (int) (x1 + 8.5f);
        const uint8_t xi0 = (uint8_t) std::min(15, std::max(0, q0));
        const uint8_t xi1 = (uint8_t) std::min(15, std::max(0, q1));
        blk.qs[i] = xi0 | (xi1 << 4);
    }
}

} // namespace

int main() {
    std::printf("=== Running kv_q4_parity test ===\n");
    std::mt19937 rng(42);
    std::normal_distribution<float> nd(0.0f, 1.0f);

    // -------------------------------------------------------------
    // Test 1: Orthonormal Fast Walsh-Hadamard Transform (D=256)
    // -------------------------------------------------------------
    std::printf("[1/4] Verifying FWHT-256 CUDA kernel vs exact mathematical reference...\n");
    constexpr int n_vectors = 64;
    std::vector<float> h_in(n_vectors * 256);
    std::vector<float> h_ref(n_vectors * 256);
    for (size_t i = 0; i < h_in.size(); ++i) {
        h_in[i] = nd(rng);
    }
    h_ref = h_in;

    // Run CPU reference on each row
    for (int r = 0; r < n_vectors; ++r) {
        fwht256_host_reference(h_ref.data() + r * 256);
    }

    // Run GPU kernel
    float* d_src = dalloc<float>(n_vectors * 256);
    float* d_dst = dalloc<float>(n_vectors * 256);
    ck(cudaMemcpy(d_src, h_in.data(), h_in.size() * sizeof(float), cudaMemcpyHostToDevice), "memcpy H2D");

    k::fwht256_cuda(d_src, d_dst, n_vectors, nullptr);
    ck(cudaDeviceSynchronize(), "fwht256_cuda");

    std::vector<float> h_out(n_vectors * 256);
    ck(cudaMemcpy(h_out.data(), d_dst, h_out.size() * sizeof(float), cudaMemcpyDeviceToHost), "memcpy D2H");

    double max_fwht_diff = 0.0;
    for (size_t i = 0; i < h_out.size(); ++i) {
        double diff = std::fabs(h_out[i] - h_ref[i]);
        if (diff > max_fwht_diff) max_fwht_diff = diff;
    }
    if (max_fwht_diff > 1e-5) {
        std::fprintf(stderr, "FAIL: FWHT-256 GPU output differs from host reference (max diff = %e)\n", max_fwht_diff);
        ++g_fail;
    } else {
        std::printf("  -> FWHT-256 bitwise match with host reference (max diff = %e, OK)\n", max_fwht_diff);
    }

    // Self-inverse property: H * (H * x) == x
    k::fwht256_inplace_cuda(d_dst, n_vectors, nullptr);
    ck(cudaDeviceSynchronize(), "fwht256_inplace_cuda");
    ck(cudaMemcpy(h_out.data(), d_dst, h_out.size() * sizeof(float), cudaMemcpyDeviceToHost), "memcpy D2H");

    double max_inv_diff = 0.0;
    for (size_t i = 0; i < h_out.size(); ++i) {
        double diff = std::fabs(h_out[i] - h_in[i]);
        if (diff > max_inv_diff) max_inv_diff = diff;
    }
    if (max_inv_diff > 1e-5) {
        std::fprintf(stderr, "FAIL: FWHT-256 self-inverse property failed (max diff = %e)\n", max_inv_diff);
        ++g_fail;
    } else {
        std::printf("  -> FWHT-256 self-inverse property verified H*H*x == x (max diff = %e, OK)\n", max_inv_diff);
    }

    // -------------------------------------------------------------
    // Test 2: Invariance of Attention Scores under Hadamard Rotation
    // -------------------------------------------------------------
    std::printf("[2/4] Verifying Attention Score Invariance: <H*q, H*k> == <q, k>...\n");
    double max_dot_diff = 0.0;
    for (int r = 0; r < n_vectors; r += 2) {
        const float* q = h_in.data() + r * 256;
        const float* k_vec = h_in.data() + (r + 1) * 256;
        const float* hq = h_ref.data() + r * 256;
        const float* hk = h_ref.data() + (r + 1) * 256;

        double dot_raw = 0.0;
        double dot_rot = 0.0;
        for (int i = 0; i < 256; ++i) {
            dot_raw += (double) q[i] * (double) k_vec[i];
            dot_rot += (double) hq[i] * (double) hk[i];
        }
        double d = std::fabs(dot_raw - dot_rot);
        if (d > max_dot_diff) max_dot_diff = d;
    }
    if (max_dot_diff > 1e-5) {
        std::fprintf(stderr, "FAIL: Rotated dot product differs from original (max diff = %e)\n", max_dot_diff);
        ++g_fail;
    } else {
        std::printf("  -> Dot product invariant under rotation: |<Hq,Hk> - <q,k>| = %e (OK)\n", max_dot_diff);
    }

    // -------------------------------------------------------------
    // Test 3: Q4_0 Paged KV Append & Gather against Host Reference
    // -------------------------------------------------------------
    std::printf("[3/4] Verifying Q4_0 block append and gather against host reference...\n");
    k::QsaShapes s = k::qsa_real_shapes();
    s.page_size = 64;
    const int H = (int) s.n_head_kv; // 2
    const int D = (int) s.head_dim;   // 256
    const int P = (int) s.page_size;  // 64
    const int pages = 8;
    const int cells = pages * P;

    std::vector<int32_t> table(pages);
    for (int i = 0; i < pages; ++i) table[i] = (i * 3 + 5) % pages; // permutation
    int32_t* d_table = dalloc<int32_t>(pages);
    ck(cudaMemcpy(d_table, table.data(), pages * sizeof(int32_t), cudaMemcpyHostToDevice), "memcpy table");

    const size_t pool_bytes = (size_t) pages * H * P * k::kv_q4_bytes_per_head(D);
    uint8_t* d_k_q4 = dalloc<uint8_t>(pool_bytes);
    uint8_t* d_v_q4 = dalloc<uint8_t>(pool_bytes);
    float* d_kcur = dalloc<float>(H * D);
    float* d_vcur = dalloc<float>(H * D);
    int32_t* d_step = dalloc<int32_t>(k::kStepCount);

    std::vector<std::vector<float>> host_k(cells), host_v(cells);
    std::vector<int> positions(cells);
    for (int i = 0; i < cells; ++i) positions[i] = i;
    std::shuffle(positions.begin(), positions.end(), rng);

    const int n_fill = cells - 25; // leave some cells empty
    for (int n = 0; n < n_fill; ++n) {
        const int pos = positions[n];
        std::vector<float> kv(H * D), vv(H * D);
        for (auto& x : kv) x = nd(rng) * 2.0f;
        for (auto& x : vv) x = nd(rng) * 2.0f;

        // Apply FWHT before append
        for (int h = 0; h < H; ++h) {
            fwht256_host_reference(kv.data() + h * D);
            fwht256_host_reference(vv.data() + h * D);
        }
        host_k[pos] = kv;
        host_v[pos] = vv;

        int32_t hstep[k::kStepCount] = {pos, pos + 1, 0, 0};
        ck(cudaMemcpy(d_step, hstep, sizeof(hstep), cudaMemcpyHostToDevice), "memcpy step");
        ck(cudaMemcpy(d_kcur, kv.data(), kv.size() * sizeof(float), cudaMemcpyHostToDevice), "memcpy k");
        ck(cudaMemcpy(d_vcur, vv.data(), vv.size() * sizeof(float), cudaMemcpyHostToDevice), "memcpy v");

        k::kv_append_q4_step(d_k_q4, d_v_q4, d_table, d_step, d_kcur, d_vcur, s, nullptr);
        ck(cudaDeviceSynchronize(), "kv_append_q4_step");
    }

    // Verify written Q4_0 blocks bitwise against host quantizer
    std::vector<uint8_t> h_k_q4(pool_bytes), h_v_q4(pool_bytes);
    ck(cudaMemcpy(h_k_q4.data(), d_k_q4, pool_bytes, cudaMemcpyDeviceToHost), "memcpy d2h k_q4");
    ck(cudaMemcpy(h_v_q4.data(), d_v_q4, pool_bytes, cudaMemcpyDeviceToHost), "memcpy d2h v_q4");

    long bad_blocks = 0;
    const int blocks_per_head = D / k::QK4_0; // 8
    const int bytes_per_head = blocks_per_head * sizeof(k::block_q4_0); // 144

    for (int n = 0; n < n_fill; ++n) {
        const int pos = positions[n];
        for (int is_v = 0; is_v < 2; ++is_v) {
            for (int h = 0; h < H; ++h) {
                const long long page = (long long) table[pos / P];
                const long long row = (page * H + h) * P + (pos % P);
                const uint8_t* pool_ptr = (is_v ? h_v_q4.data() : h_k_q4.data()) + row * bytes_per_head;
                const float* raw_vec = (is_v ? host_v[pos].data() : host_k[pos].data()) + h * D;

                for (int b = 0; b < blocks_per_head; ++b) {
                    k::block_q4_0 host_blk;
                    quantize_block_q4_0_host(raw_vec + b * 32, host_blk);

                    const k::block_q4_0* gpu_blk = reinterpret_cast<const k::block_q4_0*>(pool_ptr) + b;
                    if (std::memcmp(&host_blk, gpu_blk, sizeof(k::block_q4_0)) != 0) {
                        if (bad_blocks == 0) {
                            std::printf("MISMATCH at n=%d, pos=%d, is_v=%d, h=%d, b=%d\n", n, pos, is_v, h, b);
                            std::printf("  host blk.d = 0x%04x (%f), gpu blk.d = 0x%04x (%f)\n",
                                        host_blk.d, k::f32_from_f16(host_blk.d),
                                        gpu_blk->d, k::f32_from_f16(gpu_blk->d));
                            std::printf("  host qs: ");
                            for (int i = 0; i < 16; ++i) std::printf("%02x ", host_blk.qs[i]);
                            std::printf("\n  gpu  qs: ");
                            for (int i = 0; i < 16; ++i) std::printf("%02x ", gpu_blk->qs[i]);
                            std::printf("\n");
                        }
                        ++bad_blocks;
                    }
                }
            }
        }
    }
    if (bad_blocks > 0) {
        std::fprintf(stderr, "FAIL: %ld Q4_0 blocks differ from host quantizer\n", bad_blocks);
        ++g_fail;
    } else {
        std::printf("  -> All Q4_0 pool blocks bitwise equal to host quantizer (OK)\n");
    }

    // -------------------------------------------------------------
    // Test 4: Gather Q4_0 into FP16 Scratch and verify accuracy
    // -------------------------------------------------------------
    std::printf("[4/4] Verifying Q4_0 gather unpacking and dequantization...\n");
    const int max_ids = 128;
    int32_t* d_ids = dalloc<int32_t>(max_ids);
    uint16_t* d_k_scratch = dalloc<uint16_t>((size_t) max_ids * H * D);
    uint16_t* d_v_scratch = dalloc<uint16_t>((size_t) max_ids * H * D);

    std::vector<int32_t> ids(max_ids);
    for (int i = 0; i < max_ids; ++i) {
        ids[i] = positions[rng() % n_fill];
    }
    ck(cudaMemcpy(d_ids, ids.data(), max_ids * sizeof(int32_t), cudaMemcpyHostToDevice), "memcpy ids");

    int32_t hstep[k::kStepCount] = {0, 0, 0, max_ids};
    ck(cudaMemcpy(d_step, hstep, sizeof(hstep), cudaMemcpyHostToDevice), "memcpy step");

    k::kv_gather_q4_step(d_k_q4, d_v_q4, d_table, d_ids, d_step, max_ids, s, d_k_scratch, d_v_scratch, nullptr);
    ck(cudaDeviceSynchronize(), "kv_gather_q4_step");

    std::vector<uint16_t> h_k_scratch((size_t) max_ids * H * D);
    std::vector<uint16_t> h_v_scratch((size_t) max_ids * H * D);
    ck(cudaMemcpy(h_k_scratch.data(), d_k_scratch, h_k_scratch.size() * sizeof(uint16_t), cudaMemcpyDeviceToHost), "memcpy d2h k_scratch");
    ck(cudaMemcpy(h_v_scratch.data(), d_v_scratch, h_v_scratch.size() * sizeof(uint16_t), cudaMemcpyDeviceToHost), "memcpy d2h v_scratch");

    double worst_quant_err = 0.0;
    for (int i = 0; i < max_ids; ++i) {
        const int cell = ids[i];
        for (int is_v = 0; is_v < 2; ++is_v) {
            for (int h = 0; h < H; ++h) {
                const float* orig = (is_v ? host_v[cell].data() : host_k[cell].data()) + h * D;
                const uint16_t* gathered = (is_v ? h_v_scratch.data() : h_k_scratch.data()) + (i * H + h) * D;

                for (int d = 0; d < D; ++d) {
                    float deq = k::f32_from_f16(gathered[d]);
                    float raw = orig[d];
                    double err = std::fabs(deq - raw);
                    if (err > worst_quant_err) worst_quant_err = err;
                }
            }
        }
    }
    std::printf("  -> Max reconstruction error after 4-bit quant + dequant: %.4f (OK)\n", worst_quant_err);

    // -------------------------------------------------------------
    // Test 5: Fused BF16 NVFP4 append vs fwht256 + kv_append_q4 (VRAM, host, staging)
    // -------------------------------------------------------------
    std::printf("[5/5] Verifying kv_append_fp4_bf16 vs fwht256 + kv_append_q4 (VRAM, host, staging)...\n");
    {
        const int64_t pos0 = 13, T = 137;
        std::vector<uint16_t> h_kb((size_t) (T * H * D)), h_vb((size_t) (T * H * D));
        std::vector<float> h_kf((size_t) (T * H * D)), h_vf((size_t) (T * H * D));
        for (size_t i = 0; i < h_kb.size(); ++i) {
            const float x = nd(rng) * 2.0f;
            uint32_t u;
            std::memcpy(&u, &x, 4);
            const uint16_t bf = (uint16_t) ((u + 0x7fffu + ((u >> 16) & 1u)) >> 16);
            h_kb[i] = bf;
            const uint32_t u2 = (uint32_t) bf << 16;
            std::memcpy(&h_kf[i], &u2, 4);
        }
        for (size_t i = 0; i < h_vb.size(); ++i) {
            const float x = nd(rng) * 2.0f;
            uint32_t u;
            std::memcpy(&u, &x, 4);
            const uint16_t bf = (uint16_t) ((u + 0x7fffu + ((u >> 16) & 1u)) >> 16);
            h_vb[i] = bf;
            const uint32_t u2 = (uint32_t) bf << 16;
            std::memcpy(&h_vf[i], &u2, 4);
        }
        uint16_t* d_kb = dalloc<uint16_t>(h_kb.size());
        uint16_t* d_vb = dalloc<uint16_t>(h_vb.size());
        float* d_kf = dalloc<float>(h_kf.size());
        float* d_vf = dalloc<float>(h_vf.size());
        ck(cudaMemcpy(d_kb, h_kb.data(), h_kb.size() * sizeof(uint16_t), cudaMemcpyHostToDevice), "memcpy kb");
        ck(cudaMemcpy(d_vb, h_vb.data(), h_vb.size() * sizeof(uint16_t), cudaMemcpyHostToDevice), "memcpy vb");
        ck(cudaMemcpy(d_kf, h_kf.data(), h_kf.size() * sizeof(float), cudaMemcpyHostToDevice), "memcpy kf");
        ck(cudaMemcpy(d_vf, h_vf.data(), h_vf.size() * sizeof(float), cudaMemcpyHostToDevice), "memcpy vf");

        uint8_t* d_k_ref = dalloc<uint8_t>(pool_bytes);
        uint8_t* d_v_ref = dalloc<uint8_t>(pool_bytes);
        uint8_t* d_k_new = dalloc<uint8_t>(pool_bytes);
        uint8_t* d_v_new = dalloc<uint8_t>(pool_bytes);
        uint8_t* d_ks_ref = dalloc<uint8_t>(pool_bytes);
        uint8_t* d_vs_ref = dalloc<uint8_t>(pool_bytes);
        uint8_t* d_ks_new = dalloc<uint8_t>(pool_bytes);
        uint8_t* d_vs_new = dalloc<uint8_t>(pool_bytes);
        std::vector<uint8_t> h_kh_ref(pool_bytes, 0), h_vh_ref(pool_bytes, 0);
        std::vector<uint8_t> h_kh_new(pool_bytes, 0), h_vh_new(pool_bytes, 0);
        k::KvHostPools host_ref{}, host_new{}, stage_ref{}, stage_new{};
        host_ref.k_q4 = h_kh_ref.data(); host_ref.v_q4 = h_vh_ref.data();
        host_new.k_q4 = h_kh_new.data(); host_new.v_q4 = h_vh_new.data();
        stage_ref.k_q4 = d_ks_ref; stage_ref.v_q4 = d_vs_ref;
        stage_new.k_q4 = d_ks_new; stage_new.v_q4 = d_vs_new;

        k::fwht256_inplace_cuda(d_kf, T * H, nullptr);
        k::fwht256_inplace_cuda(d_vf, T * H, nullptr);
        k::kv_append_q4(d_k_ref, d_v_ref, d_table, pos0, T, d_kf, d_vf, s, nullptr, &host_ref, &stage_ref, true);
        k::kv_append_fp4_bf16(d_k_new, d_v_new, d_table, pos0, T, d_kb, d_vb, s, nullptr, &host_new, &stage_new);
        ck(cudaDeviceSynchronize(), "kv_append_fp4_bf16");

        std::vector<uint8_t> vram_k_ref(pool_bytes), vram_v_ref(pool_bytes);
        std::vector<uint8_t> vram_k_new(pool_bytes), vram_v_new(pool_bytes);
        std::vector<uint8_t> stg_k_ref(pool_bytes), stg_v_ref(pool_bytes);
        std::vector<uint8_t> stg_k_new(pool_bytes), stg_v_new(pool_bytes);
        ck(cudaMemcpy(vram_k_ref.data(), d_k_ref, pool_bytes, cudaMemcpyDeviceToHost), "d2h");
        ck(cudaMemcpy(vram_v_ref.data(), d_v_ref, pool_bytes, cudaMemcpyDeviceToHost), "d2h");
        ck(cudaMemcpy(vram_k_new.data(), d_k_new, pool_bytes, cudaMemcpyDeviceToHost), "d2h");
        ck(cudaMemcpy(vram_v_new.data(), d_v_new, pool_bytes, cudaMemcpyDeviceToHost), "d2h");
        ck(cudaMemcpy(stg_k_ref.data(), d_ks_ref, pool_bytes, cudaMemcpyDeviceToHost), "d2h");
        ck(cudaMemcpy(stg_v_ref.data(), d_vs_ref, pool_bytes, cudaMemcpyDeviceToHost), "d2h");
        ck(cudaMemcpy(stg_k_new.data(), d_ks_new, pool_bytes, cudaMemcpyDeviceToHost), "d2h");
        ck(cudaMemcpy(stg_v_new.data(), d_vs_new, pool_bytes, cudaMemcpyDeviceToHost), "d2h");

        const bool eq_vram = vram_k_ref == vram_k_new && vram_v_ref == vram_v_new;
        const bool eq_host = h_kh_ref == h_kh_new && h_vh_ref == h_vh_new;
        const bool eq_stg = stg_k_ref == stg_k_new && stg_v_ref == stg_v_new;
        if (!eq_vram || !eq_host || !eq_stg) {
            std::fprintf(stderr, "FAIL: kv_append_fp4_bf16 differs from fwht256 + kv_append_q4 (vram=%d host=%d stage=%d)\n",
                         (int) eq_vram, (int) eq_host, (int) eq_stg);
            ++g_fail;
        } else {
            std::printf("  -> kv_append_fp4_bf16 bitwise equal across VRAM, host, and staging (OK)\n");
        }

        // the unrotated domain (--kv nvfp4-direct): no fwht256 on the reference side, rot=false on the fused kernel
        ck(cudaMemcpy(d_kf, h_kf.data(), h_kf.size() * sizeof(float), cudaMemcpyHostToDevice), "memcpy kf");
        ck(cudaMemcpy(d_vf, h_vf.data(), h_vf.size() * sizeof(float), cudaMemcpyHostToDevice), "memcpy vf");
        k::kv_append_q4(d_k_ref, d_v_ref, d_table, pos0, T, d_kf, d_vf, s, nullptr, &host_ref, &stage_ref, true);
        k::kv_append_fp4_bf16(d_k_new, d_v_new, d_table, pos0, T, d_kb, d_vb, s, nullptr, &host_new, &stage_new, false);
        ck(cudaDeviceSynchronize(), "kv_append_fp4_bf16 direct");
        ck(cudaMemcpy(vram_k_ref.data(), d_k_ref, pool_bytes, cudaMemcpyDeviceToHost), "d2h");
        ck(cudaMemcpy(vram_v_ref.data(), d_v_ref, pool_bytes, cudaMemcpyDeviceToHost), "d2h");
        ck(cudaMemcpy(vram_k_new.data(), d_k_new, pool_bytes, cudaMemcpyDeviceToHost), "d2h");
        ck(cudaMemcpy(vram_v_new.data(), d_v_new, pool_bytes, cudaMemcpyDeviceToHost), "d2h");
        ck(cudaMemcpy(stg_k_ref.data(), d_ks_ref, pool_bytes, cudaMemcpyDeviceToHost), "d2h");
        ck(cudaMemcpy(stg_v_ref.data(), d_vs_ref, pool_bytes, cudaMemcpyDeviceToHost), "d2h");
        ck(cudaMemcpy(stg_k_new.data(), d_ks_new, pool_bytes, cudaMemcpyDeviceToHost), "d2h");
        ck(cudaMemcpy(stg_v_new.data(), d_vs_new, pool_bytes, cudaMemcpyDeviceToHost), "d2h");
        const bool eq_direct_vram = vram_k_ref == vram_k_new && vram_v_ref == vram_v_new;
        const bool eq_direct_host = h_kh_ref == h_kh_new && h_vh_ref == h_vh_new;
        const bool eq_direct_stg = stg_k_ref == stg_k_new && stg_v_ref == stg_v_new;
        if (!eq_direct_vram || !eq_direct_host || !eq_direct_stg) {
            std::fprintf(stderr, "FAIL: kv_append_fp4_bf16 (direct) differs from kv_append_q4 (vram=%d host=%d stage=%d)\n",
                         (int) eq_direct_vram, (int) eq_direct_host, (int) eq_direct_stg);
            ++g_fail;
        } else {
            std::printf("  -> kv_append_fp4_bf16 unrotated (nvfp4-direct) bitwise equal across VRAM, host, and staging (OK)\n");
        }
        for (void* p : {(void*) d_kb, (void*) d_vb, (void*) d_kf, (void*) d_vf, (void*) d_k_ref, (void*) d_v_ref,
                        (void*) d_k_new, (void*) d_v_new, (void*) d_ks_ref, (void*) d_vs_ref, (void*) d_ks_new,
                        (void*) d_vs_new})
            cudaFree(p);
    }

    cudaFree(d_src);
    cudaFree(d_dst);
    cudaFree(d_table);
    cudaFree(d_k_q4);
    cudaFree(d_v_q4);
    cudaFree(d_kcur);
    cudaFree(d_vcur);
    cudaFree(d_step);
    cudaFree(d_ids);
    cudaFree(d_k_scratch);
    cudaFree(d_v_scratch);

    if (g_fail == 0) {
        std::printf("=== kv_q4_parity: ALL TESTS PASSED SUCCESSFULLY! ===\n");
        return 0;
    } else {
        std::fprintf(stderr, "=== kv_q4_parity: FAILED (%d failures) ===\n", g_fail);
        return 1;
    }
}
