// tests/models/qwen4exp/kernels/kv_nvfp4_parity.cpp - parity for the NVFP4 KV cache mode (`--kv nvfp4`).
//
// The mode reuses the Q4_0 cache geometry: two 16-value groups per 18-byte block, an E4M3 scale byte each and one
// E2M1 nibble per value, behind the same Hadamard rotation and page table. Covers:
//   1. kv_append_q4_step with fp4: the pool and the host copy hold exactly the bytes nvfp4_oracle packs, for random
//      values at every head and block, and a page streamed out (table -1) is written to the host copy only.
//   2. kv_append_q4 (the prompt path, with the staging pool): the same bytes, equal to the step path's for the same
//      values, and independent of the cell's position and of the batch width.
//   3. kv_gather_q4_step with fp4: the unpacked FP16 rows equal the double-precision decode of the stored block
//      bit for bit, and stay within the E2M1 quantization bound of the values that went in.
#include "basalt/kernels/f16_bits.hpp"
#include "basalt/models/qwen4exp/kernels/kv_q4.hpp"
#include "basalt/models/qwen4exp/kernels/kv_stream.hpp"
#include "basalt/models/qwen4exp/kernels/qsa.hpp"
#include "nvfp4_oracle.hpp"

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
    ck(cudaMalloc(&p, n * sizeof(T) + 256), "malloc");
    ck(cudaMemset(p, 0, n * sizeof(T) + 256), "memset");
    return p;
}

template <typename T>
void up(T* d, const std::vector<T>& h) {
    ck(cudaMemcpy(d, h.data(), h.size() * sizeof(T), cudaMemcpyHostToDevice), "up");
}

template <typename T>
std::vector<T> down(const T* d, size_t n) {
    std::vector<T> h(n);
    ck(cudaMemcpy(h.data(), d, n * sizeof(T), cudaMemcpyDeviceToHost), "down");
    return h;
}

// the row a pool holds a cell in: [page][kv_head][page_size]
long long row_of(const std::vector<int32_t>& table, long long pos, int h, int kv_heads, int page_size) {
    const long long page = table[pos / page_size];
    return (page * kv_heads + h) * page_size + (pos % page_size);
}

}  // namespace

int main() {
    std::printf("=== Running kv_nvfp4_parity test ===\n");
    std::mt19937 rng(675);
    std::normal_distribution<float> nd(0.0f, 1.0f);

    // the reference's E4M3 encode against a search of the codebook, where the scales come from
    {
        long bad = 0;
        std::vector<float> probes{0.0f, 1e-9f, 0.001953125f, 0.002f, 0.015625f, 1.0f, 6.0f, 41.0f, 74.6f, 448.0f, 500.0f};
        for (int i = 0; i < 4000; ++i) probes.push_back(nd(rng) * std::pow(10.0f, (float) (rng() % 9) - 4.0f));
        for (float v : probes)
            for (int sign = 0; sign < 2; ++sign) {
                const float x = sign ? -v : v;
                bad += nvfp4::e4m3_magnitude_code(x) != nvfp4::e4m3_magnitude_code_by_search(x);
            }
        if (bad) {
            std::fprintf(stderr, "FAIL: the E4M3 encode disagrees with the codebook search in %ld cases\n", bad);
            ++g_fail;
        } else {
            std::printf("  E4M3 encode: agrees with the codebook search on %zu probes\n", probes.size() * 2);
        }
    }

    const k::QsaShapes s = k::qsa_real_shapes();
    const int H = (int) s.n_head_kv, D = (int) s.head_dim, P = (int) s.page_size;
    const int pages = 64, cells = pages * P;
    constexpr int BLOCKS = 8;                       // head_dim 256 / QK4_0
    const int bytes_per_head = (int) k::kv_q4_bytes_per_head(D);

    std::vector<int32_t> table(pages);
    for (int i = 0; i < pages; ++i) table[i] = (i * 5 + 3) % pages;   // a permutation
    for (int i = 3; i < pages; i += 7) table[i] = -1;                 // streamed out: the host copy only
    int32_t* d_table = dalloc<int32_t>(pages);
    up(d_table, table);

    const size_t pool_bytes = (size_t) pages * H * P * bytes_per_head;
    const size_t row_floats = (size_t) H * D;
    uint8_t* d_k4 = dalloc<uint8_t>(pool_bytes);
    uint8_t* d_v4 = dalloc<uint8_t>(pool_bytes);
    uint8_t* d_hk4 = dalloc<uint8_t>(pool_bytes);   // the host copy (KV streaming)
    uint8_t* d_hv4 = dalloc<uint8_t>(pool_bytes);
    float* d_kcur = dalloc<float>(row_floats);
    float* d_vcur = dalloc<float>(row_floats);
    int32_t* d_step = dalloc<int32_t>(k::kStepCount);

    // -------------------------------------------------------------
    // Test 1: the step append, pool and host copy, bitwise
    // -------------------------------------------------------------
    std::printf("[1/3] Verifying kv_append_q4_step (NVFP4) against the CPU block reference...\n");
    std::vector<int> positions(cells);
    for (int i = 0; i < cells; ++i) positions[i] = i;
    std::shuffle(positions.begin(), positions.end(), rng);
    const int n_fill = cells - 12;   // leave some cells empty
    std::vector<std::vector<float>> host_k(cells), host_v(cells);

    k::KvHostPools host;
    host.k_q4 = d_hk4;
    host.v_q4 = d_hv4;
    for (int n = 0; n < n_fill; ++n) {
        const int pos = positions[n];
        host_k[pos].resize(row_floats);
        host_v[pos].resize(row_floats);
        // a few cells of tiny values, where the scale floor decides the group scale
        const float mag = (n % 9 == 0) ? 1e-3f : 1.0f;
        for (auto& x : host_k[pos]) x = nd(rng) * 2.0f * mag;
        for (auto& x : host_v[pos]) x = nd(rng) * 2.0f * mag;
        up(d_kcur, host_k[pos]);
        up(d_vcur, host_v[pos]);
        std::vector<int32_t> hs(k::kStepCount);
        k::qsa_step_fill(hs.data(), pos, s);
        up(d_step, hs);
        k::kv_append_q4_step(d_k4, d_v4, d_table, d_step, d_kcur, d_vcur, s, nullptr, &host, true);
        ck(cudaDeviceSynchronize(), "kv_append_q4_step");
    }

    const auto h_k4 = down(d_k4, pool_bytes), h_v4 = down(d_v4, pool_bytes);
    const auto h_hk4 = down(d_hk4, pool_bytes), h_hv4 = down(d_hv4, pool_bytes);
    long bad_pool = 0, bad_host = 0, bad_streamed = 0;
    for (const auto& [name, is_v] : {std::pair{"K", false}, std::pair{"V", true}}) {
        (void) name;
        const auto& pool = is_v ? h_v4 : h_k4;
        const auto& hpool = is_v ? h_hv4 : h_hk4;
        for (int n = 0; n < n_fill; ++n) {
            const int pos = positions[n];
            const std::vector<float>& src = is_v ? host_v[pos] : host_k[pos];
            for (int h = 0; h < H; ++h) {
                const long long row = row_of(table, pos, h, H, P);
                const long long hrow = ((long long) (pos / P) * H + h) * P + (pos % P);
                const bool streamed = table[pos / P] < 0;
                for (int b = 0; b < BLOCKS; ++b) {
                    k::block_q4_0 want;
                    nvfp4::block_from_values(src.data() + (size_t) h * D + b * k::QK4_0, want);
                    if (!streamed) {
                        const auto* got = reinterpret_cast<const k::block_q4_0*>(pool.data() + row * bytes_per_head) + b;
                        if (std::memcmp(&want, got, sizeof want) != 0) ++bad_pool;
                    } else {
                        // a streamed-out page keeps its VRAM row untouched: the pool writes only the host copy
                        const auto* got = reinterpret_cast<const k::block_q4_0*>(pool.data() + hrow * bytes_per_head) + b;
                        if (std::memcmp(&want, got, sizeof want) == 0) ++bad_pool;
                    }
                    const auto* hgot = reinterpret_cast<const k::block_q4_0*>(hpool.data() + hrow * bytes_per_head) + b;
                    if (std::memcmp(&want, hgot, sizeof want) != 0) {
                        if (streamed) ++bad_streamed;
                        else ++bad_host;
                    }
                }
            }
        }
    }
    if (bad_pool || bad_host || bad_streamed) {
        std::fprintf(stderr, "FAIL: %ld pool, %ld host, %ld streamed-host blocks differ from the reference\n", bad_pool,
                     bad_host, bad_streamed);
        ++g_fail;
    } else {
        std::printf("  -> pool and host copy bitwise equal to the reference; streamed-out pages hit the host copy only\n");
    }

    // -------------------------------------------------------------
    // Test 2: the prompt batch, its staging pool, and the width/position independence of a block
    // -------------------------------------------------------------
    std::printf("[2/3] Verifying kv_append_q4 (prompt batch, staging pool) against the step path...\n");
    const int T = 16, pos0 = 44, pos1 = 16;
    std::vector<float> Kb((size_t) T * row_floats), Vb((size_t) T * row_floats);
    for (auto& x : Kb) x = nd(rng) * 1.5f;
    for (auto& x : Vb) x = nd(rng) * 1.5f;
    float* d_K = dalloc<float>(Kb.size());
    float* d_V = dalloc<float>(Vb.size());
    up(d_K, Kb);
    up(d_V, Vb);

    uint8_t* d_k4b = dalloc<uint8_t>(pool_bytes);
    uint8_t* d_v4b = dalloc<uint8_t>(pool_bytes);
    uint8_t* d_stage_k = dalloc<uint8_t>(pool_bytes);   // the streaming staging pool (identity layout)
    uint8_t* d_stage_v = dalloc<uint8_t>(pool_bytes);
    k::KvHostPools stage;
    stage.k_q4 = d_stage_k;
    stage.v_q4 = d_stage_v;
    // a host copy each: the host row is written whatever the page's residency, so every cell compares
    uint8_t* d_hk4b = dalloc<uint8_t>(pool_bytes);
    uint8_t* d_hv4b = dalloc<uint8_t>(pool_bytes);
    uint8_t* d_hk4s = dalloc<uint8_t>(pool_bytes);
    uint8_t* d_hv4s = dalloc<uint8_t>(pool_bytes);
    k::KvHostPools hostb, hosts;
    hostb.k_q4 = d_hk4b;
    hostb.v_q4 = d_hv4b;
    hosts.k_q4 = d_hk4s;
    hosts.v_q4 = d_hv4s;
    k::kv_append_q4(d_k4b, d_v4b, d_table, pos0, T, d_K, d_V, s, nullptr, &hostb, &stage, true);
    ck(cudaDeviceSynchronize(), "kv_append_q4");

    // the same values, at another position, one cell per call
    uint8_t* d_k4s = dalloc<uint8_t>(pool_bytes);
    uint8_t* d_v4s = dalloc<uint8_t>(pool_bytes);
    for (int t = 0; t < T; ++t) {
        up(d_kcur, std::vector<float>(Kb.begin() + (size_t) t * row_floats, Kb.begin() + (size_t) (t + 1) * row_floats));
        up(d_vcur, std::vector<float>(Vb.begin() + (size_t) t * row_floats, Vb.begin() + (size_t) (t + 1) * row_floats));
        std::vector<int32_t> hs(k::kStepCount);
        k::qsa_step_fill(hs.data(), pos1 + t, s);
        up(d_step, hs);
        k::kv_append_q4_step(d_k4s, d_v4s, d_table, d_step, d_kcur, d_vcur, s, nullptr, &hosts, true);
        ck(cudaDeviceSynchronize(), "kv_append_q4_step (prompt cells)");
    }
    const auto h_k4b = down(d_k4b, pool_bytes), h_v4b = down(d_v4b, pool_bytes);
    const auto h_k4s = down(d_k4s, pool_bytes), h_v4s = down(d_v4s, pool_bytes);
    const auto h_stage_k = down(d_stage_k, pool_bytes), h_stage_v = down(d_stage_v, pool_bytes);
    const auto h_hk4b = down(d_hk4b, pool_bytes), h_hv4b = down(d_hv4b, pool_bytes);
    const auto h_hk4s = down(d_hk4s, pool_bytes), h_hv4s = down(d_hv4s, pool_bytes);
    auto identity_row = [&](int pos, int h) { return ((long long) (pos / P) * H + h) * P + (pos % P); };
    long bad_batch = 0, bad_width = 0, bad_stage = 0;
    for (int t = 0; t < T; ++t) {
        for (int h = 0; h < H; ++h) {
            for (int b = 0; b < BLOCKS; ++b) {
                const size_t off = (size_t) h * D + b * k::QK4_0;
                k::block_q4_0 wk, wv;
                nvfp4::block_from_values(Kb.data() + (size_t) t * row_floats + off, wk);
                nvfp4::block_from_values(Vb.data() + (size_t) t * row_floats + off, wv);
                const long long rb = row_of(table, pos0 + t, h, H, P);
                const long long rstage = identity_row(pos0 + t, h);
                if (table[(pos0 + t) / P] >= 0) {
                    if (std::memcmp(&wk, h_k4b.data() + rb * bytes_per_head + b * sizeof wk, sizeof wk) != 0) ++bad_batch;
                    if (std::memcmp(&wv, h_v4b.data() + rb * bytes_per_head + b * sizeof wv, sizeof wv) != 0) ++bad_batch;
                }
                if (std::memcmp(&wk, h_stage_k.data() + rstage * bytes_per_head + b * sizeof wk, sizeof wk) != 0) ++bad_stage;
                if (std::memcmp(&wv, h_stage_v.data() + rstage * bytes_per_head + b * sizeof wv, sizeof wv) != 0) ++bad_stage;
                // one position and one batch width against another, through the host copies: the block depends on
                // the values only
                const long long hpb = identity_row(pos0 + t, h), hps = identity_row(pos1 + t, h);
                if (std::memcmp(h_hk4b.data() + hpb * bytes_per_head + b * sizeof wk,
                                h_hk4s.data() + hps * bytes_per_head + b * sizeof wk, sizeof wk) != 0 ||
                    std::memcmp(h_hv4b.data() + hpb * bytes_per_head + b * sizeof wv,
                                h_hv4s.data() + hps * bytes_per_head + b * sizeof wv, sizeof wv) != 0)
                    ++bad_width;
            }
        }
    }
    if (bad_batch || bad_width || bad_stage) {
        std::fprintf(stderr, "FAIL: %ld batch, %ld width/position, %ld staging blocks differ\n", bad_batch, bad_width,
                     bad_stage);
        ++g_fail;
    } else {
        std::printf("  -> batch == step path at another position == the reference; staging pool bitwise equal\n");
    }

    // -------------------------------------------------------------
    // Test 3: the gather's decode, exact against the double reference
    // -------------------------------------------------------------
    std::printf("[3/3] Verifying kv_gather_q4_step (NVFP4) decoding...\n");
    const int max_ids = 96;
    int32_t* d_ids = dalloc<int32_t>(max_ids);
    uint16_t* d_k_scratch = dalloc<uint16_t>((size_t) max_ids * row_floats);
    uint16_t* d_v_scratch = dalloc<uint16_t>((size_t) max_ids * row_floats);
    std::vector<int32_t> ids;
    for (int n = 0; n < n_fill && (int) ids.size() < max_ids; ++n)
        if (table[positions[n] / P] >= 0) ids.push_back(positions[n]);
    while ((int) ids.size() < max_ids) ids.push_back(ids.back());   // a repeat: the same cell twice in one gather
    up(d_ids, ids);
    std::vector<int32_t> hs(k::kStepCount);
    k::qsa_step_fill(hs.data(), 0, s);
    hs[k::kStepWidth] = max_ids;
    up(d_step, hs);
    k::kv_gather_q4_step(d_k4, d_v4, d_table, d_ids, d_step, max_ids, s, d_k_scratch, d_v_scratch, nullptr, true);
    ck(cudaDeviceSynchronize(), "kv_gather_q4_step");

    const auto h_k_scratch = down(d_k_scratch, (size_t) max_ids * row_floats);
    const auto h_v_scratch = down(d_v_scratch, (size_t) max_ids * row_floats);
    double max_decode_err = 0.0, max_quant_err = 0.0, max_value = 0.0;
    double quant_l2 = 0.0, value_l2 = 0.0;
    long bad_decode = 0;
    for (int i = 0; i < max_ids; ++i) {
        const int cell = ids[i];
        for (int is_v = 0; is_v < 2; ++is_v) {
            const auto& pool = is_v ? h_v4 : h_k4;
            const auto& src = is_v ? host_v[cell] : host_k[cell];
            const uint16_t* scratch = (is_v ? h_v_scratch : h_k_scratch).data();
            for (int h = 0; h < H; ++h) {
                const long long row = row_of(table, cell, h, H, P);
                const auto* blocks = reinterpret_cast<const k::block_q4_0*>(pool.data() + row * bytes_per_head);
                for (int d = 0; d < D; ++d) {
                    const double want = nvfp4::value_of(blocks[d / k::QK4_0], d % k::QK4_0);
                    const double got = (double) k::f32_from_f16(scratch[((size_t) i * H + h) * D + d]);
                    max_decode_err = std::max(max_decode_err, std::fabs(got - want));
                    if (got != want) ++bad_decode;
                    const double orig = (double) src[(size_t) h * D + d];
                    const double step = (double) nvfp4::e4m3_value(d % k::QK4_0 < 16
                                                                       ? (blocks[d / k::QK4_0].d & 0xffu)
                                                                       : (blocks[d / k::QK4_0].d >> 8)) * 16384.0;
                    max_quant_err = std::max(max_quant_err, std::fabs(got - orig));
                    if (std::fabs(got - orig) > step) ++bad_decode;   // E2M1's half-step is at most one scale
                    max_value = std::max(max_value, std::fabs(orig));
                    const double e = got - orig;
                    quant_l2 += e * e;
                    value_l2 += orig * orig;
                }
            }
        }
    }
    if (bad_decode) {
        std::fprintf(stderr, "FAIL: %ld gathered values differ from the block's decode (max %.3g)\n", bad_decode,
                     max_decode_err);
        ++g_fail;
    } else {
        std::printf("  -> gathered rows bitwise equal to the double-precision decode (max diff %.3g)\n", max_decode_err);
    }
    std::printf("  -> quantization: max abs %.4f of max |x| %.3f, relative L2 %.2f%%\n", max_quant_err, max_value,
                100.0 * std::sqrt(quant_l2 / std::max(value_l2, 1e-30)));

    // microbench: the append and the gather, us per call and GB/s over the bytes each moves
    {
        cudaEvent_t e0, e1;
        cudaEventCreate(&e0);
        cudaEventCreate(&e1);
        const int iters = 2000;
        float ms = 0.0f;
        cudaEventRecord(e0, nullptr);
        for (int it = 0; it < iters; ++it)
            k::kv_append_q4_step(d_k4, d_v4, d_table, d_step, d_kcur, d_vcur, s, nullptr, &host, true);
        cudaEventRecord(e1, nullptr);
        cudaEventSynchronize(e1);
        cudaEventElapsedTime(&ms, e0, e1);
        const double append_bytes = 2.0 * row_floats * sizeof(float) + 2.0 * H * bytes_per_head;
        std::printf("  append: %6.2f us/call, %.1f GB/s (read the row, write K and V)\n", 1e3 * ms / iters,
                    append_bytes / (1e6 * ms / iters));
        cudaEventRecord(e0, nullptr);
        for (int it = 0; it < iters; ++it)
            k::kv_gather_q4_step(d_k4, d_v4, d_table, d_ids, d_step, max_ids, s, d_k_scratch, d_v_scratch, nullptr, true);
        cudaEventRecord(e1, nullptr);
        cudaEventSynchronize(e1);
        cudaEventElapsedTime(&ms, e0, e1);
        const double gather_bytes = 2.0 * max_ids * H * (bytes_per_head + D * sizeof(uint16_t));
        std::printf("  gather: %6.2f us/call, %.1f GB/s over %d cells\n", 1e3 * ms / iters,
                    gather_bytes / (1e6 * ms / iters), max_ids);
    }

    cudaFree(d_table);
    cudaFree(d_k4); cudaFree(d_v4); cudaFree(d_hk4); cudaFree(d_hv4);
    cudaFree(d_kcur); cudaFree(d_vcur); cudaFree(d_step);
    cudaFree(d_K); cudaFree(d_V);
    cudaFree(d_k4b); cudaFree(d_v4b); cudaFree(d_k4s); cudaFree(d_v4s);
    cudaFree(d_hk4b); cudaFree(d_hv4b); cudaFree(d_hk4s); cudaFree(d_hv4s);
    cudaFree(d_stage_k); cudaFree(d_stage_v);
    cudaFree(d_ids); cudaFree(d_k_scratch); cudaFree(d_v_scratch);

    if (g_fail == 0) {
        std::printf("=== kv_nvfp4_parity: ALL TESTS PASSED SUCCESSFULLY! ===\n");
        return 0;
    }
    std::fprintf(stderr, "=== kv_nvfp4_parity: FAILED (%d failures) ===\n", g_fail);
    return 1;
}
