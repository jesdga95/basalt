// tests/models/qwen4exp/kernels/kv_ssd_tier_parity.cpp
// End-to-end GPU + CUDA-graph + Win11 IoRing SSD parity & latency test for 3-tier KV cache (VRAM -> RAM L2 -> NVMe).
//
// Proves:
//   1. Bitwise-identical INT8 QSA attention output vs full-VRAM reference across VRAM hits, RAM L2 hits, and NVMe SSD misses.
//   2. Full CUDA graph capture + multi-step replay with zero re-capture.
//   3. Real end-to-end latency on the machine's actual GPU + NVMe SSD.
#include "basalt/models/qwen4exp/kernels/kv_q8.hpp"
#include "basalt/models/qwen4exp/kernels/kv_ssd_tier.hpp"
#include "basalt/models/qwen4exp/kernels/kv_stream.hpp"
#include "basalt/models/qwen4exp/kernels/qsa.hpp"
#include "basalt/models/qwen4exp/kernels/qsa_decode_attn.hpp"

#include <cuda_runtime.h>

#include <algorithm>
#include <chrono>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <numeric>
#include <random>
#include <set>
#include <vector>

#ifdef _WIN32
#ifndef WIN32_LEAN_AND_MEAN
#define WIN32_LEAN_AND_MEAN
#endif
#ifndef NOMINMAX
#define NOMINMAX
#endif
#include <windows.h>
#endif

namespace k = basalt::kernels;
using Clock = std::chrono::steady_clock;

namespace {

void ck(cudaError_t e, const char* w) {
    if (e != cudaSuccess) {
        std::fprintf(stderr, "CUDA error (%s): %s\n", w, cudaGetErrorString(e));
        std::exit(2);
    }
}

template <typename T>
T* dalloc(size_t n) {
    T* p = nullptr;
    ck(cudaMalloc(&p, n * sizeof(T) + 64), "cudaMalloc");
    ck(cudaMemset(p, 0, n * sizeof(T) + 64), "cudaMemset");
    return p;
}

std::vector<int32_t> make_selection(int64_t n_blocks, int64_t n_pick, int64_t hot_start, int64_t hot_len,
                                    double hot_frac, std::mt19937& rng) {
    std::set<int64_t> chosen;
    std::uniform_int_distribution<int64_t> dist_hot(hot_start, std::min(n_blocks - 1, hot_start + hot_len - 1));
    std::uniform_int_distribution<int64_t> dist_all(0, n_blocks - 1);
    std::uniform_real_distribution<double> u01(0.0, 1.0);
    while ((int64_t) chosen.size() < n_pick) {
        chosen.insert(u01(rng) < hot_frac ? dist_hot(rng) : dist_all(rng));
    }
    std::vector<int32_t> ids;
    ids.reserve((size_t) n_pick * 4);
    for (int64_t b : chosen) {
        for (int i = 0; i < 4; ++i) ids.push_back((int32_t) (b * 4 + i));
    }
    return ids;
}

}  // namespace

int main() {
    int ndev = 0;
    if (cudaGetDeviceCount(&ndev) != cudaSuccess || ndev <= 0) {
        std::printf("No CUDA device; skipping.\n");
        return 77;
    }

    const k::QsaShapes s = k::qsa_real_shapes();
    // 16,384 blocks = 65,536 tokens (64K context = 64 MiB INT8 codes per layer) for fast, thorough parity + eviction.
    // VRAM holds 2,048 blocks (8 MiB), RAM L2 holds 4,096 blocks (16 MiB), SSD holds all 16,384 blocks (64 MiB).
    const int64_t n_blocks = 16384;
    const int64_t n_vram_slots = 2048;
    const int64_t n_ram_slots = 4096;
    const int64_t n_q = 1;
    const int64_t pick_blocks = 512;  // 2,048 tokens selected per step (exact Qwen4 QSA top-k!)
    const int64_t cap = k::qsa_selection_width(k::kTopkMaxCells, s);

    std::printf("kv_ssd_tier_parity: blocks=%lld (%.0fK tok), VRAM=%lld, RAM_L2=%lld, pick=%lld blocks/step\n",
                (long long) n_blocks, (double) (n_blocks * 4) / 1024.0,
                (long long) n_vram_slots, (long long) n_ram_slots, (long long) pick_blocks);

    // 1. Build deterministic INT8 K/V reference data in host memory and upload to full-VRAM ref + KvSsdTier SSD.
    const size_t code_bytes_total = (size_t) n_blocks * k::kKvSsdCodeBytes;
    const size_t half_bytes_total = (size_t) n_blocks * k::kKvSsdHalfBytes;
    const size_t scale_elems_total = (size_t) n_blocks * 32;

#ifdef _WIN32
    uint8_t* packed_codes = static_cast<uint8_t*>(VirtualAlloc(nullptr, code_bytes_total, MEM_COMMIT | MEM_RESERVE, PAGE_READWRITE));
#else
    uint8_t* packed_codes = nullptr;
    if (posix_memalign((void**) &packed_codes, 4096, code_bytes_total) != 0) packed_codes = nullptr;
#endif
    if (!packed_codes) {
        std::fprintf(stderr, "Failed to allocate packed_codes\n");
        return 1;
    }

    std::vector<int8_t> ref_k_q(half_bytes_total), ref_v_q(half_bytes_total);
    std::vector<uint16_t> ref_k_sc(scale_elems_total), ref_v_sc(scale_elems_total);

    std::mt19937 rng(20261207);
    for (int64_t b = 0; b < n_blocks; ++b) {
        uint8_t* dst = packed_codes + (size_t) b * k::kKvSsdCodeBytes;
        int8_t* kq = ref_k_q.data() + (size_t) b * k::kKvSsdHalfBytes;
        int8_t* vq = ref_v_q.data() + (size_t) b * k::kKvSsdHalfBytes;
        uint32_t x = (uint32_t) (b * 2654435761u + 17u);
        for (size_t i = 0; i < k::kKvSsdHalfBytes; ++i) {
            x ^= x << 13; x ^= x >> 17; x ^= x << 5;
            kq[i] = (int8_t) ((int) (x & 0xFF) - 128);
            vq[i] = (int8_t) ((int) ((x >> 8) & 0xFF) - 128);
        }
        std::memcpy(dst, kq, k::kKvSsdHalfBytes);
        std::memcpy(dst + k::kKvSsdHalfBytes, vq, k::kKvSsdHalfBytes);
        for (size_t i = 0; i < 32; ++i) {
            // Valid small positive fp16 scales (~0.01 - 0.05)
            ref_k_sc[(size_t) b * 32 + i] = (uint16_t) (0x2100 + ((b + i) & 0x3FF));
            ref_v_sc[(size_t) b * 32 + i] = (uint16_t) (0x2100 + ((b * 3 + i) & 0x3FF));
        }
    }

    // Full-VRAM reference pools
    k::QsaAttnPools ref_pools{};
    ref_pools.k_q = dalloc<int8_t>(half_bytes_total);
    ref_pools.v_q = dalloc<int8_t>(half_bytes_total);
    ref_pools.k_scale = dalloc<uint16_t>(scale_elems_total);
    ref_pools.v_scale = dalloc<uint16_t>(scale_elems_total);
    int32_t* ident_pt = dalloc<int32_t>((size_t) n_blocks);
    {
        std::vector<int32_t> idv((size_t) n_blocks);
        std::iota(idv.begin(), idv.end(), 0);
        ck(cudaMemcpy(ident_pt, idv.data(), (size_t) n_blocks * sizeof(int32_t), cudaMemcpyHostToDevice), "ident_pt");
        ck(cudaMemcpy(const_cast<int8_t*>(ref_pools.k_q), ref_k_q.data(), half_bytes_total, cudaMemcpyHostToDevice), "ref_k_q");
        ck(cudaMemcpy(const_cast<int8_t*>(ref_pools.v_q), ref_v_q.data(), half_bytes_total, cudaMemcpyHostToDevice), "ref_v_q");
        ck(cudaMemcpy(const_cast<uint16_t*>(ref_pools.k_scale), ref_k_sc.data(), scale_elems_total * sizeof(uint16_t), cudaMemcpyHostToDevice), "ref_k_sc");
        ck(cudaMemcpy(const_cast<uint16_t*>(ref_pools.v_scale), ref_v_sc.data(), scale_elems_total * sizeof(uint16_t), cudaMemcpyHostToDevice), "ref_v_sc");
    }
    ref_pools.page_table = ident_pt;

    // 3-tier VRAM slot pools + KvStreamMap
    k::QsaAttnPools vram_pools{};
    vram_pools.k_q = dalloc<int8_t>((size_t) n_vram_slots * k::kKvSsdHalfBytes);
    vram_pools.v_q = dalloc<int8_t>((size_t) n_vram_slots * k::kKvSsdHalfBytes);
    vram_pools.k_scale = dalloc<uint16_t>((size_t) n_vram_slots * 32);
    vram_pools.v_scale = dalloc<uint16_t>((size_t) n_vram_slots * 32);

    k::KvStreamMap map{};
    map.n_blocks = n_blocks;
    map.n_slots = n_vram_slots;
    map.page_table = dalloc<int32_t>((size_t) n_blocks);
    map.slot_block = dalloc<int32_t>((size_t) n_vram_slots);
    map.slot_stamp = dalloc<int32_t>((size_t) n_vram_slots);
    map.slot_ref = dalloc<int32_t>((size_t) n_vram_slots);
    map.ctl = dalloc<int32_t>(k::kKvCtlInts);
    map.miss_block = dalloc<int32_t>((size_t) n_vram_slots);
    map.miss_slot = dalloc<int32_t>((size_t) n_vram_slots);
    vram_pools.page_table = map.page_table;

    cudaStream_t stream = nullptr;
    ck(cudaStreamCreate(&stream), "streamCreate");
    k::kv_stream_reset(map, stream);
    ck(cudaStreamSynchronize(stream), "reset sync");

    // Initialize KvSsdTier (writes all 16,384 blocks to NVMe SSD, RAM L2 starts cold)
    k::KvSsdTier tier;
    std::string err;
    if (!tier.init("", n_blocks, n_ram_slots, n_vram_slots, &err)) {
        std::fprintf(stderr, "KvSsdTier::init failed: %s\n", err.c_str());
        return 1;
    }
    if (!tier.put_blocks_bulk_host(0, n_blocks, packed_codes, ref_k_sc.data(), ref_v_sc.data())) {
        std::fprintf(stderr, "KvSsdTier::put_blocks_bulk_host failed\n");
        return 1;
    }
    std::printf("KvSsdTier initialized (IoRing=%s)\n", tier.counters().using_ioring ? "YES" : "NO (IOCP fallback)");

    // Query + attention scratch & outputs
    const size_t q_elems = (size_t) (n_q * s.n_head * s.head_dim);
    float* d_q = dalloc<float>(q_elems);
    float* d_out_ref = dalloc<float>(q_elems);
    float* d_out_ssd = dalloc<float>(q_elems);
    const size_t scratch_floats = (size_t) (n_q * k::qsa_decode_attn_scratch_floats(cap, s));
    float* d_scratch = dalloc<float>(scratch_floats);
    int32_t* d_ids = dalloc<int32_t>((size_t) (n_q * cap));
    int32_t* d_steps = dalloc<int32_t>((size_t) (n_q * k::kStepCount));

    {
        std::vector<float> hq(q_elems);
        std::normal_distribution<float> nd(0.0f, 0.5f);
        for (float& v : hq) v = nd(rng);
        ck(cudaMemcpy(d_q, hq.data(), q_elems * sizeof(float), cudaMemcpyHostToDevice), "copy q");
    }

    // 2. Capture kv_ssd_resolve + qsa_decode_attn_batch into a CUDA GRAPH!
    cudaGraph_t graph = nullptr;
    cudaGraphExec_t graph_exec = nullptr;
    ck(cudaStreamBeginCapture(stream, cudaStreamCaptureModeGlobal), "beginCapture");
    k::kv_ssd_resolve(map, vram_pools, tier.dev(), d_ids, d_steps, n_q, cap, s, stream);
    k::qsa_decode_attn_batch(d_q, vram_pools, d_ids, d_steps, cap, s, d_scratch, d_out_ssd, n_q, stream);
    ck(cudaStreamEndCapture(stream, &graph), "endCapture");
    ck(cudaGraphInstantiate(&graph_exec, graph, nullptr, nullptr, 0), "graphInstantiate");
    std::printf("CUDA graph captured and instantiated successfully.\n");

    // 3. Replay the SAME captured CUDA graph for 150 steps:
    //    - Steps 0..49: heavy cold SSD misses + shifting working set (forces VRAM + RAM L2 + SSD evictions)
    //    - Steps 50..149: realistic decode locality (95% hot window + 5% random long-range jumps)
    const int total_steps = 150;
    std::vector<float> h_ref(q_elems), h_ssd(q_elems);
    std::vector<double> cold_us, steady_us;
    int mismatches = 0;

    for (int step = 0; step < total_steps; ++step) {
        const int64_t hot_start = (step < 50) ? ((step * 256) % (n_blocks - 2048)) : 4096;
        const double hot_frac = (step < 50) ? 0.50 : 0.96;
        std::vector<int32_t> ids = make_selection(n_blocks, pick_blocks, hot_start, 1024, hot_frac, rng);

        int32_t h_steps[k::kStepCount]{};
        h_steps[k::kStepWidth] = (int32_t) ids.size();
        ck(cudaMemcpy(d_ids, ids.data(), ids.size() * sizeof(int32_t), cudaMemcpyHostToDevice), "copy ids");
        ck(cudaMemcpy(d_steps, h_steps, sizeof(h_steps), cudaMemcpyHostToDevice), "copy steps");

        // Reference (full VRAM)
        k::qsa_decode_attn_batch(d_q, ref_pools, d_ids, d_steps, cap, s, d_scratch, d_out_ref, n_q, stream);
        ck(cudaStreamSynchronize(stream), "ref sync");

        // 3-tier SSD path (captured CUDA graph replay!)
        auto t0 = Clock::now();
        ck(cudaGraphLaunch(graph_exec, stream), "graphLaunch");
        ck(cudaStreamSynchronize(stream), "ssd sync");
        double elapsed_us = std::chrono::duration<double, std::micro>(Clock::now() - t0).count();
        if (step < 50) cold_us.push_back(elapsed_us);
        else steady_us.push_back(elapsed_us);

        ck(cudaMemcpy(h_ref.data(), d_out_ref, q_elems * sizeof(float), cudaMemcpyDeviceToHost), "read ref");
        ck(cudaMemcpy(h_ssd.data(), d_out_ssd, q_elems * sizeof(float), cudaMemcpyDeviceToHost), "read ssd");

        if (std::memcmp(h_ref.data(), h_ssd.data(), q_elems * sizeof(float)) != 0) {
            ++mismatches;
            if (mismatches <= 5) {
                std::fprintf(stderr, "MISMATCH at step %d!\n", step);
            }
        }
    }

    auto pct = [](std::vector<double>& v, double p) {
        std::sort(v.begin(), v.end());
        return v[(size_t) (p * (v.size() - 1))];
    };

    const k::KvStreamCounters vc = k::kv_stream_counters(map);
    const k::KvSsdCounters sc = tier.counters();

    std::printf("\n=== RESULTS (%d CUDA-graph replay steps) ===\n", total_steps);
    std::printf("Bitwise parity mismatches : %d (expected 0)\n", mismatches);
    std::printf("VRAM overflow             : %s\n", vc.overflow ? "YES (ERROR)" : "NO");
    std::printf("SSD I/O errors            : %llu\n", (unsigned long long) sc.ssd_io_errors);
    std::printf("Total lookups             : %llu\n", (unsigned long long) vc.lookups);
    std::printf("VRAM misses               : %llu (served by RAM L2: %llu, by NVMe SSD: %llu)\n",
                (unsigned long long) vc.misses, (unsigned long long) sc.ram_hits, (unsigned long long) sc.ssd_misses);
    std::printf("Calls touching SSD        : %llu / %d\n", (unsigned long long) sc.ssd_calls, total_steps);
    std::printf("Cold/evict phase (50%%)    : P50 = %.1f us, P99 = %.1f us (resolve + SSD + attention)\n",
                pct(cold_us, 0.50), pct(cold_us, 0.99));
    std::printf("Steady decode (96%% hot)   : P50 = %.1f us, P99 = %.1f us (resolve + SSD + attention)\n",
                pct(steady_us, 0.50), pct(steady_us, 0.99));

    cudaGraphExecDestroy(graph_exec);
    cudaGraphDestroy(graph);
    tier.shutdown();
    cudaStreamDestroy(stream);
#ifdef _WIN32
    VirtualFree(packed_codes, 0, MEM_RELEASE);
#else
    std::free(packed_codes);
#endif

    if (mismatches != 0 || vc.overflow || sc.ssd_io_errors != 0) {
        std::fprintf(stderr, "FAIL\n");
        return 1;
    }
    std::printf("PASS: 100%% bitwise identical across VRAM -> RAM L2 -> NVMe SSD inside captured CUDA graph!\n");
    return 0;
}
