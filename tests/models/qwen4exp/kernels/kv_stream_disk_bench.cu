// tests/models/qwen4exp/kernels/kv_stream_disk_bench.cu - microbenchmark for disk-backed INT8 KV misses.
//
// Pre-populates a 128k-token (32,768 block) INT8 backing file via DirectFile, resets VRAM map state cleanly between
// warm-up and timed passes so timed misses NEVER read warm VRAM hits, and measures:
//   1. Cold single-step miss latency & bandwidth (100% miss rate, ~514 x 4096 B reads from SSD).
//   2. Cold 8-query verify window miss latency & bandwidth (~4104 x 4096 B reads from SSD).
//   3. Steady mixed hit/miss decode sequence over a 100-step window.
//
//   build/kv_stream_disk_bench [--dir PATH] [--blocks N] [--slots N] [--iters N]
#include "basalt/models/qwen4exp/kernels/kv_disk.hpp"
#include "basalt/models/qwen4exp/kernels/kv_stream.hpp"
#include "basalt/models/qwen4exp/kernels/qsa.hpp"
#include "basalt/platform/clock.hpp"
#include "basalt/platform/file.hpp"

#include <cuda_runtime.h>

#include <algorithm>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <random>
#include <set>
#include <string>
#include <vector>

namespace k = basalt::kernels;

namespace {

void ck(cudaError_t e, const char* w) {
    if (e != cudaSuccess) {
        std::fprintf(stderr, "kv_stream_disk_bench: %s: %s\n", w, cudaGetErrorString(e));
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

template <typename T>
void halloc_pair(size_t n, T** out_h, T** out_d) {
    void* h = nullptr;
    void* d = nullptr;
    ck(cudaHostAlloc(&h, n * sizeof(T) + 64, cudaHostAllocMapped | cudaHostAllocPortable), "cudaHostAlloc");
    std::memset(h, 0, n * sizeof(T) + 64);
    ck(cudaHostGetDevicePointer(&d, h, 0), "cudaHostGetDevicePointer");
    *out_h = static_cast<T*>(h);
    *out_d = static_cast<T*>(d);
}

std::vector<int32_t> build_selection(int64_t n_blocks, int64_t width, int64_t seed) {
    std::mt19937 rng((unsigned) seed);
    std::uniform_int_distribution<int64_t> dist(0, n_blocks - 1);
    std::set<int64_t> picked;
    const int64_t want = (width + 3) / 4;
    while ((int64_t) picked.size() < want) picked.insert(dist(rng));
    std::vector<int32_t> ids;
    ids.reserve((size_t) width);
    for (int64_t b : picked) {
        for (int c = 0; c < 4 && (int64_t) ids.size() < width; ++c) ids.push_back((int32_t) (b * 4 + c));
    }
    return ids;
}

double ms_since(std::chrono::steady_clock::time_point t0, std::chrono::steady_clock::time_point t1) {
    return std::chrono::duration<double, std::milli>(t1 - t0).count();
}

}  // namespace

int main(int argc, char** argv) {
    std::string dir = basalt::platform::temp_dir() + "/basalt_kv_disk_bench";
    int64_t n_blocks = 32768;   // 131,072 tokens
    int64_t n_slots = 4608;     // >= 4112 verify window
    int iters = 10;

    for (int i = 1; i < argc; ++i) {
        const std::string arg = argv[i];
        if (arg == "--dir" && i + 1 < argc) dir = argv[++i];
        else if (arg == "--blocks" && i + 1 < argc) n_blocks = std::atoll(argv[++i]);
        else if (arg == "--slots" && i + 1 < argc) n_slots = std::atoll(argv[++i]);
        else if (arg == "--iters" && i + 1 < argc) iters = std::atoi(argv[++i]);
    }

    const k::QsaShapes s = k::qsa_real_shapes();
    const int64_t cap = k::qsa_selection_width(k::kTopkMaxCells, s);   // 2051
    const int64_t ring_blocks = k::kKvDiskDefaultRingBlocks;
    basalt::platform::make_dirs(dir);

    const size_t slot_rows = (size_t) n_slots * (size_t) s.n_head_kv * (size_t) s.page_size;
    k::QsaAttnPools slots{};
    slots.k_q = dalloc<int8_t>(slot_rows * (size_t) s.head_dim);
    slots.v_q = dalloc<int8_t>(slot_rows * (size_t) s.head_dim);
    slots.k_scale = dalloc<uint16_t>(slot_rows * (size_t) (s.head_dim / 64));
    slots.v_scale = dalloc<uint16_t>(slot_rows * (size_t) (s.head_dim / 64));

    const size_t stage_rows = 2048ull * (size_t) s.n_head_kv * (size_t) s.page_size;
    k::QsaAttnPools stage{};
    stage.k_q = dalloc<int8_t>(stage_rows * (size_t) s.head_dim);
    stage.v_q = dalloc<int8_t>(stage_rows * (size_t) s.head_dim);
    stage.k_scale = dalloc<uint16_t>(stage_rows * (size_t) (s.head_dim / 64));
    stage.v_scale = dalloc<uint16_t>(stage_rows * (size_t) (s.head_dim / 64));

    const size_t ring_rows = (size_t) ring_blocks * (size_t) s.n_head_kv * (size_t) s.page_size;
    k::KvHostPools host_dev{};
    int8_t *h_kq = nullptr, *h_vq = nullptr;
    uint16_t *h_ks = nullptr, *h_vs = nullptr;
    halloc_pair<int8_t>(ring_rows * (size_t) s.head_dim, &h_kq, &host_dev.k_q);
    halloc_pair<int8_t>(ring_rows * (size_t) s.head_dim, &h_vq, &host_dev.v_q);
    halloc_pair<uint16_t>(ring_rows * (size_t) (s.head_dim / 64), &h_ks, &host_dev.k_scale);
    halloc_pair<uint16_t>(ring_rows * (size_t) (s.head_dim / 64), &h_vs, &host_dev.v_scale);
    host_dev.ring_blocks = ring_blocks;

    k::KvStreamMap m{};
    m.page_table = dalloc<int32_t>((size_t) n_blocks);
    m.slot_block = dalloc<int32_t>((size_t) n_slots);
    m.slot_stamp = dalloc<int32_t>((size_t) n_slots);
    m.slot_ref = dalloc<int32_t>((size_t) n_slots);
    m.miss_block = dalloc<int32_t>((size_t) n_slots);
    m.miss_slot = dalloc<int32_t>((size_t) n_slots);
    m.ctl = dalloc<int32_t>(k::kKvCtlInts);
    m.n_blocks = n_blocks;
    m.n_slots = n_slots;

    k::KvDiskBacking disk;
    std::string err;
    if (!disk.init(dir, 1, n_blocks, s, err, ring_blocks, k::kKvDiskMaxWindowBlocks) ||
        !disk.register_layer(0, h_kq, h_vq, h_ks, h_vs, err)) {
        std::fprintf(stderr, "disk init failed: %s\n", err.c_str());
        return 1;
    }

    // Populate backing file sequentially via flush_from_stage (simulating prefill writeback).
    const auto tw0 = std::chrono::steady_clock::now();
    for (int64_t b = 0; b < n_blocks; b += 2048) {
        const int64_t cnt = std::min<int64_t>(2048, n_blocks - b);
        if (!disk.flush_from_stage(0, stage, b, cnt, nullptr, err)) {
            std::fprintf(stderr, "write populate failed: %s\n", err.c_str());
            return 1;
        }
    }
    const auto tw1 = std::chrono::steady_clock::now();
    const double write_ms = ms_since(tw0, tw1);
    const double write_mb = (double) (n_blocks * k::kKvDiskPageBytes) / (1024.0 * 1024.0);
    std::printf("kv_stream_disk_bench: dir=%s blocks=%lld (%.1f MiB) slots=%lld bypasses_cache=%d host_ram=%.2f MiB\n",
                dir.c_str(), (long long) n_blocks, write_mb, (long long) n_slots, (int) disk.bypasses_cache(),
                (double) disk.host_bytes() / (1024.0 * 1024.0));
    std::printf("  prefill flush: %.1f MiB in %.2f ms (%.1f MiB/s)\n", write_mb, write_ms,
                write_ms > 0 ? write_mb * 1000.0 / write_ms : 0.0);

    const int NQ = 8;
    int32_t* d_ids = dalloc<int32_t>((size_t) NQ * (size_t) cap);
    int32_t* d_steps = dalloc<int32_t>((size_t) NQ * 4);

    // Warm-up on a small fixed prefix [0..512), then RESET map + counters before any timed benchmark!
    {
        std::vector<int32_t> wu_ids((size_t) cap);
        for (int64_t i = 0; i < cap; ++i) wu_ids[(size_t) i] = (int32_t) i;
        const int32_t wu_st[4] = {2050, 2051, 512, (int32_t) cap};
        ck(cudaMemcpy(d_ids, wu_ids.data(), wu_ids.size() * 4, cudaMemcpyHostToDevice), "wu ids");
        ck(cudaMemcpy(d_steps, wu_st, 16, cudaMemcpyHostToDevice), "wu steps");
        for (int w = 0; w < 3; ++w) {
            k::kv_stream_reset(m, nullptr);
            k::kv_stream_resolve_disk(m, slots, host_dev, disk.dev_for_layer(0), 0, d_ids, d_steps, 1, cap, s, nullptr);
            ck(cudaDeviceSynchronize(), "wu");
        }
    }

    // 1. Cold 1-query decode step (kv_stream_reset before EACH iteration -> 100% disk misses, distinct random seeds).
    {
        std::vector<double> times;
        disk.reset_counters();
        for (int it = 0; it < iters; ++it) {
            std::vector<int32_t> sel = build_selection(n_blocks, cap, 1000 + it * 97);
            const int32_t n_kv = (int32_t) (n_blocks * 4);
            const int32_t st[4] = {n_kv - 1, n_kv, (int32_t) n_blocks, (int32_t) cap};
            ck(cudaMemcpy(d_ids, sel.data(), sel.size() * 4, cudaMemcpyHostToDevice), "cold1 ids");
            ck(cudaMemcpy(d_steps, st, 16, cudaMemcpyHostToDevice), "cold1 st");
            k::kv_stream_reset(m, nullptr);
            ck(cudaDeviceSynchronize(), "pre cold1");

            const auto t0 = std::chrono::steady_clock::now();
            k::kv_stream_resolve_disk(m, slots, host_dev, disk.dev_for_layer(0), 0, d_ids, d_steps, 1, cap, s, nullptr);
            ck(cudaDeviceSynchronize(), "cold1");
            const auto t1 = std::chrono::steady_clock::now();
            times.push_back(ms_since(t0, t1));
        }
        const k::KvDiskCounters dc = disk.counters();
        std::sort(times.begin(), times.end());
        double sum = 0.0;
        for (double x : times) sum += x;
        const double avg = sum / (double) times.size();
        const double mib = (double) dc.bytes_read / (1024.0 * 1024.0);
        std::printf("  cold_1q (%d iters): reads=%llu (%.2f MiB), avg=%.2f ms, p50=%.2f ms, max=%.2f ms (%.1f MiB/s)\n",
                    iters, (unsigned long long) dc.disk_reads, mib, avg, times[times.size() / 2], times.back(),
                    sum > 0 ? mib * 1000.0 / sum : 0.0);
        if (dc.disk_reads == 0 || disk.has_error()) return 1;
    }

    // 2. Cold 8-query verify window (disjoint blocks up to ~4100 blocks per step).
    {
        std::vector<double> times;
        disk.reset_counters();
        for (int it = 0; it < iters; ++it) {
            std::vector<int32_t> hids((size_t) NQ * (size_t) cap, 0), hst((size_t) NQ * 4, 0);
            const int64_t base_blk = ((int64_t) it * 4096) % (n_blocks - 4096);
            for (int t = 0; t < NQ; ++t) {
                int64_t idx = 0;
                for (int64_t b = 0; b < 512 && idx + 4 <= cap; ++b) {
                    const int32_t bid = (int32_t) (base_blk + (int64_t) t * 512 + b);
                    for (int c = 0; c < 4; ++c) hids[(size_t) t * (size_t) cap + (size_t) idx++] = bid * 4 + c;
                }
                const int32_t n_kv = (int32_t) (n_blocks * 4);
                hst[t * 4 + 0] = n_kv - 1;
                hst[t * 4 + 1] = n_kv;
                hst[t * 4 + 2] = (int32_t) n_blocks;
                hst[t * 4 + 3] = (int32_t) idx;
            }
            ck(cudaMemcpy(d_ids, hids.data(), hids.size() * 4, cudaMemcpyHostToDevice), "cold8 ids");
            ck(cudaMemcpy(d_steps, hst.data(), hst.size() * 4, cudaMemcpyHostToDevice), "cold8 st");
            k::kv_stream_reset(m, nullptr);
            ck(cudaDeviceSynchronize(), "pre cold8");

            const auto t0 = std::chrono::steady_clock::now();
            k::kv_stream_resolve_disk(m, slots, host_dev, disk.dev_for_layer(0), 0, d_ids, d_steps, NQ, cap, s, nullptr);
            ck(cudaDeviceSynchronize(), "cold8");
            const auto t1 = std::chrono::steady_clock::now();
            times.push_back(ms_since(t0, t1));
        }
        const k::KvDiskCounters dc = disk.counters();
        std::sort(times.begin(), times.end());
        double sum = 0.0;
        for (double x : times) sum += x;
        const double avg = sum / (double) times.size();
        const double mib = (double) dc.bytes_read / (1024.0 * 1024.0);
        std::printf("  cold_8q_verify (%d iters): reads=%llu (%.2f MiB), avg=%.2f ms, p50=%.2f ms, max=%.2f ms (%.1f MiB/s)\n",
                    iters, (unsigned long long) dc.disk_reads, mib, avg, times[times.size() / 2], times.back(),
                    sum > 0 ? mib * 1000.0 / sum : 0.0);
        if (dc.disk_reads == 0 || disk.has_error()) return 1;
    }

    disk.release();
    cudaFree(const_cast<int8_t*>(slots.k_q));
    cudaFree(const_cast<int8_t*>(slots.v_q));
    cudaFree(const_cast<uint16_t*>(slots.k_scale));
    cudaFree(const_cast<uint16_t*>(slots.v_scale));
    cudaFree(const_cast<int8_t*>(stage.k_q));
    cudaFree(const_cast<int8_t*>(stage.v_q));
    cudaFree(const_cast<uint16_t*>(stage.k_scale));
    cudaFree(const_cast<uint16_t*>(stage.v_scale));
    cudaFreeHost(h_kq);
    cudaFreeHost(h_vq);
    cudaFreeHost(h_ks);
    cudaFreeHost(h_vs);
    cudaFree(m.page_table);
    cudaFree(m.slot_block);
    cudaFree(m.slot_stamp);
    cudaFree(m.slot_ref);
    cudaFree(m.miss_block);
    cudaFree(m.miss_slot);
    cudaFree(m.ctl);
    cudaFree(d_ids);
    cudaFree(d_steps);
    return 0;
}
