// src/models/inkling2/kernels/kv_int8_parity_bench.cu - the INT8 KV parity test's timing paths: --bench-ring (deep
// windows under the ring plans beside the streaming roof) and --bench (a decode window over every cache format).
#include "kv_int8_parity_common.hpp"

#include "basalt/core/device_copy.hpp"
#include "basalt/kernels/pdl.hpp"

#include <cuda_runtime.h>

#include <algorithm>
#include <cstdint>
#include <cstdio>
#include <cstring>
#include <initializer_list>
#include <random>
#include <vector>

// The K and V caches' bytes read once, 16 bytes a thread a step with streaming loads: the card's achievable read rate over
// the bytes an attention call reads.
__global__ void stream_read_kernel(const int4* __restrict__ k, const int4* __restrict__ v, size_t n, int* __restrict__ out) {
    int acc = 0;
    for (size_t i = blockIdx.x * (size_t) blockDim.x + threadIdx.x; i < n; i += (size_t) gridDim.x * blockDim.x) {
        const int4 a = __ldcs(k + i), b = __ldcs(v + i);
        acc ^= a.x ^ a.y ^ a.z ^ a.w ^ b.x ^ b.y ^ b.z ^ b.w;
    }
    if (acc == 0x7fffffff) *out = acc;
}

namespace inkling2_kv_int8_parity_detail {

// --bench-ring: deep windows of 2 to 8 rows under the shared raw-copy ring plan and under the register-staged plans (a
// window's tiles through registers, so three blocks fit a multiprocessor), the three timed in the order A B C C B A,
// beside the streaming roof over the same bytes. Each call reads its whole cache, several times the L2, so no call finds
// the last one's lines. Prints whether each register plan's output has the ring's bits.
bool bench_register_ring() {
    const int64_t depths[] = {81920, 131072, 146000};
    using Plan = ink::Int8MmaPlan;
    const Plan plans[] = {Plan::SharedRing, Plan::RegisterRing, Plan::RegisterPingPong};
    int dev = 0;
    cudaDeviceProp prop{};
    if (!check_cuda(cudaGetDevice(&dev), "ring device") || !check_cuda(cudaGetDeviceProperties(&prop, dev), "ring device"))
        return false;
    constexpr int rows_max = ink::kDecodeRows, reps = 50;
    float *y = nullptr, *table = nullptr, *q = nullptr, *r = nullptr, *sink = nullptr, *out = nullptr;
    int32_t* pos = nullptr;
    uint8_t* q8 = nullptr;
    void* scr = nullptr;
    std::mt19937 rng(0x72696e67);
    std::normal_distribution<float> normal(0.f, 0.4f);
    const auto upload = [&](float** p, size_t n) {
        std::vector<float> h(n);
        for (float& x : h) x = normal(rng);
        return check_cuda(cudaMalloc((void**) p, n * 4), "ring alloc") &&
               check_cuda(basalt::core::device_copy(*p, h.data(), n * 4, cudaMemcpyHostToDevice), "ring upload");
    };
    bool ok = upload(&y, (size_t) rows_max * ink::kProj) && upload(&table, (size_t) ink::kRel * ink::kExtent) &&
              upload(&q, (size_t) rows_max * ink::kHeads * ink::kHeadDim) &&
              upload(&r, (size_t) rows_max * ink::kHeads * ink::kRel) &&
              upload(&sink, (size_t) rows_max * ink::kHeads) &&
              check_cuda(cudaMalloc(&out, (size_t) rows_max * (ink::kHeads * ink::kHeadDim) * 4), "ring out") &&
              check_cuda(cudaMalloc(&pos, rows_max * 4), "ring pos") &&
              check_cuda(cudaMalloc(&q8, (size_t) rows_max * (ink::kHeads * ink::kHeadDim / 32 * 36)), "ring q8") &&
              check_cuda(cudaMalloc(&scr, ink::attention_decode_scratch(rows_max, 1 << 20)), "ring scratch");
    cudaEvent_t t0{}, t1{};
    ok = ok && check_cuda(cudaEventCreate(&t0), "event") && check_cuda(cudaEventCreate(&t1), "event");
    std::printf("kv ring: device=%s SMs=%d L2=%d shared_per_SM=%zu\n", prop.name, prop.multiProcessorCount, prop.l2CacheSize,
                prop.sharedMemPerMultiprocessor);
    for (const int64_t depth : depths) {
        if (!ok) break;
        const size_t cache = (size_t) depth * ink::kKvHeads * ink::kKvInt8RowBytes;
        uint8_t *kc = nullptr, *vc = nullptr;
        if (!check_cuda(cudaMalloc(&kc, cache), "ring k") || !check_cuda(cudaMalloc(&vc, cache), "ring v")) {
            ok = false;
            break;
        }
        {   // codes and scales at random: the scales' fp16 must be finite
            std::vector<uint8_t> h(cache);
            std::uniform_int_distribution<int> byte(0, 255);
            for (size_t i = 0; i < h.size(); ++i) h[i] = (uint8_t) byte(rng);
            for (size_t row = 0; row < cache / ink::kKvInt8RowBytes; ++row) {
                uint8_t* scale = h.data() + row * ink::kKvInt8RowBytes + ink::kHeadDim;
                for (int k = 0; k < 2; ++k) {
                    const uint16_t half = (uint16_t) (0x1c00 + (byte(rng) & 0x3ff));   // about 0.004 to 0.008
                    std::memcpy(scale + 2 * k, &half, 2);
                }
            }
            ok = check_cuda(basalt::core::device_copy(kc, h.data(), cache, cudaMemcpyHostToDevice), "ring k up") &&
                 check_cuda(basalt::core::device_copy(vc, h.data(), cache, cudaMemcpyHostToDevice), "ring v up");
        }
        double roof = 1e30;
        for (const int per_sm : {2, 4, 8, 16}) {
            const int grid = per_sm * prop.multiProcessorCount;
            stream_read_kernel<<<grid, 256>>>((const int4*) kc, (const int4*) vc, cache / 16, (int*) scr);
            cudaEventRecord(t0);
            for (int i = 0; i < reps; ++i)
                stream_read_kernel<<<grid, 256>>>((const int4*) kc, (const int4*) vc, cache / 16, (int*) scr);
            cudaEventRecord(t1);
            float ms = 0.f;
            ok = ok && check_cuda(cudaEventSynchronize(t1), "ring stream") &&
                 check_cuda(cudaEventElapsedTime(&ms, t0, t1), "ring stream");
            roof = std::min(roof, (double) ms * 1000. / reps);
        }
        const double kv = 2. * (double) cache;
        std::printf("kv ring: depth %lld streaming read of the K and V bytes: %.1f us, %.0f GB/s\n", (long long) depth, roof,
                    kv / roof / 1000.);
        for (int rows = 2; rows <= 8 && ok; ++rows) {
            std::vector<int32_t> hp(rows);
            for (int i = 0; i < rows; ++i) hp[i] = (int32_t) (depth - rows + i);
            ok = check_cuda(basalt::core::device_copy(pos, hp.data(), rows * 4, cudaMemcpyHostToDevice), "ring pos up");
            ink::AttnArgs aa;
            aa.int8 = true;
            aa.q = q; aa.r = r; aa.sink = sink; aa.rel_table = table; aa.pos = pos; aa.k_cache = kc; aa.v_cache = vc;
            aa.cap = depth; aa.gate = y + ink::kOffGate; aa.gate_ld = ink::kProj; aa.q8 = q8; aa.min_full_keys = hp[0] + 1;
            const size_t outputs = (size_t) rows * ink::kHeads * ink::kHeadDim;
            std::vector<float> want(outputs), got(outputs);
            ink::Int8MmaPlanInfo info[3];
            bool available[3], same[3];
            for (int p = 0; p < 3; ++p) {
                available[p] = ink::attention_decode_int8_test(aa, rows, depth, scr, out, nullptr, true, plans[p], &info[p]);
                same[p] = false;
                if (!available[p]) continue;
                ok = ok && check_cuda(cudaDeviceSynchronize(), "ring run") &&
                     check_cuda(basalt::core::device_copy(p == 0 ? want.data() : got.data(), out, got.size() * 4,
                                                          cudaMemcpyDeviceToHost), "ring out down");
                same[p] = p == 0 || std::memcmp(want.data(), got.data(), got.size() * 4) == 0;
            }
            const auto time = [&](int p) {
                cudaEventRecord(t0);
                for (int i = 0; i < reps; ++i)
                    ink::attention_decode_int8_test(aa, rows, depth, scr, nullptr, nullptr, true, plans[p]);
                cudaEventRecord(t1);
                float ms = 0.f;
                ok = ok && check_cuda(cudaEventSynchronize(t1), "ring time") &&
                     check_cuda(cudaEventElapsedTime(&ms, t0, t1), "ring time");
                return (double) ms * 1000. / reps;
            };
            double us[3] = {};
            for (const int p : {0, 1, 2, 2, 1, 0})
                if (available[p]) us[p] += time(p) / 2.;
            for (int p = 0; p < 3; ++p) {
                if (!available[p]) {
                    std::printf("kv ring: depth=%lld T=%d %s unavailable\n", (long long) depth, rows, mma_plan_name(plans[p]));
                    continue;
                }
                std::printf("kv ring: depth=%lld T=%d %s %.1f us %.0f GB/s (%.0f %% of the roof) %+.1f %% stages=%d ping_pong=%d "
                            "shared=%zu resident=%d slots=%d shards=%d units=%.2f same_bits=%d\n", (long long) depth, rows,
                            mma_plan_name(plans[p]), us[p], kv / us[p] / 1000., 100. * roof / us[p], 100. * (us[p] / us[0] - 1.),
                            info[p].stages, info[p].ping_pong, info[p].shared, info[p].resident, info[p].slots, info[p].shards,
                            info[p].units, same[p]);
            }
        }
        cudaFree(kc);
        cudaFree(vc);
    }
    if (t0) cudaEventDestroy(t0);
    if (t1) cudaEventDestroy(t1);
    for (void* p : {(void*) y, (void*) table, (void*) q, (void*) r, (void*) sink, (void*) out, (void*) pos, (void*) q8, scr})
        if (p) cudaFree(p);
    return ok;
}

// A decode window of `rows` rows (positions depth - rows ..) over one visit's cache in each format: a sliding-window ring
// (the fused kernel) and a full cache at each depth (prepare + split attention). us a call, and the K and V bytes one row
// reads over that time (the cache's own bytes: every row of a window reads them, from L2 after the first).
bool bench_attention() {
    struct Fmt { const char* name; bool fp8, int8; };
    const Fmt fmts[] = {{"fp16", false, false}, {"e4m3", true, false}, {"int8", false, true}};
    const int64_t depths[] = {0, 8192, 32768, 65536, 98304, kKeys100Ki, 120000, kKeysPartTail, 131072, 196608, 250000, 262144};
    const int widths[] = {1, 2, 3, 5, 6, 7, 8};
    int dev = 0;
    cudaDeviceProp prop{};
    if (!check_cuda(cudaGetDevice(&dev), "bench device") ||
        !check_cuda(cudaGetDeviceProperties(&prop, dev), "bench device properties")) return false;
    std::printf("kv bench: device=%s SMs=%d L2=%d shared_per_SM=%zu\n",
                prop.name, prop.multiProcessorCount, prop.l2CacheSize, prop.sharedMemPerMultiprocessor);
    float *y = nullptr, *taps = nullptr, *qs = nullptr, *rs = nullptr, *kr = nullptr, *vr = nullptr, *table = nullptr;
    float *q = nullptr, *r = nullptr, *sink = nullptr;
    int32_t* pos = nullptr;
    uint8_t* q8 = nullptr;
    void* scr = nullptr;
    const auto alloc = [](auto** p, size_t n, const char* what) {
        return check_cuda(cudaMalloc((void**) p, n), what) && check_cuda(cudaMemset(*p, 0, n), what);
    };
    bool ok = alloc(&y, (size_t) ink::kDecodeRows * ink::kProj * 4, "y") && alloc(&taps, 1024 * ink::kConv * 4, "taps") &&
              alloc(&qs, ink::kHeads * ink::kHeadDim * 4, "q scales") && alloc(&rs, ink::kHeads * ink::kRel * 4, "r scales") &&
              alloc(&kr, (size_t) ink::kConvRing * 1024 * 4, "k ring") && alloc(&vr, (size_t) ink::kConvRing * 1024 * 4, "v ring") &&
              alloc(&table, (size_t) ink::kRel * ink::kExtent * 4, "table") &&
              alloc(&q, (size_t) ink::kDecodeRows * ink::kHeads * ink::kHeadDim * 4, "q") &&
              alloc(&r, (size_t) ink::kDecodeRows * ink::kHeads * ink::kRel * 4, "r") && alloc(&sink, (size_t) ink::kDecodeRows * ink::kHeads * 4, "sink") &&
              alloc(&pos, ink::kDecodeRows * 4, "pos") && alloc(&q8, (size_t) ink::kDecodeRows * ink::kHeads * ink::kHeadDim / 32 * 36, "q8") &&
              alloc(&scr, ink::attention_decode_scratch(ink::kDecodeRows, 1 << 20), "scratch");
    cudaEvent_t t0{}, t1{};
    ok = ok && check_cuda(cudaEventCreate(&t0), "event") && check_cuda(cudaEventCreate(&t1), "event");
    for (const Fmt& f : fmts)
        for (const int64_t depth : depths) {
            if (!f.int8 && depth != 0 && depth != 8192 && depth != 65536 && depth != 131072 && depth != 262144) continue;
            const bool window = depth == 0;
            const int64_t cap = window ? ink::kExtent + ink::kDecodeRows : depth;
            const size_t row_bytes = (size_t) ink::kv_cache_row_bytes(f.fp8, f.int8), cache = (size_t) cap * ink::kKvHeads * row_bytes;
            uint8_t *kc = nullptr, *vc = nullptr;
            if (!ok || !check_cuda(cudaMalloc(&kc, cache), "k cache") || !check_cuda(cudaMalloc(&vc, cache), "v cache")) {
                ok = false;
                break;
            }
            cudaMemset(kc, 0x11, cache);
            cudaMemset(vc, 0x11, cache);
            for (const int rows : widths) {
                const bool compare = f.int8 && depth >= 32768;
                if (!compare && rows != 1 && rows != 3 && rows != 8) continue;
                const int64_t p0 = (window ? 8192 : depth) - rows;
                std::vector<int32_t> hp(rows);
                for (int i = 0; i < rows; ++i) hp[i] = (int32_t) (p0 + i);
                basalt::core::device_copy(pos, hp.data(), rows * 4, cudaMemcpyHostToDevice);
                ink::AttnPrep pa;
                pa.yq = y; pa.yk = y + ink::kProjQ; pa.yv = y + ink::kProjQ + ink::kProjKV; pa.ldq = pa.ldk = pa.ldv = ink::kProj;
                pa.pos = pos; pa.full = !window; pa.k_conv = taps; pa.v_conv = taps; pa.q_scale = qs; pa.r_scale = rs;
                pa.k_ring = kr; pa.v_ring = vr; pa.k_cache = kc; pa.v_cache = vc; pa.cap = cap; pa.fp8 = f.fp8; pa.int8 = f.int8;
                pa.q = q; pa.r = r; pa.sink = sink;
                ink::AttnArgs aa;
                aa.q = q; aa.r = r; aa.sink = sink; aa.rel_table = table; aa.pos = pos; aa.k_cache = kc; aa.v_cache = vc; aa.cap = cap;
                aa.fp8 = f.fp8; aa.int8 = f.int8; aa.window = window ? ink::kExtent : 0; aa.gate = y + ink::kOffGate; aa.gate_ld = ink::kProj;
                aa.q8 = q8;
                aa.min_full_keys = window ? 0 : p0 + 1;
                const int64_t keys = window ? ink::kExtent : depth;
                constexpr int reps = 50;
                ink::attention_window(pa, aa, rows, keys, scr, nullptr);
                cudaEventRecord(t0);
                for (int i = 0; i < reps; ++i) ink::attention_window(pa, aa, rows, keys, scr, nullptr);
                cudaEventRecord(t1);
                float ms = 0.f;
                ok = check_cuda(cudaEventSynchronize(t1), "bench") && check_cuda(cudaEventElapsedTime(&ms, t0, t1), "bench");
                const double us = (double) ms * 1000. / reps, kv = 2. * (double) keys * ink::kKvHeads * (double) row_bytes;
                std::printf("kv bench: %s %-7s %d rows: %8.1f us a window's attention, %6.0f GB/s of one row's K and V\n",
                            window ? "window ring" : "full cache ", f.name, rows, us, kv / us / 1000.);
                if (window) continue;
                const auto read_us = [&](bool mma, bool prepared_pdl = false, ink::Int8MmaPlan plan = ink::Int8MmaPlan::Auto,
                                         ink::Int8MmaPlanInfo* info = nullptr, ink::Int8MmaShards shards = ink::Int8MmaShards::Auto,
                                         const ink::AttnArgs* args = nullptr, int64_t bound = 0) {
                    const auto launch = [&](ink::Int8MmaPlanInfo* selected = nullptr) {
                        basalt::kernels::PdlScope pdl(prepared_pdl, true);
                        if (prepared_pdl) ink::decode_prepare(pa, rows, nullptr);
                        if (compare)
                            return ink::attention_decode_int8_test(args ? *args : aa, rows, bound ? bound : keys, scr, nullptr,
                                                                   nullptr, mma, plan, selected, shards);
                        ink::attention_decode(aa, rows, keys, scr, nullptr, nullptr);
                        return true;
                    };
                    if (!launch(info)) return 0.;
                    cudaEventRecord(t0);
                    for (int i = 0; i < reps; ++i) launch();
                    cudaEventRecord(t1);
                    float elapsed = 0.f;
                    ok = check_cuda(cudaEventSynchronize(t1), "bench read") &&
                         check_cuda(cudaEventElapsedTime(&elapsed, t0, t1), "bench elapsed") && ok;
                    return (double) elapsed * 1000. / reps;
                };
                double us2 = read_us(false);
                if (compare) {
                    ink::Int8MmaPlanInfo chosen;
                    const double first = read_us(true, false, ink::Int8MmaPlan::Auto, &chosen);
                    const double second = read_us(true);
                    us2 = (us2 + read_us(false)) / 2.;
                    const double mma_us = (first + second) / 2.;
                    std::printf("kv bench: depth %-6lld int8    %d rows: %8.1f us MMA read alone, %6.0f GB/s of one row's K and V "
                                "shards=%d waves=%.3f\n", (long long) depth, rows, mma_us, kv / mma_us / 1000.,
                                chosen.shards, (double) chosen.blocks / chosen.slots);
                    // The shard rule against the halving rule it falls back to, interleaved: at the cell's own bound, then at
                    // the serving graph's bucket bound with its proven lower bound (session_forward.cpp's full_keys_of and its use).
                    using Shards = ink::Int8MmaShards;
                    const auto pair = [&](const ink::AttnArgs* args, int64_t bound, ink::Int8MmaPlanInfo& automatic,
                                          ink::Int8MmaPlanInfo& previous, double& auto_us, double& previous_us) {
                        const double a1 = read_us(true, false, ink::Int8MmaPlan::Auto, &automatic, Shards::Auto, args, bound);
                        const double b1 = read_us(true, false, ink::Int8MmaPlan::Auto, &previous, Shards::Previous, args, bound);
                        const double b2 = read_us(true, false, ink::Int8MmaPlan::Auto, nullptr, Shards::Previous, args, bound);
                        const double a2 = read_us(true, false, ink::Int8MmaPlan::Auto, nullptr, Shards::Auto, args, bound);
                        auto_us = (a1 + a2) / 2.;
                        previous_us = (b1 + b2) / 2.;
                    };
                    ink::Int8MmaPlanInfo ca, cp, ba, bp;
                    double ca_us = 0., cp_us = 0., ba_us = 0., bp_us = 0.;
                    pair(nullptr, 0, ca, cp, ca_us, cp_us);
                    std::printf("kv MMA cell: depth=%lld T=%d plan=%s stages=%d resident=%d slots=%d auto=%.1f us shards=%d "
                                "waves=%.3f busy=%.3f units=%.2f previous=%.1f us shards=%d waves=%.3f busy=%.3f units=%.2f "
                                "(%+.1f%%)\n", (long long) depth, rows, mma_ring_name(ca), ca.stages, ca.resident, ca.slots,
                                ca_us, ca.shards, (double) ca.blocks / ca.slots, (double) ca.busy / ca.slots, ca.units, cp_us,
                                cp.shards, (double) cp.blocks / cp.slots, (double) cp.busy / cp.slots, cp.units,
                                100. * (ca_us / cp_us - 1.));
                    int64_t bucket = 1024;
                    while (bucket < depth) bucket <<= 1;
                    int64_t below = bucket / 2;
                    if (rows == 1 && bucket == ink::kMmaDeepMinKeys) {
                        bucket *= 2;
                        below = ink::kMmaDeepMinKeys - 1;
                    }
                    ink::AttnArgs served = aa;
                    served.min_full_keys = below + 2 - rows;
                    served.cap = bucket;   // a context of at least the bucket; the rows read only the cache's first depth cells
                    pair(&served, bucket, ba, bp, ba_us, bp_us);
                    std::printf("kv MMA bucket: depth=%lld T=%d bound=%lld fewest=%lld auto=%.1f us shards=%d waves=%.3f "
                                "previous=%.1f us shards=%d waves=%.3f (%+.1f%%)\n", (long long) depth, rows,
                                (long long) bucket, (long long) served.min_full_keys, ba_us, ba.shards,
                                (double) ba.blocks / ba.slots, bp_us, bp.shards, (double) bp.blocks / bp.slots,
                                100. * (ba_us / bp_us - 1.));
                }
                std::printf("kv bench: depth %-6lld %-7s %d rows: %8.1f us the read alone,    %6.0f GB/s of one row's K and V\n",
                            (long long) depth, f.name, rows, us2, kv / us2 / 1000.);
                const auto bench_plans = [&](std::initializer_list<ink::Int8MmaPlan> plans) {
                    struct Sample {
                        ink::Int8MmaPlan plan;
                        ink::Int8MmaPlanInfo info;
                        double us;
                    };
                    std::vector<Sample> samples;
                    for (auto plan : plans) {
                        ink::Int8MmaPlanInfo info;
                        const double us = read_us(true, false, plan, &info);
                        samples.push_back({plan, info, us});
                    }
                    for (auto it = samples.rbegin(); it != samples.rend(); ++it)
                        if (it->info.resident != 0)
                            it->us = (it->us + read_us(true, false, it->plan)) / 2.;
                    for (const auto& sample : samples) {
                        const auto& info = sample.info;
                        const char* name = mma_plan_name(sample.plan);
                        if (info.resident == 0)
                            std::printf("kv MMA plan: depth=%lld T=%d %s unavailable\n", (long long) depth, rows, name);
                        else
                            std::printf("kv MMA plan: depth=%lld T=%d %s %.1f us %.0f GB/s stages=%d ping_pong=%d shared=%zu "
                                        "resident=%d slots=%d shards=%d waves=%.3f busy=%.3f units=%.2f\n", (long long) depth,
                                        rows, name, sample.us, kv / sample.us / 1000., info.stages, info.ping_pong, info.shared,
                                        info.resident, info.slots, info.shards, (double) info.blocks / info.slots,
                                        (double) info.busy / info.slots, info.units);
                    }
                };
                using Plan = ink::Int8MmaPlan;
                if (compare && rows >= 6 && depth >= kKeysPartTail)
                    bench_plans({Plan::Auto, Plan::TwoStageRing, Plan::ThreeStageRing, Plan::OneStagePingPong});
                if (compare && rows == 1 && depth >= 65536)
                    bench_plans({Plan::NarrowRing, Plan::Direct});
                if (compare && rows <= 2) {
                    const double scalar_a = read_us(false, true);
                    const double mma_b = read_us(true, true);
                    const double mma_c = read_us(true, true);
                    const double scalar_d = read_us(false, true);
                    std::printf("kv bench: depth %-6lld int8    %d rows: %8.1f -> %8.1f us scalar -> MMA prepare+read (PDL)\n",
                                (long long) depth, rows, (scalar_a + scalar_d) / 2., (mma_b + mma_c) / 2.);
                }
            }
            cudaFree(kc);
            cudaFree(vc);
        }
    if (t0) cudaEventDestroy(t0);
    if (t1) cudaEventDestroy(t1);
    for (void* p : {(void*) y, (void*) taps, (void*) qs, (void*) rs, (void*) kr, (void*) vr, (void*) table, (void*) q, (void*) r,
                    (void*) sink, (void*) pos, (void*) q8, scr})
        if (p) cudaFree(p);
    return ok;
}

}  // namespace inkling2_kv_int8_parity_detail
