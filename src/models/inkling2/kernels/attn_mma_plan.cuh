// src/models/inkling2/kernels/attn_mma_plan.cuh - the MMA decode planning of attn.cu: the per-device probe of the
// plans, the slice shapes and makespan, the shard choice and the launch of the slice kernel.
#pragma once

#include "attn_common.cuh"
#include "attn_mma_split.cuh"

#include "basalt/kernels/slices.hpp"
#include "basalt/log.hpp"
#include "basalt/models/inkling2/kernels.hpp"
#include "basalt/throw.hpp"
#include "window_plan.hpp"

#include <cuda_runtime.h>

#include <algorithm>
#include <atomic>
#include <cmath>
#include <cstdint>
#include <mutex>
#include <string>
#include <tuple>
#include <vector>

namespace basalt::models::inkling2 {
namespace {

struct MmaLaunch {
    size_t shared = 0;
    int stages = 0, resident = 0;
    bool ping_pong = false;
};

struct MmaDevice {
    int sms = 0, l2 = 0;
    int slices = kMaxSplits;   // an INT8 row's most slices on this card (slices.hpp), the same for every plan and reader
    MmaLaunch plans[3][2];  // narrow, one slab, two slabs; L2-resident/streaming
    MmaLaunch two_stage_ring, three_stage_ring, one_stage_ping_pong;
    MmaLaunch singleton;
    MmaLaunch register_ring[2][2];   // windows staged through registers: one slab, two slabs; without, with ping-pong V
    // The plan a window of one slab, of two slabs, takes: its register-staged form with the most blocks a multiprocessor
    // (ping-pong V on a tie), where that is more than the shared-ring plans of its slab count fit; else none (the rings).
    MmaLaunch window[2];
};

void check_mma_probe(cudaError_t error) {
    if (error != cudaSuccess) basalt::throw_runtime("inkling2 attention device probe: %s", cudaGetErrorString(error));
}

int mma_attribute(int dev, cudaDeviceAttr attr) {
    int value = 0;
    check_mma_probe(cudaDeviceGetAttribute(&value, attr, dev));
    return value;
}

template <int Slabs, bool Narrow>
void mma_probe_plans(MmaDevice& device, int per_block, int per_sm, int reserved) {
    const auto kernel = attn_mma_split_kernel<Slabs, Narrow>;
    check_mma_probe(cudaFuncSetAttribute(kernel, cudaFuncAttributeMaxDynamicSharedMemorySize, per_block));
    if constexpr (!Narrow)
        check_mma_probe(cudaFuncSetAttribute(kernel, cudaFuncAttributePreferredSharedMemoryCarveout, cudaSharedmemCarveoutMaxShared));
    const size_t compact_budget = (size_t) std::max(0, std::min(per_block / 2, per_sm / 2 - reserved));
    auto& plans = device.plans[Narrow ? 0 : Slabs];
    const auto rank = [compact_budget](const MmaLaunch& plan) {
        // Wide windows take two copy stages at equal residency (a third is no faster), then deeper pipelines.
        if constexpr (Slabs == 2) return std::make_tuple(plan.resident, plan.stages == 2, plan.stages, plan.ping_pong);
        else return std::make_tuple(!Narrow || plan.shared <= compact_budget, plan.resident, plan.ping_pong, plan.stages);
    };
    for (const bool ping_pong : {true, false}) {
        for (int stages = 1; stages <= 3; ++stages) {
            const size_t shared = sizeof(MmaSmem<Slabs>) + (ping_pong ? sizeof(MmaVTile) : 0) + stages * sizeof(MmaRawTile);
            if (shared > (size_t) per_block) continue;
            int resident = 0;
            check_mma_probe(cudaOccupancyMaxActiveBlocksPerMultiprocessor(&resident, kernel, kWarps * 32, shared));
            resident = std::min(resident, per_sm / ((int) shared + reserved));
            if constexpr (Slabs != 2) resident = std::min(resident, 2);
            if (resident == 0) continue;
            const MmaLaunch candidate{shared, stages, resident, ping_pong};
            if constexpr (Slabs == 2) {
                if (!ping_pong && stages == 2) device.two_stage_ring = candidate;
                if (!ping_pong && stages == 3) device.three_stage_ring = candidate;
                if (ping_pong && stages == 1) device.one_stage_ping_pong = candidate;
            }
            for (int streaming = stages == 3; streaming < 2; ++streaming) {
                auto& best = plans[streaming];
                if (best.resident == 0 || rank(candidate) > rank(best)) best = candidate;
            }
        }
    }
    if (plans[0].resident == 0 || plans[1].resident == 0)
        basalt::throw_runtime("inkling2: no resident attention MMA block");
}

MmaDevice mma_devices[kOptInDevices];

void log_mma_plan(int dev, const MmaDevice& d, const char* geometry, const char* regime, const MmaLaunch& plan,
                  bool registers = false) {
    const char* name = registers ? (plan.ping_pong ? "registers-ping-pong" : "registers") :
                       plan.stages == 0 ? "direct" : plan.ping_pong ? "ping-pong-ring" : "ring";
    basalt::log::info("basalt inkling2", "INT8 MMA CUDA%d %s/%s plan=%s stages=%d shared=%zuB resident=%d CTAs/SM slots=%d",
                      dev, geometry, regime, name, plan.stages, plan.shared, plan.resident, d.sms * plan.resident);
}

const MmaDevice& mma_device(int dev) {
    static std::once_flag probed[kOptInDevices];
    std::call_once(probed[dev], [dev] {
        MmaDevice& d = mma_devices[dev];
        d.sms = mma_attribute(dev, cudaDevAttrMultiProcessorCount);
        d.l2 = mma_attribute(dev, cudaDevAttrL2CacheSize);
        const int per_block = mma_attribute(dev, cudaDevAttrMaxSharedMemoryPerBlockOptin);
        const int per_sm = mma_attribute(dev, cudaDevAttrMaxSharedMemoryPerMultiprocessor);
        const int reserved = mma_attribute(dev, cudaDevAttrReservedSharedMemoryPerBlock);
        mma_probe_plans<1, true>(d, per_block, per_sm, reserved);
        mma_probe_plans<1, false>(d, per_block, per_sm, reserved);
        mma_probe_plans<2, false>(d, per_block, per_sm, reserved);
        constexpr int shared = sizeof(MmaSmem<1>) + sizeof(MmaVTile);
        if (shared <= per_block) {
            int resident = 0;
            check_mma_probe(cudaOccupancyMaxActiveBlocksPerMultiprocessor(
                &resident, attn_mma_split_kernel<1, true, true>, kWarps * 32, shared));
            resident = std::min({resident, per_sm / (shared + reserved), 3});
            d.singleton = {shared, 0, resident, true};
        }
        // one slice count for every plan, so a row's slices do not depend on its window's width; the register plans,
        // probed at the first call they can serve, count with their launch bound
        std::vector<int> resident = {kRegisterResident};
        for (const MmaLaunch& plan : {d.plans[0][1], d.plans[1][1], d.plans[2][1], d.singleton})
            if (plan.resident > 0 && std::find(resident.begin(), resident.end(), plan.resident) == resident.end())
                resident.push_back(plan.resident);
        std::sort(resident.begin(), resident.end());
        d.slices = basalt::kernels::slice_count(d.sms, resident, kKvHeads, kWindowMmaSplits, kMaxSplits);
        check_mma_probe(cudaMemcpyToSymbol(c_slices, &d.slices, sizeof(int)));
        std::string per;
        for (const int r : resident) per += (per.empty() ? "" : "/") + std::to_string(r);
        basalt::log::info("basalt inkling2", "attention slices %d (SMs %d, resident %s)", d.slices, d.sms, per.c_str());
        if (d.singleton.resident > 0) log_mma_plan(dev, d, "singleton", "all", d.singleton);
        const char* geometries[] = {"narrow", "one-slab", "two-slab"};
        for (int g = 0; g < 3; ++g) {
            log_mma_plan(dev, d, geometries[g], "L2", d.plans[g][0]);
            log_mma_plan(dev, d, geometries[g], "streaming", d.plans[g][1]);
        }
    });
    return mma_devices[dev];
}

// The register-staged window plans, probed and chosen once per card (window_plan.hpp). Probed at the card's first call
// that can take them, not at load: probing loads their code, which would otherwise sit on the card while the expert
// placement sizes it. Not under capture (loading code then is not allowed): such a call takes the rings. An optional probe
// that runs out of memory leaves the rings serving; any other error throws. True: d.register_ring and d.window are set.
std::atomic<bool> mma_windows_probed[kOptInDevices];

bool mma_windows(int dev, cudaStream_t stream) {
    if (mma_windows_probed[dev].load(std::memory_order_acquire)) return true;
    cudaStreamCaptureStatus capture = cudaStreamCaptureStatusNone;
    check_mma_probe(cudaStreamIsCapturing(stream, &capture));
    if (capture != cudaStreamCaptureStatusNone) return false;
    static std::once_flag probed[kOptInDevices];
    std::call_once(probed[dev], [dev] {
        MmaDevice& d = mma_devices[dev];
        const int per_block = mma_attribute(dev, cudaDevAttrMaxSharedMemoryPerBlockOptin);
        const int per_sm = mma_attribute(dev, cudaDevAttrMaxSharedMemoryPerMultiprocessor);
        const int reserved = mma_attribute(dev, cudaDevAttrReservedSharedMemoryPerBlock);
        MmaLaunch found[2][2] = {};
        // false: a probe ran out of memory (loading the kernel's code); anything else throws
        const auto probe_registers = [&](auto kernel, size_t slab_bytes, MmaLaunch (&out)[2]) {
            for (const bool ping_pong : {false, true}) {
                const size_t bytes = slab_bytes + (ping_pong ? sizeof(MmaVTile) : 0);
                if (bytes > (size_t) per_block) continue;
                int resident = 0;
                cudaError_t e = cudaFuncSetAttribute(kernel, cudaFuncAttributeMaxDynamicSharedMemorySize, (int) bytes);
                if (e == cudaSuccess) e = cudaOccupancyMaxActiveBlocksPerMultiprocessor(&resident, kernel, kWarps * 32, bytes);
                if (e == cudaErrorMemoryAllocation) {
                    cudaGetLastError();
                    return false;
                }
                check_mma_probe(e);
                out[ping_pong] = {bytes, 0, std::min(resident, per_sm / ((int) bytes + reserved)), ping_pong};
            }
            return true;
        };
        const bool ok = probe_registers(attn_mma_split_kernel<1, false, false, true>, sizeof(MmaSmem<1>), found[0]) &&
                        probe_registers(attn_mma_split_kernel<2, false, false, true>, sizeof(MmaSmem<2>), found[1]);
        if (!ok)
            basalt::log::warn("basalt inkling2",
                              "INT8 MMA CUDA%d windows: the register plans could not be loaded; the rings serve", dev);
        const char* geometries[] = {"one-slab", "two-slab"};
        for (int s = 0; s < 2; ++s) {
            if (ok) d.register_ring[s][0] = found[s][0], d.register_ring[s][1] = found[s][1];
            // one slab: the narrow and one-slab rings; two slabs: the two-slab rings (each L2-resident and streaming)
            int rings = 0;
            for (int g = s == 0 ? 0 : 2; g <= s + 1; ++g)
                rings = std::max({rings, d.plans[g][0].resident, d.plans[g][1].resident});
            const WindowPlan plan = window_plan(ok, found[s][0].resident, found[s][1].resident, rings);
            if (plan != WindowPlan::Rings) {
                d.window[s] = found[s][plan == WindowPlan::RegistersPingPong];
                log_mma_plan(dev, d, geometries[s], "windows", d.window[s], true);
            }
        }
        mma_windows_probed[dev].store(true, std::memory_order_release);
    });
    return mma_windows_probed[dev].load(std::memory_order_acquire);
}

// A row's slices as the shard model sees them: their count and the last one's share of a full slice's keys.
struct SliceShape {
    int splits = 0;
    double last = 0.;
};

SliceShape slice_shape(int64_t n, int slices) {
    const int span = span_of((int) n, slices), splits = (int) ((n + span - 1) / span);
    return {splits, (double) (n - (int64_t) (splits - 1) * span) / span};
}

// Slice times until the launch's last block ends in a heuristic model of it: equal slots, no per-block setup, a full
// slice taking one unit. Shard z's blocks (a head and segment each) take the row's slices z, z + shards, ...; a shard past
// the row's slices ends at once. Blocks start in launch order on the slots that free first.
double mma_makespan(int shards, SliceShape row, int blocks_per_shard, int slots) {
    struct Run {
        double end;
        int slots;
    };
    const auto by_end = [](const Run& x, const Run& y) { return x.end < y.end; };
    // The slots by the time they free, earliest first. A shard leaves at most one run partly taken, so the runs stay
    // within one more than the shards.
    Run free[kMaxSplits + 2];
    int runs = 1;
    free[0] = {0., slots};
    double end = 0.;
    for (int z = 0; z < std::min({shards, row.splits, kMaxSplits}); ++z) {
        const int behind = row.splits - 1 - z;   // the row's slices from this shard's first to its last
        const double work = behind / shards + (behind % shards == 0 ? row.last : 1.);
        for (int left = blocks_per_shard; left > 0;) {
            const Run start = free[0];
            const int k = std::min(left, start.slots);
            left -= k;
            if (k == start.slots) {
                std::copy(free + 1, free + runs, free);
                --runs;
            } else {
                free[0].slots -= k;
            }
            const Run done{start.end + work, k};
            end = std::max(end, done.end);
            Run* at = std::upper_bound(free, free + runs, done, by_end);
            std::copy_backward(at, free + runs, free + runs + 1);
            *at = done;
            ++runs;
        }
    }
    return end;
}

// The fewest slices a row of `fewest` keys or more can have, below a larger slice size: within one slice size the count
// grows with the keys, and the first count of each larger size grows with it.
int least_splits(int64_t fewest, int slices) {
    const int64_t size = (int64_t) kUnit * slices;
    return std::min(slice_shape(fewest, slices).splits, slice_shape((fewest + size - 1) / size * size + 1, slices).splits);
}

// The shard count for rows of `fewest` to `widest` keys. Another count replaces `previous` only where the model rates it
// no slower on every shape the rows can take and faster on one; where the model cannot tell, `previous` stays. The model
// is a heuristic: the device can rank two counts it ties, or even orders, the other way.
int mma_shards(int z, int64_t fewest, int64_t widest, int blocks_per_shard, int slots, int previous, int slices) {
    // Rows of one slice size take the widest row's shape. A range across slice sizes (a padded launch bound, the graph
    // bucket's, where only the bound is known) holds rows of any slice count from its fewest up to z, each taken as full.
    SliceShape shapes[kMaxSplits];
    int count = 0;
    if (span_of((int) fewest, slices) == span_of((int) widest, slices)) {
        shapes[count++] = slice_shape(widest, slices);
    } else {
        for (int splits = least_splits(fewest, slices); splits <= z; ++splits) shapes[count++] = {splits, 1.};
    }
    constexpr double kEps = 1e-6;
    double base[kMaxSplits];
    double best_total = 0.;
    for (int i = 0; i < count; ++i) best_total += base[i] = mma_makespan(previous, shapes[i], blocks_per_shard, slots);
    int best = previous;
    for (int shards = 1; shards <= z; ++shards) {
        if (z % shards != 0 || shards == previous) continue;
        bool no_slower = true, faster = false;
        double total = 0.;
        for (int i = 0; i < count && no_slower; ++i) {
            const double t = mma_makespan(shards, shapes[i], blocks_per_shard, slots);
            no_slower = t <= base[i] + kEps;
            faster |= t < base[i] - kEps;
            total += t;
        }
        // Of the counts that beat `previous`, the shortest total time, then the fewer blocks.
        if (no_slower && faster && (total < best_total - kEps || (total <= best_total + kEps && shards < best))) {
            best = shards;
            best_total = total;
        }
    }
    return best;
}

// mma_shards for a launch: computed once per distinct input and then only looked up. Rows of one slice size are keyed by
// the widest row, a range across slice sizes by its fewest slice count (with z, the shapes it spans).
int mma_shards_cached(int z, int64_t fewest, int64_t widest, int blocks_per_shard, int slots, int previous, int slices) {
    struct Entry {
        int z, blocks, slots, previous, slices;
        int64_t shape;
        int shards;
    };
    static std::mutex lock;
    static Entry entries[64];
    static int used = 0, next = 0;
    const int64_t shape =
        span_of((int) fewest, slices) == span_of((int) widest, slices) ? widest : -(int64_t) least_splits(fewest, slices);
    std::lock_guard<std::mutex> hold(lock);
    for (int i = 0; i < used; ++i) {
        const Entry& e = entries[i];
        if (e.z == z && e.blocks == blocks_per_shard && e.slots == slots && e.previous == previous && e.slices == slices &&
            e.shape == shape)
            return e.shards;
    }
    const int shards = mma_shards(z, fewest, widest, blocks_per_shard, slots, previous, slices);
    entries[next] = {z, blocks_per_shard, slots, previous, slices, shape, shards};
    next = (next + 1) % 64;
    used = std::max(used, next == 0 ? 64 : next);
    return shards;
}

template <int Slabs, bool Narrow = false, bool Direct = false, bool Registers = false>
void launch_mma(const AttnArgs& a, int rows, int min_keys, int64_t max_keys, int z, float* part_ml,
                float* part_acc, cudaStream_t stream, const MmaDevice& device, const MmaLaunch* forced,
                Int8MmaPlanInfo* info, Int8MmaShards shard_rule, int shard_count) {
    const int segments = a.seg.at.n > 0 ? a.seg.at.n : (a.seg.at_d ? (a.seg.n_segs > 0 ? a.seg.n_segs : std::min(rows, (int) bk::kWindowSegsMax)) : 1);
    const int64_t bytes_per_segment = max_keys * (2 * kKvHeads * kKvInt8RowBytes);
    const auto& plan = forced ? *forced : Direct ? device.singleton :
                       device.plans[Narrow ? 0 : Slabs][bytes_per_segment > device.l2 / segments];
    const int slots = device.sms * plan.resident;
    const int blocks_per_shard = segments * kKvHeads;
    // The halving rule: fewer, longer shards while the launch still fills its floor of slots.
    int previous = z;
    const int wave_floor = slots * (Narrow && !Direct ? 2 : 1);
    while (previous % 2 == 0 && previous / 2 * blocks_per_shard >= wave_floor) previous /= 2;
    const int64_t fewest = std::min(max_keys, std::max({a.min_full_keys, (int64_t) min_keys, (int64_t) 1}));
    const int shards = shard_count > 0 ? std::min(shard_count, z) : shard_rule == Int8MmaShards::Previous ? previous :
                       mma_shards_cached(z, fewest, max_keys, blocks_per_shard, slots, previous, device.slices);
    if (info) {
        const SliceShape widest = slice_shape(max_keys, device.slices);
        *info = {plan.shared, plan.stages, plan.resident, plan.ping_pong, shards, shards * blocks_per_shard, slots,
                 std::min(shards, widest.splits) * blocks_per_shard, mma_makespan(shards, widest, blocks_per_shard, slots)};
    }
    const auto& pdl = bk::pdl_state();
    const int prime_span = Narrow && !Direct && pdl.on && pdl.plain == 0 && a.seg.at.n == 0 && a.seg.at_d == nullptr &&
                           a.min_full_keys >= min_keys && max_keys <= a.cap ? span_of((int) a.min_full_keys, device.slices) : 0;
    if (info) info->prime_span = prime_span;
    const dim3 grid(segments, kKvHeads, shards);
    bk::launch_pdl(attn_mma_split_kernel<Slabs, Narrow, Direct, Registers>, grid, dim3(kWarps * 32), plan.shared, stream,
                   a, rows, min_keys, z, plan.stages, plan.ping_pong, prime_span, part_ml, part_acc);
}

}  // namespace

}  // namespace basalt::models::inkling2
