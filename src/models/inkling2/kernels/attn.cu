// src/models/inkling2/kernels/attn.cu - Inkling 2's decode attention: a query head's scores take a per-query relative bias
// over the last kExtent positions, and a per-query sink logit sits in the softmax's denominator.
//
// A row's keys split in slices whose size comes from the row's own key count alone (whole tiles of the block's four warps, at
// most the card's slice count for an INT8 cache, slices.hpp, at most kMaxSplits for the others), so a row's bits do not depend
// on the other rows of its call or on the launch's bound. A block takes one row, one key/value head (its three query heads)
// and one slice; each warp walks its tiles of 32 keys with a lane a key: the lane loads and scores its key in registers,
// stages V in shared memory, then sums four output channels. For deep INT8 reads, a block instead shares its slice's K/V tiles
// across consecutive rows of the same conversation. Both paths merge a row's slices with its sink, gate the heads and round to
// the output projection's q8_1 blocks.
#include "basalt/kernels/kv_fp4.cuh"
#include "basalt/kernels/pdl.hpp"
#include "basalt/kernels/q8_1_finite.hpp"
#include "basalt/log.hpp"
#include "basalt/models/inkling2/kernels.hpp"
#include "basalt/throw.hpp"
#include "window_plan.hpp"
#include "attn_mma.cuh"
#include "prep.cuh"
#include "slices.hpp"

#include <cooperative_groups.h>
#include <cuda_fp16.h>
#include <cuda_fp8.h>
#include <cuda_runtime.h>

#include <algorithm>
#include <atomic>
#include <cmath>
#include <mutex>
#include <tuple>
#include <vector>

// One translation unit on purpose.  A .cu file is one CUDA module, and a module loads as a whole at the first use of
// any of its kernels (the engine loads kernels lazily).  The .cuh parts are this file's sections by role, included
// where the section stands; a part built as a .cu of its own would load at its own first use, which can fall inside
// a decode window.

#include "attn_common.cuh"
#include "attn_split.cuh"
#include "attn_mma_kernel.cuh"
#include "attn_mma_split.cuh"
#include "attn_window.cuh"

namespace basalt::models::inkling2 {

int opt_in_device() {
    int dev = 0;
    if (cudaGetDevice(&dev) != cudaSuccess || dev < 0 || dev >= kOptInDevices) basalt::throw_runtime("inkling2: device out of range");
    return dev;
}

size_t attention_decode_scratch(int rows, int64_t max_keys) {
    const size_t slots = (size_t) rows * kHeads * (size_t) launch_splits(max_keys, kMaxSplits);   // any card's count
    return slots * (2 + kHeadDim) * sizeof(float);
}

}  // namespace basalt::models::inkling2

#include "attn_mma_plan.cuh"

namespace basalt::models::inkling2 {

void attention_decode_int8_init() { (void) mma_device(opt_in_device()); }

// Only full-cache INT8 has an MMA reader. Its cutoff is a property of the row, not the padded launch bound.
static bool mma_decode(const AttnArgs& a, int rows, int64_t max_keys) {
    const int limit = (a.seg.at.n > 0 || a.seg.at_d != nullptr) ? kBatchRows : kDecodeRows;
    return a.int8 && a.window == 0 && rows <= limit && (kMmaSingleton || rows >= 2) && max_keys >= kMmaMinKeys;
}

static bool launch_attention_decode(const AttnArgs& a, int rows, int64_t max_keys, void* scratch, float* out, void* stream,
                                    bool mma, int mma_min_keys, bool scalar_prefix, Int8MmaPlan plan = Int8MmaPlan::Auto,
                                    Int8MmaPlanInfo* info = nullptr, Int8MmaShards shards = Int8MmaShards::Auto,
                                    int shard_count = 0) {
    if (rows <= 0) return true;
    cudaStream_t s = (cudaStream_t) stream;
    const int z = launch_splits(max_keys, a.int8 ? mma_device(opt_in_device()).slices : kMaxSplits);
    float* part_ml = static_cast<float*>(scratch);
    float* part_acc = part_ml + (size_t) rows * kHeads * z * 2;
    static bool attr[kOptInDevices] = {};   // the opt-in is per device: a layer split launches these on two cards
    const int dev = opt_in_device();
    if (bool& set = attr[dev]; !set) {
        cudaFuncSetAttribute(attn_split_kernel<false, false>, cudaFuncAttributeMaxDynamicSharedMemorySize, (int) sizeof(Smem));
        cudaFuncSetAttribute(attn_split_kernel<true, false>, cudaFuncAttributeMaxDynamicSharedMemorySize, (int) sizeof(Smem));
        cudaFuncSetAttribute(attn_split_kernel<false, true>, cudaFuncAttributeMaxDynamicSharedMemorySize, (int) sizeof(Smem));
        cudaFuncSetAttribute(attn_split_kernel<false, true, true>, cudaFuncAttributeMaxDynamicSharedMemorySize, (int) sizeof(Smem));
        cudaFuncSetAttribute(attn_split_kernel<false, false, false, true>, cudaFuncAttributeMaxDynamicSharedMemorySize, (int) sizeof(Smem));
        set = true;

    }
    const bool seg_mode = a.seg.at.n > 0 || a.seg.at_d != nullptr;
    const bool use_mma = !a.int8;
    const int mma_z = a.window > 0 ? kWindowMmaSplits : z;
    if (use_mma) {
        int nseg = 1, max_seg_rows = rows;
        if (a.seg.at.n > 0) {
            nseg = a.seg.at.n;
            max_seg_rows = 1;
            for (int k = 0; k < nseg; ++k) max_seg_rows = std::max(max_seg_rows, a.seg.at.row0[k + 1] - a.seg.at.row0[k]);
        } else if (a.seg.at_d != nullptr) {
            nseg = a.seg.n_segs > 0 ? a.seg.n_segs : std::min(rows, (int) bk::kWindowSegsMax);
            max_seg_rows = a.seg.max_seg_rows > 0
                               ? a.seg.max_seg_rows
                               : (a.seg.n_segs > 0 ? std::min(kDecodeRows, std::max(1, rows - (a.seg.n_segs - 1)))
                                                   : std::min(rows, kDecodeRows));
        }
        static int sms_of[kOptInDevices] = {};
        if (!sms_of[dev]) cudaDeviceGetAttribute(&sms_of[dev], cudaDevAttrMultiProcessorCount, dev);
        const int bm = max_seg_rows * kGroup > 16 ? 32 : 16;
        const int tiles_per_seg = (max_seg_rows * kGroup + bm - 1) / bm;
        const int slots64 = sms_of[dev] * (bm == 16 ? 3 : 2);
        const int64_t act_splits = std::min<int64_t>(mma_z, std::max<int64_t>(1, (max_keys + 63) / 64));
        const bool half_kv = (a.window == 0) && ((int64_t) (nseg * tiles_per_seg) * kKvHeads * act_splits > slots64) &&
                             max_keys > 4096;
        const dim3 grid((unsigned) (nseg * tiles_per_seg), kKvHeads, (unsigned) mma_z);
        if (bm == 32) {
            if (half_kv) {
                if (a.nvfp4) bk::launch_pdl(attn_mma_kernel<false, 32, 64, true>, grid, dim3(128), 0, s, a, rows, tiles_per_seg, mma_z, z, part_ml, part_acc);
                else if (a.fp8) bk::launch_pdl(attn_mma_kernel<true, 32, 32>, grid, dim3(128), 0, s, a, rows, tiles_per_seg, mma_z, z, part_ml, part_acc);
                else bk::launch_pdl(attn_mma_kernel<false, 32, 32>, grid, dim3(128), 0, s, a, rows, tiles_per_seg, mma_z, z, part_ml, part_acc);
            } else {
                if (a.nvfp4) bk::launch_pdl(attn_mma_kernel<false, 32, 64, true>, grid, dim3(128), 0, s, a, rows, tiles_per_seg, mma_z, z, part_ml, part_acc);
                else if (a.fp8) bk::launch_pdl(attn_mma_kernel<true, 32, 64>, grid, dim3(128), 0, s, a, rows, tiles_per_seg, mma_z, z, part_ml, part_acc);
                else bk::launch_pdl(attn_mma_kernel<false, 32, 64>, grid, dim3(128), 0, s, a, rows, tiles_per_seg, mma_z, z, part_ml, part_acc);
            }
        } else {
            if (half_kv) {
                if (a.nvfp4) bk::launch_pdl(attn_mma_kernel<false, 16, 64, true>, grid, dim3(128), 0, s, a, rows, tiles_per_seg, mma_z, z, part_ml, part_acc);
                else if (a.fp8) bk::launch_pdl(attn_mma_kernel<true, 16, 32>, grid, dim3(128), 0, s, a, rows, tiles_per_seg, mma_z, z, part_ml, part_acc);
                else bk::launch_pdl(attn_mma_kernel<false, 16, 32>, grid, dim3(128), 0, s, a, rows, tiles_per_seg, mma_z, z, part_ml, part_acc);
            } else {
                if (a.nvfp4) bk::launch_pdl(attn_mma_kernel<false, 16, 64, true>, grid, dim3(128), 0, s, a, rows, tiles_per_seg, mma_z, z, part_ml, part_acc);
                else if (a.fp8) bk::launch_pdl(attn_mma_kernel<true, 16, 64>, grid, dim3(128), 0, s, a, rows, tiles_per_seg, mma_z, z, part_ml, part_acc);
                else bk::launch_pdl(attn_mma_kernel<false, 16, 64>, grid, dim3(128), 0, s, a, rows, tiles_per_seg, mma_z, z, part_ml, part_acc);
            }
        }
    } else {
        const dim3 grid((unsigned) rows, kKvHeads, (unsigned) z);
        if (mma) {
            const MmaDevice& device = mma_device(dev);
            const bool direct = !seg_mode && rows == 1 && plan != Int8MmaPlan::NarrowRing && plan != Int8MmaPlan::SharedRing &&
                                device.singleton.resident > 0;
            const bool forced_registers = plan == Int8MmaPlan::RegisterRing || plan == Int8MmaPlan::RegisterPingPong;
            // before any of the call's kernels is queued
            const bool windows = (forced_registers || (plan == Int8MmaPlan::Auto && !direct)) && mma_windows(dev, s);
            if (scalar_prefix) {
                bk::launch_pdl(attn_split_kernel<false, true, true>, grid, dim3(kWarps * 32), sizeof(Smem), s, a, z, part_ml, part_acc);
                check("attention_decode/shallow");
            }
            if (plan == Int8MmaPlan::Direct && device.singleton.resident == 0) return false;
            if (forced_registers) {
                if (!windows) return false;
                const bool one = rows * kGroup <= kMmaRows, ping_pong = plan == Int8MmaPlan::RegisterPingPong;
                const MmaLaunch* forced = &device.register_ring[one ? 0 : 1][ping_pong];
                if (forced->resident == 0) return false;
                if (one)
                    launch_mma<1, false, false, true>(a, rows, mma_min_keys, max_keys, z, part_ml, part_acc, s, device, forced,
                                                      info, shards, shard_count);
                else
                    launch_mma<2, false, false, true>(a, rows, mma_min_keys, max_keys, z, part_ml, part_acc, s, device, forced,
                                                      info, shards, shard_count);
            } else if (direct) {
                launch_mma<1, true, true>(a, rows, mma_min_keys, max_keys, z, part_ml, part_acc, s, device, nullptr, info, shards,
                                          shard_count);
            } else if (const int slabs = rows * kGroup <= kMmaRows ? 1 : 2;
                       windows && plan == Int8MmaPlan::Auto && device.window[slabs - 1].resident > 0) {
                if (slabs == 1)
                    launch_mma<1, false, false, true>(a, rows, mma_min_keys, max_keys, z, part_ml, part_acc, s, device,
                                                      &device.window[0], info, shards, shard_count);
                else
                    launch_mma<2, false, false, true>(a, rows, mma_min_keys, max_keys, z, part_ml, part_acc, s, device,
                                                      &device.window[1], info, shards, shard_count);
            } else if (rows <= 2)
                launch_mma<1, true>(a, rows, mma_min_keys, max_keys, z, part_ml, part_acc, s, device, nullptr, info, shards,
                                    shard_count);
            else if (rows * kGroup <= kMmaRows)
                launch_mma<1>(a, rows, mma_min_keys, max_keys, z, part_ml, part_acc, s, device, nullptr, info, shards,
                              shard_count);
            else {
                const MmaLaunch* forced = nullptr;
                if (plan == Int8MmaPlan::TwoStageRing) forced = &device.two_stage_ring;
                if (plan == Int8MmaPlan::ThreeStageRing) forced = &device.three_stage_ring;
                if (plan == Int8MmaPlan::OneStagePingPong) forced = &device.one_stage_ping_pong;
                if (forced && forced->resident == 0) return false;
                launch_mma<2>(a, rows, mma_min_keys, max_keys, z, part_ml, part_acc, s, device, forced, info, shards, shard_count);
            }
        } else if (a.nvfp4) bk::launch_pdl(attn_split_kernel<false, false, false, true>, grid, dim3(kWarps * 32), sizeof(Smem), s, a, z, part_ml, part_acc);
        else if (a.int8) bk::launch_pdl(attn_split_kernel<false, true>, grid, dim3(kWarps * 32), sizeof(Smem), s, a, z, part_ml, part_acc);
        else if (a.fp8) bk::launch_pdl(attn_split_kernel<true, false>, grid, dim3(kWarps * 32), sizeof(Smem), s, a, z, part_ml, part_acc);
        else bk::launch_pdl(attn_split_kernel<false, false>, grid, dim3(kWarps * 32), sizeof(Smem), s, a, z, part_ml, part_acc);
    }
    check("attention_decode");
    bk::launch_pdl(attn_combine_kernel, dim3((unsigned) rows, kHeads * (kHeadDim / 32)), dim3(32), 0, s, a, z, use_mma ? mma_z : 0, (const float*) part_ml, (const float*) part_acc, out);
    check("attention_decode/combine");
    return true;
}

void attention_decode(const AttnArgs& a, int rows, int64_t max_keys, void* scratch, float* out, void* stream) {
    launch_attention_decode(a, rows, max_keys, scratch, out, stream, mma_decode(a, rows, max_keys), kMmaMinKeys,
                            a.min_full_keys < kMmaMinKeys);
}

bool attention_decode_int8_test(const AttnArgs& a, int rows, int64_t max_keys, void* scratch, float* out, void* stream,
                                bool mma, Int8MmaPlan plan, Int8MmaPlanInfo* info, Int8MmaShards shards, int shard_count) {
    const int limit = (a.seg.at.n > 0 || a.seg.at_d != nullptr) ? kBatchRows : kDecodeRows;
    if (!a.int8 || a.window != 0 || rows < 1 || rows > limit)
        basalt::throw_invalid("inkling2: test needs a full-cache INT8 decode window");
    if (plan != Int8MmaPlan::Auto) {
        const bool singleton_plan = plan == Int8MmaPlan::NarrowRing || plan == Int8MmaPlan::Direct;
        const bool register_plan = plan == Int8MmaPlan::RegisterRing || plan == Int8MmaPlan::RegisterPingPong ||
                                   plan == Int8MmaPlan::SharedRing;
        if (!mma || (register_plan ? rows < 2 : singleton_plan ? rows != 1 : rows * kGroup <= kMmaRows))
            basalt::throw_invalid("inkling2: forced MMA plan does not match the test window");
    }
    if (!mma && (shards != Int8MmaShards::Auto || shard_count != 0))
        basalt::throw_invalid("inkling2: shard override needs the MMA reader");
    if (shard_count < 0) basalt::throw_invalid("inkling2: negative shard count");
    return launch_attention_decode(a, rows, max_keys, scratch, out, stream, mma, 1, false, plan, info, shards, shard_count);
}

int attention_decode_int8_test_min_keys() { return kMmaMinKeys; }

int attention_decode_int8_slices() { return mma_device(opt_in_device()).slices; }

void attention_decode_int8_test_set_slices(int slices) {
    if (slices < kWindowMmaSplits || slices > kMaxSplits) basalt::throw_invalid("inkling2: test slice count out of range");
    const int dev = opt_in_device();
    (void) mma_device(dev);   // probed first, so the probe does not reset the count
    MmaDevice& d = mma_devices[dev];
    d.slices = slices;
    check_mma_probe(cudaMemcpyToSymbol(c_slices, &d.slices, sizeof(int)));
}

void attention_window(const AttnPrep& pa, const AttnArgs& a, int rows, int64_t max_keys, void* scratch, void* stream) {
    if (rows <= 0) return;
#if BASALT_CUDA_CC < 90
    decode_prepare(pa, rows, stream);
    attention_decode(a, rows, max_keys, scratch, nullptr, stream);
#else
    const int fused_splits = (int) std::max<int64_t>(1, (max_keys + kUnit - 1) / kUnit);
    if (!a.int8 || rows > kFusedRows || fused_splits > kClusterSplits || a.q8 == nullptr || a.seg.at.n > 0 ||
        a.seg.at_d != nullptr || mma_decode(a, rows, max_keys)) {
        decode_prepare(pa, rows, stream);
        attention_decode(a, rows, max_keys, scratch, nullptr, stream);
        return;
    }
    // 1-2 rows, a block an SM: each block asks for more than half of an SM's shared memory (it uses sizeof(FusedSmem)), so
    // a cluster's blocks spread over as many SMs instead of sharing them two by two through the preparation and the tile,
    // while the products' small blocks still fit beside one; 3 rows, two blocks an SM, so the 3 x 8 x 8 blocks take one wave
    static size_t smem_of[kOptInDevices] = {};   // per device, as above
    const int dev = opt_in_device();
    (void) mma_device(dev);   // the card's slice count
    size_t& smem = smem_of[dev];
    if (!smem) {
        int per_sm = 0, reserved = 0;
        cudaDeviceGetAttribute(&per_sm, cudaDevAttrMaxSharedMemoryPerMultiprocessor, dev);
        cudaDeviceGetAttribute(&reserved, cudaDevAttrReservedSharedMemoryPerBlock, dev);
        smem = std::max(sizeof(FusedSmem<2>), (size_t) std::max(0, per_sm / 2 - reserved + 128));
        cudaFuncSetAttribute(attn_fused_kernel<false, false, 2>, cudaFuncAttributeMaxDynamicSharedMemorySize, (int) smem);
        cudaFuncSetAttribute(attn_fused_kernel<true, false, 2>, cudaFuncAttributeMaxDynamicSharedMemorySize, (int) smem);
        cudaFuncSetAttribute(attn_fused_kernel<false, true, 2>, cudaFuncAttributeMaxDynamicSharedMemorySize, (int) smem);
        cudaFuncSetAttribute(attn_fused_kernel<false, false, 2, true>, cudaFuncAttributeMaxDynamicSharedMemorySize, (int) smem);
        cudaFuncSetAttribute(attn_fused_kernel<false, false, 3>, cudaFuncAttributeMaxDynamicSharedMemorySize, (int) sizeof(FusedSmem<3>));
        cudaFuncSetAttribute(attn_fused_kernel<true, false, 3>, cudaFuncAttributeMaxDynamicSharedMemorySize, (int) sizeof(FusedSmem<3>));
        cudaFuncSetAttribute(attn_fused_kernel<false, true, 3>, cudaFuncAttributeMaxDynamicSharedMemorySize, (int) sizeof(FusedSmem<3>));
        cudaFuncSetAttribute(attn_fused_kernel<false, false, 3, true>, cudaFuncAttributeMaxDynamicSharedMemorySize, (int) sizeof(FusedSmem<3>));
    }
    const dim3 grid((unsigned) rows, kKvHeads, kClusterSplits);
    cudaStream_t s = (cudaStream_t) stream;
    if (rows <= 2) {
        if (a.nvfp4) bk::launch_pdl(attn_fused_kernel<false, false, 2, true>, grid, dim3(kWarps * 32), smem, s, pa, a);
        else if (a.int8) bk::launch_pdl(attn_fused_kernel<false, true, 2>, grid, dim3(kWarps * 32), smem, s, pa, a);
        else if (a.fp8) bk::launch_pdl(attn_fused_kernel<true, false, 2>, grid, dim3(kWarps * 32), smem, s, pa, a);
        else bk::launch_pdl(attn_fused_kernel<false, false, 2>, grid, dim3(kWarps * 32), smem, s, pa, a);
    } else {
        if (a.nvfp4) bk::launch_pdl(attn_fused_kernel<false, false, 3, true>, grid, dim3(kWarps * 32), sizeof(FusedSmem<3>), s, pa, a);
        else if (a.int8) bk::launch_pdl(attn_fused_kernel<false, true, 3>, grid, dim3(kWarps * 32), sizeof(FusedSmem<3>), s, pa, a);
        else if (a.fp8) bk::launch_pdl(attn_fused_kernel<true, false, 3>, grid, dim3(kWarps * 32), sizeof(FusedSmem<3>), s, pa, a);
        else bk::launch_pdl(attn_fused_kernel<false, false, 3>, grid, dim3(kWarps * 32), sizeof(FusedSmem<3>), s, pa, a);
    }
    check("attention_window");
#endif
}

}  // namespace basalt::models::inkling2
