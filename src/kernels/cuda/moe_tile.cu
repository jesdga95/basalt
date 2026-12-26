// src/kernels/cuda/moe_tile.cu - a decode window's routed experts on tensor cores (moe_ffn.hpp): expert_tile.cuh's
// products over moe_plan's groups, FP32 accumulation. NVFP4 runs on the pipelined kernels of kernels/cuda/expert_tma.cuh
// with f16 activation rows at xh_pos; MXFP8 on expert_tile.cuh's own kernels with bf16 rows at xh_pos. An entry's bits
// do not depend on the tile shape or the pairs beside it (expert_tile.cuh), so the shapes below serve every window.
#include "basalt/kernels/moe_ffn.hpp"

#include "basalt/kernels/expert_plan.hpp"
#include "basalt/kernels/expert_rows.hpp"
#include "basalt/kernels/pdl.hpp"
#include "basalt/log.hpp"
#include "kernels/cuda/expert_tma.cuh"

#include <cuda_bf16.h>
#include <cuda_fp16.h>
#include <cuda_runtime.h>

#include <atomic>
#include <cstdlib>
#include <mutex>
#include <utility>
#include <vector>

namespace basalt::kernels::moe {
namespace {

namespace xt = basalt::kernels::xt;

// the widths the kernels are built for: Qwen3.6-35B-A3B's 2048 x 512 (and its 256 tensor-parallel shard), and
// Ornith-1.5-122B's 3072 x 1024
constexpr int kHidden = 2048, kFf = 512;
constexpr int kOrnWidth = 3072, kOrnFf = 1024;
constexpr int kMaxTileDevs = 64;

void check_err(cudaError_t e, const char* what) {
    if (e != cudaSuccess) {
        basalt::log::error("basalt", "%s: %s", what, cudaGetErrorString(e));
        std::abort();
    }
}

void check(const char* what) { check_err(cudaGetLastError(), what); }

// a thread a pair of one 16-value group: values j and j + 8 as one f16 word at the group's word j
template<bool PDL>
__global__ void rows_kernel(const float* __restrict__ x, int words, uint32_t* __restrict__ xh) {
    if constexpr (PDL) {
        pdl_wait();
        pdl_launch_dependents();
    }
    const int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= words) return;
    const int g = i >> 3, j = i & 7;
    const __half2 h = __floats2half2_rn(x[(size_t) g * 16 + j], x[(size_t) g * 16 + j + 8]);
    xh[i] = *reinterpret_cast<const uint32_t*>(&h);
}

// the same pairs as one bf16 word (the MXFP8 products' activations)
__global__ void rows_bf16_kernel(const float* __restrict__ x, int words, uint32_t* __restrict__ xh) {
    pdl_wait();
    pdl_launch_dependents();
    const int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= words) return;
    const int g = i >> 3, j = i & 7;
    const __nv_bfloat162 h = __floats2bfloat162_rn(x[(size_t) g * 16 + j], x[(size_t) g * 16 + j + 8]);
    xh[i] = *reinterpret_cast<const uint32_t*>(&h);
}

// Gate/up: up to kSmallGateUp pairs on discrete GPUs stages FP32 rows directly (32 gate + 32 up rows by 8 entries over
// 4 stages, skipping rows_kernel); above that, rows_kernel packs f16 rows first. Discrete GPUs use full-K bulk CTA copies
// (16 + 16 rows by 8 entries, 1 stage) up to kBulkGateUp pairs, 32 + 32 rows by 16 entries (KS=512, 2 stages, 4 producer
// warps) up to kMidGateUp pairs, and 64 + 64 rows by 32 entries (2 stages, 4 producer warps) above. Compact integrated
// GPUs keep full-K bulk copies at 2048 (16 + 16 rows by 8 entries below kCompactGateUp pairs, and 32 + 32 rows by 32
// entries with direct activation loads from there) and single-producer sliced shapes at 3072 (32 + 32 by 16 with KS=512
// over 2 stages up to kMidGateUp pairs, and 64 + 64 by 16 over 3 stages above).
// The shapes are templates on the hidden width, so one build serves both families. The full-K bulk shapes carry a whole
// weight row's stage per block, so their shared memory grows with the hidden size: at 3072 they outgrow an SM's 99 KB,
// and only the 2048 width has them.
template<int H> using GateUpSmall = xt::TmaCfg<H, 4, 8, 4, true, 256, 4>;
using GateUpSmallBulk = xt::TmaCfg<kHidden, 2, 8, 1, false, kHidden, 1>;
template<int H> using GateUpMid = xt::TmaCfg<H, 4, 16, 2, false, 512, 4>;
template<int H> using GateUp = xt::TmaCfg<H, 8, 32, 2, false, 256, 4>;
template<int H> using GateUpMidCompact = xt::TmaCfg<H, 4, 16, 2, false, 512>;
template<int H> using GateUpCompact = xt::TmaCfg<H, 8, 16, 3>;
using GateUpWideCompact = xt::TmaCfg<kHidden, 4, 32, 1, false, kHidden, 1, true>;
constexpr int kSmallGateUp = 8;
constexpr int kBulkGateUp = 8;
constexpr int kCompactGateUp = 256;
constexpr int kMidGateUp = 1024;

// Down (ff == 512): discrete GPUs stream full-K weight slices via persistent bulk CTA copies with evict-first L2 hint over
// 2 stages, scaling from 64 rows by 8 entries (up to kSmallDown pairs, keeping wide SM counts filled) to 128 rows by 8
// entries (up to kMidDown pairs) and 64 rows by 16 entries above. Compact integrated GPUs at ff == 512 keep full-K bulk
// copies over 2 stages throughout: 32 rows by 8 entries below kCompactDown pairs and 64 rows by 16 entries with direct
// activation loads from there; at ff == 1024 they use 32 rows by 8 entries below kWideDown pairs and 128 rows by 16
// entries from there. Tensor-parallel ff == 256 uses Down256 below kWideDown pairs and DownWide256 from there.
// The wider full-K down shapes carry a whole weight row's stage per block, so at ff 1024 they outgrow an SM's 99 KB:
// the 1024 width streams its weights in 256-value stages instead (DownChunk), and only the 512 width has them.
template<int F> using DownBulk = xt::TmaCfg<F, 2, 8, 2, false, F, 1>;
using DownBulk64 = xt::TmaCfg<kFf, 4, 8, 2, false, kFf, 1>;
using DownBulk128 = xt::TmaCfg<kFf, 8, 8, 2, false, kFf, 1>;
using DownBulk64T16 = xt::TmaCfg<kFf, 4, 16, 2, false, kFf, 1>;
template<int F> using DownWide = xt::TmaCfg<F, 8, 16, 2>;
template<int F> using DownChunk = xt::TmaCfg<F, 4, 8, 2, false, 256, 4>;
using DownWideCompact = xt::TmaCfg<kFf, 4, 16, 2, false, kFf, 1, true>;
using Down256 = xt::TmaCfg<256, 4, 8, 2, false, 256, 1>;
using DownWide256 = xt::TmaCfg<256, 8, 16, 2>;
constexpr int kSmallDown = 16;
constexpr int kMidDown = 1024;
constexpr int kCompactDown = 256;
constexpr int kWideDown = 1024;
// Integrated GPUs up to this SM count keep the narrower compact tile schedule.
constexpr int kCompactSmMax = 64;

// MXFP8 (expert_tile.cuh's kernels; rows twice NVFP4's bytes): below kMxNarrow pairs 64 weight rows an item by 8 entries
// over three stages (more items: a few experts' rows still fill the card), then 128 rows by 8, 128 rows by 16 over two
// stages from kMxMid, and 64 rows by 32 from kMxWide, where most experts have more than 16 entries.
constexpr int kMxNarrow = 24, kMxMid = 128, kMxWide = 1024;
template<int K> using MxNarrow = xt::Cfg<xt::kMxfp8, K, 8, 64, 3>;
template<int K> using MxSmall = xt::Cfg<xt::kMxfp8, K, 8, 128, 3>;
template<int K> using MxMid = xt::Cfg<xt::kMxfp8, K, 16, 128, 2>;
template<int K> using MxWide = xt::Cfg<xt::kMxfp8, K, 32, 64, 2>;

// down_kernel's finish, never run here (fin is false): the pairs' rows are the call's output
struct NoFinish {
    int* tickets = nullptr;
    __device__ int seg(int) const { return 0; }
    __device__ int target(int) const { return 0; }
    __device__ void finish(int, int, int, int) const {}
};

xt::Plan plan_of(const TilePlan& p) {
    xt::Plan x;
    x.ptr = p.ptr;
    x.start = p.start;
    x.n_groups = p.n_groups;
    x.dst = p.dst;
    x.tok = p.tok;
    return x;
}

NativeExpertLayout layout_of(const Experts& e) {
    NativeExpertLayout L;
    const bool mx = e.type == xt::kMxfp8;
    L.gu_type = L.d_type = L.up_type = mx ? xt::kMxfp8 : xt::kNvfp4;
    L.n_embd = e.hidden;
    L.n_ff = e.ff;
    L.gu_row = L.up_row = mx ? (size_t) e.hidden / 128 * 132 : (size_t) e.hidden / 64 * 36;
    L.d_row = mx ? (size_t) e.ff / 128 * 132 : (size_t) e.ff / 64 * 36;
    L.up_off = (size_t) e.ff * L.gu_row;
    L.down_off = 2 * L.up_off;
    // NVFP4: expert_scale reads the FP32 tail (moe_ffn.hpp's tail_offset) at bytes - 16; MXFP8 has none
    L.bytes = L.down_off + (size_t) e.hidden * L.d_row + (mx ? 0 : 16);
    return L;
}

void ensure_smem(const void* kern, size_t smem) {
    if (smem <= 44 * 1024) return;
    static thread_local std::vector<std::pair<const void*, int>> set_kerns;
    int dev = 0;
    check_err(cudaGetDevice(&dev), "moe tile device");
    for (const auto& kd : set_kerns) {
        if (kd.first == kern && kd.second == dev) return;
    }
    check_err(cudaFuncSetAttribute(kern, cudaFuncAttributeMaxDynamicSharedMemorySize, (int) smem), "moe tile smem");
    set_kerns.emplace_back(kern, dev);
}

// Launches a kernel in the mode matching the PDL launch state: only the PDL instantiation emits griddepcontrol.wait /
// launch_dependents, while the plain instantiation avoids wait overhead when PDL is off.
template<typename KT, typename KF, typename... Args>
void launch_kernel_mode(bool pdl, KT kt, KF kf, dim3 grid, dim3 block, size_t smem, cudaStream_t s, Args... args) {
    if (pdl)
        launch_pdl(kt, grid, block, smem, s, args...);
    else {
        (void) pdl_consume_plain();   // the plain launch takes one plain allowance, as launch_pdl's plain branch does
        kf<<<grid, block, smem, s>>>(args...);
    }
}

template<typename KT, typename KF, typename... Args>
void launch_tile(KT kt, KF kf, dim3 grid, dim3 block, size_t smem, cudaStream_t s, Args... args) {
    const bool pdl = pdl_will_launch((const void*) kt);
    ensure_smem(pdl ? (const void*) kt : (const void*) kf, smem);
    launch_kernel_mode(pdl, kt, kf, grid, block, smem, s, args...);
}

void launch_rows_f16(const float* x, int rows, int hidden, uint16_t* xh, cudaStream_t s) {
    const int words = rows * hidden / 2;
    if (words <= 0) return;
    launch_tile(rows_kernel<true>, rows_kernel<false>, dim3((unsigned) ((words + 255) / 256)), dim3(256), 0, s, x,
                words, reinterpret_cast<uint32_t*>(xh));
}

bool compact_sm() {
    static thread_local int cached_dev = -1;
    static thread_local bool cached = false;
    int dev = 0;
    if (cudaGetDevice(&dev) != cudaSuccess) {
        (void) cudaGetLastError();
        cached_dev = -1;
        cached = false;
        return false;
    }
    if (cached_dev != dev) {
        int integrated = 0, sms = 0;
        if (cudaDeviceGetAttribute(&integrated, cudaDevAttrIntegrated, dev) == cudaSuccess
            && cudaDeviceGetAttribute(&sms, cudaDevAttrMultiProcessorCount, dev) == cudaSuccess) {
            cached = integrated != 0 && sms > 0 && sms <= kCompactSmMax;
            cached_dev = dev;
        } else {
            (void) cudaGetLastError();
            cached_dev = -1;
            cached = false;
        }
    }
    return cached;
}

template<class C>
void mx_gate_up_one(const Experts& e, const TilePlan& p, const uint16_t* xh, uint16_t* h, cudaStream_t s) {
    const int items = xt::max_tiles(p.pairs, e.n_expert, C::TT) * (2 * e.ff / C::ROWS);
    launch_tile(xt::gate_up_kernel<xt::kMxfp8, kHidden, C, true>, xt::gate_up_kernel<xt::kMxfp8, kHidden, C, false>,
                dim3((unsigned) items), dim3(C::NT), (size_t) C::SMEM, s, plan_of(p), layout_of(e), xh, h);
}

template<int K, class C>
void mx_down_one(const Experts& e, const TilePlan& p, const uint16_t* h, float* y, cudaStream_t s) {
    const int items = xt::max_tiles(p.pairs, e.n_expert, C::TT) * (kHidden / C::ROWS);
    launch_tile(xt::down_kernel<xt::kMxfp8, K, C, NoFinish, true>, xt::down_kernel<xt::kMxfp8, K, C, NoFinish, false>,
                dim3((unsigned) items), dim3(C::NT), (size_t) C::SMEM, s, plan_of(p), layout_of(e), h, y, NoFinish{}, false);
}

// Persistent kernel shared-memory attribute and occupancy cache, per (kernel, device).
template<class C, auto KT, auto KF>
int persistent_grid(int items, bool pdl) {
    static std::mutex mu;
    static std::atomic<bool> ready[kMaxTileDevs] = {};
    static int res_pdl[kMaxTileDevs] = {};
    static int res_plain[kMaxTileDevs] = {};
    int dev = 0;
    check_err(cudaGetDevice(&dev), "moe tile device");
    int resident = 0;
    if (dev >= 0 && dev < kMaxTileDevs && ready[dev].load(std::memory_order_acquire)) {
        resident = pdl ? res_pdl[dev] : res_plain[dev];
    } else {
        std::lock_guard<std::mutex> lock(mu);
        if (dev >= 0 && dev < kMaxTileDevs && ready[dev].load(std::memory_order_relaxed)) {
            resident = pdl ? res_pdl[dev] : res_plain[dev];
        } else {
            if (C::SMEM > 44 * 1024) {
                check_err(cudaFuncSetAttribute((const void*) KT, cudaFuncAttributeMaxDynamicSharedMemorySize, (int) C::SMEM),
                          "moe tile smem");
                check_err(cudaFuncSetAttribute((const void*) KF, cudaFuncAttributeMaxDynamicSharedMemorySize, (int) C::SMEM),
                          "moe tile smem");
            }
            int sms = 0, per_t = 0, per_f = 0;
            check_err(cudaDeviceGetAttribute(&sms, cudaDevAttrMultiProcessorCount, dev), "moe tile sms");
            check_err(cudaOccupancyMaxActiveBlocksPerMultiprocessor(&per_t, (const void*) KT, C::NT, C::SMEM),
                      "moe tile occ");
            check_err(cudaOccupancyMaxActiveBlocksPerMultiprocessor(&per_f, (const void*) KF, C::NT, C::SMEM),
                      "moe tile occ");
            const int rt = sms * (per_t > 0 ? per_t : 1);
            const int rf = sms * (per_f > 0 ? per_f : 1);
            if (dev >= 0 && dev < kMaxTileDevs) {
                res_pdl[dev] = rt;
                res_plain[dev] = rf;
                ready[dev].store(true, std::memory_order_release);
            }
            resident = pdl ? rt : rf;
        }
    }
    return items < resident ? items : resident;
}

template<class C>
int gate_up_items(const Experts& e, const TilePlan& p) { return xt::max_tiles(p.pairs, e.n_expert, C::TT) * (2 * e.ff / C::ROWS); }

template<class C>
void gate_up_one(const Experts& e, const TilePlan& p, const void* xh, uint16_t* h, cudaStream_t s) {
    constexpr int K = C::KC * C::KS;   // the shape's own width
    auto* kt = xt::gate_up_tma<K, C, true>;
    auto* kf = xt::gate_up_tma<K, C, false>;
    const bool pdl = pdl_will_launch((const void*) kt);
    const int grid = persistent_grid<C, xt::gate_up_tma<K, C, true>, xt::gate_up_tma<K, C, false>>(
        gate_up_items<C>(e, p), pdl);
    launch_kernel_mode(pdl, kt, kf, dim3((unsigned) grid), dim3(C::NT), (size_t) C::SMEM, s, plan_of(p), layout_of(e),
                       xh, h);
}

template<int K, class C>
void down_one(const Experts& e, const TilePlan& p, const uint16_t* h, float* y, cudaStream_t s) {
    auto* kt = xt::down_tma<K, C, true>;
    auto* kf = xt::down_tma<K, C, false>;
    const int items = xt::max_tiles(p.pairs, e.n_expert, C::TT) * (e.hidden / C::ROWS);
    const bool pdl = pdl_will_launch((const void*) kt);
    const int grid = persistent_grid<C, xt::down_tma<K, C, true>, xt::down_tma<K, C, false>>(items, pdl);
    launch_kernel_mode(pdl, kt, kf, dim3((unsigned) grid), dim3(C::NT), (size_t) C::SMEM, s, plan_of(p), layout_of(e),
                       h, y);
}

void check_shape(const Experts& e, const TilePlan& p, const char* what) {
    const bool qwen = e.hidden == kHidden && (e.ff == kFf || e.ff == 256) && (e.type == xt::kNvfp4 || e.type == xt::kMxfp8);
    const bool ornith = e.hidden == kOrnWidth && e.ff == kOrnFf && e.type == xt::kNvfp4;
    if (!(qwen || ornith) || e.n_expert <= 0 || e.n_expert > xt::kMaxGroups || p.pairs > kPlanMaxPairs) {
        basalt::log::error("basalt", "%s: type %d, hidden %d, width %d, %d experts, %d pairs (built for NVFP4 / MXFP8 %d x %d/256, "
                           "and NVFP4 %d x %d, %d experts)", what, e.type, e.hidden, e.ff, e.n_expert, p.pairs, kHidden, kFf,
                           kOrnWidth, kOrnFf, xt::kMaxGroups);
        std::abort();
    }
}

// The gate/up and down of one width. The shapes only change how the bytes reach shared memory: the consumer's arithmetic
// is the same at every TmaCfg (the stage size shapes the copies, not the order a row's products are summed in), so an
// entry's bits do not depend on the shape or the pairs beside it. The full-K bulk shapes carry a whole weight row's stage
// per block, so they only fit the 2048 width: at 3072 the chunked shapes take their bands.
template<int H>
void gate_up_nvfp4(const Experts& e, const TilePlan& p, const float* x, int rows, uint16_t* xh, uint16_t* h,
                   cudaStream_t s) {
    constexpr bool bulk = H == kHidden;   // the full-K bulk shapes are 2048 only
    if (compact_sm()) {
        launch_rows_f16(x, rows, H, xh, s);
        if constexpr (bulk) {
            if (p.pairs < kCompactGateUp) gate_up_one<GateUpSmallBulk>(e, p, xh, h, s);
            else gate_up_one<GateUpWideCompact>(e, p, xh, h, s);
        } else if (p.pairs <= kMidGateUp) {
            gate_up_one<GateUpMidCompact<H>>(e, p, xh, h, s);
        } else {
            gate_up_one<GateUpCompact<H>>(e, p, xh, h, s);
        }
    } else if (p.pairs <= (bulk ? kSmallGateUp : kBulkGateUp)) {
        gate_up_one<GateUpSmall<H>>(e, p, x, h, s);   // 3072: the FP32-row shape takes the bulk band too
    } else {
        launch_rows_f16(x, rows, H, xh, s);
        if (bulk && p.pairs <= kBulkGateUp) gate_up_one<GateUpSmallBulk>(e, p, xh, h, s);
        else if (p.pairs <= kMidGateUp) gate_up_one<GateUpMid<H>>(e, p, xh, h, s);
        else gate_up_one<GateUp<H>>(e, p, xh, h, s);
    }
}

template<int F>
void down_nvfp4(const Experts& e, const TilePlan& p, const uint16_t* h, float* y, cudaStream_t s) {
    if (compact_sm()) {
        if constexpr (F == kFf) {
            if (p.pairs < kCompactDown) down_one<F, DownBulk<F>>(e, p, h, y, s);
            else down_one<F, DownWideCompact>(e, p, h, y, s);
        } else {
            if (p.pairs < kWideDown) down_one<F, DownBulk<F>>(e, p, h, y, s);
            else down_one<F, DownWide<F>>(e, p, h, y, s);
        }
    } else if constexpr (F == kFf) {
        if (p.pairs <= kSmallDown) down_one<F, DownBulk64>(e, p, h, y, s);
        else if (p.pairs <= kMidDown) down_one<F, DownBulk128>(e, p, h, y, s);
        else down_one<F, DownBulk64T16>(e, p, h, y, s);
    } else {
        if (p.pairs < kWideDown) down_one<F, DownChunk<F>>(e, p, h, y, s);
        else down_one<F, DownWide<F>>(e, p, h, y, s);
    }
}

}  // namespace

void gate_up_tile(const Experts& e, const TilePlan& p, const float* x, int rows, uint16_t* xh, uint16_t* h, void* stream) {
    if (p.pairs <= 0) return;
    check_shape(e, p, "moe gate_up_tile");
    const cudaStream_t s = (cudaStream_t) stream;
    if (e.type == xt::kMxfp8) {
        const int words = rows * kHidden / 2;
        launch_pdl(rows_bf16_kernel, dim3((unsigned) ((words + 255) / 256)), dim3(256), 0, s, x, words,
                   reinterpret_cast<uint32_t*>(xh));
        if (p.pairs < kMxNarrow) mx_gate_up_one<MxNarrow<kHidden>>(e, p, xh, h, s);
        else if (p.pairs < kMxMid) mx_gate_up_one<MxSmall<kHidden>>(e, p, xh, h, s);
        else if (p.pairs < kMxWide) mx_gate_up_one<MxMid<kHidden>>(e, p, xh, h, s);
        else mx_gate_up_one<MxWide<kHidden>>(e, p, xh, h, s);
        check("moe gate_up_tile");
        return;
    }
    if (e.hidden == kOrnWidth) gate_up_nvfp4<kOrnWidth>(e, p, x, rows, xh, h, s);
    else gate_up_nvfp4<kHidden>(e, p, x, rows, xh, h, s);
    check("moe gate_up_tile");
}

void down_tile(const Experts& e, const TilePlan& p, const uint16_t* h, float* y, void* stream) {
    if (p.pairs <= 0) return;
    check_shape(e, p, "moe down_tile");
    const cudaStream_t s = (cudaStream_t) stream;
    if (e.type == xt::kMxfp8) {
        if (e.ff == 256) {
            if (p.pairs < kMxNarrow) mx_down_one<256, MxNarrow<256>>(e, p, h, y, s);
            else if (p.pairs < kMxMid) mx_down_one<256, MxSmall<256>>(e, p, h, y, s);
            else if (p.pairs < kMxWide) mx_down_one<256, MxMid<256>>(e, p, h, y, s);
            else mx_down_one<256, MxWide<256>>(e, p, h, y, s);
        } else {
            if (p.pairs < kMxNarrow) mx_down_one<kFf, MxNarrow<kFf>>(e, p, h, y, s);
            else if (p.pairs < kMxMid) mx_down_one<kFf, MxSmall<kFf>>(e, p, h, y, s);
            else if (p.pairs < kMxWide) mx_down_one<kFf, MxMid<kFf>>(e, p, h, y, s);
            else mx_down_one<kFf, MxWide<kFf>>(e, p, h, y, s);
        }
        check("moe down_tile");
        return;
    }
    if (e.ff == 256) {
        if (p.pairs < kWideDown) down_one<256, Down256>(e, p, h, y, s);
        else down_one<256, DownWide256>(e, p, h, y, s);
    } else if (e.ff == kOrnFf) {
        down_nvfp4<kOrnFf>(e, p, h, y, s);
    } else {
        down_nvfp4<kFf>(e, p, h, y, s);
    }
    check("moe down_tile");
}

// ---- the peer tier's launches: any layout tile_layout_ok accepts, the cp.async kernels of expert_tile.cuh ----------------
namespace {

// the widths the launches are built for: {hidden, expert width}
constexpr int kInkWidth = 2304, kInkFf = 1152;

// The tile shapes by the call's pairs: the fewest take shallow 8-entry tiles, a few more deeper pipelines (NVFP4 gate/up) or
// wider items (MXFP8), more 16-entry tiles, a wide batch 32-entry tiles. Every shape gives an entry the same bits.
constexpr int kLNarrow = 24, kLSmall = 128, kLWide = 1024;
template<int TY, int K> using LNarrow = xt::Cfg<TY, K, 8, 64, 3>;
template<int TY, int K> using LSmall = xt::Cfg<TY, K, 8, TY == xt::kNvfp4 ? 64 : 128, 3>;
template<int TY, int K> using LSmallGu = xt::Cfg<TY, K, 8, TY == xt::kNvfp4 ? 64 : 128, TY == xt::kNvfp4 ? 8 : 3>;
template<int TY, int K> using LMid = xt::Cfg<TY, K, 16, 128, 2>;
template<int TY, int K> using LWide = xt::Cfg<TY, K, 32, TY == xt::kNvfp4 ? 128 : 64, 2>;

template<int TY, int KH, int KF, class C>
void layout_gate_up_one(const NativeExpertLayout& L, int n_expert, const TilePlan& p, const uint16_t* xh, uint16_t* h,
                        cudaStream_t s) {
    const int items = xt::max_tiles(p.pairs, n_expert, C::TT) * (2 * KF / C::ROWS);
    launch_tile(xt::gate_up_kernel<TY, KH, C, true>, xt::gate_up_kernel<TY, KH, C, false>, dim3((unsigned) items),
                dim3(C::NT), (size_t) C::SMEM, s, plan_of(p), L, xh, h);
}

template<int TY, int KH, int KF, class C>
void layout_down_one(const NativeExpertLayout& L, int n_expert, const TilePlan& p, const uint16_t* h, float* y, cudaStream_t s) {
    const int items = xt::max_tiles(p.pairs, n_expert, C::TT) * (KH / C::ROWS);
    launch_tile(xt::down_kernel<TY, KF, C, NoFinish, true>, xt::down_kernel<TY, KF, C, NoFinish, false>,
                dim3((unsigned) items), dim3(C::NT), (size_t) C::SMEM, s, plan_of(p), L, h, y, NoFinish{}, false);
}

template<int TY, int KH, int KF>
void layout_gate_up_by_pairs(const NativeExpertLayout& L, int n_expert, const TilePlan& p, const uint16_t* xh, uint16_t* h,
                             cudaStream_t s) {
    if (p.pairs < kLNarrow) layout_gate_up_one<TY, KH, KF, LNarrow<TY, KH>>(L, n_expert, p, xh, h, s);
    else if (p.pairs < kLSmall) layout_gate_up_one<TY, KH, KF, LSmallGu<TY, KH>>(L, n_expert, p, xh, h, s);
    else if (p.pairs < kLWide) layout_gate_up_one<TY, KH, KF, LMid<TY, KH>>(L, n_expert, p, xh, h, s);
    else layout_gate_up_one<TY, KH, KF, LWide<TY, KH>>(L, n_expert, p, xh, h, s);
}

template<int TY, int KH, int KF>
void layout_down_by_pairs(const NativeExpertLayout& L, int n_expert, const TilePlan& p, const uint16_t* h, float* y,
                          cudaStream_t s) {
    if (p.pairs < kLNarrow) {   // the NVFP4 down's small shape is the narrow one
        if (TY == xt::kNvfp4) layout_down_one<TY, KH, KF, LSmall<TY, KF>>(L, n_expert, p, h, y, s);
        else layout_down_one<TY, KH, KF, LNarrow<TY, KF>>(L, n_expert, p, h, y, s);
    } else if (p.pairs < kLSmall) {
        layout_down_one<TY, KH, KF, LSmall<TY, KF>>(L, n_expert, p, h, y, s);
    } else if (p.pairs < kLWide) {
        layout_down_one<TY, KH, KF, LMid<TY, KF>>(L, n_expert, p, h, y, s);
    } else {
        layout_down_one<TY, KH, KF, LWide<TY, KF>>(L, n_expert, p, h, y, s);
    }
}

// rows_kernel / rows_bf16_kernel whose blocks past `rblocks` copy `n_words` words from src to dst instead
template<bool BF>
__global__ void rows_xh_copy_kernel(const float* __restrict__ x, int words, unsigned rblocks, const uint32_t* __restrict__ src,
                                    uint32_t* __restrict__ dst, int n_words, uint32_t* __restrict__ xh) {
    if (blockIdx.x >= rblocks) {
        const int w = (int) (blockIdx.x - rblocks) * blockDim.x + threadIdx.x;
        if (w < n_words) dst[w] = src[w];
        return;
    }
    const int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= words) return;
    const int g = i >> 3, j = i & 7;
    uint32_t v;
    if constexpr (BF) {
        const __nv_bfloat162 h = __floats2bfloat162_rn(x[(size_t) g * 16 + j], x[(size_t) g * 16 + j + 8]);
        v = *reinterpret_cast<const uint32_t*>(&h);
    } else {
        const __half2 h = __floats2half2_rn(x[(size_t) g * 16 + j], x[(size_t) g * 16 + j + 8]);
        v = *reinterpret_cast<const uint32_t*>(&h);
    }
    xh[i] = v;
}

bool layout_dims_ok(const NativeExpertLayout& L) {
    return (L.n_embd == kHidden && L.n_ff == kFf) || (L.n_embd == kInkWidth && L.n_ff == kInkFf);
}

}  // namespace

bool tile_layout_ok(const NativeExpertLayout& L) {
    if ((L.gu_type != xt::kNvfp4 && L.gu_type != xt::kMxfp8) || L.up_type != L.gu_type || L.d_type != L.gu_type) return false;
    if (!layout_dims_ok(L) || L.gelu) return false;
    const bool mx = L.gu_type == xt::kMxfp8;
    const size_t gu = mx ? (size_t) L.n_embd / 128 * 132 : (size_t) L.n_embd / 64 * 36;
    const size_t d = mx ? (size_t) L.n_ff / 128 * 132 : (size_t) L.n_ff / 64 * 36;
    return L.gu_row == gu && L.up_row == gu && L.d_row == d && L.up_off == (size_t) L.n_ff * gu && L.down_off == 2 * L.up_off;
}

size_t tile_row_bytes(int64_t n_embd) { return (size_t) n_embd * 2; }

void rows_xh(const NativeExpertLayout& L, const float* x, int rows, uint16_t* xh, const void* src, void* dst, int n_words,
             void* stream) {
    const int words = rows * (int) L.n_embd / 2;
    const unsigned rblocks = (unsigned) ((words + 255) / 256), cblocks = (unsigned) ((n_words + 255) / 256);
    if (rblocks + cblocks == 0) return;
    const cudaStream_t s = (cudaStream_t) stream;
    if (L.gu_type == xt::kMxfp8)
        rows_xh_copy_kernel<true><<<rblocks + cblocks, 256, 0, s>>>(x, words, rblocks, (const uint32_t*) src, (uint32_t*) dst,
                                                                    n_words, reinterpret_cast<uint32_t*>(xh));
    else
        rows_xh_copy_kernel<false><<<rblocks + cblocks, 256, 0, s>>>(x, words, rblocks, (const uint32_t*) src, (uint32_t*) dst,
                                                                     n_words, reinterpret_cast<uint32_t*>(xh));
    check("moe rows_xh");
}

void gate_up_layout(const NativeExpertLayout& L, int n_expert, const TilePlan& p, const uint16_t* xh, uint16_t* h, void* stream) {
    if (p.pairs <= 0) return;
    const cudaStream_t s = (cudaStream_t) stream;
    const bool mx = L.gu_type == xt::kMxfp8, ink = L.n_embd == kInkWidth;
    if (mx) {
        if (ink) layout_gate_up_by_pairs<xt::kMxfp8, kInkWidth, kInkFf>(L, n_expert, p, xh, h, s);
        else layout_gate_up_by_pairs<xt::kMxfp8, kHidden, kFf>(L, n_expert, p, xh, h, s);
    } else {
        if (ink) layout_gate_up_by_pairs<xt::kNvfp4, kInkWidth, kInkFf>(L, n_expert, p, xh, h, s);
        else layout_gate_up_by_pairs<xt::kNvfp4, kHidden, kFf>(L, n_expert, p, xh, h, s);
    }
    check("moe gate_up_layout");
}

void down_layout(const NativeExpertLayout& L, int n_expert, const TilePlan& p, const uint16_t* h, float* y, void* stream) {
    if (p.pairs <= 0) return;
    const cudaStream_t s = (cudaStream_t) stream;
    const bool mx = L.gu_type == xt::kMxfp8, ink = L.n_embd == kInkWidth;
    if (mx) {
        if (ink) layout_down_by_pairs<xt::kMxfp8, kInkWidth, kInkFf>(L, n_expert, p, h, y, s);
        else layout_down_by_pairs<xt::kMxfp8, kHidden, kFf>(L, n_expert, p, h, y, s);
    } else {
        if (ink) layout_down_by_pairs<xt::kNvfp4, kInkWidth, kInkFf>(L, n_expert, p, h, y, s);
        else layout_down_by_pairs<xt::kNvfp4, kHidden, kFf>(L, n_expert, p, h, y, s);
    }
    check("moe down_layout");
}

void warm_layout(const NativeExpertLayout& L, int n_expert, const TilePlan& p, uint16_t* xh, uint16_t* h, float* y, void* stream) {
    TilePlan w = p;
    for (const int pairs : {1, kLNarrow, kLSmall, kLWide}) {
        w.pairs = pairs;
        gate_up_layout(L, n_expert, w, xh, h, stream);
        down_layout(L, n_expert, w, h, y, stream);
    }
}

}  // namespace basalt::kernels::moe
