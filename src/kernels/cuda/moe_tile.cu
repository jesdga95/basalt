// src/kernels/cuda/moe_tile.cu - a decode window's routed experts on tensor cores (moe_ffn.hpp): expert_tile.cuh's
// products on the pipelined kernels of kernels/cuda/expert_tma.cuh over moe_plan's groups, the activations as f16 rows
// at xh_pos, FP32 accumulation. An entry's bits do not depend on the tile shape or the pairs beside it
// (expert_tile.cuh), so one shape serves every window.
#include "basalt/kernels/moe_ffn.hpp"

#include "basalt/kernels/expert_plan.hpp"
#include "basalt/kernels/expert_rows.hpp"
#include "basalt/kernels/pdl.hpp"
#include "basalt/log.hpp"
#include "kernels/cuda/expert_tma.cuh"

#include <cuda_fp16.h>
#include <cuda_runtime.h>

#include <cstdlib>

namespace basalt::kernels::moe {
namespace {

namespace xt = basalt::kernels::xt;

// the widths the kernels are built for: Qwen3.6-35B-A3B's 2048 x 512 and Ornith-1.5-122B's 3072 x 1024
bool built_for(int hidden, int ff) { return (hidden == 2048 && ff == 512) || (hidden == 3072 && ff == 1024); }

void check(const char* what) {
    const cudaError_t e = cudaGetLastError();
    if (e != cudaSuccess) {
        basalt::log::error("basalt", "%s: %s", what, cudaGetErrorString(e));
        std::abort();
    }
}

// a thread a pair of one 16-value group: values j and j + 8 as one f16 word at the group's word j
__global__ void rows_kernel(const float* __restrict__ x, int words, uint32_t* __restrict__ xh) {
    pdl_wait();
    pdl_launch_dependents();
    const int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= words) return;
    const int g = i >> 3, j = i & 7;
    const __half2 h = __floats2half2_rn(x[(size_t) g * 16 + j], x[(size_t) g * 16 + j + 8]);
    xh[i] = *reinterpret_cast<const uint32_t*>(&h);
}

// Gate/up: below kWideGateUp pairs 32 gate and 32 up rows an item by 8 entries over four stages (twice the items: a
// small window's few experts still fill a card of many SMs) on the FP32 rows themselves, from there 64 + 64 rows by 16
// entries over three (a wide window reads an expert's rows once) on the rows kernel's f16 rows. Down: 64 rows by 8 entries, or 128 rows by 16 from
// kWideDown pairs, where most experts have more than 8 entries.
template<int H> using GateUpSmall = xt::TmaCfg<H, 4, 8, 4, true, 256, 4>;
template<int H> using GateUp = xt::TmaCfg<H, 8, 16, 3>;
constexpr int kWideGateUp = 256;
// From kWideGateUp to kMidGateUp pairs the stages carry 512 values of k (288-byte row pieces stream faster than 144-byte
// ones; 32 + 32 rows by 16 entries over two stages fit the shared memory), past it the wide shape.
template<int H> using GateUpMid = xt::TmaCfg<H, 4, 16, 2, false, 512>;
constexpr int kMidGateUp = 1024;
template<int F> using Down = xt::TmaCfg<F, 4, 8, 2, false, 256, 4>;
template<int F> using DownWide = xt::TmaCfg<F, 8, 16, 2>;
constexpr int kWideDown = 1024;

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
    L.gu_type = L.d_type = L.up_type = xt::kNvfp4;
    L.n_embd = e.hidden;
    L.n_ff = e.ff;
    L.gu_row = L.up_row = (size_t) e.hidden / 64 * 36;
    L.d_row = (size_t) e.ff / 64 * 36;
    L.up_off = (size_t) e.ff * L.gu_row;
    L.down_off = 2 * L.up_off;
    L.bytes = tail_offset(e.hidden, e.ff) + 16;   // expert_scale reads the FP32 tail at bytes - 16
    return L;
}

// the kernel's shared memory set and its persistent grid (resident blocks on every SM), once per device
template<class C>
int grid_of(const void* kern, int items) {
    static thread_local int set_dev = -1, resident = 0;
    int dev = 0;
    cudaGetDevice(&dev);
    if (set_dev != dev) {
        int sms = 0, per = 0;
        cudaFuncSetAttribute(kern, cudaFuncAttributeMaxDynamicSharedMemorySize, C::SMEM);
        cudaDeviceGetAttribute(&sms, cudaDevAttrMultiProcessorCount, dev);
        cudaOccupancyMaxActiveBlocksPerMultiprocessor(&per, kern, C::NT, C::SMEM);
        resident = sms * (per > 0 ? per : 1);
        set_dev = dev;
    }
    return items < resident ? items : resident;
}

template<class C, int F>
int gate_up_items(const Experts& e, const TilePlan& p) { return xt::max_tiles(p.pairs, e.n_expert, C::TT) * (2 * F / C::ROWS); }

template<class C, int H, int F>
void gate_up_one(const Experts& e, const TilePlan& p, const void* xh, uint16_t* h, cudaStream_t s) {
    auto* kern = xt::gate_up_tma<H, C>;
    launch_pdl(kern, dim3((unsigned) grid_of<C>((const void*) kern, gate_up_items<C, F>(e, p))), dim3(C::NT), (size_t) C::SMEM, s,
               plan_of(p), layout_of(e), xh, h);
}

void check_shape(const Experts& e, const TilePlan& p, const char* what) {
    if (!built_for(e.hidden, e.ff) || e.n_expert > xt::kMaxGroups || p.pairs > kPlanMaxPairs) {
        basalt::log::error("basalt", "%s: hidden %d, width %d, %d experts, %d pairs (built for 2048 x 512 and 3072 x 1024, %d experts)",
                           what, e.hidden, e.ff, e.n_expert, p.pairs, xt::kMaxGroups);
        std::abort();
    }
}

template<int H, int F>
void gate_up_at(const Experts& e, const TilePlan& p, const float* x, int rows, uint16_t* xh, uint16_t* h, cudaStream_t s) {
    if (p.pairs < kWideGateUp) {
        gate_up_one<GateUpSmall<H>, H, F>(e, p, x, h, s);
    } else {
        const int words = rows * H / 2;
        launch_pdl(rows_kernel, dim3((unsigned) ((words + 255) / 256)), dim3(256), 0, s, x, words, reinterpret_cast<uint32_t*>(xh));
        if (p.pairs <= kMidGateUp) gate_up_one<GateUpMid<H>, H, F>(e, p, xh, h, s);
        else gate_up_one<GateUp<H>, H, F>(e, p, xh, h, s);
    }
}

}  // namespace

void gate_up_tile(const Experts& e, const TilePlan& p, const float* x, int rows, uint16_t* xh, uint16_t* h, void* stream) {
    if (p.pairs <= 0) return;
    check_shape(e, p, "moe gate_up_tile");
    if (e.hidden == 2048) gate_up_at<2048, 512>(e, p, x, rows, xh, h, (cudaStream_t) stream);
    else gate_up_at<3072, 1024>(e, p, x, rows, xh, h, (cudaStream_t) stream);
    check("moe gate_up_tile");
}

namespace {
template<class C, int H, int F>
void down_one(const Experts& e, const TilePlan& p, const uint16_t* h, float* y, cudaStream_t s) {
    auto* kern = xt::down_tma<F, C>;
    const int items = xt::max_tiles(p.pairs, e.n_expert, C::TT) * (H / C::ROWS);
    launch_pdl(kern, dim3((unsigned) grid_of<C>((const void*) kern, items)), dim3(C::NT), (size_t) C::SMEM, s, plan_of(p),
               layout_of(e), h, y);
}
template<int H, int F>
void down_at(const Experts& e, const TilePlan& p, const uint16_t* h, float* y, cudaStream_t s) {
    if (p.pairs < kWideDown) down_one<Down<F>, H, F>(e, p, h, y, s);
    else down_one<DownWide<F>, H, F>(e, p, h, y, s);
}
}  // namespace

void down_tile(const Experts& e, const TilePlan& p, const uint16_t* h, float* y, void* stream) {
    if (p.pairs <= 0) return;
    check_shape(e, p, "moe down_tile");
    if (e.hidden == 2048) down_at<2048, 512>(e, p, h, y, (cudaStream_t) stream);
    else down_at<3072, 1024>(e, p, h, y, (cudaStream_t) stream);
    check("moe down_tile");
}

}  // namespace basalt::kernels::moe
