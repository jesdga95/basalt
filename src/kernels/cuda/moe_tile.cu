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

constexpr int kHidden = 2048, kFf = 512;   // the widths the kernels are built for (Qwen3.6-35B-A3B)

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
// entries over three (a wide window reads an expert's rows once) on the rows kernel's f16 rows. Down (its K is two stages): 64 rows by 8 entries, or 128 rows by 16 from
// kWideDown pairs, where most experts have more than 8 entries.
using GateUpSmall = xt::TmaCfg<kHidden, 4, 8, 4, true, 256, 4>;
using GateUp = xt::TmaCfg<kHidden, 8, 16, 3>;
constexpr int kWideGateUp = 256;
// From kWideGateUp to kMidGateUp pairs the stages carry 512 values of k (288-byte row pieces stream faster than 144-byte
// ones; 32 + 32 rows by 16 entries over two stages fit the shared memory), past it the wide shape.
using GateUpMid = xt::TmaCfg<kHidden, 4, 16, 2, false, 512>;
constexpr int kMidGateUp = 1024;
using Down = xt::TmaCfg<kFf, 4, 8, 2, false, 256, 4>;
using DownWide = xt::TmaCfg<kFf, 8, 16, 2>;
using Down256 = xt::TmaCfg<256, 4, 8, 2, false, 256, 4>;
using DownWide256 = xt::TmaCfg<256, 8, 16, 2>;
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

template<class C>
int gate_up_items(const Experts& e, const TilePlan& p) { return xt::max_tiles(p.pairs, e.n_expert, C::TT) * (2 * e.ff / C::ROWS); }

template<class C>
void gate_up_one(const Experts& e, const TilePlan& p, const void* xh, uint16_t* h, cudaStream_t s) {
    auto* kern = xt::gate_up_tma<kHidden, C>;
    launch_pdl(kern, dim3((unsigned) grid_of<C>((const void*) kern, gate_up_items<C>(e, p))), dim3(C::NT), (size_t) C::SMEM, s,
               plan_of(p), layout_of(e), xh, h);
}

void check_shape(const Experts& e, const TilePlan& p, const char* what) {
    if (e.hidden != kHidden || (e.ff != kFf && e.ff != 256) || e.n_expert > xt::kMaxGroups || p.pairs > kPlanMaxPairs) {
        basalt::log::error("basalt", "%s: hidden %d, width %d, %d experts, %d pairs (built for %d x %d/256, %d experts)", what, e.hidden,
                           e.ff, e.n_expert, p.pairs, kHidden, kFf, xt::kMaxGroups);
        std::abort();
    }
}

}  // namespace

void gate_up_tile(const Experts& e, const TilePlan& p, const float* x, int rows, uint16_t* xh, uint16_t* h, void* stream) {
    if (p.pairs <= 0) return;
    check_shape(e, p, "moe gate_up_tile");
    const cudaStream_t s = (cudaStream_t) stream;
    if (p.pairs < kWideGateUp) {
        gate_up_one<GateUpSmall>(e, p, x, h, s);
    } else {
        const int words = rows * kHidden / 2;
        launch_pdl(rows_kernel, dim3((unsigned) ((words + 255) / 256)), dim3(256), 0, s, x, words, reinterpret_cast<uint32_t*>(xh));
        if (p.pairs <= kMidGateUp) gate_up_one<GateUpMid>(e, p, xh, h, s);
        else gate_up_one<GateUp>(e, p, xh, h, s);
    }
    check("moe gate_up_tile");
}

namespace {
template<int K, class C>
void down_one(const Experts& e, const TilePlan& p, const uint16_t* h, float* y, cudaStream_t s) {
    auto* kern = xt::down_tma<K, C>;
    const int items = xt::max_tiles(p.pairs, e.n_expert, C::TT) * (kHidden / C::ROWS);
    launch_pdl(kern, dim3((unsigned) grid_of<C>((const void*) kern, items)), dim3(C::NT), (size_t) C::SMEM, s, plan_of(p),
               layout_of(e), h, y);
}
}  // namespace

void down_tile(const Experts& e, const TilePlan& p, const uint16_t* h, float* y, void* stream) {
    if (p.pairs <= 0) return;
    check_shape(e, p, "moe down_tile");
    if (e.ff == 256) {
        if (p.pairs < kWideDown) down_one<256, Down256>(e, p, h, y, (cudaStream_t) stream);
        else down_one<256, DownWide256>(e, p, h, y, (cudaStream_t) stream);
    } else {
        if (p.pairs < kWideDown) down_one<kFf, Down>(e, p, h, y, (cudaStream_t) stream);
        else down_one<kFf, DownWide>(e, p, h, y, (cudaStream_t) stream);
    }
    check("moe down_tile");
}

}  // namespace basalt::kernels::moe
