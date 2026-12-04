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

// Gate/up: 64 gate and 64 up rows an item over three stages; down: 64 rows over two (its K is two stages). Tiles of 16
// entries for gate/up (a wide window reads an expert's rows once), 8 for the down.
using GateUp = xt::TmaCfg<kHidden, 8, 16, 3>;
using Down = xt::TmaCfg<kFf, 4, 8, 2>;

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

void check_shape(const Experts& e, const TilePlan& p, const char* what) {
    if (e.hidden != kHidden || e.ff != kFf || e.n_expert > xt::kMaxGroups || p.pairs > kPlanMaxPairs) {
        basalt::log::error("basalt", "%s: hidden %d, width %d, %d experts, %d pairs (built for %d x %d, %d experts)", what, e.hidden,
                           e.ff, e.n_expert, p.pairs, kHidden, kFf, xt::kMaxGroups);
        std::abort();
    }
}

}  // namespace

void expert_rows(const float* x, int rows, int cols, uint16_t* xh, void* stream) {
    if (rows <= 0) return;
    const int words = rows * cols / 2;
    launch_pdl(rows_kernel, dim3((unsigned) ((words + 255) / 256)), dim3(256), 0, (cudaStream_t) stream, x, words,
               reinterpret_cast<uint32_t*>(xh));
    check("moe expert_rows");
}

void gate_up_tile(const Experts& e, const TilePlan& p, const uint16_t* xh, uint16_t* h, void* stream) {
    if (p.pairs <= 0) return;
    check_shape(e, p, "moe gate_up_tile");
    auto* kern = xt::gate_up_tma<kHidden, GateUp>;
    const int items = xt::max_tiles(p.pairs, e.n_expert, GateUp::TT) * (2 * kFf / GateUp::ROWS);
    launch_pdl(kern, dim3((unsigned) grid_of<GateUp>((const void*) kern, items)), dim3(GateUp::NT), (size_t) GateUp::SMEM,
               (cudaStream_t) stream, plan_of(p), layout_of(e), xh, h);
    check("moe gate_up_tile");
}

void down_tile(const Experts& e, const TilePlan& p, const uint16_t* h, float* y, void* stream) {
    if (p.pairs <= 0) return;
    check_shape(e, p, "moe down_tile");
    auto* kern = xt::down_tma<kFf, Down>;
    const int items = xt::max_tiles(p.pairs, e.n_expert, Down::TT) * (kHidden / Down::ROWS);
    launch_pdl(kern, dim3((unsigned) grid_of<Down>((const void*) kern, items)), dim3(Down::NT), (size_t) Down::SMEM,
               (cudaStream_t) stream, plan_of(p), layout_of(e), h, y);
    check("moe down_tile");
}

}  // namespace basalt::kernels::moe
