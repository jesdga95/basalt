// src/kernels/cuda/moe_tile.cu - the dense stack's routed experts of a decode window on tensor cores (moe_ffn.hpp): the
// tile kernels of kernels/cuda/expert_tile.cuh over moe_plan's groups, the activations as f16 rows at xh_pos, FP32
// accumulation. An entry's bits do not depend on the tile shape or the pairs beside it (expert_tile.cuh), so the shape
// follows the call's pairs.
#include "basalt/kernels/moe_ffn.hpp"

#include "basalt/kernels/expert_plan.hpp"
#include "basalt/kernels/expert_rows.hpp"
#include "basalt/kernels/pdl.hpp"
#include "basalt/log.hpp"
#include "kernels/cuda/expert_tile.cuh"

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

// the down's finish runs in combine (a fixed order over the slots), never in the down's blocks
struct NoFinish {
    int* tickets = nullptr;
    __device__ int seg(int) const { return 0; }
    __device__ int target(int) const { return 0; }
    __device__ void finish(int, int, int, int) const {}
};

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

// The tile shapes by the call's pairs: few (a single conversation's window, its experts mostly in L2) take 8-entry tiles
// of 64 rows and three stages; more stream their gate/up weights from memory and keep six stages in flight in 16-entry
// tiles. The down keeps the small shape. Every shape gives an entry the same bits.
constexpr int kSmallPairs = 128;
template<int K> using Small = xt::Cfg<xt::kNvfp4, K, 8, 64, 3>;
template<int K> using Deep = xt::Cfg<xt::kNvfp4, K, 16, 64, 6>;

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

template<class C, class Kern>
void prepare(Kern* kern) {
    static thread_local int set_dev = -1;
    int dev = 0;
    cudaGetDevice(&dev);
    if (set_dev != dev) {
        cudaFuncSetAttribute(kern, cudaFuncAttributeMaxDynamicSharedMemorySize, C::SMEM);
        set_dev = dev;
    }
}

template<class C, int H, int F>
void gate_up_one(const Experts& e, const TilePlan& p, const uint16_t* xh, uint16_t* h, cudaStream_t s) {
    auto* kern = xt::gate_up_kernel<xt::kNvfp4, H, C>;
    prepare<C>(kern);
    const int tiles = xt::max_tiles(p.pairs, e.n_expert, C::TT);
    launch_pdl(kern, dim3((unsigned) (tiles * (2 * F / C::ROWS))), dim3(C::NT), (size_t) C::SMEM, s, plan_of(p), layout_of(e), xh, h);
}

template<class C, int H, int F>
void down_one(const Experts& e, const TilePlan& p, const uint16_t* h, float* y, cudaStream_t s) {
    auto* kern = xt::down_kernel<xt::kNvfp4, F, C, NoFinish>;
    prepare<C>(kern);
    const int tiles = xt::max_tiles(p.pairs, e.n_expert, C::TT);
    launch_pdl(kern, dim3((unsigned) (tiles * (H / C::ROWS))), dim3(C::NT), (size_t) C::SMEM, s, plan_of(p), layout_of(e), h, y,
               NoFinish{}, false);
}

template<int H, int F>
void gate_up_at(const Experts& e, const TilePlan& p, const uint16_t* xh, uint16_t* h, cudaStream_t s) {
    if (p.pairs < kSmallPairs) gate_up_one<Small<H>, H, F>(e, p, xh, h, s);
    else gate_up_one<Deep<H>, H, F>(e, p, xh, h, s);
}

void check_shape(const Experts& e, const TilePlan& p, const char* what) {
    if (!built_for(e.hidden, e.ff) || e.n_expert > xt::kMaxGroups || p.pairs > kPlanMaxPairs) {
        basalt::log::error("basalt", "%s: hidden %d, width %d, %d experts, %d pairs (built for 2048 x 512 and 3072 x 1024, %d experts)",
                           what, e.hidden, e.ff, e.n_expert, p.pairs, xt::kMaxGroups);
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
    if (e.hidden == 2048) gate_up_at<2048, 512>(e, p, xh, h, (cudaStream_t) stream);
    else gate_up_at<3072, 1024>(e, p, xh, h, (cudaStream_t) stream);
    check("moe gate_up_tile");
}

void down_tile(const Experts& e, const TilePlan& p, const uint16_t* h, float* y, void* stream) {
    if (p.pairs <= 0) return;
    check_shape(e, p, "moe down_tile");
    if (e.hidden == 2048) down_one<Small<512>, 2048, 512>(e, p, h, y, (cudaStream_t) stream);
    else down_one<Small<1024>, 3072, 1024>(e, p, h, y, (cudaStream_t) stream);
    check("moe down_tile");
}

}  // namespace basalt::kernels::moe
