// src/kernels/cuda/adapter_experts.cu - the low-rank step of the routed experts' down products (basalt/kernels/adapter.hpp).
// A block takes one expert's rows; the router's weight is applied by the combine that follows, as to the base's rows.
#include "adapter.cuh"

#include "basalt/kernels/expert_rows.hpp"
#include "basalt/kernels/pdl.hpp"
#include "basalt/throw.hpp"

#include <algorithm>

namespace basalt::kernels::adapter {
namespace {

constexpr int kSegmentRows = 8;
constexpr int kChunkPairRanks = 4;

struct PairPos {   // the tiles' activation rows (full 16-element groups)
    __device__ static int at(int i) { return xt::xh_pos(i); }
};

template <class Pos, class H, int Capacity>
__device__ __forceinline__ void window_expert_stage(int i, int tid, const Factors* slots, const RowMap& map,
                                                    const WindowExperts& p, const H* h, int in, float* down, int out) {
    const int groups = *p.groups;
    if (groups <= 0 || groups > p.pairs || i < p.start[0] || i >= p.start[groups]) return;
    const int pair = p.dst[i];
    if (pair < 0 || pair >= p.pairs) return;
    const int e = p.ids[pair], ad = map.adapter[pair / p.used / map.div];
    if (e < 0 || e >= p.experts || ad < 0) return;
    const Factors f = slots[(int64_t) ad * map.stride];
    if (f.rank == 0) return;
    __shared__ float z[Capacity];
    __shared__ float part[4][2 * 4];
    Factors fe = f;
    const size_t esz = f.type == Num::F32 ? 4u : 2u;
    fe.a = (const char*) f.a + (size_t) e * (size_t) f.rank * (size_t) in * esz;
    fe.b = (const char*) f.b + (size_t) e * (size_t) f.rank * (size_t) out * esz;
    fe.bias = nullptr;
    shrink_row_4pair<Pos>(tid >> 5, tid & 31, fe, in, h + (int64_t) i * in, z, part);
    expand_vec4_direct<1, true, kThreads>(tid, fe, out, 0, out, down + (int64_t) pair * out, 0, 1u, z, 0);
}

template <class H, class Y, int Stride>
__device__ __forceinline__ void chunk_expert_stage(int bx, int gdx, int q, int tid, const Factors& f, const ChunkExperts& p,
                                                   const H* h, int in, Y* down, int out) {
    constexpr int R = kSegmentRows;
    const int e = p.expert[q];
    const int64_t first = p.bounds ? p.bounds[q] : 0, last = p.bounds ? p.bounds[q + 1] : p.rows;
    // a scale of 0 leaves no h to take it out of: the base's rows are the same
    const float folded = p.down_scale[q] ? *p.down_scale[q] : 1.0f;
    if (folded == 0.0f) return;
    __shared__ float z[R * Stride];
    __shared__ float part[4][2 * kChunkPairRanks * 4];
    Factors fe = f;
    const size_t esz = f.type == Num::F32 ? 4u : 2u;
    fe.a = (const char*) f.a + (size_t) e * (size_t) f.rank * (size_t) in * esz;
    fe.b = (const char*) f.b + (size_t) e * (size_t) f.rank * (size_t) out * esz;
    fe.bias = nullptr;
    fe.scale = f.scale / folded;
    const int warp = tid >> 5;
    const int lane = tid & 31;
    const int pair_id = warp >> 1;   // 0..3 -> each pair handles 2 consecutive rows of the 8-row segment
    const int kw = warp & 1;         // 0 or 1
    // the grid is as wide as the segments are long on average; a longer one goes round again
    for (int64_t row = first + (int64_t) bx * R; row < last; row += (int64_t) gdx * R) {
        const int n = last - row < R ? (int) (last - row) : R;
        const unsigned mask = ~0u >> (32 - n);
        const int row_base = pair_id * 2;
        const int pair_n = row_base < n ? (n - row_base < 2 ? n - row_base : 2) : 0;
        const bool active_pair = pair_n > 0;
        const unsigned pair_mask = active_pair ? (~0u >> (32 - pair_n)) : 0u;
        const H* hr = active_pair ? h + (row - p.h_start + row_base) * in : nullptr;
        if (fe.rank <= 2) {
            float wval[2][2];
            shrink_pair_work<2, 2, SamePos>(active_pair, fe, 0, in, hr, in, pair_mask, kw, lane, part[pair_id], wval);
            __syncthreads();
            shrink_pair_finish<2, 2>(active_pair, 0, fe.rank, kw, lane, part[pair_id], wval,
                                     [&](int t, int rr, float v) {
                                         if (pair_mask >> t & 1) z[(row_base + t) * Stride + rr] = v;
                                     });
            __syncthreads();
        } else {
            for (int r0 = 0; r0 < fe.rank; r0 += kChunkPairRanks) {
                float wval[kChunkPairRanks][2];
                shrink_pair_work<2, kChunkPairRanks, SamePos>(active_pair, fe, r0, in, hr, in, pair_mask, kw, lane,
                                                              part[pair_id], wval);
                __syncthreads();
                shrink_pair_finish<2, kChunkPairRanks>(active_pair, r0, fe.rank, kw, lane, part[pair_id], wval,
                                                       [&](int t, int rr, float v) {
                                                           if (pair_mask >> t & 1) z[(row_base + t) * Stride + rr] = v;
                                                       });
                __syncthreads();
            }
        }
        if (n == R) expand_vec4_direct<R, true, kThreads>(tid, fe, out, 0, out, down + row * out, out, mask, z, Stride);
        else expand_vec4_direct<R, false, kThreads>(tid, fe, out, 0, out, down + row * out, out, mask, z, Stride);
        __syncthreads();
    }
}

template <class Pos, class H, int Capacity>
__global__ void window_kernel(const Factors* slots, const RowMap map, const WindowExperts p, const H* h, int in, float* down, int out) {
    pdl_wait();
    window_expert_stage<Pos, H, Capacity>((int) blockIdx.x, (int) threadIdx.x, slots, map, p, h, in, down, out);
}

template <class H, class Y, int Stride>
__global__ void chunk_kernel(const Factors f, const __grid_constant__ ChunkExperts p, const H* h, int in, Y* down, int out) {
    pdl_wait();
    chunk_expert_stage<H, Y, Stride>((int) blockIdx.x, (int) gridDim.x, (int) blockIdx.y, (int) threadIdx.x, f, p, h, in, down, out);
}

}  // namespace

void window_experts(const Factors* slots, const RowMap& map, const WindowExperts& plan, const void* h, Num h_num, bool paired,
                    int in, float* down, int out, void* stream, int max_rank) {
    if (plan.pairs < 1) return;
    const auto cs = (cudaStream_t) stream;
    const auto go = [&](auto tag, auto pos) {
        using H = decltype(tag);
        const dim3 grid((unsigned) plan.pairs);
        if (max_rank <= 256)
            launch_pdl(window_kernel<decltype(pos), H, 256>, grid, kThreads, 0, cs, slots, map, plan, (const H*) h, in, down, out);
        else
            launch_pdl(window_kernel<decltype(pos), H, kMaxRank>, grid, kThreads, 0, cs, slots, map, plan, (const H*) h, in, down, out);
    };
    if (h_num == Num::F32 && !paired) go(float{}, SamePos{});
    else if (h_num == Num::F16 && paired) go(__half{}, PairPos{});
    else if (h_num == Num::BF16 && paired) go(__nv_bfloat16{}, PairPos{});
    else basalt::throw_invalid("adapter: unsupported expert rows");
    launched("adapter experts of a window");
}

void chunk_experts(const Factors& f, const ChunkExperts& plan, const void* h, Num h_num, int in, void* down, Num down_num, int out,
                   void* stream) {
    if (plan.n < 1 || plan.rows < 1 || f.rank == 0) return;
    if (plan.n > ChunkExperts::kMax || (!plan.bounds && plan.n != 1)) basalt::throw_invalid("adapter: a bad expert walk");
    const auto cs = (cudaStream_t) stream;
    const int64_t tiles = (plan.rows + (int64_t) plan.n * kSegmentRows - 1) / ((int64_t) plan.n * kSegmentRows);
    const dim3 grid((unsigned) std::min<int64_t>(tiles, 256), (unsigned) plan.n);
    const auto go = [&](auto h_tag, auto y_tag) {
        using H = decltype(h_tag);
        using Y = decltype(y_tag);
        // Only larger factors need the extra shared storage for eight rows.
        constexpr int compact = 256;
        if (f.rank <= compact)
            launch_pdl(chunk_kernel<H, Y, compact>, grid, kThreads, 0, cs, f, plan, (const H*) h, in, (Y*) down, out);
        else
            launch_pdl(chunk_kernel<H, Y, kMaxRank>, grid, kThreads, 0, cs, f, plan, (const H*) h, in, (Y*) down, out);
    };
    if (down_num == Num::BF16 && h_num == Num::BF16) go(__nv_bfloat16{}, __nv_bfloat16{});
    else if (down_num != Num::F32) basalt::throw_invalid("adapter: unsupported expert rows");
    else if (h_num == Num::F32) go(float{}, float{});
    else if (h_num == Num::F16) go(__half{}, float{});
    else go(__nv_bfloat16{}, float{});
    launched("adapter experts of a chunk");
}

}  // namespace basalt::kernels::adapter
