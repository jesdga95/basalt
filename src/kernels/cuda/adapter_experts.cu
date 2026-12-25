// src/kernels/cuda/adapter_experts.cu - the low-rank step of the routed experts' down products (basalt/kernels/adapter.hpp).
// A block takes one expert's rows; the router's weight is applied by the combine that follows, as to the base's rows.
#include "adapter.cuh"

#include "basalt/kernels/expert_rows.hpp"
#include "basalt/kernels/pdl.hpp"

#include <algorithm>
#include <stdexcept>

namespace basalt::kernels::adapter {
namespace {

constexpr int kSegmentRows = 8;

struct PairPos {   // the tiles' activation rows
    __device__ static int at(int i) { return xt::xh_pos(i); }
};

template <class Pos, class H>
__global__ void window_kernel(const Factors* slots, const RowMap map, const WindowExperts p, const H* h, int in, float* down, int out) {
    pdl_wait();
    const int i = (int) blockIdx.x, groups = *p.groups;
    if (groups <= 0 || groups > p.pairs || i < p.start[0] || i >= p.start[groups]) return;
    const int pair = p.dst[i];
    if (pair < 0 || pair >= p.pairs) return;
    const int e = p.ids[pair], ad = map.adapter[pair / p.used / map.div];
    if (e < 0 || e >= p.experts || ad < 0) return;
    const Factors f = slots[(int64_t) ad * map.stride];
    if (f.rank == 0) return;
    __shared__ float z[1][kMaxRank];
    __shared__ float part[kWarps][1][kRanks];
    with_type(f, [&](const auto* a, const auto* b) {
        shrink<1, Pos>(a + (int64_t) e * f.rank * in, f.rank, in, h + (int64_t) i * in, 0, 1u, z, part);
        expand<1>(b + (int64_t) e * f.rank * out, (const float*) nullptr, f.scale, f.rank, out, 0, out, down + (int64_t) pair * out, 0, 1u, z[0], 0);
    });
}

template <class H, class Y>
__global__ void chunk_kernel(const Factors f, const __grid_constant__ ChunkExperts p, const H* h, int in, Y* down, int out) {
    pdl_wait();
    constexpr int R = kSegmentRows;
    const int q = (int) blockIdx.y, e = p.expert[q];
    const int64_t first = p.bounds ? p.bounds[q] : 0, last = p.bounds ? p.bounds[q + 1] : p.rows;
    // a scale of 0 leaves no h to take it out of: the base's rows are the same
    const float folded = p.down_scale[q] ? *p.down_scale[q] : 1.0f;
    if (folded == 0.0f) return;
    __shared__ float z[R][kMaxRank];
    __shared__ float part[kWarps][R][kRanks];
    with_type(f, [&](const auto* a, const auto* b) {
        // the grid is as wide as the segments are long on average; a longer one goes round again
        for (int64_t row = first + (int64_t) blockIdx.x * R; row < last; row += (int64_t) gridDim.x * R) {
            const int n = last - row < R ? (int) (last - row) : R;
            const unsigned mask = (1u << n) - 1u;
            shrink<R, SamePos>(a + (int64_t) e * f.rank * in, f.rank, in, h + (row - p.h_start) * in, in, mask, z, part);
            expand<R>(b + (int64_t) e * f.rank * out, (const float*) nullptr, f.scale / folded, f.rank, out, 0, out, down + row * out, out, mask, z[0], kMaxRank);
            __syncthreads();
        }
    });
}

}  // namespace

void window_experts(const Factors* slots, const RowMap& map, const WindowExperts& plan, const void* h, Num h_num, bool paired,
                    int in, float* down, int out, void* stream) {
    if (plan.pairs < 1) return;
    const auto cs = (cudaStream_t) stream;
    const auto go = [&](auto tag, auto pos) {
        using H = decltype(tag);
        launch_pdl(window_kernel<decltype(pos), H>, dim3((unsigned) plan.pairs), kThreads, 0, cs, slots, map, plan, (const H*) h, in, down, out);
    };
    if (h_num == Num::F32 && !paired) go(float{}, SamePos{});
    else if (h_num == Num::F16 && paired) go(__half{}, PairPos{});
    else if (h_num == Num::BF16 && paired) go(__nv_bfloat16{}, PairPos{});
    else throw std::invalid_argument("adapter: unsupported expert rows");
    launched("adapter experts of a window");
}

void chunk_experts(const Factors& f, const ChunkExperts& plan, const void* h, Num h_num, int in, void* down, Num down_num, int out,
                   void* stream) {
    if (plan.n < 1 || plan.rows < 1 || f.rank == 0) return;
    if (plan.n > ChunkExperts::kMax || (!plan.bounds && plan.n != 1)) throw std::invalid_argument("adapter: a bad expert walk");
    const auto cs = (cudaStream_t) stream;
    const int64_t tiles = (plan.rows + (int64_t) plan.n * kSegmentRows - 1) / ((int64_t) plan.n * kSegmentRows);
    const dim3 grid((unsigned) std::min<int64_t>(tiles, 256), (unsigned) plan.n);
    const auto go = [&](auto h_tag, auto y_tag) {
        using H = decltype(h_tag);
        using Y = decltype(y_tag);
        launch_pdl(chunk_kernel<H, Y>, grid, kThreads, 0, cs, f, plan, (const H*) h, in, (Y*) down, out);
    };
    if (down_num == Num::BF16 && h_num == Num::BF16) go(__nv_bfloat16{}, __nv_bfloat16{});
    else if (down_num != Num::F32) throw std::invalid_argument("adapter: unsupported expert rows");
    else if (h_num == Num::F32) go(float{}, float{});
    else if (h_num == Num::F16) go(__half{}, float{});
    else go(__nv_bfloat16{}, float{});
    launched("adapter experts of a chunk");
}

}  // namespace basalt::kernels::adapter
