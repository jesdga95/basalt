// src/kernels/cuda/adapter.cu - see include/basalt/kernels/adapter.hpp.
#include "adapter.cuh"

#include "basalt/kernels/pdl.hpp"

#include <algorithm>
#include <stdexcept>
#include <string>

namespace basalt::kernels::adapter {

void launched(const char* what) {
    if (const cudaError_t e = cudaPeekAtLastError(); e != cudaSuccess)
        throw std::runtime_error(std::string(what) + ": " + cudaGetErrorString(e));
}

namespace {

constexpr int kTile = 1024;       // output columns to a block
constexpr int kBlockRows = 8;     // rows to a block of a window's wide output, which read the factors once
constexpr int kChunkRows = 16, kChunkTile = 2048;   // a prompt chunk's: the same, and its output columns to a block
constexpr int kWide = 32768;      // outputs from which a window's rows share blocks
constexpr int kOneLaunch = 8;     // ranks up to which a window's step is one launch, whose blocks each make the z they need
constexpr int kSlab = 4096;       // prompt rows whose z the scratch holds

struct Args {
    const void* x;
    int64_t x_ld;
    int in, n, rows, chunk;        // chunk: every row has the adapter of slots[0]
    RowMap map;
    Dest d[kMaxDests];
    int first[kMaxDests + 1];      // the first block column of each dest
    float* z;                      // [dest][row][z_ld]: written by z_kernel, read by y_kernel
    int z_ld;
};

/// `run(factors, mask)` for each adapter among the block's rows row .. row + n - 1 that has factors at dest `d`.
template <int R, class Run>
__device__ __forceinline__ void by_adapter(const Args& p, const Dest& d, int row, int n, const Run& run) {
    if constexpr (R == 1) {
        const int ad = p.chunk ? 0 : p.map.adapter[row / p.map.div];
        if (ad < 0) return;
        const Factors f = d.slots[(int64_t) ad * p.map.stride];
        if (f.rank != 0 || f.bias != nullptr) run(f, 1u);
    } else {
        for (unsigned left = (1u << n) - 1u; left != 0;) {
            int ad = 0;
            unsigned mask = left;
            if (!p.chunk) {
                ad = p.map.adapter[(row + __ffs(left) - 1) / p.map.div];
                for (int t = 0; t < n; ++t)
                    if (p.map.adapter[(row + t) / p.map.div] != ad) mask &= ~(1u << t);
            }
            left &= ~mask;
            if (ad < 0) continue;
            const Factors f = d.slots[(int64_t) ad * p.map.stride];
            if (f.rank != 0 || f.bias != nullptr) run(f, mask);
        }
    }
}

__device__ __forceinline__ int dest_of(const Args& p, int column) {
    int m = 0;
    while (column >= p.first[m + 1]) ++m;
    return m;
}

/// The whole step of one row in one launch: a block makes z for itself, so none waits for another.
template <class X, class Y>
__global__ void step_kernel(const __grid_constant__ Args p) {
    pdl_wait();
    const int row = (int) blockIdx.y, m = dest_of(p, (int) blockIdx.x);
    const Dest& d = p.d[m];
    const int tile = p.x == d.y ? d.out : kTile;   // on its own input a block reads all of x before it writes any y
    const int lo = ((int) blockIdx.x - p.first[m]) * tile, hi = d.out - lo < tile ? d.out : lo + tile;
    __shared__ float z[1][kMaxRank];
    __shared__ float part[kWarps][1][kRanks];
    by_adapter<1>(p, d, row, 1, [&](const Factors& f, unsigned mask) {
        with_type(f, [&](const auto* a, const auto* b) {
            if constexpr (std::is_same_v<X, int32_t>) {   // a one-hot x: A's column at the row's token
                for (int r = threadIdx.x; r < f.rank; r += kThreads)
                    z[0][r] = rd(a[(int64_t) r * p.in + ((const int32_t*) p.x)[row]]);
                __syncthreads();
            } else {
                shrink<1, SamePos>(a, f.rank, p.in, (const X*) p.x + row * p.x_ld, 0, mask, z, part);
                __syncthreads();
            }
            expand<1>(b, f.bias, f.scale, f.rank, d.out, lo, hi, (Y*) d.y + row * d.ld, 0, mask, z[0], 0);
        });
    });
}

/// z alone, 8 ranks to a block.
template <int R, class X>
__global__ void z_kernel(const __grid_constant__ Args p) {
    pdl_wait();
    const int row = (int) blockIdx.y * R, n = p.rows - row < R ? p.rows - row : R;
    const int groups = p.z_ld / kRanks, m = (int) blockIdx.x / groups, r0 = (int) blockIdx.x % groups * kRanks;
    float* z = p.z + ((int64_t) m * p.rows + row) * p.z_ld;
    __shared__ float part[kWarps][R][kRanks];
    by_adapter<R>(p, p.d[m], row, n, [&](const Factors& f, unsigned mask) {
        if (r0 >= f.rank) return;
        with_type(f, [&](const auto* a, const auto*) {
            shrink_pass<R, SamePos>(a, r0, f.rank, p.in, (const X*) p.x + row * p.x_ld, p.x_ld, mask, part,
                                    [&](int t, int r, float v) { if (mask >> t & 1) z[(int64_t) t * p.z_ld + r] = v; });
        });
        __syncthreads();
    });
}

/// The outputs, from z.
template <int R, int Tile, class Y>
__global__ void y_kernel(const __grid_constant__ Args p) {
    pdl_wait();
    const int row = (int) blockIdx.y * R, n = p.rows - row < R ? p.rows - row : R, m = dest_of(p, (int) blockIdx.x);
    const Dest& d = p.d[m];
    const int lo = ((int) blockIdx.x - p.first[m]) * Tile, hi = d.out - lo < Tile ? d.out : lo + Tile;
    const float* z = p.z + ((int64_t) m * p.rows + row) * p.z_ld;
    by_adapter<R>(p, d, row, n, [&](const Factors& f, unsigned mask) {
        with_type(f, [&](const auto*, const auto* b) {
            expand<R, Tile / kThreads>(b, f.bias, f.scale, f.rank, d.out, lo, hi, (Y*) d.y + row * d.ld, d.ld, mask, z, p.z_ld);
        });
    });
}

int padded(int rank) { return (rank + kRanks - 1) / kRanks * kRanks; }

template <class X>
void z_launch(const Args& p, bool shared, cudaStream_t s) {
    const int R = p.chunk ? kChunkRows : shared ? kBlockRows : 1;
    const dim3 grid((unsigned) (p.n * (p.z_ld / kRanks)), (unsigned) ((p.rows + R - 1) / R));
    if (p.chunk) launch_pdl(z_kernel<kChunkRows, X>, grid, kThreads, 0, s, p);
    else if (shared) launch_pdl(z_kernel<kBlockRows, X>, grid, kThreads, 0, s, p);
    else launch_pdl(z_kernel<1, X>, grid, kThreads, 0, s, p);
}

template <class Y>
void y_launch(const Args& p, bool shared, cudaStream_t s) {
    const int R = p.chunk ? kChunkRows : shared ? kBlockRows : 1;
    const dim3 grid((unsigned) p.first[p.n], (unsigned) ((p.rows + R - 1) / R));
    if (p.chunk) launch_pdl(y_kernel<kChunkRows, kChunkTile, Y>, grid, kThreads, 0, s, p);
    else if (shared) launch_pdl(y_kernel<kBlockRows, kTile, Y>, grid, kThreads, 0, s, p);
    else launch_pdl(y_kernel<1, kTile, Y>, grid, kThreads, 0, s, p);
}

template <class X>
void step_launch(const Args& p, Num y_num, cudaStream_t s) {
    const dim3 grid((unsigned) p.first[p.n], (unsigned) p.rows);
    if (y_num == Num::F32) launch_pdl(step_kernel<X, float>, grid, kThreads, 0, s, p);
    else if constexpr (std::is_same_v<X, int32_t>) throw std::invalid_argument("adapter: an embedding's rows are FP32");
    else launch_pdl(step_kernel<X, __nv_bfloat16>, grid, kThreads, 0, s, p);
}

/// `run` with a value of the rows' type.
template <class Run>
void typed(Num t, const Run& run) {
    if (t == Num::F32) run(float{});
    else if (t == Num::F16) run(__half{});
    else run(__nv_bfloat16{});
}

/// Launches rows 0 .. p.rows - 1 (at most 65535, a grid's height). The step takes one launch or two; its bits are the same.
void step(Args& p, Num x_num, Num y_num, const Scratch& scratch, void* stream) {
    const auto s = (cudaStream_t) stream;
    const bool in_place = p.d[0].y == p.x;
    if (p.n < 1 || p.n > kMaxDests || y_num == Num::F16) throw std::invalid_argument("adapter: unsupported launch");
    if (in_place && p.n != 1) throw std::invalid_argument("adapter: a step on its own input stands alone");
    bool wide = false;
    for (int i = 0; i < p.n; ++i) wide |= p.d[i].out >= kWide;
    const bool one = !p.chunk && !wide && scratch.max_rank <= kOneLaunch;
    const auto lay = [&](int tile) {
        for (int i = 0; i < p.n; ++i) p.first[i + 1] = p.first[i] + (p.d[i].out + tile - 1) / tile;
    };
    if (one) {
        lay(in_place ? p.d[0].out : kTile);
        typed(x_num, [&](auto x) { step_launch<decltype(x)>(p, y_num, s); });
    } else {
        lay(p.chunk ? kChunkTile : kTile);
        p.z = scratch.z;
        p.z_ld = padded(scratch.max_rank);
        const bool shared = p.chunk || (wide && p.rows > 1);
        if (p.z_ld > 0) typed(x_num, [&](auto x) { z_launch<decltype(x)>(p, shared, s); });
        if (y_num == Num::F32) y_launch<float>(p, shared, s);
        else y_launch<__nv_bfloat16>(p, shared, s);
    }
    launched("adapter step");
}

int64_t size_of(Num t) { return t == Num::F32 ? 4 : 2; }

Args args(const void* x, int64_t x_ld, int in, const Dest* dests, int n, int rows, const RowMap* map) {
    Args p{};
    p.x = x;
    p.x_ld = x_ld;
    p.in = in;
    p.n = n;
    p.rows = rows;
    p.chunk = map == nullptr;
    if (map) p.map = *map;
    for (int i = 0; i < std::min(n, kMaxDests); ++i) p.d[i] = dests[i];
    return p;
}

}  // namespace

size_t scratch_floats(int n, int64_t rows, int max_rank) {
    return (size_t) n * (size_t) std::min<int64_t>(rows, kSlab) * (size_t) padded(max_rank);
}

void window(const void* x, Num x_num, int64_t x_ld, int in, const Dest* dests, int n, Num y_num, int rows, const RowMap& map,
            const Scratch& scratch, void* stream) {
    if (rows > kSlab) throw std::invalid_argument("adapter: a window of that many rows");
    if (rows < 1) return;
    Args p = args(x, x_ld, in, dests, n, rows, &map);
    step(p, x_num, y_num, scratch, stream);
}

void chunk(const void* x, Num x_num, int64_t x_ld, int in, const Dest* dests, int n, Num y_num, int64_t rows, const Scratch& scratch,
           void* stream) {
    for (int64_t r = 0; r < rows; r += kSlab) {
        Args p = args((const char*) x + r * x_ld * size_of(x_num), x_ld, in, dests, n, (int) std::min<int64_t>(rows - r, kSlab), nullptr);
        for (int i = 0; i < n && i < kMaxDests; ++i) p.d[i].y = (char*) p.d[i].y + r * p.d[i].ld * size_of(y_num);
        step(p, x_num, y_num, scratch, stream);
    }
}

void embed_window(const int32_t* ids, int in, const Dest& dest, int rows, const RowMap& map, void* stream) {
    if (rows < 1) return;
    if (rows > kSlab) throw std::invalid_argument("adapter: a window of that many rows");
    Args p = args(ids, 0, in, &dest, 1, rows, &map);
    p.first[1] = (dest.out + kTile - 1) / kTile;
    step_launch<int32_t>(p, Num::F32, (cudaStream_t) stream);
    launched("adapter embedding");
}

void embed_chunk(const int32_t* ids, int in, const Dest& dest, int64_t rows, void* stream) {
    for (int64_t r = 0; r < rows; r += kSlab) {
        Args p = args(ids + r, 0, in, &dest, 1, (int) std::min<int64_t>(rows - r, kSlab), nullptr);
        p.d[0].y = (float*) dest.y + r * dest.ld;
        p.first[1] = (dest.out + kTile - 1) / kTile;
        step_launch<int32_t>(p, Num::F32, (cudaStream_t) stream);
        launched("adapter embedding");
    }
}

}  // namespace basalt::kernels::adapter
