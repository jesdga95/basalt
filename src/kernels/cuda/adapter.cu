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

constexpr int kTile = 1024;          // output columns to a vectorized 256-thread block
constexpr int kDecodeTile = 32;      // output columns to a one-warp narrow decode y_kernel block
constexpr int kWideRow32Tile = 256;  // output columns to a 32-row single-pass wide-head block
constexpr int kChunkRows = 16;       // rows sharing factors in a high-rank prompt chunk y tile
constexpr int kWide = 32768;         // outputs from which wide-output tiling is used
constexpr int kOneLaunch = 8;        // ranks up to which a decode window stays one launch
constexpr int kSlab = 4096;          // prompt rows whose z the scratch holds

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
        for (unsigned left = ~0u >> (32 - n); left != 0;) {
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

template <class X, class Y>
__device__ __forceinline__ void step_stage(const Args& p, int bx, int row, int tid) {
    const int m = dest_of(p, bx);
    const Dest& d = p.d[m];
    const int tile = p.x == d.y ? d.out : kTile;   // on its own input a block reads all of x before it writes any y
    const int lo = (bx - p.first[m]) * tile, hi = d.out - lo < tile ? d.out : lo + tile;
    __shared__ float z[kMaxRank];
    __shared__ float part[4][2 * 4];
    by_adapter<1>(p, d, row, 1, [&](const Factors& f, unsigned) {
        if (f.rank > 0) {
            if constexpr (std::is_same_v<X, int32_t>) {   // a one-hot x: A's column at the row's token
                with_type(f, [&](const auto* a, const auto*) {
                    for (int r = tid; r < f.rank; r += kThreads)
                        z[r] = rd(a[(int64_t) r * p.in + ((const int32_t*) p.x)[row]]);
                });
                __syncthreads();
            } else {
                shrink_row_4pair<SamePos>(tid >> 5, tid & 31, f, p.in, (const X*) p.x + row * p.x_ld, z, part);
            }
        }
        expand_vec4_direct<1, true, kThreads>(tid, f, d.out, lo, hi, (Y*) d.y + row * d.ld, 0, 1u, z, 0);
    });
}

template <int R, int G, class X>
__device__ __forceinline__ void z_pair_stage(const Args& p, int bx, int by, int tid) {
    const int row = by * R, n = p.rows - row < R ? p.rows - row : R;
    const int groups = (p.z_ld + G - 1) / G, m = bx / groups, r0 = bx % groups * G;
    float* z = p.z + ((int64_t) m * p.rows + row) * p.z_ld;
    const int kw = tid >> 5, lane = tid & 31;
    __shared__ float part[R * G * 4];
    by_adapter<R>(p, p.d[m], row, n, [&](const Factors& f, unsigned mask) {
        if (r0 >= f.rank) return;
        float wval[G][R];
        shrink_pair_work<R, G, SamePos>(true, f, r0, p.in, (const X*) p.x + row * p.x_ld, p.x_ld, mask, kw, lane, part, wval);
        __syncthreads();
        shrink_pair_finish<R, G>(true, r0, f.rank, kw, lane, part, wval,
                                 [&](int t, int r, float v) { if (mask >> t & 1) z[(int64_t) t * p.z_ld + r] = v; });
        __syncthreads();
    });
}

template <int R, int G, class X>
__device__ __forceinline__ void z_256_stage(const Args& p, int bx, int by, int tid) {
    const int row = by * R, n = p.rows - row < R ? p.rows - row : R;
    const int groups = (p.z_ld + G - 1) / G, m = bx / groups, r0 = bx % groups * G;
    float* z = p.z + ((int64_t) m * p.rows + row) * p.z_ld;
    __shared__ float part[kWarps * R * G];
    by_adapter<R>(p, p.d[m], row, n, [&](const Factors& f, unsigned mask) {
        if (r0 >= f.rank) return;
        auto put = [&](int t, int r, float v) { if (mask >> t & 1) z[(int64_t) t * p.z_ld + r] = v; };
        if (R == 1 || mask == kFullMask<R>)
            shrink_256<R, G, true>(tid, f, r0, p.in, (const X*) p.x + row * p.x_ld, p.x_ld, mask, part, put);
        else
            shrink_256<R, G, false>(tid, f, r0, p.in, (const X*) p.x + row * p.x_ld, p.x_ld, mask, part, put);
        __syncthreads();
    });
}

template <class X>
__device__ __forceinline__ void z_chunk_smem_stage(const Args& p, int bx, int by, int tid) {
    constexpr int R = 8, G = 8;
    const int row = by * R, n = p.rows - row < R ? p.rows - row : R;
    const int groups = (p.z_ld + G - 1) / G, m = bx / groups, r0 = bx % groups * G;
    const Factors f = p.d[m].slots[0];
    if (f.rank == 0 || r0 >= f.rank) return;
    float* z = p.z + ((int64_t) m * p.rows + row) * p.z_ld;
    __shared__ __align__(16) float sX[R * kPairK];
    __shared__ __align__(16) float sA[G * kPairK];
    shrink_chunk_pair_8x8(tid, f, r0, p.in, (const X*) p.x + row * p.x_ld, p.x_ld, n, sX, sA,
                          [&](int t, int r, float v) { z[(int64_t) t * p.z_ld + r] = v; });
}

template <int R, int Tile, class Y>
__device__ __forceinline__ void y_vec4_stage(const Args& p, int bx, int by, int tid) {
    const int row = by * R, n = p.rows - row < R ? p.rows - row : R, m = dest_of(p, bx);
    const Dest& d = p.d[m];
    const int lo = (bx - p.first[m]) * Tile, hi = d.out - lo < Tile ? d.out : lo + Tile;
    const float* z = p.z + ((int64_t) m * p.rows + row) * p.z_ld;
    by_adapter<R>(p, d, row, n, [&](const Factors& f, unsigned mask) {
        if (R == 1 || mask == kFullMask<R>)
            expand_vec4_direct<R, true, kThreads>(tid, f, d.out, lo, hi, (Y*) d.y + row * d.ld, d.ld, mask, z, p.z_ld);
        else
            expand_vec4_direct<R, false, kThreads>(tid, f, d.out, lo, hi, (Y*) d.y + row * d.ld, d.ld, mask, z, p.z_ld);
    });
}

template <int R, class Y>
__device__ __forceinline__ void y_decode_stage(const Args& p, int bx, int by, int tid) {
    const int row = by * R, n = p.rows - row < R ? p.rows - row : R, m = dest_of(p, bx);
    const Dest& d = p.d[m];
    const int lo = (bx - p.first[m]) * kDecodeTile, hi = d.out - lo < kDecodeTile ? d.out : lo + kDecodeTile;
    const float* z = p.z + ((int64_t) m * p.rows + row) * p.z_ld;
    by_adapter<R>(p, d, row, n, [&](const Factors& f, unsigned mask) {
        if (R == 1 || mask == kFullMask<R>)
            expand_col1_direct<R, true, kDecodeTile>(tid, f, d.out, lo, hi, (Y*) d.y + row * d.ld, d.ld, mask, z, p.z_ld);
        else
            expand_col1_direct<R, false, kDecodeTile>(tid, f, d.out, lo, hi, (Y*) d.y + row * d.ld, d.ld, mask, z, p.z_ld);
    });
}

template <class Y>
__device__ __forceinline__ void y_head32_stage(const Args& p, int bx, int by, int tid) {
    constexpr int R = 32;
    const int row = by * R, n = p.rows - row < R ? p.rows - row : R, m = dest_of(p, bx);
    const Dest& d = p.d[m];
    const int lo = (bx - p.first[m]) * kWideRow32Tile, hi = d.out - lo < kWideRow32Tile ? d.out : lo + kWideRow32Tile;
    const float* z = p.z + ((int64_t) m * p.rows + row) * p.z_ld;
    __shared__ __align__(16) float sz[kZTile][R];
    by_adapter<R>(p, d, row, n, [&](const Factors& f, unsigned mask) {
        if (mask == kFullMask<R>)
            expand_head_smem_col1<R, true, kWideRow32Tile>(tid, f, d.out, lo, hi, (Y*) d.y + row * d.ld, d.ld, mask, z, p.z_ld, sz);
        else
            expand_head_smem_col1<R, false, kWideRow32Tile>(tid, f, d.out, lo, hi, (Y*) d.y + row * d.ld, d.ld, mask, z, p.z_ld, sz);
    });
}

/// The whole step of one row in one launch: 4 warp-pairs compute ranks in parallel, then vectorized expand writes y.
template <class X, class Y>
__global__ void step_kernel(const __grid_constant__ Args p) {
    pdl_wait();
    step_stage<X, Y>(p, (int) blockIdx.x, (int) blockIdx.y, (int) threadIdx.x);
}

/// Two-warp (64-thread) single-row decode z kernel using exact 256-lane reduction order.
template <int R, int G, class X>
__global__ void __launch_bounds__(64, 6) z_pair_kernel(const __grid_constant__ Args p) {
    pdl_wait();
    z_pair_stage<R, G, X>(p, (int) blockIdx.x, (int) blockIdx.y, (int) threadIdx.x);
}

/// 256-thread multi-row shrink kernel using exact 256-lane reduction order.
template <int R, int G, class X>
__global__ void __launch_bounds__(kThreads, (R * G >= 64) ? 1 : 2) z_256_kernel(const __grid_constant__ Args p) {
    pdl_wait();
    z_256_stage<R, G, X>(p, (int) blockIdx.x, (int) blockIdx.y, (int) threadIdx.x);
}

/// Shared-memory tiled 8x8 prompt-chunk z kernel (4 warp-pairs = 256 threads, exact 256-lane reduction order).
template <class X>
__global__ void __launch_bounds__(kThreads, 2) z_chunk_smem_kernel(const __grid_constant__ Args p) {
    pdl_wait();
    z_chunk_smem_stage<X>(p, (int) blockIdx.x, (int) blockIdx.y, (int) threadIdx.x);
}

/// Vectorized 4-col/thread y_kernel using direct uniform z reads.
template <int R, int Tile, class Y>
__global__ void __launch_bounds__(kThreads, 2) y_vec4_kernel(const __grid_constant__ Args p) {
    pdl_wait();
    y_vec4_stage<R, Tile, Y>(p, (int) blockIdx.x, (int) blockIdx.y, (int) threadIdx.x);
}

/// One-warp direct-z C == 1 y_kernel for narrow decode.
template <int R, class Y>
__global__ void __launch_bounds__(kDecodeTile, 16) y_decode_kernel(const __grid_constant__ Args p) {
    pdl_wait();
    y_decode_stage<R, Y>(p, (int) blockIdx.x, (int) blockIdx.y, (int) threadIdx.x);
}

/// Single-pass 32-row wide-head y_kernel staging z in shared memory.
template <class Y>
__global__ void __launch_bounds__(kWideRow32Tile, 2) y_head32_kernel(const __grid_constant__ Args p) {
    pdl_wait();
    y_head32_stage<Y>(p, (int) blockIdx.x, (int) blockIdx.y, (int) threadIdx.x);
}

int padded(int rank) { return (rank + kRanks - 1) / kRanks * kRanks; }

template <class X>
void z_launch(const Args& p, int max_rank, cudaStream_t s) {
    const auto go256 = [&](auto r_tag, auto g_tag) {
        constexpr int RR = decltype(r_tag)::value, GG = decltype(g_tag)::value;
        const int groups = (p.z_ld + GG - 1) / GG;
        const dim3 grid((unsigned) (p.n * groups), (unsigned) ((p.rows + RR - 1) / RR));
        launch_pdl(z_256_kernel<RR, GG, X>, grid, kThreads, 0, s, p);
    };
    if (p.chunk) {
        if (max_rank >= 8 && p.in >= kPairK && (!std::is_same_v<X, float> || p.in < 4096)) {
            constexpr int R = 8, G = 8;
            const int groups = (p.z_ld + G - 1) / G;
            const dim3 grid((unsigned) (p.n * groups), (unsigned) ((p.rows + R - 1) / R));
            launch_pdl(z_chunk_smem_kernel<X>, grid, kThreads, 0, s, p);
            return;
        }
        if constexpr (std::is_same_v<X, float>) {
            if (max_rank >= 16) {
                go256(std::integral_constant<int, 8>{}, std::integral_constant<int, 16>{});
                return;
            }
        }
        if (max_rank >= 8) go256(std::integral_constant<int, 16>{}, std::integral_constant<int, 8>{});
        else go256(std::integral_constant<int, 16>{}, std::integral_constant<int, 4>{});
        return;
    }
    if (p.rows == 1) {
        const dim3 grid((unsigned) (p.n * p.z_ld), 1u);
        launch_pdl(z_pair_kernel<1, 1, X>, grid, 64, 0, s, p);
        return;
    }
    const int nr = p.n * p.z_ld;
    if (p.rows <= 8) {
        if (nr >= 192) go256(std::integral_constant<int, 4>{}, std::integral_constant<int, 4>{});
        else if (nr >= 64) go256(std::integral_constant<int, 4>{}, std::integral_constant<int, 2>{});
        else go256(std::integral_constant<int, 4>{}, std::integral_constant<int, 1>{});
    } else {
        const int work8 = nr * ((p.rows + 7) / 8);
        if (work8 >= 768) go256(std::integral_constant<int, 8>{}, std::integral_constant<int, 8>{});
        else if (nr >= 48) go256(std::integral_constant<int, 4>{}, std::integral_constant<int, 4>{});
        else if (nr >= 16) go256(std::integral_constant<int, 4>{}, std::integral_constant<int, 2>{});
        else go256(std::integral_constant<int, 4>{}, std::integral_constant<int, 1>{});
    }
}

template <class Y>
void y_launch(const Args& p, bool wide, int max_rank, int total_out, cudaStream_t s) {
    Args q = p;
    auto set_first = [&](int tile) {
        for (int i = 0; i < q.n; ++i) q.first[i + 1] = q.first[i] + (q.d[i].out + tile - 1) / tile;
    };
    if (q.chunk) {
        set_first(kTile);
        if (max_rank <= 8) {
            const dim3 grid((unsigned) q.first[q.n], (unsigned) ((q.rows + 7) / 8));
            launch_pdl(y_vec4_kernel<8, kTile, Y>, grid, kThreads, 0, s, q);
        } else {
            const dim3 grid((unsigned) q.first[q.n], (unsigned) ((q.rows + kChunkRows - 1) / kChunkRows));
            launch_pdl(y_vec4_kernel<kChunkRows, kTile, Y>, grid, kThreads, 0, s, q);
        }
    } else if (wide) {
        if (q.rows > 16 && max_rank >= 32) {
            set_first(kWideRow32Tile);
            const dim3 grid((unsigned) q.first[q.n], (unsigned) ((q.rows + 31) / 32));
            launch_pdl(y_head32_kernel<Y>, grid, kWideRow32Tile, 0, s, q);
        } else {
            set_first(kTile);
            const int R = q.rows == 1 ? 1 : (q.rows <= 4 ? 4 : (q.rows <= 12 || max_rank <= 64 ? 8 : kChunkRows));
            const dim3 grid((unsigned) q.first[q.n], (unsigned) ((q.rows + R - 1) / R));
            if (R == 1) launch_pdl(y_vec4_kernel<1, kTile, Y>, grid, kThreads, 0, s, q);
            else if (R == 4) launch_pdl(y_vec4_kernel<4, kTile, Y>, grid, kThreads, 0, s, q);
            else if (R == 8) launch_pdl(y_vec4_kernel<8, kTile, Y>, grid, kThreads, 0, s, q);
            else launch_pdl(y_vec4_kernel<kChunkRows, kTile, Y>, grid, kThreads, 0, s, q);
        }
    } else {
        set_first(kDecodeTile);
        const int R = q.rows == 1 ? 1 : (q.rows <= 8 || total_out <= 2048 ? 4 : 8);
        const dim3 grid((unsigned) q.first[q.n], (unsigned) ((q.rows + R - 1) / R));
        if (R == 1) launch_pdl(y_decode_kernel<1, Y>, grid, kDecodeTile, 0, s, q);
        else if (R == 4) launch_pdl(y_decode_kernel<4, Y>, grid, kDecodeTile, 0, s, q);
        else launch_pdl(y_decode_kernel<8, Y>, grid, kDecodeTile, 0, s, q);
    }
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
    int total_out = 0;
    for (int i = 0; i < p.n; ++i) {
        wide |= p.d[i].out >= kWide;
        total_out += p.d[i].out;
    }
    const bool one = !p.chunk && !wide && scratch.max_rank <= kOneLaunch;
    const auto lay = [&](int tile) {
        for (int i = 0; i < p.n; ++i) p.first[i + 1] = p.first[i] + (p.d[i].out + tile - 1) / tile;
    };
    if (one) {
        lay(in_place ? p.d[0].out : kTile);
        typed(x_num, [&](auto x) { step_launch<decltype(x)>(p, y_num, s); });
    } else {
        p.z = scratch.z;
        p.z_ld = padded(scratch.max_rank);
        if (p.z_ld > 0) typed(x_num, [&](auto x) { z_launch<decltype(x)>(p, scratch.max_rank, s); });
        if (y_num == Num::F32) y_launch<float>(p, wide, scratch.max_rank, total_out, s);
        else y_launch<__nv_bfloat16>(p, wide, scratch.max_rank, total_out, s);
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
