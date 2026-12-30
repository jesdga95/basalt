// src/kernels/cuda/gdn_window_seg.cu - see include/basalt/kernels/gdn_window.hpp: the recurrence on a segmented window, on two
// cards (split from its norm), the fold of pending rows, and a window's gates on their own.
#include "gdn_window_launch.cuh"

namespace basalt::kernels {

template<int MAXT, int NJ> struct SplitK { static constexpr auto f = rec_split_kernel<MAXT, NJ>; };
#if !DM_REC_NO_CLUSTERS
template<int MAXT, int NJ> struct SegK { static constexpr auto f = rec_seg_kernel<MAXT, NJ>; };
#endif

void dec_gdn_rec_seg(const DecRecArgs& a, const SegRow* rows, size_t state_off, int n_rows, int max_n, void* stream,
                     const SegDst* dst, size_t off_c, size_t off_hv) {
    gdn_files::load_modules();
    if (n_rows < 1 || max_n < 1 || max_n > kSegMaxT || !rows || !dec_gdn_rec_supported(a.n_embd) || a.h_k <= 0 ||
        a.h_v % a.h_k != 0 || a.nk != 0) {
        basalt::log::error("basalt", "dec_gdn_rec_seg: invalid arguments");
        std::exit(1);
    }
#if !DM_REC_NO_CLUSTERS
    const dim3 grid((unsigned) (a.h_v * 4), (unsigned) n_rows), block(S);
    const cudaStream_t s = (cudaStream_t) stream;
    by_width<SegK>(a.n_embd, max_n, [&](auto k) { launch_pdl(k, grid, block, 0, s, a, rows, state_off, dst, off_c, off_hv); });
    check_gdn(cudaGetLastError(), "dec_gdn_rec_seg");
#else
    (void) dst; (void) off_c; (void) off_hv;
    basalt::log::error("basalt", "dec_gdn_rec_seg: clusters unavailable on this GPU");
    std::exit(1);
#endif
}

void dec_gdn_gates(const DecRecArgs& a, int n_tok, float* gates, void* stream) {
    gdn_files::load_modules();
    if (n_tok < 1 || n_tok > kDecBatchRows || !gates || !dec_gdn_rec_supported(a.n_embd) || a.h_v < 1) {
        basalt::log::error("basalt", "dec_gdn_gates: invalid arguments");
        std::exit(1);
    }
    const dim3 grid((unsigned) a.h_v, (unsigned) ((n_tok + 3) / 4));
    const cudaStream_t s = (cudaStream_t) stream;
    by_nj(a.n_embd, [&](auto nj) {
        constexpr int NJ = decltype(nj)::value;
        launch_pdl(a.ab_add != nullptr ? gates_kernel<NJ, true> : gates_kernel<NJ, false>, grid, dim3(128), 0, s, a, n_tok, gates);
    });
    check_gdn(cudaGetLastError(), "dec_gdn_gates");
}

template<bool FOLD>
static void rec_seg_split(const DecRecArgs& a, const SegRow* rows, size_t state_off, int n_rows, int max_n, int n_tok,
                          void* stream, const SegDst* dst, size_t off_c, size_t off_hv, const float* gates,
                          const GdnFoldSeg* fold, size_t fold_off, const char* what) {
    gdn_files::load_modules();
    if (n_rows < 1 || max_n < 1 || max_n > kSegMaxT || n_tok < 1 || n_tok > kDecBatchRows || !rows || !a.o || !gates ||
        !dec_gdn_rec_supported(a.n_embd) || a.h_k <= 0 || a.h_v % a.h_k != 0 || a.nk != 0 || (FOLD && !fold)) {
        basalt::log::error("basalt", "%s: invalid arguments", what);
        std::exit(1);
    }
    const cudaStream_t s = (cudaStream_t) stream;
    const auto launch = [&](auto conv, auto rec) {
        launch_pdl(conv, dim3((unsigned) (a.h_k + a.h_v), (unsigned) n_rows), dim3(S), 0, s, a, rows, state_off, dst, off_c, off_hv,
                   gates, n_tok);
        launch_pdl(rec, dim3((unsigned) (a.h_v * 4), (unsigned) n_rows), dim3(S), 0, s, a, rows, state_off, dst, off_c, off_hv, gates,
                   n_tok, fold, fold_off);
    };
    if (max_n <= 2) launch(seg_conv_kernel<2>, rec_split_seg_kernel<2, FOLD>);
    else if (max_n <= 4) launch(seg_conv_kernel<4>, rec_split_seg_kernel<4, FOLD>);
    else if (max_n <= 8) launch(seg_conv_kernel<8>, rec_split_seg_kernel<8, FOLD>);
    else launch(seg_conv_kernel<16>, rec_split_seg_kernel<16, FOLD>);
    check_gdn(cudaGetLastError(), what);
    dec_gdn_rec_norm(a, n_tok, stream);
}

void dec_gdn_rec_seg_split(const DecRecArgs& a, const SegRow* rows, size_t state_off, int n_rows, int max_n, int n_tok,
                           void* stream, const SegDst* dst, size_t off_c, size_t off_hv, const float* gates) {
    rec_seg_split<false>(a, rows, state_off, n_rows, max_n, n_tok, stream, dst, off_c, off_hv, gates, nullptr, 0,
                         "dec_gdn_rec_seg_split");
}

void dec_gdn_rec_seg_split_fold(const DecRecArgs& a, const SegRow* rows, size_t state_off, int n_rows, int max_n, int n_tok,
                                void* stream, const float* gates, const GdnFoldSeg* fold, size_t fold_off) {
    rec_seg_split<true>(a, rows, state_off, n_rows, max_n, n_tok, stream, nullptr, 0, 0, gates, fold, fold_off,
                        "dec_gdn_rec_seg_split_fold");
}

template<int NJ>
static void launch_tree32_split(const DecRecArgs& a, int n_tok, dim3 grid, dim3 block, cudaStream_t s) {
    constexpr size_t smem = sizeof(RecSmem<NJ, 32, true>);
    static thread_local int previous = -1;   // the opt-in is per device and kernel
    int dev;
    check_gdn(cudaGetDevice(&dev), "dec_gdn_rec_split");
    if (dev != previous) {
        check_gdn(cudaFuncSetAttribute(rec_tree32_split_kernel<NJ>, cudaFuncAttributeMaxDynamicSharedMemorySize, (int) smem),
                  "dec_gdn_rec_split");
        previous = dev;
    }
    launch_pdl(rec_tree32_split_kernel<NJ>, grid, block, smem, s, a, n_tok);
}

void dec_gdn_rec_split(const DecRecArgs& a, int n_tok, void* stream) {
    gdn_files::load_modules();
    if (n_tok < 1 || n_tok > kRecBlockRows || !dec_gdn_rec_supported(a.n_embd) || a.h_k <= 0 || a.h_v % a.h_k != 0 || !a.o ||
        mapped_heads(a) < 1) {
        basalt::log::error("basalt", "dec_gdn_rec_split: invalid arguments");
        std::exit(1);
    }
    const dim3 grid((unsigned) (mapped_heads(a) * 4)), block(S);
    const cudaStream_t s = (cudaStream_t) stream;
    if (n_tok > kSegMaxT) by_nj(a.n_embd, [&](auto nj) { launch_tree32_split<decltype(nj)::value>(a, n_tok, grid, block, s); });
    else by_width<SplitK>(a.n_embd, n_tok, [&](auto k) { launch_pdl(k, grid, block, 0, s, a, n_tok); });
    check_gdn(cudaGetLastError(), "dec_gdn_rec_split");
}

// ---- the GDN fold's kernels on their own (the prologue of dec_gdn_rec_seg_split_fold replays the same rows)
namespace {
// gdn_fold_settle: block (value head x / 4, column group x % 4) of item y's layer z.
__global__ void __launch_bounds__(S) fold_settle_kernel(const GdnFoldSettle* items, size_t state_stride, size_t p_stride,
                                                        int h_k, int h_v) {
    const GdnFoldSettle it = items[blockIdx.y];
    const int K = min(it.k, kFoldMaxK);
    if (K <= 0) return;
    __shared__ FoldSmem fs;
    const int head = blockIdx.x / 4, rank = blockIdx.x % 4, tid = threadIdx.x, rg = tid / 32, lane = tid % 32;
    const int col = rank * 32 + lane;
    float* base = it.gdn + (size_t) blockIdx.z * state_stride + ((size_t) (rg * RPG) * h_v + head) * S + col;
    const size_t row_stride = (size_t) h_v * S;
    float s[RPG];
#pragma unroll
    for (int i = 0; i < RPG; ++i) s[i] = base[i * row_stride];
    fold_rows(s, it.p + (size_t) blockIdx.z * p_stride, K, h_k, h_v, head % h_k, head, col, tid, rg, lane, fs);
#pragma unroll
    for (int i = 0; i < RPG; ++i) base[i * row_stride] = s[i];
}

// gdn_fold_stash: layer x, segment table entry y.
__global__ void __launch_bounds__(256) fold_stash_kernel(const GdnFoldStash a) {
    const SegRow r = a.rows[blockIdx.y];
    if (r.j != 0 || r.n < 2 || r.n_keep < 1) return;
    const int K = min(r.n_keep, kFoldMaxK), qk = S * a.h_k, vd = S * a.h_v, l = blockIdx.x;
    float* pk = a.p + (size_t) r.slot * a.p_slot + (size_t) l * a.p_layer;
    float* pv = pk + (size_t) kFoldMaxK * qk;
    float* pg = pv + (size_t) kFoldMaxK * vd;
    float* pb = pg + (size_t) kFoldMaxK * a.h_v;
    for (int t = 0; t < K; ++t) {
        const size_t row = (size_t) r.row0 + t;
        const float* h = a.h + (size_t) l * a.h_stride + row * a.C;
        for (int i = threadIdx.x; i < qk; i += blockDim.x) pk[(size_t) t * qk + i] = h[qk + i];
        for (int i = threadIdx.x; i < vd; i += blockDim.x) pv[(size_t) t * vd + i] = h[2 * qk + i];
        for (int i = threadIdx.x; i < a.h_v; i += blockDim.x) {
            pg[(size_t) t * a.h_v + i] = a.gate[(size_t) l * a.gb_stride + row * a.h_v + i];
            pb[(size_t) t * a.h_v + i] = a.beta[(size_t) l * a.gb_stride + row * a.h_v + i];
        }
    }
}

// gdn_fold_check: grid-stride over the two states' words, then the segment's rows of o and yq; one count a block.
__global__ void __launch_bounds__(256) fold_check_kernel(const GdnFoldCheck c) {
    const SegRow ra = c.a[c.idx], rb = c.b[c.idx];
    if (ra.j != 0 || rb.j != 0) return;
    unsigned int d = 0;
    const size_t stride = (size_t) gridDim.x * blockDim.x, i0 = (size_t) blockIdx.x * blockDim.x + threadIdx.x;
    const uint32_t *as = reinterpret_cast<const uint32_t*>(ra.gdn + c.state_off),
                   *bs = reinterpret_cast<const uint32_t*>(rb.gdn + c.state_off);
    for (size_t i = i0; i < c.state_words; i += stride) d += as[i] != bs[i];
    const size_t r0 = (size_t) ra.row0, n = (size_t) ra.n;
    if (c.a_o != nullptr) {
        const uint32_t *ao = reinterpret_cast<const uint32_t*>(c.a_o) + r0 * c.o_words,
                       *bo = reinterpret_cast<const uint32_t*>(c.b_o) + r0 * c.o_words;
        for (size_t i = i0; i < n * c.o_words; i += stride) d += ao[i] != bo[i];
    }
    if (c.a_yq != nullptr) {
        const uint8_t *aq = c.a_yq + r0 * c.yq_bytes, *bq = c.b_yq + r0 * c.yq_bytes;
        for (size_t i = i0; i < n * c.yq_bytes; i += stride) d += aq[i] != bq[i];
    }
    __shared__ unsigned int sum;
    if (threadIdx.x == 0) sum = 0;
    __syncthreads();
    if (d != 0) atomicAdd(&sum, d);
    __syncthreads();
    if (threadIdx.x == 0) {
        if (sum != 0) atomicAdd(&c.counters[1], sum);
        if (blockIdx.x == 0) atomicAdd(&c.counters[0], 1u);
    }
}
}  // namespace

void gdn_fold_settle(const GdnFoldSettle* items, int n_items, int n_layers, size_t state_stride, size_t p_stride, int h_k,
                     int h_v, void* stream) {
    gdn_files::load_modules();
    if (n_items < 1 || n_layers < 1 || !items || h_k <= 0 || h_v % h_k != 0) {
        basalt::log::error("basalt", "gdn_fold_settle: invalid arguments");
        std::exit(1);
    }
    fold_settle_kernel<<<dim3((unsigned) (h_v * 4), (unsigned) n_items, (unsigned) n_layers), S, 0, (cudaStream_t) stream>>>(
        items, state_stride, p_stride, h_k, h_v);
    const cudaError_t e = cudaGetLastError();
    if (e != cudaSuccess) { basalt::log::error("basalt", "gdn_fold_settle: %s", cudaGetErrorString(e)); std::exit(1); }
}

void gdn_fold_stash(const GdnFoldStash& a, void* stream) {
    gdn_files::load_modules();
    if (a.n_rows < 1 || a.n_layers < 1 || !a.rows || !a.p || a.h_k <= 0) {
        basalt::log::error("basalt", "gdn_fold_stash: invalid arguments");
        std::exit(1);
    }
    fold_stash_kernel<<<dim3((unsigned) a.n_layers, (unsigned) a.n_rows), 256, 0, (cudaStream_t) stream>>>(a);
    const cudaError_t e = cudaGetLastError();
    if (e != cudaSuccess) { basalt::log::error("basalt", "gdn_fold_stash: %s", cudaGetErrorString(e)); std::exit(1); }
}

void gdn_fold_check(const GdnFoldCheck& c, void* stream) {
    gdn_files::load_modules();
    if (!c.a || !c.b || !c.counters || (c.a_o && !c.b_o) || (c.a_yq && !c.b_yq)) {
        basalt::log::error("basalt", "gdn_fold_check: invalid arguments");
        std::exit(1);
    }
    fold_check_kernel<<<128, 256, 0, (cudaStream_t) stream>>>(c);
    const cudaError_t e = cudaGetLastError();
    if (e != cudaSuccess) { basalt::log::error("basalt", "gdn_fold_check: %s", cudaGetErrorString(e)); std::exit(1); }
}

void gdn_files::load_segments() { cuda_launch::load_module<gates_kernel<8, false>>(); }

}  // namespace basalt::kernels
