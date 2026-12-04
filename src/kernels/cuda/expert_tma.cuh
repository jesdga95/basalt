#pragma once
// src/kernels/cuda/expert_tma.cuh - expert_tile.cuh's NVFP4 products on a producer/consumer pipeline: the same work items
// (ROWS weight rows x one tile of up to TT entries of one expert over the whole K) and the same arithmetic, so an entry's
// bits are expert_tile.cuh's at any tile shape, pair count or company. Device code only; targets the a-variant of the
// architecture (see expert_tile.cuh).
//
// The schedule follows NInfer's TMA expert kernel (src/ops/moe/kernels/cuda/block_scaled/nvfp4/rtx5090/tma.cuh,
// Apache-2.0): persistent blocks walk the call's work items; one producer warp fills NS shared-memory stages of K 256
// (each weight row's four 36-byte blocks of the stage, 144 bytes, and each entry's 256 activations) with 16-byte
// cp.async pieces that land on a full barrier, and runs ahead into the next item while CW consumer warps decode,
// multiply and store the last one; each consumer warp frees a stage on its empty barrier. Every row starts on a 16-byte
// boundary: the blobs are 16-byte aligned and a row is a multiple of 144 bytes. (One bulk copy a 144-byte row piece
// streams at a third of the rate: the copy engine's per-request cost.)

#include "kernels/cuda/expert_tile.cuh"

namespace basalt::kernels::xt {

constexpr int kTmaStep = 256;                       ///< k a stage carries
constexpr int kTmaRowStep = kTmaStep / 64 * 36;     ///< bytes of a weight row's stage

/// The shape of a call: CW consumer warps of 16 weight rows each, tiles of up to TT entries, NS stages.
template<int K, int CW_, int TT_, int NS_>
struct TmaCfg {
    static constexpr int CW = CW_, TT = TT_, NS = NS_, ROWS = 16 * CW_, NT = 32 * (CW_ + 1);
    static constexpr int ROWB = K / 64 * 36;                ///< bytes of a weight row
    static constexpr int KC = K / kTmaStep;
    static constexpr int AST = 2 * kTmaStep + 16;           ///< a staged activation row's stride (16 more: no bank conflicts)
    static constexpr int W_SLOT = ROWS * kTmaRowStep, A_SLOT = TT * AST;
    static constexpr int SLOT = W_SLOT + A_SLOT + 16;       ///< + the item header {group, first entry, entries}
    static constexpr int SMEM = NS * SLOT + 2 * NS * 8;
    static_assert(K % kTmaStep == 0 && TT % 8 == 0 && TT <= 32 && ROWS <= 256 && SLOT % 16 == 0, "tile shape");
    static_assert(SMEM <= 100 * 1024, "stages fit an SM's shared memory");
};

namespace tma {

__device__ __forceinline__ void bar_init(uint64_t* b, uint32_t n) {
    asm volatile("mbarrier.init.shared::cta.b64 [%0], %1;" ::"r"(smem_u32(b)), "r"(n) : "memory");
}
__device__ __forceinline__ void bar_wait(uint64_t* b, uint32_t phase) {
    asm volatile("{\n.reg .pred done;\nwait_%=:\n"
                 "mbarrier.try_wait.parity.shared::cta.b64 done, [%0], %1, %2;\n"
                 "@done bra end_%=;\nbra wait_%=;\nend_%=:\n}\n" ::"r"(smem_u32(b)), "r"(phase), "r"(0x989680u)
                 : "memory");
}
__device__ __forceinline__ void bar_arrive(uint64_t* b) {
    asm volatile("mbarrier.arrive.shared::cta.b64 _, [%0];" ::"r"(smem_u32(b)) : "memory");
}
// the barrier's arrival once every cp.async this thread issued has landed (counted in the barrier's arrivals)
__device__ __forceinline__ void cp_arrive(uint64_t* b) {
    asm volatile("cp.async.mbarrier.arrive.noinc.shared::cta.b64 [%0];" ::"r"(smem_u32(b)) : "memory");
}
// a stage's generic-proxy reads ordered before its async-proxy refill
__device__ __forceinline__ void fence_reads() { asm volatile("fence.proxy.async.shared::cta;" ::: "memory"); }

/// The call's tiles (sum over its groups of ceil(entries / TT)), by one warp.
template<int TT>
__device__ __forceinline__ int count_tiles(const Plan& P) {
    const int lane = threadIdx.x & 31, ng = *P.n_groups;
    int total = 0;
    for (int g0 = 0; g0 < ng; g0 += 32) {
        const int gi = g0 + lane;
        int nt = gi < ng ? (P.start[gi + 1] - P.start[gi] + TT - 1) / TT : 0;
#pragma unroll
        for (int o = 16; o > 0; o >>= 1) nt += __shfl_xor_sync(0xffffffffu, nt, o);
        total += nt;
    }
    return total;
}

/// One consumer warp's products of one item: acc over the item's KC stages (from stage s), freeing each stage.
/// GU: smem rows [0, ROWS / 2) are gate rows, the rest the same up rows; A rows g and g + 8 are gate and up row 8 w + g.
/// Down: A rows g and g + 8 are channels 16 w + 2 g and the next.
template<bool GU, class C, int NB>
__device__ __forceinline__ void consume(uint8_t* smem, uint64_t* full, uint64_t* empty, int& s, uint32_t& ph,
                                        float (&acc)[NB][4][4]) {
    const int lane = threadIdx.x & 31, w = threadIdx.x >> 5, g = lane >> 2, c = lane & 3;
    const int ra = GU ? 8 * w + g : 16 * w + 2 * g;
    const int rb = GU ? C::ROWS / 2 + 8 * w + g : 16 * w + 2 * g + 1;
#pragma unroll
    for (int nb = 0; nb < NB; ++nb)
#pragma unroll
        for (int m = 0; m < 4; ++m) acc[nb][m][0] = acc[nb][m][1] = acc[nb][m][2] = acc[nb][m][3] = 0.0f;
#pragma unroll 1
    for (int q = 0; q < C::KC; ++q) {
        bar_wait(full + s, ph);
        const uint8_t* W = smem + s * C::SLOT;
        const uint8_t* A = W + C::W_SLOT;
#pragma unroll
        for (int h = 0; h < kTmaStep / 64; ++h) {
            uint32_t pa[8], pb[8];
            decode_row<kNvfp4>(W + ra * kTmaRowStep, 0, h, c, pa);
            decode_row<kNvfp4>(W + rb * kTmaRowStep, 0, h, c, pb);
            uint4 b[NB][2];
#pragma unroll
            for (int nb = 0; nb < NB; ++nb) {
                const uint8_t* ar = A + (nb * 8 + g) * C::AST + 128 * h + 32 * c;
                b[nb][0] = *reinterpret_cast<const uint4*>(ar);
                b[nb][1] = *reinterpret_cast<const uint4*>(ar + 16);
            }
#pragma unroll
            for (int m = 0; m < 4; ++m) {
                const uint32_t a[4] = {pa[2 * m], pb[2 * m], pa[2 * m + 1], pb[2 * m + 1]};
#pragma unroll
                for (int nb = 0; nb < NB; ++nb) {
                    const uint4& bb = b[nb][m >> 1];
                    if (m & 1) mma16816<false>(acc[nb][m], a, bb.z, bb.w);
                    else mma16816<false>(acc[nb][m], a, bb.x, bb.y);
                }
            }
        }
        fence_reads();
        __syncwarp();
        if (lane == 0) bar_arrive(empty + s);
        if (++s == C::NS) { s = 0; ph ^= 1u; }
    }
}

/// The producer warp: every item of this block (item = tile * nblk + row block), stage after stage. GU: rows [0,
/// ROWS / 2) of an item are gate rows rblk * ROWS / 2.., the rest the same up rows, the activations the entries' token
/// rows of X [row][K]; down: rows rblk * ROWS.. of the down matrix, the activations the entries' rows of H [entry][K].
/// `pre`: the first item's weights are issued before the wait for the previous kernel (constant data).
template<bool GU, class C>
__device__ __forceinline__ void produce(uint8_t* smem, uint64_t* full, uint64_t* empty, const Plan& P,
                                        const NativeExpertLayout& L, const uint16_t* __restrict__ X, int items, int nblk,
                                        bool pre) {
    const int lane = threadIdx.x & 31;
    int s = 0;
    uint32_t ph = 0;
    __shared__ int t3[3];
    bool waited = !pre;
    for (int item = blockIdx.x; item < items; item += gridDim.x) {
        const int tile = item / nblk, rblk = item - tile * nblk;
        find_tile<C::TT>(P, tile, t3);
        __syncwarp();
        const int gi = t3[0], e0 = t3[1], n = t3[2];
        __syncwarp();
        const uint8_t* blob = reinterpret_cast<const uint8_t*>(P.ptr[gi]);
        const auto rowbase = [&](int r) -> const uint8_t* {
            if (GU) {
                const bool up = r >= C::ROWS / 2;
                const int i = rblk * C::ROWS / 2 + (up ? r - C::ROWS / 2 : r);
                return blob + (up ? L.up_off : 0) + (size_t) i * C::ROWB;
            }
            return blob + L.down_off + (size_t) (rblk * C::ROWS + r) * C::ROWB;
        };
        const auto arow_of = [&](int t) { return GU ? P.tok[e0 + t] : e0 + t; };
        for (int q = 0; q < C::KC; ++q) {
            bar_wait(empty + s, ph ^ 1u);
            uint8_t* W = smem + s * C::SLOT;
            uint8_t* A = W + C::W_SLOT;
            if (lane == 0) {   // the header, released by its own arrival
                int* hd = reinterpret_cast<int*>(A + C::A_SLOT);
                hd[0] = gi; hd[1] = e0; hd[2] = n;
                bar_arrive(full + s);
            }
            // the weights: 9 16-byte pieces a row, piece id = lane + 32 k over (row, piece)
            constexpr int WP = kTmaRowStep / 16, WN = C::ROWS * WP;
#pragma unroll 4
            for (int id = lane; id < WN; id += 32) {
                const int r = id / WP, pc = id - r * WP;
                const uint8_t* src = rowbase(r) + q * kTmaRowStep + 16 * pc;
                cp_async16(W + r * kTmaRowStep + 16 * pc, src);
            }
            if (!waited) {   // the first stages' activations come from the previous kernel
                pdl_wait();
                waited = true;
            }
            // the activations: 32 16-byte pieces an entry
            for (int id = lane; id < n * 32; id += 32) {
                const int t = id >> 5, pc = id & 31;
                cp_async16(A + t * C::AST + 16 * pc, X + (size_t) arow_of(t) * (C::KC * kTmaStep) + q * kTmaStep + 8 * pc);
            }
            cp_arrive(full + s);
            if (++s == C::NS) { s = 0; ph ^= 1u; }
        }
    }
    if (!waited) pdl_wait();
}

}  // namespace tma

/// Gate/up with the SwiGLU on the pipeline: writes h [entry][n_ff] (f16, xh_pos) as gate_up_kernel. A grid of at most the
/// call's work items (tiles x 2 n_ff / ROWS); each block walks the items blockIdx.x + i gridDim.x.
template<int K, class C>
__global__ void __launch_bounds__(C::NT, 1) gate_up_tma(Plan P, NativeExpertLayout L, const uint16_t* __restrict__ X,
                                                        uint16_t* __restrict__ H) {
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 900
    extern __shared__ __align__(128) uint8_t smem[];
    __shared__ int s_items;
    uint64_t* full = reinterpret_cast<uint64_t*>(smem + C::NS * C::SLOT);
    uint64_t* empty = full + C::NS;
    const int nblk = 2 * (int) L.n_ff / C::ROWS;
    if (threadIdx.x == 0) {
        for (int s = 0; s < C::NS; ++s) {
            tma::bar_init(full + s, 33);   // the producer lanes' copies and the header
            tma::bar_init(empty + s, C::CW);
        }
        asm volatile("fence.mbarrier_init.release.cluster;" ::: "memory");
    }
    pdl_wait();   // the plan
    pdl_launch_dependents();
    if (threadIdx.x < 32) {
        const int t = tma::count_tiles<C::TT>(P);
        if (threadIdx.x == 0) s_items = t * nblk;
    }
    __syncthreads();
    const int items = s_items;
    const int w = threadIdx.x >> 5;
    if (w == C::CW) {
        tma::produce<true, C>(smem, full, empty, P, L, X, items, nblk, false);
        return;
    }
    const int lane = threadIdx.x & 31, g = lane >> 2, c = lane & 3;
    int s = 0;
    uint32_t ph = 0;
    for (int item = blockIdx.x; item < items; item += gridDim.x) {
        const int rblk = item % nblk;
        tma::bar_wait(full + s, ph);   // the header of the item's first stage
        const int* hd = reinterpret_cast<const int*>(smem + s * C::SLOT + C::W_SLOT + C::A_SLOT);
        const int gi = hd[0], e0 = hd[1], n = hd[2];
        const uint8_t* blob = reinterpret_cast<const uint8_t*>(P.ptr[gi]);
        const float sg = expert_scale<kNvfp4>(blob, L, 0), su = expert_scale<kNvfp4>(blob, L, 1);
        const int pos = xh_pos(rblk * C::ROWS / 2 + 8 * w + g);
        const auto run = [&](auto nbc) {
            constexpr int NB = decltype(nbc)::value;
            float acc[NB][4][4];
            tma::consume<true, C, NB>(smem, full, empty, s, ph, acc);
#pragma unroll
            for (int nb = 0; nb < NB; ++nb)
#pragma unroll
                for (int p = 0; p < 2; ++p) {
                    const int t = nb * 8 + 2 * c + p;
                    if (t >= n) continue;
                    const float hv = swiglu(L, __fmul_rn(chains(acc[nb], p), sg), __fmul_rn(chains(acc[nb], 2 + p), su));
                    H[(size_t) (e0 + t) * L.n_ff + pos] = __half_as_ushort(__float2half_rn(hv));
                }
        };
        switch ((n + 7) >> 3) {
            case 1: run(std::integral_constant<int, 1>{}); break;
            case 2: if constexpr (C::TT >= 16) run(std::integral_constant<int, 2>{}); break;
            case 3: if constexpr (C::TT >= 24) run(std::integral_constant<int, 3>{}); break;
            default: if constexpr (C::TT >= 32) run(std::integral_constant<int, 4>{}); break;
        }
    }
#else
    (void) P; (void) L; (void) X; (void) H;
    __trap();
#endif
}

/// Down on the pipeline: writes rows dst[e] [n_embd] (fp32) of the entries as down_kernel (no finish). A programmatic
/// dependent of gate/up: the plan and the first item's weights before its wait.
template<int K, class C>
__global__ void __launch_bounds__(C::NT, 1) down_tma(Plan P, NativeExpertLayout L, const uint16_t* __restrict__ H,
                                                     float* __restrict__ out) {
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 900
    extern __shared__ __align__(128) uint8_t smem[];
    __shared__ int s_items;
    uint64_t* full = reinterpret_cast<uint64_t*>(smem + C::NS * C::SLOT);
    uint64_t* empty = full + C::NS;
    const int nblk = (int) L.n_embd / C::ROWS;
    if (threadIdx.x == 0) {
        for (int s = 0; s < C::NS; ++s) {
            tma::bar_init(full + s, 33);   // the producer lanes' copies and the header
            tma::bar_init(empty + s, C::CW);
        }
        asm volatile("fence.mbarrier_init.release.cluster;" ::: "memory");
    }
    if (threadIdx.x < 32) {   // the plan came before gate/up
        const int t = tma::count_tiles<C::TT>(P);
        if (threadIdx.x == 0) s_items = t * nblk;
    }
    __syncthreads();
    const int items = s_items;
    const int w = threadIdx.x >> 5;
    if (w == C::CW) {
        tma::produce<false, C>(smem, full, empty, P, L, H, items, nblk, true);
        pdl_launch_dependents();
        return;
    }
    pdl_wait();   // before any write
    pdl_launch_dependents();
    const int lane = threadIdx.x & 31, g = lane >> 2, c = lane & 3;
    int s = 0;
    uint32_t ph = 0;
    for (int item = blockIdx.x; item < items; item += gridDim.x) {
        const int rblk = item % nblk;
        tma::bar_wait(full + s, ph);
        const int* hd = reinterpret_cast<const int*>(smem + s * C::SLOT + C::W_SLOT + C::A_SLOT);
        const int gi = hd[0], e0 = hd[1], n = hd[2];
        const uint8_t* blob = reinterpret_cast<const uint8_t*>(P.ptr[gi]);
        const float sd = expert_scale<kNvfp4>(blob, L, 2);
        const int ch = rblk * C::ROWS + 16 * w + 2 * g;
        const auto run = [&](auto nbc) {
            constexpr int NB = decltype(nbc)::value;
            float acc[NB][4][4];
            tma::consume<false, C, NB>(smem, full, empty, s, ph, acc);
#pragma unroll
            for (int nb = 0; nb < NB; ++nb)
#pragma unroll
                for (int p = 0; p < 2; ++p) {
                    const int t = nb * 8 + 2 * c + p;
                    if (t >= n) continue;
                    const float2 v = make_float2(__fmul_rn(chains(acc[nb], p), sd), __fmul_rn(chains(acc[nb], 2 + p), sd));
                    *reinterpret_cast<float2*>(out + (size_t) P.dst[e0 + t] * L.n_embd + ch) = v;
                }
        };
        switch ((n + 7) >> 3) {
            case 1: run(std::integral_constant<int, 1>{}); break;
            case 2: if constexpr (C::TT >= 16) run(std::integral_constant<int, 2>{}); break;
            case 3: if constexpr (C::TT >= 24) run(std::integral_constant<int, 3>{}); break;
            default: if constexpr (C::TT >= 32) run(std::integral_constant<int, 4>{}); break;
        }
    }
#else
    (void) P; (void) L; (void) H; (void) out;
    __trap();
#endif
}

}  // namespace basalt::kernels::xt
