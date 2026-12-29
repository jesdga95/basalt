// Included inside stq_prompt_mxfp8.cu's private namespace.
#pragma once

// ---- Stage 2b, TMA tiles: 128 tokens x 256 weight rows x 128 K ---------------------------------------------------------
// The schedule of prefill/fp8_gemm.cu (128-byte-swizzled TMA tiles through a two-stage mbarrier ring, eight warps of 64
// tokens x 64 rows, one CTA per SM) with the MXFP8 block scales in the mma: each output is the same FP32 chain over K, in
// K order from zero, as a tile of any other size gives. The codes fill the shared memory one CTA may take, so the scale
// words (one per 128 K of a row) are read straight into registers a stage ahead. There is no producer warp: the first
// lane issues the copies between its own products, which leaves the eight warps 255 registers.
constexpr int kTmBT = 128, kTmBR = 256, kTmBK = 128;
constexpr int kTmAct = 2 * kTmBT * kTmBK, kTmWgt = 2 * kTmBR * kTmBK;
constexpr int kTmSmem = kTmAct + kTmWgt + 4 * 8;               // the stages, the ring's barriers
constexpr int kTmHalf = 64;                                    // epilogue: tokens at a time in shared memory
static_assert(kTmHalf * kTmBR * 4 <= kTmAct + kTmWgt, "the epilogue must fit in the stages");

struct alignas(64) TmaDesc {
    unsigned long long w[16];
};
static_assert(sizeof(TmaDesc) == sizeof(CUtensorMap), "a descriptor argument is the descriptor's size");

struct TmaGemmArgs {
    TmaDesc act, wgt;   // [n_mat * M][K] and [n_mat * strip_rows][K] E4M3 codes
    MxGemmArgs g;
};

__device__ __forceinline__ void mb_init(uint64_t* b, unsigned n) {
    asm volatile("mbarrier.init.shared::cta.b64 [%0], %1;" ::"r"(smem_u32(b)), "r"(n) : "memory");
}
__device__ __forceinline__ void mb_wait(uint64_t* b, unsigned phase) {
    asm volatile("{\n.reg .pred d;\nw_%=:\nmbarrier.try_wait.parity.shared::cta.b64 d, [%0], %1, %2;\n@d bra e_%=;\nbra w_%=;\ne_%=:\n}\n"
                 ::"r"(smem_u32(b)), "r"(phase), "r"(0x989680u) : "memory");
}
__device__ __forceinline__ void mb_arrive(uint64_t* b) {
    asm volatile("mbarrier.arrive.shared::cta.b64 _, [%0];" ::"r"(smem_u32(b)) : "memory");
}
__device__ __forceinline__ void mb_expect(uint64_t* b, unsigned bytes) {
    asm volatile("mbarrier.arrive.expect_tx.shared::cta.b64 _, [%0], %1;" ::"r"(smem_u32(b)), "r"(bytes) : "memory");
}
__device__ __forceinline__ void tma2d(void* dst, const TmaDesc* map, int k, int row, uint64_t* bar) {
    asm volatile("cp.async.bulk.tensor.2d.shared::cta.global.tile.mbarrier::complete_tx::bytes [%0], [%1, {%2, %3}], [%4];"
                 ::"r"(smem_u32(dst)), "l"(map), "r"(k), "r"(row), "r"(smem_u32(bar)) : "memory");
}

// Block (bx, by) of the grid: token tile bx, weight-row tile by (the first matrix's, then the second's). `p` must be the
// kernel's own argument, as the copies take the descriptors' addresses in it; `smem` holds kTmSmem bytes.
__device__ __forceinline__ void stq_mxfp8_tma_stage(const TmaGemmArgs& p, uint8_t* smem, int bx, int by) {
    uint8_t* act = smem;
    uint8_t* wgt = smem + kTmAct;
    uint64_t* full = reinterpret_cast<uint64_t*>(smem + kTmAct + kTmWgt);
    uint64_t* empty = full + 2;
    const MxGemmArgs& a = p.g;

    const int tid = (int) threadIdx.x, warp = tid >> 5, lane = tid & 31;
    const int warp_m = warp >> 2, warp_n = warp & 3;   // 2 x 64 tokens, 4 x 64 rows
    const int group = lane >> 2, tig = lane & 3;
    const int a_row = (lane & 7) + (((lane >> 3) & 1) << 3), a_col = ((lane >> 4) & 1) * 16;
    const int b_row = (lane & 7) + ((lane >> 4) << 3), b_col = ((lane >> 3) & 1) * 16;   // two row tiles a load
    const int sfa_row = ((lane & 1) << 3) | group;

    const int n_tiles = (a.strip_rows + kTmBR - 1) / kTmBR;
    const int m = by / n_tiles, row_l = (by % n_tiles) * kTmBR;   // the matrix, its first row
    const int tok0 = bx * kTmBT;
    const int xs = a.n_slots > 1 ? mx_slot_of(a, a.row0 + row_l) : m;
    const int nkt = a.K / kTmBK, act0 = a.act_row0 + xs * a.M + tok0, wgt0 = m * a.strip_rows + row_l;

    if (tid == 0) {
#pragma unroll
        for (int s = 0; s < 2; ++s) mb_init(full + s, 1), mb_init(empty + s, kMxThreads / 32);
        asm volatile("fence.mbarrier_init.release.cluster;" ::: "memory");
    }
    __syncthreads();
    bk::pdl_wait();

    const auto issue = [&](int kt) {
        const int st = kt & 1;
        mb_expect(full + st, (kTmBT + kTmBR) * kTmBK);   // a box past the tensor counts whole (zero filled)
        tma2d(act + st * kTmBT * kTmBK, &p.act, kt * kTmBK, act0, full + st);
        tma2d(wgt + st * kTmBR * kTmBK, &p.wgt, kt * kTmBK, wgt0, full + st);
    };
    if (tid == 0) {
        issue(0);
        if (nkt > 1) issue(1);
    }

    // the thread's scale words: tokens warp_m * 64 + 16 mt + sfa_row, rows warp_n * 64 + 8 r + group (past the tile: zero)
    const uint32_t* sa = reinterpret_cast<const uint32_t*>(a.a_scales) + act0 + warp_m * 64 + sfa_row;
    const uint32_t* sb = reinterpret_cast<const uint32_t*>(a.w_scales) + wgt0 + warp_n * 64 + group;
    const int64_t sa_ld = a.act_rows, sb_ld = (int64_t) a.n_mat * a.strip_rows;
    const int a_live = a.M - (tok0 + warp_m * 64 + sfa_row), b_live = a.strip_rows - (row_l + warp_n * 64 + group);
    unsigned sfa_n[4], sfb_n[8];
    const auto scales = [&](int kt) {
#pragma unroll
        for (int mt = 0; mt < 4; ++mt) sfa_n[mt] = mt * 16 < a_live ? __ldg(sa + mt * 16 + kt * sa_ld) : 0u;
#pragma unroll
        for (int r = 0; r < 8; ++r) sfb_n[r] = r * 8 < b_live ? __ldg(sb + r * 8 + kt * sb_ld) : 0u;
    };
    scales(0);

    float acc[4][8][4] = {};
#pragma unroll 1
    for (int kt = 0; kt < nkt; ++kt) {
        const int st = kt & 1;
        unsigned sfa[4], sfb[8];
#pragma unroll
        for (int mt = 0; mt < 4; ++mt) sfa[mt] = sfa_n[mt];
#pragma unroll
        for (int r = 0; r < 8; ++r) sfb[r] = sfb_n[r];
        if (kt + 1 < nkt) scales(kt + 1);
        mb_wait(full + st, (unsigned) (kt >> 1) & 1u);
        const uint8_t* as = act + st * kTmBT * kTmBK;
        const uint8_t* bs = wgt + st * kTmBR * kTmBK;

        unsigned af[2][4][4], bf[2][4][4];
        const auto load = [&](int ks, unsigned (&af)[4][4], unsigned (&bf)[4][4]) {
#pragma unroll
            for (int mt = 0; mt < 4; ++mt)
                ldsm4(af[mt][0], af[mt][1], af[mt][2], af[mt][3],
                      smem_u32(as + sw128(warp_m * 64 + mt * 16 + a_row, ks * 32 + a_col)));
#pragma unroll
            for (int r = 0; r < 4; ++r)
                ldsm4(bf[r][0], bf[r][1], bf[r][2], bf[r][3],
                      smem_u32(bs + sw128(warp_n * 64 + r * 16 + b_row, ks * 32 + b_col)));
        };
        auto step = [&]<int KS>() {
            constexpr int S = KS & 1;
            if constexpr (KS < 3) load(KS + 1, af[S ^ 1], bf[S ^ 1]);   // the next step's fragments under this one's products
#pragma unroll
            for (int mt = 0; mt < 4; ++mt)
#pragma unroll
                for (int r = 0; r < 8; ++r)
                    mma_mxfp8<KS>(acc[mt][r], af[S][mt], bf[S][r >> 1][2 * (r & 1)], bf[S][r >> 1][2 * (r & 1) + 1], sfa[mt], sfb[r]);
        };
        load(0, af[0], bf[0]);
        step.template operator()<0>();
        // the stage before this one is free once every warp has left it: its next tile comes in under this one's products
        if (tid == 0 && kt > 0 && kt + 1 < nkt) {
            mb_wait(empty + (st ^ 1), (unsigned) ((kt - 1) >> 1) & 1u);
            issue(kt + 1);
        }
        step.template operator()<1>();
        step.template operator()<2>();
        step.template operator()<3>();
        asm volatile("fence.proxy.async.shared::cta;" ::: "memory");   // the reads before the stage's refill
        __syncwarp();
        if (lane == 0) mb_arrive(empty + st);
    }

    // Output Hadamard-128 * svh, its stages in the order of fwht128. A thread holds rows 8 r + 2 tig + {0, 1} of its warp's 64:
    // stage 1 pairs its own two, 2 and 4 its neighbours in the quad, 8 to 32 its own r. Stage 64 pairs two warps, in the
    // stages' memory, where 64 tokens x 256 rows at a time also become rows of the output.
#pragma unroll
    for (int mt = 0; mt < 4; ++mt) {
#pragma unroll
        for (int r = 0; r < 8; ++r) {
            float (&c)[4] = acc[mt][r];
#pragma unroll
            for (int p = 0; p < 4; p += 2) {
                const float lo = c[p], hi = c[p + 1];
                c[p] = lo + hi, c[p + 1] = lo - hi;
            }
#pragma unroll
            for (int bit = 1; bit < 4; bit <<= 1)
#pragma unroll
                for (int p = 0; p < 4; ++p) {
                    const float o = __shfl_xor_sync(0xffffffffu, c[p], bit);
                    c[p] = (tig & bit) ? o - c[p] : c[p] + o;
                }
        }
#pragma unroll
        for (int len = 1; len < 8; len <<= 1)
#pragma unroll
            for (int r = 0; r < 8; ++r)
                if (!(r & len))
#pragma unroll
                    for (int p = 0; p < 4; ++p) {
                        const float lo = acc[mt][r][p], hi = acc[mt][r | len][p];
                        acc[mt][r][p] = lo + hi, acc[mt][r | len][p] = lo - hi;
                    }
    }
    bk::pdl_launch_dependents();
    __syncthreads();

    float* out_sm = reinterpret_cast<float*>(smem);
    const int col = row_l + tid;
    const uint16_t* svh = m == 0 ? a.svh0 : a.svh1;
    const bool live = col < a.strip_rows;
    const float sv = live ? __half2float(__ushort_as_half(svh[a.row0 + col])) : 0.0f;
    float* om = a.out + (size_t) m * (size_t) a.M * (size_t) a.ld_y + col;
    for (int h = 0; h < 2; ++h) {
        const int t0 = tok0 + h * kTmHalf;
        if (t0 >= a.M) break;
        if (h) __syncthreads();   // the first half is read
        if (warp_m == h) {
#pragma unroll
            for (int mt = 0; mt < 4; ++mt)
#pragma unroll
                for (int r = 0; r < 8; ++r) {
                    float* o = out_sm + (mt * 16 + group) * kTmBR + warp_n * 64 + r * 8 + 2 * tig;
                    *reinterpret_cast<float2*>(o) = make_float2(acc[mt][r][0], acc[mt][r][1]);
                    *reinterpret_cast<float2*>(o + 8 * kTmBR) = make_float2(acc[mt][r][2], acc[mt][r][3]);
                }
        }
        __syncthreads();
        if (!live) continue;
#pragma unroll 8
        for (int b = 0; b < kTmHalf; ++b) {
            if (t0 + b >= a.M) break;
            const float v = out_sm[b * kTmBR + tid], o = out_sm[b * kTmBR + (tid ^ 64)];
            om[(size_t) (t0 + b) * (size_t) a.ld_y] = ((tid & 64) ? o - v : v + o) * kFwht128Scale * sv;
        }
    }
}

__global__ void __launch_bounds__(kMxThreads, 1) stq_mxfp8_tma_kernel(const __grid_constant__ TmaGemmArgs p) {
    extern __shared__ __align__(1024) uint8_t smem[];
    stq_mxfp8_tma_stage(p, smem, (int) blockIdx.x, (int) blockIdx.y);
}

// ---- Stage 3: SwiGLU (inputs already Hadamard*svh from GEMM epilogue) + fused down Hadamard-128 + MXFP8 quant --------

__global__ void __launch_bounds__(kHad) stq_prompt_mxfp8_swiglu_strip_kernel(
    const float* g_in, const float* u_in, int row0, int strip_rows, int total_rows, int M,
    float* y_f32, uint16_t* act_h, const uint16_t* down_suh, uint8_t* down_codes, uint8_t* down_scales,
    CodeOrder order) {
    __shared__ float sm[kHad];
    alignas(16) __shared__ uint8_t sbuf[132];
    bk::pdl_launch_dependents();
    bk::pdl_wait();
    const int t = (int) blockIdx.y;
    const int r_local = (int) blockIdx.x * kHad + (int) threadIdx.x;
    const int r = row0 + r_local;
    const size_t idx_s = (size_t) t * (size_t) strip_rows + (size_t) r_local;
    const float gv = g_in[idx_s];
    const float uv = u_in[idx_s];
    const float h = (gv / (1.0f + expf(-gv))) * uv;
    if (y_f32) y_f32[(size_t) t * (size_t) total_rows + (size_t) r] = h;
    if (act_h) act_h[(size_t) t * (size_t) total_rows + (size_t) r] = __bfloat16_as_ushort(__float2bfloat16_rn(h));
    if (down_suh) {
        const float dv = fwht128(h * __half2float(__ushort_as_half(down_suh[r])), sm, (int) threadIdx.x);
        quant128_mxfp8(dv, sbuf, down_codes, down_scales, (size_t) t, total_rows, (row0 / kHad) + (int) blockIdx.x,
                       (int) threadIdx.x, M, order);
    }
}
