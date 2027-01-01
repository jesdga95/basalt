// src/models/qwen4exp/kernels/mid_chain_helpers.cuh - device helpers for mid_chain.cu.
// Included inside namespace mkc in mid_chain.cu.
#pragma once


__device__ __forceinline__ void ldgsts4(void* dst, const void* src) {
    asm volatile("cp.async.ca.shared.global [%0], [%1], 4;" ::"r"(smem_u32(dst)), "l"(src) : "memory");
}
__device__ __forceinline__ void ldgsts_wait() { asm volatile("cp.async.wait_all;" ::: "memory"); }
// the int8-row scale of `row`, past the n_out rows of row_bytes codes
__device__ __forceinline__ const float* i8row_scale(const uint8_t* w, int n_out, size_t row_bytes, int row) {
    return reinterpret_cast<const float*>(w + (size_t) n_out * row_bytes) + row;
}

// the kernel's argument record
struct MP {
    const int32_t* last_depth;
    Geo geo;
    const uint8_t* xq;                   // the first read's q8_1 rows
    const uint8_t *wq, *wz, *wo;
    DecRecArgs rec;
    float *qkv, *z;                      // the pair's outputs
    float* bo;                           // the output projection's result
    float* abv;                          // the rec heads' alpha/beta [R_HV][2 XT]
    unsigned* cnt;                       // [2][NCTR] hand-off counters, then the arrival ticket
    unsigned par;                        // the counter set of this launch
    int pair_only;                       // bench: stop after the pair
    int out;                             // the output projection in the chain (0: it ends at the recurrence's q8_1)
    TmaDesc stm;                         // rec state [S rows][R_HV * S], box S x S
    unsigned long long* stamps;          // bench: [launch][CTA][point] phase times
    int lay;                             // bench: the launch's index in the stamp buffer
    int in_place;                        // MidChainArgs::in_place
    int rflag;                           // MidChainArgs::rec_flags
};
// per-launch-set flag words: one per qkv tile, then the alpha/beta producers' count
constexpr int NFLG = P_NTQ + 1;
constexpr int FLG0 = 2 * NCTR + 1;
// the stamp points
enum { ST_ENTRY, ST_WAIT, ST_TILE0, ST_PAIR_REL = ST_TILE0 + 7, ST_PZ_REL = ST_PAIR_REL + 2, ST_PAIR_END = ST_PZ_REL + 2, ST_OUT_REQ0, ST_OUT_REQ1,
       ST_OFULL, ST_R_PAIR, ST_R_STATE, ST_R_TOKENS, ST_R_PZ, ST_R_REC, ST_O_REC, ST_O_DONE, ST_N };
static_assert(ST_N == kMidStampPts, "stamp points");
// the CTA's shared-memory tail: barriers, the IQ3_S grid, the layer's pointers and arguments
struct MPerm {
    uint64_t slot[P_SLOTS], ofull, rbar;
    uint32_t grid[512];
    const uint8_t *lwq, *lwz, *lwo, *lyq;
    float* lbo;
    DecRecArgs ra;
    Geo geo;
    int vb;   // logical CTA id (arrival ticket)
    float isc[4][16];   // int8-row scales: the two pair groups' tiles, then the out tiles (alternating)
};
static_assert(sizeof(MPerm) <= 4096, "perm");

__device__ __forceinline__ void m_tile(const MP& p, const MPerm& L, int tile, const uint8_t*& src, int& bytes, int& type, float*& y, int& n_out, int& row0) {
    if (tile < P_NTQ) { src = L.lwq + (size_t) tile * L.geo.tbq; bytes = L.geo.tbq; type = L.geo.tq; y = p.qkv; n_out = P_NQ; row0 = tile * 16; }
    else { const int t = tile - P_NTQ; src = L.lwz + (size_t) t * L.geo.tbz; bytes = L.geo.tbz; type = L.geo.tz; y = p.z; n_out = P_NZ; row0 = t * 16; }
}
// tile k of this CTA (k < ns: issued at the start) into slot k % ns. I8R: the instance of the int8-row form
template <bool I8R>
__device__ __forceinline__ void m_fill(const MP& p, MPerm& P, const PSplit& ps, int k, char* sm) {
    const int tile = ps.tile(k);
    const uint8_t* s; int by, ty, no, r0; float* y;
    m_tile(p, P, tile, s, by, ty, y, no, r0);
    const int sl = k % P.geo.ns;
    char* dst = sm + (size_t) sl * P.geo.slotb;
    mbar_expect_tx(&P.slot[sl], by);
    if constexpr (I8R) {
        const unsigned rb = (unsigned) (by / 16);
        const int prs = tile < P_NTQ ? P.geo.prsq : P.geo.prsz;
#ifdef MK_NOEF
        for (int r = 0; r < 16; ++r)
            bulk_g2s(dst + (size_t) r * prs, s + (size_t) r * rb, rb, &P.slot[sl]);
#else
        uint64_t pol;
        asm volatile("createpolicy.fractional.L2::evict_first.b64 %0, 1.0;" : "=l"(pol));
        const uint32_t bb = smem_u32(&P.slot[sl]);
        for (int r = 0; r < 16; ++r)
            asm volatile("cp.async.bulk.shared::cta.global.mbarrier::complete_tx::bytes.L2::cache_hint [%0], [%1], %2, [%3], %4;"
                         ::"r"(smem_u32(dst + (size_t) r * prs)), "l"(s + (size_t) r * rb), "r"(rb), "r"(bb), "l"(pol) : "memory");
#endif
    } else {
        bulk_w2s(dst, s, by, &P.slot[sl]);
    }
}

#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 900
// the out phase's x fragments of logical warp lw, from the rows staged in smem (OXS) or from L2 through L1. The source is
// a template argument: with a run-time choice per load each load sits in its own branch and waits for the one before it
template <bool OXS>
__device__ __forceinline__ void out_xfrag(XFrag (&xf)[2], const uint8_t* xsm, int lw, int hb, int g, int t, int nb32, int T) {
#pragma unroll
    for (int cc = 0; cc < 2; ++cc) {
        const int cch = (lw >> 2) + cc * (O_NLW / 4);
        if (cch >= O_NIN / 512) break;   // a narrower value width: the logical warp's second chunk is past it
#pragma unroll
        for (int k4 = 0; k4 < 4; ++k4) {
            const int k = 16 * cch + 4 * hb + k4;
            xf[cc].b0[k4] = xf[cc].b1[k4] = 0;
            if (g < T) {
                const uint8_t* xb = xsm + ((size_t) g * nb32 + k) * kQ81;
                if constexpr (OXS) {
                    xf[cc].b0[k4] = *(reinterpret_cast<const unsigned int*>(xb + 4) + t);
                    xf[cc].b1[k4] = *(reinterpret_cast<const unsigned int*>(xb + 20) + t);
                } else {
                    xf[cc].b0[k4] = ldca32(xb + 4 + 4 * t);
                    xf[cc].b1[k4] = ldca32(xb + 20 + 4 * t);
                }
            }
#pragma unroll
            for (int e2 = 0; e2 < 2; ++e2) {
                const int col = 2 * t + e2;
                const uint8_t* xd = xsm + ((size_t) col * nb32 + k) * kQ81;
                if constexpr (OXS) xf[cc].d8[k4][e2] = col < T ? __low2float(*reinterpret_cast<const half2*>(xd)) : 0.0f;
                else xf[cc].d8[k4][e2] = col < T ? __half2float(__ushort_as_half(ldca16(xd))) : 0.0f;
            }
        }
    }
}
#endif

__device__ __forceinline__ void stamp_at(const MP& p, int b, int pt) {
    unsigned long long t;
    asm volatile("mov.u64 %0, %%globaltimer;" : "=l"(t));
    p.stamps[((size_t) p.lay * kMidStampCtas + b) * kMidStampPts + pt] = t;
}

// TM: the window's rows
template <int TM, int FQ, int FZ, int FO, bool ST>
