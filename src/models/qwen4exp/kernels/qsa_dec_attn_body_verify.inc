// src/models/qwen4exp/kernels/qsa_dec_attn_body_verify.inc - the verify and batch rows on tensor cores of
// qsa_dec_attn_body.inc: included by it once per shape (Q4_NS, Q4_SHAPE), after the chunk and merge part.
namespace Q4_NS {
namespace {

// ---- verify and batch rows of INT8 and NVFP4 caches on tensor cores (8 query heads per KV head): the query heads are
// the MMA's eight columns, K . Q^T and V^T . P in fp16 with fp32 accumulation, each warp decoding its 16 entries directly
// from shared memory into MMA fragments.  A row's arithmetic is fixed by the row alone: its selection's entries split
// into spans of VSPAN, each span runs as VT-entry tiles with online softmax across two warps (16 entries each per tile)
// whose partials combine into the span's chunk, and spans combine in ascending order by a canonical left-fold.
//
// Small windows (or calls waiting on an event before reading q_full) split spans across CTAs and finish in
// verify_attn_merge.  Wide batch windows whose (rows * kv_heads) fill at least two waves of SMs keep the cp.async tile
// pipeline running continuously across spans, fold each span inside one CTA (low half in registers, high half in 4 KiB
// shared memory so occupancy stays at 4 CTAs/SM with comfortable register headroom), and write attn / attn_gated / q8_1
// directly — skipping split-K scratch DRAM traffic and the merge launch while staying bitwise identical to a 1-row call.
constexpr int VT = 32;               // entries per tile
constexpr int VSPAN = 128;           // entries per span
constexpr int VTPS = VSPAN / VT;     // tiles per span
int v_spans(int64_t cap) { return (int) ((cap + VSPAN - 1) / VSPAN); }

constexpr int NV4_ROWB = (HD / QK4_0) * (int) sizeof(block_q4_0);   // one NVFP4 row: 8 blocks of 18 bytes

#include "qsa_dec_attn_verify_helpers.inc"

// ---- INT8 direct-from-SMEM tile & span bodies (64 threads, 2 warps, XOR-swizzled 16B chunks: zero bank conflicts) ----
__device__ __forceinline__ void v_stage_i8_warp(int rows, const int8_t* src, const uint16_t* ssc,
                                                int8_t (&dst)[16][HD], uint16_t (&dsc)[16][NSC], int lane) {
    const int r_lo = lane >> 4, c = lane & 15;
#pragma unroll
    for (int j = 0; j < 8; ++j) {
        const int row_k = 2 * j + r_lo;
        const int r = __shfl_sync(0xffffffffu, rows, row_k);
        const bool ok = r >= 0;
        cp_async16_ca_zfill(&dst[row_k][(c ^ (row_k & 7)) * 16], src + (ok ? (size_t) r * HD + c * 16 : 0), ok);
    }
    if (lane < 16) {
        const bool ok = rows >= 0;
        cp_async8_ca_zfill(&dsc[lane][0], ssc + (ok ? (size_t) rows * NSC : 0), ok);
    }
}

__device__ __forceinline__ void v_span_i8(const AttnArgs& a, const QsaAttnPools& pools, const int32_t* ids, int n_ids,
                                          bool is_prefix, int fork_cell, int kvh, int e0, bool has_next_span, int& cur_rows,
                                          const uint32_t (&qf)[HD / 16][2], VSmemI8Tiles& s, int warp, int lane,
                                          float (&acc)[HD / 16][4], float (&m_run)[2], float (&l_run)[2]) {
    const int gid = lane >> 2, lid = lane & 3;
#pragma unroll
    for (int n = 0; n < HD / 16; ++n) acc[n][0] = acc[n][1] = acc[n][2] = acc[n][3] = 0.0f;
    m_run[0] = m_run[1] = -INFINITY;
    l_run[0] = l_run[1] = 0.0f;

    const int ntiles = min(VTPS, (n_ids - e0 + VT - 1) / VT);
    const int key = 2 * lid, g_lo = gid >> 2, g_off = (gid & 3) * 4;
    for (int tile = 0; tile < ntiles; ++tile) {
        const bool more_in_span = tile + 1 < ntiles;
        const bool has_next = more_in_span || has_next_span;
        const int next_e0 = more_in_span ? (e0 + (tile + 1) * VT) : (e0 + VSPAN);
        const int next_rows = has_next ? v_load_row(a, pools, ids, n_ids, is_prefix, fork_cell, kvh, next_e0 + warp * 16, lane) : -1;
        cp_async_wait<1>();
        __syncwarp();
        float sq[4][4] = {};
#pragma unroll
        for (int bi = 0; bi < 4; ++bi) {
            const __half s0h = __ushort_as_half(s.ks[warp][gid][bi]);
            const __half s1h = __ushort_as_half(s.ks[warp][gid + 8][bi]);
            const __half2 sc0 = __halves2half2(s0h, s0h);
            const __half2 sc1 = __halves2half2(s1h, s1h);
#pragma unroll
            for (int h = 0; h < 4; ++h) {
                const int k = 4 * bi + h;
                const int pc = k ^ gid;
                const int8_t* p0 = &s.kr[warp][gid][pc * 16];
                const int8_t* p1 = &s.kr[warp][gid + 8][pc * 16];
                const uint32_t w0 = ((uint32_t) *reinterpret_cast<const uint16_t*>(p0 + 2 * lid) |
                                     ((uint32_t) *reinterpret_cast<const uint16_t*>(p0 + 2 * lid + 8) << 16)) ^
                                    0x80808080u;
                const uint32_t w1 = ((uint32_t) *reinterpret_cast<const uint16_t*>(p1 + 2 * lid) |
                                     ((uint32_t) *reinterpret_cast<const uint16_t*>(p1 + 2 * lid + 8) << 16)) ^
                                    0x80808080u;
                uint32_t kf[4];
                kf[0] = v_expand2(w0, 0x4140u, sc0);
                kf[1] = v_expand2(w1, 0x4140u, sc1);
                kf[2] = v_expand2(w0, 0x4342u, sc0);
                kf[3] = v_expand2(w1, 0x4342u, sc1);
                mma_16816(sq[k & 3], kf, qf[k][0], qf[k][1]);
            }
        }
        float sc[4];
#pragma unroll
        for (int j = 0; j < 4; ++j) sc[j] = (sq[0][j] + sq[1][j]) + (sq[2][j] + sq[3][j]);

        __syncwarp();
        if (has_next) v_stage_i8_warp(next_rows, pools.k_q, pools.k_scale, s.kr[warp], s.ks[warp], lane);
        cp_async_commit();

        float al0, al1;
        uint32_t pb0, pb1;
        v_softmax_update(sc, cur_rows, gid, lid, m_run, l_run, al0, al1, pb0, pb1);
        if (!__all_sync(0xffffffffu, al0 == 1.0f && al1 == 1.0f)) {
#pragma unroll
            for (int n = 0; n < HD / 16; ++n) {
                acc[n][0] *= al0;
                acc[n][1] *= al1;
                acc[n][2] *= al0;
                acc[n][3] *= al1;
            }
        }

        cp_async_wait<1>();
        __syncwarp();
#pragma unroll
        for (int bi = 0; bi < 4; ++bi) {
            const __half2 s01 = __halves2half2(__ushort_as_half(s.vs[warp][key][bi]),
                                               __ushort_as_half(s.vs[warp][key + 1][bi]));
            const __half2 s89 = __halves2half2(__ushort_as_half(s.vs[warp][key + 8][bi]),
                                               __ushort_as_half(s.vs[warp][key + 9][bi]));
#pragma unroll
            for (int h = 0; h < 2; ++h) {
                const int m = 2 * bi + h;
                const int ch = 2 * m + g_lo;
                const int pc0 = ch ^ key;
                const int pc1 = ch ^ (key + 1);
                const uint32_t u0 = *reinterpret_cast<const uint32_t*>(&s.vr[warp][key][pc0 * 16 + g_off]) ^ 0x80808080u;
                const uint32_t u1 = *reinterpret_cast<const uint32_t*>(&s.vr[warp][key + 1][pc1 * 16 + g_off]) ^ 0x80808080u;
                const uint32_t u8 = *reinterpret_cast<const uint32_t*>(&s.vr[warp][key + 8][pc0 * 16 + g_off]) ^ 0x80808080u;
                const uint32_t u9 = *reinterpret_cast<const uint32_t*>(&s.vr[warp][key + 9][pc1 * 16 + g_off]) ^ 0x80808080u;
                const uint32_t a01 = __byte_perm(u0, u1, 0x5140u), a89 = __byte_perm(u8, u9, 0x5140u);
                uint32_t vf0[4] = {v_expand2(a01, 0x4140u, s01), v_expand2(a01, 0x4342u, s01),
                                   v_expand2(a89, 0x4140u, s89), v_expand2(a89, 0x4342u, s89)};
                mma_16816(acc[2 * m], vf0, pb0, pb1);
                const uint32_t b01 = __byte_perm(u0, u1, 0x7362u), b89 = __byte_perm(u8, u9, 0x7362u);
                uint32_t vf1[4] = {v_expand2(b01, 0x4140u, s01), v_expand2(b01, 0x4342u, s01),
                                   v_expand2(b89, 0x4140u, s89), v_expand2(b89, 0x4342u, s89)};
                mma_16816(acc[2 * m + 1], vf1, pb0, pb1);
            }
        }
        __syncwarp();
        if (has_next) v_stage_i8_warp(next_rows, pools.v_q, pools.v_scale, s.vr[warp], s.vs[warp], lane);
        cp_async_commit();
        cur_rows = next_rows;
    }
#pragma unroll
    for (int o = 4; o <= 16; o <<= 1) {
        l_run[0] += __shfl_xor_sync(0xffffffffu, l_run[0], o);
        l_run[1] += __shfl_xor_sync(0xffffffffu, l_run[1], o);
    }
}

__device__ __forceinline__ void v_store_warp1_cb(VCombine4& cb, const float (&acc)[HD / 16][4],
                                                 const float (&m_run)[2], const float (&l_run)[2], int lane, int gid,
                                                 int lid) {
#pragma unroll
    for (int n = 0; n < HD / 16; ++n) {
        cb.acc[n][0][lane] = make_float2(acc[n][0], acc[n][1]);
        cb.acc[n][1][lane] = make_float2(acc[n][2], acc[n][3]);
    }
    if (gid == 0) {
        cb.m[2 * lid] = m_run[0]; cb.m[2 * lid + 1] = m_run[1];
        cb.l[2 * lid] = l_run[0]; cb.l[2 * lid + 1] = l_run[1];
    }
}

template <bool SEG>
__global__ void __launch_bounds__(64, 4) verify_attn_i8(AttnArgs a) {
    if constexpr (G == 8) {
        extern __shared__ __align__(16) unsigned char smem_raw[];
        VSmemI8Direct& sm = *reinterpret_cast<VSmemI8Direct*>(smem_raw);
        pdl_launch_dependents();
        pdl_wait();
        const int span = blockIdx.x, kvh = blockIdx.y, z = blockIdx.z;
        const int t = threadIdx.x, lane = t & 31, warp = t >> 5, gid = lane >> 2, lid = lane & 3;
        if constexpr (SEG) {
            if (a.tab.rows[z].slot < 0) return;
        }
        const int32_t* st = a.steps + (size_t) z * kStepCount;
        const int n_ids = __ldg(st + kStepWidth);
        const bool is_prefix = (n_ids == __ldg(st + kStepNKv));
        const int fork_cell = v_fork_cell<SEG>(st, n_ids, is_prefix);
        const int e0 = span * VSPAN;
        if (e0 >= n_ids) return;
        const QsaAttnPools pools = SEG ? a.tab.slots[a.tab.rows[z].slot].pools() : a.p;
        const int32_t* ids = a.ids + (size_t) z * a.cap;

        int cur_rows = v_load_row(a, pools, ids, n_ids, is_prefix, fork_cell, kvh, e0 + warp * 16, lane);
        v_stage_i8_warp(cur_rows, pools.k_q, pools.k_scale, sm.s.kr[warp], sm.s.ks[warp], lane);
        cp_async_commit();
        v_stage_i8_warp(cur_rows, pools.v_q, pools.v_scale, sm.s.vr[warp], sm.s.vs[warp], lane);
        cp_async_commit();

        uint32_t qf[HD / 16][2];
        v_load_qf(a, z, kvh, gid, lid, qf);

        float acc[HD / 16][4], m_run[2], l_run[2];
        v_span_i8(a, pools, ids, n_ids, is_prefix, fork_cell, kvh, e0, false, cur_rows, qf, sm.s, warp, lane, acc, m_run, l_run);
        cp_async_wait<0>();

        __syncthreads();
        if (warp == 1) v_store_warp1_cb(sm.cb, acc, m_run, l_run, lane, gid, lid);
        __syncthreads();
        if (warp != 0) return;

        float mc[2], lc[2], w0[2], w1[2];
        v_combine_warp_weights(sm.cb, m_run, l_run, lid, mc, lc, w0, w1);
        float* part_acc = a.scratch + (size_t) z * (size_t) a.stride;
        float* part_m = part_acc + (size_t) a.n_chunks * a.n_kv_heads * G * HD;
        float* part_l = part_m + (size_t) a.n_chunks * a.n_kv_heads * G;
        const int slot = kvh * a.n_chunks + span;
        float* pa = part_acc + (size_t) slot * G * HD;
#pragma unroll
        for (int m = 0; m < HD / 32; ++m) {
            const float2 a01 = sm.cb.acc[2 * m][0][lane], a23 = sm.cb.acc[2 * m][1][lane];
            const float2 b01 = sm.cb.acc[2 * m + 1][0][lane], b23 = sm.cb.acc[2 * m + 1][1][lane];
            const int d0 = 32 * m + 4 * gid;
            *reinterpret_cast<float4*>(pa + (2 * lid) * HD + d0) = make_float4(
                fmaf(a01.x, w1[0], __fmul_rn(acc[2 * m][0], w0[0])),
                fmaf(a23.x, w1[0], __fmul_rn(acc[2 * m][2], w0[0])),
                fmaf(b01.x, w1[0], __fmul_rn(acc[2 * m + 1][0], w0[0])),
                fmaf(b23.x, w1[0], __fmul_rn(acc[2 * m + 1][2], w0[0])));
            *reinterpret_cast<float4*>(pa + (2 * lid + 1) * HD + d0) = make_float4(
                fmaf(a01.y, w1[1], __fmul_rn(acc[2 * m][1], w0[1])),
                fmaf(a23.y, w1[1], __fmul_rn(acc[2 * m][3], w0[1])),
                fmaf(b01.y, w1[1], __fmul_rn(acc[2 * m + 1][1], w0[1])),
                fmaf(b23.y, w1[1], __fmul_rn(acc[2 * m + 1][3], w0[1])));
        }
        if (gid == 0) {
            part_m[slot * G + 2 * lid] = mc[0];
            part_m[slot * G + 2 * lid + 1] = mc[1];
            part_l[slot * G + 2 * lid] = lc[0];
            part_l[slot * G + 2 * lid + 1] = lc[1];
        }
    }
}

template <bool SEG, bool ROT>
__global__ void __launch_bounds__(64, 4) verify_attn_i8_fused(AttnArgs a) {
    if constexpr (G == 8) {
        extern __shared__ __align__(16) unsigned char smem_raw[];
        VSmemI8Fused& sm = *reinterpret_cast<VSmemI8Fused*>(smem_raw);
        pdl_launch_dependents();
        pdl_wait();
        const int z = blockIdx.x, kvh = blockIdx.y;
        const int t = threadIdx.x, lane = t & 31, warp = t >> 5, gid = lane >> 2, lid = lane & 3;
        if constexpr (SEG) {
            if (a.tab.rows[z].slot < 0) return;
        }
        const int32_t* st = a.steps + (size_t) z * kStepCount;
        const int n_ids = __ldg(st + kStepWidth);
        const bool is_prefix = (n_ids == __ldg(st + kStepNKv));
        const int fork_cell = v_fork_cell<SEG>(st, n_ids, is_prefix);
        const int nc = min(a.n_chunks, (n_ids + VSPAN - 1) / VSPAN);
        const QsaAttnPools pools = SEG ? a.tab.slots[a.tab.rows[z].slot].pools() : a.p;
        const int32_t* ids = a.ids + (size_t) z * a.cap;

        v_zero_tot_hi(sm.tot_hi, t);
        int cur_rows = -1;
        uint32_t qf[HD / 16][2];
        if (nc > 0) {
            cur_rows = v_load_row(a, pools, ids, n_ids, is_prefix, fork_cell, kvh, warp * 16, lane);
            v_stage_i8_warp(cur_rows, pools.k_q, pools.k_scale, sm.s.kr[warp], sm.s.ks[warp], lane);
            cp_async_commit();
            v_stage_i8_warp(cur_rows, pools.v_q, pools.v_scale, sm.s.vr[warp], sm.s.vs[warp], lane);
            cp_async_commit();
            v_load_qf(a, z, kvh, gid, lid, qf);
        }

        float tot_lo[HD / 32][4];
#pragma unroll
        for (int n = 0; n < HD / 32; ++n) tot_lo[n][0] = tot_lo[n][1] = tot_lo[n][2] = tot_lo[n][3] = 0.0f;
        float tot_m[2] = {-INFINITY, -INFINITY}, tot_l[2] = {0.0f, 0.0f};

#pragma unroll 1
        for (int span = 0; span < nc; ++span) {
            const bool more_spans = span + 1 < nc;
            float acc[HD / 16][4], m_run[2], l_run[2];
            v_span_i8(a, pools, ids, n_ids, is_prefix, fork_cell, kvh, span * VSPAN, more_spans, cur_rows, qf, sm.s, warp, lane,
                      acc, m_run, l_run);
            v_fold_span_hybrid(sm.cb, sm.tot_hi, acc, m_run, l_run, tot_lo, tot_m, tot_l, warp, lane, gid, lid, more_spans);
        }
        if (nc > 0) cp_async_wait<0>();
        __syncthreads();
        if (warp == 0) {
#pragma unroll
            for (int m = 0; m < HD / 64; ++m) {
                const int d0 = 32 * m + 4 * gid;
                *reinterpret_cast<float4*>(&sm.tot.acc[2 * lid][d0]) =
                    make_float4(tot_lo[2 * m][0], tot_lo[2 * m][2], tot_lo[2 * m + 1][0], tot_lo[2 * m + 1][2]);
                *reinterpret_cast<float4*>(&sm.tot.acc[2 * lid + 1][d0]) =
                    make_float4(tot_lo[2 * m][1], tot_lo[2 * m][3], tot_lo[2 * m + 1][1], tot_lo[2 * m + 1][3]);
            }
#pragma unroll
            for (int m = 0; m < HD / 64; ++m) {
                const float2 a01 = sm.tot_hi.acc[2 * m][0][lane], a23 = sm.tot_hi.acc[2 * m][1][lane];
                const float2 b01 = sm.tot_hi.acc[2 * m + 1][0][lane], b23 = sm.tot_hi.acc[2 * m + 1][1][lane];
                const int d0 = HD / 2 + 32 * m + 4 * gid;
                *reinterpret_cast<float4*>(&sm.tot.acc[2 * lid][d0]) = make_float4(a01.x, a23.x, b01.x, b23.x);
                *reinterpret_cast<float4*>(&sm.tot.acc[2 * lid + 1][d0]) = make_float4(a01.y, a23.y, b01.y, b23.y);
            }
            if (gid == 0) {
                sm.tot.l[2 * lid] = tot_l[0];
                sm.tot.l[2 * lid + 1] = tot_l[1];
            }
        }
        __syncthreads();
        v_fused_epilogue<ROT>(a, sm.tot, z, kvh, warp, lane);
    }
}

// ---- NVFP4 direct-from-SMEM tile & span bodies (64 threads, 2 warps) ----
__device__ __forceinline__ void v_stage_nv4_warp(int rows, const uint8_t* src4, unsigned char* dst_base, int lane) {
#pragma unroll
    for (int j = 0; j < 5; ++j) {
        const int idx = j * 32 + lane;
        const int k = (min(idx, 143) * 7282) >> 16;
        const int r = __shfl_sync(0xffffffffu, rows, k);
        if (idx < 144) {
            const int pc = idx - k * 9;
            const bool ok = r >= 0;
            cp_async16_ca_zfill(dst_base + k * NV4_ROWB + pc * 16,
                                src4 + (ok ? (size_t) r * NV4_ROWB + pc * 16 : 0), ok);
        }
    }
}

__device__ __forceinline__ void v_span_nvfp4(const AttnArgs& a, const QsaAttnPools& pools, const int32_t* ids,
                                             int n_ids, bool is_prefix, int fork_cell, int kvh, int e0, bool has_next_span,
                                             int& cur_rows, const uint32_t (&qf)[HD / 16][2], VSmem4Tiles& s, int warp,
                                             int lane, float (&acc)[HD / 16][4], float (&m_run)[2], float (&l_run)[2]) {
    const int gid = lane >> 2, lid = lane & 3;
#pragma unroll
    for (int n = 0; n < HD / 16; ++n) acc[n][0] = acc[n][1] = acc[n][2] = acc[n][3] = 0.0f;
    m_run[0] = m_run[1] = -INFINITY;
    l_run[0] = l_run[1] = 0.0f;

    const int ntiles = min(VTPS, (n_ids - e0 + VT - 1) / VT);
    for (int tile = 0; tile < ntiles; ++tile) {
        const bool more_in_span = tile + 1 < ntiles;
        const bool has_next = more_in_span || has_next_span;
        const int next_e0 = more_in_span ? (e0 + (tile + 1) * VT) : (e0 + VSPAN);
        const int next_rows = has_next ? v_load_row(a, pools, ids, n_ids, is_prefix, fork_cell, kvh, next_e0 + warp * 16, lane) : -1;
        cp_async_wait<1>();
        __syncwarp();
        float sq[4][4] = {};
        const unsigned char* kbase = s.kr[warp];
        const int k_off = 2 + 2 * lid;
#pragma unroll
        for (int bi = 0; bi < 8; ++bi) {
            const unsigned char* r0 = kbase + gid * NV4_ROWB + 18 * bi;
            const unsigned char* r1 = kbase + (gid + 8) * NV4_ROWB + 18 * bi;
            const __half2 sp0 = nv4_scale_pair(*reinterpret_cast<const uint16_t*>(r0));
            const __half2 sp1 = nv4_scale_pair(*reinterpret_cast<const uint16_t*>(r1));
            const uint32_t w0 = *reinterpret_cast<const uint16_t*>(r0 + k_off) |
                                ((uint32_t) *reinterpret_cast<const uint16_t*>(r0 + k_off + 8) << 16);
            const uint32_t w1 = *reinterpret_cast<const uint16_t*>(r1 + k_off) |
                                ((uint32_t) *reinterpret_cast<const uint16_t*>(r1 + k_off + 8) << 16);
            uint32_t d0[4], d1[4];
            e2m1x8_f16x2(w0, d0);
            e2m1x8_f16x2(w1, d1);
#pragma unroll
            for (int h = 0; h < 2; ++h) {
                const uint32_t sel = h == 0 ? 0x5410u : 0x7632u;
                const __half2 sc0 = h == 0 ? __low2half2(sp0) : __high2half2(sp0);
                const __half2 sc1 = h == 0 ? __low2half2(sp1) : __high2half2(sp1);
                uint32_t kf[4];
                kf[0] = hmul2_u32_d(__byte_perm(d0[0], d0[1], sel), sc0);
                kf[1] = hmul2_u32_d(__byte_perm(d1[0], d1[1], sel), sc1);
                kf[2] = hmul2_u32_d(__byte_perm(d0[2], d0[3], sel), sc0);
                kf[3] = hmul2_u32_d(__byte_perm(d1[2], d1[3], sel), sc1);
                mma_16816(sq[(2 * bi + h) & 3], kf, qf[2 * bi + h][0], qf[2 * bi + h][1]);
            }
        }
        float sc[4];
#pragma unroll
        for (int j = 0; j < 4; ++j) sc[j] = (sq[0][j] + sq[1][j]) + (sq[2][j] + sq[3][j]);

        __syncwarp();
        if (has_next) v_stage_nv4_warp(next_rows, pools.k_q4, s.kr[warp], lane);
        cp_async_commit();

        float al0, al1;
        uint32_t pb0, pb1;
        v_softmax_update(sc, cur_rows, gid, lid, m_run, l_run, al0, al1, pb0, pb1);
        if (!__all_sync(0xffffffffu, al0 == 1.0f && al1 == 1.0f)) {
#pragma unroll
            for (int n = 0; n < HD / 16; ++n) {
                acc[n][0] *= al0;
                acc[n][1] *= al1;
                acc[n][2] *= al0;
                acc[n][3] *= al1;
            }
        }

        cp_async_wait<1>();
        __syncwarp();
        const unsigned char* vbase = s.vr[warp];
        const int key = 2 * lid, v_off = 2 + 2 * gid;
#pragma unroll
        for (int bi = 0; bi < 8; ++bi) {
            const unsigned char* p0p = vbase + key * NV4_ROWB + 18 * bi;
            const unsigned char* p1p = vbase + (key + 1) * NV4_ROWB + 18 * bi;
            const unsigned char* p8p = vbase + (key + 8) * NV4_ROWB + 18 * bi;
            const unsigned char* p9p = vbase + (key + 9) * NV4_ROWB + 18 * bi;
            const __half2 hsp0 = nv4_scale_pair(*reinterpret_cast<const uint16_t*>(p0p));
            const __half2 hsp1 = nv4_scale_pair(*reinterpret_cast<const uint16_t*>(p1p));
            const __half2 hsp8 = nv4_scale_pair(*reinterpret_cast<const uint16_t*>(p8p));
            const __half2 hsp9 = nv4_scale_pair(*reinterpret_cast<const uint16_t*>(p9p));
            const uint32_t sp0 = *reinterpret_cast<const uint32_t*>(&hsp0);
            const uint32_t sp1 = *reinterpret_cast<const uint32_t*>(&hsp1);
            const uint32_t sp8 = *reinterpret_cast<const uint32_t*>(&hsp8);
            const uint32_t sp9 = *reinterpret_cast<const uint32_t*>(&hsp9);
            const uint32_t r0 = *reinterpret_cast<const uint16_t*>(p0p + v_off);
            const uint32_t r1 = *reinterpret_cast<const uint16_t*>(p1p + v_off);
            const uint32_t r2 = *reinterpret_cast<const uint16_t*>(p8p + v_off);
            const uint32_t r3 = *reinterpret_cast<const uint16_t*>(p9p + v_off);
            uint32_t d0[4], d1[4];
            e2m1x8_f16x2(r0 | (r1 << 16), d0);
            e2m1x8_f16x2(r2 | (r3 << 16), d1);
#pragma unroll
            for (int h = 0; h < 2; ++h) {
                const uint32_t sel = h == 0 ? 0x5410u : 0x7632u;
                const uint32_t s01_u = __byte_perm(sp0, sp1, sel), s89_u = __byte_perm(sp8, sp9, sel);
                const __half2 s01 = *reinterpret_cast<const __half2*>(&s01_u);
                const __half2 s89 = *reinterpret_cast<const __half2*>(&s89_u);
                uint32_t vf[4];
                vf[0] = hmul2_u32_d(__byte_perm(d0[0], d0[2], sel), s01);
                vf[1] = hmul2_u32_d(__byte_perm(d0[1], d0[3], sel), s01);
                vf[2] = hmul2_u32_d(__byte_perm(d1[0], d1[2], sel), s89);
                vf[3] = hmul2_u32_d(__byte_perm(d1[1], d1[3], sel), s89);
                mma_16816(acc[2 * bi + h], vf, pb0, pb1);
            }
        }
        __syncwarp();
        if (has_next) v_stage_nv4_warp(next_rows, pools.v_q4, s.vr[warp], lane);
        cp_async_commit();
        cur_rows = next_rows;
    }
#pragma unroll
    for (int o = 4; o <= 16; o <<= 1) {
        l_run[0] += __shfl_xor_sync(0xffffffffu, l_run[0], o);
        l_run[1] += __shfl_xor_sync(0xffffffffu, l_run[1], o);
    }
}

template <bool SEG>
__global__ void __launch_bounds__(64) verify_attn_nvfp4(AttnArgs a) {
    if constexpr (G == 8) {
        extern __shared__ __align__(16) unsigned char smem_raw[];
        VSmem4Direct& sm = *reinterpret_cast<VSmem4Direct*>(smem_raw);
        pdl_launch_dependents();
        pdl_wait();
        const int span = blockIdx.x, kvh = blockIdx.y, z = blockIdx.z;
        const int t = threadIdx.x, lane = t & 31, warp = t >> 5, gid = lane >> 2, lid = lane & 3;
        if constexpr (SEG) {
            if (a.tab.rows[z].slot < 0) return;
        }
        const int32_t* st = a.steps + (size_t) z * kStepCount;
        const int n_ids = __ldg(st + kStepWidth);
        const bool is_prefix = (n_ids == __ldg(st + kStepNKv));
        const int fork_cell = v_fork_cell<SEG>(st, n_ids, is_prefix);
        const int e0 = span * VSPAN;
        if (e0 >= n_ids) return;
        const QsaAttnPools pools = SEG ? a.tab.slots[a.tab.rows[z].slot].pools() : a.p;
        const int32_t* ids = a.ids + (size_t) z * a.cap;

        int cur_rows = v_load_row(a, pools, ids, n_ids, is_prefix, fork_cell, kvh, e0 + warp * 16, lane);
        v_stage_nv4_warp(cur_rows, pools.k_q4, sm.s.kr[warp], lane);
        cp_async_commit();
        v_stage_nv4_warp(cur_rows, pools.v_q4, sm.s.vr[warp], lane);
        cp_async_commit();

        uint32_t qf[HD / 16][2];
        v_load_qf(a, z, kvh, gid, lid, qf);

        float acc[HD / 16][4], m_run[2], l_run[2];
        v_span_nvfp4(a, pools, ids, n_ids, is_prefix, fork_cell, kvh, e0, false, cur_rows, qf, sm.s, warp, lane, acc, m_run, l_run);
        cp_async_wait<0>();

        __syncthreads();
        if (warp == 1) v_store_warp1_cb(sm.cb, acc, m_run, l_run, lane, gid, lid);
        __syncthreads();
        if (warp != 0) return;

        float mc[2], lc[2], w0[2], w1[2];
        v_combine_warp_weights(sm.cb, m_run, l_run, lid, mc, lc, w0, w1);
        float* part_acc = a.scratch + (size_t) z * (size_t) a.stride;
        float* part_m = part_acc + (size_t) a.n_chunks * a.n_kv_heads * G * HD;
        float* part_l = part_m + (size_t) a.n_chunks * a.n_kv_heads * G;
        const int slot = kvh * a.n_chunks + span;
        float* pa = part_acc + (size_t) slot * G * HD;
#pragma unroll
        for (int n = 0; n < HD / 16; ++n) {
            const float2 a01 = sm.cb.acc[n][0][lane];
            const float2 a23 = sm.cb.acc[n][1][lane];
            const int d0 = 16 * n + 2 * gid;
            *reinterpret_cast<float2*>(pa + (2 * lid) * HD + d0) = make_float2(
                fmaf(a01.x, w1[0], __fmul_rn(acc[n][0], w0[0])),
                fmaf(a23.x, w1[0], __fmul_rn(acc[n][2], w0[0])));
            *reinterpret_cast<float2*>(pa + (2 * lid + 1) * HD + d0) = make_float2(
                fmaf(a01.y, w1[1], __fmul_rn(acc[n][1], w0[1])),
                fmaf(a23.y, w1[1], __fmul_rn(acc[n][3], w0[1])));
        }
        if (gid == 0) {
            part_m[slot * G + 2 * lid] = mc[0];
            part_m[slot * G + 2 * lid + 1] = mc[1];
            part_l[slot * G + 2 * lid] = lc[0];
            part_l[slot * G + 2 * lid + 1] = lc[1];
        }
    }
}

template <bool SEG, bool ROT>
__global__ void __launch_bounds__(64, 4) verify_attn_nvfp4_fused(AttnArgs a) {
    if constexpr (G == 8) {
        extern __shared__ __align__(16) unsigned char smem_raw[];
        VSmem4Fused& sm = *reinterpret_cast<VSmem4Fused*>(smem_raw);
        pdl_launch_dependents();
        pdl_wait();
        const int z = blockIdx.x, kvh = blockIdx.y;
        const int t = threadIdx.x, lane = t & 31, warp = t >> 5, gid = lane >> 2, lid = lane & 3;
        if constexpr (SEG) {
            if (a.tab.rows[z].slot < 0) return;
        }
        const int32_t* st = a.steps + (size_t) z * kStepCount;
        const int n_ids = __ldg(st + kStepWidth);
        const bool is_prefix = (n_ids == __ldg(st + kStepNKv));
        const int fork_cell = v_fork_cell<SEG>(st, n_ids, is_prefix);
        const int nc = min(a.n_chunks, (n_ids + VSPAN - 1) / VSPAN);
        const QsaAttnPools pools = SEG ? a.tab.slots[a.tab.rows[z].slot].pools() : a.p;
        const int32_t* ids = a.ids + (size_t) z * a.cap;

        v_zero_tot_hi(sm.tot_hi, t);
        int cur_rows = -1;
        uint32_t qf[HD / 16][2];
        if (nc > 0) {
            cur_rows = v_load_row(a, pools, ids, n_ids, is_prefix, fork_cell, kvh, warp * 16, lane);
            v_stage_nv4_warp(cur_rows, pools.k_q4, sm.s.kr[warp], lane);
            cp_async_commit();
            v_stage_nv4_warp(cur_rows, pools.v_q4, sm.s.vr[warp], lane);
            cp_async_commit();
            v_load_qf(a, z, kvh, gid, lid, qf);
        }

        float tot_lo[HD / 32][4];
#pragma unroll
        for (int n = 0; n < HD / 32; ++n) tot_lo[n][0] = tot_lo[n][1] = tot_lo[n][2] = tot_lo[n][3] = 0.0f;
        float tot_m[2] = {-INFINITY, -INFINITY}, tot_l[2] = {0.0f, 0.0f};

#pragma unroll 1
        for (int span = 0; span < nc; ++span) {
            const bool more_spans = span + 1 < nc;
            float acc[HD / 16][4], m_run[2], l_run[2];
            v_span_nvfp4(a, pools, ids, n_ids, is_prefix, fork_cell, kvh, span * VSPAN, more_spans, cur_rows, qf, sm.s, warp, lane,
                         acc, m_run, l_run);
            v_fold_span_hybrid(sm.cb, sm.tot_hi, acc, m_run, l_run, tot_lo, tot_m, tot_l, warp, lane, gid, lid, more_spans);
        }
        if (nc > 0) cp_async_wait<0>();
        __syncthreads();
        if (warp == 0) {
#pragma unroll
            for (int n = 0; n < HD / 32; ++n) {
                const int d0 = 16 * n + 2 * gid;
                *reinterpret_cast<float2*>(&sm.tot.acc[2 * lid][d0]) = make_float2(tot_lo[n][0], tot_lo[n][2]);
                *reinterpret_cast<float2*>(&sm.tot.acc[2 * lid + 1][d0]) = make_float2(tot_lo[n][1], tot_lo[n][3]);
            }
#pragma unroll
            for (int n = 0; n < HD / 32; ++n) {
                const float2 a01 = sm.tot_hi.acc[n][0][lane], a23 = sm.tot_hi.acc[n][1][lane];
                const int d0 = HD / 2 + 16 * n + 2 * gid;
                *reinterpret_cast<float2*>(&sm.tot.acc[2 * lid][d0]) = make_float2(a01.x, a23.x);
                *reinterpret_cast<float2*>(&sm.tot.acc[2 * lid + 1][d0]) = make_float2(a01.y, a23.y);
            }
            if (gid == 0) {
                sm.tot.l[2 * lid] = tot_l[0];
                sm.tot.l[2 * lid + 1] = tot_l[1];
            }
        }
        __syncthreads();
        v_fused_epilogue<ROT>(a, sm.tot, z, kvh, warp, lane);
    }
}

// One query head of one row: canonical left-fold of verify_attn's span chunks in ascending order (log2 domain).
template <bool ROT>
__global__ void __launch_bounds__(THREADS) verify_attn_merge(AttnArgs a) {
    extern __shared__ __align__(16) float msm[];
    float* s_m = msm;
    float* s_l = msm + a.n_chunks;
    pdl_launch_dependents();
    pdl_wait();
    const int h = blockIdx.x, qi = blockIdx.y, d = threadIdx.x;
    const float* part_acc = a.scratch + (size_t) qi * (size_t) a.stride;
    const float* part_m = part_acc + (size_t) a.n_chunks * a.n_kv_heads * G * HD;
    const float* part_l = part_m + (size_t) a.n_chunks * a.n_kv_heads * G;
    const int n_ids = __ldg(a.steps + (size_t) qi * kStepCount + kStepWidth);
    const int nc = min(a.n_chunks, (n_ids + VSPAN - 1) / VSPAN);
    const int kvh = h / G, hl = h % G;
    for (int c = d; c < nc; c += THREADS) {
        const int slot = kvh * a.n_chunks + c;
        s_m[c] = part_m[slot * G + hl];
        s_l[c] = part_l[slot * G + hl];
    }
    constexpr int PRE = 18;
    const float* pa = part_acc + ((size_t) (kvh * a.n_chunks) * G + hl) * HD + d;
    const size_t cs = (size_t) G * HD;
    float xp[PRE];
#pragma unroll
    for (int j = 0; j < PRE; ++j) xp[j] = j < nc ? pa[(size_t) j * cs] : 0.0f;
    __syncthreads();
    float tot_m = -INFINITY, tot_l = 0.0f, acc = 0.0f;
#pragma unroll
    for (int j = 0; j < PRE; ++j) {
        if (j >= nc) break;
        float u0, u1;
        if (v_fold_step(tot_m, tot_l, s_m[j], s_l[j], u0, u1)) acc = v_fold_val(acc, xp[j], u0, u1);
    }
    for (int c = PRE; c < nc; ++c) {
        float u0, u1;
        if (v_fold_step(tot_m, tot_l, s_m[c], s_l[c], u0, u1)) acc = v_fold_val(acc, pa[(size_t) c * cs], u0, u1);
    }
    const int n_head = a.n_kv_heads * G;
    float o = tot_l > 0.0f ? acc / tot_l : 0.0f;
    if constexpr (ROT) {   // rotated pools: the merged head is in the rotated domain, turned back as attn_merge_dev does
        __shared__ float xs[HD];
        const int lane = d & 31;
        xs[d] = basalt::kernels::fwht256_lane_bits(o, lane, 0.0625f);
        __syncthreads();
        float reg[8];
#pragma unroll
        for (int j = 0; j < 8; ++j) reg[j] = xs[j * 32 + lane];
        basalt::kernels::fwht256_high_bits(reg);
        o = reg[d >> 5];
    }
    a.attn[((size_t) qi * n_head + h) * HD + d] = o;
    if (a.attn_gated != nullptr) {
        const float raw = a.q_full[((size_t) qi * n_head + h) * 2 * HD + HD + d];
        const float gv = gate_fast(o, raw);
        a.attn_gated[((size_t) qi * n_head + h) * HD + d] = gv;
        if (a.xq != nullptr) q8_1_store_fm(gv, static_cast<Q81Fm*>(a.xq), (((size_t) qi * n_head + h) * HD + d) / 32, d & 31);
    }
}

bool a16(const void* p) { return ((uintptr_t) p & 15) == 0; }
int kv_mode_of(const QsaAttnPools& p) {
    if (p.k_q4 != nullptr || p.v_q4 != nullptr)   // NVFP4 packed blocks, decoded directly into MMA fragments
        return (p.k_q4 != nullptr && p.v_q4 != nullptr && p.kv_fp4 && a16(p.k_q4) && a16(p.v_q4) &&
                ((uintptr_t) p.k_q4 & 7) == 0) ? 6 : -1;
    if (p.k_q != nullptr)
        return (p.v_q != nullptr && p.k_scale != nullptr && p.v_scale != nullptr && a16(p.k_q) && a16(p.v_q) &&
                ((uintptr_t) p.k_scale & 7) == 0 && ((uintptr_t) p.v_scale & 7) == 0) ? 1 : -1;
    return (p.k_pool != nullptr && p.v_pool != nullptr && a16(p.k_pool) && a16(p.v_pool)) ? 0 : -1;
}
// the dynamic shared memory opt-in, once per device
template <int MODE> void opt_in(void (*kernel)(AttnArgs), size_t bytes) {
    static std::atomic<bool> done[64];
    const int dev = opt_in_device("qsa_dec_attn");
    if (!done[dev].load(std::memory_order_acquire)) {
        opt_in_check(cudaFuncSetAttribute(kernel, cudaFuncAttributeMaxDynamicSharedMemorySize, (int) bytes), "qsa_dec_attn");
        cudaFuncSetAttribute(kernel, cudaFuncAttributePreferredSharedMemoryCarveout, 100);   // a hint
        done[dev].store(true, std::memory_order_release);
    }
}
template <int KIND> void opt_in_merge(void (*kernel)(AttnArgs), size_t bytes) {
    if (bytes <= 48 * 1024) return;
    static std::atomic<size_t> cap_set[64];
    const int dev = opt_in_device("qsa_dec_attn");
    if (bytes > cap_set[dev].load(std::memory_order_acquire)) {
        std::lock_guard<std::mutex> lk(opt_in_mutex());
        if (bytes > cap_set[dev].load(std::memory_order_relaxed)) {
            opt_in_check(cudaFuncSetAttribute(kernel, cudaFuncAttributeMaxDynamicSharedMemorySize, (int) bytes),
                         "qsa_dec_attn");
            cap_set[dev].store(bytes, std::memory_order_release);
        }
    }
}
template <int KIND> void opt_in_carveout(void (*kernel)(AttnArgs)) {
    static std::atomic<bool> done[64];
    const int dev = opt_in_device("qsa_dec_attn");
    if (!done[dev].load(std::memory_order_acquire)) {
        cudaFuncSetAttribute(kernel, cudaFuncAttributePreferredSharedMemoryCarveout, 100);   // a hint for 4 CTAs/SM
        done[dev].store(true, std::memory_order_release);
    }
}

template <bool SEG, bool FP4 = false> void verify_attn_launch(AttnArgs a, int n_rows, cudaStream_t st, void* merge_after) {
    a.n_chunks = v_spans(a.cap);
    const int sms = cuda_launch::device_sms(st);
    const int n_ctas = n_rows * a.n_kv_heads;
    const bool use_fused = (merge_after == nullptr) && (FP4 || !a.rot) && (sms > 0) && (n_ctas >= 2 * sms);
    if (use_fused) {
        const dim3 grid((unsigned) n_rows, (unsigned) a.n_kv_heads);
        if constexpr (FP4) {
            constexpr size_t bytes = sizeof(VSmem4Fused);
            if (a.rot) {
                opt_in_carveout<20 + SEG>(verify_attn_nvfp4_fused<SEG, true>);
                launch_pdl(verify_attn_nvfp4_fused<SEG, true>, grid, dim3(64), bytes, st, a);
            } else {
                opt_in_carveout<22 + SEG>(verify_attn_nvfp4_fused<SEG, false>);
                launch_pdl(verify_attn_nvfp4_fused<SEG, false>, grid, dim3(64), bytes, st, a);
            }
        } else {
            constexpr size_t bytes = sizeof(VSmemI8Fused);
            opt_in_carveout<24 + SEG>(verify_attn_i8_fused<SEG, false>);
            launch_pdl(verify_attn_i8_fused<SEG, false>, grid, dim3(64), bytes, st, a);
        }
        return;
    }
    const dim3 grid((unsigned) a.n_chunks, (unsigned) a.n_kv_heads, (unsigned) n_rows);
    if constexpr (FP4) {
        constexpr size_t bytes = sizeof(VSmem4Direct);
        launch_pdl(verify_attn_nvfp4<SEG>, grid, dim3(64), bytes, st, a);
    } else {
        constexpr size_t bytes = sizeof(VSmemI8Direct);
        opt_in_carveout<26 + SEG>(verify_attn_i8<SEG>);
        launch_pdl(verify_attn_i8<SEG>, grid, dim3(64), bytes, st, a);
    }
    if (merge_after != nullptr) cudaStreamWaitEvent(st, (cudaEvent_t) merge_after, 0);
    const size_t mbytes = (size_t) 2 * a.n_chunks * sizeof(float);
    if (a.rot) {
        opt_in_merge<12>(verify_attn_merge<true>, mbytes);
        launch_pdl(verify_attn_merge<true>, dim3((unsigned) (a.n_kv_heads * G), (unsigned) n_rows), dim3(THREADS), mbytes, st, a);
    } else {
        opt_in_merge<13>(verify_attn_merge<false>, mbytes);
        launch_pdl(verify_attn_merge<false>, dim3((unsigned) (a.n_kv_heads * G), (unsigned) n_rows), dim3(THREADS), mbytes, st, a);
    }
}

}  // namespace
}  // namespace Q4_NS
