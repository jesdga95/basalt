// src/models/qwen4exp/kernels/qsa_dec_attn_verify_helpers.inc - shared device helpers for qsa_dec_attn_body_verify.inc.
// Included inside qsa_dec_attn_body_verify.inc anonymous namespace.

__device__ __forceinline__ float v_ex2(float x) {
    float y;
    asm("ex2.approx.ftz.f32 %0, %1;\n" : "=f"(y) : "f"(x));
    return y;
}
__device__ __forceinline__ void cp_async16_ca_zfill(void* dst, const void* src, bool valid) {
    asm volatile("cp.async.ca.shared.global [%0], [%1], 16, %2;\n"
                 :: "r"((unsigned) __cvta_generic_to_shared(dst)), "l"(src), "r"(valid ? 16 : 0));
}
__device__ __forceinline__ void cp_async8_ca_zfill(void* dst, const void* src, bool valid) {
    asm volatile("cp.async.ca.shared.global [%0], [%1], 8, %2;\n"
                 :: "r"((unsigned) __cvta_generic_to_shared(dst)), "l"(src), "r"(valid ? 8 : 0));
}
__device__ __forceinline__ unsigned hmul2_u32_d(uint32_t a, __half2 b) {
    const __half2 r = __hmul2(*reinterpret_cast<const __half2*>(&a), b);
    return *reinterpret_cast<const unsigned*>(&r);
}
// Two offset-binary INT8 codes (already XORed with 0x80808080u) selected by byte-perm selector `sel`, scaled to fp16:
// bytes become exact halves 1024 + (code + 128), minus 1152 the code, then one rounding of the product.
__device__ __forceinline__ uint32_t v_expand2(uint32_t xored, unsigned sel, __half2 s2) {
    constexpr unsigned bias = 0x64806480u;
    const unsigned bits = __byte_perm(xored, 0x64646464u, sel);
    const __half2 codes = __hsub2(*reinterpret_cast<const __half2*>(&bits), *reinterpret_cast<const __half2*>(&bias));
    const __half2 value = __hmul2(codes, s2);
    return *reinterpret_cast<const unsigned*>(&value);
}

struct VCombine4 { alignas(8) float2 acc[HD / 16][2][32]; float m[G], l[G]; };
struct VCombineQuarter { alignas(8) float2 acc[HD / 64][2][32]; float m[G], l[G]; };
struct VTotHalf { alignas(16) float2 acc[HD / 32][2][32]; };
struct VTot { alignas(16) float acc[G][HD]; float l[G]; };
struct VSmemI8Tiles {
    alignas(16) int8_t kr[2][16][HD], vr[2][16][HD];
    alignas(16) uint16_t ks[2][16][NSC], vs[2][16][NSC];
};
struct VSmemI8Direct { union { VSmemI8Tiles s; VCombine4 cb; }; };
struct VSmemI8Fused {
    union { VSmemI8Tiles s; VTot tot; };
    VTotHalf tot_hi;      // high half of running span fold (n = 8..15); low half stays in warp 0's registers
    VCombineQuarter cb;   // disjoint from s so next-span cp.async overlaps warp combine (total 23,104 B -> 4 CTAs/SM)
};
struct VSmem4Tiles { alignas(16) unsigned char kr[2][16 * NV4_ROWB], vr[2][16 * NV4_ROWB]; };
struct VSmem4Direct { union { VSmem4Tiles s; VCombine4 cb; }; };
struct VSmem4Fused {
    union { VSmem4Tiles s; VTot tot; };
    VTotHalf tot_hi;
    VCombineQuarter cb;
};
static_assert(G != 8 || sizeof(VCombine4) <= sizeof(VSmemI8Tiles), "VSmemI8Direct: combine fits in staged tiles");
static_assert(G != 8 || sizeof(VCombine4) <= sizeof(VSmem4Tiles), "VSmem4Direct: combine fits in staged tiles");
static_assert(G != 8 || sizeof(VTot) <= sizeof(VSmemI8Tiles), "VSmemI8Fused: epilogue staging fits in tiles");
static_assert(G != 8 || sizeof(VTot) <= sizeof(VSmem4Tiles), "VSmem4Fused: epilogue staging fits in tiles");

__device__ __forceinline__ void v_load_qf(const AttnArgs& a, int row, int kvh, int gid, int lid,
                                          uint32_t (&qf)[HD / 16][2]) {
    const float* q = a.q + ((size_t) row * (a.n_kv_heads * G) + kvh * G + gid) * HD + 2 * lid;
#pragma unroll
    for (int k = 0; k < HD / 16; ++k) {
        const float2 x0 = *reinterpret_cast<const float2*>(q + 16 * k);
        const float2 x1 = *reinterpret_cast<const float2*>(q + 16 * k + 8);
        qf[k][0] = pack_h2(x0.x, x0.y);
        qf[k][1] = pack_h2(x1.x, x1.y);
    }
}

template <bool SEG>
__device__ __forceinline__ int v_fork_cell(const int32_t* st, int n_ids, bool is_prefix) {
    if constexpr (SEG) return -1;
    if (!is_prefix) return -1;
    const int cell = __ldg(st + kStepPos);
    return cell >= n_ids ? cell : -1;
}

__device__ __forceinline__ int v_load_row(const AttnArgs& a, const QsaAttnPools& pools, const int32_t* ids,
                                          int n_ids, bool is_prefix, int fork_cell, int kvh, int tile_base, int lane) {
    const int e = tile_base + (lane & 15);
    if (e >= n_ids) return -1;
    const int cell = is_prefix ? (fork_cell >= 0 && e == n_ids - 1 ? fork_cell : e) : __ldg(ids + e);
    const int page = pools.page_table[cell / a.page_size];
    return page >= 0 ? (page * a.n_kv_heads + kvh) * a.page_size + (cell % a.page_size) : -1;
}

__device__ __forceinline__ void v_softmax_update(const float (&sc)[4], int cur_rows, int gid, int lid,
                                                 float (&m_run)[2], float (&l_run)[2], float& al0, float& al1,
                                                 uint32_t& pb0, uint32_t& pb1) {
    constexpr float SL2 = 1.4426950408889634f / 16.0f;   // log2(e) / sqrt(head_dim)
    const float NEG = -INFINITY;
    const bool v0 = __shfl_sync(0xffffffffu, cur_rows, gid) >= 0;
    const bool v1 = __shfl_sync(0xffffffffu, cur_rows, gid + 8) >= 0;
    const float x0 = v0 ? sc[0] * SL2 : NEG, x1 = v0 ? sc[1] * SL2 : NEG;
    const float x2 = v1 ? sc[2] * SL2 : NEG, x3 = v1 ? sc[3] * SL2 : NEG;
    float mx0 = fmaxf(x0, x2), mx1 = fmaxf(x1, x3);
#pragma unroll
    for (int o = 4; o <= 16; o <<= 1) {
        mx0 = fmaxf(mx0, __shfl_xor_sync(0xffffffffu, mx0, o));
        mx1 = fmaxf(mx1, __shfl_xor_sync(0xffffffffu, mx1, o));
    }
    const float mn0 = fmaxf(m_run[0], mx0), mn1 = fmaxf(m_run[1], mx1);
    const float b0 = mn0 == NEG ? 0.0f : mn0, b1 = mn1 == NEG ? 0.0f : mn1;
    al0 = mn0 == NEG ? 1.0f : v_ex2(m_run[0] - mn0);
    al1 = mn1 == NEG ? 1.0f : v_ex2(m_run[1] - mn1);
    m_run[0] = mn0;
    m_run[1] = mn1;
    const float p0 = v_ex2(x0 - b0), p1 = v_ex2(x1 - b1), p2 = v_ex2(x2 - b0), p3 = v_ex2(x3 - b1);
    l_run[0] = fmaf(l_run[0], al0, p0 + p2);
    l_run[1] = fmaf(l_run[1], al1, p1 + p3);
    const uint32_t pk0 = pack_h2(p0, p1), pk1 = pack_h2(p2, p3);
    const int src = lid * 8 + gid / 2;
    const unsigned sel_p = (gid & 1) ? 0x7632 : 0x5410;
    pb0 = __byte_perm(__shfl_sync(0xffffffffu, pk0, src), __shfl_sync(0xffffffffu, pk0, src + 4), sel_p);
    pb1 = __byte_perm(__shfl_sync(0xffffffffu, pk1, src), __shfl_sync(0xffffffffu, pk1, src + 4), sel_p);
}

template <typename Cb>
__device__ __forceinline__ void v_combine_warp_weights(const Cb& cb, const float (&m_run)[2], const float (&l_run)[2],
                                                       int lid, float (&mc)[2], float (&lc)[2], float (&w0)[2],
                                                       float (&w1)[2]) {
#pragma unroll
    for (int j = 0; j < 2; ++j) {
        const float m1 = cb.m[2 * lid + j], l1 = cb.l[2 * lid + j];
        mc[j] = fmaxf(m_run[j], m1);
        w0[j] = l_run[j] > 0.0f ? v_ex2(m_run[j] - mc[j]) : 0.0f;
        w1[j] = l1 > 0.0f ? v_ex2(m1 - mc[j]) : 0.0f;
        lc[j] = fmaf(l1, w1[j], __fmul_rn(l_run[j], w0[j]));
    }
}

// Canonical sequential left-fold step of one span's partial (mc, lc) into running (tot_m, tot_l), shared between
// verify_attn_*_fused and verify_attn_merge so both paths produce identical bits.
__device__ __forceinline__ bool v_fold_step(float& tot_m, float& tot_l, float mc, float lc, float& u0, float& u1) {
    if (!(lc > 0.0f)) return false;
    const float mn = fmaxf(tot_m, mc);
    u0 = tot_l > 0.0f ? v_ex2(tot_m - mn) : 0.0f;
    u1 = v_ex2(mc - mn);
    tot_l = fmaf(lc, u1, __fmul_rn(tot_l, u0));
    tot_m = mn;
    return true;
}
__device__ __forceinline__ float v_fold_val(float tot_v, float span_v, float u0, float u1) {
    return fmaf(span_v, u1, __fmul_rn(tot_v, u0));
}

__device__ __forceinline__ void v_zero_tot_hi(VTotHalf& tot_hi, int t) {
    float4* dst = reinterpret_cast<float4*>(tot_hi.acc);
#pragma unroll
    for (int i = t; i < (int) (sizeof(VTotHalf) / sizeof(float4)); i += 64) dst[i] = make_float4(0.0f, 0.0f, 0.0f, 0.0f);
}

// Combine warp 1's span partial into warp 0's and fold into (tot_lo in regs, tot_hi in 4 KiB SMEM) in four 2 KiB
// quarters so VCombineQuarter stays disjoint from the staged K/V tiles and next-span cp.async overlaps this combine.
__device__ __forceinline__ void v_fold_span_hybrid(VCombineQuarter& cb, VTotHalf& tot_hi,
                                                   const float (&acc)[HD / 16][4], const float (&m_run)[2],
                                                   const float (&l_run)[2], float (&tot_lo)[HD / 32][4],
                                                   float (&tot_m)[2], float (&tot_l)[2], int warp, int lane, int gid,
                                                   int lid, bool has_more_spans) {
    float w0[2], w1[2], u0[2], u1[2];
    bool act0 = false, act1 = false;
#pragma unroll
    for (int q = 0; q < 4; ++q) {
        const int base = q * (HD / 64);
        if (warp == 1) {
#pragma unroll
            for (int i = 0; i < HD / 64; ++i) {
                cb.acc[i][0][lane] = make_float2(acc[base + i][0], acc[base + i][1]);
                cb.acc[i][1][lane] = make_float2(acc[base + i][2], acc[base + i][3]);
            }
            if (q == 0 && gid == 0) {
                cb.m[2 * lid] = m_run[0]; cb.m[2 * lid + 1] = m_run[1];
                cb.l[2 * lid] = l_run[0]; cb.l[2 * lid + 1] = l_run[1];
            }
        }
        __syncthreads();
        if (warp == 0) {
            if (q == 0) {
                float mc[2], lc[2];
                v_combine_warp_weights(cb, m_run, l_run, lid, mc, lc, w0, w1);
                act0 = v_fold_step(tot_m[0], tot_l[0], mc[0], lc[0], u0[0], u1[0]);
                act1 = v_fold_step(tot_m[1], tot_l[1], mc[1], lc[1], u0[1], u1[1]);
            }
            if (act0 || act1) {
#pragma unroll
                for (int i = 0; i < HD / 64; ++i) {
                    const int n = base + i;
                    const float2 a01 = cb.acc[i][0][lane], a23 = cb.acc[i][1][lane];
                    if (q < 2) {
                        if (act0) {
                            tot_lo[n][0] = v_fold_val(tot_lo[n][0], fmaf(a01.x, w1[0], __fmul_rn(acc[n][0], w0[0])), u0[0], u1[0]);
                            tot_lo[n][2] = v_fold_val(tot_lo[n][2], fmaf(a23.x, w1[0], __fmul_rn(acc[n][2], w0[0])), u0[0], u1[0]);
                        }
                        if (act1) {
                            tot_lo[n][1] = v_fold_val(tot_lo[n][1], fmaf(a01.y, w1[1], __fmul_rn(acc[n][1], w0[1])), u0[1], u1[1]);
                            tot_lo[n][3] = v_fold_val(tot_lo[n][3], fmaf(a23.y, w1[1], __fmul_rn(acc[n][3], w0[1])), u0[1], u1[1]);
                        }
                    } else {
                        const int hi = n - HD / 32;
                        float2 t01 = tot_hi.acc[hi][0][lane], t23 = tot_hi.acc[hi][1][lane];
                        if (act0) {
                            t01.x = v_fold_val(t01.x, fmaf(a01.x, w1[0], __fmul_rn(acc[n][0], w0[0])), u0[0], u1[0]);
                            t23.x = v_fold_val(t23.x, fmaf(a23.x, w1[0], __fmul_rn(acc[n][2], w0[0])), u0[0], u1[0]);
                        }
                        if (act1) {
                            t01.y = v_fold_val(t01.y, fmaf(a01.y, w1[1], __fmul_rn(acc[n][1], w0[1])), u0[1], u1[1]);
                            t23.y = v_fold_val(t23.y, fmaf(a23.y, w1[1], __fmul_rn(acc[n][3], w0[1])), u0[1], u1[1]);
                        }
                        tot_hi.acc[hi][0][lane] = t01;
                        tot_hi.acc[hi][1][lane] = t23;
                    }
                }
            }
        }
        if (q < 3 || has_more_spans) __syncthreads();
    }
}

// Final epilogue for fused single-CTA kernels (64 threads, 2 warps): each warp owns 4 of the G=8 query heads, one warp
// per head (32 lanes x 8 dims = 256).  Computes o = acc / L, optional inverse FWHT-256, optional gate_fast and q8_1.
template <bool ROT>
__device__ __forceinline__ void v_fused_epilogue(const AttnArgs& a, const VTot& tot, int row, int kvh, int warp,
                                                 int lane) {
    const int n_head = a.n_kv_heads * G;
    const size_t row_base = (size_t) row * n_head;
#pragma unroll 1
    for (int hi = 0; hi < G / 2; ++hi) {
        const int hl = warp * (G / 2) + hi;
        const int h = kvh * G + hl;
        const float L = tot.l[hl];
        float reg[8];
#pragma unroll
        for (int j = 0; j < 8; ++j) {
            const float v = tot.acc[hl][j * 32 + lane];
            reg[j] = L > 0.0f ? v / L : 0.0f;
        }
        if constexpr (ROT) basalt::kernels::fwht256_regs(reg, lane, 0.0625f);
        const size_t h_idx = row_base + h;
        float* attn_h = a.attn + h_idx * HD;
        const float* gate_h = a.attn_gated != nullptr ? a.q_full + h_idx * (2 * HD) + HD : nullptr;
        float* gated_h = a.attn_gated != nullptr ? a.attn_gated + h_idx * HD : nullptr;
        Q81Fm* xq_base = static_cast<Q81Fm*>(a.xq);
#pragma unroll
        for (int j = 0; j < 8; ++j) {
            const int d = j * 32 + lane;
            const float o = reg[j];
            attn_h[d] = o;
            if (gated_h != nullptr) {
                const float gv = gate_fast(o, gate_h[d]);
                gated_h[d] = gv;
                if (xq_base != nullptr) q8_1_store_fm(gv, xq_base, h_idx * 8 + j, lane);
            }
        }
    }
}
