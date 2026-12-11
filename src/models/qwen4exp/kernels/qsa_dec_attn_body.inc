// qsa_dec_attn_body.inc - the code of qsa_dec_attn.cu, included once per shape: Q4_NS names the namespace of the copy and Q4_SHAPE the
// shape its constants come from (include/basalt/models/qwen4exp/shape.hpp).
namespace Q4_NS {
namespace {

constexpr int HD = 256;          // head_dim
constexpr int G = Q4_SHAPE.heads / 2;            // query heads per KV head
constexpr int CHUNK = 64;        // cells per block (the reference's chunk: the partial sums depend on it)
constexpr int THREADS = 256;
constexpr int WARPS = THREADS / 32;
constexpr int NSC = HD / KV_Q8_GROUP;   // int8 scales per row
// The draft kernel's cells per CTA, from the window's width: a narrow window gets more CTAs of one tile, a wide one fewer
// of up to four (the merge reads the same rule).
constexpr int DT = 64;
__device__ __forceinline__ int draft_tpc(int n_ids) {
    const int tiles = (n_ids + DT - 1) / DT;
    return tiles >= 256 ? 4 : tiles >= 96 ? 2 : 1;
}
int max_draft_chunks(int64_t cap) {
    const int64_t tiles = (cap + DT - 1) / DT;
    const int64_t m1 = tiles < 95 ? tiles : 95;
    const int64_t m2 = tiles >= 96 ? ((tiles < 255 ? tiles : 255) + 1) / 2 : 0;
    const int64_t m4 = tiles >= 256 ? (tiles + 3) / 4 : 0;
    int64_t m = m1 > m2 ? m1 : m2;
    if (m4 > m) m = m4;
    return (int) (m > 0 ? m : 1);
}

__device__ __forceinline__ float warp_sum(float v) {
#pragma unroll
    for (int o = 16; o > 0; o >>= 1) v += __shfl_xor_sync(0xffffffffu, v, o);
    return v;
}
__device__ __forceinline__ float warp_max(float v) {
#pragma unroll
    for (int o = 16; o > 0; o >>= 1) v = fmaxf(v, __shfl_xor_sync(0xffffffffu, v, o));
    return v;
}

// The 12 heads' lane sums (part[12..15] zero) reduce-scattered with warp_sum's pairing (xor 16, 8, 4, 2, 1): every
// output adds the same two operands at every level, so each sum is warp_sum's bit for bit.  Lane l ends holding head
// head_of_lane(l); lanes l and l^1 agree.
__device__ __forceinline__ float reduce12(const float (&part)[16], int lane) {
    float r8[8];
#pragma unroll
    for (int i = 0; i < 8; ++i) {
        const bool hi = (lane & 16) != 0;
        r8[i] = (hi ? part[i + 8] : part[i]) + __shfl_xor_sync(0xffffffffu, hi ? part[i] : part[i + 8], 16);
    }
    float r4[4];
#pragma unroll
    for (int i = 0; i < 4; ++i) {
        const bool hi = (lane & 8) != 0;
        r4[i] = (hi ? r8[i + 4] : r8[i]) + __shfl_xor_sync(0xffffffffu, hi ? r8[i] : r8[i + 4], 8);
    }
    float r2[2];
#pragma unroll
    for (int i = 0; i < 2; ++i) {
        const bool hi = (lane & 4) != 0;
        r2[i] = (hi ? r4[i + 2] : r4[i]) + __shfl_xor_sync(0xffffffffu, hi ? r4[i] : r4[i + 2], 4);
    }
    const bool hi2 = (lane & 2) != 0;
    const float r1 = (hi2 ? r2[1] : r2[0]) + __shfl_xor_sync(0xffffffffu, hi2 ? r2[0] : r2[1], 2);
    return r1 + __shfl_xor_sync(0xffffffffu, r1, 1);
}
__device__ __forceinline__ int head_of_lane(int lane) {
    return ((lane >> 4) & 1) * 8 + ((lane >> 3) & 1) * 4 + ((lane >> 2) & 1) * 2 + ((lane >> 1) & 1);
}

__device__ __forceinline__ void cp_async16(void* smem, const void* gmem) {
    const unsigned s = (unsigned) __cvta_generic_to_shared(smem);
    asm volatile("cp.async.cg.shared.global [%0], [%1], 16;\n" ::"r"(s), "l"(gmem));
}
__device__ __forceinline__ void cp_async8(void* smem, const void* gmem) {
    const unsigned s = (unsigned) __cvta_generic_to_shared(smem);
    asm volatile("cp.async.ca.shared.global [%0], [%1], 8;\n" ::"r"(s), "l"(gmem));
}
__device__ __forceinline__ void cp_async_wait_all() { asm volatile("cp.async.commit_group;\ncp.async.wait_group 0;\n" ::); }

// Shared chunk rows hold the pool's fp16, int8 or packed Q4_0 data. Only int8 stages separate scales.
template <int KV_MODE> struct ChunkSmem {
    static constexpr int Q4_ROW = (HD / QK4_0) * sizeof(block_q4_0);
    static constexpr int ROW = KV_MODE == 0 ? HD * 2 : (KV_MODE == 5 || KV_MODE == 6) ? Q4_ROW : HD;
    static constexpr int NS = (KV_MODE == 5 || KV_MODE == 6) ? 1 : NSC;
    alignas(16) unsigned char k[CHUNK][ROW];
    alignas(16) unsigned char v[CHUNK][ROW];
    alignas(16) uint16_t ks[CHUNK][NS];
    alignas(16) uint16_t vs[CHUNK][NS];
    float sp[G][CHUNK];        // scores
    alignas(16) float spt[CHUNK][G];   // probabilities, cell-major
    long long row[CHUNK];      // pool row of each cell, -1 masked or past the width
};

struct AttnArgs {
    const float* q;
    QsaAttnPools p;
    QsaSegTable tab;           // SEG: each query's pools come from its slot
    const int32_t* ids;
    const int32_t* steps;
    int n_kv_heads, page_size, n_chunks, cap;
    int chunk = CHUNK;         // cells per partial: CHUNK, or 0 for the draft kernel's (draft_tpc of the width)
    long long stride;          // scratch floats per query
    float scale;
    float* scratch;
    float* attn;
    const float* q_full;       // non-null: the gated output too
    float* attn_gated;
    void* xq;                  // non-null (with the gated output): the gated rows' q8_1 blocks
    int n_rows = 0;            // verify_attn without SEG: the rows (all of one sequence)
    bool rot = false;          // the pools hold rotated K/V: un-turn each head's output before the gate
};

// k8 of the row's dimensions [d0, d0+8) as the reference's load8 computes them
template <int KV_MODE>
__device__ __forceinline__ void k8_from(const ChunkSmem<KV_MODE>& sm, int c, int d0, float* out) {
    if constexpr (KV_MODE == 0) {
        const uint4 raw = *reinterpret_cast<const uint4*>(&sm.k[c][d0 * 2]);
        const __half2* h2 = reinterpret_cast<const __half2*>(&raw);
#pragma unroll
        for (int j = 0; j < 4; ++j) {
            const float2 f = __half22float2(h2[j]);
            out[2 * j] = f.x;
            out[2 * j + 1] = f.y;
        }
    } else if constexpr (KV_MODE == 5 || KV_MODE == 6) {
        const auto* block = sm.k[c] + (d0 / QK4_0) * sizeof(block_q4_0);
        const uint16_t d_bits = *reinterpret_cast<const uint16_t*>(block);
        const auto* code = reinterpret_cast<const uint16_t*>(block + sizeof(uint16_t) + (d0 & 15));
        const int shift = d0 & (QK4_0 / 2) ? 4 : 0;
        const uint32_t lo = ((uint32_t) code[0] | ((uint32_t) code[1] << 16)) >> shift;
        const uint32_t hi = ((uint32_t) code[2] | ((uint32_t) code[3] << 16)) >> shift;
        if constexpr (KV_MODE == 6) {
            // NVFP4: the codes decode as their 2^-14-scaled halves times the E4M3 scale's fp16 (kv4_e2m1_nib2_h2:
            // exact, see kv_fp4.cuh), and the queries take the 2^14 in this kernel (below) so the fp32 products are unchanged
            const __half2 sc = __half2half2(kv4_e4m3_half(shift ? (d_bits >> 8) : (d_bits & 0xffu)));
            const uint32_t hs[4] = {kv4_e2m1_nib2_h2<0>(lo), kv4_e2m1_nib2_h2<2>(lo), kv4_e2m1_nib2_h2<0>(hi),
                                    kv4_e2m1_nib2_h2<2>(hi)};
            const __half2* hp = reinterpret_cast<const __half2*>(hs);
#pragma unroll
            for (int j = 0; j < 4; ++j) {
                const __half2 v = __hmul2(hp[j], sc);
                out[2 * j] = __low2float(v);
                out[2 * j + 1] = __high2float(v);
            }
        } else {
            const float sc = __half2float(__ushort_as_half(d_bits));
#pragma unroll
            for (int j = 0; j < 8; ++j) {
                const int nibble = ((j < 4 ? lo : hi) >> (8 * (j & 3))) & 15;
                out[j] = (float) (nibble - 8) * sc;
            }
        }
    } else {
        const float sc = __half2float(__ushort_as_half(sm.ks[c][d0 / KV_Q8_GROUP]));
        const uint2 raw = *reinterpret_cast<const uint2*>(&sm.k[c][d0]);
#pragma unroll
        for (int j = 0; j < 8; ++j) out[j] = (float) packed_s8(j < 4 ? raw.x : raw.y, j & 3) * sc;
    }
}

// One chunk of one query and KV head: partial acc / max / sum for the 12 query heads, as attn_chunk_kernel.
template <int KV_MODE, bool SEG>
__device__ __forceinline__ void attn_chunk_dev(const AttnArgs& a, int chunk, int kvh, int qi, ChunkSmem<KV_MODE>& sm) {
    if constexpr (SEG) {
        if (a.tab.rows[qi].slot < 0) return;
    }
    const QsaAttnPools pools = SEG ? a.tab.slots[a.tab.rows[qi].slot].pools() : a.p;
    constexpr int ROW = ChunkSmem<KV_MODE>::ROW;
    constexpr int PER = ROW / 16;
    const float* q = a.q + (size_t) qi * (size_t) (a.n_kv_heads * G) * HD;
    const int32_t* ids = a.ids + (size_t) qi * (size_t) a.cap;
    const int32_t* step = a.steps + (size_t) qi * kStepCount;
    float* part_acc = a.scratch + (size_t) qi * (size_t) a.stride;
    float* part_m = part_acc + (size_t) a.n_chunks * a.n_kv_heads * G * HD;
    float* part_l = part_m + (size_t) a.n_chunks * a.n_kv_heads * G;
    const int t = threadIdx.x, lane = t & 31, warp = t >> 5;
    const int c0 = chunk * CHUNK;
    // this block's cell ids are requested before the width is known (ids past the width are read in bounds and
    // unused), then the query heads' registers (8 of the 256 dimensions per lane)
    const int cell = (t < CHUNK && c0 + t < a.cap) ? ids[c0 + t] : 0;
    const int n_ids = __ldg(step + kStepWidth);
    float qr[G][8];
#pragma unroll
    for (int h = 0; h < G; ++h) {
        const float4 qa = __ldg(reinterpret_cast<const float4*>(q + (size_t) (kvh * G + h) * HD + lane * 8));
        const float4 qb = __ldg(reinterpret_cast<const float4*>(q + (size_t) (kvh * G + h) * HD + lane * 8 + 4));
        qr[h][0] = qa.x; qr[h][1] = qa.y; qr[h][2] = qa.z; qr[h][3] = qa.w;
        qr[h][4] = qb.x; qr[h][5] = qb.y; qr[h][6] = qb.z; qr[h][7] = qb.w;
    }
    if constexpr (KV_MODE == 6) {   // the fp4 keys decode as code x 2^-14 (k8_from): the 2^14 lands on the queries
#pragma unroll
        for (int h = 0; h < G; ++h)
#pragma unroll
            for (int e = 0; e < 8; ++e) qr[h][e] *= 16384.0f;
    }
    const int n_here = min(CHUNK, n_ids - c0);
    if (n_here <= 0) return;   // the merge reads only the chunks the width reaches
    const int slot = kvh * a.n_chunks + chunk;
    if (t < CHUNK) {
        long long r = -1;
        if (t < n_here) {
            const long long page = (long long) pools.page_table[cell / a.page_size];
            if (page >= 0) r = (page * a.n_kv_heads + kvh) * a.page_size + (cell % a.page_size);
        }
        sm.row[t] = r;
    }
    __syncthreads();
    {
        const unsigned char* kb = KV_MODE == 0 ? (const unsigned char*) pools.k_pool
                               : (KV_MODE == 5 || KV_MODE == 6) ? (const unsigned char*) pools.k_q4
                                                                : (const unsigned char*) pools.k_q;
        const unsigned char* vb = KV_MODE == 0 ? (const unsigned char*) pools.v_pool
                               : (KV_MODE == 5 || KV_MODE == 6) ? (const unsigned char*) pools.v_q4
                                                                : (const unsigned char*) pools.v_q;
        for (int i = t; i < CHUNK * PER; i += THREADS) {
            const int c = i / PER, j = i % PER;
            const long long r = sm.row[c];
            if (r < 0) {   // a masked or missing cell's values are zero, so the value loop needs no branch
                *reinterpret_cast<uint4*>(&sm.v[c][j * 16]) = make_uint4(0, 0, 0, 0);
                continue;
            }
            cp_async16(&sm.k[c][j * 16], kb + r * ROW + j * 16);
            cp_async16(&sm.v[c][j * 16], vb + r * ROW + j * 16);
        }
        if constexpr (KV_MODE == 1) {
            if (t < 2 * CHUNK) {
                const int c = t & (CHUNK - 1);
                const long long r = sm.row[c];
                if (r >= 0) {
                    if (t < CHUNK) cp_async8(&sm.ks[c][0], pools.k_scale + r * NSC);
                    else cp_async8(&sm.vs[c][0], pools.v_scale + r * NSC);
                } else if (t >= CHUNK) {
                    *reinterpret_cast<uint2*>(&sm.vs[c][0]) = make_uint2(0, 0);
                }
            }
        }
    }
    cp_async_wait_all();
    __syncthreads();
    // scores: warp w takes cells w, w+8, ...; two cells per pass
    const int hd = head_of_lane(lane);
    constexpr int NC = 2;
#pragma unroll 1
    for (int i = 0; i < CHUNK / WARPS; i += NC) {
        int cc[NC];
        bool ok[NC];
#pragma unroll
        for (int j = 0; j < NC; ++j) {
            cc[j] = warp + WARPS * (i + j);
            ok[j] = cc[j] < n_here && sm.row[cc[j]] >= 0;
        }
        float kk[NC][8];
#pragma unroll
        for (int j = 0; j < NC; ++j) {
            if (ok[j]) k8_from<KV_MODE>(sm, cc[j], lane * 8, kk[j]);
            else {
#pragma unroll
                for (int e = 0; e < 8; ++e) kk[j][e] = 0.0f;
            }
        }
        float pp[NC][16];
#pragma unroll
        for (int h = 0; h < G; ++h) {
#pragma unroll
            for (int j = 0; j < NC; ++j)
                pp[j][h] = kk[j][0] * qr[h][0] + kk[j][1] * qr[h][1] + kk[j][2] * qr[h][2] + kk[j][3] * qr[h][3] +
                           kk[j][4] * qr[h][4] + kk[j][5] * qr[h][5] + kk[j][6] * qr[h][6] + kk[j][7] * qr[h][7];
        }
#pragma unroll
        for (int j = 0; j < NC; ++j) {
#pragma unroll
            for (int h = G; h < 16; ++h) pp[j][h] = 0.0f;
            const float sj = reduce12(pp[j], lane);
            if (ok[j]) {
                if ((lane & 1) == 0 && hd < G) sm.sp[hd][cc[j]] = sj * a.scale;
            } else if (lane < G) {
                sm.sp[lane][cc[j]] = -FLT_MAX;
            }
        }
    }
    __syncthreads();
    // per-head chunk max and exp-sum: warp w handles heads w and w+8
    {
        const bool ok0 = lane < n_here && sm.row[lane] >= 0, ok1 = lane + 32 < n_here && sm.row[lane + 32] >= 0;
        const int h0 = warp, h1 = warp + WARPS;   // heads w and w+8 (the second exists for w < 4)
        const bool two = h1 < G;
        const float x0 = sm.sp[h0][lane], x1 = sm.sp[h0][lane + 32];
        const float y0 = two ? sm.sp[h1][lane] : 0.0f, y1 = two ? sm.sp[h1][lane + 32] : 0.0f;
        const float m = warp_max(fmaxf(x0, x1));
        const float n = warp_max(fmaxf(y0, y1));
        const float e0 = ok0 ? __expf(x0 - m) : 0.0f, e1 = ok1 ? __expf(x1 - m) : 0.0f;
        const float f0 = ok0 ? __expf(y0 - n) : 0.0f, f1 = ok1 ? __expf(y1 - n) : 0.0f;
        sm.spt[lane][h0] = e0;
        sm.spt[lane + 32][h0] = e1;
        if (two) {
            sm.spt[lane][h1] = f0;
            sm.spt[lane + 32][h1] = f1;
        }
        const float l = warp_sum(e0 + e1);
        const float l2 = warp_sum(f0 + f1);
        if (lane == 0) {
            part_m[slot * G + h0] = m; part_l[slot * G + h0] = l;
            if (two) { part_m[slot * G + h1] = n; part_l[slot * G + h1] = l2; }
        }
    }
    __syncthreads();
    // Each thread owns two dimensions of all heads and folds cells in ascending order.
    // A Q4_0 thread reads both nibbles of the same byte.
    if (t >= HD / 2) return;
    constexpr int Q4_BYTES = QK4_0 / 2;
    const int d = (KV_MODE == 5 || KV_MODE == 6) ? (t / Q4_BYTES) * QK4_0 + t % Q4_BYTES : 2 * t;
    float acc[G][2];
#pragma unroll
    for (int i = 0; i < G; ++i) acc[i][0] = acc[i][1] = 0.0f;
#pragma unroll 8
    for (int c = 0; c < CHUNK; ++c) {
        float v0, v1;
        if constexpr (KV_MODE == 0) {
            const float2 f = __half22float2(*reinterpret_cast<const __half2*>(&sm.v[c][t * 4]));
            v0 = f.x; v1 = f.y;
        } else if constexpr (KV_MODE == 5 || KV_MODE == 6) {
            const auto* block = sm.v[c] + (t / Q4_BYTES) * sizeof(block_q4_0);
            const uint16_t d_bits = *reinterpret_cast<const uint16_t*>(block);
            const uint8_t bits = block[sizeof(uint16_t) + t % Q4_BYTES];
            if constexpr (KV_MODE == 6) {
                // as k8_from: 2^-14-scaled fp16 halves times the two group scales' fp16; the 2^14 comes back out
                // per value (exact: the product code x scale is an fp16, so the fp32 unscaling is exact too)
                const uint32_t h2bits = kv4_e2m1_byte_h2(bits);
                const __half2 v = __hmul2(*reinterpret_cast<const __half2*>(&h2bits),
                                          __halves2half2(kv4_e4m3_half(d_bits & 0xffu), kv4_e4m3_half(d_bits >> 8)));
                v0 = __low2float(v) * 16384.0f;
                v1 = __high2float(v) * 16384.0f;
            } else {
                const float sc = __half2float(__ushort_as_half(d_bits));
                v0 = (float) ((int) (bits & 15) - 8) * sc;
                v1 = (float) ((int) (bits >> 4) - 8) * sc;
            }
        } else {
            const float sc = __half2float(__ushort_as_half(sm.vs[c][t / (KV_Q8_GROUP / 2)]));
            const ushort raw = *reinterpret_cast<const ushort*>(&sm.v[c][t * 2]);
            v0 = (float) (int8_t) (raw & 0xff) * sc;
            v1 = (float) (int8_t) (raw >> 8) * sc;
        }
        float w[G];
        if constexpr (G == 12) {   // three vector loads
            const float4 w0 = *reinterpret_cast<const float4*>(&sm.spt[c][0]);
            const float4 w1 = *reinterpret_cast<const float4*>(&sm.spt[c][4]);
            const float4 w2 = *reinterpret_cast<const float4*>(&sm.spt[c][8]);
            w[0] = w0.x; w[1] = w0.y; w[2] = w0.z; w[3] = w0.w; w[4] = w1.x; w[5] = w1.y; w[6] = w1.z; w[7] = w1.w;
            w[G > 8 ? 8 : 0] = w2.x; w[G > 9 ? 9 : 0] = w2.y; w[G > 10 ? 10 : 0] = w2.z; w[G > 11 ? 11 : 0] = w2.w;
        } else {
#pragma unroll
            for (int i = 0; i < G; ++i) w[i] = sm.spt[c][i];
        }
#pragma unroll
        for (int i = 0; i < G; ++i) {
            acc[i][0] = fmaf(w[i], v0, acc[i][0]);
            acc[i][1] = fmaf(w[i], v1, acc[i][1]);
        }
    }
#pragma unroll
    for (int i = 0; i < G; ++i) {
        float* out = &part_acc[((size_t) slot * G + i) * HD + d];
        if constexpr (KV_MODE == 5 || KV_MODE == 6) {
            out[0] = acc[i][0];
            out[Q4_BYTES] = acc[i][1];
        } else {
            *reinterpret_cast<float2*>(out) = make_float2(acc[i][0], acc[i][1]);
        }
    }
}

// sigmoid gate with the fast-math sequence native_qsa_gate_apply compiles to
__device__ __forceinline__ float gate_fast(float x, float raw) {
    float y;
    asm("{\n\t.reg .f32 t, e, d, r;\n\t"
        "mul.ftz.f32 t, %2, 0fBFB8AA3B;\n\t"
        "ex2.approx.ftz.f32 e, t;\n\t"
        "add.ftz.f32 d, e, 0f3F800000;\n\t"
        "rcp.approx.ftz.f32 r, d;\n\t"
        "mul.ftz.f32 %0, %1, r;\n\t}"
        : "=f"(y) : "f"(x), "f"(raw));
    return y;
}


// One query head of one query: merge the chunks the width reaches, as attn_merge_kernel (which skips the rest).
__device__ __forceinline__ void attn_merge_dev(const AttnArgs& a, int h, int qi, float* s_w, float* s_l, float* s_red) {
    const float* part_acc = a.scratch + (size_t) qi * (size_t) a.stride;
    const float* part_m = part_acc + (size_t) a.n_chunks * a.n_kv_heads * G * HD;
    const float* part_l = part_m + (size_t) a.n_chunks * a.n_kv_heads * G;
    const int n_ids = __ldg(a.steps + (size_t) qi * kStepCount + kStepWidth);
    const int chunk_cells = a.chunk > 0 ? a.chunk : DT * draft_tpc(n_ids);
    const int nc = min(a.n_chunks, (n_ids + chunk_cells - 1) / chunk_cells);
    const int kvh = h / G, hl = h % G;
    const int d = threadIdx.x;
    float mx = -FLT_MAX;
    for (int c = d; c < nc; c += THREADS) {
        const int slot = kvh * a.n_chunks + c;
        const float m = part_m[slot * G + hl];
        s_w[c] = m;
        s_l[c] = part_l[slot * G + hl];
        mx = fmaxf(mx, m);
    }
    // the chunks' partial sums are requested before the maxima are known
    constexpr int PRE = 32;
    const float* pa = part_acc + ((size_t) (kvh * a.n_chunks) * G + hl) * HD + d;
    const size_t cs = (size_t) G * HD;
    float xp[PRE];
#pragma unroll
    for (int j = 0; j < PRE; ++j) xp[j] = j < nc ? pa[(size_t) j * cs] : 0.0f;
    mx = warp_max(mx);
    if ((d & 31) == 0) s_red[d >> 5] = mx;
    __syncthreads();
    float M = s_red[0];
#pragma unroll
    for (int w = 1; w < WARPS; ++w) M = fmaxf(M, s_red[w]);
    for (int c = d; c < nc; c += THREADS) {
        const float m = s_w[c];
        s_w[c] = m == -FLT_MAX ? -1.0f : __expf(m - M);   // -1: a chunk the reference skips
    }
    __syncthreads();
    float L = 0.0f, acc = 0.0f;
    int c = 0;
#pragma unroll
    for (int j = 0; j < PRE; ++j) {
        if (j >= nc) break;
        const float w = s_w[j];
        if (w < 0.0f) continue;
        L = fmaf(s_l[j], w, L);
        acc = fmaf(xp[j], w, acc);
    }
    c = min(nc, PRE);
    for (; c + 8 <= nc; c += 8) {
        float x[8];
#pragma unroll
        for (int j = 0; j < 8; ++j) x[j] = pa[(size_t) (c + j) * cs];
#pragma unroll
        for (int j = 0; j < 8; ++j) {
            const float w = s_w[c + j];
            if (w < 0.0f) continue;
            L = fmaf(s_l[c + j], w, L);
            acc = fmaf(x[j], w, acc);
        }
    }
    for (; c < nc; ++c) {
        const float w = s_w[c];
        if (w < 0.0f) continue;
        L = fmaf(s_l[c], w, L);
        acc = fmaf(pa[(size_t) c * cs], w, acc);
    }
    const int n_head = a.n_kv_heads * G;
    float o = L > 0.0f ? acc / L : 0.0f;
    if (a.rot) {
        // The pool's keys are rotated, so the merged output is in the rotated domain. Every warp turns the head's 256
        // values back from the same shared row with fwht256_regs (the same butterflies and stage order as
        // fwht256_kernel, the 1/16 applied on the load), and each thread reads back the element it transformed.
        float* xs = s_red + WARPS;
        xs[d] = o;
        __syncthreads();
        const int lane = d & 31;
        float reg[8];
#pragma unroll
        for (int j = 0; j < 8; ++j) reg[j] = xs[j * 32 + lane];
        basalt::kernels::fwht256_regs(reg, lane, 0.0625f);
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


// ---- the draft layer's attention over a wide window of one row: tensor cores, fp16 products with fp32 accumulation,
// the softmax online over 64-cell tiles, 256 cells per CTA.  The draft only proposes tokens (verify decides every
// one), so this need not be the reference's arithmetic; the partials have the layout the merge reads, with chunks
// of DCH cells.
constexpr int DCH = 256;   // the most cells one CTA takes
constexpr int DTHREADS = 256;
constexpr int DROW = HD + 16;   // smem row bytes: fragment loads from 8 cells land in distinct banks
struct DSmem {
    alignas(16) unsigned char k[2][DT][DROW];
    alignas(16) unsigned char v[2][DT][DROW];
    alignas(16) uint16_t ks[2][DT][NSC];
    alignas(16) uint16_t vs[2][DT][NSC];
    alignas(16) float s[16][DT + 4];
    alignas(16) __half p[16][DT + 8];
    float alpha[16];
    int row[DCH];
};

__device__ __forceinline__ uint32_t pack_h2(float a, float b) {
    const __half2 h = __floats2half2_rn(a, b);
    return *reinterpret_cast<const uint32_t*>(&h);
}
__device__ __forceinline__ void mma_16816(float* d, const uint32_t* a, uint32_t b0, uint32_t b1) {
    asm volatile("mma.sync.aligned.m16n8k16.row.col.f32.f16.f16.f32 {%0,%1,%2,%3}, {%4,%5,%6,%7}, {%8,%9}, {%0,%1,%2,%3};\n"
                 : "+f"(d[0]), "+f"(d[1]), "+f"(d[2]), "+f"(d[3])
                 : "r"(a[0]), "r"(a[1]), "r"(a[2]), "r"(a[3]), "r"(b0), "r"(b1));
}
__device__ __forceinline__ void cp_async_commit() { asm volatile("cp.async.commit_group;\n" ::); }
template <int N> __device__ __forceinline__ void cp_async_wait() { asm volatile("cp.async.wait_group %0;\n" ::"n"(N)); }

__global__ void __launch_bounds__(DTHREADS) draft_attn_chunk(AttnArgs a) {
    extern __shared__ __align__(16) unsigned char smem_raw[];
    DSmem& sm = *reinterpret_cast<DSmem*>(smem_raw);
    pdl_launch_dependents();
    pdl_wait();
    const int chunk = blockIdx.x, kvh = blockIdx.y, qi = blockIdx.z;
    const QsaAttnPools& pools = a.p;
    const float* q = a.q + (size_t) qi * (size_t) (a.n_kv_heads * G) * HD + (size_t) kvh * G * HD;
    const int32_t* ids = a.ids + (size_t) qi * (size_t) a.cap;
    const int32_t* step = a.steps + (size_t) qi * kStepCount;
    float* part_acc = a.scratch + (size_t) qi * (size_t) a.stride;
    float* part_m = part_acc + (size_t) a.n_chunks * a.n_kv_heads * G * HD;
    float* part_l = part_m + (size_t) a.n_chunks * a.n_kv_heads * G;
    const int t = threadIdx.x, lane = t & 31, warp = t >> 5, c4 = lane & 3, g8 = lane >> 2;
    const int n_ids = __ldg(step + kStepWidth);
    const int c0 = chunk * (DT * draft_tpc(n_ids));
    const int n_here = min(DT * draft_tpc(n_ids), n_ids - c0);
    if (n_here <= 0) return;
    const int slot = kvh * a.n_chunks + chunk;
    for (int i = t; i < DCH; i += DTHREADS) {
        int r = -1;
        if (i < n_here) {
            const int cell = ids[c0 + i];
            const long long page = (long long) pools.page_table[cell / a.page_size];
            if (page >= 0) r = (int) ((page * a.n_kv_heads + kvh) * a.page_size + (cell % a.page_size));
        }
        sm.row[i] = r;
    }
    for (int i = t; i < 16 * (DT + 8); i += DTHREADS) (&sm.p[0][0])[i] = __float2half(0.0f);
    __syncthreads();
    const unsigned char* kb = (const unsigned char*) pools.k_q;
    const unsigned char* vb = (const unsigned char*) pools.v_q;
    auto load_tile = [&](int ti, int buf) {
        for (int i = t; i < DT * (HD / 16); i += DTHREADS) {
            const int c = i / (HD / 16), j = i % (HD / 16);
            const int r = sm.row[ti * DT + c];
            if (r < 0) {
                *reinterpret_cast<uint4*>(&sm.v[buf][c][j * 16]) = make_uint4(0, 0, 0, 0);
                continue;
            }
            cp_async16(&sm.k[buf][c][j * 16], kb + (size_t) r * HD + j * 16);
            cp_async16(&sm.v[buf][c][j * 16], vb + (size_t) r * HD + j * 16);
        }
        if (t < 2 * DT) {
            const int c = t & (DT - 1);
            const int r = sm.row[ti * DT + c];
            if (r >= 0) {
                if (t < DT) cp_async8(&sm.ks[buf][c][0], pools.k_scale + (size_t) r * NSC);
                else cp_async8(&sm.vs[buf][c][0], pools.v_scale + (size_t) r * NSC);
            } else if (t >= DT) {
                *reinterpret_cast<uint2*>(&sm.vs[buf][c][0]) = make_uint2(0, 0);
            }
        }
    };
    // the query rows as the A operand: 12 heads, rows 12..15 zero
    uint32_t qa[HD / 16][4];
#pragma unroll
    for (int s = 0; s < HD / 16; ++s) {
        const int d0 = 16 * s + 2 * c4;
        const float2 x0 = *reinterpret_cast<const float2*>(q + (size_t) g8 * HD + d0);
        const float2 x2 = *reinterpret_cast<const float2*>(q + (size_t) g8 * HD + d0 + 8);
        float2 x1 = make_float2(0.0f, 0.0f), x3 = x1;
        if (g8 + 8 < G) {
            x1 = *reinterpret_cast<const float2*>(q + (size_t) (g8 + 8) * HD + d0);
            x3 = *reinterpret_cast<const float2*>(q + (size_t) (g8 + 8) * HD + d0 + 8);
        }
        qa[s][0] = pack_h2(x0.x, x0.y); qa[s][1] = pack_h2(x1.x, x1.y);
        qa[s][2] = pack_h2(x2.x, x2.y); qa[s][3] = pack_h2(x3.x, x3.y);
    }
    float o[4][4];
#pragma unroll
    for (int i = 0; i < 4; ++i) o[i][0] = o[i][1] = o[i][2] = o[i][3] = 0.0f;
    float m_run[2], l_run[2];
#pragma unroll
    for (int j = 0; j < 2; ++j) { m_run[j] = -FLT_MAX; l_run[j] = 0.0f; }
    const int ntiles = (n_here + DT - 1) / DT;
    load_tile(0, 0);
    cp_async_commit();
    for (int ti = 0; ti < ntiles; ++ti) {
        const int buf = ti & 1;
        if (ti + 1 < ntiles) {
            load_tile(ti + 1, buf ^ 1);
            cp_async_commit();
            cp_async_wait<1>();
        } else {
            cp_async_wait<0>();
        }
        __syncthreads();
        const int base = ti * DT;
        // scores: this warp's 8 cells
        float sc[4] = {0.0f, 0.0f, 0.0f, 0.0f};
        {
            const int cell = 8 * warp + g8;
            const unsigned char* kr = sm.k[buf][cell];
#pragma unroll
            for (int s = 0; s < HD / 16; ++s) {
                const float scl = __half2float(__ushort_as_half(sm.ks[buf][cell][s / 4]));
                const ushort w0 = *reinterpret_cast<const ushort*>(kr + 16 * s + 2 * c4);
                const ushort w1 = *reinterpret_cast<const ushort*>(kr + 16 * s + 2 * c4 + 8);
                const uint32_t b0 = pack_h2((float) (int8_t) (w0 & 0xff) * scl, (float) (int8_t) (w0 >> 8) * scl);
                const uint32_t b1 = pack_h2((float) (int8_t) (w1 & 0xff) * scl, (float) (int8_t) (w1 >> 8) * scl);
                mma_16816(sc, qa[s], b0, b1);
            }
        }
#pragma unroll
        for (int e = 0; e < 4; ++e) {
            const int row = g8 + ((e >> 1) << 3), col = 8 * warp + 2 * c4 + (e & 1);
            if (row < G) {
                const bool valid = base + col < n_here && sm.row[base + col] >= 0;
                sm.s[row][col] = valid ? sc[e] * a.scale : -FLT_MAX;
            }
        }
        __syncthreads();
        // online softmax: warp w owns heads w and w + 8 (the second only for w < 4)
#pragma unroll
        for (int j = 0; j < 2; ++j) {
            const int h = warp + 8 * j;
            if (h >= G) continue;
            const float x0 = sm.s[h][lane], x1 = sm.s[h][lane + 32];
            const bool v0 = base + lane < n_here && sm.row[base + lane] >= 0;
            const bool v1 = base + lane + 32 < n_here && sm.row[base + lane + 32] >= 0;
            const float m_new = fmaxf(m_run[j], warp_max(fmaxf(x0, x1)));
            const float p0 = v0 ? __expf(x0 - m_new) : 0.0f, p1 = v1 ? __expf(x1 - m_new) : 0.0f;
            const float alpha = __expf(m_run[j] - m_new);
            l_run[j] = l_run[j] * alpha + warp_sum(p0 + p1);
            m_run[j] = m_new;
            sm.p[h][lane] = __float2half(p0);
            sm.p[h][lane + 32] = __float2half(p1);
            if (lane == 0) sm.alpha[h] = alpha;
        }
        __syncthreads();
        const float alA = sm.alpha[g8], alB = g8 + 8 < G ? sm.alpha[g8 + 8] : 1.0f;
#pragma unroll
        for (int nt = 0; nt < 4; ++nt) {
            o[nt][0] *= alA; o[nt][1] *= alA; o[nt][2] *= alB; o[nt][3] *= alB;
        }
        // P . V: this warp's 64 dimensions, 4 k-steps of 16 cells
#pragma unroll
        for (int ks = 0; ks < DT / 16; ++ks) {
            uint32_t pa[4];
            pa[0] = *reinterpret_cast<const uint32_t*>(&sm.p[g8][16 * ks + 2 * c4]);
            pa[1] = *reinterpret_cast<const uint32_t*>(&sm.p[g8 + 8][16 * ks + 2 * c4]);
            pa[2] = *reinterpret_cast<const uint32_t*>(&sm.p[g8][16 * ks + 2 * c4 + 8]);
            pa[3] = *reinterpret_cast<const uint32_t*>(&sm.p[g8 + 8][16 * ks + 2 * c4 + 8]);
            const int ca = 16 * ks + 2 * c4;
            const float vs0 = __half2float(__ushort_as_half(sm.vs[buf][ca][warp >> 1])),
                        vs1 = __half2float(__ushort_as_half(sm.vs[buf][ca + 1][warp >> 1])),
                        vs2 = __half2float(__ushort_as_half(sm.vs[buf][ca + 8][warp >> 1])),
                        vs3 = __half2float(__ushort_as_half(sm.vs[buf][ca + 9][warp >> 1]));
#pragma unroll
            for (int nt = 0; nt < 4; ++nt) {
                const int dim = 32 * warp + 8 * nt + g8;
                const float v0 = (float) (int8_t) sm.v[buf][ca][dim] * vs0, v1 = (float) (int8_t) sm.v[buf][ca + 1][dim] * vs1,
                            v2 = (float) (int8_t) sm.v[buf][ca + 8][dim] * vs2, v3 = (float) (int8_t) sm.v[buf][ca + 9][dim] * vs3;
                mma_16816(o[nt], pa, pack_h2(v0, v1), pack_h2(v2, v3));
            }
        }
        __syncthreads();
    }
    if (lane == 0) {
#pragma unroll
        for (int j = 0; j < 2; ++j) {
            if (warp + 8 * j < G) {
                part_m[slot * G + warp + 8 * j] = m_run[j];
                part_l[slot * G + warp + 8 * j] = l_run[j];
            }
        }
    }
#pragma unroll
    for (int nt = 0; nt < 4; ++nt) {
        const int dim = 32 * warp + 8 * nt + 2 * c4;
        *reinterpret_cast<float2*>(&part_acc[((size_t) slot * G + g8) * HD + dim]) = make_float2(o[nt][0], o[nt][1]);
        if (g8 + 8 < G)
            *reinterpret_cast<float2*>(&part_acc[((size_t) slot * G + g8 + 8) * HD + dim]) = make_float2(o[nt][2], o[nt][3]);
    }
}


// The draft kernel's merge: four chunk groups per head work in parallel (thread: 4 dimensions of one group), then the
// groups are added.  The order differs from attn_merge_dev's, which only the draft layer sees.
__global__ void __launch_bounds__(THREADS) draft_merge(AttnArgs a) {
    extern __shared__ __align__(16) float msm[];
    float* s_w = msm;
    float* s_l = msm + a.n_chunks;
    __shared__ float s_red[WARPS], s_L[4];
    __shared__ __align__(16) float sacc[4][HD];
    pdl_launch_dependents();
    pdl_wait();
    const int h = blockIdx.x, qi = blockIdx.y;
    const float* part_acc = a.scratch + (size_t) qi * (size_t) a.stride;
    const float* part_m = part_acc + (size_t) a.n_chunks * a.n_kv_heads * G * HD;
    const float* part_l = part_m + (size_t) a.n_chunks * a.n_kv_heads * G;
    const int n_ids = __ldg(a.steps + (size_t) qi * kStepCount + kStepWidth);
    const int chunk_cells = DT * draft_tpc(n_ids);
    const int nc = min(a.n_chunks, (n_ids + chunk_cells - 1) / chunk_cells);
    const int kvh = h / G, hl = h % G;
    const int t = threadIdx.x;
    float mx = -FLT_MAX;
    for (int c = t; c < nc; c += THREADS) {
        const int slot = kvh * a.n_chunks + c;
        const float m = part_m[slot * G + hl];
        s_w[c] = m;
        s_l[c] = part_l[slot * G + hl];
        mx = fmaxf(mx, m);
    }
    mx = warp_max(mx);
    if ((t & 31) == 0) s_red[t >> 5] = mx;
    __syncthreads();
    float M = s_red[0];
#pragma unroll
    for (int w = 1; w < WARPS; ++w) M = fmaxf(M, s_red[w]);
    for (int c = t; c < nc; c += THREADS) {
        const float m = s_w[c];
        s_w[c] = m == -FLT_MAX ? -1.0f : __expf(m - M);
    }
    __syncthreads();
    const int dg = t & 63, cg = t >> 6;
    const size_t cs = (size_t) G * HD;
    const float* pa = part_acc + ((size_t) (kvh * a.n_chunks) * G + hl) * HD + 4 * dg;
    float4 acc = make_float4(0.0f, 0.0f, 0.0f, 0.0f);
    float L = 0.0f;
#pragma unroll 8
    for (int c = cg; c < nc; c += 4) {
        const float w = s_w[c];
        if (w < 0.0f) continue;
        const float4 v = *reinterpret_cast<const float4*>(pa + (size_t) c * cs);
        acc.x = fmaf(v.x, w, acc.x); acc.y = fmaf(v.y, w, acc.y); acc.z = fmaf(v.z, w, acc.z); acc.w = fmaf(v.w, w, acc.w);
        L = fmaf(s_l[c], w, L);
    }
    *reinterpret_cast<float4*>(&sacc[cg][4 * dg]) = acc;
    if (dg == 0) s_L[cg] = L;
    __syncthreads();
    const float Lt = s_L[0] + s_L[1] + s_L[2] + s_L[3];
    const float tot = (sacc[0][t] + sacc[1][t]) + (sacc[2][t] + sacc[3][t]);
    const int n_head = a.n_kv_heads * G;
    const float o = Lt > 0.0f ? tot / Lt : 0.0f;
    a.attn[((size_t) qi * n_head + h) * HD + t] = o;
    if (a.attn_gated != nullptr) {
        const float raw = a.q_full[((size_t) qi * n_head + h) * 2 * HD + HD + t];
        const float gv = gate_fast(o, raw);
        a.attn_gated[((size_t) qi * n_head + h) * HD + t] = gv;
        if (a.xq != nullptr) q8_1_store_fm(gv, static_cast<Q81Fm*>(a.xq), (((size_t) qi * n_head + h) * HD + t) / 32, t & 31);
    }
}

// the int8 rows' block is small enough for two per multiprocessor: a decode window's chunk blocks (3 queries x 2 KV heads x
// 33 chunks) then all run at once. The packed 4-bit rows are smaller still, and the 16-query-head widths' kernels stay
// under the 128 registers the promise costs, so they take it too; the 24-query-head copy's kernels do not and keep one
template <int KV_MODE, bool SEG>
__global__ void __launch_bounds__(THREADS, KV_MODE == 1 || (KV_MODE != 0 && G <= 8) ? 2 : 1) attn_chunk_v2(AttnArgs a) {
    extern __shared__ __align__(16) unsigned char smem_raw[];
    pdl_launch_dependents();
    pdl_wait();
    attn_chunk_dev<KV_MODE, SEG>(a, blockIdx.x, blockIdx.y, blockIdx.z, *reinterpret_cast<ChunkSmem<KV_MODE>*>(smem_raw));
}

__global__ void __launch_bounds__(THREADS) attn_merge_v2(AttnArgs a) {
    extern __shared__ __align__(16) float msm[];
    pdl_launch_dependents();
    pdl_wait();
    attn_merge_dev(a, blockIdx.x, blockIdx.y, msm, msm + a.n_chunks, msm + 2 * a.n_chunks);
}

// ---- verify and batch rows of an INT8 cache on tensor cores (8 query heads per KV head), after NInfer's sparse_gqa compact
// kernel (src/ops/softmax_attention/qsa/sparse_gqa/compact.cuh and cache.cuh, Apache-2.0): the query heads are the MMA's
// eight columns, K . Q^T and V^T . P in fp16 with fp32 accumulation, the INT8 codes expanded to fp16 in shared memory.
// A row's arithmetic is fixed by the row alone: its selection's entries split into spans of VSPAN, a span runs as VT-entry
// tiles with the softmax online, two warps each take 16 entries of every tile, and their two partials combine into the
// span's chunk of the merge.  A block takes up to RP rows of one sequence when all of them select their whole prefix (then they read the same
// cells and share the staged tile), else one row.  So a row's bits depend neither on the window's width nor on its neighbours.
constexpr int VT = 32;               // entries per tile
constexpr int VSPAN = 128;           // entries per span
constexpr int VTPS = VSPAN / VT;     // tiles per span
constexpr int VROW = HD + 8;         // fp16 tile row in halves (528 B): eight ldmatrix rows land in distinct banks
int v_spans(int64_t cap) { return (int) ((cap + VSPAN - 1) / VSPAN); }

constexpr int NV4_ROWB = (HD / QK4_0) * (int) sizeof(block_q4_0);   // one NVFP4 row: 8 blocks of 18 bytes
// a staged NVFP4 row's stride in shared memory: 40 words, so the four rows a warp expands start 8 banks apart and the
// 32 blocks' words of one load land in 32 distinct banks
constexpr int NV4_SROW = 160;

// NVFP4: dims [0, 32) of block b of a staged raw row (`row`: 8 blocks of two E4M3 scales then 16 code bytes, byte j =
// dim j in its low nibble and dim 16 + j in its high one) decoded once to FP16 at `out`: E2M1 value x its group's E4M3
// scale. The block's 18 bytes are read as the five aligned words around them (an odd block starts 2 bytes into a word).
__device__ __forceinline__ void nv4_expand_block(const unsigned char* row, int b, __half* out) {
    const int off = 18 * b, o = off & 3;
    const uint32_t* wp = reinterpret_cast<const uint32_t*>(row + (off - o));
    uint32_t w[5];
#pragma unroll
    for (int i = 0; i < 5; ++i) w[i] = wp[i];
    const __half2 sp = nv4_scale_pair(o ? (w[0] >> 16) : (w[0] & 0xffffu));   // {s_2b, s_2b + 1}
    const __half2 sc[2] = {__low2half2(sp), __high2half2(sp)};
    unsigned v[2][8];
#pragma unroll
    for (int k = 0; k < 4; ++k) {
        uint32_t d[4];
        e2m1x8_f16x2(__funnelshift_rc(w[k], w[k + 1], 16 + 8 * o), d);   // code bytes 4 k .. 4 k + 3
#pragma unroll
        for (int h = 0; h < 2; ++h) {   // h = 0: the low nibbles (dims 4 k ..), 1: the high ones (dims 16 + 4 k ..)
            const uint32_t sel = h == 0 ? 0x5410u : 0x7632u;
            const uint32_t p0 = __byte_perm(d[0], d[1], sel), p1 = __byte_perm(d[2], d[3], sel);
            const __half2 v0 = __hmul2(*reinterpret_cast<const __half2*>(&p0), sc[h]);
            const __half2 v1 = __hmul2(*reinterpret_cast<const __half2*>(&p1), sc[h]);
            v[h][2 * k] = *reinterpret_cast<const unsigned*>(&v0);
            v[h][2 * k + 1] = *reinterpret_cast<const unsigned*>(&v1);
        }
    }
#pragma unroll
    for (int h = 0; h < 2; ++h)
#pragma unroll
        for (int c = 0; c < 2; ++c)
            *reinterpret_cast<uint4*>(out + h * 16 + c * 8) = make_uint4(v[h][4 * c], v[h][4 * c + 1], v[h][4 * c + 2], v[h][4 * c + 3]);
}

// STG tiles' INT8 codes in flight, one fp16 tile (K, then V)
template <int STG> struct VSmem {
    alignas(16) int8_t kc[STG][VT][HD];
    alignas(16) int8_t vc[STG][VT][HD];
    alignas(16) uint16_t ks[STG][VT][NSC];
    alignas(16) uint16_t vs[STG][VT][NSC];
    alignas(16) __half tile[VT][VROW];
    int row[VSPAN];                  // pool row of each entry of the span, -1 masked
};
// NVFP4: STG tiles' raw rows in flight (NV4_SROW apart), one fp16 tile. The smaller staging leaves room for one more
// block on an SM than the INT8 layout does.
template <int STG> struct VSmem4 {
    alignas(16) unsigned char kr[STG][VT * NV4_SROW];
    alignas(16) unsigned char vr[STG][VT * NV4_SROW];
    alignas(16) __half tile[VT][VROW];
    int row[VSPAN];
};
template <int STG, bool FP4> using VSmemOf = std::conditional_t<FP4, VSmem4<STG>, VSmem<STG>>;
__device__ __forceinline__ void v_wait(int pending) {   // cp.async groups still allowed in flight
    switch (pending) {
        case 0: cp_async_wait<0>(); break;
        case 1: cp_async_wait<1>(); break;
        case 2: cp_async_wait<2>(); break;
        case 3: cp_async_wait<3>(); break;
        case 4: cp_async_wait<4>(); break;
        case 5: cp_async_wait<5>(); break;
        case 6: cp_async_wait<6>(); break;
        default: cp_async_wait<7>(); break;
    }
}

__device__ __forceinline__ void ldsm_x4(uint32_t (&r)[4], const void* p) {
    const unsigned s = (unsigned) __cvta_generic_to_shared(p);
    asm volatile("ldmatrix.sync.aligned.m8n8.x4.shared.b16 {%0,%1,%2,%3}, [%4];\n"
                 : "=r"(r[0]), "=r"(r[1]), "=r"(r[2]), "=r"(r[3]) : "r"(s));
}
__device__ __forceinline__ void ldsm_x4_t(uint32_t (&r)[4], const void* p) {
    const unsigned s = (unsigned) __cvta_generic_to_shared(p);
    asm volatile("ldmatrix.sync.aligned.m8n8.x4.trans.shared.b16 {%0,%1,%2,%3}, [%4];\n"
                 : "=r"(r[0]), "=r"(r[1]), "=r"(r[2]), "=r"(r[3]) : "r"(s));
}
__device__ __forceinline__ float v_ex2(float x) {
    float y;
    asm("ex2.approx.ftz.f32 %0, %1;\n" : "=f"(y) : "f"(x));
    return y;
}
// eight INT8 codes times their fp16 group scale, as eight fp16 (NInfer's sparse_gqa_expand): offset-binary bytes become
// the exact halves 1024 + (code + 128), minus 1152 the code, then one rounding of the product
__device__ __forceinline__ uint4 v_expand8(uint2 packed, __half scale) {
    unsigned out[4];
    const __half2 s2 = __halves2half2(scale, scale);
    const unsigned bias = 0x64806480u;
#pragma unroll
    for (int i = 0; i < 4; ++i) {
        const unsigned word = (i < 2 ? packed.x : packed.y) ^ 0x80808080u;
        const unsigned bits = __byte_perm(word, 0x64646464u, (i & 1) ? 0x4342 : 0x4140);
        const __half2 codes = __hsub2(*reinterpret_cast<const __half2*>(&bits), *reinterpret_cast<const __half2*>(&bias));
        const __half2 value = __hmul2(codes, s2);
        out[i] = *reinterpret_cast<const unsigned*>(&value);
    }
    return make_uint4(out[0], out[1], out[2], out[3]);
}

// The two warps' partials of a row combined, warp 1's into warp 0's (aliases the tiles once they are read).
template <int RP> struct VCombine {
    float acc[RP][G][HD];
    float m[RP][G], l[RP][G];
};

// RP rows a block, NW warps (two a row, the rest only stage and expand), STG tiles staged ahead
// FP4: the pools are NVFP4 rows (rotated K/V, q arrives rotated): the raw 144-byte rows are staged into the int8 slots
// and each 32-value block is decoded once to the fp16 tile (E2M1 value x E4M3 scale per 16, exact in fp16)
template <int RP, int NW, int STG, bool SEG, bool FP4 = false>
__global__ void __launch_bounds__(32 * NW) verify_attn(AttnArgs a) {
    if constexpr (G == 8) {
        using Sm = VSmemOf<STG, FP4>;
        static_assert(NW >= 2 * RP && sizeof(VCombine<RP>) <= sizeof(Sm) && STG <= 4, "verify_attn: shape");
        extern __shared__ __align__(16) unsigned char smem_raw[];
        Sm& sm = *reinterpret_cast<Sm*>(smem_raw);
        constexpr int NT = 32 * NW;
        pdl_launch_dependents();
        pdl_wait();
        const int span = blockIdx.x, kvh = blockIdx.y, z = blockIdx.z;
        const int t = threadIdx.x, lane = t & 31, warp = t >> 5, gid = lane >> 2, lid = lane & 3;
        int first = 0, len = a.n_rows;
        if constexpr (SEG) {
            const QsaSeg rw = a.tab.rows[z];
            if (rw.slot < 0) return;
            first = rw.first;
            len = rw.len;
        }
        // the packet of RP rows z falls in; it runs as one block when every row selects its whole prefix
        const int leader = first + (z - first) / RP * RP;
        const int pend = min(leader + RP, first + len);
        bool all_prefix = true;
        int max_ids = 0;
        for (int r = leader; r < pend; ++r) {
            const int32_t* st = a.steps + (size_t) r * kStepCount;
            const int w = __ldg(st + kStepWidth);
            all_prefix = all_prefix && w == __ldg(st + kStepNKv);
            max_ids = max(max_ids, w);
        }
        int r0 = leader, nr = pend - leader;
        if (!all_prefix) {
            r0 = z;
            nr = 1;
            max_ids = __ldg(a.steps + (size_t) z * kStepCount + kStepWidth);
        } else if (z != leader) {
            return;
        }
        const int e0 = span * VSPAN;
        if (e0 >= max_ids) return;   // the merge reads only the spans a row's width reaches
        const int ntiles = min(VTPS, (max_ids - e0 + VT - 1) / VT);
        const QsaAttnPools pools = SEG ? a.tab.slots[a.tab.rows[z].slot].pools() : a.p;
        const int32_t* ids = a.ids + (size_t) r0 * a.cap;
        const int g = warp >> 1, w = warp & 1;   // this warp's row of the packet and its 16 entries of each tile
        const bool live = g < nr && g < RP;
        const int row = r0 + (live ? g : 0);
        const int n_ids = __ldg(a.steps + (size_t) row * kStepCount + kStepWidth);
        // the query heads as the B operand (dimensions x heads), fp16
        uint32_t qf[HD / 16][2];
        {
            const float* q = a.q + ((size_t) row * (a.n_kv_heads * G) + kvh * G + gid) * HD + 2 * lid;
#pragma unroll
            for (int k = 0; k < HD / 16; ++k) {
                const float2 x0 = __ldg(reinterpret_cast<const float2*>(q + 16 * k));
                const float2 x1 = __ldg(reinterpret_cast<const float2*>(q + 16 * k + 8));
                qf[k][0] = pack_h2(x0.x, x0.y);
                qf[k][1] = pack_h2(x1.x, x1.y);
            }
        }
        for (int j = t; j < ntiles * VT; j += NT) {
            const int e = e0 + j;
            int r = -1;
            if (e < max_ids) {
                const int cell = all_prefix ? e : __ldg(ids + e);
                const int page = pools.page_table[cell / a.page_size];
                if (page >= 0) r = (page * a.n_kv_heads + kvh) * a.page_size + (cell % a.page_size);
            }
            sm.row[j] = r;
        }
        auto stage = [&](int i, bool key) {
            const int* rr = sm.row + i * VT;
            if constexpr (FP4) {
                const uint8_t* src4 = key ? pools.k_q4 : pools.v_q4;
                unsigned char* d4 = key ? sm.kr[i % STG] : sm.vr[i % STG];   // rows NV4_SROW apart
                constexpr int PIECES = NV4_ROWB / 16;
                for (int j = t; j < VT * PIECES; j += NT) {
                    const int c = j / PIECES, o = j % PIECES;
                    const long long r = rr[c];
                    if (r >= 0) cp_async16(d4 + c * NV4_SROW + o * 16, src4 + r * NV4_ROWB + o * 16);
                    else *reinterpret_cast<uint4*>(d4 + c * NV4_SROW + o * 16) = make_uint4(0, 0, 0, 0);
                }
            } else {
                int8_t(*dst)[HD] = key ? sm.kc[i % STG] : sm.vc[i % STG];
                uint16_t(*dsc)[NSC] = key ? sm.ks[i % STG] : sm.vs[i % STG];
                const int8_t* src = key ? pools.k_q : pools.v_q;
                const uint16_t* ssc = key ? pools.k_scale : pools.v_scale;
                for (int j = t; j < VT * (HD / 16); j += NT) {
                    const int c = j / (HD / 16), o = j % (HD / 16);
                    const long long r = rr[c];
                    if (r >= 0) cp_async16(&dst[c][o * 16], src + r * HD + o * 16);
                    else *reinterpret_cast<uint4*>(&dst[c][o * 16]) = make_uint4(0, 0, 0, 0);
                }
                for (int c = t; c < VT; c += NT) {
                    const long long r = rr[c];
                    if (r >= 0) cp_async8(&dsc[c][0], ssc + r * NSC);
                    else *reinterpret_cast<uint2*>(&dsc[c][0]) = make_uint2(0, 0);
                }
            }
        };
        auto expand = [&](int i, bool key) {
            if constexpr (FP4) {
                const unsigned char* s4 = key ? sm.kr[i % STG] : sm.vr[i % STG];
                for (int j = t; j < VT * (HD / 32); j += NT) {
                    const int c = j / (HD / 32), b = j % (HD / 32);
                    nv4_expand_block(s4 + c * NV4_SROW, b, &sm.tile[c][b * 32]);
                }
            } else {
                const int8_t(*src)[HD] = key ? sm.kc[i % STG] : sm.vc[i % STG];
                const uint16_t(*sc)[NSC] = key ? sm.ks[i % STG] : sm.vs[i % STG];
                for (int j = t; j < VT * (HD / 8); j += NT) {
                    const int c = j / (HD / 8), o = j % (HD / 8);
                    const uint2 packed = *reinterpret_cast<const uint2*>(&src[c][o * 8]);
                    *reinterpret_cast<uint4*>(&sm.tile[c][o * 8]) =
                        v_expand8(packed, __ushort_as_half(sc[c][o * 8 / KV_Q8_GROUP]));
                }
            }
        };
        constexpr float SL2 = 1.4426950408889634f / 16.0f;   // log2(e) / sqrt(head_dim)
        const float NEG = -INFINITY;
        float acc[HD / 16][4];
#pragma unroll
        for (int n = 0; n < HD / 16; ++n) acc[n][0] = acc[n][1] = acc[n][2] = acc[n][3] = 0.0f;
        float m_run[2] = {NEG, NEG}, l_run[2] = {0.0f, 0.0f};   // heads 2 lid and 2 lid + 1, log2 domain
        __syncthreads();   // the span's rows
        // commit groups K0 V0 K1 V1 ...: tile j's K is group 2 j, its V group 2 j + 1
        const int pro = min(STG, ntiles);
        for (int j = 0; j < pro; ++j) {
            stage(j, true);
            cp_async_commit();
            stage(j, false);
            cp_async_commit();
        }
#pragma unroll 1
        for (int i = 0; i < ntiles; ++i) {
            const int issued = 2 * min(ntiles, STG + i);
            v_wait(issued - (2 * i + 1));
            __syncthreads();
            expand(i, true);
            __syncthreads();
            const bool more = i + STG < ntiles;
            if (more) {
                stage(i + STG, true);
                cp_async_commit();
            }
            uint32_t pb[2] = {0u, 0u};
            float al[2] = {1.0f, 1.0f};
            if (live) {
                // four independent accumulators over the dimensions (k mod 4), added pairwise
                float sq[4][4] = {};
#pragma unroll
                for (int k = 0; k < HD / 16; ++k) {
                    uint32_t af[4];
                    ldsm_x4(af, &sm.tile[w * 16 + (lane & 7) + ((lane >> 3) & 1) * 8][k * 16 + (lane >> 4) * 8]);
                    mma_16816(sq[k & 3], af, qf[k][0], qf[k][1]);
                }
                float sc[4];
#pragma unroll
                for (int j = 0; j < 4; ++j) sc[j] = (sq[0][j] + sq[1][j]) + (sq[2][j] + sq[3][j]);
                // sc: entries (w*16 + gid, w*16 + gid + 8) x heads (2 lid, 2 lid + 1)
                const int eb = e0 + i * VT + w * 16 + gid;
                const bool v0 = eb < n_ids && sm.row[i * VT + w * 16 + gid] >= 0;
                const bool v1 = eb + 8 < n_ids && sm.row[i * VT + w * 16 + gid + 8] >= 0;
                const float x0 = v0 ? sc[0] * SL2 : NEG, x1 = v0 ? sc[1] * SL2 : NEG;
                const float x2 = v1 ? sc[2] * SL2 : NEG, x3 = v1 ? sc[3] * SL2 : NEG;
                float mx0 = fmaxf(x0, x2), mx1 = fmaxf(x1, x3);
#pragma unroll
                for (int o = 4; o <= 16; o <<= 1) {
                    mx0 = fmaxf(mx0, __shfl_xor_sync(0xffffffffu, mx0, o));
                    mx1 = fmaxf(mx1, __shfl_xor_sync(0xffffffffu, mx1, o));
                }
                const float mn0 = fmaxf(m_run[0], mx0), mn1 = fmaxf(m_run[1], mx1);
                // a head with no valid entry yet keeps -inf: zero probabilities, scale one
                const float b0 = mn0 == NEG ? 0.0f : mn0, b1 = mn1 == NEG ? 0.0f : mn1;
                al[0] = mn0 == NEG ? 1.0f : v_ex2(m_run[0] - mn0);
                al[1] = mn1 == NEG ? 1.0f : v_ex2(m_run[1] - mn1);
                m_run[0] = mn0;
                m_run[1] = mn1;
                const float p0 = v_ex2(x0 - b0), p1 = v_ex2(x1 - b1), p2 = v_ex2(x2 - b0), p3 = v_ex2(x3 - b1);
                l_run[0] = fmaf(l_run[0], al[0], p0 + p2);
                l_run[1] = fmaf(l_run[1], al[1], p1 + p3);
                // the probabilities as the B operand (entries x heads), NInfer's compact_probabilities exchange
                const uint32_t pk0 = pack_h2(p0, p1), pk1 = pack_h2(p2, p3);
                const int src = lid * 8 + gid / 2;
                const unsigned sel = (gid & 1) ? 0x7632 : 0x5410;
                pb[0] = __byte_perm(__shfl_sync(0xffffffffu, pk0, src), __shfl_sync(0xffffffffu, pk0, src + 4), sel);
                pb[1] = __byte_perm(__shfl_sync(0xffffffffu, pk1, src), __shfl_sync(0xffffffffu, pk1, src + 4), sel);
            }
            v_wait(issued + (more ? 1 : 0) - (2 * i + 2));
            __syncthreads();   // the K tile read, V's codes here
            expand(i, false);
            __syncthreads();
            if (more) {
                stage(i + STG, false);
                cp_async_commit();
            }
            if (live) {
#pragma unroll
                for (int n = 0; n < HD / 16; ++n) {
                    acc[n][0] *= al[0];
                    acc[n][1] *= al[1];
                    acc[n][2] *= al[0];
                    acc[n][3] *= al[1];
                    uint32_t af[4];
                    ldsm_x4_t(af, &sm.tile[w * 16 + (lane & 7) + (lane >> 4) * 8][n * 16 + ((lane >> 3) & 1) * 8]);
                    mma_16816(acc[n], af, pb[0], pb[1]);
                }
            }
        }
#pragma unroll
        for (int o = 4; o <= 16; o <<= 1) {
            l_run[0] += __shfl_xor_sync(0xffffffffu, l_run[0], o);
            l_run[1] += __shfl_xor_sync(0xffffffffu, l_run[1], o);
        }
        // warp 1's partial into warp 0's: weights from the larger maximum, acc0 * w0 + acc1 * w1
        VCombine<RP>& cb = *reinterpret_cast<VCombine<RP>*>(smem_raw);
        __syncthreads();   // every tile read
        if (live && w == 1) {
#pragma unroll
            for (int n = 0; n < HD / 16; ++n) {
                cb.acc[g][2 * lid][16 * n + gid] = acc[n][0];
                cb.acc[g][2 * lid + 1][16 * n + gid] = acc[n][1];
                cb.acc[g][2 * lid][16 * n + gid + 8] = acc[n][2];
                cb.acc[g][2 * lid + 1][16 * n + gid + 8] = acc[n][3];
            }
            if (gid == 0) {
                cb.m[g][2 * lid] = m_run[0]; cb.m[g][2 * lid + 1] = m_run[1];
                cb.l[g][2 * lid] = l_run[0]; cb.l[g][2 * lid + 1] = l_run[1];
            }
        }
        __syncthreads();
        if (!live || w != 0) return;
        float w0[2], w1[2], mc[2];
#pragma unroll
        for (int j = 0; j < 2; ++j) {
            const float m1 = cb.m[g][2 * lid + j], l1 = cb.l[g][2 * lid + j];
            mc[j] = fmaxf(m_run[j], m1);
            w0[j] = l_run[j] > 0.0f ? v_ex2(m_run[j] - mc[j]) : 0.0f;
            w1[j] = l1 > 0.0f ? v_ex2(m1 - mc[j]) : 0.0f;
            l_run[j] = fmaf(l1, w1[j], l_run[j] * w0[j]);
        }
        float* part_acc = a.scratch + (size_t) row * (size_t) a.stride;
        float* part_m = part_acc + (size_t) a.n_chunks * a.n_kv_heads * G * HD;
        float* part_l = part_m + (size_t) a.n_chunks * a.n_kv_heads * G;
        const int slot = kvh * a.n_chunks + span;
        float* pa = part_acc + (size_t) slot * G * HD;
#pragma unroll
        for (int n = 0; n < HD / 16; ++n) {
            pa[(2 * lid) * HD + 16 * n + gid] = fmaf(cb.acc[g][2 * lid][16 * n + gid], w1[0], acc[n][0] * w0[0]);
            pa[(2 * lid + 1) * HD + 16 * n + gid] = fmaf(cb.acc[g][2 * lid + 1][16 * n + gid], w1[1], acc[n][1] * w0[1]);
            pa[(2 * lid) * HD + 16 * n + gid + 8] = fmaf(cb.acc[g][2 * lid][16 * n + gid + 8], w1[0], acc[n][2] * w0[0]);
            pa[(2 * lid + 1) * HD + 16 * n + gid + 8] =
                fmaf(cb.acc[g][2 * lid + 1][16 * n + gid + 8], w1[1], acc[n][3] * w0[1]);
        }
        if (gid == 0) {
            part_m[slot * G + 2 * lid] = mc[0];
            part_m[slot * G + 2 * lid + 1] = mc[1];
            part_l[slot * G + 2 * lid] = l_run[0];
            part_l[slot * G + 2 * lid + 1] = l_run[1];
        }
    }
}

// One query head of one row: verify_attn's chunks (one a span) in ascending order, in the log2 domain.
__global__ void __launch_bounds__(THREADS) verify_attn_merge(AttnArgs a) {
    extern __shared__ __align__(16) float msm[];
    float* s_w = msm;
    float* s_l = msm + a.n_chunks;
    __shared__ float s_red[WARPS];
    pdl_launch_dependents();
    pdl_wait();
    const int h = blockIdx.x, qi = blockIdx.y, d = threadIdx.x;
    const float* part_acc = a.scratch + (size_t) qi * (size_t) a.stride;
    const float* part_m = part_acc + (size_t) a.n_chunks * a.n_kv_heads * G * HD;
    const float* part_l = part_m + (size_t) a.n_chunks * a.n_kv_heads * G;
    const int n_ids = __ldg(a.steps + (size_t) qi * kStepCount + kStepWidth);
    const int nc = min(a.n_chunks, (n_ids + VSPAN - 1) / VSPAN);
    const int kvh = h / G, hl = h % G;
    float mx = -INFINITY;
    for (int c = d; c < nc; c += THREADS) {
        const int slot = kvh * a.n_chunks + c;
        const float m = part_m[slot * G + hl], l = part_l[slot * G + hl];
        s_w[c] = m;
        s_l[c] = l;
        if (l > 0.0f) mx = fmaxf(mx, m);
    }
    constexpr int PRE = 36;
    const float* pa = part_acc + ((size_t) (kvh * a.n_chunks) * G + hl) * HD + d;
    const size_t cs = (size_t) G * HD;
    float xp[PRE];
#pragma unroll
    for (int j = 0; j < PRE; ++j) xp[j] = j < nc ? pa[(size_t) j * cs] : 0.0f;
    mx = warp_max(mx);
    if ((d & 31) == 0) s_red[d >> 5] = mx;
    __syncthreads();
    float M = s_red[0];
#pragma unroll
    for (int w = 1; w < WARPS; ++w) M = fmaxf(M, s_red[w]);
    for (int c = d; c < nc; c += THREADS) s_w[c] = s_l[c] > 0.0f ? v_ex2(s_w[c] - M) : 0.0f;
    __syncthreads();
    float L = 0.0f, acc = 0.0f;
#pragma unroll
    for (int j = 0; j < PRE; ++j) {
        if (j >= nc) break;
        const float w = s_w[j];
        if (w == 0.0f) continue;
        L = fmaf(s_l[j], w, L);
        acc = fmaf(xp[j], w, acc);
    }
    for (int c = PRE; c < nc; ++c) {
        const float w = s_w[c];
        if (w == 0.0f) continue;
        L = fmaf(s_l[c], w, L);
        acc = fmaf(pa[(size_t) c * cs], w, acc);
    }
    const int n_head = a.n_kv_heads * G;
    float o = L > 0.0f ? acc / L : 0.0f;
    if (a.rot) {   // rotated pools: the merged head is in the rotated domain, turned back as attn_merge_dev does
        // (the same butterflies: each warp its 32 elements' lane bits, then each thread the high bits of its column)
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
    if (p.k_q4 != nullptr || p.v_q4 != nullptr)   // --kv q4_0 / nvfp4: packed blocks, staged into the int8 rows (mode 5/6)
        return (p.k_q4 != nullptr && p.v_q4 != nullptr && a16(p.k_q4) && a16(p.v_q4) &&
                ((uintptr_t) p.k_q4 & 7) == 0) ? (p.kv_fp4 ? 6 : 5) : -1;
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

// The launch shapes (a row's arithmetic is the same in each): a one-row call takes one row a block with six helper warps
// and all four tiles of a span staged at once; a wider call two rows a block (one sequence's whole-prefix rows share
// the tiles), one tile staged ahead.
constexpr int VNW_ONE = 8, VSTG_ONE = 4;
constexpr int VRP_WIDE = 2, VNW_WIDE = 2 * VRP_WIDE, VSTG_WIDE = 1;
template <bool SEG, bool FP4 = false> void verify_attn_launch(AttnArgs a, int n_rows, cudaStream_t st, void* merge_after) {
    a.n_chunks = v_spans(a.cap);
    const dim3 grid((unsigned) v_spans(a.cap), (unsigned) a.n_kv_heads, (unsigned) n_rows);
    if (n_rows == 1) {
        constexpr auto k = verify_attn<1, VNW_ONE, VSTG_ONE, SEG, FP4>;
        constexpr size_t bytes = sizeof(VSmemOf<VSTG_ONE, FP4>);
        opt_in_merge<(FP4 ? 8 : 4) + SEG>(k, bytes);
        launch_pdl(k, grid, dim3(32 * VNW_ONE), bytes, st, a);
    } else {
        constexpr auto k = verify_attn<VRP_WIDE, VNW_WIDE, VSTG_WIDE, SEG, FP4>;
        constexpr size_t bytes = sizeof(VSmemOf<VSTG_WIDE, FP4>);
        opt_in_merge<(FP4 ? 10 : 6) + SEG>(k, bytes);
        launch_pdl(k, grid, dim3(32 * VNW_WIDE), bytes, st, a);
    }
    if (merge_after != nullptr) cudaStreamWaitEvent(st, (cudaEvent_t) merge_after, 0);
    const size_t mbytes = (size_t) 2 * a.n_chunks * sizeof(float);
    launch_pdl(verify_attn_merge, dim3((unsigned) (a.n_kv_heads * G), (unsigned) n_rows), dim3(THREADS), mbytes, st, a);
}

}  // namespace

bool qsa_dec_attn_supported(const QsaAttnPools& pools, const QsaShapes& s) {
    return s.head_dim == HD && s.n_head == (int64_t) G * s.n_head_kv && kv_mode_of(pools) >= 0 &&
           pools.page_table != nullptr;
}

void qsa_dec_attn(const float* q, const QsaAttnPools& pools, const int32_t* ids, const int32_t* steps, int64_t cap,
                  const QsaShapes& s, float* scratch, float* attn, int64_t n_q, void* stream, const float* q_full,
                  float* attn_gated, void* xq, void* merge_after, bool rotate_out) {
    if (n_q <= 0) return;
    if (!Q4_NS::qsa_dec_attn_supported(pools, s) || cap <= 0 || !scratch || !ids || !steps || n_q > 65535) {
        basalt::log::error("basalt", "qsa_dec_attn: unsupported geometry, pools or buffers");
        std::exit(1);
    }
    const int mode = kv_mode_of(pools);
    AttnArgs a;
    a.q = q; a.p = pools; a.ids = ids; a.steps = steps;
    a.n_kv_heads = (int) s.n_head_kv; a.page_size = (int) s.page_size;
    a.n_chunks = (int) ((cap + CHUNK - 1) / CHUNK); a.cap = (int) cap;
    a.stride = (long long) qsa_decode_attn_scratch_floats(cap, s);
    a.scale = 1.0f / sqrtf((float) HD);
    a.scratch = scratch; a.attn = attn;
    a.q_full = attn_gated != nullptr ? q_full : nullptr;
    a.attn_gated = q_full != nullptr ? attn_gated : nullptr;
    cudaStream_t st = (cudaStream_t) stream;
    a.xq = a.attn_gated != nullptr ? xq : nullptr;
    a.rot = rotate_out;
    const dim3 grid((unsigned) a.n_chunks, (unsigned) s.n_head_kv, (unsigned) n_q);
    if (mode == 6 && G == 8 && pools.kv_rot) {   // a rotated NVFP4 pool: q arrives rotated; the merge un-turns when asked (rotate_out). An unrotated pool (nvfp4-direct) takes the chunk kernel below
        a.n_rows = (int) n_q;
        verify_attn_launch<false, true>(a, (int) n_q, st, merge_after);
        const cudaError_t e = cudaGetLastError();
        if (e != cudaSuccess) {
            basalt::log::error("basalt", "qsa_dec_attn: %s", cudaGetErrorString(e));
            std::exit(1);
        }
        return;
    } else if (mode == 6) {   // NVFP4 codes: the caller keeps q and the codes in one space (rotated `--kv nvfp4`, unrotated `--kv nvfp4-direct`); the merge un-turns when the caller asks (rotate_out)
        constexpr size_t bytes = sizeof(ChunkSmem<6>);
        opt_in<6>(attn_chunk_v2<6, false>, bytes);
        launch_pdl(attn_chunk_v2<6, false>, grid, dim3(THREADS), bytes, st, a);
    } else if (mode == 5) {   // Q4_0 stores rotated keys; same tail as NVFP4
        constexpr size_t bytes = sizeof(ChunkSmem<5>);
        opt_in<5>(attn_chunk_v2<5, false>, bytes);
        launch_pdl(attn_chunk_v2<5, false>, grid, dim3(THREADS), bytes, st, a);
    } else if (mode == 1 && n_q == 1 && cap >= 8192) {   // the draft layer's wide window (verify's cap is a few thousand cells)
        a.chunk = 0;
        a.n_chunks = max_draft_chunks(cap);
        constexpr size_t bytes = sizeof(DSmem);
        static std::atomic<bool> done[64];
        const int dev = opt_in_device("draft_attn");
        if (!done[dev].load(std::memory_order_acquire)) {
            opt_in_check(cudaFuncSetAttribute(draft_attn_chunk, cudaFuncAttributeMaxDynamicSharedMemorySize, (int) bytes),
                         "draft_attn");
            cudaFuncSetAttribute(draft_attn_chunk, cudaFuncAttributePreferredSharedMemoryCarveout, 100);   // a hint
            done[dev].store(true, std::memory_order_release);
        }
        launch_pdl(draft_attn_chunk, dim3((unsigned) a.n_chunks, (unsigned) s.n_head_kv, 1u), dim3(DTHREADS), bytes, st, a);
    } else if (mode == 1 && G == 8) {
        a.n_rows = (int) n_q;
        verify_attn_launch<false>(a, (int) n_q, st, merge_after);
        const cudaError_t e = cudaGetLastError();
        if (e != cudaSuccess) {
            basalt::log::error("basalt", "qsa_dec_attn: %s", cudaGetErrorString(e));
            std::exit(1);
        }
        return;
    } else if (mode == 1) {
        constexpr size_t bytes = sizeof(ChunkSmem<1>);
        opt_in<1>(attn_chunk_v2<1, false>, bytes);
        launch_pdl(attn_chunk_v2<1, false>, grid, dim3(THREADS), bytes, st, a);
    } else {
        constexpr size_t bytes = sizeof(ChunkSmem<0>);
        opt_in<0>(attn_chunk_v2<0, false>, bytes);
        launch_pdl(attn_chunk_v2<0, false>, grid, dim3(THREADS), bytes, st, a);
    }
    const size_t mbytes = (size_t) (2 * a.n_chunks + WARPS + HD) * sizeof(float);
    if (merge_after != nullptr) cudaStreamWaitEvent(st, (cudaEvent_t) merge_after, 0);
    if (a.chunk == 0) {
        opt_in_merge<0>(draft_merge, mbytes);
        launch_pdl(draft_merge, dim3((unsigned) s.n_head, (unsigned) n_q), dim3(THREADS), mbytes, st, a);
    } else {
        opt_in_merge<1>(attn_merge_v2, mbytes);
        launch_pdl(attn_merge_v2, dim3((unsigned) s.n_head, (unsigned) n_q), dim3(THREADS), mbytes, st, a);
    }
    const cudaError_t e = cudaGetLastError();
    if (e != cudaSuccess) {
        basalt::log::error("basalt", "qsa_dec_attn: %s", cudaGetErrorString(e));
        std::exit(1);
    }
}

void qsa_dec_attn_seg(const float* q, const QsaSegTable& t, int mode, const int32_t* ids, const int32_t* steps,
                      int64_t cap, const QsaShapes& s, float* scratch, float* attn, int64_t n_q, void* stream,
                      const float* q_full, float* attn_gated, void* xq, bool rotate_out) {
    if (n_q <= 0) return;
    if (s.head_dim != HD || s.n_head != (int64_t) G * s.n_head_kv || cap <= 0 || !scratch || !ids || !steps ||
        n_q > 65535 || t.n_rows < n_q) {
        basalt::log::error("basalt", "qsa_dec_attn_seg: unsupported geometry, table or buffers");
        std::exit(1);
    }
    if (mode != 0 && mode != 1 && mode != 5 && mode != 6) {
        basalt::log::error("basalt", "qsa_dec_attn_seg: unsupported mode %d (0 fp16, 1 int8, 5 q4_0, 6 nvfp4)", mode);
        std::exit(1);
    }
    if (rotate_out && mode != 5 && mode != 6) {
        basalt::log::error("basalt", "qsa_dec_attn_seg: rotate_out is only for the rotated modes 5/6");
        std::exit(1);
    }
    if (!rotate_out && (mode == 5 || mode == 6) && q_full != nullptr) {
        // the merge would read H·o; the gate is a function of the un-rotated value, so it cannot run there
        basalt::log::error("basalt", "qsa_dec_attn_seg: mode %d needs rotate_out to gate in the merge", mode);
        std::exit(1);
    }
    AttnArgs a;
    a.q = q; a.tab = t; a.ids = ids; a.steps = steps;
    a.n_kv_heads = (int) s.n_head_kv; a.page_size = (int) s.page_size;
    a.n_chunks = (int) ((cap + CHUNK - 1) / CHUNK); a.cap = (int) cap;
    a.stride = (long long) qsa_decode_attn_scratch_floats(cap, s);
    a.scale = 1.0f / sqrtf((float) HD);
    a.scratch = scratch; a.attn = attn;
    a.q_full = attn_gated != nullptr ? q_full : nullptr;
    a.attn_gated = q_full != nullptr ? attn_gated : nullptr;
    cudaStream_t st = (cudaStream_t) stream;
    a.xq = a.attn_gated != nullptr ? xq : nullptr;
    a.rot = rotate_out;
    const dim3 grid((unsigned) a.n_chunks, (unsigned) s.n_head_kv, (unsigned) n_q);
    if ((mode == 1 || mode == 6) && G == 8) {
        if (mode == 6) verify_attn_launch<true, true>(a, (int) n_q, st, nullptr);
        else verify_attn_launch<true>(a, (int) n_q, st, nullptr);
        const cudaError_t e = cudaGetLastError();
        if (e != cudaSuccess) {
            basalt::log::error("basalt", "qsa_dec_attn_seg: %s", cudaGetErrorString(e));
            std::exit(1);
        }
        return;
    } else if (mode == 1) {   // INT8
        constexpr size_t bytes = sizeof(ChunkSmem<1>);
        opt_in<2>(attn_chunk_v2<1, true>, bytes);
        launch_pdl(attn_chunk_v2<1, true>, grid, dim3(THREADS), bytes, st, a);
    } else if (mode == 6) {   // NVFP4: each row's pools from its slot, the packed blocks staged into int8 rows
        constexpr size_t bytes = sizeof(ChunkSmem<6>);
        opt_in<8>(attn_chunk_v2<6, true>, bytes);
        launch_pdl(attn_chunk_v2<6, true>, grid, dim3(THREADS), bytes, st, a);
    } else if (mode == 5) {   // Q4_0: rotated keys too, its blocks staged the same way
        constexpr size_t bytes = sizeof(ChunkSmem<5>);
        opt_in<7>(attn_chunk_v2<5, true>, bytes);
        launch_pdl(attn_chunk_v2<5, true>, grid, dim3(THREADS), bytes, st, a);
    } else {   // FP16
        constexpr size_t bytes = sizeof(ChunkSmem<0>);
        opt_in<3>(attn_chunk_v2<0, true>, bytes);
        launch_pdl(attn_chunk_v2<0, true>, grid, dim3(THREADS), bytes, st, a);
    }
    const size_t mbytes = (size_t) (2 * a.n_chunks + WARPS + HD) * sizeof(float);
    opt_in_merge<1>(attn_merge_v2, mbytes);
    launch_pdl(attn_merge_v2, dim3((unsigned) s.n_head, (unsigned) n_q), dim3(THREADS), mbytes, st, a);
    const cudaError_t e = cudaGetLastError();
    if (e != cudaSuccess) {
        basalt::log::error("basalt", "qsa_dec_attn_seg: %s", cudaGetErrorString(e));
        std::exit(1);
    }
}

}  // namespace Q4_NS
