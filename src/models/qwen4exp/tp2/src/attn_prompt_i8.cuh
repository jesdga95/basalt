// Attention over a prompt chunk on INT8 tensor cores (included by kernels.cu after attn_prompt.cuh; FNX_PFX_ATTN_I8, on by default on NVIDIA).
//
// Strata's prompt_attn_i8v3_kernel (src/kernels/cuda/qsa_prompt_attn.cu) adapted to the split's K/V pages and to the cross-card merge: one block of
// four warps per (query row, KV head); a warp owns 64 of the 256 head dimensions; the K and V codes of 32 cells at a time come through cp.async into
// the warp's own stage (one stage each, so the warp needs no block barrier to reuse it); q.k and p.v are INT8 tensor-core products. The query (and,
// for p.v, the probabilities times the V scale) are split into three 8-bit parts per row (h, l: signed bytes, m: unsigned) so that the product with
// the exact int8 K/V codes carries 24 bits, as in Strata's kernel; the parts' exact int32 sums are joined in f32.
//
// Differences from Strata's kernel:
//  - the split's int8 K/V rows carry an fp16 scale per 32 values (KV8_GROUP), Strata's per 64: a warp's 64 dimensions have TWO scales a cell. q.k adds the
//    two 32-dimension k-steps' joined sums scaled each by its group's K scale; p.v runs its three-part product once with p scaled by the first group's V
//    scale (the columns of dimensions 0..31 take that result) and once with the second group's (dimensions 32..63): twice the p.v products.
//  - the keys of a row are the card's own: the QSA cell list of this card (cells + t * QSA_MAXSEL, n_cells[t]) or, dense, its rows 0 .. kv_owned - 1,
//    through the page table of KvPages.
//  - the output is the card's partial (acc, max, sum) per head for k_pf_attn_merge (natural-log max), not the normalised attention.
//  - q is the split's qg rows (query then gate, 2 * HD floats a head).
#if !FNX_HIP && FNX_ARCH >= 75
namespace {

constexpr int AI_CH = 32;          // cells a chunk
constexpr int AI_THREADS = 128;    // four warps, 64 dimensions each
constexpr int AI_G = ATT_QPK;      // query heads of a KV head
static_assert(HD == 256 && AI_G <= 16 && KV8_GROUP == 32, "k_pf_attn_i8: four 64-dimension warps, two 32-value scale groups each");

__device__ __forceinline__ void ai_imma(int* c, const uint32_t* a, const uint32_t* b) {
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ < 800
    asm volatile(
        "mma.sync.aligned.m8n8k16.row.col.s32.s8.s8.s32 {%0,%1}, {%2}, {%3}, {%0,%1};\n"
        "mma.sync.aligned.m8n8k16.row.col.s32.s8.s8.s32 {%0,%1}, {%4}, {%5}, {%0,%1};\n"
        : "+r"(c[0]), "+r"(c[1])
        : "r"(a[0]), "r"(b[0]), "r"(a[2]), "r"(b[1]));
    asm volatile(
        "mma.sync.aligned.m8n8k16.row.col.s32.s8.s8.s32 {%0,%1}, {%2}, {%3}, {%0,%1};\n"
        "mma.sync.aligned.m8n8k16.row.col.s32.s8.s8.s32 {%0,%1}, {%4}, {%5}, {%0,%1};\n"
        : "+r"(c[2]), "+r"(c[3])
        : "r"(a[1]), "r"(b[0]), "r"(a[3]), "r"(b[1]));
#else
    asm volatile("mma.sync.aligned.m16n8k32.row.col.s32.s8.s8.s32 {%0,%1,%2,%3}, {%4,%5,%6,%7}, {%8,%9}, {%0,%1,%2,%3};\n"
                 : "+r"(c[0]), "+r"(c[1]), "+r"(c[2]), "+r"(c[3])
                 : "r"(a[0]), "r"(a[1]), "r"(a[2]), "r"(a[3]), "r"(b[0]), "r"(b[1]));
#endif
}
// the low part's product: unsigned A (0..255), signed B
__device__ __forceinline__ void ai_imma_us(int* c, const uint32_t* a, const uint32_t* b) {
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ < 800
    asm volatile(
        "mma.sync.aligned.m8n8k16.row.col.s32.u8.s8.s32 {%0,%1}, {%2}, {%3}, {%0,%1};\n"
        "mma.sync.aligned.m8n8k16.row.col.s32.u8.s8.s32 {%0,%1}, {%4}, {%5}, {%0,%1};\n"
        : "+r"(c[0]), "+r"(c[1])
        : "r"(a[0]), "r"(b[0]), "r"(a[2]), "r"(b[1]));
    asm volatile(
        "mma.sync.aligned.m8n8k16.row.col.s32.u8.s8.s32 {%0,%1}, {%2}, {%3}, {%0,%1};\n"
        "mma.sync.aligned.m8n8k16.row.col.s32.u8.s8.s32 {%0,%1}, {%4}, {%5}, {%0,%1};\n"
        : "+r"(c[2]), "+r"(c[3])
        : "r"(a[1]), "r"(b[0]), "r"(a[3]), "r"(b[1]));
#else
    asm volatile("mma.sync.aligned.m16n8k32.row.col.s32.u8.s8.s32 {%0,%1,%2,%3}, {%4,%5,%6,%7}, {%8,%9}, {%0,%1,%2,%3};\n"
                 : "+r"(c[0]), "+r"(c[1]), "+r"(c[2]), "+r"(c[3])
                 : "r"(a[0]), "r"(a[1]), "r"(a[2]), "r"(a[3]), "r"(b[0]), "r"(b[1]));
#endif
}
// x (|x| <= 127) as X = rint(x * 65536) = h * 65536 + l * 256 + m exactly: h, l signed bytes, m an unsigned one
__device__ __forceinline__ void ai_split3(float x, int& h, int& l, int& m) {
    const int X = __float2int_rn(x * 65536.0f);
    h = (X + 32768) >> 16;
    const int r = X - (h << 16);
    l = r >> 8;
    m = r & 255;
}
__device__ __forceinline__ uint32_t ai_pack4(int a, int b, int c, int d) {
    return (uint32_t) (a & 0xff) | ((uint32_t) (b & 0xff) << 8) | ((uint32_t) (c & 0xff) << 16) | ((uint32_t) (d & 0xff) << 24);
}
__device__ __forceinline__ float ai_join3(int h, int l, int m) { return (float) h + (float) ((l << 8) + m) * (1.0f / 65536.0f); }
// four words of four bytes each (word i = cell i) -> four words of the same byte position across the cells
__device__ __forceinline__ void ai_tr4x4(uint32_t w0, uint32_t w1, uint32_t w2, uint32_t w3, uint32_t* o) {
    const uint32_t t0 = __byte_perm(w0, w1, 0x5140), t1 = __byte_perm(w0, w1, 0x7362);
    const uint32_t t2 = __byte_perm(w2, w3, 0x5140), t3 = __byte_perm(w2, w3, 0x7362);
    o[0] = __byte_perm(t0, t2, 0x5410);
    o[1] = __byte_perm(t0, t2, 0x7632);
    o[2] = __byte_perm(t1, t3, 0x5410);
    o[3] = __byte_perm(t1, t3, 0x7632);
}
__device__ __forceinline__ int ai_swz(int cell, int byte) {   // byte offset of (cell, byte) in a warp's stage slice of 64 bytes a cell
    return cell * 64 + ((((byte >> 4) ^ (cell >> 1)) & 3) << 4) + (byte & 15);
}
__device__ __forceinline__ void ai_cp16(void* smem, const void* gmem, bool valid) {
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ < 800
    uint4* dst = reinterpret_cast<uint4*>(smem);
    *dst = valid ? *reinterpret_cast<const uint4*>(gmem) : make_uint4(0, 0, 0, 0);
#else
    const unsigned sa = (unsigned) __cvta_generic_to_shared(smem);
    asm volatile("cp.async.cg.shared.global [%0], [%1], 16, %2;\n" ::"r"(sa), "l"(gmem), "r"(valid ? 16 : 0));
#endif
}
__device__ __forceinline__ void ai_commit() {
#if !defined(__CUDA_ARCH__) || __CUDA_ARCH__ >= 800
    asm volatile("cp.async.commit_group;\n" ::);
#endif
}
__device__ __forceinline__ void ai_wait1() {
#if !defined(__CUDA_ARCH__) || __CUDA_ARCH__ >= 800
    asm volatile("cp.async.wait_group 1;\n" ::);
#endif
}

struct AiSmem {
    int8_t kv[4][2][AI_CH][64];     // warp, K/V, cell, the warp's 64 dimensions in 16-byte pieces XOR-swizzled by the cell
    float sc[4][2][AI_CH][2];       // warp, K/V, cell, the two 32-value groups' scales
    float part[4][AI_G][AI_CH + 1]; // q.k of each warp's dimensions (the real head rows only)
    float p[AI_G][AI_CH + 1];
    float alpha[16];
    float lsum[16];
    float mrow[16];
};

__global__ void __launch_bounds__(AI_THREADS, 3) k_pf_attn_i8(const float* __restrict__ qg, const __half* __restrict__ kc, const __half* __restrict__ vc,
                                                              KvPages g, const int* __restrict__ pos0p, const int* __restrict__ cells,
                                                              const int* __restrict__ n_cells, int card, int C, int r0, float* __restrict__ part) {
    extern __shared__ __align__(16) unsigned char ai_raw[];
    AiSmem& S = *reinterpret_cast<AiSmem*>(ai_raw);
    const int tq = r0 + blockIdx.x, kvh = blockIdx.y;
    const int* list = cells && n_cells[tq] >= 0 ? cells + (size_t) tq * QSA_MAXSEL : nullptr;
    const int n = list ? n_cells[tq] : kv_owned(*pos0p + tq, card);
    const int t = threadIdx.x, lane = t & 31, warp = t >> 5;
    const int gid = lane >> 2, tig = lane & 3;
    const int dim0 = warp * 64;
    const float* q = qg + ((size_t) tq * NQH + (size_t) kvh * AI_G) * 2 * HD;
    if (t < 16) {
        S.mrow[t] = -INFINITY;
        S.lsum[t] = 0.0f;
        S.alpha[t] = 0.0f;
    }

    // q: rows gid / gid + 8 (heads; 12..15 are padding), this warp's 64 dimensions as the A fragments of two k-steps of 32: three 8-bit parts with a
    // scale per row
    uint32_t qa[3][2][4];
    float qinv[2];
    {
        float x[2][2][2][4];   // [row half][k-step][k half][4 dimensions]
        float mx[2] = {0.0f, 0.0f};
#pragma unroll
        for (int rh = 0; rh < 2; ++rh) {
            const int row = gid + rh * 8;
#pragma unroll
            for (int ks = 0; ks < 2; ++ks)
#pragma unroll
                for (int kh = 0; kh < 2; ++kh) {
                    float4 v = make_float4(0.f, 0.f, 0.f, 0.f);
                    if (row < AI_G) v = *reinterpret_cast<const float4*>(q + (size_t) row * 2 * HD + dim0 + ks * 32 + kh * 16 + tig * 4);
                    x[rh][ks][kh][0] = v.x; x[rh][ks][kh][1] = v.y; x[rh][ks][kh][2] = v.z; x[rh][ks][kh][3] = v.w;
                    mx[rh] = fmaxf(mx[rh], fmaxf(fmaxf(fabsf(v.x), fabsf(v.y)), fmaxf(fabsf(v.z), fabsf(v.w))));
                }
#pragma unroll
            for (int o = 1; o < 4; o <<= 1) mx[rh] = fmaxf(mx[rh], __shfl_xor_sync(0xffffffffu, mx[rh], o));
        }
        float up[2];
#pragma unroll
        for (int rh = 0; rh < 2; ++rh) {
            up[rh] = mx[rh] > 0.0f ? 127.0f / mx[rh] : 0.0f;
            qinv[rh] = mx[rh] * (1.0f / 127.0f);
        }
#pragma unroll
        for (int ks = 0; ks < 2; ++ks)
#pragma unroll
            for (int r = 0; r < 4; ++r) {   // a0: row gid, k 0..15 half; a1: row gid + 8; a2: row gid, k 16..31; a3
                const int rh = r & 1, kh = r >> 1;
                int hh[4], ll[4], mm[4];
#pragma unroll
                for (int e = 0; e < 4; ++e) ai_split3(x[rh][ks][kh][e] * up[rh], hh[e], ll[e], mm[e]);
                qa[0][ks][r] = ai_pack4(hh[0], hh[1], hh[2], hh[3]);
                qa[1][ks][r] = ai_pack4(ll[0], ll[1], ll[2], ll[3]);
                qa[2][ks][r] = ai_pack4(mm[0], mm[1], mm[2], mm[3]);
            }
    }

    const int n_chunks = (n + AI_CH - 1) / AI_CH;
    const int8_t* kb = reinterpret_cast<const int8_t*>(kc);
    const int8_t* vb = reinterpret_cast<const int8_t*>(vc);
    auto cell_of = [&](int c) -> int { return c < n ? (list ? __ldg(list + c) : c) : -1; };
    // a cell's first code byte (from the layer's K or V pointer) and first scale (halves from it); -1: no cell
    auto rows_of = [&](int cell, long long& rb, long long& rs) {
        if (cell < 0) {
            rb = rs = -1;
            return;
        }
        rb = (long long) kvq_row(g, cell) + (long long) kvh * HD;
        rs = (long long) kvq_scale(g, cell) + (long long) kvh * (HD / KV8_GROUP);
    };
    // this warp's 64-dimension slice of K (kv = 0) or V (1) of the chunk whose cells the lanes hold, and the cells' two scales
    auto issue = [&](long long rb, long long rs, int kv) {
        const int8_t* pool = kv == 0 ? kb : vb;
#pragma unroll
        for (int j = 0; j < 4; ++j) {
            const int idx = lane + 32 * j, cell = idx >> 2, pc = idx & 3;
            const long long rr = __shfl_sync(0xffffffffu, rb, cell);
            const bool ok = rr >= 0;
            const size_t off = ok ? (size_t) rr + dim0 + pc * 16 : 0;
            ai_cp16(&S.kv[warp][kv][0][0] + ai_swz(cell, pc * 16), pool + off, ok);
        }
        const __half* sc = kv == 0 ? kc : vc;
        S.sc[warp][kv][lane][0] = rb >= 0 ? __half2float(sc[rs + warp * 2]) : 0.0f;
        S.sc[warp][kv][lane][1] = rb >= 0 ? __half2float(sc[rs + warp * 2 + 1]) : 0.0f;
    };
    // Software prefetch buffer for sm_75 (no cp.async): loads next K chunk into registers during Softmax + PV
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ < 800
    auto load_reg = [&](long long rb, long long rs, int kv, uint4 (&r)[4], float (&sc_r)[2]) {
        const int8_t* pool = kv == 0 ? kb : vb;
#pragma unroll
        for (int j = 0; j < 4; ++j) {
            const int idx = lane + 32 * j, cell = idx >> 2, pc = idx & 3;
            const long long rr = __shfl_sync(0xffffffffu, rb, cell);
            const size_t off = rr >= 0 ? (size_t) rr + dim0 + pc * 16 : 0;
            r[j] = rr >= 0 ? *reinterpret_cast<const uint4*>(pool + off) : make_uint4(0, 0, 0, 0);
        }
        const __half* sc = kv == 0 ? kc : vc;
        sc_r[0] = rb >= 0 ? __half2float(sc[rs + warp * 2]) : 0.0f;
        sc_r[1] = rb >= 0 ? __half2float(sc[rs + warp * 2 + 1]) : 0.0f;
    };
    auto store_reg = [&](int kv, const uint4 (&r)[4], const float (&sc_r)[2]) {
#pragma unroll
        for (int j = 0; j < 4; ++j) {
            const int idx = lane + 32 * j, cell = idx >> 2, pc = idx & 3;
            *reinterpret_cast<uint4*>(&S.kv[warp][kv][0][0] + ai_swz(cell, pc * 16)) = r[j];
        }
        S.sc[warp][kv][lane][0] = sc_r[0];
        S.sc[warp][kv][lane][1] = sc_r[1];
    };
#endif
    long long rb_nxt, rs_nxt;
    rows_of(cell_of(lane), rb_nxt, rs_nxt);   // chunk 0
    issue(rb_nxt, rs_nxt, 0);
    ai_commit();
    issue(rb_nxt, rs_nxt, 1);
    ai_commit();
    rows_of(cell_of(AI_CH + lane), rb_nxt, rs_nxt);   // chunk 1
    int cell_nn = cell_of(2 * AI_CH + lane);          // chunk 2
    __syncthreads();

    const float scale_log2 = 1.4426950408889634f / sqrtf((float) HD);
    float acc[8][4];
#pragma unroll
    for (int j = 0; j < 8; ++j) acc[j][0] = acc[j][1] = acc[j][2] = acc[j][3] = 0.0f;
    const int8_t* K = &S.kv[warp][0][0][0];
    const int8_t* V = &S.kv[warp][1][0][0];

    for (int ci = 0; ci < n_chunks; ++ci) {
        const int c0 = ci * AI_CH;
        const bool more = ci + 1 < n_chunks;
        ai_wait1();   // K(ci) is in (pending: V(ci))
        __syncwarp();
        // q.k over this warp's 64 dimensions: n-tile nt holds cells nt * 8 .. + 7 (column n = cell nt * 8 + n); the two k-steps are the two 32-value groups
#pragma unroll
        for (int nt = 0; nt < AI_CH / 8; ++nt) {
            const int cell = nt * 8 + gid;
            const int c = nt * 8 + 2 * tig;
            float sa[4] = {0.f, 0.f, 0.f, 0.f};
#pragma unroll
            for (int ks = 0; ks < 2; ++ks) {
                int ch[4] = {0, 0, 0, 0}, cl[4] = {0, 0, 0, 0}, cm[4] = {0, 0, 0, 0};
                uint32_t b[2];
                b[0] = *reinterpret_cast<const uint32_t*>(K + ai_swz(cell, ks * 32 + tig * 4));
                b[1] = *reinterpret_cast<const uint32_t*>(K + ai_swz(cell, ks * 32 + 16 + tig * 4));
                ai_imma(ch, qa[0][ks], b);
                ai_imma(cl, qa[1][ks], b);
                ai_imma_us(cm, qa[2][ks], b);
                const float s0 = S.sc[warp][0][c][ks], s1 = S.sc[warp][0][c + 1][ks];
                sa[0] += ai_join3(ch[0], cl[0], cm[0]) * s0;
                sa[1] += ai_join3(ch[1], cl[1], cm[1]) * s1;
                sa[2] += ai_join3(ch[2], cl[2], cm[2]) * s0;
                sa[3] += ai_join3(ch[3], cl[3], cm[3]) * s1;
            }
            S.part[warp][gid][c] = sa[0] * qinv[0];
            S.part[warp][gid][c + 1] = sa[1] * qinv[0];
            if (gid + 8 < AI_G) {
                S.part[warp][gid + 8][c] = sa[2] * qinv[1];
                S.part[warp][gid + 8][c + 1] = sa[3] * qinv[1];
            }
        }
        __syncwarp();   // every lane has read K(ci) and its scales
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ < 800
        uint4 pref_r[4];
        float pref_sc[2];
        if (more) load_reg(rb_nxt, rs_nxt, 0, pref_r, pref_sc);
#else
        if (more) issue(rb_nxt, rs_nxt, 0);
        ai_commit();
#endif
        __syncthreads();
        // online softmax over the four warps' sums (fixed order): rows 0..11, 8 threads a row
        if (t < AI_G * 8) {
            const int r = t >> 3, sub = t & 7;
            float x[4], mx = -INFINITY;
#pragma unroll
            for (int j = 0; j < 4; ++j) {
                const int c = sub * 4 + j;
                x[j] = c0 + c < n ? (((S.part[0][r][c] + S.part[1][r][c]) + S.part[2][r][c]) + S.part[3][r][c]) * scale_log2 : -INFINITY;
                mx = fmaxf(mx, x[j]);
            }
#pragma unroll
            for (int o = 1; o < 8; o <<= 1) mx = fmaxf(mx, __shfl_xor_sync(0xffffffffu, mx, o));
            const float m_old = S.mrow[r];
            const float m_new = fmaxf(m_old, mx);
            float sum = 0.0f;
#pragma unroll
            for (int j = 0; j < 4; ++j) {
                const float e = x[j] == -INFINITY ? 0.0f : exp2f(x[j] - m_new);
                S.p[r][sub * 4 + j] = e;
                sum += e;
            }
#pragma unroll
            for (int o = 1; o < 8; o <<= 1) sum += __shfl_xor_sync(0xffffffffu, sum, o);
            __syncwarp();
            if (sub == 0) {
                const float a = m_old == -INFINITY ? 0.0f : exp2f(m_old - m_new);
                S.alpha[r] = a;
                S.lsum[r] = fmaf(S.lsum[r], a, sum);
                S.mrow[r] = m_new;
            }
        }
        __syncthreads();
        ai_wait1();   // V(ci) is in (pending: K(ci + 1))
        __syncwarp();
        // p.v over this warp's 64 dimensions: A = p * v_scale (rows gid / gid + 8, k = the chunk's 32 cells) in three parts scaled per row, once for each
        // 32-value group's V scale; B = V (k = cells, n-tile j column n = dimension n * 8 + j): columns 0..3 are the first group's dimensions, 4..7 the second's
        {
            uint32_t pa[2][3][4];
            float pinv[2][2];   // [group][row half]
#pragma unroll
            for (int gq = 0; gq < 2; ++gq) {
                float a[4][4], mx[2] = {0.0f, 0.0f};
#pragma unroll
                for (int r = 0; r < 4; ++r) {   // a0: row gid, cells tig * 4 ..; a1: row gid + 8; a2 / a3: cells 16 + ...
                    const int row = gid + (r & 1) * 8, cb = (r >> 1) * 16 + tig * 4;
#pragma unroll
                    for (int e = 0; e < 4; ++e) {
                        a[r][e] = row < AI_G ? S.p[row][cb + e] * S.sc[warp][1][cb + e][gq] : 0.0f;
                        mx[r & 1] = fmaxf(mx[r & 1], a[r][e]);
                    }
                }
                float up[2];
#pragma unroll
                for (int rh = 0; rh < 2; ++rh) {
#pragma unroll
                    for (int o = 1; o < 4; o <<= 1) mx[rh] = fmaxf(mx[rh], __shfl_xor_sync(0xffffffffu, mx[rh], o));
                    up[rh] = mx[rh] > 0.0f ? 127.0f / mx[rh] : 0.0f;
                    pinv[gq][rh] = mx[rh] * (1.0f / 127.0f);
                }
#pragma unroll
                for (int r = 0; r < 4; ++r) {
                    int hh[4], ll[4], mm[4];
#pragma unroll
                    for (int e = 0; e < 4; ++e) ai_split3(a[r][e] * up[r & 1], hh[e], ll[e], mm[e]);
                    pa[gq][0][r] = ai_pack4(hh[0], hh[1], hh[2], hh[3]);
                    pa[gq][1][r] = ai_pack4(ll[0], ll[1], ll[2], ll[3]);
                    pa[gq][2][r] = ai_pack4(mm[0], mm[1], mm[2], mm[3]);
                }
            }
            // B: this thread's 8 dimensions (gid * 8 .. + 7) of cells tig * 4 .. + 3 (b0) and 16 + tig * 4 .. + 3 (b1)
            uint32_t bv[2][8];   // [k half][dimension j]
#pragma unroll
            for (int kh = 0; kh < 2; ++kh) {
                uint32_t lo[4], hi[4];
#pragma unroll
                for (int e = 0; e < 4; ++e) {
                    const uint2 w = *reinterpret_cast<const uint2*>(V + ai_swz(kh * 16 + tig * 4 + e, gid * 8));
                    lo[e] = w.x;
                    hi[e] = w.y;
                }
                ai_tr4x4(lo[0], lo[1], lo[2], lo[3], &bv[kh][0]);
                ai_tr4x4(hi[0], hi[1], hi[2], hi[3], &bv[kh][4]);
            }
            __syncwarp();   // every lane has read V(ci) and its scales
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ < 800
            if (more) {
                store_reg(0, pref_r, pref_sc);
                issue(rb_nxt, rs_nxt, 1);
            }
#else
            if (more) issue(rb_nxt, rs_nxt, 1);
            ai_commit();
#endif
            const float a0 = S.alpha[gid], a1 = S.alpha[gid + 8];
            const int gsel = tig >> 1;   // this lane's output columns 2 tig, 2 tig + 1 are dimensions of group tig / 2
#pragma unroll
            for (int j = 0; j < 8; ++j) {
                int ch[2][4], cl[2][4], cm[2][4];
                const uint32_t b[2] = {bv[0][j], bv[1][j]};
#pragma unroll
                for (int gq = 0; gq < 2; ++gq) {
                    ch[gq][0] = ch[gq][1] = ch[gq][2] = ch[gq][3] = 0;
                    cl[gq][0] = cl[gq][1] = cl[gq][2] = cl[gq][3] = 0;
                    cm[gq][0] = cm[gq][1] = cm[gq][2] = cm[gq][3] = 0;
                    ai_imma(ch[gq], pa[gq][0], b);
                    ai_imma(cl[gq], pa[gq][1], b);
                    ai_imma_us(cm[gq], pa[gq][2], b);
                }
                const float v0 = (gsel ? ai_join3(ch[1][0], cl[1][0], cm[1][0]) * pinv[1][0] : ai_join3(ch[0][0], cl[0][0], cm[0][0]) * pinv[0][0]);
                const float v1 = (gsel ? ai_join3(ch[1][1], cl[1][1], cm[1][1]) * pinv[1][0] : ai_join3(ch[0][1], cl[0][1], cm[0][1]) * pinv[0][0]);
                const float v2 = (gsel ? ai_join3(ch[1][2], cl[1][2], cm[1][2]) * pinv[1][1] : ai_join3(ch[0][2], cl[0][2], cm[0][2]) * pinv[0][1]);
                const float v3 = (gsel ? ai_join3(ch[1][3], cl[1][3], cm[1][3]) * pinv[1][1] : ai_join3(ch[0][3], cl[0][3], cm[0][3]) * pinv[0][1]);
                acc[j][0] = fmaf(acc[j][0], a0, v0);
                acc[j][1] = fmaf(acc[j][1], a0, v1);
                acc[j][2] = fmaf(acc[j][2], a1, v2);
                acc[j][3] = fmaf(acc[j][3], a1, v3);
            }
        }
        rows_of(cell_nn, rb_nxt, rs_nxt);
        cell_nn = cell_of((ci + 3) * AI_CH + lane);
    }
    __syncthreads();
    // this card's partial for the heads of the KV head: acc, then the running max (natural log) and sum
#pragma unroll
    for (int j = 0; j < 8; ++j) {   // column 2 * tig is dimension 16 * tig + j, column 2 * tig + 1 dimension 16 * tig + 8 + j
        const int d0 = dim0 + 16 * tig + j, d1 = d0 + 8;
        {
            const int h = kvh * AI_G + gid, k = h / ATT_OWN, hl = h % ATT_OWN;
            float* dst = part + (((size_t) k * C + tq) * ATT_OWN + hl) * AP_W;
            dst[d0] = acc[j][0];
            dst[d1] = acc[j][1];
        }
        if (gid + 8 < AI_G) {
            const int h = kvh * AI_G + gid + 8, k = h / ATT_OWN, hl = h % ATT_OWN;
            float* dst = part + (((size_t) k * C + tq) * ATT_OWN + hl) * AP_W;
            dst[d0] = acc[j][2];
            dst[d1] = acc[j][3];
        }
    }
    if (warp == 0 && tig == 0) {
        {
            const int h = kvh * AI_G + gid, k = h / ATT_OWN, hl = h % ATT_OWN;
            float* dst = part + (((size_t) k * C + tq) * ATT_OWN + hl) * AP_W;
            dst[HD] = S.mrow[gid] * 0.6931471805599453f;   // the running max is in log2 units; the merge takes natural logs
            dst[HD + 1] = S.lsum[gid];
        }
        if (gid + 8 < AI_G) {
            const int h = kvh * AI_G + gid + 8, k = h / ATT_OWN, hl = h % ATT_OWN;
            float* dst = part + (((size_t) k * C + tq) * ATT_OWN + hl) * AP_W;
            dst[HD] = S.mrow[gid + 8] * 0.6931471805599453f;
            dst[HD + 1] = S.lsum[gid + 8];
        }
    }
}

#if FNX_ARCH < 80
// Turing sm_75 QSA 8-token Block-Union Q8->FP16 HMMA.1688 FlashAttention:
// groups 8 consecutive query tokens into one CTA (64 rows = 4 warps x 16-row HMMA.1688 tiles),
// cutting K/V HBM reads by ~6-8x and replacing 3-part INT8 IMMA with zero-I2F FP16 unpack + HMMA.1688.
constexpr int AU_TGRP = 8;
constexpr int AU_WIN = 16384;

__device__ __forceinline__ void au_mma1688(float& d0, float& d1, float& d2, float& d3, uint32_t a0, uint32_t a1, uint32_t b0) {
    asm volatile("mma.sync.aligned.m16n8k8.row.col.f32.f16.f16.f32 {%0,%1,%2,%3}, {%4,%5}, {%6}, {%0,%1,%2,%3};\n"
                 : "+f"(d0), "+f"(d1), "+f"(d2), "+f"(d3)
                 : "r"(a0), "r"(a1), "r"(b0));
}
__device__ __forceinline__ void au_ldsm_x4(uint32_t& r0, uint32_t& r1, uint32_t& r2, uint32_t& r3, const void* p) {
    asm volatile("ldmatrix.sync.aligned.m8n8.x4.shared.b16 {%0,%1,%2,%3}, [%4];"
                 : "=r"(r0), "=r"(r1), "=r"(r2), "=r"(r3)
                 : "r"((unsigned) __cvta_generic_to_shared(p)));
}
__device__ __forceinline__ void au_ldsm_x4_tr(uint32_t& r0, uint32_t& r1, uint32_t& r2, uint32_t& r3, const void* p) {
    asm volatile("ldmatrix.sync.aligned.m8n8.x4.trans.shared.b16 {%0,%1,%2,%3}, [%4];"
                 : "=r"(r0), "=r"(r1), "=r"(r2), "=r"(r3)
                 : "r"((unsigned) __cvta_generic_to_shared(p)));
}
__device__ __forceinline__ void au_unpack_i8x4(uint32_t w, __half2 sc2, __half2& out01, __half2& out23) {
    const uint32_t u = w ^ 0x80808080u;
    const uint32_t raw01 = __byte_perm(u, 0x6400u, 0x5150);
    const uint32_t raw23 = __byte_perm(u, 0x6400u, 0x5352);
    const uint32_t neg1152_bits = 0xE480E480u;
    const __half2 neg1152 = *reinterpret_cast<const __half2*>(&neg1152_bits);
    out01 = __hmul2(__hadd2(*reinterpret_cast<const __half2*>(&raw01), neg1152), sc2);
    out23 = __hmul2(__hadd2(*reinterpret_cast<const __half2*>(&raw23), neg1152), sc2);
}
__device__ __forceinline__ float au_fast_exp2f(float x) {
    float y;
    asm volatile("ex2.approx.ftz.f32 %0, %1;" : "=f"(y) : "f"(x));
    return y;
}

__global__ void __launch_bounds__(256, 4) k_qsa_build_union(
    const int* __restrict__ sel_ids, int sel_cap, const int* __restrict__ sel_count,
    const int* __restrict__ pos0p, int card, int r0, int rows,
    int* __restrict__ u_cells, uint8_t* __restrict__ u_masks, int* __restrict__ u_counts, int u_cap) {
    __shared__ __align__(16) uint8_t s_bm[AU_WIN];
    __shared__ int s_n[AU_TGRP];
    __shared__ int s_dense[AU_TGRP];
    __shared__ int s_p0[AU_TGRP];
    __shared__ int s_p1[AU_TGRP];
    __shared__ int s_woff[8];
    __shared__ int s_w0, s_wlen, s_maxc, s_out_base;

    const int g = blockIdx.x, tid = threadIdx.x, warp = tid >> 5, lane = tid & 31, g0 = r0 + g * AU_TGRP;
    if (warp == 0) {
        int n_t = 0, is_d = 0, last_c = -1;
        if (lane < AU_TGRP && g * AU_TGRP + lane < rows) {
            const int tq = g0 + lane;
            const int sc = (sel_ids && sel_count && sel_count[tq] >= 0) ? sel_count[tq] : -1;
            if (sc < 0) {
                is_d = 1;
                n_t = kv_owned(*pos0p + tq, card);
                if (n_t > 0) last_c = n_t - 1;
            } else {
                n_t = sc;
                if (n_t > 0) last_c = sel_ids[(size_t) tq * sel_cap + (n_t - 1)];
            }
        }
        if (lane < AU_TGRP) {
            s_n[lane] = n_t;
            s_dense[lane] = is_d;
            s_p0[lane] = 0;
        }
        int mx = last_c;
        mx = max(mx, __shfl_xor_sync(0xffffffffu, mx, 1));
        mx = max(mx, __shfl_xor_sync(0xffffffffu, mx, 2));
        mx = max(mx, __shfl_xor_sync(0xffffffffu, mx, 4));
        if (lane == 0) {
            s_maxc = mx;
            s_out_base = 0;
        }
    }
    __syncthreads();

    int* out_cells = u_cells + (size_t) g * u_cap;
    uint8_t* out_masks = u_masks + (size_t) g * u_cap;
    const int maxc = s_maxc;

    while (true) {
        if (warp == 0) {
            int cur_c = 0x7fffffff, p0 = 0, n_t = 0, is_d = 0;
            const int* base = nullptr;
            if (lane < AU_TGRP) {
                p0 = s_p0[lane];
                n_t = s_n[lane];
                is_d = s_dense[lane];
                if (p0 < n_t) {
                    if (is_d) cur_c = p0;
                    else {
                        base = sel_ids + (size_t) (g0 + lane) * sel_cap;
                        cur_c = base[p0];
                    }
                }
            }
            int mn = cur_c;
            mn = min(mn, __shfl_xor_sync(0xffffffffu, mn, 1));
            mn = min(mn, __shfl_xor_sync(0xffffffffu, mn, 2));
            mn = min(mn, __shfl_xor_sync(0xffffffffu, mn, 4));
            mn = __shfl_sync(0xffffffffu, mn, 0);
            if (mn == 0x7fffffff) {
                if (lane == 0) s_w0 = -1;
            } else {
                const int w0 = mn & ~3, wend = min(w0 + AU_WIN, maxc + 1);
                if (lane == 0) {
                    s_w0 = w0;
                    s_wlen = wend - w0;
                }
                if (lane < AU_TGRP) {
                    int p1 = p0;
                    if (p0 < n_t && cur_c < wend) {
                        if (is_d) p1 = min(n_t, wend);
                        else if (base[n_t - 1] < wend) p1 = n_t;
                        else {
                            int l = p0, r = n_t;
                            while (l < r) {
                                const int mid = (l + r) >> 1;
                                if (base[mid] < wend) l = mid + 1;
                                else r = mid;
                            }
                            p1 = l;
                        }
                    }
                    s_p1[lane] = p1;
                }
            }
        }
        __syncthreads();
        const int w0 = s_w0;
        if (w0 < 0) break;
        const int wlen = s_wlen;

        const int clear_u4 = (wlen + 15) >> 4;
        uint4* bm_u4 = reinterpret_cast<uint4*>(s_bm);
        for (int i = tid; i < clear_u4; i += 256) bm_u4[i] = make_uint4(0u, 0u, 0u, 0u);
        __syncthreads();

        for (int t = 0; t < AU_TGRP; ++t) {
            const int p0 = s_p0[t], p1 = s_p1[t];
            if (p0 < p1) {
                const uint8_t bit = (uint8_t) (1u << t);
                if (s_dense[t]) {
                    for (int i = p0 + tid; i < p1; i += 256) s_bm[i - w0] |= bit;
                } else {
                    const int* base = sel_ids + (size_t) (g0 + t) * sel_cap;
                    for (int i = p0 + tid; i < p1; i += 256) s_bm[base[i] - w0] |= bit;
                }
                __syncthreads();
            }
        }
        if (tid < AU_TGRP) s_p0[tid] = s_p1[tid];

        const int slice = (((wlen + 7) / 8) + 3) & ~3;
        const int ws = warp * slice, we = min(ws + slice, wlen);
        int local_cnt = 0;
        if (ws < we) {
            const uint32_t* bm_u32 = reinterpret_cast<const uint32_t*>(s_bm);
            for (int wi = (ws >> 2) + lane; wi < (we >> 2); wi += 32) {
                const uint32_t word = bm_u32[wi];
                if (word != 0u) {
                    local_cnt += ((word & 0x000000ffu) != 0u) + ((word & 0x0000ff00u) != 0u) +
                                 ((word & 0x00ff0000u) != 0u) + ((word & 0xff000000u) != 0u);
                }
            }
            const int tail = (we & ~3);
            if (tail + lane < we) local_cnt += (s_bm[tail + lane] != 0);
        }
        local_cnt += __shfl_xor_sync(0xffffffffu, local_cnt, 16);
        local_cnt += __shfl_xor_sync(0xffffffffu, local_cnt, 8);
        local_cnt += __shfl_xor_sync(0xffffffffu, local_cnt, 4);
        local_cnt += __shfl_xor_sync(0xffffffffu, local_cnt, 2);
        local_cnt += __shfl_xor_sync(0xffffffffu, local_cnt, 1);
        if (lane == 0) s_woff[warp] = local_cnt;
        __syncthreads();

        const int base_out = s_out_base;
        if (warp == 0) {
            const int c = (lane < 8) ? s_woff[lane] : 0;
            int inc = c;
#pragma unroll
            for (int d = 1; d < 8; d <<= 1) {
                const int v = __shfl_up_sync(0xffffffffu, inc, d);
                if (lane >= d) inc += v;
            }
            if (lane < 8) s_woff[lane] = base_out + (inc - c);
            if (lane == 7) s_out_base = base_out + inc;
        }
        __syncthreads();
        if (ws < we && local_cnt > 0) {
            int dst_cur = s_woff[warp];
            const uint32_t lt_mask = (1u << lane) - 1u;
            for (int b = ws; b < we; b += 32) {
                const int idx = b + lane;
                const uint8_t m = (idx < we) ? s_bm[idx] : 0;
                const uint32_t hit = __ballot_sync(0xffffffffu, m != 0);
                if (hit == 0u) continue;
                if (m != 0) {
                    const int dst = dst_cur + __popc(hit & lt_mask);
                    out_cells[dst] = w0 + idx;
                    out_masks[dst] = m;
                }
                dst_cur += __popc(hit);
            }
        }
        __syncthreads();
    }
    if (tid == 0) u_counts[g] = s_out_base;
}

__global__ void __launch_bounds__(128, 1) k_pf_attn_union_hmma(
    const float* __restrict__ qg, const __half* __restrict__ kc, const __half* __restrict__ vc,
    KvPages g, const int* __restrict__ u_cells, const uint8_t* __restrict__ u_masks,
    const int* __restrict__ u_counts, int u_cap, int C, int r0, int rows, float* __restrict__ part) {
    static_assert(AI_G == 8 && HD == 256 && KV8_GROUP == 32, "k_pf_attn_union_hmma: Q4LITE geometry");
    constexpr int BR = 64, Bc = 32, NT = 128, C16 = 16, Q_REG_C16 = 12, Q_SPILL_C16 = C16 - Q_REG_C16, NC = Bc / 8, DT = 32, DT4 = 8;
    __shared__ __align__(16) __half s_KV[Bc * HD];
    __shared__ int s_cell[2][Bc];
    __shared__ uint8_t s_mask[2][Bc];
    __shared__ uint32_t s_tile_or[2];
    __shared__ uint4 s_qspill[Q_SPILL_C16][NT];

    const int tid = threadIdx.x, warp = tid >> 5, lane = tid & 31, t = tid & 3;
    const int grp = blockIdx.x, kv_h = blockIdx.y;
    const int q_tok0 = r0 + grp * AU_TGRP;
    const int q_end = r0 + rows;
    const int n_union = u_counts[grp];

    uint32_t q_reg[Q_REG_C16][4];
    for (int pass = 0; pass < BR / Bc; ++pass) {
        const int r_base = pass * Bc;
        for (int idx = tid; idx < (Bc * HD) / 4; idx += NT) {
            const int rl = (idx * 4) / HD, d0 = (idx * 4) % HD, r = r_base + rl;
            const int tok = q_tok0 + (r >> 3), hd = kv_h * 8 + (r & 7);
            float4 qv = make_float4(0.f, 0.f, 0.f, 0.f);
            if (tok < q_end) qv = __ldg(reinterpret_cast<const float4*>(qg + ((size_t) tok * NQH + hd) * 2 * HD + d0));
            const int c8_swz = (d0 >> 3) ^ (rl & 7);
            __half2* dst = reinterpret_cast<__half2*>(s_KV + rl * HD + c8_swz * 8 + (d0 & 4));
            dst[0] = __float22half2_rn(make_float2(qv.x, qv.y));
            dst[1] = __float22half2_rn(make_float2(qv.z, qv.w));
        }
        __syncthreads();
        if (warp >= pass * 2 && warp < (pass + 1) * 2) {
            const int rl0 = (warp - pass * 2) * 16, ld_r = tid & 15, ld_sub = (tid & 31) >> 4;
#pragma unroll
            for (int c16 = 0; c16 < Q_REG_C16; ++c16) {
                const int qc8 = (c16 * 2 + ld_sub) ^ (ld_r & 7);
                au_ldsm_x4(q_reg[c16][0], q_reg[c16][1], q_reg[c16][2], q_reg[c16][3], s_KV + (rl0 + ld_r) * HD + qc8 * 8);
            }
#pragma unroll
            for (int c16 = Q_REG_C16; c16 < C16; ++c16) {
                uint32_t q0, q1, q2, q3;
                const int qc8 = (c16 * 2 + ld_sub) ^ (ld_r & 7);
                au_ldsm_x4(q0, q1, q2, q3, s_KV + (rl0 + ld_r) * HD + qc8 * 8);
                s_qspill[c16 - Q_REG_C16][tid] = make_uint4(q0, q1, q2, q3);
            }
        }
        __syncthreads();
    }

    float m_hi = -INFINITY, m_lo = -INFINITY, l_hi = 0.0f, l_lo = 0.0f;
    float o_acc[DT][4];
#pragma unroll
    for (int dt = 0; dt < DT; ++dt) o_acc[dt][0] = o_acc[dt][1] = o_acc[dt][2] = o_acc[dt][3] = 0.0f;

    const float scale_log2 = 1.4426950408889634f / sqrtf((float) HD);
    const int8_t* kb = reinterpret_cast<const int8_t*>(kc);
    const int8_t* vb = reinterpret_cast<const int8_t*>(vc);
    const int* g_cells = u_cells + (size_t) grp * u_cap;
    const uint8_t* g_masks = u_masks + (size_t) grp * u_cap;
    const uint32_t w_bits = (3u << (warp * 2));
    const int r_hi = warp * 16 + (lane >> 2), r_lo = r_hi + 8;
    const uint32_t bit_hi = 1u << (r_hi >> 3), bit_lo = 1u << (r_lo >> 3);

    const int d16 = tid & 15, kl0 = tid >> 4;
    const size_t c_col = (size_t) kv_h * HD + (size_t) d16 * 16;
    const size_t s_col = (size_t) kv_h * (HD / KV8_GROUP) + (size_t) (d16 >> 1);

    auto load_meta = [&](int c_base, int slot) {
        if (tid < 32) {
            const int c = c_base + tid;
            const int cell = (c < n_union) ? __ldg(g_cells + c) : -1;
            const uint8_t msk = (c < n_union) ? __ldg(g_masks + c) : 0;
            s_cell[slot][tid] = cell;
            s_mask[slot][tid] = msk;
            uint32_t m_or = msk;
            for (int o = 16; o; o >>= 1) m_or |= __shfl_xor_sync(0xffffffffu, m_or, o);
            if (tid == 0) s_tile_or[slot] = m_or;
        }
    };
    auto fetch_kv = [&](const int8_t* codes, const __half* scales, int slot, uint4 (&r)[4], uint16_t (&sc)[4]) {
#pragma unroll
        for (int s = 0; s < 4; ++s) {
            const int cell = s_cell[slot][kl0 + s * 8];
            if (cell >= 0) {
                r[s] = __ldg(reinterpret_cast<const uint4*>(codes + kvq_row(g, cell) + c_col));
                sc[s] = __ldg(reinterpret_cast<const uint16_t*>(scales + kvq_scale(g, cell) + s_col));
            } else {
                r[s] = make_uint4(0, 0, 0, 0);
                sc[s] = 0;
            }
        }
    };
    auto unpack_kv = [&](const uint4 (&r)[4], const uint16_t (&sc)[4]) {
#pragma unroll
        for (int s = 0; s < 4; ++s) {
            const int kl = kl0 + s * 8;
            const int off0 = kl * HD + ((d16 * 2 + 0) ^ (kl & 7)) * 8;
            const int off1 = kl * HD + ((d16 * 2 + 1) ^ (kl & 7)) * 8;
            const __half2 sc2 = __half2half2(__ushort_as_half(sc[s]));
            __half2 ha, hb, hc, hd;
            au_unpack_i8x4(r[s].x, sc2, ha, hb);
            au_unpack_i8x4(r[s].y, sc2, hc, hd);
            *reinterpret_cast<uint4*>(s_KV + off0) = make_uint4(
                *reinterpret_cast<const uint32_t*>(&ha), *reinterpret_cast<const uint32_t*>(&hb),
                *reinterpret_cast<const uint32_t*>(&hc), *reinterpret_cast<const uint32_t*>(&hd));
            au_unpack_i8x4(r[s].z, sc2, ha, hb);
            au_unpack_i8x4(r[s].w, sc2, hc, hd);
            *reinterpret_cast<uint4*>(s_KV + off1) = make_uint4(
                *reinterpret_cast<const uint32_t*>(&ha), *reinterpret_cast<const uint32_t*>(&hb),
                *reinterpret_cast<const uint32_t*>(&hc), *reinterpret_cast<const uint32_t*>(&hd));
        }
    };

    int slot = 0;
    if (n_union > 0) {
        load_meta(0, 0);
        __syncthreads();
    }

    for (int c0 = 0; c0 < n_union; c0 += Bc) {
        const int next_c = c0 + Bc, next_slot = slot ^ 1;
        if (s_tile_or[slot] == 0u) {
            if (next_c < n_union) {
                load_meta(next_c, next_slot);
                __syncthreads();
            }
            slot = next_slot;
            continue;
        }

        {
            uint4 kr[4];
            uint16_t ksc[4];
            fetch_kv(kb, kc, slot, kr, ksc);
            unpack_kv(kr, ksc);
        }
        __syncthreads();
        uint4 vr[4];
        uint16_t vsc[4];
        fetch_kv(vb, vc, slot, vr, vsc);
        if (next_c < n_union) load_meta(next_c, next_slot);

        const bool warp_active = ((s_tile_or[slot] & w_bits) != 0u);
        uint32_t p_reg[NC][2];
        if (warp_active) {
            float s_acc[NC][4];
#pragma unroll
            for (int nt = 0; nt < NC; ++nt) s_acc[nt][0] = s_acc[nt][1] = s_acc[nt][2] = s_acc[nt][3] = 0.0f;
            const int ld_r = tid & 15, ld_sub = (tid & 31) >> 4;
            auto qk_c16 = [&](int c16, uint32_t qa0, uint32_t qa1, uint32_t qb0, uint32_t qb1) {
#pragma unroll
                for (int nt2 = 0; nt2 < NC / 2; ++nt2) {
                    uint32_t k00, k10, k01, k11;
                    const int kr = nt2 * 16 + ld_r, kc8 = (c16 * 2 + ld_sub) ^ (kr & 7);
                    au_ldsm_x4(k00, k10, k01, k11, s_KV + kr * HD + kc8 * 8);
                    au_mma1688(s_acc[nt2 * 2 + 0][0], s_acc[nt2 * 2 + 0][1], s_acc[nt2 * 2 + 0][2], s_acc[nt2 * 2 + 0][3], qa0, qa1, k00);
                    au_mma1688(s_acc[nt2 * 2 + 1][0], s_acc[nt2 * 2 + 1][1], s_acc[nt2 * 2 + 1][2], s_acc[nt2 * 2 + 1][3], qa0, qa1, k10);
                    au_mma1688(s_acc[nt2 * 2 + 0][0], s_acc[nt2 * 2 + 0][1], s_acc[nt2 * 2 + 0][2], s_acc[nt2 * 2 + 0][3], qb0, qb1, k01);
                    au_mma1688(s_acc[nt2 * 2 + 1][0], s_acc[nt2 * 2 + 1][1], s_acc[nt2 * 2 + 1][2], s_acc[nt2 * 2 + 1][3], qb0, qb1, k11);
                }
            };
#pragma unroll
            for (int c16 = 0; c16 < Q_REG_C16; ++c16)
                qk_c16(c16, q_reg[c16][0], q_reg[c16][1], q_reg[c16][2], q_reg[c16][3]);
#pragma unroll
            for (int c16 = Q_REG_C16; c16 < C16; ++c16) {
                const uint4 qs = s_qspill[c16 - Q_REG_C16][tid];
                qk_c16(c16, qs.x, qs.y, qs.z, qs.w);
            }
            float m_hi_loc = -INFINITY, m_lo_loc = -INFINITY;
#pragma unroll
            for (int nt = 0; nt < NC; ++nt) {
                const uint32_t m0 = s_mask[slot][nt * 8 + 2 * t + 0], m1 = s_mask[slot][nt * 8 + 2 * t + 1];
                s_acc[nt][0] = (m0 & bit_hi) ? (s_acc[nt][0] * scale_log2) : -INFINITY;
                s_acc[nt][1] = (m1 & bit_hi) ? (s_acc[nt][1] * scale_log2) : -INFINITY;
                s_acc[nt][2] = (m0 & bit_lo) ? (s_acc[nt][2] * scale_log2) : -INFINITY;
                s_acc[nt][3] = (m1 & bit_lo) ? (s_acc[nt][3] * scale_log2) : -INFINITY;
                m_hi_loc = fmaxf(m_hi_loc, fmaxf(s_acc[nt][0], s_acc[nt][1]));
                m_lo_loc = fmaxf(m_lo_loc, fmaxf(s_acc[nt][2], s_acc[nt][3]));
            }
            m_hi_loc = fmaxf(m_hi_loc, __shfl_xor_sync(0xffffffffu, m_hi_loc, 1));
            m_hi_loc = fmaxf(m_hi_loc, __shfl_xor_sync(0xffffffffu, m_hi_loc, 2));
            m_lo_loc = fmaxf(m_lo_loc, __shfl_xor_sync(0xffffffffu, m_lo_loc, 1));
            m_lo_loc = fmaxf(m_lo_loc, __shfl_xor_sync(0xffffffffu, m_lo_loc, 2));

            const bool hi_act = (m_hi_loc > -1e30f), lo_act = (m_lo_loc > -1e30f);
            if (hi_act && m_hi_loc > m_hi) {
                const float a_hi = (m_hi > -1e30f) ? au_fast_exp2f(m_hi - m_hi_loc) : 0.0f;
                m_hi = m_hi_loc;
                l_hi *= a_hi;
#pragma unroll
                for (int dt = 0; dt < DT; ++dt) {
                    o_acc[dt][0] *= a_hi;
                    o_acc[dt][1] *= a_hi;
                }
            }
            if (lo_act && m_lo_loc > m_lo) {
                const float a_lo = (m_lo > -1e30f) ? au_fast_exp2f(m_lo - m_lo_loc) : 0.0f;
                m_lo = m_lo_loc;
                l_lo *= a_lo;
#pragma unroll
                for (int dt = 0; dt < DT; ++dt) {
                    o_acc[dt][2] *= a_lo;
                    o_acc[dt][3] *= a_lo;
                }
            }
            float l_hi_loc = 0.0f, l_lo_loc = 0.0f;
#pragma unroll
            for (int nt = 0; nt < NC; ++nt) {
                const float p0 = hi_act ? au_fast_exp2f(s_acc[nt][0] - m_hi) : 0.0f;
                const float p1 = hi_act ? au_fast_exp2f(s_acc[nt][1] - m_hi) : 0.0f;
                const float p2 = lo_act ? au_fast_exp2f(s_acc[nt][2] - m_lo) : 0.0f;
                const float p3 = lo_act ? au_fast_exp2f(s_acc[nt][3] - m_lo) : 0.0f;
                l_hi_loc += p0 + p1;
                l_lo_loc += p2 + p3;
                const __half2 h0 = __float22half2_rn(make_float2(p0, p1)), h1 = __float22half2_rn(make_float2(p2, p3));
                p_reg[nt][0] = *reinterpret_cast<const uint32_t*>(&h0);
                p_reg[nt][1] = *reinterpret_cast<const uint32_t*>(&h1);
            }
            l_hi_loc += __shfl_xor_sync(0xffffffffu, l_hi_loc, 1);
            l_hi_loc += __shfl_xor_sync(0xffffffffu, l_hi_loc, 2);
            l_lo_loc += __shfl_xor_sync(0xffffffffu, l_lo_loc, 1);
            l_lo_loc += __shfl_xor_sync(0xffffffffu, l_lo_loc, 2);
            l_hi += l_hi_loc;
            l_lo += l_lo_loc;
        }
        __syncthreads();
        unpack_kv(vr, vsc);
        __syncthreads();

        if (warp_active) {
            const int vt_r = lane & 7, vt_m = lane >> 3;
#pragma unroll
            for (int ks = 0; ks < NC; ++ks) {
                const uint32_t pa0 = p_reg[ks][0], pa1 = p_reg[ks][1];
                const int vr = ks * 8 + vt_r;
#pragma unroll
                for (int d4 = 0; d4 < DT4; ++d4) {
                    uint32_t v0, v1, v2, v3;
                    au_ldsm_x4_tr(v0, v1, v2, v3, s_KV + vr * HD + ((d4 * 4 + vt_m) ^ (vr & 7)) * 8);
                    au_mma1688(o_acc[d4 * 4 + 0][0], o_acc[d4 * 4 + 0][1], o_acc[d4 * 4 + 0][2], o_acc[d4 * 4 + 0][3], pa0, pa1, v0);
                    au_mma1688(o_acc[d4 * 4 + 1][0], o_acc[d4 * 4 + 1][1], o_acc[d4 * 4 + 1][2], o_acc[d4 * 4 + 1][3], pa0, pa1, v1);
                    au_mma1688(o_acc[d4 * 4 + 2][0], o_acc[d4 * 4 + 2][1], o_acc[d4 * 4 + 2][2], o_acc[d4 * 4 + 2][3], pa0, pa1, v2);
                    au_mma1688(o_acc[d4 * 4 + 3][0], o_acc[d4 * 4 + 3][1], o_acc[d4 * 4 + 3][2], o_acc[d4 * 4 + 3][3], pa0, pa1, v3);
                }
            }
        }
        __syncthreads();
        slot = next_slot;
    }

    const int ep_q_tok_hi = q_tok0 + (r_hi >> 3), ep_q_tok_lo = q_tok0 + (r_lo >> 3);
    if (ep_q_tok_hi < q_end) {
        const int h = kv_h * 8 + (r_hi & 7), k = h / ATT_OWN, hl = h % ATT_OWN;
        float* dst = part + (((size_t) k * C + ep_q_tok_hi) * ATT_OWN + hl) * AP_W;
#pragma unroll
        for (int dt = 0; dt < DT; ++dt) {
            dst[dt * 8 + 2 * t + 0] = o_acc[dt][0];
            dst[dt * 8 + 2 * t + 1] = o_acc[dt][1];
        }
        if (t == 0) {
            dst[HD] = (m_hi > -1e30f) ? (m_hi * 0.6931471805599453f) : -INFINITY;
            dst[HD + 1] = l_hi;
        }
    }
    if (ep_q_tok_lo < q_end) {
        const int h = kv_h * 8 + (r_lo & 7), k = h / ATT_OWN, hl = h % ATT_OWN;
        float* dst = part + (((size_t) k * C + ep_q_tok_lo) * ATT_OWN + hl) * AP_W;
#pragma unroll
        for (int dt = 0; dt < DT; ++dt) {
            dst[dt * 8 + 2 * t + 0] = o_acc[dt][2];
            dst[dt * 8 + 2 * t + 1] = o_acc[dt][3];
        }
        if (t == 0) {
            dst[HD] = (m_lo > -1e30f) ? (m_lo * 0.6931471805599453f) : -INFINITY;
            dst[HD + 1] = l_lo;
        }
    }
}
#endif

}  // namespace
#endif
