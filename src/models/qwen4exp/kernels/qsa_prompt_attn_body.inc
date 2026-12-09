// qsa_prompt_attn_body.inc - the code of qsa_prompt_attn.cu, included once per shape: Q4_NS names the namespace of the copy and Q4_SHAPE the
// shape its constants come from (include/basalt/models/qwen4exp/shape.hpp).
namespace Q4_NS {
namespace {

constexpr int HD = 256;           // head_dim
constexpr int G = Q4_SHAPE.heads / 2;             // query heads per KV head
#ifndef D1_CH
#define D1_CH 32
#endif
constexpr int CH = D1_CH;         // cells per chunk
constexpr int THREADS = 128;      // 4 warps: scores by cell (8 each), p.v by dimension (64 each = one int8 scale group)
constexpr int QS = HD + 8;        // q row stride in halves (bank-conflict-free fragment loads)

// m16n8k16 with f16 inputs and FP32 accumulation.
__device__ __forceinline__ void mma16816(float* c, const uint32_t* a, const uint32_t* b) {
    asm volatile("mma.sync.aligned.m16n8k16.row.col.f32.f16.f16.f32 {%0,%1,%2,%3}, {%4,%5,%6,%7}, {%8,%9}, "
                 "{%0,%1,%2,%3};\n"
                 : "+f"(c[0]), "+f"(c[1]), "+f"(c[2]), "+f"(c[3])
                 : "r"(a[0]), "r"(a[1]), "r"(a[2]), "r"(a[3]), "r"(b[0]), "r"(b[1]));
}

// Two int8 codes (low byte first) as an exact half2: 1024 + (c + 128) built in the mantissa, minus 1152.
__device__ __forceinline__ uint32_t i8x2_to_h2(uint32_t x) {
    uint32_t y = ((x & 0xffu) | ((x & 0xff00u) << 8)) ^ 0x00800080u;
    y |= 0x64006400u;
    __half2 h = *reinterpret_cast<__half2*>(&y);
    h = __hsub2(h, __halves2half2(__float2half(1152.f), __float2half(1152.f)));
    return *reinterpret_cast<uint32_t*>(&h);
}

// Four E2M1 codes (one nibble per byte of w, bit 3 the sign) times two, as two int8 u32s: the bytes' low nibbles widen
// to *lo (element j of the block), the high ones to *hi (element j + 16). The magnitudes 0 1 2 3 4 6 8 12 come out of a
// register table through byte_perm, its selector carrying the nibbles compacted from every other byte; the sign bits
// negate per byte with wraparound SIMD adds ((pos ^ 1) + 1 in the byte = -pos for the even x2 codes), which is exact
// and needs no second table a dynamic index could send to local memory.
__device__ __forceinline__ void e2m1x4_bytes(uint32_t w, uint32_t& lo, uint32_t& hi) {
    const uint32_t x = w >> 4;   // the high nibbles, into the low nibbles' place (shared by both selectors)
    const uint32_t selL = (w & 7u) | (x & 0x70u) | ((x >> 4) & 0x700u) | ((x >> 8) & 0x7000u);
    const uint32_t selH = (x & 7u) | ((x >> 4) & 0x70u) | ((x >> 8) & 0x700u) | ((x >> 12) & 0x7000u);
    const uint32_t posL = __byte_perm(0x03020100u, 0x0c080604u, selL);
    const uint32_t posH = __byte_perm(0x03020100u, 0x0c080604u, selH);
    const uint32_t s = (w >> 3) & 0x11111111u;    // the nibbles' sign bits: the low ones at bit 8i, the high at 8i + 4
    const uint32_t sL = s & 0x01010101u;
    const uint32_t sH = s >> 4;
    lo = __vadd4(posL ^ __vsub4(0u, sL), sL);
    hi = __vadd4(posH ^ __vsub4(0u, sH), sH);
}

// The Ith u32 of the five-uint4 window a row half was loaded into (I compile-time, so it stays a register).
template <int I> __device__ __forceinline__ uint32_t nvfp4_win32(const uint4 (&w)[5]) {
    const uint4 v = w[I >> 2];
    return (I & 3) == 0 ? v.x : (I & 3) == 1 ? v.y : (I & 3) == 2 ? v.z : v.w;
}

// The four code bytes at window byte B (B % 4 is 0 or 2: a block's words start at its qs, byte 2 of an even block
// offset). At 0 mod 4 they are one register; at 2 they straddle two, joined by a funnel shift.
template <int B> __device__ __forceinline__ uint32_t nvfp4_win_code(const uint4 (&w)[5]) {
    return (B & 3) == 0 ? nvfp4_win32<B / 4>(w)
                        : __funnelshift_r(nvfp4_win32<B / 4>(w), nvfp4_win32<B / 4 + 1>(w), 16);
}

// The 18 bytes at window byte B (block AB of the row: an E4M3 scale pair, then 16 E2M1 code bytes) as the exact x2
// int8 codes in dst's uint4 pair and the two scale floats in sc - what the per-block gather wrote, byte for byte.
template <int B, int AB>
__device__ __forceinline__ void nvfp4_block(const uint4 (&w)[5], int8_t* dst, float* sc) {
    const uint32_t db = (B & 3) == 0 ? nvfp4_win32<B / 4>(w) & 0xffffu : nvfp4_win32<B / 4>(w) >> 16;
    sc[2 * AB] = kv4_e4m3_value(db & 0xffu) * 0.5f;
    sc[2 * AB + 1] = kv4_e4m3_value(db >> 8) * 0.5f;
    uint4 lo, hi;
    e2m1x4_bytes(nvfp4_win_code<B + 2>(w), lo.x, hi.x);
    e2m1x4_bytes(nvfp4_win_code<B + 6>(w), lo.y, hi.y);
    e2m1x4_bytes(nvfp4_win_code<B + 10>(w), lo.z, hi.z);
    e2m1x4_bytes(nvfp4_win_code<B + 14>(w), lo.w, hi.w);
    reinterpret_cast<uint4*>(dst)[2 * AB] = lo;
    reinterpret_cast<uint4*>(dst)[2 * AB + 1] = hi;
}

// One half of a row (blocks 4H..4H+3, window bytes 64H..64H+79): a block lands at window byte 8H + 18j.
template <int H> __device__ __forceinline__ void nvfp4_row_half(const uint4 (&w)[5], int8_t* dst, float* sc) {
    nvfp4_block<8 * H + 18 * 0, 4 * H + 0>(w, dst, sc);
    nvfp4_block<8 * H + 18 * 1, 4 * H + 1>(w, dst, sc);
    nvfp4_block<8 * H + 18 * 2, 4 * H + 2>(w, dst, sc);
    nvfp4_block<8 * H + 18 * 3, 4 * H + 3>(w, dst, sc);
}

// the byte arithmetic above is affine in these constants; pin the shapes the two-thread split and the windows
// were derived from, so a future CH/HD/QK4_0 change re-derives loudly instead of silently mis-tileing
static_assert((HD / QK4_0) * (int) sizeof(block_q4_0) == 9 * 16,
              "the one-chunk pipeline assumes 144-byte 16-byte-aligned KV rows (eight 18-byte blocks)");
static_assert(64 + 5 * 16 == (HD / QK4_0) * (int) sizeof(block_q4_0),
              "half 1's 80-byte window starts at byte 64 and ends exactly at the row's last byte");
static_assert((HD / QK4_0) % 2 == 0, "the row splits into two halves of four blocks");

// ---- mode 5's cvt fragment path: decode in registers, no decoded-K/V smem round trip ----
// The chunk-serial kernel keeps its single scoring (a cell is scored once, whatever holds its
// fragments); what changes is only how the E2M1 codes reach the mma's B fragments.  The parent
// path byte_perm-decodes rows into smem (about ten ALU ops per four elements), barriers, and
// reloads the codes from smem per fragment; here the hardware `cvt.rn.f16x2.e2m1x2` converts a
// code byte (two E2M1 nibbles, low nibble first) to its exact fp16 pair in one instruction, and
// the fragments build at the consumer from RAW slab bytes: both K and V park the quads as loaded
// in a per-warp smem slab (36 bytes a lane, one-ninth the parent's decoded K/V traffic), the
// scores' B fragments assemble by a nibble merge of two adjacent code bytes of cell gid, the
// p.v fragments by a nibble merge of the two cells' bytes at dim d.  The decoded-value round
// trip is gone, with it the MIO-throttle stalls the profile blames, and the chunk's barriers
// drop to the softmax's two - K's slab is written and read by the warp alone (the V slab was
// already).  Measured on the shared GB10 (32K/2048, quiet, interleaved cold runs, medians of
// six): 14.09 -> 12.16 ms per call, -13.7%, the int8 anchor steady at its noise; parity
// bitwise the parent's on every mode (nvfp4-direct vs FP64 5.71e-06 both builds, new vs old
// 1.52e-05 both builds).
//
// Exactness (why the outputs stay bit-identical to the parent path): the parent scores the int8
// codes - 2x each E2M1 value, exact in fp16 - against scales halved by the 0.5 of the fp4 pool's
// `kv4_e4m3_value(byte) * 0.5f`; this path scores the cvt values (1x) against the undoubled
// scales.  Every mma product is therefore exactly half, and fp16/fp32 scaling by powers of two
// commutes with rounding at these magnitudes (products of fp16s are exact in fp32, partial sums
// stay far from the under/overflow edges), so each partial sum is the parent's halved; the group
// FMA halves the scale back, and the fp32 multiply of a halved product by a doubled scale rounds
// to the parent's bits.  The V path is the same pair of compensations one level up: the weights
// w = vs * vup are unchanged bits (2x the scale times half the vmax inverse), the p fragments
// pack identically, and the halved tmp meets a doubled vdown in the accumulator FMA.  One sign
// difference never reaches a result: E2M1's negative zero converts to -0.0 (the parent's
// wraparound byte negate produced +0), but -0 added to anything is that thing and every group
// accumulator starts at +0.
// Requires the a-variant architecture: cvt.rn.f16x2.e2m1x2 is an sm_100a-family instruction
// (the TU is built with BASALT_CUDA_ARCH_A, like the other FP4 kernels).
__device__ __forceinline__ uint32_t e2m1_byte_h2(uint32_t byte_word) {   // the low byte's two E2M1 codes as an exact f16x2
    uint32_t d;
    asm("{ .reg .b8 b0, b1, b2, b3; mov.b32 {b0, b1, b2, b3}, %1; cvt.rn.f16x2.e2m1x2 %0, b0; }"
        : "=r"(d)
        : "r"(byte_word));
    return d;
}

// The Ith u32 of a lane's nine-word slice of a row (I compile-time, so it stays a register).  The
// slice starts at the row's byte 36 q (q a lane constant): a code quad's (or dim slab's) own bytes,
// four-byte aligned wherever it starts.
template <int I> __device__ __forceinline__ uint32_t nvfp4_win9_32(const uint32_t (&w)[9]) {
    return w[I];
}

// The row's element layout is block_q4_0's: code byte k of a block holds element k in its low
// nibble and element k + 16 in its high one, so a 16-value group is one nibble side of the block's
// sixteen code bytes - group 2b the low nibbles, group 2b + 1 the high nibbles.  A fragment pair
// (dims 2 i, 2 i + 1 of the group) is therefore the low nibbles of two ADJACENT code bytes packed
// into one byte (dims 8 + 2 i, 8 + 2 i + 1 likewise, two bytes deeper).  The owner lane of a K
// quad pre-merges all eight pair bytes of unit R (the row's group 4 q + R for its quad q = the
// block pair's nibble side R & 1, at quad bytes 18 (R >> 1) + 2 .. + 17) and packs them two
// fragments per word: word 0 = the i = 0, 1 fragments' pair bytes, word 1 = the i = 2, 3 ones.
template <int A, int H>
__device__ __forceinline__ uint32_t nvfp4_merge5(const uint32_t (&w)[9]) {
    constexpr int WD = A >> 2, SH = (A & 2) * 8;
    static_assert(A >= 0 && A + 2 <= 36 && (A & 1) == 0, "the pair's two code bytes sit inside one word");
    const uint32_t t = (nvfp4_win9_32<WD>(w) >> SH) & 0xffffu;   // bytes A (low half), A + 1 (high half)
    return (H == 0 ? ((t & 0x0fu) | ((t >> 8) << 4))             // low nibbles: elements A - 18 PB, A + 1
                   : (((t >> 4) & 0x0fu) | ((t >> 8) & 0xf0u)))  // high nibbles: elements + 16
        & 0xffu;                                                 // the pair byte, alone
}


// Unit R's scale of a lane's K quad, at quad byte 18 (R >> 1) + (R & 1) (0, 1, 18, 19): the
// undoubled E4M3 value (see the exactness note - the parent stored it times one half).
template <int R>
__device__ __forceinline__ float nvfp4_kscale5(const uint32_t (&w)[9]) {
    constexpr int B = 18 * (R >> 1) + (R & 1);
    constexpr int U = B >> 2, S = (B & 3) * 8;
    return kv4_e4m3_value((nvfp4_win9_32<U>(w) >> S) & 0xffu);
}

// This lane's pieces of the chunk whose cells start at c0: cell 8 warp + lane / 4's K code quad
// (row bytes 36 q .. + 35 for its quad q) and cell lane's V slab words (dims 64 warp .. + 63, the
// raw bytes of the slab this warp decodes into smem and reads back) - nine u32 loads each, the
// slice starting four-byte aligned wherever it starts.  Cells past the list or off the page table
// zero-fill, exactly what nvfp4_prefetch does for the parent's windows - the cvt decode of a zero
// window is zero codes and zero scales.
__device__ __forceinline__ void cvt5_prefetch(uint32_t (&wk)[9], uint32_t (&wv)[9], const QsaAttnPools& p,
                                              const int32_t* ids, int c0, int n, int warp, int lane, int kvh,
                                              int n_kv_heads, int page_size) {
    long long rk = -1, rv = -1;
    const int ck = 8 * (warp & 3) + (lane >> 2);
    if (c0 + ck < n) {
        const int cell = __ldg(ids + c0 + ck);
        rk = (long long) __ldg(p.page_table + cell / page_size) * n_kv_heads * page_size + kvh * page_size + cell % page_size;
    }
    if (c0 + lane < n) {
        const int cell = __ldg(ids + c0 + lane);
        rv = (long long) __ldg(p.page_table + cell / page_size) * n_kv_heads * page_size + kvh * page_size + cell % page_size;
    }
#pragma unroll
    for (int k = 0; k < 9; ++k) wk[k] = 0;
#pragma unroll
    for (int k = 0; k < 9; ++k) wv[k] = 0;
    constexpr int BYTES = (HD / QK4_0) * (int) sizeof(block_q4_0);
    if (rk >= 0) {
        const uint32_t* src = reinterpret_cast<const uint32_t*>(p.k_q4 + (size_t) rk * BYTES + 36 * (lane & 3));
#pragma unroll
        for (int k = 0; k < 9; ++k) wk[k] = __ldg(src + k);
    }
    if (rv >= 0) {
        const uint32_t* src = reinterpret_cast<const uint32_t*>(p.v_q4 + (size_t) rv * BYTES + 36 * (warp & 3));
#pragma unroll
        for (int k = 0; k < 9; ++k) wv[k] = __ldg(src + k);
    }
}
// (8 (warp & 3) + lane / 4 and the 8-lane K quads assume the shape the prelude's static_asserts
// pin; the page row folds what nvfp4_prefetch spreads over three ops into one, same bytes)


// This thread's row half of the chunk whose cells start at c0, loaded straight into registers: the gather runs one
// chunk ahead (each iteration issues the next chunk's loads before the scores), so the pool reads' latency hides
// under the chunk's MMA work.  Cells past the list zero-fill; the nvfp4 decode turns a zero window into zero codes
// and zero scales - exactly the fill the masked cells need - while the q4_0 decode keeps an explicit invalid-row
// path (its biased unpack would turn a zero window into -8 codes).
__device__ __forceinline__ void nvfp4_prefetch(uint4 (&w)[5], const QsaAttnPools& p, const int32_t* ids, int c0, int n,
                                               int c, int kv, int half, int kvh, int n_kv_heads, int page_size) {
    constexpr int BYTES = (HD / QK4_0) * (int) sizeof(block_q4_0);
    long long r = -1;
    if (c0 + c < n) {
        const int cell = __ldg(ids + c0 + c);
        const long long page = (long long) __ldg(p.page_table + cell / page_size);
        r = (page * n_kv_heads + kvh) * page_size + (cell % page_size);
    }
    if (r >= 0) {
        const unsigned char* src = (kv != 0 ? p.v_q4 : p.k_q4) + (size_t) r * BYTES + 16 * (4 * half);
#pragma unroll
        for (int k = 0; k < 5; ++k) w[k] = __ldg(reinterpret_cast<const uint4*>(src) + k);
    } else {
#pragma unroll
        for (int k = 0; k < 5; ++k) w[k] = make_uint4(0, 0, 0, 0);
    }
}

__device__ __forceinline__ uint32_t pack_h2(float lo_k, float hi_k) {   // element k in the low half
    __half2 h = __floats2half2_rn(lo_k, hi_k);
    return *reinterpret_cast<uint32_t*>(&h);
}

// Block AB = 4H + J of a q4_0 row: the fp16 scale at window byte B = 8H + 18J, then 16 code bytes whose nibbles are
// the codes + 8 - the exact int8 codes and fp16 scale the per-block gather wrote, byte for byte. A cell past the
// selection arrives as a zero window, which would unpack to the biased -8 codes: invalid cells must still be filled
// with zero codes and zero scales explicitly.
template <int H, int J>
__device__ __forceinline__ void q4_block_win(const uint4 (&w)[5], int8_t* dst, float* sc, bool ok) {
    constexpr int B = 8 * H + 18 * J, AB = 4 * H + J;
    uint4 lo, hi;
    float d = 0.0f;
    if (ok) {
        const uint32_t db = (B & 3) == 0 ? nvfp4_win32<B / 4>(w) & 0xffffu : nvfp4_win32<B / 4>(w) >> 16;
        d = __half2float(__ushort_as_half((unsigned short) db));
        lo = make_uint4(__vsub4(nvfp4_win_code<B + 2>(w) & 0x0F0F0F0Fu, 0x08080808u),
                        __vsub4(nvfp4_win_code<B + 6>(w) & 0x0F0F0F0Fu, 0x08080808u),
                        __vsub4(nvfp4_win_code<B + 10>(w) & 0x0F0F0F0Fu, 0x08080808u),
                        __vsub4(nvfp4_win_code<B + 14>(w) & 0x0F0F0F0Fu, 0x08080808u));
        hi = make_uint4(__vsub4((nvfp4_win_code<B + 2>(w) >> 4) & 0x0F0F0F0Fu, 0x08080808u),
                        __vsub4((nvfp4_win_code<B + 6>(w) >> 4) & 0x0F0F0F0Fu, 0x08080808u),
                        __vsub4((nvfp4_win_code<B + 10>(w) >> 4) & 0x0F0F0F0Fu, 0x08080808u),
                        __vsub4((nvfp4_win_code<B + 14>(w) >> 4) & 0x0F0F0F0Fu, 0x08080808u));
    } else {
        lo = make_uint4(0, 0, 0, 0);
        hi = make_uint4(0, 0, 0, 0);
    }
    reinterpret_cast<uint4*>(dst)[2 * AB] = lo;
    reinterpret_cast<uint4*>(dst)[2 * AB + 1] = hi;
    sc[AB] = d;
}

// One half of a q4_0 row (blocks 4H..4H+3, window bytes 64H..64H+79).
template <int H> __device__ __forceinline__ void q4_row_half(const uint4 (&w)[5], int8_t* dst, float* sc, bool ok) {
    q4_block_win<H, 0>(w, dst, sc, ok);
    q4_block_win<H, 1>(w, dst, sc, ok);
    q4_block_win<H, 2>(w, dst, sc, ok);
    q4_block_win<H, 3>(w, dst, sc, ok);
}

// This template serves the Q4_0 forms; int8 and fp16 KV are `prompt_attn_warp_kernel`'s.
// KV_MODE 3 (hybrid K8V4): K as int8 codes with an fp16 scale per 64 values, V from q4_0 blocks dequantized to fp16 at
// gather; the caller un-rotates the output.
// KV_MODE 4 (Q4_0 K and V, `--kv q4_0`): a scale per 32 values - each q4_0 block's codes enter as exact int8
// (code - 8) and its fp16 scale is applied in FP32; the caller rotates q and un-rotates the output (kv_q4.hpp).
// KV_MODE 5 (`--kv nvfp4-direct`): the NVFP4 E2M1 codes enter as exact code*2 int8s with their E4M3 scales; the
// caller keeps q and the output unrotated (the codes are stored as they are).
// KV_MODE 7 (K8V5): K's Q8_0 blocks enter as exact int8 with their per-32 scale, V's Q5_1 blocks are dequantized to
// fp16 tiles (d*code + m); the caller rotates q and un-rotates the output (kv_k8v5.hpp).
template <int KV_MODE>
struct Smem {
    using KElem = int8_t;
    using VElem = typename std::conditional<KV_MODE == 4 || KV_MODE == 5, int8_t, __half>::type;
    static constexpr int KROW = HD + 16;   // elements; 16-byte aligned rows, banks spread
    static constexpr int VROW = (KV_MODE == 4 || KV_MODE == 5) ? HD + 16 : HD + 8;
    static constexpr int NG = KV_MODE == 5 ? HD / 16 : (KV_MODE == 4 || KV_MODE == 7 ? HD / QK4_0 : 4);
    __half qh[16][QS];
    __half ql[16][QS];
    // the cvt path (mode 5) drops the decoded-K/V rows for its raw slabs parked after the struct
    KElem k[KV_MODE == 5 ? 1 : CH][KROW];
    VElem v[KV_MODE == 5 ? 1 : CH][VROW];
    float ks[CH][NG];
    float vs[CH][NG];
    float s[CH][16 + 4];   // [cell][head row]: the (gid, 2 tig) thread map hits banks 8 tig + gid - no conflicts
    float qmax[THREADS / 32];
    float alpha[16];
    float lsum[16];
    float mrow[16];
    long long row[CH];
};
// mode 5's cvt path parks its four raw V slabs (32 cells x 36 bytes a warp) right after the
// struct in the same dynamic smem, addressed off sizeof(Smem) - the struct itself stays byte for
// byte what modes 3, 4 and 7 read, and the whole thing still fits the two-blocks-per-SM budget
static_assert(sizeof(Smem<5>) + 2 * CH * 36 * (THREADS / 32) <= 50176,
              "the cvt chunk's rows, scales, scores and raw V slabs fit two blocks per SM");

// GATE: the output gated by q_full's gate half straight into the fp16 rows (o16), gate_attn's expression - the fp32
// rows in attn are not written then
template <int KV_MODE, bool GATE = false>
__global__ void __launch_bounds__(THREADS, 2) prompt_attn_kernel(const float* __restrict__ q, QsaAttnPools p,
                                                                 const int32_t* __restrict__ ids,
                                                                 const int32_t* __restrict__ steps, int n_kv_heads,
                                                                 int page_size, float scale_log2,
                                                                 float* __restrict__ attn, int cap,
                                                                 const float* __restrict__ qf = nullptr,
                                                                 uint16_t* __restrict__ o16 = nullptr) {
    extern __shared__ __align__(16) unsigned char smem_raw[];
    Smem<KV_MODE>& S = *reinterpret_cast<Smem<KV_MODE>*>(smem_raw);
    const int qi = blockIdx.x, kvh = blockIdx.y;
    const int n_head = n_kv_heads * G;
    q += (size_t) qi * n_head * HD + (size_t) kvh * G * HD;
    attn += (size_t) qi * n_head * HD + (size_t) kvh * G * HD;
    if constexpr (GATE) {
        o16 += (size_t) qi * n_head * HD + (size_t) kvh * G * HD;
        qf += (size_t) qi * n_head * 2 * HD + (size_t) kvh * G * 2 * HD + HD;   // this KV head's first head's gate half
    }
    ids += (size_t) qi * cap;
    const int n = __ldg(steps + (size_t) qi * kStepCount + kStepWidth);
    const int t = threadIdx.x, lane = t & 31, warp = t >> 5;
    const int gid = lane >> 2, tig = lane & 3;

    // q: 12 heads + 4 zero rows, scaled by a power of two that puts its largest value near 2^14 (exact, and the
    // lo halves stay out of FP16's subnormal range), then split into hi + lo halves
    float qm = 0.0f;
    for (int i = t; i < G * HD; i += THREADS) qm = fmaxf(qm, fabsf(q[i]));
#pragma unroll
    for (int o = 16; o > 0; o >>= 1) qm = fmaxf(qm, __shfl_xor_sync(0xffffffffu, qm, o));
    if (lane == 0) S.qmax[warp] = qm;
    __syncthreads();
    qm = fmaxf(fmaxf(S.qmax[0], S.qmax[1]), fmaxf(S.qmax[2], S.qmax[3]));
    int qe = 0;
    if (qm > 0.0f) frexpf(qm, &qe);                 // qm < 2^qe
    const float qup = ldexpf(1.0f, 14 - qe), qdown = ldexpf(scale_log2, qe - 14);
    for (int i = t; i < 16 * HD; i += THREADS) {
        const int h = i / HD, d = i % HD;
        const float x = h < G ? q[(size_t) h * HD + d] * qup : 0.0f;
        const __half hi = __float2half_rn(x);
        S.qh[h][d] = hi;
        S.ql[h][d] = __float2half_rn(x - __half2float(hi));
    }
    if (t < 16) { S.mrow[t] = -INFINITY; S.lsum[t] = 0.0f; }
    if constexpr (KV_MODE == 5) {
        // the chunk loop opens warp-level only on this path (no cross-warp gather to order), so the
        // q rows and the mrow/lsum prelude - written across warps, read by every warp's scores and
        // softmax - get their one cross-warp order here instead of the loop's first barrier
        __syncthreads();
    }

    float acc[8][4];
#pragma unroll
    for (int j = 0; j < 8; ++j) acc[j][0] = acc[j][1] = acc[j][2] = acc[j][3] = 0.0f;

    // modes 4 and 5 share the row layout (eight 18-byte blocks, 144-byte rows), so both run the
    // one-chunk register pipeline: chunk 0's pieces load here, and every iteration then issues the
    // next chunk's loads before its scores, hiding the pool reads' latency under the chunk's MMA
    // work.  Mode 4 keeps the parent's row-half split (five windows per row half); mode 5's cvt
    // path loads its own K quads and V slabs (cvt5_prefetch).
    constexpr int NV_ITEMS = (4 * CH + THREADS - 1) / THREADS;
    static_assert((2 * CH) % 32 == 0,
                  "a warp's 32 items stay inside one (kv, half) pair: the half a thread decodes is warp-uniform");
    [[maybe_unused]] uint4 wreg[NV_ITEMS][5];
    if constexpr (KV_MODE == 4) {
#pragma unroll
        for (int j = 0; j < NV_ITEMS; ++j) {
            const int i = t + j * THREADS;
            if (i < 4 * CH) {
                const int kv = i / (2 * CH), rem = i % (2 * CH);
                nvfp4_prefetch(wreg[j], p, ids, 0, n, rem % CH, kv, rem / CH, kvh, n_kv_heads, page_size);
            }
        }
    }
    [[maybe_unused]] uint32_t wk5[9];
    [[maybe_unused]] uint32_t wv5[9];
    if constexpr (KV_MODE == 5) {
        static_assert(HD == 256 && CH == 32 && THREADS == 128,
                      "the cvt split is fixed lane arithmetic: eight K cells per warp (a cell per lane quad, one "
                      "code quad per lane) and one V slab cell per lane, with the quad windows ending at the row");
        static_assert(36 * (HD / 16 / 4 - 1) + 36 == (HD / QK4_0) * (int) sizeof(block_q4_0),
                      "the last K quad's 36-byte slice ends exactly at the row's last byte");
        static_assert(36 * (THREADS / 32) == (HD / QK4_0) * (int) sizeof(block_q4_0),
                      "the four warp slabs (64 dims, nine words a cell) tile the 144-byte row exactly");
        static_assert((HD / 16) % (THREADS / 32) == 0,
                      "each warp's V slab covers whole 16-value scale groups, the p.v mma's k");
        cvt5_prefetch(wk5, wv5, p, ids, 0, n, warp, lane, kvh, n_kv_heads, page_size);
    }

    for (int c0 = 0; c0 < n; c0 += CH) {
        const int nh = min(CH, n - c0);
        if constexpr (KV_MODE == 5) {
            // the raw slabs, S.ks and S.vs are this warp's own (the K words are warp-local registers,
            // the V slab one lane cell apiece), but the scores' S.s is not: chunk c's p.v reads all 32
            // cells while chunk c+1's scores rewrite them, so the chunk needs one cross-warp order
            // here - the previous chunk's p.v is done with S.s before this chunk's scores overwrite it
            __syncthreads();
        } else {
            if (t < CH) {
                long long r = -1;
                if (t < nh) {
                    const int cell = ids[c0 + t];
                    const long long page = (long long) p.page_table[cell / page_size];
                    r = (page * n_kv_heads + kvh) * page_size + (cell % page_size);
                }
                S.row[t] = r;
            }
            __syncthreads();   // rows ready; the previous chunk's p.v is done with k, v, s
        }
        // gather the chunk's K and V rows (16-byte pieces; K8V4's V as q4_0 blocks dequantized to fp16)
        // and their scales
        if constexpr (KV_MODE == 5) {
            // NVFP4 through the cvt path: the K unit words extract in registers (the scores shfl
            // from them), the V slab's raw words and both scale sets store - the chunk's only smem
            // writes, nine words a lane.  The scales leave undoubled (the parent stored the E4M3
            // value times one half against codes doubled; see the exactness note at the path's
            // helpers), and a zero window decodes to zero codes and zero scales as before.
            unsigned char* kl = smem_raw + sizeof(Smem<KV_MODE>) + 4 * (CH * 36) + (size_t) warp * (8 * 144)
                + (size_t) (lane >> 2) * 144 + (size_t) (lane & 3) * 36;
#pragma unroll
            for (int k = 0; k < 9; ++k) *reinterpret_cast<uint32_t*>(kl + 4 * k) = wk5[k];
            {
                const int kc = 8 * warp + (lane >> 2);
                S.ks[kc][4 * (lane & 3) + 0] = nvfp4_kscale5<0>(wk5);
                S.ks[kc][4 * (lane & 3) + 1] = nvfp4_kscale5<1>(wk5);
                S.ks[kc][4 * (lane & 3) + 2] = nvfp4_kscale5<2>(wk5);
                S.ks[kc][4 * (lane & 3) + 3] = nvfp4_kscale5<3>(wk5);
            }
            unsigned char* sl = smem_raw + sizeof(Smem<KV_MODE>) + (size_t) warp * (CH * 36) + (size_t) lane * 36;
#pragma unroll
            for (int k = 0; k < 9; ++k) *reinterpret_cast<uint32_t*>(sl + 4 * k) = wv5[k];
            S.vs[lane][4 * warp + 0] = kv4_e4m3_value(wv5[0] & 0xffu);
            S.vs[lane][4 * warp + 1] = kv4_e4m3_value((wv5[0] >> 8) & 0xffu);
            S.vs[lane][4 * warp + 2] = kv4_e4m3_value((wv5[4] >> 16) & 0xffu);
            S.vs[lane][4 * warp + 3] = kv4_e4m3_value(wv5[4] >> 24);
        } else if constexpr (KV_MODE == 7) {
            // K8V5: K from its Q8_0 blocks (exact int8 codes, a scale per 32); V from its Q5_1 blocks dequantized to
            // fp16 (d*code + m: the affine min cannot fold into p, so it is applied here and vs stays 1)
            constexpr int KB = HD / K8V5_BLOCK;
            constexpr int KBYTES = KB * (int) sizeof(block_q8_0_kv);
            constexpr int VBYTES = KB * (int) sizeof(block_q5_1_kv);
            for (int i = t; i < CH * KB; i += THREADS) {
                const int c = i / KB, b = i % KB;
                const long long r = S.row[c];
                int8_t* kd = &S.k[c][b * K8V5_BLOCK];
                __half* vd = &S.v[c][b * K8V5_BLOCK];
                float ks = 0.0f;
                if (r >= 0) {
                    const block_q8_0_kv* kb = reinterpret_cast<const block_q8_0_kv*>(p.k_q80 + r * KBYTES) + b;
                    ks = __half2float(__ushort_as_half(__ldg(&kb->d)));
#pragma unroll
                    for (int j = 0; j < K8V5_BLOCK; ++j) kd[j] = kb->qs[j];
                    const block_q5_1_kv* vb = reinterpret_cast<const block_q5_1_kv*>(p.v_q51 + r * VBYTES) + b;
                    const float vdd = __half2float(__ushort_as_half(__ldg(&vb->d)));
                    const float vm = __half2float(__ushort_as_half(__ldg(&vb->m)));
                    uint32_t qh = 0;
#pragma unroll
                    for (int j = 0; j < 4; ++j) qh |= (uint32_t) __ldg(&vb->qh[j]) << (8 * j);
#pragma unroll
                    for (int j = 0; j < K8V5_BLOCK; ++j) {
                        const int code = ((vb->qs[j & 15] >> (j < 16 ? 0 : 4)) & 15) | (int) ((qh >> j) & 1u) << 4;
                        vd[j] = __float2half_rn(vdd * (float) code + vm);
                    }
                } else {
                    reinterpret_cast<uint4*>(kd)[0] = make_uint4(0, 0, 0, 0);
                    reinterpret_cast<uint4*>(kd)[1] = make_uint4(0, 0, 0, 0);
#pragma unroll
                    for (int j = 0; j < K8V5_BLOCK; ++j) vd[j] = __half(0);
                }
                S.ks[c][b] = ks;
                S.vs[c][b] = 1.0f;
            }
        } else if constexpr (KV_MODE == 4) {
            // q4_0 K and V: one row half per item, decoded from the window the pipeline prefetched - the block's 16
            // code bytes become 32 exact int8 codes (element j in the low nibble of byte j, j + 16 in the high one),
            // its fp16 scale goes to ks/vs; the codes and scales leave bit for bit as the per-block gather had them
            for (int j = 0; j < NV_ITEMS; ++j) {
                const int i = t + j * THREADS;
                if (i < 4 * CH) {
                    // half is uniform per warp (a warp's lanes cover one half's 32 rows), so the row-half decode
                    // below never forks a warp in two
                    const int kv = i / (2 * CH), rem = i % (2 * CH), half = rem / CH, c = rem % CH;
                    int8_t* dst = kv != 0 ? &S.v[c][0] : &S.k[c][0];
                    float* sc = (kv != 0 ? S.vs : S.ks)[c];
                    if (half == 0) {
                        q4_row_half<0>(wreg[j], dst, sc, S.row[c] >= 0);
                    } else {
                        q4_row_half<1>(wreg[j], dst, sc, S.row[c] >= 0);
                    }
                }
            }
        } else {
            constexpr int KPIECES = HD * (int) sizeof(typename Smem<KV_MODE>::KElem) / 16;   // per K row
            for (int i = t; i < CH * KPIECES; i += THREADS) {
                const int c = i / KPIECES, pc = i % KPIECES;
                const long long r = S.row[c];
                uint4 kx = make_uint4(0, 0, 0, 0);
                if (r >= 0) kx = __ldg(reinterpret_cast<const uint4*>(p.k_q + r * HD) + pc);   // mode 3: K is INT8
                *reinterpret_cast<uint4*>(reinterpret_cast<unsigned char*>(&S.k[c][0]) + pc * 16) = kx;
            }
            {   // V: dequantize the row's q4_0 blocks straight into the fp16 V row
                constexpr int BLKS = HD / QK4_0;
                constexpr int BYTES = BLKS * (int) sizeof(block_q4_0);
                for (int i = t; i < CH * BLKS; i += THREADS) {
                    const int c = i / BLKS, b = i % BLKS;
                    const long long r = S.row[c];
#pragma unroll
                    for (int j = 0; j < QK4_0; ++j) S.v[c][b * QK4_0 + j] = __half(0);
                    if (r >= 0) {
                        const block_q4_0* blk = reinterpret_cast<const block_q4_0*>(p.v_q4 + r * BYTES) + b;
                        const float d = __half2float(__ushort_as_half(blk->d));
#pragma unroll
                        for (int j = 0; j < QK4_0 / 2; ++j) {
                            S.v[c][b * QK4_0 + j] = __float2half_rn((float) ((int)(blk->qs[j] & 0x0F) - 8) * d);
                            S.v[c][b * QK4_0 + j + QK4_0 / 2] =
                                __float2half_rn((float) ((int)(blk->qs[j] >> 4) - 8) * d);
                        }
                    }
                }
            }
            for (int i = t; i < CH * 4; i += THREADS) {
                const int c = i / 4, g = i % 4;
                const long long r = S.row[c];
                float a = 0.0f, b = 0.0f;
                if (r >= 0) {   // K as int8, V dequantized to fp16 (scale 1)
                    a = __half2float(__ushort_as_half(p.k_scale[r * (HD / KV_Q8_GROUP) + g]));
                    b = 1.0f;
                }
                S.ks[c][g] = a;
                S.vs[c][g] = b;
            }
        }
        if constexpr (KV_MODE == 5) {
            // the stores above are this warp's own scores and vmax reads' inputs: one warp-level
            // order (the next chunk's pieces load while the scores and p.v run, as in the parent)
            __syncwarp();
            cvt5_prefetch(wk5, wv5, p, ids, c0 + CH, n, warp, lane, kvh, n_kv_heads, page_size);
        } else {
            __syncthreads();   // the gather is all in; the scores read every warp's K
            if constexpr (KV_MODE == 4) {   // the next chunk's rows load while the scores and p.v run
#pragma unroll
                for (int j = 0; j < NV_ITEMS; ++j) {
                    const int i = t + j * THREADS;
                    if (i < 4 * CH) {
                        const int kv = i / (2 * CH), rem = i % (2 * CH);
                        nvfp4_prefetch(wreg[j], p, ids, c0 + CH, n, rem % CH, kv, rem / CH, kvh, n_kv_heads, page_size);
                    }
                }
            }
        }
        // scores: warp w takes cells 8w..8w+7 (one n-tile) over all 256 dims, per scale group (64 dims; q4_0's 32)
        constexpr int NG = Smem<KV_MODE>::NG, KPG = HD / 16 / NG;   // groups per row, 16-dim MMA steps per group
        static_assert(KV_MODE != 5 || (NG == HD / 16 && KPG == 1),
                      "the cvt scores build one m16n8k16 step per 16-value scale group: a group's code words "
                      "ride two shfl from the lanes that hold them (cell gid's quad lane 4 gid + g / 4), the "
                      "lane's code byte out of each by byte_perm, one cvt per fragment word");
#pragma unroll
        for (int nt = 0; nt < CH / 32; ++nt) {
            const int cb = (warp + 4 * nt) * 8;
            float sc[4] = {0.f, 0.f, 0.f, 0.f};
#pragma unroll
            for (int g = 0; g < NG; ++g) {
                float tg[4] = {0.f, 0.f, 0.f, 0.f};
#pragma unroll
                for (int kk = 0; kk < KPG; ++kk) {
                    const int k0 = (g * KPG + kk) * 16;
                    uint32_t ah[4], al[4], b[2];
                    ah[0] = *reinterpret_cast<const uint32_t*>(&S.qh[gid][k0 + 2 * tig]);
                    ah[1] = *reinterpret_cast<const uint32_t*>(&S.qh[gid + 8][k0 + 2 * tig]);
                    ah[2] = *reinterpret_cast<const uint32_t*>(&S.qh[gid][k0 + 2 * tig + 8]);
                    ah[3] = *reinterpret_cast<const uint32_t*>(&S.qh[gid + 8][k0 + 2 * tig + 8]);
                    al[0] = *reinterpret_cast<const uint32_t*>(&S.ql[gid][k0 + 2 * tig]);
                    al[1] = *reinterpret_cast<const uint32_t*>(&S.ql[gid + 8][k0 + 2 * tig]);
                    al[2] = *reinterpret_cast<const uint32_t*>(&S.ql[gid][k0 + 2 * tig + 8]);
                    al[3] = *reinterpret_cast<const uint32_t*>(&S.ql[gid + 8][k0 + 2 * tig + 8]);
                    if constexpr (KV_MODE == 5) {
                        // the warp's raw K slab (the quads as stored): dims d and d + 1 of cell
                        // gid are adjacent code bytes - the two pull out, the nibble side merges,
                        // cvt
                        const int d = k0 + 2 * tig;   // b1 covers dims d + 8, d + 9 (k0 = 16 g)
                        const unsigned char* kl = smem_raw + sizeof(Smem<KV_MODE>) + 4 * (CH * 36) + (size_t) warp * (8 * 144);
                        const unsigned sh = 4 * ((d >> 4) & 1);
                        const int qb = (g >> 2) * 36 + 18 * ((d >> 5) & 1) + 2 + (d & 15);
                        const uint32_t e0 = kl[(size_t) gid * 144 + qb], f0 = kl[(size_t) gid * 144 + qb + 1];
                        const uint32_t e1 = kl[(size_t) gid * 144 + qb + 8], f1 = kl[(size_t) gid * 144 + qb + 9];
                        b[0] = e2m1_byte_h2(((e0 >> sh) & 0x0fu) | ((f0 << (4 - sh)) & 0xf0u));
                        b[1] = e2m1_byte_h2(((e1 >> sh) & 0x0fu) | ((f1 << (4 - sh)) & 0xf0u));
                    } else {
                        b[0] = i8x2_to_h2(*reinterpret_cast<const uint16_t*>(&S.k[cb + gid][k0 + 2 * tig]));
                        b[1] = i8x2_to_h2(*reinterpret_cast<const uint16_t*>(&S.k[cb + gid][k0 + 2 * tig + 8]));
                    }
                    mma16816(tg, ah, b);
#ifndef D1_NO_QLO
                    mma16816(tg, al, b);
#endif
                }
                const float s0 = S.ks[cb + 2 * tig][g], s1 = S.ks[cb + 2 * tig + 1][g];
                sc[0] = fmaf(tg[0], s0, sc[0]);
                sc[1] = fmaf(tg[1], s1, sc[1]);
                sc[2] = fmaf(tg[2], s0, sc[2]);
                sc[3] = fmaf(tg[3], s1, sc[3]);
            }
            const int c = cb + 2 * tig;
            S.s[c][gid] = c < nh ? sc[0] * qdown : -INFINITY;
            S.s[c + 1][gid] = c + 1 < nh ? sc[1] * qdown : -INFINITY;
            S.s[c][gid + 8] = c < nh ? sc[2] * qdown : -INFINITY;
            S.s[c + 1][gid + 8] = c + 1 < nh ? sc[3] * qdown : -INFINITY;
        }
        __syncthreads();
        // online softmax: row t/8, 4 cells per thread, 8 threads per row (lanes 8r..8r+7 of a warp)
        {
            constexpr int PER = CH / 8;
            const int r = t >> 3, sub = t & 7;
            float x[PER], mx = -INFINITY;
#pragma unroll
            for (int j = 0; j < PER; ++j) { x[j] = S.s[sub * PER + j][r]; mx = fmaxf(mx, x[j]); }
#pragma unroll
            for (int o = 1; o < 8; o <<= 1) mx = fmaxf(mx, __shfl_xor_sync(0xffffffffu, mx, o));
            const float m_old = S.mrow[r];
            const float m_new = fmaxf(m_old, mx);
            float sum = 0.0f;
#pragma unroll
            for (int j = 0; j < PER; ++j) {
                const float e = x[j] == -INFINITY ? 0.0f : exp2f(x[j] - m_new);
                S.s[sub * PER + j][r] = e;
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
        // p.v: warp w owns dims [64w, 64w+64), which is int8 scale group w (q4_0: groups 2w and 2w+1, four n-tiles
        // each). A group's scale is folded into p relative to the chunk's largest magnitude (q4_0's scales are signed:
        // ggml's d = max / -8), times 2^14 (|p'| <= 2^14: inside FP16's range, its lo half out of the subnormals); the
        // chunk's sum is then added to the running one in FP32 with the factor taken back out
        {
            constexpr int GPW = NG / 4, JPG = 8 / GPW;   // scale groups per warp, n-tiles per group
            float vdown_g[GPW];
            float tmp[8][4];
#pragma unroll
            for (int j = 0; j < 8; ++j) tmp[j][0] = tmp[j][1] = tmp[j][2] = tmp[j][3] = 0.0f;
#pragma unroll
            for (int gi = 0; gi < GPW; ++gi) {
            const int vg = warp * GPW + gi;
            float vmax = 0.0f;
#pragma unroll
            for (int c = lane; c < CH; c += 32) vmax = fmaxf(vmax, fabsf(S.vs[c][vg]));
#pragma unroll
            for (int o = 16; o > 0; o >>= 1) vmax = fmaxf(vmax, __shfl_xor_sync(0xffffffffu, vmax, o));
            const float vup = vmax > 0.0f ? 16384.0f / vmax : 0.0f;
            vdown_g[gi] = vmax * (1.0f / 16384.0f);
#pragma unroll
            for (int ks = 0; ks < CH / 16; ++ks) {
                const int cA = ks * 16 + 2 * tig, cB = cA + 8;
                const float w0 = S.vs[cA][vg] * vup, w1 = S.vs[cA + 1][vg] * vup, w2 = S.vs[cB][vg] * vup,
                            w3 = S.vs[cB + 1][vg] * vup;
                const float p00 = S.s[cA][gid] * w0, p01 = S.s[cA + 1][gid] * w1;
                const float p10 = S.s[cA][gid + 8] * w0, p11 = S.s[cA + 1][gid + 8] * w1;
                const float p02 = S.s[cB][gid] * w2, p03 = S.s[cB + 1][gid] * w3;
                const float p12 = S.s[cB][gid + 8] * w2, p13 = S.s[cB + 1][gid + 8] * w3;
                uint32_t ah[4], al[4];
                ah[0] = pack_h2(p00, p01);
                ah[1] = pack_h2(p10, p11);
                ah[2] = pack_h2(p02, p03);
                ah[3] = pack_h2(p12, p13);
                {
                    const __half2* h = reinterpret_cast<const __half2*>(ah);
                    float2 f;
                    f = __half22float2(h[0]); al[0] = pack_h2(p00 - f.x, p01 - f.y);
                    f = __half22float2(h[1]); al[1] = pack_h2(p10 - f.x, p11 - f.y);
                    f = __half22float2(h[2]); al[2] = pack_h2(p02 - f.x, p03 - f.y);
                    f = __half22float2(h[3]); al[3] = pack_h2(p12 - f.x, p13 - f.y);
                }
#pragma unroll
                for (int jj = 0; jj < JPG; ++jj) {
                    const int j = gi * JPG + jj;
                    const int d = warp * 64 + j * 8 + gid;
                    uint32_t b[2];
                    if constexpr (KV_MODE == 5) {
                        // the warp's raw slab (the row's bytes as loaded): dim d's code nibble sits
                        // at its block's scale pair (two bytes, the second block's 18 deeper) plus
                        // code byte d & 15, low nibble unless the element is one of the block's upper
                        // sixteen - and the two cells' nibbles merge into one cvt
                        const unsigned char* sl = smem_raw + sizeof(Smem<KV_MODE>) + (size_t) warp * (CH * 36);
                        const int db = 18 * ((d >> 5) & 1) + 2 + (d & 15), sh = 4 * ((d >> 4) & 1);
                        const uint32_t e0 = sl[(size_t) cA * 36 + db], f0 = sl[(size_t)(cA + 1) * 36 + db];
                        const uint32_t e1 = sl[(size_t) cB * 36 + db], f1 = sl[(size_t)(cB + 1) * 36 + db];
                        b[0] = e2m1_byte_h2(((e0 >> sh) & 0x0fu) | ((f0 << (4 - sh)) & 0xf0u));
                        b[1] = e2m1_byte_h2(((e1 >> sh) & 0x0fu) | ((f1 << (4 - sh)) & 0xf0u));
                    } else if constexpr (KV_MODE == 4) {
                        const uint32_t x0 = (uint8_t) S.v[cA][d] | ((uint32_t) (uint8_t) S.v[cA + 1][d] << 8);
                        const uint32_t x1 = (uint8_t) S.v[cB][d] | ((uint32_t) (uint8_t) S.v[cB + 1][d] << 8);
                        b[0] = i8x2_to_h2(x0);
                        b[1] = i8x2_to_h2(x1);
                    } else {
                        const __half2 h0 = __halves2half2(S.v[cA][d], S.v[cA + 1][d]);
                        const __half2 h1 = __halves2half2(S.v[cB][d], S.v[cB + 1][d]);
                        b[0] = *reinterpret_cast<const uint32_t*>(&h0);
                        b[1] = *reinterpret_cast<const uint32_t*>(&h1);
                    }
                    mma16816(tmp[j], ah, b);
#ifndef D1_NO_PLO
                    mma16816(tmp[j], al, b);
#endif
                }
            }
            }
            const float a0 = S.alpha[gid], a1 = S.alpha[gid + 8];
#pragma unroll
            for (int j = 0; j < 8; ++j) {
                const float vdown = vdown_g[j / JPG];
                acc[j][0] = fmaf(acc[j][0], a0, tmp[j][0] * vdown);
                acc[j][1] = fmaf(acc[j][1], a0, tmp[j][1] * vdown);
                acc[j][2] = fmaf(acc[j][2], a1, tmp[j][2] * vdown);
                acc[j][3] = fmaf(acc[j][3], a1, tmp[j][3] * vdown);
            }
        }
    }
    __syncthreads();
    const float l0 = S.lsum[gid], l1 = S.lsum[gid + 8];
    const float i0 = l0 > 0.0f ? 1.0f / l0 : 0.0f, i1 = l1 > 0.0f ? 1.0f / l1 : 0.0f;
    const auto gate = [](float x, float y) {   // gate_attn's expression, x the kernel's own fp32 output
        return __half_as_ushort(__float2half_rn(x * (1.0f / (1.0f + expf(-y)))));
    };
#pragma unroll
    for (int j = 0; j < 8; ++j) {
        const int d = warp * 64 + j * 8 + 2 * tig;
        if constexpr (GATE) {
            const float2 g0 = *reinterpret_cast<const float2*>(qf + (size_t) gid * 2 * HD + d);
            *reinterpret_cast<uint32_t*>(o16 + (size_t) gid * HD + d) =
                gate(acc[j][0] * i0, g0.x) | ((uint32_t) gate(acc[j][1] * i0, g0.y) << 16);
            if (gid + 8 < G) {
                const float2 g1 = *reinterpret_cast<const float2*>(qf + (size_t) (gid + 8) * 2 * HD + d);
                *reinterpret_cast<uint32_t*>(o16 + (size_t) (gid + 8) * HD + d) =
                    gate(acc[j][2] * i1, g1.x) | ((uint32_t) gate(acc[j][3] * i1, g1.y) << 16);
            }
        } else {
            *reinterpret_cast<float2*>(attn + (size_t) gid * HD + d) = make_float2(acc[j][0] * i0, acc[j][1] * i0);
            if (gid + 8 < G)
                *reinterpret_cast<float2*>(attn + (size_t) (gid + 8) * HD + d) =
                    make_float2(acc[j][2] * i1, acc[j][3] * i1);
        }
    }
}

// ---- v3 (fp16, int8 or NVFP4 KV; adapted from Infernix, Apache-2.0, see THIRD_PARTY_LICENSES): each warp owns whole 16-cell tiles (cells w, w+4, ... of the list), runs q.k and p.v over all
// 256 dims with a single FP16 MMA (FP32 accumulate) and keeps its own online softmax and output accumulators in
// registers. Warps never sync during the loop; one merge at the end combines the four partial softmaxes. Each warp
// gathers its own tiles with cp.async into a private double-buffered stage. NVFP4 rows stage RAW and each lane
// decodes the code bytes its own MMA B fragments need straight into FP16, so only their scales are decoded into
// shared memory; the MMA path is then int8's with 4x the scale groups.
constexpr int TILE = 16;                   // cells per warp tile
constexpr int NWARP = THREADS / 32;
constexpr int QROW = HD * 2;               // bytes of one FP16 q row
constexpr int KROW = HD;                   // bytes of one int8 K or V row
constexpr int HALF_BYTES = TILE * KROW + TILE * 8;   // int8 K (or V) codes, then their scales (4 halves a cell)

constexpr int F16_ROW = HD * 2;                 // bytes of one fp16 K or V row
constexpr int F16_TILE_BYTES = TILE * F16_ROW;  // one fp16 K (or V) tile

// the v3 kernel's KV kinds: fp16 pools, int8 pools, NVFP4 pools (raw rows, decoded into the fragments at use)
constexpr int KV3_FP16 = 0, KV3_INT8 = 1, KV3_NVFP4 = 2;
constexpr int NV4_ROWB = (HD / QK4_0) * (int) sizeof(block_q4_0);   // 144 B: one NVFP4 row, 8 blocks x 18 B
constexpr int NV4_RAW_BYTES = TILE * NV4_ROWB;      // the raw NVFP4 tile (16 x 144 = 2304 B) cp.async stages
constexpr int NV4_SCALE_BYTES = TILE * 32;          // NVFP4: 16 FP16 scales (E4M3) per cell instead of 4
constexpr int NVFP4_TILE_BYTES = NV4_RAW_BYTES + NV4_SCALE_BYTES;   // the raw rows, then their decoded scales
constexpr int NV4_RAW_OFF = 0;                      // the raw tile stages at the slot's start
constexpr int NV4_SCALE_OFF = NV4_RAW_BYTES;        // and the scales right after it, where ksc / vsc read them

// A warp's stage is one K tile and one V tile (int8 or NVFP4 codes with their scales, or fp16 rows), each refilled as soon as it
// is consumed: the int8 block's shared memory then lets two blocks share an SM, as its registers do.
template <int KIND>
struct Smem3 {
    static constexpr int STAGE = KIND == KV3_FP16 ? F16_TILE_BYTES
                               : KIND == KV3_NVFP4 ? NVFP4_TILE_BYTES : HALF_BYTES;
    alignas(16) unsigned char q[16 * QROW];
    alignas(16) unsigned char stage[NWARP][2][STAGE];
    float qmax[NWARP];
    float mw[NWARP][16];
    float lw[NWARP][16];
    // the merge's rows overlay the stages, a slice of the dims at a time. NVFP4's slot is only its raw tile plus
    // the scales, so it takes four passes to fit the rows under it.
    static constexpr int PASSES = KIND == KV3_FP16 ? 1 : KIND == KV3_NVFP4 ? 4 : 2;
    static constexpr int OSTRIDE = HD / PASSES + 16;   // merge row stride in floats
};
static_assert(NWARP * 12 * Smem3<KV3_FP16>::OSTRIDE * 4 <= NWARP * 2 * Smem3<KV3_FP16>::STAGE, "merge rows overlay the stages");
static_assert(NWARP * 12 * Smem3<KV3_INT8>::OSTRIDE * 4 <= NWARP * 2 * Smem3<KV3_INT8>::STAGE, "merge rows overlay the stages");
static_assert(NWARP * 12 * Smem3<KV3_NVFP4>::OSTRIDE * 4 <= NWARP * 2 * Smem3<KV3_NVFP4>::STAGE, "merge rows overlay the stages");
// ROT (the gated NVFP4 kernel, below) parks its normalized output rows in two more slices after the merge rows and
// two more in S.q, 12 rows x HD / PASSES floats each (NVFP4 merges in four passes, so a slice is 12 x 64 floats).
static_assert((NWARP * 12 * Smem3<KV3_NVFP4>::OSTRIDE + 2 * 12 * (HD / Smem3<KV3_NVFP4>::PASSES)) * 4 <=
              NWARP * 2 * Smem3<KV3_NVFP4>::STAGE, "the ROT output slices fit after the merge rows");
static_assert(2 * 12 * (HD / Smem3<KV3_NVFP4>::PASSES) * 4 <= (int) sizeof(Smem3<KV3_NVFP4>::q),
              "the ROT output slices fit in S.q");

// 16-byte chunk c of row r lives at c ^ (r & 7): the rows one ldmatrix reads hit distinct banks.
__device__ __forceinline__ int swz16(int row, int row_bytes, int chunk) {
    return row * row_bytes + ((chunk ^ (row & 7)) << 4);
}
__device__ __forceinline__ unsigned smem_addr(const void* p) {
    return (unsigned) __cvta_generic_to_shared(p);
}
__device__ __forceinline__ void ldsm_x4(uint32_t* r, unsigned a) {
    asm volatile("ldmatrix.sync.aligned.m8n8.x4.shared.b16 {%0,%1,%2,%3}, [%4];\n"
                 : "=r"(r[0]), "=r"(r[1]), "=r"(r[2]), "=r"(r[3])
                 : "r"(a));
}
__device__ __forceinline__ void ldsm_x2(uint32_t* r, unsigned a) {
    asm volatile("ldmatrix.sync.aligned.m8n8.x2.shared.b16 {%0,%1}, [%2];\n" : "=r"(r[0]), "=r"(r[1]) : "r"(a));
}
__device__ __forceinline__ void ldsm_x4_t(uint32_t* r, unsigned a) {
    asm volatile("ldmatrix.sync.aligned.m8n8.x4.trans.shared.b16 {%0,%1,%2,%3}, [%4];\n"
                 : "=r"(r[0]), "=r"(r[1]), "=r"(r[2]), "=r"(r[3])
                 : "r"(a));
}
template <int BYTES>
__device__ __forceinline__ void cp_async_zfill(void* smem, const void* gmem, bool valid) {
    const unsigned sa = smem_addr(smem);
    if constexpr (BYTES == 16) {
        asm volatile("cp.async.cg.shared.global [%0], [%1], 16, %2;\n" ::"r"(sa), "l"(gmem), "r"(valid ? 16 : 0));
    } else {
        asm volatile("cp.async.ca.shared.global [%0], [%1], 8, %2;\n" ::"r"(sa), "l"(gmem), "r"(valid ? 8 : 0));
    }
}
__device__ __forceinline__ void cp_async_commit() {
    asm volatile("cp.async.commit_group;\n" ::);
}
__device__ __forceinline__ void cp_async_wait1() {
    asm volatile("cp.async.wait_group 1;\n" ::);
}
__device__ __forceinline__ void cp_async_wait0() {
    asm volatile("cp.async.wait_group 0;\n" ::);
}
__device__ __forceinline__ float ex2(float x) {
    float y;
    asm("ex2.approx.ftz.f32 %0, %1;\n" : "=f"(y) : "f"(x));
    return y;
}

// MMA k position {2t, 2t+1 | 2t+8, 2t+9} of a 16-wide step takes dims {4t..4t+3} of a code row (what one
// ldmatrix lane receives), so q is stored in that order and the dot product is unchanged.
__device__ __forceinline__ int q_position(int d) {
    const int local = d & 15;
    return (d & ~15) + (((local & 2) != 0 ? 8 : 0) + 2 * (local >> 2) + (local & 1));
}

// Four int8 codes (dims d..d+3 of a K row) as the two FP16 B registers of one k step, widened exactly.
__device__ __forceinline__ void widen_codes(uint32_t codes, uint32_t& lo, uint32_t& hi) {
    const uint32_t biased = codes ^ 0x80808080u;
    const uint32_t e = __byte_perm(biased, 0x64646464u, 0x5140);
    const uint32_t o = __byte_perm(biased, 0x64646464u, 0x7362);
    const __half2 off = __float2half2_rn(1152.0f);
    const __half2 l = __hsub2(*reinterpret_cast<const __half2*>(&e), off);
    const __half2 h = __hsub2(*reinterpret_cast<const __half2*>(&o), off);
    lo = *reinterpret_cast<const uint32_t*>(&l);
    hi = *reinterpret_cast<const uint32_t*>(&h);
}

// One transposed-ldmatrix lane of an int8 [cell][dim] tile holds {V[k][d], V[k][d+1], V[k+1][d], V[k+1][d+1]}: the
// FP16 B pairs {V[k][d], V[k+1][d]} (even) and {V[k][d+1], V[k+1][d+1]} (odd), each code widened exactly and
// multiplied once by its cell's scale (scales = {s_k, s_k+1}).
__device__ __forceinline__ void decode_v_pair(uint32_t codes, __half2 scales, uint32_t& even, uint32_t& odd) {
    const uint32_t biased = codes ^ 0x80808080u;
    const uint32_t e = __byte_perm(biased, 0x64646464u, 0x4240);
    const uint32_t o = __byte_perm(biased, 0x64646464u, 0x4341);
    const __half2 off = __float2half2_rn(1152.0f);
    const __half2 ve = __hmul2(__hsub2(*reinterpret_cast<const __half2*>(&e), off), scales);
    const __half2 vo = __hmul2(__hsub2(*reinterpret_cast<const __half2*>(&o), off), scales);
    even = *reinterpret_cast<const uint32_t*>(&ve);
    odd = *reinterpret_cast<const uint32_t*>(&vo);
}

// The two E4M3 scale bytes of one raw NVFP4 block (db = the 16-bit pair, low byte = group 2b) as the FP16 pair
// {s_2b, s_2b + 1}. E4M3 -> FP16 is exact, subnormals included.
__device__ __forceinline__ __half2 nv4_scale_pair(uint32_t db) {
    const __half2_raw hr = __nv_cvt_fp8x2_to_halfraw2((__nv_fp8x2_storage_t) db, __NV_E4M3);
    return *reinterpret_cast<const __half2*>(&hr);   // the codes convert to their true E2M1 values: the scale stays raw
}

// The two FP16 B registers of one 16-dim NVFP4 K group, from the four raw code bytes the lane's fragment needs (byte
// j of a block holds dim j's low nibble and dim 16 + j's high one): h = 0 for the low nibbles (group 2b), 1 for the
// high ones (group 2b + 1). b0 = {c0, c1} and b1 = {c2, c3} - the same registers widen_codes builds from the same
// four codes - each multiplied by scale, the key's FP16 scale for this group broadcast to both halves: code x scale
// is exact in FP16 (|code x scale| <= 6 x 448 = 2,688, at least 2^-10 when not zero, at most 8 significant bits), so folding it in costs
// nothing and lets every group accumulate into the same score.
__device__ __forceinline__ void nv4_k_frag(uint32_t w, int h, __half2 scale, uint32_t& b0, uint32_t& b1) {
    // one cvt.rn.f16x2.e2m1x2 per byte: d[j] = {low nibble of byte j, high nibble of byte j} as true E2M1 values; the
    // fragment's same-nibble pairs are consecutive bytes' low (h = 0) or high (h = 1) halves, one __byte_perm each
    uint32_t d[4];
    e2m1x8_f16x2(w, d);
    const uint32_t sel = h == 0 ? 0x5410u : 0x7632u;   // {c0, c1} and {c2, c3} for h = 0
    const uint32_t p0 = __byte_perm(d[0], d[1], sel), p1 = __byte_perm(d[2], d[3], sel);
    const __half2 l = __hmul2(*reinterpret_cast<const __half2*>(&p0), scale);
    const __half2 hh = __hmul2(*reinterpret_cast<const __half2*>(&p1), scale);
    b0 = *reinterpret_cast<const uint32_t*>(&l);
    b1 = *reinterpret_cast<const uint32_t*>(&hh);
}

// The even/odd FP16 B pairs of one 16-dim NVFP4 V chunk: w0 = the raw bytes d, d + 1 of key row k and w1 = the same
// of key row k + 1, so the packed word is exactly the code word ldsm_x4_t handed over, {V[k][d], V[k][d+1],
// V[k+1][d], V[k+1][d+1]}. even = {V[k][d], V[k+1][d]} and odd = {V[k][d+1], V[k+1][d+1]} - the same registers
// decode_v_pair builds, its scale multiply included (the V scale cannot wait for after the MMA, which sums over
// keys and so cannot take one scale per key pair).
__device__ __forceinline__ void nv4_v_frag(uint32_t w0, uint32_t w1, int h, __half2 scale, uint32_t& even,
                                           uint32_t& odd) {
    // as in nv4_k_frag: the combined word's bytes are V[k][d], V[k][d+1], V[k+1][d], V[k+1][d+1], so even = bytes 0
    // and 2's nibble h, odd = bytes 1 and 3's
    uint32_t d[4];
    e2m1x8_f16x2(w0 | (w1 << 16), d);
    const uint32_t sel = h == 0 ? 0x5410u : 0x7632u;
    const uint32_t p0 = __byte_perm(d[0], d[2], sel), p1 = __byte_perm(d[1], d[3], sel);
    const __half2 ve = __hmul2(*reinterpret_cast<const __half2*>(&p0), scale);   // decode_v_pair's code x scale,
    const __half2 vo = __hmul2(*reinterpret_cast<const __half2*>(&p1), scale);   // which the V scale must be
    even = *reinterpret_cast<const uint32_t*>(&ve);
    odd = *reinterpret_cast<const uint32_t*>(&vo);
}

// The gate: attention's normalized value x times sigmoid of q_full's gate half y, as FP16 bits - gate_attn's
// expression, so the same bits. One definition for the merge epilogue and for ROT's, which gates after the
// rotation back.
__device__ __forceinline__ uint16_t gate_out(float x, float y) {
    return __half_as_ushort(__float2half_rn(x * (1.0f / (1.0f + expf(-y)))));
}

// GATE: the output gated by sigmoid of q_full's gate half and rounded to FP16 bits (gate_attn's expression) into o16, in
// place of the fp32 rows in attn. For NVFP4 (ROT below) q arrives UNROTATED and the kernel does the two FWHT-256
// rotations itself - q's in its prologue, the output's right before the gate - so the gated entry takes NVFP4 too;
// GATE is true for the fp16, int8 and NVFP4 kinds.
template <int KIND, bool GATE>
__global__ void __launch_bounds__(THREADS, 2) prompt_attn_warp_kernel(const float* __restrict__ q, QsaAttnPools p,
                                                                   const int32_t* __restrict__ ids,
                                                                   const int32_t* __restrict__ steps, int n_kv_heads,
                                                                   int page_size, float scale_log2,
                                                                   float* __restrict__ attn, int cap,
                                                                   const float* __restrict__ qf,
                                                                   uint16_t* __restrict__ o16) {
    extern __shared__ __align__(16) unsigned char smem_raw[];
    Smem3<KIND>& S = *reinterpret_cast<Smem3<KIND>*>(smem_raw);
    const int qi = blockIdx.x, kvh = blockIdx.y;
    const int n_head = n_kv_heads * G;
    q += (size_t) qi * n_head * HD + (size_t) kvh * G * HD;
    attn += (size_t) qi * n_head * HD + (size_t) kvh * G * HD;
    if constexpr (GATE) {
        o16 += (size_t) qi * n_head * HD + (size_t) kvh * G * HD;
        qf += (size_t) qi * n_head * 2 * HD + (size_t) kvh * G * 2 * HD + HD;   // this KV head's first head's gate half
    }
    ids += (size_t) qi * cap;
    const int n = __ldg(steps + (size_t) qi * kStepCount + kStepWidth);
    const int t = threadIdx.x, lane = t & 31, warp = t >> 5;
    const int gid = lane >> 2, lid = lane & 3;

    // NVFP4 with the gate (ROT): q arrives UNROTATED, so the warp rotates its own q rows here and rotates the
    // output back in its epilogue - what the unfused sequence does with fwht256_inplace_cuda before and after the
    // kernel. The same fwht256_regs and the same order, so the same bits.
    constexpr bool ROT = KIND == KV3_NVFP4 && GATE;
    constexpr int NQ = (G + NWARP - 1) / NWARP;   // this warp's q rows
    float qr[ROT ? NQ : 1][8];
    // q: power-of-two prescale over all 12 heads (keeps the FP16 products in range), then FP16 rows in k-step order;
    // rows 12..15 are zero. The max reads q in float4s (it is 16-byte aligned and G * HD is a multiple of 4, and the
    // max is order-independent, so the value is the same as the 4-byte loop's); ROT takes it over its rotated
    // registers, the values it stages.
    float qm = 0.0f;
    if constexpr (ROT) {
#pragma unroll
        for (int j = 0; j < NQ; ++j) {
            const int r = warp + NWARP * j;   // rows G..15 are never staged from qr (they are zero)
#pragma unroll
            for (int k = 0; k < HD / 32; ++k) qr[j][k] = r < G ? q[(size_t) r * HD + 32 * k + lane] : 0.0f;
            fwht256_regs(qr[j], lane, 1.0f / 16.0f);
#pragma unroll
            for (int k = 0; k < HD / 32; ++k) qm = fmaxf(qm, fabsf(qr[j][k]));
        }
    } else {
        const float4* const qv = reinterpret_cast<const float4*>(q);
#pragma unroll
        for (int i = t; i < G * HD / 4; i += THREADS) {
            const float4 v = qv[i];
            qm = fmaxf(qm, fmaxf(fmaxf(fabsf(v.x), fabsf(v.y)), fmaxf(fabsf(v.z), fabsf(v.w))));
        }
    }
#pragma unroll
    for (int o = 16; o > 0; o >>= 1) qm = fmaxf(qm, __shfl_xor_sync(0xffffffffu, qm, o));
    if (lane == 0) S.qmax[warp] = qm;
    __syncthreads();
    qm = fmaxf(fmaxf(S.qmax[0], S.qmax[1]), fmaxf(S.qmax[2], S.qmax[3]));
    int qe = 0;
    if (qm > 0.0f) frexpf(qm, &qe);
    const float qup = ldexpf(1.0f, 14 - qe), qdown = ldexpf(scale_log2, qe - 14);
    if constexpr (ROT) {   // the rotated rows from the registers; d = lane + 32 * k is the element qr[j][k] holds.
                           // Two loops so the pad rows G..15 never index past qr.
#pragma unroll
        for (int j = 0; j < NQ; ++j) {
            const int r = warp + NWARP * j;
#pragma unroll
            for (int k = 0; k < HD / 32; ++k) {
                const int d = lane + 32 * k, e = q_position(d);
                const float v = r < G ? qr[j][k] * qup : 0.0f;
                *reinterpret_cast<__half*>(S.q + swz16(r, QROW, e >> 3) + 2 * (e & 7)) = __float2half_rn(v);
            }
        }
#pragma unroll
        for (int j = NQ; j < 16 / NWARP; ++j) {   // the pad rows: zeros
            const int r = warp + NWARP * j;
#pragma unroll
            for (int k = 0; k < HD / 32; ++k) {
                const int e = q_position(lane + 32 * k);
                *reinterpret_cast<__half*>(S.q + swz16(r, QROW, e >> 3) + 2 * (e & 7)) = __float2half_rn(0.0f);
            }
        }
    } else {
        for (int r = warp; r < 16; r += NWARP) {
#pragma unroll
            for (int k = 0; k < HD / 32; ++k) {
                const int d = lane + 32 * k, e = KIND == KV3_FP16 ? d : q_position(d);
                const float v = r < G ? q[(size_t) r * HD + d] * qup : 0.0f;
                *reinterpret_cast<__half*>(S.q + swz16(r, QROW, e >> 3) + 2 * (e & 7)) = __float2half_rn(v);
            }
        }
    }
    __syncthreads();

    const int n_tiles = (n + TILE - 1) / TILE;
    unsigned char* stg = &S.stage[warp][0][0];
    auto cell_of = [&](int tile) -> int {
        const int c = tile * TILE + (lane & 15);
        return c < n ? __ldg(ids + c) : -1;
    };
    // Gathers a tile's int8 K (or V) codes and scales into dst; cells past the list are zero-filled. r is the
    // tile's pool row (row_of, looked up an iteration ahead of the issue), -1 when the tile has no cell.
    auto issue_q8 = [&](long long r, const int8_t* codes, const void* scales, unsigned char* dst) {
#pragma unroll
        for (int j = 0; j < 8; ++j) {
            const int row = 2 * j + (lane >> 4), c = lane & 15;
            const long long rr = __shfl_sync(0xffffffffu, r, row);
            const bool ok = rr >= 0;
            cp_async_zfill<16>(dst + swz16(row, KROW, c), codes + (ok ? (size_t) rr * HD + c * 16 : 0), ok);
        }
        if (lane < 16) {
            const bool ok = r >= 0;
            const unsigned char* sc = reinterpret_cast<const unsigned char*>(scales);
            cp_async_zfill<8>(dst + TILE * KROW + lane * 8, ok ? (const void*) (sc + r * 8) : (const void*) sc, ok);
        }
    };

    // fp16 K or V rows of a tile (one 512-byte row per cell, a lane per 16-byte piece); cells past the list are zero-filled
    // (fp16 keeps its own loader flow: the page lookup sits here, at the issue point; the row-ahead pipeline
    // below only pays off for int8 and NVFP4)
    auto issue_f16 = [&](int cell, const uint16_t* pool, unsigned char* dst) {
        long long r = -1;
        if (cell >= 0) {
            const long long page = (long long) __ldg(p.page_table + cell / page_size);
            r = (page * n_kv_heads + kvh) * page_size + (cell % page_size);
        }
#pragma unroll
        for (int row = 0; row < TILE; ++row) {
            const long long rr = __shfl_sync(0xffffffffu, r, row);
            const bool ok = rr >= 0;
            cp_async_zfill<16>(dst + swz16(row, F16_ROW, lane), pool + (ok ? (size_t) rr * HD + lane * 8 : 0), ok);
        }
    };

    // NVFP4 K or V rows of a tile, staged RAW with cp.async into the stage slot (16 rows x 144 B = 2304 B; a 144-B
    // row stride spreads the fragment reads across banks, where a per-row 256-B region would put every row at bank
    // 0), so the copy overlaps the tile's own MMA work; q.k and p.v then decode the bytes their fragments need where
    // they use them, and decode_nvfp4_scales only the scales into shared memory. Rows are 16-byte aligned; a row
    // with no cell zfills to zero bytes, which decode to zero codes AND zero scales, like any other no-cell row.
    // r is the tile's pool row (row_of), -1 when the tile has no cell.
    auto issue_nvfp4_raw = [&](long long r, const uint8_t* pool, unsigned char* dst) {
        constexpr int PIECES = TILE * (NV4_ROWB / 16);                  // 144 16-byte pieces, 4.5 per lane
        // fixed 5 trips for every lane: the __shfl_sync below needs all 32 lanes, and a lane-dependent trip count
        // would deadlock it; lanes past the tile clamp to the last row and skip the copy
#pragma unroll
        for (int k = 0; k < (PIECES + 31) / 32; ++k) {
            const int i = lane + 32 * k;
            const int row = min(i, PIECES - 1) / (NV4_ROWB / 16), pc = i % (NV4_ROWB / 16);
            const long long rr = __shfl_sync(0xffffffffu, r, row);
            if (i < PIECES) {
                const bool ok = rr >= 0;
                cp_async_zfill<16>(dst + NV4_RAW_OFF + row * NV4_ROWB + pc * 16,
                                   pool + (ok ? (size_t) rr * NV4_ROWB + pc * 16 : 0), ok);
            }
        }
    };

    // Decodes a staged raw NVFP4 tile's scales: the row's 16 E4M3 scales as FP16 halves (exact) in the scale
    // area above its raw rows, so q.k and p.v read the same ksc / vsc values the int8-shaped decode would give
    // (the codes decode into the MMA fragments where they are used). One (row,
    // block) item per quarter-lane (16 rows x 8 blocks = 128 items, 4 per lane); block b's two scale bytes are the
    // low half of word (18b >> 2) for b even and its high half for b odd. The reads are all of the raw area and the
    // writes all above it, so no lane can read another's write and the pass needs no barrier of its own - only the
    // trailing one, to publish the writes to the warp.
    auto decode_nvfp4_scales = [&](unsigned char* dst) {
        const uint32_t* const raw = reinterpret_cast<const uint32_t*>(dst + NV4_RAW_OFF);
#pragma unroll
        for (int it = 0; it < 4; ++it) {
            const int item = lane + 32 * it;
            const int row = item >> 3, b = item & 7;
            const uint32_t w = raw[row * (NV4_ROWB / 4) + ((b * NV4_ROWB / 8) >> 2)];
            const uint32_t db = (b & 1) ? (w >> 16) : (w & 0xffffu);   // the two scale bytes
            *reinterpret_cast<__half2*>(dst + NV4_SCALE_OFF + row * 32 + 4 * b) = nv4_scale_pair(db);   // 2b, 2b + 1
        }
        __syncwarp();
    };

    float o[16][2][4];
#pragma unroll
    for (int b = 0; b < 16; ++b)
#pragma unroll
        for (int h = 0; h < 2; ++h) o[b][h][0] = o[b][h][1] = o[b][h][2] = o[b][h][3] = 0.0f;
    float m0 = -INFINITY, m1 = -INFINITY, l0 = 0.0f, l1 = 0.0f;

    const int my_tiles = warp < n_tiles ? (n_tiles - warp + NWARP - 1) / NWARP : 0;
    constexpr int VOFF = Smem3<KIND>::STAGE;   // the warp's V tile, after its K tile
    // r is the tile's pool row (int8 and NVFP4, row_of an iteration ahead); cell is its cell id (fp16, whose
    // issue_f16 looks the row up here from the cell)
    auto issue_k = [&](long long r, int cell) {
        if constexpr (KIND == KV3_FP16) issue_f16(cell, p.k_pool, stg);
        else if constexpr (KIND == KV3_NVFP4) issue_nvfp4_raw(r, p.k_q4, stg);
        else issue_q8(r, p.k_q, p.k_scale, stg);
    };
    auto issue_v = [&](long long r, int cell) {
        if constexpr (KIND == KV3_FP16) issue_f16(cell, p.v_pool, stg + VOFF);
        else if constexpr (KIND == KV3_NVFP4) issue_nvfp4_raw(r, p.v_q4, stg + VOFF);
        else issue_q8(r, p.v_q, p.v_scale, stg + VOFF);
    };
    // The pool row of a tile's cell in the K/V pools, -1 when the tile has no cell. One row_of per tile, an
    // iteration ahead of its use: the lookup does not sit at the issue point, where its global-load latency
    // would be paid, and K and V share one lookup. While tile j runs, r_a holds tile j + 1's row (issued after
    // tile j's q.k, so the page load has that much slack) and cell_p holds tile j + 2's cell, fetched one
    // iteration before row_of turns it into a row. int8 and NVFP4 only: fp16's issue_f16 looks the row up from
    // the cell at each issue.
    auto row_of = [&](int cell) -> long long {
        if (cell < 0) return -1;
        const long long page = (long long) __ldg(p.page_table + cell / page_size);
        return (page * n_kv_heads + kvh) * page_size + (cell % page_size);
    };
    const int c0 = my_tiles > 0 ? cell_of(warp) : -1;
    [[maybe_unused]] int cell_a = -1;   // fp16's own pipeline: tile j + 1's cell while tile j runs
    long long r0 = -1, r_a = -1;
    int cell_p = -1;
    if constexpr (KIND == KV3_FP16) {   // fp16's prologue: tile 1's cell is fetched
        if (my_tiles > 0) issue_k(r0, c0);   // AFTER the first tile's two commit groups (fetching it before them
        cp_async_commit();                   // slows fp16; int8 and NVFP4 want it earlier)
        if (my_tiles > 0) issue_v(r0, c0);
        cp_async_commit();
        cell_a = my_tiles > 1 ? cell_of(warp + NWARP) : -1;
    } else {   // int8 and NVFP4: r_a (tile j + 1's row) and cell_p (tile j + 2's cell)
        const int c1 = my_tiles > 1 ? cell_of(warp + NWARP) : -1;   // are computed before the first issue, so the
        cell_p = my_tiles > 2 ? cell_of(warp + 2 * NWARP) : -1;     // first loop iteration's issue has them ready
        r0 = row_of(c0);   // the first tile's row, computed directly
        r_a = row_of(c1);
        if (my_tiles > 0) issue_k(r0, c0);
        cp_async_commit();
        if (my_tiles > 0) issue_v(r0, c0);
        cp_async_commit();
    }

    const int a_mat = lane >> 3, a_row = (lane & 7) + ((a_mat & 1) << 3);
    for (int j = 0; j < my_tiles; ++j) {
        const int tile = warp + j * NWARP;
        const unsigned char* k_s = stg;
        const unsigned char* v_s = stg + VOFF;
        const int SCOFF = KIND == KV3_NVFP4 ? NV4_SCALE_OFF : TILE * KROW;   // the decoded scales, after the codes
        const __half* ksc = KIND == KV3_FP16 ? nullptr : reinterpret_cast<const __half*>(k_s + SCOFF);
        const __half* vsc = KIND == KV3_FP16 ? nullptr : reinterpret_cast<const __half*>(v_s + SCOFF);
        cp_async_wait1();   // this tile's K is in (its V may still be coming)
        __syncwarp();
        if constexpr (KIND == KV3_NVFP4) decode_nvfp4_scales(stg);   // only the raw K tile's scales, now

        // q.k: 16 k steps per cell pair; each 64-dim group's partial is scaled by that group's K scale
        float score[2][4];
#pragma unroll
        for (int nt = 0; nt < 2; ++nt) score[nt][0] = score[nt][1] = score[nt][2] = score[nt][3] = 0.0f;
        if constexpr (KIND == KV3_FP16) {   // K rows as stored: the B fragments of both 8-cell halves from one ldmatrix
            const int k_row = (lane & 7) + ((lane >> 4) << 3), k_half = (lane >> 3) & 1;
#pragma unroll
            for (int kb = 0; kb < HD / 16; ++kb) {
                uint32_t a[4], b[4];
                ldsm_x4(a, smem_addr(S.q + swz16(a_row, QROW, 2 * kb + (a_mat >> 1))));
                ldsm_x4(b, smem_addr(k_s + swz16(k_row, F16_ROW, 2 * kb + k_half)));
                mma16816(score[0], a, b);
                mma16816(score[1], a, b + 2);
            }
        } else if constexpr (KIND == KV3_INT8) {
#pragma unroll
        for (int g = 0; g < 4; ++g) {
            float acc[2][4];
#pragma unroll
            for (int nt = 0; nt < 2; ++nt) acc[nt][0] = acc[nt][1] = acc[nt][2] = acc[nt][3] = 0.0f;
#pragma unroll
            for (int kk = 0; kk < 4; ++kk) {
                const int kb = g * 4 + kk;
                uint32_t a[4], rb[2];
                ldsm_x4(a, smem_addr(S.q + swz16(a_row, QROW, 2 * kb + (a_mat >> 1))));
                ldsm_x2(rb, smem_addr(k_s + swz16(lane & 15, KROW, kb)));
                uint32_t b[2];
                widen_codes(rb[0], b[0], b[1]);
                mma16816(acc[0], a, b);
                widen_codes(rb[1], b[0], b[1]);
                mma16816(acc[1], a, b);
            }
#pragma unroll
            for (int nt = 0; nt < 2; ++nt) {
                const int key = nt * 8 + 2 * lid;
                const float ks0 = __half2float(ksc[key * 4 + g]), ks1 = __half2float(ksc[(key + 1) * 4 + g]);
                score[nt][0] = fmaf(ks0, acc[nt][0], score[nt][0]);
                score[nt][1] = fmaf(ks1, acc[nt][1], score[nt][1]);
                score[nt][2] = fmaf(ks0, acc[nt][2], score[nt][2]);
                score[nt][3] = fmaf(ks1, acc[nt][3], score[nt][3]);
            }
        }
        } else {   // NVFP4: each lane reads the raw code bytes its own B fragments need and builds the FP16 values
                   // straight from them, so the codes never become an int8 tile. For block b = g >> 1 the lane's
                   // four bytes are 4(lane & 3)..+3 of the block, of key rows lane >> 2 and 8 + (lane >> 2) (what
                   // ldsm_x2 handed over); their low nibbles are group 2b and their high nibbles group 2b + 1, so
                   // one read serves both groups. A B fragment belongs to the key of ITS row (lane >> 2, + 8 for
                   // the second), not to the accumulator's key 2(lane & 3), so the group scale goes into the
                   // fragment and - as in the fp16 path - all 16 groups accumulate straight into score.
            const int k_row = lane >> 2, k_off = 4 * (lane & 3);
            // two accumulator chains per n-tile, the even (h = 0) and odd (h = 1) k-steps: the 16-deep HMMA
            // dependency chain per score halves, and the chains add together before the softmax (an FP32
            // reassociation, so the score bits change, well inside the error bounds)
            float score_odd[2][4];
#pragma unroll
            for (int nt = 0; nt < 2; ++nt) score_odd[nt][0] = score_odd[nt][1] = score_odd[nt][2] = score_odd[nt][3] = 0.0f;
#pragma unroll
            for (int b = 0; b < 8; ++b) {
                const unsigned char* const rb = k_s + NV4_RAW_OFF + 18 * b + 2 + k_off;
                const unsigned char* const r0 = rb + NV4_ROWB * k_row;
                const unsigned char* const r1 = rb + NV4_ROWB * (k_row + 8);
                const uint32_t w0 = *reinterpret_cast<const uint16_t*>(r0) |
                                    ((uint32_t) *reinterpret_cast<const uint16_t*>(r0 + 2) << 16);
                const uint32_t w1 = *reinterpret_cast<const uint16_t*>(r1) |
                                    ((uint32_t) *reinterpret_cast<const uint16_t*>(r1 + 2) << 16);
#pragma unroll
                for (int h = 0; h < 2; ++h) {
                    const int g = 2 * b + h;
                    uint32_t a[4], bb[2];
                    ldsm_x4(a, smem_addr(S.q + swz16(a_row, QROW, 2 * g + (a_mat >> 1))));
                    nv4_k_frag(w0, h, __half2half2(ksc[k_row * 16 + g]), bb[0], bb[1]);
                    mma16816(h == 0 ? score[0] : score_odd[0], a, bb);
                    nv4_k_frag(w1, h, __half2half2(ksc[(k_row + 8) * 16 + g]), bb[0], bb[1]);
                    mma16816(h == 0 ? score[1] : score_odd[1], a, bb);
                }
            }
#pragma unroll
            for (int nt = 0; nt < 2; ++nt)
#pragma unroll
                for (int i = 0; i < 4; ++i) score[nt][i] += score_odd[nt][i];
        }
        // K is consumed: the next tile's K streams in while the softmax and p.v run
        __syncwarp();
        if (j + 1 < my_tiles) issue_k(r_a, cell_a);
        cp_async_commit();

        // online softmax over the tile (log2 domain); cells past the list are masked
        float bm0 = -INFINITY, bm1 = -INFINITY;
#pragma unroll
        for (int nt = 0; nt < 2; ++nt) {
            const int c = tile * TILE + nt * 8 + 2 * lid;
            score[nt][0] = c < n ? score[nt][0] * qdown : -INFINITY;
            score[nt][1] = c + 1 < n ? score[nt][1] * qdown : -INFINITY;
            score[nt][2] = c < n ? score[nt][2] * qdown : -INFINITY;
            score[nt][3] = c + 1 < n ? score[nt][3] * qdown : -INFINITY;
            bm0 = fmaxf(bm0, fmaxf(score[nt][0], score[nt][1]));
            bm1 = fmaxf(bm1, fmaxf(score[nt][2], score[nt][3]));
        }
#pragma unroll
        for (int x = 1; x < 4; x <<= 1) {
            bm0 = fmaxf(bm0, __shfl_xor_sync(0xffffffffu, bm0, x));
            bm1 = fmaxf(bm1, __shfl_xor_sync(0xffffffffu, bm1, x));
        }
        const float nm0 = fmaxf(m0, bm0), nm1 = fmaxf(m1, bm1);
        const float al0 = m0 == -INFINITY ? 0.0f : ex2(m0 - nm0), al1 = m1 == -INFINITY ? 0.0f : ex2(m1 - nm1);
        m0 = nm0;
        m1 = nm1;
        float pr[2][4], bl0 = 0.0f, bl1 = 0.0f;
#pragma unroll
        for (int nt = 0; nt < 2; ++nt) {
            pr[nt][0] = ex2(score[nt][0] - nm0);
            pr[nt][1] = ex2(score[nt][1] - nm0);
            pr[nt][2] = ex2(score[nt][2] - nm1);
            pr[nt][3] = ex2(score[nt][3] - nm1);
            bl0 += pr[nt][0] + pr[nt][1];
            bl1 += pr[nt][2] + pr[nt][3];
        }
        l0 = fmaf(l0, al0, bl0);
        l1 = fmaf(l1, al1, bl1);
        if (!__all_sync(0xffffffffu, al0 == 1.0f && al1 == 1.0f)) {
#pragma unroll
            for (int b = 0; b < 16; ++b)
#pragma unroll
                for (int h = 0; h < 2; ++h) {
                    o[b][h][0] *= al0;
                    o[b][h][1] *= al0;
                    o[b][h][2] *= al1;
                    o[b][h][3] *= al1;
                }
        }

        if constexpr (KIND == KV3_FP16) {   // p.v: p in FP16, V as stored (transposed ldmatrix gives the B fragments of two 8-dim blocks)
            uint32_t pa[4];
            pa[0] = pack_h2(pr[0][0], pr[0][1]);
            pa[1] = pack_h2(pr[0][2], pr[0][3]);
            pa[2] = pack_h2(pr[1][0], pr[1][1]);
            pa[3] = pack_h2(pr[1][2], pr[1][3]);
            cp_async_wait1();   // this tile's V is in (the next K may still be coming)
            __syncwarp();
            const int v_row = (lane & 7) + (((lane >> 3) & 1) << 3), v_half = lane >> 4;
#pragma unroll
            for (int c = 0; c < HD / 8; c += 2) {
                uint32_t r[4];
                ldsm_x4_t(r, smem_addr(v_s + swz16(v_row, F16_ROW, c + v_half)));
                mma16816(o[c / 2][0], pa, r);
                mma16816(o[c / 2][1], pa, r + 2);
            }
        } else {
        // p.v: B = code * V scale in FP16. An int8 tile whose largest scale exceeds 256 decodes with scales
        // divided by 2^shift and p multiplied by 2^shift (exact), keeping every product finite. For NVFP4 the
        // largest |code x scale| is 6 x 448 = 2,688 < 65,504 (true E2M1 values x raw scale), so no FP16
        // product can overflow: the
        // shift is provably 0 there and the vmax scan, `up` and `down` are dead code.
        {
            cp_async_wait1();   // this tile's V is in (the next K may still be coming)
            __syncwarp();
            if constexpr (KIND == KV3_NVFP4) decode_nvfp4_scales(stg + VOFF);   // only the raw V tile's scales, now
            uint32_t pa[4];
            [[maybe_unused]] __half2 down = __float2half2_rn(1.0f);   // int8 reassigns it below
            if constexpr (KIND == KV3_NVFP4) {   // p goes into the MMA as it is
                pa[0] = pack_h2(pr[0][0], pr[0][1]);
                pa[1] = pack_h2(pr[0][2], pr[0][3]);
                pa[2] = pack_h2(pr[1][0], pr[1][1]);
                pa[3] = pack_h2(pr[1][2], pr[1][3]);
            } else {
                float vmax = 0.0f;
                const __half2 pair = *reinterpret_cast<const __half2*>(vsc + 2 * lane);
                vmax = fmaxf(fabsf(__low2float(pair)), fabsf(__high2float(pair)));
#pragma unroll
                for (int x = 16; x > 0; x >>= 1) vmax = fmaxf(vmax, __shfl_xor_sync(0xffffffffu, vmax, x));
                int shift = 0;
                while (shift < 14 && ldexpf(vmax, -shift) > 256.0f) ++shift;
                const float up = ldexpf(1.0f, shift);
                pa[0] = pack_h2(pr[0][0] * up, pr[0][1] * up);
                pa[1] = pack_h2(pr[0][2] * up, pr[0][3] * up);
                pa[2] = pack_h2(pr[1][0] * up, pr[1][1] * up);
                pa[3] = pack_h2(pr[1][2] * up, pr[1][3] * up);
                down = __float2half2_rn(ldexpf(1.0f, -shift));
            }
            const int key = 2 * lid;
#pragma unroll
            for (int db = 0; db < 16; db += 2) {
                uint32_t r[4];
                if constexpr (KIND == KV3_NVFP4) {   // the raw bytes this lane's fragments need: rows k, k + 1 and
                    const int v_d = 2 * (lane >> 2);   // k + 8, k + 9 at bytes d, d + 1 of block db >> 1; the low
                    const unsigned char* const rb = v_s + NV4_RAW_OFF + 18 * (db >> 1) + 2 + v_d;   // nibbles are
                    r[0] = *reinterpret_cast<const uint16_t*>(rb + NV4_ROWB * key);   // chunk db, the high ones
                    r[1] = *reinterpret_cast<const uint16_t*>(rb + NV4_ROWB * (key + 1));   // chunk db + 1, and the
                    r[2] = *reinterpret_cast<const uint16_t*>(rb + NV4_ROWB * (key + 8));   // rows pair as ldsm_x4_t
                    r[3] = *reinterpret_cast<const uint16_t*>(rb + NV4_ROWB * (key + 9));   // handed them over
                } else {
                    const int v_row = (lane & 7) + (((lane >> 3) & 1) << 3), v_mat2 = lane >> 4;
                    ldsm_x4_t(r, smem_addr(v_s + swz16(v_row, KROW, db + v_mat2)));
                }
#pragma unroll
                for (int h = 0; h < 2; ++h) {
                    constexpr int NSC = KIND == KV3_NVFP4 ? 16 : 4;   // scales per cell
                    const int g = KIND == KV3_NVFP4 ? db + h : (db + h) >> 2;   // the 16-dim block this chunk covers
                    __half2 s01, s89;
                    if constexpr (KIND == KV3_NVFP4) {   // down is 1.0 for NVFP4, so the multiply is dropped
                        s01 = __halves2half2(vsc[key * NSC + g], vsc[(key + 1) * NSC + g]);
                        s89 = __halves2half2(vsc[(key + 8) * NSC + g], vsc[(key + 9) * NSC + g]);
                    } else {
                        s01 = __hmul2(__halves2half2(vsc[key * NSC + g], vsc[(key + 1) * NSC + g]), down);
                        s89 = __hmul2(__halves2half2(vsc[(key + 8) * NSC + g], vsc[(key + 9) * NSC + g]), down);
                    }
                    uint32_t e0, o0, e1, o1;
                    if constexpr (KIND == KV3_NVFP4) {   // the same pairs decode_v_pair built, from the raw bytes
                        nv4_v_frag(r[0], r[1], h, s01, e0, o0);
                        nv4_v_frag(r[2], r[3], h, s89, e1, o1);
                    } else {
                        decode_v_pair(r[2 * h], s01, e0, o0);
                        decode_v_pair(r[2 * h + 1], s89, e1, o1);
                    }
                    const uint32_t be[2] = {e0, e1}, bo[2] = {o0, o1};
                    mma16816(o[db + h][0], pa, be);
                    mma16816(o[db + h][1], pa, bo);
                }
            }
        }
        }
        __syncwarp();   // V is consumed: the next tile's V streams in while its q.k runs
        if (j + 1 < my_tiles) issue_v(r_a, cell_a);
        cp_async_commit();
        if constexpr (KIND == KV3_FP16) {   // fp16's own cell pipeline
            cell_a = j + 2 < my_tiles ? cell_of(warp + (j + 2) * NWARP) : -1;
        } else {   // tile j + 2's row for the next iteration's issues, and tile j + 3's cell one iteration further ahead
            r_a = j + 2 < my_tiles ? row_of(cell_p) : -1;
            cell_p = j + 3 < my_tiles ? cell_of(warp + (j + 3) * NWARP) : -1;
        }
    }
    cp_async_wait0();

    // merge the four partial softmaxes: row max and sum through smem, then every warp's rows, rescaled
    if (lid == 0) {
        S.mw[warp][gid] = m0;
        S.mw[warp][gid + 8] = m1;
    }
#pragma unroll
    for (int x = 1; x < 4; x <<= 1) {
        l0 += __shfl_xor_sync(0xffffffffu, l0, x);
        l1 += __shfl_xor_sync(0xffffffffu, l1, x);
    }
    if (lid == 0) {
        S.lw[warp][gid] = l0;
        S.lw[warp][gid + 8] = l1;
    }
    __syncthreads();
    float M0 = -INFINITY, M1 = -INFINITY;
#pragma unroll
    for (int w = 0; w < NWARP; ++w) {
        M0 = fmaxf(M0, S.mw[w][gid]);
        M1 = fmaxf(M1, S.mw[w][gid + 8]);
    }
    const float f0 = m0 == -INFINITY ? 0.0f : ex2(m0 - M0), f1 = m1 == -INFINITY ? 0.0f : ex2(m1 - M1);
    float* mrg = reinterpret_cast<float*>(&S.stage[0][0][0]);
    constexpr int PASSES = Smem3<KIND>::PASSES, OSTRIDE = Smem3<KIND>::OSTRIDE, PD = HD / PASSES, PB = 16 / PASSES;
    // ROT: the normalized rows wait here between the merge and the rotation back - 12 rows x PD floats a slice,
    // one per pass: slices 0 and 1 right after the merge rows in the stage bytes, slices 2 and 3 in S.q (nothing
    // reads q after the main loop). The static_asserts above bound both.
    auto out_slice = [&](int pass) -> float* {
        float* const after = mrg + (size_t) NWARP * 12 * OSTRIDE;
        return pass < 2 ? after + pass * (12 * PD) : reinterpret_cast<float*>(&S.q[0]) + (pass - 2) * (12 * PD);
    };
#pragma unroll
    for (int pass = 0; pass < PASSES; ++pass) {
        if (pass > 0) __syncthreads();   // the last slice is read
#pragma unroll
        for (int b = pass * PB; b < (pass + 1) * PB; ++b) {
            float* r0 = mrg + ((size_t) warp * G + gid) * OSTRIDE - pass * PD;
            float* r1 = mrg + ((size_t) warp * G + gid + 8) * OSTRIDE - pass * PD;
            if constexpr (KIND == KV3_FP16) {   // o[b][h] holds dims 16 b + 8 h + 2 lid, +1
                const int d = 16 * b + 2 * lid;
                *reinterpret_cast<float2*>(r0 + d) = make_float2(o[b][0][0] * f0, o[b][0][1] * f0);
                *reinterpret_cast<float2*>(r0 + d + 8) = make_float2(o[b][1][0] * f0, o[b][1][1] * f0);
                if (gid + 8 < G) {
                    *reinterpret_cast<float2*>(r1 + d) = make_float2(o[b][0][2] * f1, o[b][0][3] * f1);
                    *reinterpret_cast<float2*>(r1 + d + 8) = make_float2(o[b][1][2] * f1, o[b][1][3] * f1);
                }
            } else {   // dims 16 b + 4 lid .. + 3: the K code order interleaves the two halves
                const int d = 16 * b + 4 * lid;
                *reinterpret_cast<float4*>(r0 + d) =
                    make_float4(o[b][0][0] * f0, o[b][1][0] * f0, o[b][0][1] * f0, o[b][1][1] * f0);
                if (gid + 8 < G)
                    *reinterpret_cast<float4*>(r1 + d) =
                        make_float4(o[b][0][2] * f1, o[b][1][2] * f1, o[b][0][3] * f1, o[b][1][3] * f1);
            }
        }
        __syncthreads();
        for (int i = t; i < G * PD / 4; i += THREADS) {
            const int r = i / (PD / 4), dl = (i % (PD / 4)) * 4;
            float L = 0.0f;
            float4 acc = make_float4(0.f, 0.f, 0.f, 0.f);
            float Mr = -INFINITY;
#pragma unroll
            for (int w = 0; w < NWARP; ++w) Mr = fmaxf(Mr, S.mw[w][r]);
#pragma unroll
            for (int w = 0; w < NWARP; ++w) {
                const float mw = S.mw[w][r];
                L += mw == -INFINITY ? 0.0f : S.lw[w][r] * ex2(mw - Mr);
                const float4 v = *reinterpret_cast<const float4*>(mrg + ((size_t) w * G + r) * OSTRIDE + dl);
                acc.x += v.x; acc.y += v.y; acc.z += v.z; acc.w += v.w;
            }
            const float inv = L > 0.0f ? 1.0f / L : 0.0f;
            const float4 a = make_float4(acc.x * inv, acc.y * inv, acc.z * inv, acc.w * inv);
            [[maybe_unused]] const int d = pass * PD + dl;
            if constexpr (ROT) {   // unrotated and ungated: the pass below rotates and gates the whole row
                *reinterpret_cast<float4*>(out_slice(pass) + (size_t) r * PD + dl) = a;
            } else if constexpr (GATE) {
                const float4 g = *reinterpret_cast<const float4*>(qf + (size_t) r * 2 * HD + d);
                *reinterpret_cast<ushort4*>(o16 + (size_t) r * HD + d) =
                    make_ushort4(gate_out(a.x, g.x), gate_out(a.y, g.y), gate_out(a.z, g.z), gate_out(a.w, g.w));
            } else {
                *reinterpret_cast<float4*>(attn + (size_t) r * HD + d) = a;
            }
        }
    }
    if constexpr (ROT) {
        __syncthreads();   // every slice is written
        // rotate each row back with the same fwht256_regs the q rotation used, then gate it into o16. Element
        // 32 * k + lane of the row sits in slice k / 2 at (k % 2) * 32 + lane.
#pragma unroll
        for (int j = 0; j < NQ; ++j) {
            const int r = warp + NWARP * j;
            if (r >= G) continue;   // rows G..15 were never written
            float reg[8];
#pragma unroll
            for (int k = 0; k < 8; ++k)
                reg[k] = out_slice(k >> 1)[(size_t) r * PD + ((k & 1) << 5) + lane];
            fwht256_regs(reg, lane, 1.0f / 16.0f);
#pragma unroll
            for (int k = 0; k < 8; ++k) {
                const int e = 32 * k + lane;
                o16[(size_t) r * HD + e] = gate_out(reg[k], qf[(size_t) r * 2 * HD + e]);
            }
        }
    }
}

// ---- warp-tile kernel for the 144-byte-row modes (4: Q4_0, 5: NVFP4). Benched and benched out: it is parity-
// complete (qsa_prompt_attn_parity passes every mode, bitwise batch-independent, the gated entry exact) but loses
// to the chunk-serial kernel above (32K/2048, quiet GPU: nvfp4-direct 18.7 vs 13.9 ms per call, q4_0 11.1 vs 10.6),
// so the dispatch stays with the chunk kernel. What the bench established: the four __syncthreads per 32 cells are
// cheap next to what a barrier-free fp4 warp costs - the chunk barriers stall a warp ~104K of ~595K stall cycles
// per launch, but a warp-tile runs 1.77x the instructions (every cell is scored twice, once per dim half, and the
// fp4 decode's byte_perm chains run per 16-cell tile), and its tensor pipe stays at 14.8%. The shape that could
// still win: fewer, longer tiles per warp (the decode amortizes over more cells) without doubling the scoring -
// which needs either the p.v accumulator for all 256 dims in registers (128 floats a lane: no room beside the
// hi/lo fragments and the decode windows under the two-blocks-per-SM register cap) or a cross-warp p hand-off
// (a barrier again). The kernel is kept here uninstantiated as the next round's starting point.
// ----
// The design as benched: each warp owns whole 16-cell tiles (tiles of its parity, even tiles for warps 0 and 2 and
// odd for 1 and 3 - the pairs (0, 1) and (2, 3) rewalk the same tiles for their dim halves): it decodes its tile's
// K row-halves into a private stage, scores, runs the online softmax in registers and does p.v over its 128-dim
// half, so the hot loop has no cross-warp sync and the four partial softmaxes merge once at the end. V is decoded
// into a private stage too (a decoded V stage beside the K stages and the q rows still fits two blocks per SM).
constexpr int TILEW = 16;   // cells per warp tile

template <int KV_MODE>
struct SmemT {
    static constexpr int NG = KV_MODE == 5 ? HD / 16 : HD / QK4_0;
    static constexpr int KROW = HD + 16;      // bytes per staged code row: 16-byte aligned rows, banks spread
    static constexpr int VROW = HD / 2 + 16;  // bytes per staged V half-row (the warp's 128-dim half of a cell)
    struct KStage {
        int8_t k[TILEW][KROW];
        float ks[TILEW][NG];
    };
    struct VStage {
        int8_t v[TILEW][VROW];
        __half vs[TILEW][NG / 2];   // the scales are exact in FP16 (an E4M3 value times one half, or an FP16 d)
    };
    __half qh[16][QS];
    __half ql[16][QS];
    KStage st[NWARP];
    VStage vst[NWARP];
    float qmax[NWARP];
    float mw[NWARP][16];   // the end merge: each warp's per-row max ...
    float lw[NWARP][16];   // ... and sum
    // the merge overlays the K stages: a dim quarter's two warps park their rescaled partials in two slot sets (a
    // dim's cell sum spans the two warps of its half, whose tile streams together cover every cell) and the
    // epilogue sums the slots after one __syncthreads
    static constexpr int MSTRIDE = HD / 4 + 16;
    static_assert(2 * G * MSTRIDE * 4 <= NWARP * (int) sizeof(KStage), "the merge's slots overlay the K stages");
};
// two blocks per SM: (102400 B of smem per SM - two 1024 B block reservations) / 2
static_assert(sizeof(SmemT<4>) <= 49 * 1024 && sizeof(SmemT<5>) <= 49 * 1024,
              "the warp-tile kernel's stages fit two blocks per SM");
static_assert(SmemT<4>::NG == 8 && SmemT<5>::NG == 16, "a scale group per 16 dims (nvfp4) or 32 (q4_0)");
static_assert(HD == 256 && NWARP == 4 && TILEW == 16, "one 128-dim half per warp pair (the pair's tile streams "
              "cover every cell) and the p.v mma's k = 16 covers a tile exactly");
// two blocks per SM: (102400 B of smem per SM - two 1024 B block reservations) / 2
static_assert(sizeof(SmemT<4>) <= 49 * 1024 && sizeof(SmemT<5>) <= 49 * 1024,
              "the warp-tile kernel's stages fit two blocks per SM");

// One 32-value block (row block 4 h + 2 q + J of the row, at half-window byte 36 q + 18 J) of the warp's V half
// decoded into the stage: a uint4 pair of exact x2 int8 codes and the two 16-value groups' scales - what
// nvfp4_row_half writes, byte for byte, a quarter of a row at a time.
template <int Q, int J>
__device__ __forceinline__ void vstage_block5(const uint4 (&w)[5], int8_t* dst, __half sc[2]) {
    constexpr int B = 36 * Q + 18 * J;
    static_assert(B % 2 == 0 && B >= 0 && B + 18 <= 80, "the block sits inside the half's five windows");
    const uint32_t db = (B & 3) == 0 ? nvfp4_win32<B / 4>(w) & 0xffffu : nvfp4_win32<B / 4>(w) >> 16;
    sc[0] = __float2half_rn(kv4_e4m3_value(db & 0xffu) * 0.5f);
    sc[1] = __float2half_rn(kv4_e4m3_value(db >> 8) * 0.5f);
    uint4 lo, hi;
    e2m1x4_bytes(nvfp4_win_code<B + 2>(w), lo.x, hi.x);
    e2m1x4_bytes(nvfp4_win_code<B + 6>(w), lo.y, hi.y);
    e2m1x4_bytes(nvfp4_win_code<B + 10>(w), lo.z, hi.z);
    e2m1x4_bytes(nvfp4_win_code<B + 14>(w), lo.w, hi.w);
    reinterpret_cast<uint4*>(dst)[0] = lo;
    reinterpret_cast<uint4*>(dst)[1] = hi;
}

// The q4_0 form: the block's codes as exact int8 (code - 8) and its fp16 scale, zeros when the cell is invalid (the
// biased unpack would turn a zero window into -8 codes).
template <int Q, int J>
__device__ __forceinline__ void vstage_block4(const uint4 (&w)[5], int8_t* dst, __half sc[2], bool ok) {
    constexpr int B = 36 * Q + 18 * J;
    static_assert(B % 2 == 0 && B >= 0 && B + 18 <= 80, "the block sits inside the half's five windows");
    float d = 0.0f;
    if (ok) {
        const uint32_t db = (B & 3) == 0 ? nvfp4_win32<B / 4>(w) & 0xffffu : nvfp4_win32<B / 4>(w) >> 16;
        d = __half2float(__ushort_as_half((unsigned short) db));
        uint4 lo, hi;
        lo = make_uint4(__vsub4(nvfp4_win_code<B + 2>(w) & 0x0F0F0F0Fu, 0x08080808u),
                        __vsub4(nvfp4_win_code<B + 6>(w) & 0x0F0F0F0Fu, 0x08080808u),
                        __vsub4(nvfp4_win_code<B + 10>(w) & 0x0F0F0F0Fu, 0x08080808u),
                        __vsub4(nvfp4_win_code<B + 14>(w) & 0x0F0F0F0Fu, 0x08080808u));
        hi = make_uint4(__vsub4((nvfp4_win_code<B + 2>(w) >> 4) & 0x0F0F0F0Fu, 0x08080808u),
                        __vsub4((nvfp4_win_code<B + 6>(w) >> 4) & 0x0F0F0F0Fu, 0x08080808u),
                        __vsub4((nvfp4_win_code<B + 10>(w) >> 4) & 0x0F0F0F0Fu, 0x08080808u),
                        __vsub4((nvfp4_win_code<B + 14>(w) >> 4) & 0x0F0F0F0Fu, 0x08080808u));
        reinterpret_cast<uint4*>(dst)[0] = lo;
        reinterpret_cast<uint4*>(dst)[1] = hi;
    } else {
        reinterpret_cast<uint4*>(dst)[0] = make_uint4(0, 0, 0, 0);
        reinterpret_cast<uint4*>(dst)[1] = make_uint4(0, 0, 0, 0);
    }
    sc[0] = d;
}

constexpr int ROWB4 = (HD / QK4_0) * (int) sizeof(block_q4_0);   // the 144-byte row

// This lane's piece of the tile whose cells start at c0: NW uint4s from byte 16 base of the row of cell c0 + c (K
// row-halves over the lane pairs, or the V slab's three windows over the lane halves). Cells past the list or off
// the page table zero-fill, as nvfp4_prefetch does. Returns the row, -1 when invalid.
template <int NW>
__device__ __forceinline__ long long tile4_prefetch(uint4 (&w)[NW], int base16, const QsaAttnPools& p,
                                                    const int32_t* ids, int c0, int n, int c, int kv, int kvh,
                                                    int n_kv_heads, int page_size) {
    long long r = -1;
    if (c0 + c < n) {
        const int cell = __ldg(ids + c0 + c);
        const long long page = (long long) __ldg(p.page_table + cell / page_size);
        r = (page * n_kv_heads + kvh) * page_size + (cell % page_size);
    }
    if (r >= 0) {
        const unsigned char* src = (kv != 0 ? p.v_q4 : p.k_q4) + (size_t) r * ROWB4 + 16 * base16;
#pragma unroll
        for (int k = 0; k < NW; ++k) w[k] = __ldg(reinterpret_cast<const uint4*>(src) + k);
    } else {
#pragma unroll
        for (int k = 0; k < NW; ++k) w[k] = make_uint4(0, 0, 0, 0);
    }
    return r;
}

// GATE: the output gated by sigmoid of q_full's gate half into o16, in place of the fp32 rows in attn (the fp32
// attention itself is never stored).
template <int KV_MODE, bool GATE>
__global__ void __launch_bounds__(THREADS, 2) prompt_attn_tile_kernel(const float* __restrict__ q, QsaAttnPools p,
                                                                      const int32_t* __restrict__ ids,
                                                                      const int32_t* __restrict__ steps,
                                                                      int n_kv_heads, int page_size,
                                                                      float scale_log2, float* __restrict__ attn,
                                                                      int cap, const float* __restrict__ qf,
                                                                      uint16_t* __restrict__ o16) {
    extern __shared__ __align__(16) unsigned char smem_raw[];
    SmemT<KV_MODE>& S = *reinterpret_cast<SmemT<KV_MODE>*>(smem_raw);
    const int qi = blockIdx.x, kvh = blockIdx.y;
    const int n_head = n_kv_heads * G;
    q += (size_t) qi * n_head * HD + (size_t) kvh * G * HD;
    attn += (size_t) qi * n_head * HD + (size_t) kvh * G * HD;
    if constexpr (GATE) {
        o16 += (size_t) qi * n_head * HD + (size_t) kvh * G * HD;
        qf += (size_t) qi * n_head * 2 * HD + (size_t) kvh * G * 2 * HD + HD;   // this KV head's first head's gate half
    }
    ids += (size_t) qi * cap;
    const int n = __ldg(steps + (size_t) qi * kStepCount + kStepWidth);
    const int t = threadIdx.x, lane = t & 31, warp = t >> 5;
    const int gid = lane >> 2, tig = lane & 3;

    // q: 12 heads + 4 zero rows, scaled by a power of two that puts its largest value near 2^14, then split into
    // hi + lo halves - the chunk kernel's prelude unchanged (the scores reuse its exact arithmetic)
    float qm = 0.0f;
    for (int i = t; i < G * HD; i += THREADS) qm = fmaxf(qm, fabsf(q[i]));
#pragma unroll
    for (int o = 16; o > 0; o >>= 1) qm = fmaxf(qm, __shfl_xor_sync(0xffffffffu, qm, o));
    if (lane == 0) S.qmax[warp] = qm;
    __syncthreads();
    qm = fmaxf(fmaxf(S.qmax[0], S.qmax[1]), fmaxf(S.qmax[2], S.qmax[3]));
    int qe = 0;
    if (qm > 0.0f) frexpf(qm, &qe);                 // qm < 2^qe
    const float qup = ldexpf(1.0f, 14 - qe), qdown = ldexpf(scale_log2, qe - 14);
    for (int i = t; i < 16 * HD; i += THREADS) {
        const int h = i / HD, d = i % HD;
        const float x = h < G ? q[(size_t) h * HD + d] * qup : 0.0f;
        const __half hi = __float2half_rn(x);
        S.qh[h][d] = hi;
        S.ql[h][d] = __float2half_rn(x - __half2float(hi));
    }
    __syncthreads();   // the q rows are up; the stages the tiles decode into are this warp's own

    float acc[16][4];   // the warp's half of the dims: 16 dim tiles of 8, rows gid / gid + 8, per lane
#pragma unroll
    for (int j = 0; j < 16; ++j) acc[j][0] = acc[j][1] = acc[j][2] = acc[j][3] = 0.0f;
    float m0 = -INFINITY, m1 = -INFINITY, l0 = 0.0f, l1 = 0.0f;

    const int n_tiles = (n + TILEW - 1) / TILEW;
    // a dim half's two tile streams must together cover every tile, and both halves need all of them: the warps
    // split the list by parity (warps 0, 2 the even tiles, 1, 3 the odd ones), so each pair of a half sees every
    // cell and the pairs' scores run twice (their p.v halves differ, and so do their V decodes)
    const int my_tiles = (warp & 1) < n_tiles ? (n_tiles - (warp & 1) + 1) / 2 : 0;
    uint4 wk[5], wv[5];
    long long rk = -1, rv = -1;
    if (my_tiles > 0) {   // the first tile's K windows; else the registers stay zero (nothing reads them)
        rk = tile4_prefetch<5>(wk, 4 * (lane & 1), p, ids, (warp & 1) * TILEW, n, lane >> 1, 0, kvh, n_kv_heads,
                               page_size);
    } else {
#pragma unroll
        for (int k = 0; k < 5; ++k) wk[k] = make_uint4(0, 0, 0, 0);
#pragma unroll
        for (int k = 0; k < 5; ++k) wv[k] = make_uint4(0, 0, 0, 0);
    }

    constexpr int NG = SmemT<KV_MODE>::NG, KPG = HD / 16 / NG;   // groups, 16-dim MMA steps per group
    constexpr int GPW = NG / 2, JPG = 16 / GPW;                  // scale groups per warp's V half, dim tiles per group
    const int8_t* K = &S.st[warp].k[0][0];
    const float* KSC = &S.st[warp].ks[0][0];
    const int8_t* V = &S.vst[warp].v[0][0];
    const __half* VSC = &S.vst[warp].vs[0][0];

    for (int j = 0; j < my_tiles; ++j) {
        const int tile = (warp & 1) + 2 * j;
        const int c0 = tile * TILEW;
        const int cn = min(TILEW, n - c0);   // valid cells
        // the tile's K row-halves decode into this warp's stage (lane pairs: cell lane >> 1, half lane & 1)
        {
            int8_t* dst = &S.st[warp].k[lane >> 1][0];
            float* sc = &S.st[warp].ks[lane >> 1][0];
            if constexpr (KV_MODE == 5) {
                if ((lane & 1) == 0) {
                    nvfp4_row_half<0>(wk, dst, sc);
                } else {
                    nvfp4_row_half<1>(wk, dst, sc);
                }
            } else {
                const bool ok = rk >= 0;
                if ((lane & 1) == 0) {
                    q4_row_half<0>(wk, dst, sc, ok);
                } else {
                    q4_row_half<1>(wk, dst, sc, ok);
                }
            }
        }
        __syncwarp();
        // this tile's V half windows and the next tile's K windows stream in while the scores run
        rv = tile4_prefetch<5>(wv, 4 * (warp >> 1), p, ids, c0, n, lane >> 1, 1, kvh, n_kv_heads, page_size);
        if (j + 1 < my_tiles) {
            rk = tile4_prefetch<5>(wk, 4 * (lane & 1), p, ids, (tile + 2) * TILEW, n, lane >> 1, 0, kvh, n_kv_heads,
                                   page_size);
        }

        // scores: 16 head rows x the tile's 16 cells, one n-tile of 8 cells per pass, per scale group - the staged
        // K rows read exactly as the chunk kernel reads S.k
        float score[2][4];
#pragma unroll
        for (int nt = 0; nt < TILEW / 8; ++nt) {
            const int cb = nt * 8;
            float sc[4] = {0.f, 0.f, 0.f, 0.f};
#pragma unroll
            for (int g = 0; g < NG; ++g) {
                float tg[4] = {0.f, 0.f, 0.f, 0.f};
#pragma unroll
                for (int kk = 0; kk < KPG; ++kk) {
                    const int k0 = (g * KPG + kk) * 16;
                    uint32_t ah[4], al[4], b[2];
                    ah[0] = *reinterpret_cast<const uint32_t*>(&S.qh[gid][k0 + 2 * tig]);
                    ah[1] = *reinterpret_cast<const uint32_t*>(&S.qh[gid + 8][k0 + 2 * tig]);
                    ah[2] = *reinterpret_cast<const uint32_t*>(&S.qh[gid][k0 + 2 * tig + 8]);
                    ah[3] = *reinterpret_cast<const uint32_t*>(&S.qh[gid + 8][k0 + 2 * tig + 8]);
                    al[0] = *reinterpret_cast<const uint32_t*>(&S.ql[gid][k0 + 2 * tig]);
                    al[1] = *reinterpret_cast<const uint32_t*>(&S.ql[gid + 8][k0 + 2 * tig]);
                    al[2] = *reinterpret_cast<const uint32_t*>(&S.ql[gid][k0 + 2 * tig + 8]);
                    al[3] = *reinterpret_cast<const uint32_t*>(&S.ql[gid + 8][k0 + 2 * tig + 8]);
                    b[0] = i8x2_to_h2(*reinterpret_cast<const uint16_t*>(&K[(size_t)(cb + gid) * SmemT<KV_MODE>::KROW + k0 + 2 * tig]));
                    b[1] = i8x2_to_h2(*reinterpret_cast<const uint16_t*>(&K[(size_t)(cb + gid) * SmemT<KV_MODE>::KROW + k0 + 2 * tig + 8]));
                    mma16816(tg, ah, b);
                    mma16816(tg, al, b);
                }
                const float s0 = KSC[(size_t)(cb + 2 * tig) * NG + g], s1 = KSC[(size_t)(cb + 2 * tig + 1) * NG + g];
                sc[0] = fmaf(tg[0], s0, sc[0]);
                sc[1] = fmaf(tg[1], s1, sc[1]);
                sc[2] = fmaf(tg[2], s0, sc[2]);
                sc[3] = fmaf(tg[3], s1, sc[3]);
            }
            const int c = cb + 2 * tig;
            score[nt][0] = c < cn ? sc[0] * qdown : -INFINITY;
            score[nt][1] = c + 1 < cn ? sc[1] * qdown : -INFINITY;
            score[nt][2] = c < cn ? sc[2] * qdown : -INFINITY;
            score[nt][3] = c + 1 < cn ? sc[3] * qdown : -INFINITY;
        }

        // online softmax over the tile, in registers (rows gid and gid + 8 per lane, as the v3 kernel's)
        float bm0 = -INFINITY, bm1 = -INFINITY;
#pragma unroll
        for (int nt = 0; nt < 2; ++nt) {
            bm0 = fmaxf(bm0, fmaxf(score[nt][0], score[nt][1]));
            bm1 = fmaxf(bm1, fmaxf(score[nt][2], score[nt][3]));
        }
#pragma unroll
        for (int x = 1; x < 4; x <<= 1) {
            bm0 = fmaxf(bm0, __shfl_xor_sync(0xffffffffu, bm0, x));
            bm1 = fmaxf(bm1, __shfl_xor_sync(0xffffffffu, bm1, x));
        }
        const float nm0 = fmaxf(m0, bm0), nm1 = fmaxf(m1, bm1);
        const float al0 = m0 == -INFINITY ? 0.0f : exp2f(m0 - nm0);
        const float al1 = m1 == -INFINITY ? 0.0f : exp2f(m1 - nm1);
        m0 = nm0;
        m1 = nm1;
        float pr[2][4], bl0 = 0.0f, bl1 = 0.0f;
#pragma unroll
        for (int nt = 0; nt < 2; ++nt) {
            pr[nt][0] = exp2f(score[nt][0] - nm0);
            pr[nt][1] = exp2f(score[nt][1] - nm0);
            pr[nt][2] = exp2f(score[nt][2] - nm1);
            pr[nt][3] = exp2f(score[nt][3] - nm1);
            bl0 += pr[nt][0] + pr[nt][1];
            bl1 += pr[nt][2] + pr[nt][3];
        }
        l0 = fmaf(l0, al0, bl0);
        l1 = fmaf(l1, al1, bl1);
        // the tile's rescale rides the p.v update below (acc = acc * al + tmp * vdown, as the chunk kernel's)

        // this warp's V half (dims 128 (warp >> 1) .. + 127 of each cell) decodes into its stage: lane pairs cover
        // a cell (cell lane >> 1), the lane halves the two 64-dim quarters (quarter lane & 1). Half 1's blocks sit
        // 8 bytes deeper into the same five windows (a block starts every 18 bytes from the row's start), so its
        // windows pre-shift by one u32 pair and the decode's byte offsets stay the compile-time half-0 values
        if ((warp >> 1) != 0) {
            uint4 t0 = wv[0], t1 = wv[1], t2 = wv[2], t3 = wv[3];
            wv[0] = make_uint4(t0.z, t0.w, t1.x, t1.y);
            wv[1] = make_uint4(t1.z, t1.w, t2.x, t2.y);
            wv[2] = make_uint4(t2.z, t2.w, t3.x, t3.y);
            wv[3] = make_uint4(t3.z, t3.w, wv[4].x, wv[4].y);
            wv[4] = make_uint4(wv[4].z, wv[4].w, 0, 0);
        }
        {
            int8_t* dst = &S.vst[warp].v[lane >> 1][64 * (lane & 1)];
            const bool ok = rv >= 0;
            if constexpr (KV_MODE == 5) {   // two group scales per block: the quarter's four pack contiguously
                __half* sc = &S.vst[warp].vs[lane >> 1][4 * (lane & 1)];
                if ((lane & 1) == 0) {
                    vstage_block5<0, 0>(wv, dst, sc);
                    vstage_block5<0, 1>(wv, dst + 32, sc + 2);
                } else {
                    vstage_block5<1, 0>(wv, dst, sc);
                    vstage_block5<1, 1>(wv, dst + 32, sc + 2);
                }
            } else {                        // one scale per block: the quarter's two pack contiguously
                __half* sc = &S.vst[warp].vs[lane >> 1][2 * (lane & 1)];
                if ((lane & 1) == 0) {
                    vstage_block4<0, 0>(wv, dst, sc, ok);
                    vstage_block4<0, 1>(wv, dst + 32, sc + 1, ok);
                } else {
                    vstage_block4<1, 0>(wv, dst, sc, ok);
                    vstage_block4<1, 1>(wv, dst + 32, sc + 1, ok);
                }
            }
        }
__syncwarp();
        // p.v: p in FP32 registers (its hi half packed into FP16, lo the remainder), the V codes read out of the
        // stage exactly as the chunk kernel reads S.v; a group's scale folds into p relative to the tile's largest
        // magnitude, times 2^14 (|p'| <= 2^14), the tile's sum weighed into the running one in FP32 with the factor
        // taken back out - the chunk kernel's fold, per tile
        float tmp[JPG < 4 ? 4 : JPG][4];
#pragma unroll
        for (int j2 = 0; j2 < JPG; ++j2) tmp[j2][0] = tmp[j2][1] = tmp[j2][2] = tmp[j2][3] = 0.0f;
#pragma unroll
        for (int gi = 0; gi < GPW; ++gi) {
            float vmax = 0.0f;
#pragma unroll
            for (int c = lane; c < TILEW; c += 32)
                vmax = fmaxf(vmax, fabsf(__half2float(VSC[(size_t) c * (NG / 2) + gi])));
#pragma unroll
            for (int x = 16; x > 0; x >>= 1) vmax = fmaxf(vmax, __shfl_xor_sync(0xffffffffu, vmax, x));
            const float vup = vmax > 0.0f ? 16384.0f / vmax : 0.0f;
            const float vdown = vmax * (1.0f / 16384.0f);
#pragma unroll
            for (int jj = 0; jj < JPG; ++jj) {
                const int j = gi * JPG + jj;
                const int cA = 2 * tig, cB = cA + 8, d = 8 * j + gid;
                const float w0 = __half2float(VSC[(size_t) cA * (NG / 2) + gi]) * vup;
                const float w1 = __half2float(VSC[(size_t)(cA + 1) * (NG / 2) + gi]) * vup;
                const float w2 = __half2float(VSC[(size_t) cB * (NG / 2) + gi]) * vup;
                const float w3 = __half2float(VSC[(size_t)(cB + 1) * (NG / 2) + gi]) * vup;
                const float p00 = pr[0][0] * w0, p01 = pr[0][1] * w1;
                const float p10 = pr[0][2] * w0, p11 = pr[0][3] * w1;
                const float p02 = pr[1][0] * w2, p03 = pr[1][1] * w3;
                const float p12 = pr[1][2] * w2, p13 = pr[1][3] * w3;
                uint32_t ah[4], al[4];
                ah[0] = pack_h2(p00, p01);
                ah[1] = pack_h2(p10, p11);
                ah[2] = pack_h2(p02, p03);
                ah[3] = pack_h2(p12, p13);
                {
                    const __half2* h = reinterpret_cast<const __half2*>(ah);
                    float2 f;
                    f = __half22float2(h[0]); al[0] = pack_h2(p00 - f.x, p01 - f.y);
                    f = __half22float2(h[1]); al[1] = pack_h2(p10 - f.x, p11 - f.y);
                    f = __half22float2(h[2]); al[2] = pack_h2(p02 - f.x, p03 - f.y);
                    f = __half22float2(h[3]); al[3] = pack_h2(p12 - f.x, p13 - f.y);
                }
                uint32_t b[2];
                b[0] = i8x2_to_h2((uint8_t) V[(size_t) cA * SmemT<KV_MODE>::VROW + d] |
                                  ((uint32_t) (uint8_t) V[(size_t)(cA + 1) * SmemT<KV_MODE>::VROW + d] << 8));
                b[1] = i8x2_to_h2((uint8_t) V[(size_t) cB * SmemT<KV_MODE>::VROW + d] |
                                  ((uint32_t) (uint8_t) V[(size_t)(cB + 1) * SmemT<KV_MODE>::VROW + d] << 8));
                mma16816(tmp[jj], ah, b);
                mma16816(tmp[jj], al, b);
            }
            const int j0 = gi * JPG;
#pragma unroll
            for (int jj = 0; jj < JPG; ++jj) {
                acc[j0 + jj][0] = fmaf(acc[j0 + jj][0], al0, tmp[jj][0] * vdown);
                acc[j0 + jj][1] = fmaf(acc[j0 + jj][1], al0, tmp[jj][1] * vdown);
                acc[j0 + jj][2] = fmaf(acc[j0 + jj][2], al1, tmp[jj][2] * vdown);
                acc[j0 + jj][3] = fmaf(acc[j0 + jj][3], al1, tmp[jj][3] * vdown);
            }
#pragma unroll
            for (int j2 = 0; j2 < JPG; ++j2) tmp[j2][0] = tmp[j2][1] = tmp[j2][2] = tmp[j2][3] = 0.0f;
        }
    }

    // merge the four partial softmaxes: the rows' sums first fold the quads (each lane held its four cells'), then
    // row max and sum go through smem and every warp rescales its own slab of the rows (a dim belongs to one warp,
    // so the merge writes without cross-warp sums) and the epilogue stores
#pragma unroll
    for (int x = 1; x < 4; x <<= 1) {
        l0 += __shfl_xor_sync(0xffffffffu, l0, x);
        l1 += __shfl_xor_sync(0xffffffffu, l1, x);
    }
    if (tig == 0) {
        S.mw[warp][gid] = m0;
        S.mw[warp][gid + 8] = m1;
        S.lw[warp][gid] = l0;
        S.lw[warp][gid + 8] = l1;
    }
    __syncthreads();
    float M0 = -INFINITY, M1 = -INFINITY, L0 = 0.0f, L1 = 0.0f;
#pragma unroll
    for (int w = 0; w < NWARP; ++w) {
        M0 = fmaxf(M0, S.mw[w][gid]);
        M1 = fmaxf(M1, S.mw[w][gid + 8]);
    }
#pragma unroll
    for (int w = 0; w < NWARP; ++w) {
        L0 += S.mw[w][gid] == -INFINITY ? 0.0f : S.lw[w][gid] * exp2f(S.mw[w][gid] - M0);
        L1 += S.mw[w][gid + 8] == -INFINITY ? 0.0f : S.lw[w][gid + 8] * exp2f(S.mw[w][gid + 8] - M1);
    }
    const float f0 = m0 == -INFINITY ? 0.0f : exp2f(m0 - M0);
    const float f1 = m1 == -INFINITY ? 0.0f : exp2f(m1 - M1);
    float* mrg = reinterpret_cast<float*>(&S.st[0]);
    constexpr int MS = SmemT<KV_MODE>::MSTRIDE;
    // per dim quarter: the two warps of the quarter's half park their rescaled partials in two slot sets, then the
    // epilogue sums the slots (the half's two tile streams together cover every cell) and normalizes by the row's
    // total; warp pairs (0, 1) and (2, 3) hold the first and second dim halves
    for (int q = 0; q < 4; ++q) {
        if ((warp >> 1) == (q >> 1)) {
            float* slot = mrg + (size_t)((warp & 1) * G) * MS;
#pragma unroll
            for (int j = 0; j < 8; ++j) {
                const int d = 8 * j + 2 * tig;   // quarter-local dim of acc tile 8 (q & 1) + j
                *reinterpret_cast<float2*>(slot + (size_t) gid * MS + d) =
                    make_float2(acc[8 * (q & 1) + j][0] * f0, acc[8 * (q & 1) + j][1] * f0);
                if (gid + 8 < G)
                    *reinterpret_cast<float2*>(slot + (size_t)(gid + 8) * MS + d) =
                        make_float2(acc[8 * (q & 1) + j][2] * f1, acc[8 * (q & 1) + j][3] * f1);
            }
        }
        __syncthreads();
        for (int i = t; i < G * 64 / 4; i += THREADS) {
            const int r = i / 16, dl = (i % 16) * 4;
            float Mr = -INFINITY;
#pragma unroll
            for (int w = 0; w < 2; ++w) Mr = fmaxf(Mr, S.mw[w][r]);   // warps 2, 3 rewalk warps 0, 1's tiles
            float L = 0.0f;
#pragma unroll
            for (int w = 0; w < 2; ++w)
                L += S.mw[w][r] == -INFINITY ? 0.0f : S.lw[w][r] * exp2f(S.mw[w][r] - Mr);
            const float inv = L > 0.0f ? 1.0f / L : 0.0f;
            const float4 a0 = *reinterpret_cast<const float4*>(mrg + (size_t) r * MS + dl);
            const float4 a1 = *reinterpret_cast<const float4*>(mrg + (size_t)(G + r) * MS + dl);
            const float4 a = make_float4((a0.x + a1.x) * inv, (a0.y + a1.y) * inv, (a0.z + a1.z) * inv,
                                         (a0.w + a1.w) * inv);
            const int d = 64 * q + dl;
            if constexpr (GATE) {
                const float4 g = *reinterpret_cast<const float4*>(qf + (size_t) r * 2 * HD + d);
                const auto gate = [](float x, float y) {
                    return __half_as_ushort(__float2half_rn(x * (1.0f / (1.0f + expf(-y)))));
                };
                *reinterpret_cast<ushort4*>(o16 + (size_t) r * HD + d) =
                    make_ushort4(gate(a.x, g.x), gate(a.y, g.y), gate(a.z, g.z), gate(a.w, g.w));
            } else {
                *reinterpret_cast<float4*>(attn + (size_t) r * HD + d) = a;
            }
        }
        __syncthreads();   // the slots are dead (the next quarter reuses them)
    }
}

template <int KIND, bool GATE>
bool launch_warp(const float* q, const QsaAttnPools& pools, const int32_t* ids, const int32_t* steps, int64_t cap,
               const QsaShapes& s, float* attn, int64_t n_q, cudaStream_t st, const float* qf, uint16_t* o16) {
    if ((reinterpret_cast<uintptr_t>(q) & 15) != 0) return false;   // the kernel reads q in float4s: the caller falls back
    static std::atomic<bool> attr[64];   // the shared-memory opt-in is per device (a layer split runs this on several)
    int dev = 0;
    cudaGetDevice(&dev);
    const int bytes = (int) sizeof(Smem3<KIND>);
    if (dev < 0 || dev >= 64) return false;
    if (!attr[dev].load(std::memory_order_acquire)) {
        if (cudaFuncSetAttribute(prompt_attn_warp_kernel<KIND, GATE>, cudaFuncAttributeMaxDynamicSharedMemorySize, bytes) !=
            cudaSuccess) {
            cudaGetLastError();
            return false;
        }
        attr[dev].store(true, std::memory_order_release);
    }
    const float scale_log2 = 1.4426950408889634f / sqrtf((float) HD);
    for (int64_t q0 = 0; q0 < n_q; q0 += 65535) {
        const int64_t nb = n_q - q0 < 65535 ? n_q - q0 : 65535;
        prompt_attn_warp_kernel<KIND, GATE><<<dim3((unsigned) nb, (unsigned) s.n_head_kv), THREADS, bytes, st>>>(
            q + q0 * s.n_head * HD, pools, ids + q0 * cap, steps + q0 * kStepCount, (int) s.n_head_kv,
            (int) s.page_size, scale_log2, GATE ? nullptr : attn + q0 * s.n_head * HD, (int) cap,
            GATE ? qf + q0 * s.n_head * 2 * HD : nullptr, GATE ? o16 + q0 * s.n_head * HD : nullptr);
    }
    const cudaError_t e = cudaGetLastError();
    if (e != cudaSuccess) {
        basalt::log::error("basalt", "qsa_prompt_attn_batch: %s", cudaGetErrorString(e));
        std::exit(1);
    }
    return true;
}

template <int KV_MODE, bool GATE = false>
bool launch_tile(const float* q, const QsaAttnPools& pools, const int32_t* ids, const int32_t* steps, int64_t cap,
                 const QsaShapes& s, float* attn, int64_t n_q, cudaStream_t st, const float* q_full = nullptr,
                 uint16_t* o16 = nullptr) {
    static std::atomic<bool> attr[64];   // per device, as above
    int dev = 0;
    cudaGetDevice(&dev);
    const int bytes = (int) sizeof(SmemT<KV_MODE>);
    if (dev < 0 || dev >= 64) return false;
    if (!attr[dev].load(std::memory_order_acquire)) {
        if (cudaFuncSetAttribute(prompt_attn_tile_kernel<KV_MODE, GATE>, cudaFuncAttributeMaxDynamicSharedMemorySize,
                                 bytes) != cudaSuccess) {
            cudaGetLastError();
            return false;
        }
        attr[dev].store(true, std::memory_order_release);
    }
    const float scale_log2 = 1.4426950408889634f / sqrtf((float) HD);
    for (int64_t q0 = 0; q0 < n_q; q0 += 65535) {
        const int64_t nb = n_q - q0 < 65535 ? n_q - q0 : 65535;
        prompt_attn_tile_kernel<KV_MODE, GATE><<<dim3((unsigned) nb, (unsigned) s.n_head_kv), THREADS, bytes, st>>>(
            q + q0 * s.n_head * HD, pools, ids + q0 * cap, steps + q0 * kStepCount, (int) s.n_head_kv,
            (int) s.page_size, scale_log2, GATE ? nullptr : attn + q0 * s.n_head * HD, (int) cap,
            GATE ? q_full + q0 * s.n_head * 2 * HD : nullptr, GATE ? o16 + q0 * s.n_head * HD : nullptr);
    }
    const cudaError_t e = cudaGetLastError();
    if (e != cudaSuccess) {
        basalt::log::error("basalt", "qsa_prompt_attn_batch: %s", cudaGetErrorString(e));
        std::exit(1);
    }
    return true;
}

template <int KV_MODE, bool GATE = false>
bool launch(const float* q, const QsaAttnPools& pools, const int32_t* ids, const int32_t* steps, int64_t cap,
            const QsaShapes& s, float* attn, int64_t n_q, cudaStream_t st, const float* q_full = nullptr,
            uint16_t* o16 = nullptr) {
    static std::atomic<bool> attr[64];   // per device, as above
    int dev = 0;
    cudaGetDevice(&dev);
    const int bytes = (int) sizeof(Smem<KV_MODE>) + (KV_MODE == 5 ? 2 * CH * 36 * (THREADS / 32) : 0);
    if (dev < 0 || dev >= 64) return false;
    if (!attr[dev].load(std::memory_order_acquire)) {
        if (cudaFuncSetAttribute(prompt_attn_kernel<KV_MODE, GATE>, cudaFuncAttributeMaxDynamicSharedMemorySize, bytes) !=
            cudaSuccess) {
            cudaGetLastError();
            return false;
        }
        attr[dev].store(true, std::memory_order_release);
    }
    const float scale_log2 = 1.4426950408889634f / sqrtf((float) HD);
    for (int64_t q0 = 0; q0 < n_q; q0 += 65535) {
        const int64_t nb = n_q - q0 < 65535 ? n_q - q0 : 65535;
        prompt_attn_kernel<KV_MODE, GATE><<<dim3((unsigned) nb, (unsigned) s.n_head_kv), THREADS, bytes, st>>>(
            q + q0 * s.n_head * HD, pools, ids + q0 * cap, steps + q0 * kStepCount, (int) s.n_head_kv,
            (int) s.page_size, scale_log2, attn != nullptr ? attn + q0 * s.n_head * HD : nullptr, (int) cap,
            q_full != nullptr ? q_full + q0 * s.n_head * 2 * HD : nullptr,
            o16 != nullptr ? o16 + q0 * s.n_head * HD : nullptr);
    }
    const cudaError_t e = cudaGetLastError();
    if (e != cudaSuccess) {
        basalt::log::error("basalt", "qsa_prompt_attn_batch: %s", cudaGetErrorString(e));
        std::exit(1);
    }
    return true;
}


}  // namespace

bool qsa_prompt_attn_batch(const float* q, const QsaAttnPools& pools, const int32_t* ids, const int32_t* steps,
                           int64_t cap, const QsaShapes& s, float* attn, int64_t n_q, void* stream) {
    if (n_q <= 0) return true;
    if (s.head_dim != HD || s.n_head != (int64_t) G * s.n_head_kv || cap <= 0 || !ids || !steps || !pools.page_table)
        return false;
    cudaStream_t st = (cudaStream_t) stream;
    if (pools.k_q80 != nullptr) {   // K8V5: Q8_0 K blocks + Q5_1 V blocks
        if (pools.v_q51 == nullptr) return false;
        return launch<7>(q, pools, ids, steps, cap, s, attn, n_q, st);
    }
    if (pools.k_q4 != nullptr) {   // Q4_0 K and V: mode 4; NVFP4: the pools' rotation domain routes - a rotated
                                   // pool the v3 warp kernel (the caller hands it rotated q), an unrotated
                                   // `nvfp4-direct` pool mode 5. The warp-tile kernel below is parity-complete
                                   // but slower (32K/2048: 18.7 vs 13.9 ms nvfp4-direct, 11.1 vs 10.6 ms q4_0:
                                   // the barriers cost less than the doubled scoring and the per-tile fp4 decode
                                   // it takes to go barrier-free); the chunk kernel keeps the dispatch
        if (pools.v_q4 == nullptr) return false;
        if (!pools.kv_fp4) return launch<4>(q, pools, ids, steps, cap, s, attn, n_q, st);
        if (pools.kv_rot) return launch_warp<KV3_NVFP4, false>(q, pools, ids, steps, cap, s, attn, n_q, st, nullptr, nullptr);
        return launch<5>(q, pools, ids, steps, cap, s, attn, n_q, st);
    }
    if (pools.k_q != nullptr && pools.v_q4 != nullptr) {   // hybrid K8V4: int8 K + dequantized-q4 V
        if (!pools.k_scale) return false;
        return launch<3>(q, pools, ids, steps, cap, s, attn, n_q, st);
    }
    if (pools.k_q != nullptr) {
        if (!pools.v_q || !pools.k_scale || !pools.v_scale) return false;
        return launch_warp<KV3_INT8, false>(q, pools, ids, steps, cap, s, attn, n_q, st, nullptr, nullptr);
    }
    if (!pools.k_pool || !pools.v_pool) return false;
    return launch_warp<KV3_FP16, false>(q, pools, ids, steps, cap, s, attn, n_q, st, nullptr, nullptr);
}

bool qsa_prompt_attn_gated(const float* q, const QsaAttnPools& pools, const int32_t* ids, const int32_t* steps,
                           int64_t cap, const QsaShapes& s, const float* q_full, uint16_t* out16, int64_t n_q,
                           void* stream) {
    if (n_q <= 0) return true;
    if (s.head_dim != HD || s.n_head != (int64_t) G * s.n_head_kv || cap <= 0 || !ids || !steps || !pools.page_table)
        return false;
    cudaStream_t st = (cudaStream_t) stream;
    if (pools.k_q80) return false;   // K8V5: no gated kernel for it
    if (pools.k_q4) {   // Q4_0: the caller rotates q and un-rotates the output, so the gate stays outside; NVFP4
                        // takes a gated kernel: a rotated pool the warp kernel (it rotates q in its prologue and
                        // the output in its epilogue), an unrotated `nvfp4-direct` pool prompt_attn_kernel<5, true>
                        // - the gate applies to the output as it is, so the pool's domain must route
        if (pools.v_q4 == nullptr || !pools.kv_fp4) return false;
        if (pools.kv_rot) return launch_warp<KV3_NVFP4, true>(q, pools, ids, steps, cap, s, nullptr, n_q, st, q_full, out16);
        return launch<5, true>(q, pools, ids, steps, cap, s, nullptr, n_q, st, q_full, out16);
    }
    if (pools.v_q4) return false;   // hybrid K8V4: no gated kernel for it
    if (pools.k_q != nullptr) {
        if (!pools.v_q || !pools.k_scale || !pools.v_scale) return false;
        return launch_warp<KV3_INT8, true>(q, pools, ids, steps, cap, s, nullptr, n_q, st, q_full, out16);
    }
    if (!pools.k_pool || !pools.v_pool) return false;
    return launch_warp<KV3_FP16, true>(q, pools, ids, steps, cap, s, nullptr, n_q, st, q_full, out16);
}

}  // namespace Q4_NS
