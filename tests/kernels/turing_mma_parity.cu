// The sm_75 stand-ins used by the peer build, checked against the sm_80+ instructions and a CPU reference.
//
// q80_vhead.cu computes the int8 dot with mma.m16n8k32, which needs sm_80. Below that it runs four mma.m8n8k16
// instead. Fragment layouts (lane l: g = l/4, t = l%4):
//   A m16n8k32: a0 = row g, k 4t..4t+3; a1 = row g+8, k 4t..4t+3; a2 = row g, k 16+4t..; a3 = row g+8, k 16+4t..
//   B m16n8k32: b0 = column g, k 4t..4t+3; b1 = column g, k 16+4t..16+4t+3
//   C: d0 = row g column 2t, d1 = row g column 2t+1, d2 = row g+8 column 2t, d3 = row g+8 column 2t+1
// The m8n8k16 instruction holds the same per-lane A fragment (row g, k 4t..4t+3), the same B fragment for its 16-k
// half (column g, k 4t..4t+3) and the same C layout (row g, columns 2t and 2t+1). So the wide B registers feed the
// narrow instruction directly: b0 with the k 0..15 halves (a0, a1), b1 with the k 16..31 halves (a2, a3).
//
// The test builds one random A and B per case, packs the fragments for both instructions, runs the wide instruction
// on an sm_80+ card and the narrow fallback on a Turing card, and requires both results to equal the CPU dot product
// bit-exact. Then it checks the sm_80+ __reduce_add_sync and the sm_75 __shfl_xor_sync sum against CPU sums, and the
// q80p screen kernel's threshold computation (which reads each lane's own histogram bin back after the reduction)
// against the CPU suffix scan on both cards. Skipped (77) unless one card below sm_80 and one at sm_80 or above exist.

#include <cuda_fp16.h>
#include <cuda_runtime.h>

#include <cstdint>
#include <cstdio>
#include <vector>

namespace {

constexpr int kLanes = 32;
constexpr int kCases = 48;
constexpr int kHistRows = 32;   // VHIST / 32 in q80_vhead.cu

struct Frag {
    uint32_t a[4];   // m16n8k32 / four m8n8k16 A registers
    uint32_t b[2];   // m16n8k32 B registers; b[0] = k 0..15, b[1] = k 16..31
};

struct Out { int d[4]; };

__device__ __forceinline__ void mma_wide(int (&d)[4], const Frag& f) {
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 800
    asm volatile("mma.sync.aligned.m16n8k32.row.col.s32.s8.s8.s32 {%0,%1,%2,%3}, {%4,%5,%6,%7}, {%8,%9}, {%10,%10,%10,%10};"
                 : "=r"(d[0]), "=r"(d[1]), "=r"(d[2]), "=r"(d[3])
                 : "r"(f.a[0]), "r"(f.a[1]), "r"(f.a[2]), "r"(f.a[3]), "r"(f.b[0]), "r"(f.b[1]), "r"(0));
#endif
}

// The four mma.m8n8k16 of q80_vhead.cu's sm_75 fallback, in the same order and pairing.
__device__ __forceinline__ void mma_narrow(int (&d)[4], const Frag& f) {
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ < 800
    asm volatile("mma.sync.aligned.m8n8k16.row.col.s32.s8.s8.s32 {%0,%1}, {%2}, {%3}, {%4,%4};"
                 : "=r"(d[0]), "=r"(d[1]) : "r"(f.a[0]), "r"(f.b[0]), "r"(0));
    asm volatile("mma.sync.aligned.m8n8k16.row.col.s32.s8.s8.s32 {%0,%1}, {%2}, {%3}, {%0,%1};"
                 : "+r"(d[0]), "+r"(d[1]) : "r"(f.a[2]), "r"(f.b[1]));
    asm volatile("mma.sync.aligned.m8n8k16.row.col.s32.s8.s8.s32 {%0,%1}, {%2}, {%3}, {%4,%4};"
                 : "=r"(d[2]), "=r"(d[3]) : "r"(f.a[1]), "r"(f.b[0]), "r"(0));
    asm volatile("mma.sync.aligned.m8n8k16.row.col.s32.s8.s8.s32 {%0,%1}, {%2}, {%3}, {%0,%1};"
                 : "+r"(d[2]), "+r"(d[3]) : "r"(f.a[3]), "r"(f.b[1]));
#endif
}

__global__ void run_wide(const Frag* in, Out* out) {
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 800
    int d[4] = {0, 0, 0, 0};
    mma_wide(d, in[threadIdx.x]);
    Out o{{d[0], d[1], d[2], d[3]}};
    out[threadIdx.x] = o;
#endif
}

__global__ void run_narrow(const Frag* in, Out* out) {
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ < 800
    int d[4] = {0, 0, 0, 0};
    mma_narrow(d, in[threadIdx.x]);
    Out o{{d[0], d[1], d[2], d[3]}};
    out[threadIdx.x] = o;
#endif
}

// The warp sum of every histogram row, on each card's own instruction: __reduce_add_sync (sm_80+) or the butterfly.
// f16 m16n8k16 (sm_80+) vs 2 x m16n8k8 (sm_75), the fallback in exl3_rows.cuh: small half values so every sum is
// exact in f32 whichever grouping the hardware uses.
struct F16Frag { uint32_t a[4], b[2]; };
struct F16Out { float d[4]; };

__device__ __forceinline__ void mma_f16_wide(float (&d)[4], const F16Frag& f) {
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 800
    asm volatile("mma.sync.aligned.m16n8k16.row.col.f32.f16.f16.f32 {%0,%1,%2,%3}, {%4,%5,%6,%7}, {%8,%9}, {%0,%1,%2,%3};"
                 : "+f"(d[0]), "+f"(d[1]), "+f"(d[2]), "+f"(d[3])
                 : "r"(f.a[0]), "r"(f.a[1]), "r"(f.a[2]), "r"(f.a[3]), "r"(f.b[0]), "r"(f.b[1]));
#endif
}

__device__ __forceinline__ void mma_f16_narrow(float (&d)[4], const F16Frag& f) {
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ < 800
    asm volatile("mma.sync.aligned.m16n8k8.row.col.f32.f16.f16.f32 {%0,%1,%2,%3}, {%4,%5}, {%6}, {%0,%1,%2,%3};"
                 : "+f"(d[0]), "+f"(d[1]), "+f"(d[2]), "+f"(d[3])
                 : "r"(f.a[0]), "r"(f.a[1]), "r"(f.b[0]));
    asm volatile("mma.sync.aligned.m16n8k8.row.col.f32.f16.f16.f32 {%0,%1,%2,%3}, {%4,%5}, {%6}, {%0,%1,%2,%3};"
                 : "+f"(d[0]), "+f"(d[1]), "+f"(d[2]), "+f"(d[3])
                 : "r"(f.a[2]), "r"(f.a[3]), "r"(f.b[1]));
#endif
}

__global__ void run_f16_wide(const F16Frag* in, F16Out* out) {
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 800
    float d[4] = {0, 0, 0, 0};
    mma_f16_wide(d, in[threadIdx.x]);
    F16Out o{{d[0], d[1], d[2], d[3]}};
    out[threadIdx.x] = o;
#endif
}

__global__ void run_f16_narrow(const F16Frag* in, F16Out* out) {
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ < 800
    float d[4] = {0, 0, 0, 0};
    mma_f16_narrow(d, in[threadIdx.x]);
    F16Out o{{d[0], d[1], d[2], d[3]}};
    out[threadIdx.x] = o;
#endif
}

__global__ void reduce_case(const unsigned* in, unsigned* out) {
    const int lane = threadIdx.x;
    for (int i = 0; i < kHistRows; ++i) {
        const unsigned v = in[i * 32 + lane];
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ < 800
        unsigned s = v;
        for (int m = 16; m; m >>= 1) s += __shfl_xor_sync(0xffffffffu, s, m, 32);
        out[i * 32 + lane] = s;
#else
        out[i * 32 + lane] = __reduce_add_sync(0xffffffffu, v);
#endif
    }
}

// q80p_screen_kernel's last-block threshold computation: per-lane v[i] is kept (the suffix scan below reads it back
// as row_v) while the warp total goes to tot[i].
__global__ void screen_case(const unsigned* hist, unsigned want, int* bin_out) {
    const int lane = threadIdx.x;
    unsigned v[kHistRows], tot[kHistRows];
    for (int i = 0; i < kHistRows; ++i) v[i] = hist[i * 32 + lane];
    for (int i = 0; i < kHistRows; ++i) {
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ < 800
        unsigned s = v[i];
        for (int m = 16; m; m >>= 1) s += __shfl_xor_sync(0xffffffffu, s, m, 32);
        tot[i] = s;
#else
        tot[i] = __reduce_add_sync(0xffffffffu, v[i]);
#endif
    }
    unsigned run = 0, row_v = 0;
    int rw = -1;
    for (int i = kHistRows - 1; i >= 0; --i)
        if (rw < 0) {
            if (run + tot[i] >= want) { rw = i; row_v = v[i]; }
            else run += tot[i];
        }
    int bin = -1;
    if (rw >= 0) {
        unsigned suf = row_v;
        for (int o = 1; o < 32; o <<= 1) {
            const unsigned u = __shfl_down_sync(0xffffffffu, suf, o);
            if (lane + o < 32) suf += u;
        }
        const unsigned m = __ballot_sync(0xffffffffu, run + suf >= want);
        bin = rw * 32 + 31 - __clz((int) m);
    }
    if (lane == 0) *bin_out = bin;
}

bool check_cuda(cudaError_t e, const char* what) {
    if (e == cudaSuccess) return true;
    std::fprintf(stderr, "%s: %s\n", what, cudaGetErrorString(e));
    return false;
}

uint32_t rnd(uint32_t& s) { s = s * 1664525u + 1013904223u; return s; }

uint32_t pack4(int8_t a, int8_t b, int8_t c, int8_t d) {
    return (uint32_t) (uint8_t) a | (uint32_t) (uint8_t) b << 8 | (uint32_t) (uint8_t) c << 16 | (uint32_t) (uint8_t) d << 24;
}

void pack(const int8_t A[16][32], const int8_t B[32][8], std::vector<Frag>& f) {
    for (int l = 0; l < kLanes; ++l) {
        const int g = l / 4, t = l % 4;
        auto row4 = [&](int row, int k0) { return pack4(A[row][k0], A[row][k0 + 1], A[row][k0 + 2], A[row][k0 + 3]); };
        auto col4 = [&](int col, int k0) { return pack4(B[k0][col], B[k0 + 1][col], B[k0 + 2][col], B[k0 + 3][col]); };
        f[l].a[0] = row4(g, 4 * t);
        f[l].a[1] = row4(g + 8, 4 * t);
        f[l].a[2] = row4(g, 16 + 4 * t);
        f[l].a[3] = row4(g + 8, 16 + 4 * t);
        f[l].b[0] = col4(g, 4 * t);
        f[l].b[1] = col4(g, 16 + 4 * t);
    }
}

void dot(const int8_t A[16][32], const int8_t B[32][8], int (&d)[kLanes][4]) {
    for (int l = 0; l < kLanes; ++l) {
        const int g = l / 4, t = l % 4;
        for (int r = 0; r < 2; ++r)
            for (int c = 0; c < 2; ++c) {
                int acc = 0;
                for (int k = 0; k < 32; ++k) acc += (int) A[g + 8 * r][k] * (int) B[k][2 * t + c];
                d[l][2 * r + c] = acc;
            }
    }
}

bool mma_on(int dev, void (*kn)(const Frag*, Out*), const std::vector<Frag>& in, std::vector<Out>& out) {
    if (!check_cuda(cudaSetDevice(dev), "set device")) return false;
    Frag* d_in = nullptr;
    Out* d_out = nullptr;
    if (!check_cuda(cudaMalloc(&d_in, in.size() * sizeof(Frag)), "malloc in")) return false;
    if (!check_cuda(cudaMalloc(&d_out, out.size() * sizeof(Out)), "malloc out")) return false;
    bool ok = check_cuda(cudaMemcpy(d_in, in.data(), in.size() * sizeof(Frag), cudaMemcpyHostToDevice), "copy in");
    if (ok) {
        kn<<<1, kLanes>>>(d_in, d_out);
        ok = check_cuda(cudaDeviceSynchronize(), "mma kernel");
    }
    if (ok) ok = check_cuda(cudaMemcpy(out.data(), d_out, out.size() * sizeof(Out), cudaMemcpyDeviceToHost), "copy out");
    cudaFree(d_in);
    cudaFree(d_out);
    return ok;
}

uint32_t pack_half2(float a, float b) {
    const __half x = __float2half(a), y = __float2half(b);
    const __half2 z = __halves2half2(x, y);
    return *(const uint32_t*) &z;
}

bool mma_f16_on(int dev, void (*kn)(const F16Frag*, F16Out*), const std::vector<F16Frag>& in, std::vector<F16Out>& out) {
    if (!check_cuda(cudaSetDevice(dev), "set device")) return false;
    F16Frag* d_in = nullptr;
    F16Out* d_out = nullptr;
    if (!check_cuda(cudaMalloc(&d_in, in.size() * sizeof(F16Frag)), "malloc in")) return false;
    if (!check_cuda(cudaMalloc(&d_out, out.size() * sizeof(F16Out)), "malloc out")) return false;
    bool ok = check_cuda(cudaMemcpy(d_in, in.data(), in.size() * sizeof(F16Frag), cudaMemcpyHostToDevice), "copy in");
    if (ok) {
        kn<<<1, kLanes>>>(d_in, d_out);
        ok = check_cuda(cudaDeviceSynchronize(), "f16 mma kernel");
    }
    if (ok) ok = check_cuda(cudaMemcpy(out.data(), d_out, out.size() * sizeof(F16Out), cudaMemcpyDeviceToHost), "copy out");
    cudaFree(d_in);
    cudaFree(d_out);
    return ok;
}

bool reduce_on(int dev, const std::vector<unsigned>& in, std::vector<unsigned>& out) {
    if (!check_cuda(cudaSetDevice(dev), "set device")) return false;
    unsigned *d_in = nullptr, *d_out = nullptr;
    if (!check_cuda(cudaMalloc(&d_in, in.size() * sizeof(unsigned)), "malloc in")) return false;
    if (!check_cuda(cudaMalloc(&d_out, out.size() * sizeof(unsigned)), "malloc out")) return false;
    bool ok = check_cuda(cudaMemcpy(d_in, in.data(), in.size() * sizeof(unsigned), cudaMemcpyHostToDevice), "copy in");
    if (ok) {
        reduce_case<<<1, kLanes>>>(d_in, d_out);
        ok = check_cuda(cudaDeviceSynchronize(), "reduce kernel");
    }
    if (ok) ok = check_cuda(cudaMemcpy(out.data(), d_out, out.size() * sizeof(unsigned), cudaMemcpyDeviceToHost), "copy out");
    cudaFree(d_in);
    cudaFree(d_out);
    return ok;
}

bool screen_on(int dev, const std::vector<unsigned>& hist, unsigned want, int& bin) {
    if (!check_cuda(cudaSetDevice(dev), "set device")) return false;
    unsigned* d_hist = nullptr;
    int* d_bin = nullptr;
    if (!check_cuda(cudaMalloc(&d_hist, hist.size() * sizeof(unsigned)), "malloc hist")) return false;
    if (!check_cuda(cudaMalloc(&d_bin, sizeof(int)), "malloc bin")) return false;
    bool ok = check_cuda(cudaMemcpy(d_hist, hist.data(), hist.size() * sizeof(unsigned), cudaMemcpyHostToDevice), "copy hist");
    if (ok) {
        screen_case<<<1, kLanes>>>(d_hist, want, d_bin);
        ok = check_cuda(cudaDeviceSynchronize(), "screen kernel");
    }
    if (ok) ok = check_cuda(cudaMemcpy(&bin, d_bin, sizeof(int), cudaMemcpyDeviceToHost), "copy bin");
    cudaFree(d_hist);
    cudaFree(d_bin);
    return ok;
}

int screen_cpu(const std::vector<unsigned>& hist, unsigned want) {
    int rw = -1;
    unsigned run = 0;
    for (int i = kHistRows - 1; i >= 0 && rw < 0; --i) {
        unsigned tot = 0;
        for (int l = 0; l < 32; ++l) tot += hist[i * 32 + l];
        if (run + tot >= want) rw = i;
        else run += tot;
    }
    if (rw < 0) return -1;
    for (int l = 31; l >= 0; --l) {
        unsigned suf = 0;
        for (int k = l; k < 32; ++k) suf += hist[rw * 32 + k];
        if (run + suf >= want) return rw * 32 + l;
    }
    return -1;
}

}  // namespace

int main() {
    int ndev = 0;
    if (!check_cuda(cudaGetDeviceCount(&ndev), "device count") || ndev < 1) return 77;
    int dev_lo = -1, dev_hi = -1;
    for (int i = 0; i < ndev; ++i) {
        cudaDeviceProp p{};
        if (!check_cuda(cudaGetDeviceProperties(&p, i), "device props")) return 1;
        const int cc = p.major * 10 + p.minor;
        if (cc < 80 && dev_lo < 0) dev_lo = i;
        if (cc >= 80 && dev_hi < 0) dev_hi = i;
    }
    if (dev_lo < 0 || dev_hi < 0) {
        std::fputs("need one card below sm_80 and one at sm_80 or above (skipped)\n", stderr);
        return 77;
    }

    uint32_t rng = 1;
    int mismatches = 0;

    // mma.s8: the wide instruction and the four narrow fallbacks against the CPU dot product.
    for (int c = 0; c < kCases; ++c) {
        int8_t A[16][32], B[32][8];
        const bool all_lo = c == 0, all_hi = c == 1;
        for (int r = 0; r < 16; ++r)
            for (int k = 0; k < 32; ++k) A[r][k] = all_lo ? (int8_t) -128 : all_hi ? (int8_t) 127 : (int8_t) (rnd(rng) >> 24);
        for (int k = 0; k < 32; ++k)
            for (int col = 0; col < 8; ++col)
                B[k][col] = all_lo ? (int8_t) -128 : all_hi ? (int8_t) 127 : (int8_t) (rnd(rng) >> 24);

        std::vector<Frag> f(kLanes);
        pack(A, B, f);
        std::vector<Out> got_wide(kLanes), got_narrow(kLanes);
        if (!mma_on(dev_hi, run_wide, f, got_wide) || !mma_on(dev_lo, run_narrow, f, got_narrow)) return 1;
        int want[kLanes][4];
        dot(A, B, want);
        for (int l = 0; l < kLanes; ++l)
            for (int r = 0; r < 4; ++r)
                if (got_wide[l].d[r] != want[l][r] || got_narrow[l].d[r] != want[l][r]) {
                    if (mismatches < 6)
                        std::fprintf(stderr, "mma case %d lane %d reg %d: wide %d narrow %d dot %d\n",
                                     c, l, r, got_wide[l].d[r], got_narrow[l].d[r], want[l][r]);
                    ++mismatches;
                }
    }

    // f16 m16n8k16 vs 2 x m16n8k8: fragments from the PTX layouts (the same packing exl3_rows.cuh uses).
    for (int c = 0; c < 8; ++c) {
        float A[16][16], B[16][8];
        for (int r = 0; r < 16; ++r)
            for (int k = 0; k < 16; ++k) A[r][k] = (float) ((int) (rnd(rng) % 9u) - 4);
        for (int k = 0; k < 16; ++k)
            for (int col = 0; col < 8; ++col) B[k][col] = (float) ((int) (rnd(rng) % 9u) - 4);
        std::vector<F16Frag> f(kLanes);
        for (int l = 0; l < kLanes; ++l) {
            const int g = l / 4, t = l % 4;
            f[l].a[0] = pack_half2(A[g][2 * t], A[g][2 * t + 1]);
            f[l].a[1] = pack_half2(A[g + 8][2 * t], A[g + 8][2 * t + 1]);
            f[l].a[2] = pack_half2(A[g][8 + 2 * t], A[g][8 + 2 * t + 1]);
            f[l].a[3] = pack_half2(A[g + 8][8 + 2 * t], A[g + 8][8 + 2 * t + 1]);
            f[l].b[0] = pack_half2(B[2 * t][g], B[2 * t + 1][g]);
            f[l].b[1] = pack_half2(B[8 + 2 * t][g], B[8 + 2 * t + 1][g]);
        }
        std::vector<F16Out> got_w(kLanes), got_n(kLanes);
        if (!mma_f16_on(dev_hi, run_f16_wide, f, got_w) || !mma_f16_on(dev_lo, run_f16_narrow, f, got_n)) return 1;
        for (int l = 0; l < kLanes; ++l) {
            const int g = l / 4, t = l % 4;
            for (int rr = 0; rr < 2; ++rr)
                for (int cc = 0; cc < 2; ++cc) {
                    float want = 0.0f;
                    for (int k = 0; k < 16; ++k) want += A[g + 8 * rr][k] * B[k][2 * t + cc];
                    const int q = 2 * rr + cc;
                    if (got_w[l].d[q] != want || got_n[l].d[q] != want) {
                        if (mismatches < 6)
                            std::fprintf(stderr, "f16 case %d lane %d reg %d: wide %.1f narrow %.1f want %.1f\n", c, l,
                                         q, got_w[l].d[q], got_n[l].d[q], want);
                        ++mismatches;
                    }
                }
        }
    }

    // The warp sum instruction/fallback against the CPU sums, every lane of every row.
    for (int c = 0; c < 8; ++c) {
        std::vector<unsigned> in(kHistRows * 32), lo(kHistRows * 32), hi(kHistRows * 32);
        for (unsigned& x : in) x = rnd(rng) % 10001u;
        if (!reduce_on(dev_lo, in, lo) || !reduce_on(dev_hi, in, hi)) return 1;
        for (int i = 0; i < kHistRows; ++i) {
            unsigned sum = 0;
            for (int l = 0; l < 32; ++l) sum += in[i * 32 + l];
            for (int l = 0; l < 32; ++l)
                if (lo[i * 32 + l] != sum || hi[i * 32 + l] != sum) {
                    if (mismatches < 6)
                        std::fprintf(stderr, "reduce case %d row %d lane %d: sm75 %u sm80 %u cpu %u\n", c, i, l,
                                     lo[i * 32 + l], hi[i * 32 + l], sum);
                    ++mismatches;
                }
        }
    }

    // The screen threshold (warp sum + suffix scan using v again) against the CPU scan on both cards.
    for (int c = 0; c < 16; ++c) {
        std::vector<unsigned> hist(kHistRows * 32);
        unsigned total = 0;
        for (unsigned& b : hist) {
            b = (c == 15 && (&b - hist.data()) % 32 >= 8) ? 0u : rnd(rng) % 21u;
            total += b;
        }
        unsigned want = total == 0 ? 1u : 1u + rnd(rng) % (total + 1u);   // includes want > total (bin -1)
        if (c == 14) want = total + 1u;
        int bin_lo = -2, bin_hi = -2;
        if (!screen_on(dev_lo, hist, want, bin_lo) || !screen_on(dev_hi, hist, want, bin_hi)) return 1;
        const int bin_cpu = screen_cpu(hist, want);
        if (bin_lo != bin_cpu || bin_hi != bin_cpu) {
            if (mismatches < 6)
                std::fprintf(stderr, "screen case %d want %u: sm75 %d sm80 %d cpu %d\n", c, want, bin_lo, bin_hi,
                             bin_cpu);
            ++mismatches;
        }
    }

    if (mismatches) {
        std::fprintf(stderr, "%d mismatches\n", mismatches);
        return 1;
    }
    std::printf("turing_mma_parity: ok (sm_75 device %d, sm_80+ device %d)\n", dev_lo, dev_hi);
    return 0;
}
