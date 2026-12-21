// tests/models/museglimmer/glue_parity.cu - Muse Glimmer's glue kernels (add_norm, add_norm_pack, ffn_end with and without
// the control vector) and the decode attention's merge against plain references (a thread per value walking the row in a
// loop, thread 0 walking the chunks): the same bits, at window widths and at a prompt chunk's rows. The vector's
// projection is also checked against a double-precision CPU one. --bench times ffn_end without a vector, with it
// switched off and with it projecting.
#include "basalt/kernels/bf16_bits.hpp"
#include "basalt/kernels/window_gemm.hpp"
#include "basalt/models/museglimmer/kernels.hpp"

#include <cuda_fp16.h>
#include <cuda_runtime.h>

#include <algorithm>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstring>
#include <random>
#include <vector>

namespace mg = basalt::models::museglimmer;

namespace {

constexpr int kRef = 256, kRefEnd = 1024;

template <int T>
__device__ float ref_block_sum(float v) {
    __shared__ float part[T / 32];
    __shared__ float total;
#pragma unroll
    for (int o = 16; o; o >>= 1) v += __shfl_xor_sync(0xffffffffu, v, o);
    if ((threadIdx.x & 31) == 0) part[threadIdx.x >> 5] = v;
    __syncthreads();
    if (threadIdx.x == 0) {
        float s = 0.f;
        for (int i = 0; i < T / 32; ++i) s += part[i];
        total = s;
    }
    __syncthreads();
    const float r = total;
    __syncthreads();
    return r;
}
template <int T>
__device__ float ref_inv_rms(const float* x, int width, float eps) {
    float ss = 0.f;
    for (int i = threadIdx.x; i < width; i += T) ss += x[i] * x[i];
    return 1.0f / sqrtf(ref_block_sum<T>(ss) / (float) width + eps);
}
__global__ void ref_add_norm(float* x, const float* y, const float* w, float eps, int width) {
    const int r = blockIdx.x;
    const float* yr = y + (size_t) r * width;
    const float inv = ref_inv_rms<kRef>(yr, width, eps);
    for (int i = threadIdx.x; i < width; i += kRef) x[(size_t) r * width + i] += yr[i] * inv * w[i];
}
__global__ void ref_ffn_end(mg::FfnEnd f, int width) {
    extern __shared__ float b[];
    const int r = blockIdx.x;
    const float* mlp = f.mlp + (size_t) r * width;
    const float ip = ref_inv_rms<kRefEnd>(mlp, width, f.eps_post);
    float* x = f.x + (size_t) r * width;
    for (int i = threadIdx.x; i < width; i += kRefEnd) b[i] = x[i] + mlp[i] * ip * f.n_post[i];
    if (f.cv_dir != nullptr && *f.cv_on != 0) {
        if (f.cv_project) {
            float dot = 0.f;
            for (int i = threadIdx.x; i < width; i += kRefEnd) dot = fmaf(b[i], f.cv_dir[i], dot);
            const float c = ref_block_sum<kRefEnd>(dot) * f.cv_s;
            for (int i = threadIdx.x; i < width; i += kRefEnd) b[i] = fmaf(-c, f.cv_dir[i], b[i]);
        } else {
            for (int i = threadIdx.x; i < width; i += kRefEnd) b[i] = b[i] + f.cv_dir[i];
        }
    }
    float ss = 0.f;
    for (int i = threadIdx.x; i < width; i += kRefEnd) {
        const float v = b[i];
        x[i] = v;
        ss += v * v;
    }
    if (!f.next_w) return;
    const float in = 1.0f / sqrtf(ref_block_sum<kRefEnd>(ss) / (float) width + f.eps);
    for (int i = threadIdx.x; i < width; i += kRefEnd) {
        const float v = b[i] * in * f.next_w[i];
        if (f.act) static_cast<uint16_t*>(f.act)[(size_t) r * width + i] = basalt::kernels::bf16_from_f32(v);
        if (f.xn) f.xn[(size_t) r * width + i] = v;
    }
}
// the merge as thread 0 walking the chunks (kMaxChunks 64, chunk_len as attn_split.cuh)
constexpr int kChunks = 64;
__global__ void ref_merge(const float* scratch, const int32_t* pos, const float* gate, int64_t ld_gate, int n_head, int window,
                          uint16_t* act) {
    __shared__ float wt[kChunks];
    __shared__ float inv_l;
    constexpr int hd = mg::kHeadDim;
    const int r = blockIdx.x / n_head, head = blockIdx.x % n_head;
    const int p = pos[r];
    const int64_t lo = window > 0 && p - window + 1 > 0 ? p - window + 1 : 0, n = p - lo + 1;
    int64_t len = (n + kChunks - 1) / kChunks;
    len = len < 16 ? 16 : (len + 31) / 32 * 32;
    const int chunks = (int) ((n + len - 1) / len);
    // a chunk's output at [row][head][chunk][hd], its (max, sum) after every row's ([row][head][chunk][2])
    const int rows = (int) gridDim.x / n_head;
    const float* part = scratch + ((size_t) r * n_head + head) * kChunks * hd;
    const float* ml = scratch + (size_t) rows * n_head * kChunks * hd + ((size_t) r * n_head + head) * kChunks * 2;
    if (threadIdx.x == 0) {
        float M = -INFINITY;
        for (int c = 0; c < chunks; ++c) M = fmaxf(M, ml[2 * c]);
        float L = 0.f;
        for (int c = 0; c < chunks; ++c) {
            wt[c] = expf(ml[2 * c] - M);
            L += ml[2 * c + 1] * wt[c];
        }
        inv_l = 1.0f / L;
    }
    __syncthreads();
    for (int d = threadIdx.x; d < hd; d += blockDim.x) {
        float A = 0.f;
        for (int c = 0; c < chunks; ++c) A += part[(size_t) c * hd + d] * wt[c];
        const float gt = gate[(size_t) r * ld_gate + (size_t) head * hd + d];
        act[((size_t) r * n_head + head) * hd + d] = basalt::kernels::bf16_from_f32(A * inv_l * (1.0f / (1.0f + expf(-gt))));
    }
}

int fails = 0;
void ok(const char* what, int rows, const void* a, const void* b, size_t bytes) {
    std::vector<uint8_t> x(bytes), y(bytes);
    cudaMemcpy(x.data(), a, bytes, cudaMemcpyDeviceToHost);
    cudaMemcpy(y.data(), b, bytes, cudaMemcpyDeviceToHost);
    if (std::memcmp(x.data(), y.data(), bytes) != 0) {
        size_t i = 0;
        while (x[i] == y[i]) ++i;
        std::printf("FAIL %s rows %d: byte %zu differs\n", what, rows, i);
        ++fails;
    }
}
template <class T>
T* up(const std::vector<T>& h) {
    T* d = nullptr;
    cudaMalloc(&d, h.size() * sizeof(T));
    cudaMemcpy(d, h.data(), h.size() * sizeof(T), cudaMemcpyHostToDevice);
    return d;
}
template <class T>
T* zeros(size_t n) {
    T* d = nullptr;
    cudaMalloc(&d, n * sizeof(T));
    cudaMemset(d, 0, n * sizeof(T));
    return d;
}
std::vector<float> rnd(size_t n, std::mt19937& g, float sd, float mean = 0.f) {
    std::normal_distribution<float> nd(mean, sd);
    std::vector<float> v(n);
    for (float& f : v) f = nd(g);
    return v;
}

void glue(int rows, std::mt19937& g) {
    constexpr int E = 6656;
    const size_t n = (size_t) rows * E;
    const std::vector<float> x0 = rnd(n, g, 3.f), y = rnd(n, g, 0.7f), mlp = rnd(n, g, 5.f), w = rnd(E, g, 0.3f, 1.f),
                             w2 = rnd(E, g, 0.2f, 1.f), w3 = rnd(E, g, 0.2f, 0.9f);
    float *dy = up(y), *dm = up(mlp), *dw = up(w), *dw2 = up(w2), *dw3 = up(w3);
    float *xa = up(x0), *xb = up(x0);
    // add_norm
    ref_add_norm<<<rows, kRef>>>(xa, dy, dw, 1e-8f, E);
    mg::add_norm(xb, dy, dw, 1e-8f, rows, E, nullptr);
    ok("add_norm", rows, xa, xb, n * 4);
    // add_norm_pack = add_norm, then norm_pack
    uint16_t *aa = zeros<uint16_t>(n), *ab = zeros<uint16_t>(n);
    cudaMemcpy(xa, x0.data(), n * 4, cudaMemcpyHostToDevice);
    cudaMemcpy(xb, x0.data(), n * 4, cudaMemcpyHostToDevice);
    ref_add_norm<<<rows, kRef>>>(xa, dy, dw, 1e-8f, E);
    basalt::kernels::wgemm::norm_pack(xa, dw2, 1e-5f, E, rows, aa, nullptr, nullptr);
    mg::add_norm_pack(xb, dy, dw, 1e-8f, dw2, 1e-5f, ab, rows, E, nullptr);
    ok("add_norm_pack x", rows, xa, xb, n * 4);
    ok("add_norm_pack act", rows, aa, ab, n * 2);
    // ffn_end: bf16 rows out, fp32 rows out, no next norm
    float *na = zeros<float>(n), *nb = zeros<float>(n);
    for (int mode = 0; mode < 3; ++mode) {
        cudaMemcpy(xa, x0.data(), n * 4, cudaMemcpyHostToDevice);
        cudaMemcpy(xb, x0.data(), n * 4, cudaMemcpyHostToDevice);
        mg::FfnEnd fa, fb;
        fa.x = xa, fb.x = xb;
        fa.mlp = fb.mlp = dm;
        fa.n_post = fb.n_post = dw;
        fa.eps_post = fb.eps_post = 1e-8f;
        fa.eps = fb.eps = 1e-5f;
        if (mode < 2) fa.next_w = fb.next_w = dw3;
        if (mode == 0) fa.act = aa, fb.act = ab;
        if (mode == 1) fa.xn = na, fb.xn = nb;
        ref_ffn_end<<<rows, kRefEnd, E * 4>>>(fa, E);
        mg::ffn_end(fb, rows, E, nullptr);
        ok("ffn_end x", rows, xa, xb, n * 4);
        if (mode == 0) ok("ffn_end act", rows, aa, ab, n * 2);
        if (mode == 1) ok("ffn_end xn", rows, na, nb, n * 4);
    }
    // ffn_end with the control vector: project, the same switched off (the plain bits), add
    std::vector<float> u = rnd(E, g, 1.f);
    double un = 0.0;
    for (float f : u) un += (double) f * f;
    for (float& f : u) f = (float) (f / std::sqrt(un));
    const float s = 0.83f;
    std::vector<float> plain(n), steered(n);
    float* du = up(u);
    int* don = zeros<int>(1);
    for (int cv = 0; cv < 3; ++cv) {
        const int on = cv == 1 ? 0 : 1;
        cudaMemcpy(don, &on, 4, cudaMemcpyHostToDevice);
        cudaMemcpy(xa, x0.data(), n * 4, cudaMemcpyHostToDevice);
        cudaMemcpy(xb, x0.data(), n * 4, cudaMemcpyHostToDevice);
        mg::FfnEnd fa, fb;
        fa.x = xa, fb.x = xb;
        fa.mlp = fb.mlp = dm;
        fa.n_post = fb.n_post = dw;
        fa.eps_post = fb.eps_post = 1e-8f;
        fa.eps = fb.eps = 1e-5f;
        fa.next_w = fb.next_w = dw3;
        fa.act = aa, fb.act = ab;
        fa.cv_dir = fb.cv_dir = du;
        fa.cv_on = fb.cv_on = don;
        fa.cv_s = fb.cv_s = s;
        fa.cv_project = fb.cv_project = cv != 2;
        ref_ffn_end<<<rows, kRefEnd, E * 4>>>(fa, E);
        mg::ffn_end(fb, rows, E, nullptr);
        const char* name = cv == 0 ? "ffn_end project" : cv == 1 ? "ffn_end project off" : "ffn_end add";
        ok(name, rows, xa, xb, n * 4);
        ok(name, rows, aa, ab, n * 2);
        if (cv == 0) cudaMemcpy(steered.data(), xb, n * 4, cudaMemcpyDeviceToHost);
        if (cv == 1) {   // switched off: the bits of ffn_end without a vector (mode 0 above left them in xa's run)
            cudaMemcpy(plain.data(), xb, n * 4, cudaMemcpyDeviceToHost);
            cudaMemcpy(xa, x0.data(), n * 4, cudaMemcpyHostToDevice);
            fa.cv_dir = nullptr;
            ref_ffn_end<<<rows, kRefEnd, E * 4>>>(fa, E);
            ok("ffn_end project off = no vector", rows, xa, xb, n * 4);
        }
    }
    // the CPU's projection of the plain rows: x - s (x . u) u, in double
    for (int r = 0; r < rows; ++r) {
        const float* p = plain.data() + (size_t) r * E;
        double dot = 0.0, worst = 0.0, scale = 0.0;
        for (int i = 0; i < E; ++i) dot += (double) p[i] * u[i];
        for (int i = 0; i < E; ++i) {
            const double want = (double) p[i] - s * dot * u[i];
            worst = std::fmax(worst, std::fabs(want - (double) steered[(size_t) r * E + i]));
            scale = std::fmax(scale, std::fabs(want));
        }
        if (worst > 1e-5 * scale + 1e-6) {
            std::printf("FAIL ffn_end project vs CPU rows %d row %d: %.3g off (row max %.3g)\n", rows, r, worst, scale);
            ++fails;
        }
    }
    cudaFree(du);
    cudaFree(don);
    for (void* p : {(void*) dy, (void*) dm, (void*) dw, (void*) dw2, (void*) dw3, (void*) xa, (void*) xb, (void*) aa, (void*) ab,
                    (void*) na, (void*) nb})
        cudaFree(p);
}

// attn_decode on random queries and an fp16 cache, its merge against ref_merge over the chunks' scratch
void merge(int rows, int window, int pos0, mg::KvType kt, std::mt19937& g) {
    constexpr int H = 32, KV = 2, hd = mg::kHeadDim, cap = 8192;
    mg::LayerShape sh;
    sh.n_head = H, sh.n_kv = KV, sh.rot = window > 0 ? 64 : 0, sh.window = window;
    const std::vector<float> q = rnd((size_t) rows * H * hd, g, 1.f), gate = rnd((size_t) rows * H * hd, g, 2.f);
    // fp16 values, or int8 cells (codes, then a scale per 64 channels) side by side
    const int64_t cb = mg::kv_cell_bytes(kt, KV, hd);
    std::vector<uint8_t> kv((size_t) cap * cb);
    std::normal_distribution<float> nd(0.f, 1.f);
    std::uniform_int_distribution<int> code(-127, 127);
    for (int64_t c = 0; c < cap; ++c) {
        uint8_t* cell = kv.data() + c * cb;
        if (kt == mg::KvType::F16) {
            for (int i = 0; i < KV * hd; ++i) reinterpret_cast<__half*>(cell)[i] = __float2half(nd(g));
            continue;
        }
        for (int i = 0; i < KV * hd; ++i) cell[i] = (uint8_t) (int8_t) code(g);
        for (int i = 0; i < KV * (hd / mg::kKvGroup); ++i)
            reinterpret_cast<__half*>(cell + KV * hd)[i] = __float2half(0.005f + 0.01f * (float) (i + c % 7));
    }
    std::vector<int32_t> pos(rows);
    for (int r = 0; r < rows; ++r) pos[r] = pos0 + r;
    float *dq = up(q), *dg = up(gate);
    uint8_t *dk = up(kv), *dv = up(kv);
    int32_t* dp = up(pos);
    float* scr = zeros<float>(mg::attn_scratch_floats(rows, H, hd));
    uint16_t *aa = zeros<uint16_t>((size_t) rows * H * hd), *ab = zeros<uint16_t>((size_t) rows * H * hd);
    mg::Attn a;
    a.q = dq, a.pos = dp, a.gate = dg, a.ld_gate = H * hd, a.sh = sh, a.kv_type = kt;
    a.kv.c[0].k = dk, a.kv.c[0].v = dv, a.kv.c[0].cap = cap;
    if (kt != mg::KvType::F16) a.kv.c[0].cs = a.kv.c[0].vcs = cb;
    a.max_keys = window > 0 ? window : cap;
    a.scratch = scr, a.act = ab;
    mg::attn_decode(a, rows, nullptr);
    ref_merge<<<rows * H, 128>>>(scr, dp, dg, H * hd, H, window, aa);
    char what[64];
    std::snprintf(what, sizeof what, "merge kv %d window %d pos %d", (int) kt, window, pos0);
    ok(what, rows, aa, ab, (size_t) rows * H * hd * 2);
    // each row alone (a block of one row) against the call's (rows sharing a block's tiles)
    for (int r = 0; r < rows; ++r) {
        mg::Attn one = a;
        one.q = dq + (size_t) r * H * hd, one.pos = dp + r, one.gate = dg + (size_t) r * H * hd;
        one.act = aa + (size_t) r * H * hd;
        mg::attn_decode(one, 1, nullptr);
    }
    std::snprintf(what, sizeof what, "rows alone kv %d window %d pos %d", (int) kt, window, pos0);
    ok(what, rows, aa, ab, (size_t) rows * H * hd * 2);
    if (window > 0 && pos0 >= window - 1) {
        // Shift one turn of the ring and store the new keys in reverse order. A tree path through
        // those cells must see exactly the original keys, including tiles shared with the prefix.
        std::vector<int32_t> path((size_t) rows * mg::kTreeSlots);
        for (int r = 0; r < rows; ++r) {
            pos[r] += cap;
            int32_t* t = path.data() + r * mg::kTreeSlots;
            t[0] = pos0 + cap;
            for (int j = 0; j <= r; ++j) t[1 + j] = t[0] + rows - 1 - j;
        }
        for (int j = 0; j < rows / 2; ++j) {
            uint8_t* first = kv.data() + ((pos0 + j) % cap) * cb;
            uint8_t* last = kv.data() + ((pos0 + rows - 1 - j) % cap) * cb;
            std::swap_ranges(first, first + cb, last);
        }
        cudaMemcpy(dk, kv.data(), kv.size(), cudaMemcpyHostToDevice);
        cudaMemcpy(dv, kv.data(), kv.size(), cudaMemcpyHostToDevice);
        cudaMemcpy(dp, pos.data(), pos.size() * sizeof(int32_t), cudaMemcpyHostToDevice);
        int32_t* tree = up(path);
        a.tree = tree, a.act = aa;
        cudaMemset(aa, 0xff, (size_t) rows * H * hd * 2);
        mg::attn_decode(a, rows, nullptr);
        std::snprintf(what, sizeof what, "wrapped path kv %d pos %d", (int) kt, pos0);
        ok(what, rows, aa, ab, (size_t) rows * H * hd * 2);
        cudaFree(tree);
    }
    for (void* p : {(void*) dq, (void*) dg, (void*) dk, (void*) dv, (void*) dp, (void*) scr, (void*) aa, (void*) ab}) cudaFree(p);
}

// ffn_end at decode and prompt widths: us per call and GB/s over the rows it reads and writes
void bench() {
    constexpr int E = 6656, kIters = 500;
    std::mt19937 g(11);
    std::printf("\n=== ffn_end microbenchmark (E %d, bf16 act out) ===\n", E);
    std::printf("%6s  %-12s %9s %8s\n", "rows", "vector", "us/call", "GB/s");
    for (int rows : {1, 16, 512, 2048}) {
        const size_t n = (size_t) rows * E;
        float *x = up(rnd(n, g, 3.f)), *m = up(rnd(n, g, 5.f)), *w = up(rnd(E, g, 0.3f, 1.f)), *w3 = up(rnd(E, g, 0.2f, 0.9f));
        float* d = up(rnd(E, g, 0.01f));
        uint16_t* act = zeros<uint16_t>(n);
        int* on = zeros<int>(1);
        cudaEvent_t a, b;
        cudaEventCreate(&a);
        cudaEventCreate(&b);
        for (int v = 0; v < 3; ++v) {
            const int one = v == 2 ? 1 : 0;
            cudaMemcpy(on, &one, 4, cudaMemcpyHostToDevice);
            mg::FfnEnd f;
            f.x = x, f.mlp = m, f.n_post = w, f.eps_post = 1e-8f, f.eps = 1e-5f, f.next_w = w3, f.act = act;
            if (v > 0) f.cv_dir = d, f.cv_on = on, f.cv_s = 0.5f, f.cv_project = true;
            for (int i = 0; i < 20; ++i) mg::ffn_end(f, rows, E, nullptr);
            cudaEventRecord(a);
            for (int i = 0; i < kIters; ++i) mg::ffn_end(f, rows, E, nullptr);
            cudaEventRecord(b);
            cudaEventSynchronize(b);
            float ms = 0.f;
            cudaEventElapsedTime(&ms, a, b);
            const double us = 1e3 * ms / kIters;
            const double bytes = (double) n * (4 + 4 + 4 + 2) + (double) E * 4 * (v > 0 ? 3 : 2);
            std::printf("%6d  %-12s %9.2f %8.1f\n", rows, v == 0 ? "none" : v == 1 ? "project off" : "project on", us,
                        bytes / (us * 1e3));
        }
        cudaEventDestroy(a);
        cudaEventDestroy(b);
        for (void* p : {(void*) x, (void*) m, (void*) w, (void*) w3, (void*) d, (void*) act, (void*) on}) cudaFree(p);
    }
}

}  // namespace

int main(int argc, char** argv) {
    int n = 0;
    if (cudaGetDeviceCount(&n) != cudaSuccess || n == 0) {
        std::printf("no GPU: skipped\n");
        return 77;
    }
    std::mt19937 g(7);
    for (int rows : {1, 2, 3, 5, 8, 16, 64, 2048}) glue(rows, g);
    for (int rows : {1, 3, 4, 6, 16})
        for (int window : {2048, 0})
            for (int pos0 : {0, 40, 700, 2047, 5000})
                for (mg::KvType kt : {mg::KvType::F16, mg::KvType::I8}) merge(rows, window, pos0, kt, g);
    merge(16, 2048, 8184, mg::KvType::I8, g);   // the path straddles the end of the ring
    if (cudaDeviceSynchronize() != cudaSuccess) {
        std::printf("FAIL: %s\n", cudaGetErrorString(cudaGetLastError()));
        return 1;
    }
    std::printf(fails ? "museglimmer glue parity: %d FAILED\n" : "museglimmer glue parity: ok\n", fails);
    if (!fails && argc > 1 && std::strcmp(argv[1], "--bench") == 0) bench();
    return fails ? 1 : 0;
}
