// tests/models/museglimmer/glue_parity.cu - Muse Glimmer's glue kernels (add_norm, add_norm_pack, ffn_end) and the decode
// attention's merge against plain references (a thread per value walking the row in a loop, thread 0 walking the chunks):
// the same bits, at window widths and at a prompt chunk's rows.
#include "basalt/kernels/bf16_bits.hpp"
#include "basalt/kernels/window_gemm.hpp"
#include "basalt/models/museglimmer/kernels.hpp"

#include <cuda_fp16.h>
#include <cuda_runtime.h>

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
    float ss = 0.f;
    for (int i = threadIdx.x; i < width; i += kRefEnd) {
        const float v = x[i] + mlp[i] * ip * f.n_post[i];
        x[i] = v;
        b[i] = v;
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
    for (void* p : {(void*) dy, (void*) dm, (void*) dw, (void*) dw2, (void*) dw3, (void*) xa, (void*) xb, (void*) aa, (void*) ab,
                    (void*) na, (void*) nb})
        cudaFree(p);
}

// Compare the two input orders on the same rows, with the same prepared queries and cache cells.
void prep_rope_order(int rows, int window, mg::KvType kv, std::mt19937& g) {
    constexpr int H = 32, KV = 2, hd = mg::kHeadDim, cap = 32, pos0 = 101;
    const auto q = rnd((size_t) rows * H * hd, g, 1.f), k = rnd((size_t) rows * KV * hd, g, 1.f);
    const auto v = rnd((size_t) rows * KV * hd, g, 1.f);
    const auto interleave = [](const std::vector<float>& in) {
        auto out = in;
        for (size_t h = 0; h < in.size(); h += hd)
            for (size_t i = 0; i < hd / 2; ++i) {
                out[h + 2 * i] = in[h + i];
                out[h + 2 * i + 1] = in[h + i + hd / 2];
            }
        return out;
    };
    std::vector<float> lo(mg::rope_lo_floats(hd)), hi(mg::rope_hi_floats(hd, pos0 + rows));
    mg::rope_tables(hd, hd / 2, 500000., pos0 + rows, lo.data(), hi.data());
    std::vector<int32_t> pos(rows);
    for (int r = 0; r < rows; ++r) pos[r] = pos0 + r;
    float *dq = up(q), *dk = up(k), *dv = up(v), *dqi = up(interleave(q)), *dki = up(interleave(k));
    float *dl = up(lo), *dh = up(hi), *qa = zeros<float>(q.size()), *qb = zeros<float>(q.size());
    int32_t* dp = up(pos);
    const size_t cell = (size_t) mg::kv_cell_bytes(kv, KV, hd);
    uint8_t *ka = zeros<uint8_t>(cap * cell), *kb = zeros<uint8_t>(cap * cell),
            *va = zeros<uint8_t>(cap * cell), *vb = zeros<uint8_t>(cap * cell);
    mg::Prep a;
    a.q = dq, a.k = dk, a.v = dv, a.q_out = qa, a.pos = dp;
    a.ldq = H * hd, a.ldk = a.ldv = KV * hd;
    a.q_scale = 3.87f, a.eps = 1e-5f, a.kv_type = kv;
    a.sh.n_head = H, a.sh.n_kv = KV, a.sh.rot = window > 0 ? hd / 2 : 0, a.sh.window = window;
    a.rope = {dl, dh};
    a.kv.c[0].k = ka, a.kv.c[0].v = va, a.kv.c[0].cap = cap;
    mg::Prep b = a;
    b.q = dqi, b.k = dki, b.q_out = qb, b.sh.qk_interleaved = true;
    b.kv.c[0].k = kb, b.kv.c[0].v = vb;
    mg::attn_prep(a, rows, nullptr);
    mg::attn_prep(b, rows, nullptr);
    ok("interleaved Q", rows, qa, qb, q.size() * sizeof(float));
    ok("interleaved K", rows, ka, kb, cap * cell);
    ok("interleaved V", rows, va, vb, cap * cell);
    for (void* p : {(void*) dq, (void*) dk, (void*) dv, (void*) dqi, (void*) dki, (void*) dl, (void*) dh,
                    (void*) qa, (void*) qb, (void*) dp, (void*) ka, (void*) kb, (void*) va, (void*) vb})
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
    for (void* p : {(void*) dq, (void*) dg, (void*) dk, (void*) dv, (void*) dp, (void*) scr, (void*) aa, (void*) ab}) cudaFree(p);
}

}  // namespace

int main() {
    int n = 0;
    if (cudaGetDeviceCount(&n) != cudaSuccess || n == 0) {
        std::printf("no GPU: skipped\n");
        return 77;
    }
    std::mt19937 g(7);
    for (int rows : {1, 2, 3, 5, 8, 16, 64, 2048}) glue(rows, g);
    for (int rows : {1, 16}) {
        prep_rope_order(rows, 2048, mg::KvType::F16, g);
        prep_rope_order(rows, 0, mg::KvType::N4, g);
    }
    for (int rows : {1, 3, 4, 6, 16})
        for (int window : {2048, 0})
            for (int pos0 : {0, 40, 700, 2047, 5000})
                for (mg::KvType kt : {mg::KvType::F16, mg::KvType::I8}) merge(rows, window, pos0, kt, g);
    if (cudaDeviceSynchronize() != cudaSuccess) {
        std::printf("FAIL: %s\n", cudaGetErrorString(cudaGetLastError()));
        return 1;
    }
    std::printf(fails ? "museglimmer glue parity: %d FAILED\n" : "museglimmer glue parity: ok\n", fails);
    return fails ? 1 : 0;
}
