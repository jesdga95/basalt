// tests/kernels/gqa_fold_parity.cpp - gqa_fold_attn (basalt/kernels/gqa_attn.hpp): a prompt's rows in one kernel that never
// writes the splits' partials, at the window kernel's geometry (24 x 128 query heads, 8 KV heads) over full caches of
// 8K and 16K cells, random fp16 K and V with some large-magnitude keys.
//
// Checks: the prompt kernel's output bitwise equal to the folding decode path run row by row (one call per row) and as
// one window (the same call with the decode path forced); and close to gqa_window_attn_segs (max abs and relative error,
// the relative one to the largest output) and to plain
// attention in double.  --bench: us per call and GB/s of cells read, the prompt kernel beside the window kernel.  Exit 77 without a GPU.
#include "basalt/kernels/f16_bits.hpp"
#include "basalt/kernels/gqa_attn.hpp"

#include <cuda_runtime.h>

#include <algorithm>
#include <chrono>
#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <random>
#include <vector>

namespace {

constexpr int NH = 24, NKV = 8, HD = 128;

void ck(cudaError_t e, const char* what) {
    if (e != cudaSuccess) {
        std::fprintf(stderr, "%s: %s\n", what, cudaGetErrorString(e));
        std::exit(1);
    }
}

template <class T> T* dev(size_t n) {
    void* p = nullptr;
    ck(cudaMalloc(&p, n * sizeof(T)), "cudaMalloc");
    return (T*) p;
}

template <class T> void up(T* d, const std::vector<T>& h) { ck(cudaMemcpy(d, h.data(), h.size() * sizeof(T), cudaMemcpyHostToDevice), "upload"); }

template <class T> std::vector<T> down(const T* d, size_t n) {
    std::vector<T> h(n);
    ck(cudaMemcpy(h.data(), d, n * sizeof(T), cudaMemcpyDeviceToHost), "download");
    return h;
}

/// One query head's attention over cells [0, n) of its KV head, in double.
std::vector<double> reference(const float* q, const std::vector<uint16_t>& k, const std::vector<uint16_t>& v, int kvh, int64_t n) {
    std::vector<double> s((size_t) n), o(HD, 0.0);
    double top = -1e300, sum = 0.0;
    for (int64_t c = 0; c < n; ++c) {
        double x = 0.0;
        for (int d = 0; d < HD; ++d) x += (double) q[d] * basalt::kernels::f32_from_f16(k[((size_t) c * NKV + kvh) * HD + d]);
        s[(size_t) c] = x / std::sqrt((double) HD);
        top = std::max(top, s[(size_t) c]);
    }
    for (int64_t c = 0; c < n; ++c) {
        const double w = std::exp(s[(size_t) c] - top);
        sum += w;
        for (int d = 0; d < HD; ++d) o[(size_t) d] += w * basalt::kernels::f32_from_f16(v[((size_t) c * NKV + kvh) * HD + d]);
    }
    for (double& x : o) x /= sum;
    return o;
}

/// T rows at the end of a cache of `cap` random cells: the prompt kernel and the window kernel, in turn.
void bench(int64_t cap, int T) {
    using namespace basalt::kernels;
    const size_t n_cache = (size_t) cap * NKV * HD, n_q = (size_t) T * NH * HD;
    std::mt19937 gen(1u);
    std::uniform_real_distribution<float> uni(-1.0f, 1.0f);
    std::vector<uint16_t> h(n_cache);
    for (uint16_t& x : h) x = f16_from_f32(uni(gen));
    std::vector<float> hq(n_q);
    for (float& x : hq) x = uni(gen);
    uint16_t *dk = dev<uint16_t>(n_cache), *dv = dev<uint16_t>(n_cache);
    float *dq = dev<float>(n_q), *out = dev<float>(n_q), *scratch = dev<float>(gqa_decode_scratch_floats(cap, T, NH, HD));
    up(dk, h);
    up(dv, h);
    up(dq, hq);
    GqaWindowSeg seg;
    seg.k_cache = dk;
    seg.v_cache = dv;
    seg.pos0 = cap - T;
    seg.T = T;
    seg.hi = cap;
    seg.window = cap;
    seg.cap = cap;
    seg.causal = true;
    double us[2] = {};
    for (int which : {0, 1, 1, 0}) {
        constexpr int N = 50;
        for (int i = -5; i < N; ++i) {
            if (i == 0) ck(cudaDeviceSynchronize(), "sync");
            static std::chrono::steady_clock::time_point t0;
            if (i == 0) t0 = std::chrono::steady_clock::now();
            if (which) gqa_fold_attn(dq, NH, NKV, HD, dk, dv, cap - T, T, cap, scratch, out, nullptr, 1);
            else gqa_window_attn_segs(dq, NH, NKV, HD, &seg, 1, scratch, cap, out, nullptr);
            if (i == N - 1) {
                ck(cudaDeviceSynchronize(), "sync");
                us[which] += std::chrono::duration<double, std::micro>(std::chrono::steady_clock::now() - t0).count() / N / 2;
            }
        }
    }
    const double bytes = 4.0 * (double) n_cache;   // K and V of every cell, once
    std::printf("cells %6lld T %3d  window kernel %8.1f us (%5.0f GB/s)  prompt kernel %8.1f us (%5.0f GB/s)\n", (long long) cap, T,
                us[0], bytes / us[0] / 1e3, us[1], bytes / us[1] / 1e3);
    for (void* p : {(void*) dk, (void*) dv, (void*) dq, (void*) out, (void*) scratch}) cudaFree(p);
}

}  // namespace

int main(int argc, char** argv) {
    int n_dev = 0;
    if (cudaGetDeviceCount(&n_dev) != cudaSuccess || n_dev == 0) {
        std::printf("gqa_fold_parity: no GPU\n");
        return 77;
    }
    if (argc > 1 && std::strcmp(argv[1], "--bench") == 0) {
        for (int64_t cap : {8192, 32768, 131072})
            for (int T : {64, 128, 256}) bench(cap, T);
        return 0;
    }
    using namespace basalt::kernels;
    std::mt19937 gen(20261225u);
    std::uniform_real_distribution<float> uni(-1.0f, 1.0f);
    int failures = 0;
    float worst_rel = 0.0f, worst_abs = 0.0f;
    double cpu_rel = 0.0, cpu_abs = 0.0;
    for (int64_t cap : {8192, 16384}) {
        // the cache: K and V [cell][NKV][HD] fp16; every 97th cell's keys at 16x magnitude (large scores)
        const size_t n_cache = (size_t) cap * NKV * HD;
        std::vector<uint16_t> hk(n_cache), hv(n_cache);
        for (int64_t c = 0; c < cap; ++c)
            for (int h = 0; h < NKV; ++h)
                for (int d = 0; d < HD; ++d) {
                    const float k = uni(gen) * ((c % 97 == 5) ? 16.0f : 1.0f);
                    hk[((size_t) c * NKV + h) * HD + d] = basalt::kernels::f16_from_f32(k);
                    hv[((size_t) c * NKV + h) * HD + d] = basalt::kernels::f16_from_f32(uni(gen));
                }
        uint16_t* dk = dev<uint16_t>(n_cache);
        uint16_t* dv = dev<uint16_t>(n_cache);
        up(dk, hk);
        up(dv, hv);
        for (int64_t pos0 : {0, 31, 1000, 8000}) {
            for (int T : {1, 8, 32, 33, 100, 128, 160, 192, 256}) {
                if (pos0 + T > cap) continue;
                const size_t n_q = (size_t) T * NH * HD;
                std::vector<float> hq(n_q);
                for (float& x : hq) x = uni(gen) * 2.0f;
                float* dq = dev<float>(n_q);
                up(dq, hq);
                float* scratch = dev<float>(gqa_decode_scratch_floats(cap, T, NH, HD));
                float* out_p = dev<float>(n_q);
                float* out_w = dev<float>(n_q);
                float* out_r = dev<float>(n_q);
                float* out_ref = dev<float>(n_q);
                // the prompt kernel
                gqa_fold_attn(dq, NH, NKV, HD, dk, dv, pos0, T, cap, scratch, out_p, nullptr, 1);
                // the folding decode path: one window, then row by row
                gqa_fold_attn(dq, NH, NKV, HD, dk, dv, pos0, T, cap, scratch, out_w, nullptr, T + 1);
                for (int t = 0; t < T; ++t)
                    gqa_fold_attn(dq + (size_t) t * NH * HD, NH, NKV, HD, dk, dv, pos0 + t, 1, cap, scratch,
                                  out_r + (size_t) t * NH * HD, nullptr, 2);
                // the window kernel: causal rows over the whole cache
                GqaWindowSeg seg;
                seg.k_cache = dk;
                seg.v_cache = dv;
                seg.pos0 = pos0;
                seg.T = T;
                seg.hi = pos0 + T;
                seg.window = cap;
                seg.cap = cap;
                seg.causal = true;
                gqa_window_attn_segs(dq, NH, NKV, HD, &seg, 1, scratch, cap, out_ref, nullptr);
                ck(cudaDeviceSynchronize(), "sync");
                const size_t n_out = n_q;
                const std::vector<float> p = down(out_p, n_out), w = down(out_w, n_out), r = down(out_r, n_out),
                                         ref = down(out_ref, n_out);
                const bool same_w = std::memcmp(p.data(), w.data(), n_out * sizeof(float)) == 0;
                const bool same_r = std::memcmp(p.data(), r.data(), n_out * sizeof(float)) == 0;
                float max_abs = 0.0f, max_ref = 0.0f;
                for (size_t i = 0; i < n_out; ++i) {
                    max_abs = std::max(max_abs, std::fabs(p[i] - ref[i]));
                    max_ref = std::max(max_ref, std::fabs(ref[i]));
                }
                const float rel = max_abs / std::max(max_ref, 1e-30f);
                worst_rel = std::max(worst_rel, rel);
                worst_abs = std::max(worst_abs, max_abs);
                // plain attention in double over the fp16 cells, on the first and last row's first and last head
                double ref_abs = 0.0, ref_rel = 0.0;
                for (int t : {0, T - 1})
                    for (int h : {0, NH - 1}) {
                        const std::vector<double> o = reference(hq.data() + ((size_t) t * NH + h) * HD, hk, hv, h / (NH / NKV), pos0 + t + 1);
                        double top = 1e-30, err = 0.0;
                        for (int d = 0; d < HD; ++d) {
                            err = std::max(err, std::fabs((double) p[((size_t) t * NH + h) * HD + d] - o[(size_t) d]));
                            top = std::max(top, std::fabs(o[(size_t) d]));
                        }
                        ref_abs = std::max(ref_abs, err);
                        ref_rel = std::max(ref_rel, err / top);
                    }
                cpu_abs = std::max(cpu_abs, ref_abs);
                cpu_rel = std::max(cpu_rel, ref_rel);
                const bool ok = same_w && same_r && rel < 1e-2f && ref_rel < 1e-2;
                if (!ok) ++failures;
                std::printf("cap %5lld pos0 %4lld T %3d  window %s  rows %s  vs window kernel: max abs %.3e rel %.3e  %s\n",
                            (long long) cap, (long long) pos0, T, same_w ? "bitwise" : "DIFFER",
                            same_r ? "bitwise" : "DIFFER", max_abs, rel, ok ? "ok" : "FAIL");
                cudaFree(dq);
                cudaFree(scratch);
                cudaFree(out_p);
                cudaFree(out_w);
                cudaFree(out_r);
                cudaFree(out_ref);
            }
        }
        cudaFree(dk);
        cudaFree(dv);
    }
    std::printf("gqa_fold_parity: against the window kernel: worst max abs %.3e, worst rel %.3e; against double: %.3e, %.3e; %d failure(s)\n",
                worst_abs, worst_rel, cpu_abs, cpu_rel, failures);
    if (failures) {
        std::printf("gqa_fold_parity: FAILED\n");
        return 1;
    }
    std::printf("gqa_fold_parity: ok\n");
    return 0;
}
