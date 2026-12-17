// Gated 128-wide attention without Q/K normalization, with a causal FP16 cache.
#include "gqa_attn_parity.hpp"

namespace {
using namespace gqa_attn_parity_test;
namespace k = basalt::kernels;

template <class T> T* upload(const std::vector<T>& x) {
    T* d = dev<T>(x.size());
    ck(cudaMemcpy(d, x.data(), x.size() * sizeof(T), cudaMemcpyHostToDevice), "upload");
    return d;
}

template <class F> void bench(const char* name, int bytes, F run) {
    cudaEvent_t a, b;
    ck(cudaEventCreate(&a), "event");
    ck(cudaEventCreate(&b), "event");
    for (int i = 0; i < 10; ++i) run();
    ck(cudaEventRecord(a), "start");
    for (int i = 0; i < 500; ++i) run();
    ck(cudaEventRecord(b), "stop");
    ck(cudaEventSynchronize(b), "sync");
    float ms;
    ck(cudaEventElapsedTime(&ms, a, b), "time");
    const double us = ms * 1000.0 / 500;
    std::printf("%s T=1 %.3f us %.2f GB/s\n", name, us, bytes / us * 1e-3);
    cudaEventDestroy(a);
    cudaEventDestroy(b);
}

int run_test() {
    constexpr int T = 8, D = 128, H = 32, KV = 2, Q = H * D, K = KV * D;
    std::mt19937 rng(721);
    std::normal_distribution<float> nd(0.0f, 0.5f);
    std::vector<float> pair(T * Q * 2), keys(T * K), values(T * K), q(T * Q), out(T * Q);
    for (auto* vec : {&pair, &keys, &values}) for (auto& x : *vec) x = nd(rng);
    for (int i = 0; i < T * H; ++i) {
        pair[i * 2 * D + D] = 0;
        pair[i * 2 * D + D + 1] = -100;
        pair[i * 2 * D + D + 2] = 100;
    }
    const std::vector<int32_t> pos = {0,0,0, 1,0,0, 31,0,0, 32,0,0, 8191,0,0, 8192,0,0, 32767,0,0, 524287,0,0};
    auto* dp = upload(pos);
    auto *dq = upload(pair), *dk = upload(keys), *dv = upload(values), *rot = dev<float>(T * Q), *raw = dev<float>(T * Q);
    auto *kc = dev<uint16_t>(T * K), *vc = dev<uint16_t>(T * K), *gated = dev<uint16_t>(T * Q);
    auto* scratch = dev<float>(k::gqa_decode_scratch_floats(T, T, H, D));
    k::RopeSpec rope;
    rope.rot = D;
    rope.theta = rope.scaling.freq_base = 5000000;
    auto prepare = [&](int first, int count) {
        k::attn_qk_prepare(dq + first * 2 * Q, dk + first * K, dv + first * K, nullptr, nullptr, 1e-6f, rope,
                           dp + 3 * first, count, H, KV, rot + first * Q, kc, vc, first, nullptr, D);
    };
    auto attend = [&](int first, int count) {
        k::GqaWindowSeg seg{kc, vc, first, count, first + count, T, T};
        seg.causal = true;
        k::gqa_window_attn_segs(rot + first * Q, H, KV, D, &seg, 1, scratch, T, raw + first * Q, nullptr,
                                false, gated + first * Q, dq + first * 2 * Q);
    };
    prepare(0, T);
    attend(0, T);
    std::vector<uint16_t> key(T * K), val(T * K), got(T * Q), check(T * Q);
    ck(cudaMemcpy(q.data(), rot, T * Q * 4, cudaMemcpyDeviceToHost), "query");
    ck(cudaMemcpy(key.data(), kc, T * K * 2, cudaMemcpyDeviceToHost), "key");
    ck(cudaMemcpy(val.data(), vc, T * K * 2, cudaMemcpyDeviceToHost), "value");
    ck(cudaMemcpy(out.data(), raw, T * Q * 4, cudaMemcpyDeviceToHost), "attention");
    ck(cudaMemcpy(got.data(), gated, T * Q * 2, cudaMemcpyDeviceToHost), "gated");
    Err eq, ek, ea, eg;
    int bad = 0;
    for (int t = 0; t < T; ++t) {
        for (int h = 0; h < H + KV; ++h) {
            const bool query = h < H;
            const int base = query ? t * Q + h * D : t * K + (h - H) * D;
            const float* x = query ? pair.data() + 2 * base : keys.data() + base;
            for (int d = 0; d < D; ++d) {
                const int i = d % (D / 2);
                // Match the FP32 position and frequency table, then rotate in double.
                const float angle = (float) pos[3 * t] * (float) std::pow(5000000., -2.0 * i / D);
                const double want = x[d] * std::cos((double) angle) +
                    (d < D / 2 ? -x[i + D / 2] : x[i]) * std::sin((double) angle);
                bad += !std::isfinite(query ? q[base + d] : h2f(key[base + d]));
                if (query) eq.add(q[base + d], want);
                else {
                    ek.add(h2f(key[base + d]), want);
                    bad += val[base + d] != k::f16_from_f32(values[base + d]);
                }
            }
        }
        std::vector<double> ref(Q);
        ref_attn<H, KV, D>(q.data() + t * Q, key, val, t + 1, ref.data());
        for (int i = 0; i < Q; ++i) {
            const int j = t * Q + i;
            const float gate = pair[(j / D) * 2 * D + D + j % D];
            ea.add(out[j], ref[i]);
            const double want = ref[i] / (1 + std::exp(-(double) gate));
            eg.add(f32_from_bf16(got[j]), want);
            bad += !std::isfinite(out[j]) || !std::isfinite(f32_from_bf16(got[j])) ||
                   std::abs(f32_from_bf16(got[j]) - want) > 2e-3 + std::abs(want) / 256;
        }
    }
    for (int n = 1; n <= T; ++n) for (int start = 0; start + n <= T; ++start) {
        ck(cudaMemset(gated + start * Q, 0xff, n * Q * 2), "clear window");
        prepare(start, n);
        attend(start, n);
        ck(cudaMemcpy(check.data(), gated + Q * start, n * Q * 2, cudaMemcpyDeviceToHost), "window");
        bad += !std::equal(check.begin(), check.begin() + n * Q, got.begin() + start * Q);
    }
    std::printf("max abs/rel Q %.3g/%.3g K %.3g/%.3g attention %.3g/%.3g gated %.3g/%.3g failures %d\n",
                eq.abs, eq.rel, ek.abs, ek.rel, ea.abs, ea.rel, eg.abs, eg.rel, bad);
    bench("rotary Q/K", Q * 8 + K * 12, [&] { prepare(T - 1, 1); });
    bench("gated attention", Q * 14 + T * K * 4, [&] { attend(T - 1, 1); });
    for (auto* p : {dq, dk, dv, rot, raw, scratch}) cudaFree(p);
    for (auto* p : {kc, vc, gated}) cudaFree(p);
    cudaFree(dp);
    return bad || eq.abs > 1e-5 || ek.rel > 2e-3 || ea.abs > 2e-3;
}
}  // namespace

int main() {
    int n = 0;
    if (cudaGetDeviceCount(&n) != cudaSuccess || n == 0) return 77;
    return run_test();
}
