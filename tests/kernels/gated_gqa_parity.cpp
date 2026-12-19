// Gated 128-wide attention without Q/K normalization, with causal FP16 and INT8 caches.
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

int run_test(bool int8) {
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
    k::KvInt8 cache;
    if (int8) cache = {dev<int8_t>(T * K), dev<int8_t>(T * K), dev<uint16_t>(T * K / 64), dev<uint16_t>(T * K / 64)};
    auto* scratch = dev<float>(k::gqa_decode_scratch_floats(T, T, H, D));
    k::RopeSpec rope;
    rope.rot = D;
    rope.theta = rope.scaling.freq_base = 5000000;
    auto prepare = [&](int first, int count) {
        k::attn_qk_prepare(dq + first * 2 * Q, dk + first * K, dv + first * K, nullptr, nullptr, 1e-6f, rope,
                           dp + 3 * first, count, H, KV, rot + first * Q, kc, vc, first, nullptr, D, true, T, nullptr, cache);
    };
    auto attend = [&](int first, int count) {
        k::GqaWindowSeg seg{kc, vc, first, count, first + count, T, T, false, cache};
        seg.causal = true;
        k::gqa_window_attn_segs(rot + first * Q, H, KV, D, &seg, 1, scratch, T, raw + first * Q, nullptr,
                                false, gated + first * Q, dq + first * 2 * Q);
    };
    prepare(0, T);
    attend(0, T);
    std::vector<uint16_t> key(T * K), val(T * K), got(T * Q), check(T * Q);
    ck(cudaMemcpy(q.data(), rot, T * Q * 4, cudaMemcpyDeviceToHost), "query");
    std::vector<float> rotated(T * K);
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
                if (query) bad += !std::isfinite(q[base + d]);
                if (query) eq.add(q[base + d], want);
                else rotated[base + d] = (float) want;
            }
        }
    }
    // Independently reconstruct the expected cache before using it in the double attention reference.
    auto check_cache = [&](const std::vector<float>& src, std::vector<uint16_t>& dst, uint16_t* fp, int8_t* codes,
                           uint16_t* scales, bool is_key) {
        if (!int8) {
            ck(cudaMemcpy(dst.data(), fp, T * K * 2, cudaMemcpyDeviceToHost), "fp16 cache");
            for (int i = 0; i < T * K; ++i) {
                bad += !std::isfinite(h2f(dst[i]));
                if (is_key) ek.add(h2f(dst[i]), src[i]);
                else bad += dst[i] != k::f16_from_f32(src[i]);
            }
            return;
        }
        std::vector<int8_t> actual(T * K);
        std::vector<uint16_t> scale(T * K / 64);
        ck(cudaMemcpy(actual.data(), codes, actual.size(), cudaMemcpyDeviceToHost), "codes");
        ck(cudaMemcpy(scale.data(), scales, scale.size() * 2, cudaMemcpyDeviceToHost), "scales");
        for (int g = 0; g < T * K; g += 64) {
            float mx = 0;
            for (int i = g; i < g + 64; ++i) mx = std::max(mx, std::abs(src[i]));
            const uint16_t bits = k::f16_from_f32(mx / 127.f);
            bad += scale[g / 64] != bits;
            const float step = h2f(bits);
            for (int i = g; i < g + 64; ++i) {
                const float code = step ? std::max(-127.f, std::min(127.f, std::nearbyint(src[i] / step))) : 0;
                bad += actual[i] != code;
                dst[i] = k::f16_from_f32(code * step);
                if (is_key) ek.add(actual[i] * h2f(scale[g / 64]), code * step);
            }
        }
    };
    check_cache(rotated, key, kc, cache.k, cache.ks, true);
    check_cache(values, val, vc, cache.v, cache.vs, false);
    for (int t = 0; t < T; ++t) {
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
    std::printf("%s ", int8 ? "INT8" : "FP16");
    std::printf("max abs/rel Q %.3g/%.3g K %.3g/%.3g attention %.3g/%.3g gated %.3g/%.3g failures %d\n",
                eq.abs, eq.rel, ek.abs, ek.rel, ea.abs, ea.rel, eg.abs, eg.rel, bad);
    const int kv_bytes = int8 ? K * 2 + K / 16 : K * 4;
    bench("rotary Q/K", Q * 8 + K * 8 + kv_bytes, [&] { prepare(T - 1, 1); });
    bench("gated attention", Q * 14 + T * kv_bytes, [&] { attend(T - 1, 1); });
    for (auto* p : {dq, dk, dv, rot, raw, scratch}) cudaFree(p);
    for (auto* p : {kc, vc, gated}) cudaFree(p);
    if (int8) { cudaFree(cache.k); cudaFree(cache.v); cudaFree(cache.ks); cudaFree(cache.vs); }
    cudaFree(dp);
    return bad || eq.abs > 1e-5 || ek.rel > 2e-3 || ea.abs > 2e-3;
}
}  // namespace

int main() {
    int n = 0;
    if (cudaGetDeviceCount(&n) != cudaSuccess || n == 0) return 77;
    const int fp16 = run_test(false);
    return run_test(true) || fp16;
}
