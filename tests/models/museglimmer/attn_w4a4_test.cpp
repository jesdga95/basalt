// tests/models/museglimmer/attn_w4a4_test.cpp - the prompt path's attention products on a pack's weights: the normed
// residual (rms_norm_quantize, the layer's attn_norm) times q/gate/k/v and the gated attention (quantize) times o, W4A4
// with per-token scales. Each product against a double sum of the codes the quantizer wrote and the release's weights;
// its distance from the A16 product of the same rows (the rounding the activations take); and each row's bits the same
// whatever the chunk's other rows. Needs a Muse Glimmer pack (argument or BASALT_MUSEGLIMMER_PACK) and a GPU; exits 77
// without either.
#include "models/museglimmer/adapter.hpp"
#include "models/museglimmer/model.hpp"

#include "basalt/kernels/nvfp4_planes.hpp"
#include "basalt/prefill/fp4_dense.hpp"

#include <cuda_runtime.h>

#include <algorithm>
#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <memory>
#include <random>
#include <string>
#include <vector>

using namespace basalt;
namespace fd = basalt::prefill::fp4_dense;
namespace np = basalt::kernels::nvfp4p;
using models::museglimmer::Mat;

namespace {

int g_failures = 0;
void check(bool ok, const std::string& what) {
    std::printf("%s %s\n", ok ? "ok  " : "FAIL", what.c_str());
    if (!ok) ++g_failures;
}

void ck(cudaError_t e, const char* what) {
    if (e != cudaSuccess) {
        std::fprintf(stderr, "%s: %s\n", what, cudaGetErrorString(e));
        std::exit(1);
    }
}

template <class T> std::vector<T> host_copy(const T* d, size_t n) {
    std::vector<T> v(n);
    ck(cudaMemcpy(v.data(), d, n * sizeof(T), cudaMemcpyDeviceToHost), "cudaMemcpy D2H");
    return v;
}
template <class T> T* dev_alloc(size_t n) {
    T* d = nullptr;
    ck(cudaMalloc(&d, n * sizeof(T)), "cudaMalloc");
    return d;
}

constexpr double kE2m1[8] = {0, 0.5, 1, 1.5, 2, 3, 4, 6};
double code_value(int c) { return (c & 8 ? -1.0 : 1.0) * kE2m1[c & 7]; }
double ue4m3(int b) {
    const int e = (b >> 3) & 15, m = b & 7;
    if (e == 15 && m == 7) return 0;
    return e == 0 ? std::ldexp(m / 8.0, -6) : std::ldexp(1.0 + m / 8.0, e - 7);
}

// The rows `pick` of an NVFP4 matrix, decoded (without the tensor scale).
std::vector<double> weight_rows(const Mat& w, const std::vector<int64_t>& pick) {
    const auto b = host_copy(w.w, np::bytes(w.rows, w.K));
    std::vector<double> out(pick.size() * (size_t) w.K);
    for (size_t i = 0; i < pick.size(); ++i)
        for (int64_t k = 0; k < w.K; ++k) {
            const int byte = b[(size_t) pick[i] * (w.K / 2) + k / 2], c = (k & 1) ? byte >> 4 : byte & 15;
            out[i * (size_t) w.K + k] = code_value(c) * ue4m3(b[np::scale_offset(w.rows, w.K) + np::scale_index(pick[i], k / 16, w.K)]);
        }
    return out;
}

// The activation the quantizer wrote, decoded (without the token scale).
std::vector<double> decode_act(const std::vector<uint8_t>& act, int64_t T, int64_t K) {
    std::vector<double> x((size_t) (T * K));
    const uint8_t* scales = act.data() + (size_t) (T * (K / 2));
    for (int64_t t = 0; t < T; ++t)
        for (int64_t k = 0; k < K; ++k) {
            const int b = act[(size_t) (t * (K / 2) + k / 2)], c = (k & 1) ? b >> 4 : b & 15, g = (int) (k / 16);
            const int64_t tile = (t / 256) * (K / 256) + g / 16;
            x[(size_t) (t * K + k)] = code_value(c) * ue4m3(scales[tile * 4096 + (t % 256) * 16 + g % 16]);
        }
    return x;
}

// One product: `rows` tokens of x (fp32 [T][K]) through `quant` into the activation, then w; against the references.
template <class Quant>
void product_case(const char* name, const Mat& w, const std::vector<float>& x, const std::vector<double>& a16, int64_t T, Quant quant) {
    const int64_t K = w.K, R = w.rows;
    float* dx = dev_alloc<float>(x.size());
    ck(cudaMemcpy(dx, x.data(), x.size() * 4, cudaMemcpyHostToDevice), "x");
    void* act = dev_alloc<uint8_t>(fd::act_bytes(T, K));
    float *gs = dev_alloc<float>((size_t) T), *y = dev_alloc<float>((size_t) (T * R)), *y2 = dev_alloc<float>((size_t) (T * R));
    quant(dx, T, act, gs);
    fd::product(w.w, w.scale, R, K, act, gs, T, y, R, false, nullptr);
    ck(cudaDeviceSynchronize(), "product");
    const auto actb = host_copy((const uint8_t*) act, fd::act_bytes(T, K));
    const auto gsh = host_copy(gs, (size_t) T);
    const auto hy = host_copy(y, (size_t) (T * R));
    const int64_t T2 = 37;   // the first rows again, alone in their chunk
    quant(dx, T2, act, gs);
    fd::product(w.w, w.scale, R, K, act, gs, T2, y2, R, false, nullptr);
    ck(cudaDeviceSynchronize(), "product again");
    const auto hy2 = host_copy(y2, (size_t) (T2 * R));
    const float ts = host_copy(w.scale, 1)[0];

    std::vector<int64_t> pick;   // output rows spread over the matrix (every slice of q/gate/k/v)
    for (int64_t i = 0; i < 96; ++i) pick.push_back((i * 7919) % R);
    const auto wd = weight_rows(w, pick);
    const auto xd = decode_act(actb, T, K);
    double worst = 0, num = 0, den = 0;
    bool finite = true;
    for (int64_t t = 0; t < T; ++t)
        for (size_t i = 0; i < pick.size(); ++i) {
            double s = 0, a = 0, s16 = 0;
            for (int64_t k = 0; k < K; ++k) {
                const double wv = wd[i * (size_t) K + k];
                s += wv * xd[(size_t) (t * K + k)];
                a += std::fabs(wv * xd[(size_t) (t * K + k)]);
                s16 += wv * a16[(size_t) (t * K + k)];
            }
            const double g = (double) gsh[(size_t) t] * ts, got = hy[(size_t) (t * R + pick[i])];
            finite = finite && std::isfinite(got);
            worst = std::max(worst, std::fabs(got - g * s) / (g * a + 1e-30));
            num += (got - ts * s16) * (got - ts * s16);
            den += (ts * s16) * (ts * s16);
        }
    const double rel = std::sqrt(num / den);
    std::printf("%s: %lld x %lld, %lld tokens: error against the codes' double sum %.3g (of the sum of |terms|), "
                "relative rms from A16 %.4f\n",
                name, (long long) R, (long long) K, (long long) T, worst, rel);
    check(finite && worst < 1e-5, std::string(name) + ": the product of the quantizer's codes within fp32 accumulation");
    check(rel < 0.12, std::string(name) + ": within NVFP4's rounding of the A16 product");
    check(std::memcmp(hy.data(), hy2.data(), hy2.size() * 4) == 0, std::string(name) + ": a row's bits whatever the chunk's other rows");
    cudaFree(dx), cudaFree(act), cudaFree(gs), cudaFree(y), cudaFree(y2);
}

}  // namespace

int main(int argc, char** argv) {
    const char* env = std::getenv("BASALT_MUSEGLIMMER_PACK");
    const std::string pack = argc > 1 ? argv[1] : env ? env : "";
    int devices = 0;
    if (pack.empty() || cudaGetDeviceCount(&devices) != cudaSuccess || devices == 0) {
        std::printf("skip: no Muse Glimmer pack (argument or BASALT_MUSEGLIMMER_PACK) or no GPU\n");
        return 77;
    }
    const std::unique_ptr<model::ModelAdapter> a = models::museglimmer::make_adapter();
    model::LoadRequest req;
    req.paths = {pack};
    req.max_context = 1024;
    req.sessions = 1;
    model::Started started;
    if (const model::Result e = a->start(req, started); !e.ok()) {
        std::fprintf(stderr, "start: %s\n", e.message.c_str());
        return 1;
    }
    const auto& m = dynamic_cast<const models::museglimmer::MuseGlimmerModel&>(*started.model);
    const auto& g = m.geo();
    if (m.pack().mx8 || g.native) {
        std::printf("skip: W4A4 needs an NVFP4 pack\n");
        return 77;
    }
    const int64_t E = g.n_embd, qd = (int64_t) g.n_head * g.hd, T = 300;
    std::mt19937 rng(7);
    std::normal_distribution<float> nd;
    int tested = 0;
    for (const int l : {0, 3}) {   // a window layer and a global one
        const auto& w = m.layer(l);
        // Mixed packs choose PAIR1 per projection. Only NVFP4 matrices have a W4A4 view.
        if (w.stq_qgkv.blob && w.stq_o.blob) continue;
        // the residual: rows of different sizes, a token with outliers
        std::vector<float> x((size_t) (T * E));
        for (size_t i = 0; i < x.size(); ++i) x[i] = nd(rng) * (0.5f + (float) (i / (size_t) E % 5));
        for (int64_t k = 0; k < E; k += 97) x[(size_t) (11 * E + k)] *= 40.0f;
        const auto nw = host_copy(w.attn_norm, (size_t) E);
        std::vector<double> xn(x.size());
        for (int64_t t = 0; t < T; ++t) {
            double ss = 0;
            for (int64_t k = 0; k < E; ++k) ss += (double) x[(size_t) (t * E + k)] * x[(size_t) (t * E + k)];
            const double inv = 1.0 / std::sqrt(ss / (double) E + g.rms_eps);
            for (int64_t k = 0; k < E; ++k) xn[(size_t) (t * E + k)] = x[(size_t) (t * E + k)] * inv * nw[(size_t) k];
        }
        const std::string tag = "layer " + std::to_string(l);
        if (!w.stq_qgkv.blob) {
            product_case((tag + " q/gate/k/v").c_str(), w.qgkv, x, xn, T, [&](const float* dx, int64_t rows, void* act, float* gs) {
                fd::rms_norm_quantize(dx, w.attn_norm, g.rms_eps, rows, E, act, gs, nullptr, nullptr);
            });
            ++tested;
        }
        if (w.stq_o.blob) continue;
        // the gated attention: heads of different sizes
        std::vector<float> att((size_t) (T * qd));
        for (size_t i = 0; i < att.size(); ++i) att[i] = nd(rng) * 0.05f * (1.0f + (float) (i / (size_t) g.hd % 9));
        const std::vector<double> att16(att.begin(), att.end());
        product_case((tag + " o").c_str(), w.o, att, att16, T, [&](const float* dx, int64_t rows, void* act, float* gs) {
            fd::quantize(dx, rows, qd, qd, act, gs, nullptr);
        });
        ++tested;
    }
    if (!tested) {
        std::printf("skip: sampled attention projections are all STQ_PAIR1\n");
        return 77;
    }
    std::printf(g_failures ? "%d FAILED\n" : "all ok\n", g_failures);
    return g_failures ? 1 : 0;
}
