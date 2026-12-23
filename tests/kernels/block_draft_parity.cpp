// tests/kernels/block_draft_parity.cpp - gdn_block_draft and moe::block_coreset at the 35B MoE geometry: random rows and state
// against a double-precision CPU reference, several blocks in one launch against each alone (bitwise), the committed state
// untouched, and the kernels' times.  With a case file, also a checkpoint's own layers against its PyTorch code's outputs:
//   block_draft_parity [CASES.bin]       (block_draft_cases.py writes it)
// CASES: int32 count, then per case int32 {T, C, H, h_k, h_v, E, K}, float top_p, then the arrays in the order Case holds them.
#include "basalt/kernels/block_draft.hpp"

#include <cuda_runtime.h>

#include <algorithm>
#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <memory>
#include <numeric>
#include <random>
#include <vector>

using namespace basalt::kernels;

namespace {

constexpr int S = 128;   // state size

struct Case {
    int32_t T = 8, C = 8192, H = 2048, hk = 16, hv = 32, E = 256, K = 8;
    float top_p = 0.9f;
    std::vector<float> state, qkv, conv, right, x;
    std::vector<uint16_t> alpha;
    std::vector<float> dt, ssm_a, z, gamma, scale, bias, c, want, logits, masked;   // want and masked empty: no saved reference
};

float bf16(uint16_t v) {
    const uint32_t u = (uint32_t) v << 16;
    float f;
    std::memcpy(&f, &u, 4);
    return f;
}

Case random_case(int T, unsigned seed) {
    Case k;
    k.T = T;
    std::mt19937 rng(seed);
    const auto fill = [&](std::vector<float>& v, size_t n, float sd, float mean = 0.0f) {
        std::normal_distribution<float> d(mean, sd);
        v.resize(n);
        for (float& f : v) f = d(rng);
    };
    fill(k.state, (size_t) S * k.hv * S + (size_t) k.C * 3, 0.2f);
    fill(k.qkv, (size_t) T * k.C, 1.0f);
    fill(k.conv, (size_t) k.C * 4, 0.3f);
    fill(k.right, (size_t) k.C * 3, 0.1f);
    fill(k.x, (size_t) T * k.H, 0.5f);
    std::vector<float> a;
    fill(a, (size_t) k.hv * k.H, 0.02f);
    for (float f : a) {
        uint32_t u;
        std::memcpy(&u, &f, 4);
        k.alpha.push_back((uint16_t) (u >> 16));
    }
    fill(k.dt, k.hv, 1.0f, -2.0f);
    fill(k.ssm_a, k.hv, 0.3f, -1.5f);
    fill(k.z, (size_t) T * k.hv * S, 1.0f);
    fill(k.gamma, S, 0.2f, 1.0f);
    fill(k.scale, k.hv, 2.0f, 10.0f);
    fill(k.bias, k.hv, 1.0f, 5.0f);
    fill(k.c, k.hv, 0.3f, 1.0f);
    fill(k.logits, (size_t) T * (k.E + 1), 2.5f);
    return k;
}

double silu(double v) { return v / (1.0 + std::exp(-v)); }

// the preview as block_draft.hpp states it, in double precision
std::vector<double> cpu_preview(const Case& k) {
    const int T = k.T;
    std::vector<double> h((size_t) T * k.C), out((size_t) T * k.hv * S);
    const float* hist = k.state.data() + (size_t) S * k.hv * S;
    for (int c = 0; c < k.C; ++c)
        for (int t = 0; t < T; ++t) {
            double v = 0.0;
            for (int j = 0; j < 4; ++j) {
                const int src = t + j - 3;
                v += (double) k.conv[(size_t) c * 4 + j] * (src < 0 ? hist[(size_t) c * 3 + 3 + src] : k.qkv[(size_t) src * k.C + c]);
            }
            for (int d = 1; d <= 3 && t + d < T; ++d) v += (double) k.right[(size_t) c * 3 + d - 1] * k.qkv[(size_t) (t + d) * k.C + c];
            h[(size_t) t * k.C + c] = silu(v);
        }
    for (int hd = 0; hd < k.hv; ++hd) {
        const int qh = hd % k.hk;
        std::vector<double> q((size_t) T * S), key((size_t) T * S);
        for (int t = 0; t < T; ++t) {
            double sq = 0, sk = 0;
            for (int i = 0; i < S; ++i) {
                q[(size_t) t * S + i] = h[(size_t) t * k.C + qh * S + i];
                key[(size_t) t * S + i] = h[(size_t) t * k.C + (k.hk + qh) * S + i];
                sq += q[(size_t) t * S + i] * q[(size_t) t * S + i];
                sk += key[(size_t) t * S + i] * key[(size_t) t * S + i];
            }
            for (int i = 0; i < S; ++i) {
                q[(size_t) t * S + i] /= std::sqrt(sq + 1e-6);
                key[(size_t) t * S + i] /= std::sqrt(sk + 1e-6);
            }
        }
        for (int t = 0; t < T; ++t) {
            double u = k.dt[hd];
            for (int i = 0; i < k.H; ++i) u += (double) k.x[(size_t) t * k.H + i] * bf16(k.alpha[(size_t) hd * k.H + i]);
            const double decay = std::exp(k.ssm_a[hd] * std::log1p(std::exp(u)));
            std::vector<double> w((size_t) T + 1);
            for (int s = 0; s < T; ++s) {
                for (int i = 0; i < S; ++i) w[s] += q[(size_t) t * S + i] * key[(size_t) s * S + i];
                w[s] *= k.scale[hd];
            }
            w[T] = k.bias[hd] + k.c[hd] * std::log(T / 32.0);
            const double top = *std::max_element(w.begin(), w.end());
            double sum = 0;
            for (double& v : w) sum += v = std::exp(v - top);
            double o[S], ss = 0;
            for (int c = 0; c < S; ++c) {
                double r = 0;
                for (int i = 0; i < S; ++i) r += (double) k.state[((size_t) i * k.hv + hd) * S + c] * q[(size_t) t * S + i];
                o[c] = w[T] / sum * decay / std::sqrt((double) S) * r;
                for (int s = 0; s < T; ++s) o[c] += w[s] / sum * h[(size_t) s * k.C + 2 * k.hk * S + hd * S + c];
                ss += o[c] * o[c];
            }
            for (int c = 0; c < S; ++c) {
                const size_t at = ((size_t) t * k.hv + hd) * S + c;
                out[at] = o[c] / std::sqrt(ss / S + 1e-6) * k.gamma[c] * silu(k.z[at]);
            }
        }
    }
    return out;
}

// the experts the block keeps
std::vector<char> cpu_coreset(const Case& k) {
    std::vector<double> total((size_t) k.E);
    std::vector<int> id((size_t) k.E);
    for (int t = 0; t < k.T; ++t) {
        const float* l = k.logits.data() + (size_t) t * (k.E + 1);
        std::iota(id.begin(), id.end(), 0);
        std::stable_sort(id.begin(), id.end(), [&](int a, int b) { return l[a] > l[b]; });
        double z = 0;
        for (int e = 0; e < k.E; ++e) z += std::exp((double) l[e] - l[id[0]]);
        for (int j = 0; j < k.K; ++j) total[(size_t) id[(size_t) j]] += std::exp((double) l[id[(size_t) j]] - l[id[0]]) / z;
    }
    std::iota(id.begin(), id.end(), 0);
    std::stable_sort(id.begin(), id.end(), [&](int a, int b) { return total[(size_t) a] > total[(size_t) b]; });
    const double all = std::accumulate(total.begin(), total.end(), 0.0);
    std::vector<char> keep((size_t) k.E);
    double before = 0;
    for (int e : id) {
        if (total[(size_t) e] <= 0 || before >= k.top_p * all) break;
        keep[(size_t) e] = 1;
        before += total[(size_t) e];
    }
    return keep;
}

struct Free {
    void operator()(void* p) const { cudaFree(p); }
};
std::vector<std::unique_ptr<void, Free>> held;

template <class V>
V* up(const std::vector<V>& h, int copies = 1) {   // `copies` of h, one after the other
    void* d = nullptr;
    if (cudaMalloc(&d, h.size() * sizeof(V) * (size_t) copies) != cudaSuccess) std::exit(2);
    held.emplace_back(d);
    for (int i = 0; i < copies; ++i) cudaMemcpy((V*) d + h.size() * (size_t) i, h.data(), h.size() * sizeof(V), cudaMemcpyHostToDevice);
    return (V*) d;
}
std::vector<float> down(const float* d, size_t n) {
    std::vector<float> h(n);
    if (cudaDeviceSynchronize() != cudaSuccess || cudaMemcpy(h.data(), d, n * 4, cudaMemcpyDeviceToHost) != cudaSuccess) std::exit(2);
    return h;
}
template <class F>
double time_us(F f) {
    cudaEvent_t a, b;
    cudaEventCreate(&a);
    cudaEventCreate(&b);
    for (int i = 0; i < 20; ++i) f();
    cudaEventRecord(a);
    for (int i = 0; i < 500; ++i) f();
    cudaEventRecord(b);
    cudaEventSynchronize(b);
    float ms = 0;
    cudaEventElapsedTime(&ms, a, b);
    cudaEventDestroy(a);
    cudaEventDestroy(b);
    return ms * 2.0;
}

template <class R>
bool close(const char* what, const std::vector<float>& y, const std::vector<R>& want) {
    double worst = 0, num = 0, den = 0;
    for (size_t i = 0; i < y.size(); ++i) {
        const double e = std::fabs((double) y[i] - (double) want[i]);
        worst = std::max(worst, e);
        num += e * e;
        den += (double) want[i] * (double) want[i];
    }
    const double rel = std::sqrt(num / std::max(den, 1e-30));
    std::printf("  against %s: rel L2 %.2e, max abs %.2e\n", what, rel, worst);
    return rel < 2e-6;
}

bool run(const Case& k, const char* name) {
    held.clear();
    const int T = k.T, B = 3, ld = k.E + 1;
    const size_t ny = (size_t) T * k.hv * S, nl = k.logits.size();
    std::printf("%s, T=%d\n", name, T);
    DecRecArgs a;
    GdnBlockWeights w;
    a.C = k.C; a.n_embd = k.H; a.h_k = k.hk; a.h_v = k.hv; a.eps = 1e-6f; a.gate_act = GdnGate::Silu;
    a.state = up(k.state); a.qkv = up(k.qkv, B); a.conv_w = up(k.conv); a.x = up(k.x, B); a.w_alpha = up(k.alpha);
    a.dt = up(k.dt); a.ssm_a = up(k.ssm_a); a.z = up(k.z, B); a.gamma = up(k.gamma);
    w.conv_right = up(k.right); w.logit_scale = up(k.scale); w.history_bias = up(k.bias); w.history_c = up(k.c);
    a.y = up(std::vector<float>(ny), B);
    gdn_block_draft(a, w, T, nullptr);
    const std::vector<float> y = down(a.y, ny);
    bool ok = close("the CPU reference", y, cpu_preview(k));
    if (!k.want.empty()) ok = close("the checkpoint's PyTorch code", y, k.want) && ok;
    const bool kept = down(a.state, k.state.size()) == k.state;

    // B blocks in one launch, the middle one on another state: the first and last are the lone launch's bits
    std::vector<float> other = k.state;
    for (float& f : other) f *= -0.5f;
    SegRow seg[B] = {};
    seg[0].gdn = seg[2].gdn = const_cast<float*>(a.state);
    seg[1].gdn = up(other);
    const SegRow* segs = up(std::vector<SegRow>(seg, seg + B));
    gdn_block_draft(a, w, T, nullptr, segs, 0, B);
    const std::vector<float> yb = down(a.y, ny * B);
    DecRecArgs a1 = a;
    a1.state = seg[1].gdn;
    gdn_block_draft(a1, w, T, nullptr);
    const std::vector<float> y1 = down(a.y, ny);
    const bool same = std::equal(y.begin(), y.end(), yb.begin()) && std::equal(y1.begin(), y1.end(), yb.begin() + (ptrdiff_t) ny) &&
                      std::equal(y.begin(), y.end(), yb.begin() + (ptrdiff_t) (2 * ny));

    // the coreset, alone and as B blocks whose middle one has its rows reversed
    Case r = k;
    for (int t = 0; t < T; ++t) std::copy_n(k.logits.begin() + (ptrdiff_t) t * ld, ld, r.logits.begin() + (ptrdiff_t) (T - 1 - t) * ld);
    std::vector<float> all(k.logits);
    all.insert(all.end(), r.logits.begin(), r.logits.end());
    all.insert(all.end(), k.logits.begin(), k.logits.end());
    float *l1 = up(k.logits), *lb = up(all);
    moe::block_coreset(l1, ld, T, k.E, k.K, k.top_p, nullptr);
    moe::block_coreset(lb, ld, T, k.E, k.K, k.top_p, nullptr, B);
    const std::vector<float> cut = down(l1, nl), cutb = down(lb, nl * B);
    const std::vector<char> keep = cpu_coreset(k);
    int wrong = 0;
    for (size_t i = 0; i < nl * B; ++i) {
        const size_t e = i % (size_t) ld;
        const float want = e == (size_t) k.E || keep[e] ? all[i] : -1e30f;
        wrong += cutb[i] != want || (i < nl && cut[i] != want);
    }
    for (size_t i = 0; i < k.masked.size(); ++i) wrong += (k.masked[i] < -1e29f) != (cut[i] < -1e29f);

    const double us = time_us([&] { gdn_block_draft(a, w, T, nullptr); }), us3 = time_us([&] { gdn_block_draft(a, w, T, nullptr, segs, 0, B); });
    const double usc = time_us([&] { moe::block_coreset(l1, ld, T, k.E, k.K, k.top_p, nullptr); });
    // what a call must read and write: the state and conv history, the layer's weights, the rows in and out
    const double bytes = 4.0 * (double) (k.state.size() + k.conv.size() + k.right.size() + k.qkv.size() + k.x.size() + k.z.size() + ny) + 2.0 * (double) k.alpha.size();
    std::printf("  state %s, %d blocks at once %s, coreset keeps %d of %d (%d wrong)\n  preview %.1f us (%.0f GB/s), %d blocks %.1f us, coreset %.1f us\n",
                kept ? "untouched" : "CHANGED", B, same ? "bitwise the lone ones" : "DIFFER", (int) std::count(keep.begin(), keep.end(), 1), k.E, wrong,
                us, bytes / us / 1000.0, B, us3, usc);
    ok = ok && kept && same && wrong == 0;
    std::printf("  %s\n", ok ? "ok" : "FAILED");
    return ok;
}

template <class V>
void read(std::FILE* f, std::vector<V>& v, size_t n) {
    v.resize(n);
    if (std::fread(v.data(), sizeof(V), n, f) != n) {
        std::fprintf(stderr, "short case file\n");
        std::exit(2);
    }
}

}  // namespace

int main(int argc, char** argv) {
    int devices = 0, bad = 0;
    if (cudaGetDeviceCount(&devices) != cudaSuccess || devices == 0) {
        std::printf("no GPU: skipped\n");
        return 77;
    }
    for (int T : {2, 5, 8, 16}) bad += !run(random_case(T, 100u + (unsigned) T), "random");
    if (argc > 1) {
        std::FILE* f = std::fopen(argv[1], "rb");
        int32_t n = 0;
        if (!f || std::fread(&n, 4, 1, f) != 1) {
            std::fprintf(stderr, "cannot read %s\n", argv[1]);
            return 2;
        }
        for (int c = 0; c < n; ++c) {
            Case k;
            int32_t d[7];
            if (std::fread(d, 4, 7, f) != 7 || std::fread(&k.top_p, 4, 1, f) != 1) return 2;
            k.T = d[0]; k.C = d[1]; k.H = d[2]; k.hk = d[3]; k.hv = d[4]; k.E = d[5]; k.K = d[6];
            const size_t T = (size_t) k.T, C = (size_t) k.C, H = (size_t) k.H, hv = (size_t) k.hv;
            read(f, k.state, S * hv * S + C * 3); read(f, k.qkv, T * C); read(f, k.conv, C * 4); read(f, k.right, C * 3);
            read(f, k.x, T * H); read(f, k.alpha, hv * H); read(f, k.dt, hv); read(f, k.ssm_a, hv); read(f, k.z, T * hv * S);
            read(f, k.gamma, S); read(f, k.scale, hv); read(f, k.bias, hv); read(f, k.c, hv); read(f, k.want, T * hv * S);
            read(f, k.logits, T * ((size_t) k.E + 1)); read(f, k.masked, T * ((size_t) k.E + 1));
            bad += !run(k, "checkpoint layer");
        }
        std::fclose(f);
    }
    held.clear();
    std::printf("%s\n", bad ? "FAILED" : "all ok");
    return bad ? 1 : 0;
}
