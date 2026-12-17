// MiniCPM5 DSpark context injection: normalized keys and unmodified values without query heads.
#include "gqa_attn_parity.hpp"

#include <algorithm>

namespace {
using namespace gqa_attn_parity_test;
namespace k = basalt::kernels;
constexpr int T = 64, D = 128, Heads = 32, KvHeads = 2, K = KvHeads * D, Q = Heads * D;
constexpr int Cap = T + 2, Cells = Cap * K;
constexpr float Eps = 1e-6f, Theta = 5000000.f;

template<class V> V* upload(const std::vector<V>& values) {
    auto* dst = dev<V>(values.size());
    ck(cudaMemcpy(dst, values.data(), values.size() * sizeof(V), cudaMemcpyHostToDevice), "upload");
    return dst;
}

struct Cache {
    uint16_t *keys = nullptr, *values = nullptr;
    k::KvInt8 q8{};
    explicit Cache(bool quant) {
        if (quant) q8 = {dev<int8_t>(Cells), dev<int8_t>(Cells), dev<uint16_t>(Cells / 64), dev<uint16_t>(Cells / 64)};
        else {
            keys = dev<uint16_t>(Cells);
            values = dev<uint16_t>(Cells);
        }
    }
    Cache(const Cache&) = delete;
    Cache& operator=(const Cache&) = delete;
    ~Cache() {
        for (auto* p : {keys, values, q8.ks, q8.vs}) if (p) cudaFree(p);
        for (auto* p : {q8.k, q8.v}) if (p) cudaFree(p);
    }

    template<class F> void buffers(F visit) {
        if (q8.k) {
            visit(q8.k, Cells);
            visit(q8.v, Cells);
            visit(q8.ks, Cells / 64);
            visit(q8.vs, Cells / 64);
        } else {
            visit(keys, Cells);
            visit(values, Cells);
        }
    }
    void clear() {
        buffers([](auto* p, int n) { ck(cudaMemset(p, 0xa5, n * sizeof(*p)), "clear cache"); });
    }
    std::vector<std::vector<uint8_t>> snapshot() {
        std::vector<std::vector<uint8_t>> data;
        buffers([&](auto* p, int n) {
            auto& bytes = data.emplace_back(n * sizeof(*p));
            ck(cudaMemcpy(bytes.data(), p, bytes.size(), cudaMemcpyDeviceToHost), "read cache");
        });
        return data;
    }
};

int run(bool quant) {
    std::mt19937 rng(721);
    std::normal_distribution<float> nd(0.f, 0.5f);
    std::vector<float> q(T * Q), keys(T * K), values(T * K), norm(D);
    for (auto* a : {&q, &keys, &values, &norm}) for (auto& x : *a) x = nd(rng);
    std::fill_n(keys.begin(), D, 0.f);
    std::fill_n(values.begin(), 64, 0.f);
    std::vector<int32_t> pos(T * 3);
    for (int t = 0; t < T; ++t)
        std::fill_n(pos.begin() + 3 * t, 3, t < 32 ? t : 524288 - T + t);
    auto *dq = upload(q), *dk = upload(keys), *dv = upload(values), *dn = upload(norm), *out = dev<float>(T * Q);
    auto* dp = upload(pos);
    k::RopeSpec rope;
    rope.rot = D;
    rope.theta = rope.scaling.freq_base = Theta;
    Cache cache(quant);
    auto prepare = [&](int first, int count, bool only) {
        k::attn_qk_prepare(only ? nullptr : dq, dk + first * K, dv + first * K, only ? nullptr : dn, dn, Eps,
                           rope, dp + first * 3, count, only ? 0 : Heads, KvHeads, only ? nullptr : out,
                           cache.keys, cache.values, first + 1, nullptr, D, false, Cap, nullptr, cache.q8);
    };

    // Compare every stored bit, including both scales and the guard cells on either side.
    cache.clear();
    prepare(0, T, false);
    const auto baseline = cache.snapshot();
    int bad = 0;
    for (const auto& bytes : baseline) {
        const size_t guard = bytes.size() / Cap;
        for (size_t i = 0; i < guard; ++i)
            bad += bytes[i] != 0xa5 || bytes[bytes.size() - guard + i] != 0xa5;
    }
    for (int width : {1, 2, 3, 4, 5, 6, 7, 8, T}) {
        cache.clear();
        for (int first = 0; first < T; first += width) prepare(first, std::min(width, T - first), true);
        if (cache.snapshot() != baseline) {
            std::fprintf(stderr, "KV-only mismatch at width %d\n", width);
            ++bad;
        }
    }

    const auto data = cache.snapshot();
    auto read_half = [&](int buf, int index) {
        uint16_t bits;
        std::memcpy(&bits, data[buf].data() + index * sizeof(bits), sizeof(bits));
        return h2f(bits);
    };
    Err errors[2];
    double steps[2]{}, worst_ref[2]{}, worst_got[2]{};
    for (int base = 0; base < T * K; base += D) {
        double sum = 0;
        for (int i = 0; i < D; ++i) sum += double(keys[base + i]) * keys[base + i];
        const double inv = 1.0 / std::sqrt(sum / D + Eps);
        double ref[2][D];
        for (int i = 0; i < D / 2; ++i) {
            // The kernel's frequency table and angle are FP32, including at long positions.
            const double angle = float(pos[3 * (base / K)]) * float(std::pow(double(Theta), -2.0 * i / D));
            const double a = keys[base + i] * inv * norm[i];
            const double b = keys[base + i + D / 2] * inv * norm[i + D / 2];
            ref[0][i] = a * std::cos(angle) - b * std::sin(angle);
            ref[0][i + D / 2] = b * std::cos(angle) + a * std::sin(angle);
        }
        std::copy_n(values.data() + base, D, ref[1]);
        for (int kv = 0; kv < 2; ++kv) for (int g = 0; g < D; g += 64) {
            double peak = 0;
            for (int i = g; i < g + 64; ++i) peak = std::max(peak, std::abs(ref[kv][i]));
            const double scale = quant ? read_half(kv + 2, (K + base + g) / 64) : 0;
            if (quant) {
                const double expected = h2f(k::f16_from_f32(float(peak / 127)));
                bad += !std::isfinite(scale) || std::abs(scale - expected) > expected * 0.001;
            }
            for (int i = g; i < g + 64; ++i) {
                const int j = K + base + i;
                const double got = quant ? int8_t(data[kv][j]) * scale : read_half(kv, j);
                const double want = ref[kv][i];
                if (scale > 0) steps[kv] = std::max(steps[kv], std::abs(got - want) / scale);
                const double prev = errors[kv].rel;
                errors[kv].add(got, want);
                if (errors[kv].rel > prev) {
                    worst_ref[kv] = want;
                    worst_got[kv] = got;
                }
                const double tolerance = quant ? 0.501 * scale : 0.0005 * std::abs(want);
                bad += !std::isfinite(got) || std::abs(got - want) > tolerance + 2e-6;
            }
        }
    }
    std::printf("KV-only %s CPU max abs/rel K %.6g/%.6g V %.6g/%.6g failures %d\n", quant ? "int8" : "fp16",
                errors[0].abs, errors[0].rel, errors[1].abs, errors[1].rel, bad);
    if (quant)
        std::printf("INT8 max error in steps K %.6g V %.6g, worst relative errors at K %.6g -> %.6g V %.6g -> %.6g\n",
                    steps[0], steps[1], worst_ref[0], worst_got[0], worst_ref[1], worst_got[1]);
    for (auto* p : {dq, dk, dv, dn, out}) cudaFree(p);
    cudaFree(dp);
    return bad;
}
}  // namespace

int main() {
    int n = 0;
    if (cudaGetDeviceCount(&n) != cudaSuccess || !n) return 77;
    const int fp16 = run(false);
    return (fp16 + run(true)) != 0;
}
