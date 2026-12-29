// Both native INT8 layouts, the chunk boundary, summary selection, and a single-row replay.
// First keys and values constant across channels with a unit query; then random codes, scales and queries, with the
// relative bias and the sink (Inkling 2) or the output gate (Muse Glimmer).
#include "basalt/kernels/zha.hpp"
#include <cuda_fp16.h>
#include <cuda_runtime.h>
#include <algorithm>
#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <random>
#include <vector>

using namespace basalt;
namespace {
void check(cudaError_t e) {
    if (e != cudaSuccess) {
        std::fprintf(stderr, "%s\n", cudaGetErrorString(e));
        std::exit(1);
    }
}
constexpr int n = 2176;
int code(int t, int h, bool v) { return v ? (t * 3 + h) % 11 - 5 : (t / 64 + h) % 7 + t % 2; }

double reference(int pos, int h) {
    // A unit query on channel zero. Each full chunk's key mean is its first key plus 1/2.
    const int far = std::max(0, (pos + 1 - 1024) / 64);
    double sum = 0, mass = 0;
    for (int first = 0; first < far; first += 16) {
        int best = first;
        for (int c = first; c < std::min(far, first + 16); ++c)
            if (code(64*c,h,false) > code(64*best,h,false)) best = c;
        for (int c = first; c < std::min(far, first + 16); ++c)
            for (int t = 64*c; t < 64*c+64; ++t) {
                const double w = std::exp(c == best ? double(code(t,h,false)) : code(c*64,h,false) + 0.5);
                sum += w * code(t,h,true);
                mass += w;
            }
    }
    for (int t = far * 64; t <= pos; ++t) {
        const double w = std::exp(double(code(t,h,false)));
        sum += w * code(t,h,true);
        mass += w;
    }
    return sum / mass;
}
bool run(bool ink) {
    const int heads = ink ? 8 : 2, qh = ink ? 24 : 32;
    const int row = zha::row_bytes(ink, heads), step = zha::summary_step(heads);
    zha::Cache cache;
    std::string err;
    if (!cache.init(ink, heads, 1, 1, n, UINT64_MAX, err)) return false;
    uint8_t* pool;
    check(cudaMalloc(&pool, 2 * n * step));
    auto& a = cache.bind(0, pool, pool + n * step, step);
    std::vector<uint8_t> bytes(row * n);
    for (int v = 0; v < 2; ++v) {
        for (int t = 0; t < n; ++t)
            for (int h = 0; h < heads; ++h) {
                uint8_t* p = bytes.data() + t * row;
                std::fill_n(p + h * (ink ? 144 : 128), 128, uint8_t(code(t,h,v != 0)));
                int scale = ink ? h * 144 + 128 : heads * 128 + h * 4;
                p[scale+1] = p[scale+3] = 0x3c;   // fp16 1
            }
        check(cudaMemcpy2D(v ? a.v : a.k, a.stride, bytes.data(), row, row, n, cudaMemcpyDefault));
    }
    constexpr int rows = 128;
    std::vector<float> q(rows * qh * 128);
    for (size_t i = 0; i < q.size(); i += 128) q[i] = 1;
    int pos[rows];
    for (int i = 0; i < rows; ++i) pos[i] = n - rows + i;
    int* dp;
    float *dq, *out;
    check(cudaMalloc(&dp, sizeof pos));
    check(cudaMalloc(&dq, q.size() * sizeof(float)));
    check(cudaMalloc(&out, q.size() * sizeof(float)));
    check(cudaMemcpy(dp, pos, sizeof pos, cudaMemcpyHostToDevice));
    check(cudaMemcpy(dq, q.data(), q.size() * sizeof(float), cudaMemcpyHostToDevice));
    cache.rebuild(n - rows, nullptr);
    zha::attend(a, {dp, dq, qh, 1.f, out}, rows, nullptr);
    check(cudaMemcpy(q.data(), out, q.size() * sizeof(float), cudaMemcpyDeviceToHost));
    double worst = 0;
    for (int i = 0; i < rows; ++i)
        for (int j = 0; j < qh; ++j) {
            const double expected = reference(pos[i], j / (qh / heads));
            for (int d = 0; d < 128; ++d) {
                const double diff = std::abs(q[(i * qh + j) * 128 + d] - expected);
                if (!std::isfinite(diff)) return false;
                worst = std::max(worst, diff);
            }
        }
    zha::attend(a, {dp + rows - 1, dq, qh, 1.f, out}, 1, nullptr);
    std::vector<float> last(qh * 128);
    check(cudaMemcpy(last.data(), out, last.size() * sizeof(float), cudaMemcpyDeviceToHost));
    check(cudaFree(dp)); check(cudaFree(dq)); check(cudaFree(out)); check(cudaFree(pool));
    std::printf("%s max absolute error %.8g\n", ink ? "inkling2" : "museglimmer", worst);
    return worst < 1e-5 && std::equal(last.begin(), last.end(), q.end() - last.size());
}
template <class T> T* upload(const std::vector<T>& v) {
    T* d = nullptr;
    check(cudaMalloc(&d, v.size() * sizeof(T)));
    check(cudaMemcpy(d, v.data(), v.size() * sizeof(T), cudaMemcpyHostToDevice));
    return d;
}
bool run_random(bool ink) {
    constexpr int S = 128, rows = 128;
    const int heads = ink ? 8 : 2, qh = ink ? 24 : 32;
    const int row = zha::row_bytes(ink, heads), step = zha::summary_step(heads);
    std::mt19937 rng(ink ? 5 : 3);
    zha::Cache cache;
    std::string err;
    if (!cache.init(ink, heads, 1, 1, n, UINT64_MAX, err)) return false;
    uint8_t* pool;
    check(cudaMalloc(&pool, 2 * n * step));
    auto& a = cache.bind(0, pool, pool + n * step, step);
    std::vector<float> kv[2], mean[2];   // the values the codes and scales stand for, and each chunk's FP16 mean
    for (int v = 0; v < 2; ++v) {
        std::vector<uint8_t> bytes(row * n);
        kv[v].resize((size_t) n * heads * S);
        for (int t = 0; t < n; ++t)
            for (int h = 0; h < heads; ++h) {
                uint8_t* p = bytes.data() + t * row;
                auto* codes = reinterpret_cast<int8_t*>(p + h * (ink ? 144 : S));
                auto* scale = reinterpret_cast<__half*>(p + (ink ? h * 144 + S : heads * S + h * 4));
                for (int g = 0; g < 2; ++g) scale[g] = __float2half(float(1 + rng() % 31) / 1024.f);
                for (int d = 0; d < S; ++d) {
                    codes[d] = (int8_t) (int(rng() % 255) - 127);
                    kv[v][((size_t) t * heads + h) * S + d] = codes[d] * __half2float(scale[d / 64]);
                }
            }
        check(cudaMemcpy2D(v ? a.v : a.k, a.stride, bytes.data(), row, row, n, cudaMemcpyDefault));
        mean[v].resize((size_t) (n / 64) * heads * S);
        for (int c = 0; c < n / 64; ++c)
            for (int i = 0; i < heads * S; ++i) {
                double m = 0;
                for (int t = 0; t < 64; ++t) m += kv[v][(size_t) (c * 64 + t) * heads * S + i];
                mean[v][(size_t) c * heads * S + i] = __half2float(__float2half(float(m / 64)));
            }
    }
    const auto randn = [&](size_t count, float sd) {
        std::vector<float> v(count);
        for (float& x : v) x = sd * 3.4641f * (float(rng() >> 8) / 16777216.f - 0.5f);   // the same with every library
        return v;
    };
    const std::vector<float> q = randn((size_t) rows * qh * S, 0.1f), rel = randn((size_t) rows * qh * 16, 0.5f),
                             table = randn(16 * 1024, 0.5f), sink = randn((size_t) rows * qh, 2.f),
                             gate = randn((size_t) rows * qh * S, 1.f);
    std::vector<int> pos(rows);
    for (int i = 0; i < rows; ++i) pos[i] = n - rows + i;
    int* dp = upload(pos);
    float *dq = upload(q), *drel = upload(rel), *dtable = upload(table), *dsink = upload(sink), *dgate = upload(gate);
    float* out = upload(q);
    zha::Query query{dp, dq, qh, 1.f, out};
    if (ink) { query.rel = drel; query.table = dtable; query.sink = dsink; }
    else { query.gate = dgate; query.ld = qh * S; }
    cache.rebuild(n - rows, nullptr);
    zha::attend(a, query, rows, nullptr);
    std::vector<float> got(q.size());
    check(cudaMemcpy(got.data(), out, got.size() * sizeof(float), cudaMemcpyDeviceToHost));
    double worst = 0;
    for (int i = 0; i < rows; ++i)
        for (int j = 0; j < qh; ++j) {
            const int h = j / (qh / heads), far = std::max(0, (pos[i] + 1 - 1024) / 64);
            const float* query_row = q.data() + (size_t) (i * qh + j) * S;
            const auto at = [&](const std::vector<float>& m, int t) { return m.data() + ((size_t) t * heads + h) * S; };
            const auto dot = [&](const float* x) {
                double s = 0;
                for (int d = 0; d < S; ++d) s += double(query_row[d]) * x[d];
                return s;
            };
            double sum[S] = {}, mass = 0;
            const auto push = [&](double score, const float* x, double count) {
                const double w = count * std::exp(score);
                for (int d = 0; x && d < S; ++d) sum[d] += w * x[d];
                mass += w;
            };
            for (int first = 0; first < far; first += 16) {
                const int last = std::min(far, first + 16);
                int best = first;
                for (int c = first; c < last; ++c)
                    if (dot(at(mean[0], c)) > dot(at(mean[0], best))) best = c;
                for (int c = first; c < last; ++c)
                    if (c != best) push(dot(at(mean[0], c)), at(mean[1], c), 64);
                for (int t = best * 64; t < best * 64 + 64; ++t) push(dot(at(kv[0], t)), at(kv[1], t), 1);
            }
            for (int t = far * 64; t <= pos[i]; ++t) {
                double score = dot(at(kv[0], t));
                if (ink && pos[i] - t < 1024)
                    for (int d = 0; d < 16; ++d)
                        score += double(rel[(size_t) (i * qh + j) * 16 + d]) * table[d * 1024 + pos[i] - t];
                push(score, at(kv[1], t), 1);
            }
            if (ink) push(sink[(size_t) i * qh + j], nullptr, 1);
            for (int d = 0; d < S; ++d) {
                const size_t idx = (size_t) (i * qh + j) * S + d;
                const double expected = sum[d] / mass / (ink ? 1.0 : 1.0 + std::exp(-double(gate[idx])));
                const double diff = std::abs(got[idx] - expected);
                if (!std::isfinite(diff)) return false;
                worst = std::max(worst, diff);
            }
        }
    for (void* p : {(void*) dp, (void*) dq, (void*) drel, (void*) dtable, (void*) dsink, (void*) dgate, (void*) out, (void*) pool})
        check(cudaFree(p));
    std::printf("%s, random rows, max absolute error %.8g\n", ink ? "inkling2" : "museglimmer", worst);
    return worst < 1e-4;
}
}  // namespace
int main() {
    int count = 0;
    if (cudaGetDeviceCount(&count) != cudaSuccess || !count) return 77;
    bool ok = true;
    for (const bool ink : {false, true}) {
        ok = run(ink) && ok;
        ok = run_random(ink) && ok;
    }
    std::printf("%s\n", ok ? "PASS" : "FAIL");
    return ok ? 0 : 1;
}
