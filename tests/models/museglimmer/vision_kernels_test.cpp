// tests/models/museglimmer/vision_kernels_test.cpp - the vision tower's position resampling and its video pool against host
// references, on non-square patch grids, without a pack: launch_embed reads the position table at the reference's
// coordinates (a window-order permutation of the rows, a gh != gw grid, and the transposed reading differs), and
// launch_post_pool_shuffle's LayerNorm, pool x pool average and 2 x 2 shuffle land each value in its place within one bf16
// step of a double reference. Window and frame attention agree with a double reference across key and query tiles.
// Exits 77 without a GPU.
#include "models/museglimmer/vision/kernels.hpp"

#include <cuda_fp16.h>
#include <cuda_runtime.h>

#include <algorithm>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <numeric>
#include <random>
#include <vector>

namespace {

using namespace basalt::models::museglimmer::vision;

int failures = 0;

void check(bool ok, const char* what) {
    std::printf("%s %s\n", ok ? "ok  " : "FAIL", what);
    if (!ok) ++failures;
}

#define CU(x)                                                                                  \
    do {                                                                                       \
        if ((x) != cudaSuccess) {                                                              \
            std::printf("FAIL %s: %s\n", #x, cudaGetErrorString(cudaGetLastError()));          \
            std::exit(1);                                                                      \
        }                                                                                      \
    } while (0)

template <class T>
T* upload(const std::vector<T>& h) {
    T* d = nullptr;
    CU(cudaMalloc(&d, h.size() * sizeof(T)));
    CU(cudaMemcpy(d, h.data(), h.size() * sizeof(T), cudaMemcpyHostToDevice));
    return d;
}

template <class T>
std::vector<T> download(const T* d, size_t n) {
    std::vector<T> h(n);
    CU(cudaMemcpy(h.data(), d, n * sizeof(T), cudaMemcpyDeviceToHost));
    return h;
}

float bf16_to_float(uint16_t b) {
    const uint32_t u = (uint32_t) b << 16;
    float f;
    std::memcpy(&f, &u, 4);
    return f;
}

// grid_sample's bilinear taps (align_corners false, zero padding) of output index i of `size` over a table side of `side`
void taps(int i, int size, int side, int t[2], double w[2]) {
    const double src = ((double) i + 0.5) * side / size - 0.5, fl = std::floor(src);
    for (int o = 0; o < 2; ++o) {
        const int raw = (int) fl + o;
        w[o] = std::max(1.0 - std::fabs(src - fl - o), 0.0) * (raw >= 0 && raw <= side - 1 ? 1.0 : 0.0);
        t[o] = std::min(std::max(raw, 0), side - 1);
    }
}

void layernorm(std::vector<double>& row, const std::vector<float>& w, const std::vector<float>& b, double eps) {
    const size_t W = row.size();
    double mean = 0, var = 0;
    for (double v : row) mean += v;
    mean /= (double) W;
    for (double v : row) var += (v - mean) * (v - mean);
    const double inv = 1.0 / std::sqrt(var / (double) W + eps);
    for (size_t c = 0; c < W; ++c) row[c] = (row[c] - mean) * inv * w[c] + b[c];
}

// The reference's position row for raster patch r of a gh x gw frame. HF's MuseGlimmerVisionEmbeddings passes the grid as
// (t, w, h) to its interpolation helper, so raster index r reads table row (r / gh) resampled over gw and column (r % gh)
// over gh; `transposed` is the other reading (row r / gw over gh, column r % gw over gw).
std::vector<double> position(const std::vector<float>& table, int grid, int W, int gh, int gw, int r, bool transposed) {
    int ta[2], tb[2];
    double wa[2], wb[2];
    if (!transposed) {
        taps(r / gh, gw, grid, ta, wa);
        taps(r % gh, gh, grid, tb, wb);
    } else {
        taps(r / gw, gh, grid, ta, wa);
        taps(r % gw, gw, grid, tb, wb);
    }
    std::vector<double> p(W, 0.0);
    for (int u = 0; u < 2; ++u)
        for (int v = 0; v < 2; ++v)
            for (int c = 0; c < W; ++c) p[c] += (double) table[((size_t) ta[u] * grid + tb[v]) * W + c] * (wa[u] * wb[v]);
    return p;
}

void embed_case(int gh, int gw) {
    constexpr int grid = 32, W = 96;
    constexpr float eps = 1e-6f;
    const int n = gh * gw;
    std::mt19937 rng(11u + (unsigned) (gh * 64 + gw));
    std::normal_distribution<float> nd(0.f, 1.f);
    std::vector<float> e((size_t) n * W), table((size_t) grid * grid * W), w(W), b(W);
    for (float& v : e) v = 0.1f * nd(rng);
    for (float& v : table) v = nd(rng);
    for (float& v : w) v = 1.f + 0.1f * nd(rng);
    for (float& v : b) v = 0.1f * nd(rng);
    std::vector<int32_t> order(n);
    std::iota(order.begin(), order.end(), 0);
    std::shuffle(order.begin(), order.end(), rng);   // rows in some window order, each naming its raster patch
    float *de = upload(e), *dt = upload(table), *dw = upload(w), *db = upload(b), *dx = nullptr;
    int32_t* dord = upload(order);
    CU(cudaMalloc(&dx, (size_t) n * W * 4));
    launch_embed(de, dord, dt, grid, dw, db, dx, n, W, gh, gw, eps, nullptr);
    CU(cudaDeviceSynchronize());
    const std::vector<float> x = download(dx, (size_t) n * W);
    double worst = 0, worst_other = 0;
    for (int i = 0; i < n; ++i) {
        const int r = order[i];
        for (int pass = 0; pass < 2; ++pass) {
            std::vector<double> row = position(table, grid, W, gh, gw, r, pass == 1);
            for (int c = 0; c < W; ++c) row[c] += e[(size_t) r * W + c];
            layernorm(row, w, b, eps);
            for (int c = 0; c < W; ++c) {
                const double d = std::fabs(row[c] - (double) x[(size_t) i * W + c]);
                (pass == 0 ? worst : worst_other) = std::max(pass == 0 ? worst : worst_other, d);
            }
        }
    }
    char what[160];
    std::snprintf(what, sizeof what, "position rows of a %d x %d grid in window order: max |diff| %.2e from the reference's reading",
                  gh, gw, worst);
    check(worst < 1e-4, what);
    std::snprintf(what, sizeof what, "the transposed reading is %.2e away, so the test tells the two apart", worst_other);
    if (gh != gw) check(worst_other > 1e-2, what);
    cudaFree(de), cudaFree(dt), cudaFree(dw), cudaFree(db), cudaFree(dx), cudaFree(dord);
}

void pool_case(int gh, int gw, int pool) {
    constexpr int W = 160;
    constexpr float eps = 1e-6f;
    const int n = gh * gw, ph = gh / pool, pw = gw / pool, cells = ph * pw / 4;
    std::mt19937 rng(7u + (unsigned) (gh * 64 + gw * 4 + pool));
    std::normal_distribution<float> nd(0.f, 1.f);
    std::vector<float> x((size_t) n * W), w(W), b(W);
    for (float& v : x) v = 2.f * nd(rng) + 0.5f;
    for (float& v : w) v = 1.f + 0.2f * nd(rng);
    for (float& v : b) v = 0.2f * nd(rng);
    std::vector<int32_t> at(n);   // raster patch r's row in the window order
    std::iota(at.begin(), at.end(), 0);
    std::shuffle(at.begin(), at.end(), rng);
    float *dx = upload(x), *dw = upload(w), *db = upload(b);
    int32_t* dat = upload(at);
    uint16_t* dy = nullptr;
    CU(cudaMalloc(&dy, (size_t) cells * 4 * W * 2));
    CU(cudaMemset(dy, 0xff, (size_t) cells * 4 * W * 2));
    launch_post_pool_shuffle(dx, dat, dw, db, gh, gw, pool, W, eps, dy, nullptr);
    CU(cudaDeviceSynchronize());
    const std::vector<uint16_t> y = download(dy, (size_t) cells * 4 * W);
    size_t exact = 0, bad = 0;
    for (int pr = 0; pr < ph; ++pr)
        for (int pc = 0; pc < pw; ++pc) {
            std::vector<double> acc(W, 0.0);
            for (int dy = 0; dy < pool; ++dy)
                for (int dx = 0; dx < pool; ++dx) {
                    const int r = (pr * pool + dy) * gw + pc * pool + dx;
                    std::vector<double> row(x.begin() + (size_t) at[r] * W, x.begin() + (size_t) (at[r] + 1) * W);
                    layernorm(row, w, b, eps);
                    for (int c = 0; c < W; ++c) acc[c] += row[c];
                }
            const int m = (pr / 2) * (pw / 2) + pc / 2, q = (pr % 2) * 2 + pc % 2;
            for (int c = 0; c < W; ++c) {
                const double ref = acc[c] / (pool * pool);
                const float got = bf16_to_float(y[(size_t) m * 4 * W + (size_t) c * 4 + q]);
                const double step = std::ldexp(1.0, std::ilogb(std::max(std::fabs(ref), 1e-30)) - 7);   // one bf16 step at ref
                if (std::fabs(got - ref) <= 0.5 * step) ++exact;
                else if (!(std::fabs(got - ref) <= step)) ++bad;   // NaN fails too
            }
        }
    char what[200];
    std::snprintf(what, sizeof what,
                  "%d x %d grid, pool %d: %d merged rows of 4 x %d, every value in its place within one bf16 step of the double "
                  "reference (%zu of %zu rounded to nearest)",
                  gh, gw, pool, cells, W, exact, (size_t) cells * 4 * W);
    check(bad == 0, what);
    cudaFree(dx), cudaFree(dw), cudaFree(db), cudaFree(dat), cudaFree(dy);
}

// Concatenate unequal key ranges. Moving a query between blocks or launches must leave its result unchanged.
void attention_case(int heads, const std::vector<int>& lengths) {
    constexpr int D = 96;
    const int n = std::accumulate(lengths.begin(), lengths.end(), 0), width = heads * D;
    const size_t count = (size_t) n * width;
    std::mt19937 rng(834);
    auto samples = [&]() {
        std::vector<uint16_t> bits(count);
        for (auto& x : bits) {
            const __half_raw h = __float2half_rn(((int) (rng() % 257) - 128) / 64.f);
            x = h.x;
        }
        return bits;
    };
    const auto q = samples(), k = samples(), v = samples();
    auto *dq = upload(q), *dk = upload(k), *dv = upload(v);
    float* out = nullptr;
    CU(cudaMalloc(&out, count * sizeof(float)));
    auto run = [&](int step) {
        std::vector<AttnBlock> table;
        int begin = 0;
        for (int len : lengths) {
            const int end = begin + len;
            for (int t = begin; t < end; t += step) table.push_back({t, std::min(t + step, end), begin, end});
            begin = end;
        }
        auto* tab = upload(table);
        CU(cudaMemset(out, step == 64 ? 0xff : 0, count * sizeof(float)));
        const int split = step == 64 ? (int) table.size() : 1;
        for (int i = 0; i < (int) table.size(); i += split)
            launch_attention(dq, dk, dv, tab + i, std::min(split, (int) table.size() - i), n, heads, out, nullptr);
        const auto result = download(out, count);
        CU(cudaFree(tab));
        return result;
    };
    const auto y = run(64), sliced = run(37);
    check(std::memcmp(y.data(), sliced.data(), count * sizeof(float)) == 0, "attention: query slicing is bitwise identical");
    CU(cudaFree(dq));
    CU(cudaFree(dk));
    CU(cudaFree(dv));
    CU(cudaFree(out));

    auto value = [](uint16_t x) { return (double) __half2float(__half(__half_raw{x})); };
    double err = 0, norm = 0;
    int begin = 0;
    for (int len : lengths) {
        for (int r : {0, len / 2, len - 1}) {
            for (int h = 0; h < heads; ++h) {
                const size_t offset = ((size_t) h * n + begin) * D;
                std::vector<double> scores(len);
                for (int j = 0; j < len; ++j) {
                    double dot = 0;
                    for (int d = 0; d < D; ++d)
                        dot += value(q[offset + r * D + d]) * value(k[offset + j * D + d]);
                    scores[j] = dot / std::sqrt((double) D);
                }
                const double mx = *std::max_element(scores.begin(), scores.end());
                double sum = 0;
                for (double& a : scores) {
                    a = std::exp(a - mx);
                    sum += a;
                }
                for (int d = 0; d < D; ++d) {
                    double ref = 0;
                    for (int j = 0; j < len; ++j) ref += scores[j] * value(v[offset + j * D + d]);
                    ref /= sum;
                    const double diff = y[(size_t) (begin + r) * width + h * D + d] - ref;
                    err += diff * diff;
                    norm += ref * ref;
                }
            }
        }
        begin += len;
    }
    std::printf("attention, %d heads, %d rows: relative L2 %.6g\n", heads, n, std::sqrt(err / norm));
    check(std::sqrt(err / norm) < 1e-3, "attention: fp16 windows and frames match double");
}

}  // namespace

int main() {
    int devices = 0;
    if (cudaGetDeviceCount(&devices) != cudaSuccess || devices == 0) {
        std::printf("skip: no GPU\n");
        return 77;
    }
    attention_case(3, {1, 63, 64, 65, 129});
    attention_case(16, {1024, 128, 1152});
    embed_case(8, 4);
    embed_case(6, 20);
    embed_case(24, 24);
    pool_case(8, 4, 2);    // a video group: 4 x 2 pooled patches, 2 x 1 merged rows
    {
        constexpr int width = 8960, count = width * 3;
        std::vector<float> x(count), bias(width);
        for (int i = 0; i < count; ++i) x[i] = (i % 73 - 36) / 12.f;
        for (int i = 0; i < width; ++i) bias[i] = (i % 31 - 15) / 16.f;
        float *dx = upload(x), *db = upload(bias);
        uint16_t* out = upload(std::vector<uint16_t>(count));
        launch_gelu_bf16(dx, out, count, nullptr, db, width);
        const auto got = download(out, count);
        double abs_max = 0, rel_max = 0;
        for (int i = 0; i < count; ++i) {
            x[i] += bias[i % width];
            const double ref = 0.5 * x[i] * std::erfc(-x[i] / std::sqrt(2.0));
            const double err = std::abs(bf16_to_float(got[i]) - ref);
            abs_max = std::max(abs_max, err);
            rel_max = std::max(rel_max, err / std::max(1e-5, std::abs(ref)));
        }
        std::printf("bias GELU vs double: max abs %g, max rel %g\n", abs_max, rel_max);
        check(abs_max < .009 && rel_max < .006, "GGUF vision bias and GELU");
        CU(cudaMemcpy(dx, x.data(), count * 4, cudaMemcpyHostToDevice));
        for (int j = 0; j < 3; ++j) launch_gelu_bf16(dx + j * width, out + j * width, width, nullptr);
        check(got == download(out, count), "biased rows match single-row GELU on bias-added input");
        cudaFree(dx);
        cudaFree(db);
        cudaFree(out);
    }
    pool_case(12, 20, 2);
    pool_case(4, 6, 1);    // a picture: no pooling, the shuffle alone
    std::printf("%s\n", failures ? "FAILED" : "all ok");
    return failures ? 1 : 0;
}
