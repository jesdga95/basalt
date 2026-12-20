// tests/kernels/hadamard_fold_parity.cu - the Hadamard fold (signs D + the normalized 1024-block Walsh-Hadamard H) against
// a double CPU reference built from the explicit Sylvester matrix S[k][n] = (-1)^popcount(k&n). Forward = D then H;
// inverse = H then D. GPU (GPU, synthetic, no model); exit 77 without a GPU.
#include "basalt/kernels/hadamard_fold.hpp"

#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <random>
#include <vector>

namespace {
int fails = 0;

// parity of popcount, the sign of S[k][n]
static inline int sgn_of(uint32_t k, uint32_t n) {
    uint32_t p = k & n;
    p ^= p >> 16; p ^= p >> 8; p ^= p >> 4; p ^= p >> 2; p ^= p >> 1;
    return (p & 1) ? -1 : 1;
}

void ref_fold(const std::vector<float>& x, const std::vector<int8_t>& sign, int cols, int block, bool inverse,
              std::vector<double>& out) {
    const int nb = cols / block;
    const double scale = 1.0 / std::sqrt((double) block);
    out.assign((size_t) x.size(), 0.0);
    for (int t = 0; t < (int) (x.size() / cols); ++t) {
        for (int b = 0; b < nb; ++b) {
            const float* xr = &x[(size_t) t * cols + (size_t) b * block];
            const int8_t* sr = &sign[(size_t) b * block];
            // y = sign*x (forward) or x (inverse, sign applied after)
            std::vector<double> y(block);
            for (int j = 0; j < block; ++j) y[j] = inverse ? (double) xr[j] : (double) xr[j] * (double) sr[j];
            for (int k = 0; k < block; ++k) {
                double sum = 0;
                for (int n = 0; n < block; ++n) sum += (double) sgn_of((uint32_t) k, (uint32_t) n) * y[n];
                double v = sum * scale;
                if (inverse) v *= (double) sr[k];
                out[(size_t) t * cols + (size_t) b * block + k] = v;
            }
        }
    }
}

void run(int cols, int block, int T, bool inverse, const char* name) {
    std::mt19937 rng(11);
    std::normal_distribution<float> nd;
    std::vector<float> x((size_t) T * cols);
    for (auto& v : x) v = nd(rng);
    std::vector<int8_t> sign((size_t) cols);
    for (auto& s : sign) s = (rng() & 1) ? 1 : -1;

    float *d_x, *d_sign, *d_out;
    cudaMalloc(&d_x, x.size() * sizeof(float));
    cudaMalloc(&d_sign, sign.size());
    cudaMalloc(&d_out, x.size() * sizeof(float));
    cudaMemcpy(d_x, x.data(), x.size() * sizeof(float), cudaMemcpyHostToDevice);
    cudaMemcpy(d_sign, sign.data(), sign.size(), cudaMemcpyHostToDevice);
    basalt::kernels::hadamard_fold(d_x, (const int8_t*) d_sign, cols, block, T, inverse, d_out, 0);
    std::vector<float> got((size_t) T * cols);
    cudaMemcpy(got.data(), d_out, got.size() * sizeof(float), cudaMemcpyDeviceToHost);
    cudaFree(d_x); cudaFree(d_sign); cudaFree(d_out);

    std::vector<double> ref;
    ref_fold(x, sign, cols, block, inverse, ref);
    double amax = 0, rmax = 0;
    for (size_t i = 0; i < got.size(); ++i) {
        amax = std::max(amax, std::fabs((double) got[i] - ref[i]));
        rmax = std::max(rmax, std::fabs(ref[i]));
    }
    const double rel = amax / std::max(rmax, 1e-9);
    const bool ok = rel < 1e-4;
    std::printf("%-28s max|err| %.3g  max|ref| %.3g  rel %.3g%s\n", name, amax, rmax, rel, ok ? "" : "  FAIL");
    if (!ok) ++fails;
}

// the fused fold with the v-perm against a CPU gather (tiled [hd, nk, rep] to grouped [hd, rep, nk]: the grouped
// position c takes the tiled element (h, k, r) at h + hd*k + hd*nk*r) followed by the CPU fold reference
void run_perm(int cols, int block, int T, int hd, int nk, int rep, const char* name) {
    std::mt19937 rng(23);
    std::normal_distribution<float> nd;
    std::vector<float> x((size_t) T * cols);
    for (auto& v : x) v = nd(rng);
    std::vector<int8_t> sign((size_t) cols);
    for (auto& s : sign) s = (rng() & 1) ? 1 : -1;

    std::vector<float> gathered((size_t) T * cols);
    for (int t = 0; t < T; ++t)
        for (int c = 0; c < cols; ++c) {
            const int h = c % hd, r = (c / hd) % rep, k = c / (hd * rep);
            gathered[(size_t) t * cols + c] = x[(size_t) t * cols + h + hd * k + hd * nk * r];
        }

    float *d_x, *d_sign, *d_out;
    cudaMalloc(&d_x, x.size() * sizeof(float));
    cudaMalloc(&d_sign, sign.size());
    cudaMalloc(&d_out, x.size() * sizeof(float));
    cudaMemcpy(d_x, x.data(), x.size() * sizeof(float), cudaMemcpyHostToDevice);
    cudaMemcpy(d_sign, sign.data(), sign.size(), cudaMemcpyHostToDevice);
    basalt::kernels::hadamard_fold_perm(d_x, (const int8_t*) d_sign, cols, block, T, hd, nk, rep, d_out, 0);
    std::vector<float> got((size_t) T * cols);
    cudaMemcpy(got.data(), d_out, got.size() * sizeof(float), cudaMemcpyDeviceToHost);
    cudaFree(d_x); cudaFree(d_sign); cudaFree(d_out);

    std::vector<double> ref;
    ref_fold(gathered, sign, cols, block, false, ref);
    double amax = 0, rmax = 0;
    for (size_t i = 0; i < got.size(); ++i) {
        amax = std::max(amax, std::fabs((double) got[i] - ref[i]));
        rmax = std::max(rmax, std::fabs(ref[i]));
    }
    const double rel = amax / std::max(rmax, 1e-9);
    const bool ok = rel < 1e-4;
    std::printf("%-28s max|err| %.3g  max|ref| %.3g  rel %.3g%s\n", name, amax, rmax, rel, ok ? "" : "  FAIL");
    if (!ok) ++fails;
}
}  // namespace

int main() {
    int n = 0;
    if (cudaGetDeviceCount(&n) != cudaSuccess || n == 0) return 77;
    const int block = 1024;
    run(5120, block, 3, false, "fold D-then-H 5120");
    run(5120, block, 3, true, "inverse H-then-D 5120");
    run(6144, block, 2, false, "fold D-then-H 6144");
    run(17408, block, 2, false, "fold D-then-H 17408");
    run_perm(6144, block, 2, 128, 16, 3, "fold+perm 6144 (128,16,3)");
    std::printf("%s\n", fails ? "FAILED" : "all passed");
    return fails ? 1 : 0;
}