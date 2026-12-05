// prefill_width_test - a token's dense prompt product must not depend on how many rows share the launch (#132).
//
// The prompt path's non-MMQ dense products go through Gemm::f16 / Gemm::bf16, whose cuBLAS call takes the chunk's row
// count T as part of the problem shape.  CONTRIBUTING ("What every change must include", item 1) says a token's output
// must not depend on the batch or window width, so this test runs a chunk at the width the prompt path uses for a full
// window (512 rows), then runs the same token rows again in narrower batches (37, 64, 300, 511 rows, row r placed at
// (r + 7) % w as in the issue's measurement), and compares every FP32 value bit for bit.  It also runs the rows inside a
// wider batch (700 rows, rows 0..511 unchanged) because a prompt chunk can be wider than one window, and in one wider
// than every width the plan probes (16241 rows, a long prompt's chunk), which a fixed K split may have to run in slices.
//
// Geometries are the model's dense prompt products (gemm.hpp's callers): ssm_out / attn_output 2560 x 6144,
// attn_k / attn_v 512 x 2560, attn_gate 6144 x 2560 and the shared expert's gate/up 640 x 2560, and the 2048-wide
// model's narrow products (4 and 256 outputs over its four 2048-wide streams, 32 and 128 over one), on random FP16 and
// BF16 weights and activations.  A narrow product has no fast split-K 1 kernel, so it pins a fixed K split.  Exit 77 without a CUDA device.
#include "basalt/models/qwen4exp/prefill/gemm.hpp"

#include <cuda_fp16.h>
#include <cuda_runtime.h>

#include <cstdint>
#include <cstdio>
#include <cstring>
#include <string>
#include <vector>

namespace {

constexpr int64_t WIDE = 512;    // the width the prompt path reads a full window with
constexpr int64_t NARROW[] = {37, 64, 300, 511};
constexpr int64_t WIDER = 700;   // a chunk wider than the window
constexpr int64_t WIDEST = 16241; // a chunk wider than every probed width

// Deterministic values in [-1, 1), so every run of the test compares the same problem.
uint32_t rng = 12345u;
float next_value() {
    rng = rng * 1664525u + 1013904223u;
    return ((rng >> 8) & 0xFFFFFF) / 16777216.0f * 2.0f - 1.0f;
}

uint16_t to_f16(float v) {
    __half h = __float2half(v);
    uint16_t bits = 0;
    std::memcpy(&bits, &h, sizeof bits);
    return bits;
}

uint16_t to_bf16(float v) {
    uint32_t bits = 0;
    std::memcpy(&bits, &v, sizeof bits);
    return (uint16_t) (bits >> 16);   // truncation: any BF16 value is a valid input, exact rounding is not the point
}

struct Geometry {
    int64_t N, K;
    const char* name;
};

int failures = 0;

// Runs `batch_rows` rows placed as the callers of the product would, and compares the rows that also ran at WIDE.
void check_width(basalt::prefill::Gemm& gemm, bool bf16, const Geometry& g, int64_t batch_rows,
                 const std::vector<uint16_t>& weights, const std::vector<uint16_t>& wide_x,
                 const std::vector<float>& wide_y, uint16_t* x, float* y) {
    const int64_t N = g.N, K = g.K, ldy = N;
    // Narrow: row r of the wide problem sits at (r + 7) % batch_rows.  Wider: the first WIDE rows stay in place.
    std::vector<uint16_t> host_x((size_t) K * batch_rows);
    for (int64_t r = 0; r < batch_rows; r++) {
        const int64_t src = batch_rows <= WIDE ? (r + 7) % batch_rows : r;
        if (src >= WIDE) continue;
        std::memcpy(host_x.data() + (size_t) src * K, wide_x.data() + (size_t) r * K, (size_t) K * sizeof(uint16_t));
    }
    cudaMemcpy(x, host_x.data(), host_x.size() * sizeof(uint16_t), cudaMemcpyHostToDevice);
    cudaMemset(y, 0, (size_t) ldy * batch_rows * sizeof(float));
    if (bf16) gemm.bf16(x, weights.data(), y, batch_rows, N, K, ldy, 0.0f);
    else gemm.f16(x, weights.data(), y, batch_rows, N, K, ldy, 0.0f);
    cudaDeviceSynchronize();

    std::vector<float> got((size_t) ldy * batch_rows);
    cudaMemcpy(got.data(), y, got.size() * sizeof(float), cudaMemcpyDeviceToHost);

    const int64_t rows = batch_rows <= WIDE ? batch_rows : WIDE;
    int64_t differing_rows = 0, differing_values = 0;
    double worst = 0.0;
    for (int64_t r = 0; r < rows; r++) {
        const int64_t dst = batch_rows <= WIDE ? (r + 7) % batch_rows : r;
        int64_t row_diff = 0;
        for (int64_t c = 0; c < N; c++) {
            const float a = wide_y[(size_t) r * ldy + (size_t) c];
            const float b = got[(size_t) dst * ldy + (size_t) c];
            if (std::memcmp(&a, &b, sizeof(float)) != 0) {
                differing_values++;
                row_diff++;
                const double d = a > b ? (double) a - b : (double) b - a;
                if (d > worst) worst = d;
            }
        }
        if (row_diff) differing_rows++;
    }
    std::printf("  %-10s N=%lld K=%lld T=%lld vs %lld: differing rows %lld/%lld, values %lld/%lld, worst |diff| %.3g\n",
                g.name, (long long) N, (long long) K, (long long) WIDE, (long long) batch_rows,
                (long long) differing_rows, (long long) rows, (long long) differing_values,
                (long long) rows * N, worst);
    if (differing_values) failures++;
}

void run_geometry(basalt::prefill::Gemm& gemm, bool bf16, const Geometry& g) {
    const int64_t N = g.N, K = g.K, ldy = N;
    std::vector<uint16_t> weights((size_t) K * N), wide_x((size_t) K * WIDE);
    for (auto& v : weights) v = bf16 ? to_bf16(next_value()) : to_f16(next_value());
    for (auto& v : wide_x) v = bf16 ? to_bf16(next_value()) : to_f16(next_value());

    uint16_t* w = nullptr;
    uint16_t* x = nullptr;
    float* y = nullptr;
    cudaMalloc(&w, weights.size() * sizeof(uint16_t));
    cudaMalloc(&x, (size_t) K * WIDEST * sizeof(uint16_t));
    cudaMalloc(&y, (size_t) ldy * WIDEST * sizeof(float));
    cudaMemcpy(w, weights.data(), weights.size() * sizeof(uint16_t), cudaMemcpyHostToDevice);
    cudaMemcpy(x, wide_x.data(), wide_x.size() * sizeof(uint16_t), cudaMemcpyHostToDevice);

    cudaMemset(y, 0, (size_t) ldy * WIDE * sizeof(float));
    if (bf16) gemm.bf16(x, w, y, WIDE, N, K, ldy, 0.0f);
    else gemm.f16(x, w, y, WIDE, N, K, ldy, 0.0f);
    cudaDeviceSynchronize();
    std::vector<float> wide_y((size_t) ldy * WIDE);
    cudaMemcpy(wide_y.data(), y, wide_y.size() * sizeof(float), cudaMemcpyDeviceToHost);

    for (int64_t rows : NARROW) check_width(gemm, bf16, g, rows, weights, wide_x, wide_y, x, y);
    check_width(gemm, bf16, g, WIDER, weights, wide_x, wide_y, x, y);
    check_width(gemm, bf16, g, WIDEST, weights, wide_x, wide_y, x, y);

    cudaFree(w);
    cudaFree(x);
    cudaFree(y);
}

}  // namespace

int main(int argc, char** argv) {
    (void) argc;
    (void) argv;
    int devices = 0;
    if (cudaGetDeviceCount(&devices) != cudaSuccess || devices == 0) {
        std::printf("no CUDA device - skipped\n");
        return 77;
    }

    const Geometry geometries[] = {
        {2560, 6144, "ssm_out"}, {2560, 2560, "attn_kv"}, {6144, 2560, "attn_gate"}, {640, 2560, "shared_ff"},
        {4, 8192, "narrow_4"},   {256, 8192, "narrow_256"}, {32, 2048, "narrow_32"}, {128, 2048, "narrow_128"},
    };
    basalt::prefill::Gemm gemm;
    std::string err;
    if (!gemm.init(nullptr, 0, err)) {
        std::fprintf(stderr, "prefill width: %s\n", err.c_str());
        return 1;
    }
    for (bool bf16 : {false, true}) {
        std::printf("%s products\n", bf16 ? "BF16" : "FP16");
        for (const Geometry& g : geometries) run_geometry(gemm, bf16, g);
    }
    if (failures) {
        std::printf("prefill width: %d batch(es) differ from the %lld-row run\n", failures, (long long) WIDE);
        return 1;
    }
    std::printf("prefill width: every row matches the %lld-row run bit for bit\n", (long long) WIDE);
    return 0;
}
