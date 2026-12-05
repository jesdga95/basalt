// prefill_width_test - a token's dense prompt product must not depend on how many rows share the launch (#132).
//
// The prompt path's non-MMQ dense products go through Gemm::f16 / bf16 / f32, whose cuBLAS call takes the chunk's row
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
// BF16 weights and activations.  A narrow product has no fast split-K 1 kernel, so it pins a fixed K split.  The FP32
// products (Gemm::f32) run the looped adapter's low-rank shapes, rank 128 and 16 over 2048, with W and X rows a stride
// apart as the adapter reads them.  Exit 77 without a CUDA device.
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

enum class Mode { F16, BF16, F32 };

struct Geometry {
    int64_t N, K;
    const char* name;
    int64_t ldw = 0, ldx = 0;   // row strides of W and X; 0: K
};

size_t elem_size(Mode m) { return m == Mode::F32 ? sizeof(float) : sizeof(uint16_t); }

void put(Mode m, std::vector<uint8_t>& v, size_t i, float x) {
    if (m == Mode::F32) {
        std::memcpy(v.data() + i * sizeof(float), &x, sizeof x);
        return;
    }
    const uint16_t bits = m == Mode::BF16 ? to_bf16(x) : to_f16(x);
    std::memcpy(v.data() + i * sizeof bits, &bits, sizeof bits);
}

void product(basalt::prefill::Gemm& gemm, Mode m, const Geometry& g, const void* x, const void* w, float* y, int64_t T) {
    const int64_t ldw = g.ldw ? g.ldw : g.K, ldx = g.ldx ? g.ldx : g.K;
    if (m == Mode::F32)
        gemm.f32((const float*) x, ldx, (const float*) w, ldw, y, g.N, T, g.N, g.K);
    else if (m == Mode::BF16)
        gemm.bf16((const uint16_t*) x, (const uint16_t*) w, y, T, g.N, g.K, g.N, 0.0f);
    else
        gemm.f16((const uint16_t*) x, (const uint16_t*) w, y, T, g.N, g.K, g.N, 0.0f);
}

int failures = 0;

// Runs `batch_rows` rows placed as the callers of the product would, and compares the rows that also ran at WIDE.
void check_width(basalt::prefill::Gemm& gemm, Mode m, const Geometry& g, int64_t batch_rows, const void* w,
                 const std::vector<uint8_t>& wide_x, const std::vector<float>& wide_y, void* x, float* y) {
    const int64_t N = g.N, ldy = N, ldx = g.ldx ? g.ldx : g.K;
    const size_t row_bytes = (size_t) ldx * elem_size(m);
    // Narrow: row r of the wide problem sits at (r + 7) % batch_rows.  Wider: the first WIDE rows stay in place.
    std::vector<uint8_t> host_x(row_bytes * batch_rows);
    for (int64_t r = 0; r < batch_rows; r++) {
        const int64_t src = batch_rows <= WIDE ? (r + 7) % batch_rows : r;
        if (src >= WIDE) continue;
        std::memcpy(host_x.data() + (size_t) src * row_bytes, wide_x.data() + (size_t) r * row_bytes, row_bytes);
    }
    cudaMemcpy(x, host_x.data(), host_x.size(), cudaMemcpyHostToDevice);
    cudaMemset(y, 0, (size_t) ldy * batch_rows * sizeof(float));
    product(gemm, m, g, x, w, y, batch_rows);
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
                g.name, (long long) N, (long long) g.K, (long long) WIDE, (long long) batch_rows,
                (long long) differing_rows, (long long) rows, (long long) differing_values,
                (long long) rows * N, worst);
    if (differing_values) failures++;
}

void run_geometry(basalt::prefill::Gemm& gemm, Mode m, const Geometry& g) {
    const int64_t N = g.N, K = g.K, ldy = N, ldw = g.ldw ? g.ldw : K, ldx = g.ldx ? g.ldx : K;
    const size_t es = elem_size(m);
    std::vector<uint8_t> weights((size_t) ldw * N * es), wide_x((size_t) ldx * WIDE * es);
    for (size_t i = 0; i < (size_t) ldw * N; i++) put(m, weights, i, next_value());
    for (size_t i = 0; i < (size_t) ldx * WIDE; i++) put(m, wide_x, i, next_value());

    void* w = nullptr;
    void* x = nullptr;
    float* y = nullptr;
    cudaMalloc(&w, weights.size());
    cudaMalloc(&x, (size_t) ldx * WIDEST * es);
    cudaMalloc(&y, (size_t) ldy * WIDEST * sizeof(float));
    cudaMemcpy(w, weights.data(), weights.size(), cudaMemcpyHostToDevice);
    cudaMemcpy(x, wide_x.data(), wide_x.size(), cudaMemcpyHostToDevice);

    cudaMemset(y, 0, (size_t) ldy * WIDE * sizeof(float));
    product(gemm, m, g, x, w, y, WIDE);
    cudaDeviceSynchronize();
    std::vector<float> wide_y((size_t) ldy * WIDE);
    cudaMemcpy(wide_y.data(), y, wide_y.size() * sizeof(float), cudaMemcpyDeviceToHost);

    for (int64_t rows : NARROW) check_width(gemm, m, g, rows, w, wide_x, wide_y, x, y);
    check_width(gemm, m, g, WIDER, w, wide_x, wide_y, x, y);
    check_width(gemm, m, g, WIDEST, w, wide_x, wide_y, x, y);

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
    // the adapter's FP32 products: entry halves (W rows 2 x 2048 apart), up projections, LoRA down and up
    const Geometry fp32_geometries[] = {
        {128, 2048, "entry_a", 4096}, {2048, 128, "lowrank_b"}, {16, 2048, "lora_a"}, {2048, 16, "lora_b"},
        {16, 2048, "lora_a_ldx", 0, 4096},
    };
    basalt::prefill::Gemm gemm;
    std::string err;
    if (!gemm.init(nullptr, 0, err)) {
        std::fprintf(stderr, "prefill width: %s\n", err.c_str());
        return 1;
    }
    for (Mode m : {Mode::F16, Mode::BF16}) {
        std::printf("%s products\n", m == Mode::BF16 ? "BF16" : "FP16");
        for (const Geometry& g : geometries) run_geometry(gemm, m, g);
    }
    std::printf("FP32 products\n");
    for (const Geometry& g : fp32_geometries) run_geometry(gemm, Mode::F32, g);
    if (failures) {
        std::printf("prefill width: %d batch(es) differ from the %lld-row run\n", failures, (long long) WIDE);
        return 1;
    }
    std::printf("prefill width: every row matches the %lld-row run bit for bit\n", (long long) WIDE);
    return 0;
}
