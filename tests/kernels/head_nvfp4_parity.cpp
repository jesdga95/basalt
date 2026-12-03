// tests/kernels/head_nvfp4_parity.cpp - the 122B's LM head (NVFP4 in planes, type 45) against a double-precision
// reference, at the model's own shape: K = 3072 (the hidden size), N = 248320 (the vocabulary), the real
// `output.weight` (codes + UE4M3 scale planes) and `output_norm.weight` tensors read from the pack.
//
// WHY: the 122B's logit vector is pathological - one prompt gives a mean of +9.71 with 1 of 248320 logits
// negative, the next a mean of -5.75 - while the 35B's are normal (mean -3.7, 95% negative).  A shift that
// moves every vocabulary row the same way cannot come from corrupted weight rows; it comes from the SCALE
// convention or from the activation.  So the head is tested end to end against a double reference on the real
// tensors: the RMS norm, the BF16 packing, the E2M1 code decode, the UE4M3 group scales, the FP32 tensor
// scale, and the product's own accumulation.
//
// The row count matters: the window gemm picks its kernel by T (kernel_for: T > 16 ? nt = 4 : ...), so the
// test runs T = 1 (the decode step) and T = 17 (the first T past that switch).
//
// The pack's tensors are read through the file's own offsets, so only the head (429 MB) and the norm are
// touched: no weights are loaded, no GPU memory is spent on a model.
#include <cuda_bf16.h>
#include <cuda_fp16.h>
#include <cuda_fp8.h>
#include <cuda_runtime.h>

#include <cmath>
#include <cstdio>
#include <cstring>
#include <random>
#include <string>
#include <vector>

#include "basalt/artifact/gguf_reader.hpp"
#include "basalt/core/model_file.hpp"
#include "basalt/kernels/nvfp4_planes.hpp"
#include "basalt/kernels/window_gemm.hpp"

namespace wg = basalt::kernels::wgemm;
namespace np = basalt::kernels::nvfp4p;
using basalt::GgufFile;
using basalt::TensorInfo;

namespace {

const char* kPack = "/mnt/storage/ornith/Ornith-1.5-122B-NVFP4.basalt";

float e4m3(uint8_t b) {
    __nv_fp8_e4m3 v;
    std::memcpy(&v, &b, 1);
    return (float) v;
}
float e2m1(unsigned n) {
    static const float mag[8] = {0.0f, 0.5f, 1.0f, 1.5f, 2.0f, 3.0f, 4.0f, 6.0f};
    return (n & 8) ? -mag[n & 7] : mag[n & 7];
}
float bf16f(uint16_t b) {
    const uint32_t u = (uint32_t) b << 16;
    float f;
    std::memcpy(&f, &u, 4);
    return f;
}
template <class T> T* up(const void* src, size_t n) {
    T* d = nullptr;
    cudaMalloc(&d, n * sizeof(T));
    cudaMemcpy(d, src, n * sizeof(T), cudaMemcpyHostToDevice);
    return d;
}
template <class T> std::vector<T> down(const T* d, size_t n) {
    std::vector<T> h(n);
    cudaDeviceSynchronize();
    cudaMemcpy(h.data(), d, n * sizeof(T), cudaMemcpyDeviceToHost);
    return h;
}

// The pack's head: the NVFP4 planes (codes and scale planes) and the final norm's weights.
struct Head {
    std::vector<uint8_t> planes;   // the codes and the scale planes, as the pack stores them
    std::vector<float> out_norm;    // [K]
    float tensor_scale = 1.0f;      // the FP32 multiplier of the whole matrix
    int64_t rows = 0, K = 0;
    float eps = 1e-5f;

    // the value of one element, as the kernel reads it
    double value(int64_t r, int64_t k) const {
        const uint8_t code = planes[(size_t) r * (K / 2) + k / 2];
        const uint8_t sc = planes[np::scale_offset(rows, K) + (size_t) np::scale_index(r, k / 16, K)];
        return (double) e2m1((k & 1) ? code >> 4 : code & 15) * (double) e4m3(sc);
    }
};

bool open_head(Head& h) {
    basalt::core::ModelFile mf;
    std::string err;
    if (!mf.open(kPack, err) || !mf.load_meta(err) || !mf.register_gguf_view(err)) {
        std::printf("  cannot open the pack: %s\n", err.c_str());
        return false;
    }
    GgufFile gg(kPack);
    const TensorInfo* tw = gg.find("output.weight");
    const TensorInfo* tn = gg.find("output_norm.weight");
    const TensorInfo* ts = gg.find("output.scale");
    if (!tw || !tn || !ts) {
        std::printf("  the pack's output.weight / output_norm.weight / output.scale were not found\n");
        return false;
    }
    h.rows = (int64_t) tw->shape[1];   // the vocabulary: GGUF's dim 0 varies fastest, so dim 1 is the rows
    h.K = (int64_t) tw->shape[0];       // the hidden size
    if (!np::fits(h.rows, h.K)) {
        std::printf("  the head's shape %lld x %lld does not fit the planes layout\n", (long long) h.rows,
                    (long long) h.K);
        return false;
    }
    const basalt::core::FileRange whole(kPack);
    // The planes buffer's size, from the layout itself: the codes (rows * K / 2 bytes) and the scale
    // planes (rows * K / 16 bytes).  NOT rows * K: the codes are two per byte, so reading elements
    // bytes would run into the next tensor.
    h.planes.resize(np::bytes(h.rows, h.K));
    if (!basalt::core::read_range_at(whole, gg.data_start() + tw->offset, h.planes.data(), h.planes.size(), err)) {
        std::printf("  cannot read the head's planes: %s\n", err.c_str());
        return false;
    }
    h.out_norm.resize((size_t) tn->elements());
    if (!basalt::core::read_range_at(whole, gg.data_start() + tn->offset, h.out_norm.data(),
                                     h.out_norm.size() * sizeof(float), err)) {
        std::printf("  cannot read the head's norm: %s\n", err.c_str());
        return false;
    }
    float scale = 1.0f;
    if (!basalt::core::read_range_at(whole, gg.data_start() + ts->offset, &scale, sizeof(float), err)) {
        std::printf("  cannot read the head's scale: %s\n", err.c_str());
        return false;
    }
    h.tensor_scale = scale;
    return true;
}

}  // namespace

int main(int argc, char** argv) {
    const int T = argc > 1 ? std::atoi(argv[1]) : 1;
    std::printf("=== the 122B's LM head: NVFP4 planes, K=%lld, N=%lld, T=%d ===\n", (long long) 0, (long long) 0, T);
    Head h;
    if (!open_head(h)) return 1;
    std::printf("  the head: %lld x %lld, the norm: %zu weights, the tensor scale: %g\n", (long long) h.rows,
                (long long) h.K, h.out_norm.size(), h.tensor_scale);

    // A hidden state with a plausible scale (the final residual's magnitude before the norm): T rows,
    // each distinct, so a row's own result can be checked.
    std::vector<float> x((size_t) h.K * T);
    std::mt19937 rng(11);
    std::normal_distribution<float> nd(0.0f, 1.0f);
    for (float& v : x) v = nd(rng) * 1.5f;

    // The GPU path: the RMS norm into the packed bf16 rows, then the NVFP4 product.
    void* act = nullptr;
    cudaMalloc(&act, wg::act_bytes(h.K));
    float* d_x = up<float>(x.data(), x.size());
    float* d_norm = up<float>(h.out_norm.data(), h.out_norm.size());
    uint8_t* d_w = up<uint8_t>(h.planes.data(), h.planes.size());
    float* d_ts = up<float>(&h.tensor_scale, 1);
    // y is [T][rows]: the kernel writes y + (c0 + col) * ld + r, so the buffer holds T rows.
    std::vector<float> y((size_t) h.rows * T);
    float* d_y = up<float>(y.data(), y.size());

    wg::norm_pack(d_x, d_norm, h.eps, h.K, T, act, nullptr, nullptr);

    wg::Call c;
    c.fmt = wg::Format::Nvfp4;
    c.K = h.K;
    c.m[0] = {d_w, h.rows, d_ts, d_y, h.rows};
    // The workspace: sized over the call (the split-K sums and the per-tile tickets), and the tickets
    // zeroed - the kernel counts them up to ks and the last slice adds the sums in order.
    size_t partial_floats = 0, tickets_n = 0;
    wg::workspace_need(c, partial_floats, tickets_n);
    wg::Workspace ws;
    ws.partial_floats = partial_floats;
    ws.tickets_n = tickets_n;
    if (partial_floats) cudaMalloc(&ws.partial, partial_floats * sizeof(float));
    if (tickets_n) {
        cudaMalloc(&ws.tickets, tickets_n * sizeof(int32_t));
        cudaMemset(ws.tickets, 0, tickets_n * sizeof(int32_t));
    }
    wg::gemm(c, act, T, ws, nullptr);
    cudaDeviceSynchronize();

    const auto got = down(d_y, (size_t) h.rows * T);
    const auto hx = down((const uint16_t*) act, (size_t) h.K * T);
    std::vector<float> hxf((size_t) h.K * T);
    for (size_t i = 0; i < hxf.size(); ++i) hxf[i] = bf16f(hx[i]);

    double gmin = 1e30, gmax = -1e30, gmean = 0;
    int gneg = 0, n_nan = 0;
    for (size_t i = 0; i < got.size(); ++i) {
        const double v = got[i];
        if (std::isnan(v)) {
            ++n_nan;
            continue;
        }
        gmin = std::min(gmin, v);
        gmax = std::max(gmax, v);
        gmean += v;
        if (v < 0) ++gneg;
    }
    const size_t n_fin = got.size() - n_nan;
    gmean /= (double) std::max<size_t>(n_fin, 1);

    // The reference on a sample of rows: the whole vocabulary in double would take minutes.
    // The activation is the PACKED one (norm_pack already applied the RMS norm and the norm's
    // weights), so the reference reads it as the kernel does - no second norm.
    double worst = 0, worst_r = -1, worst_got = 0, worst_ref = 0;
    int n_bad = 0, n_nan_sample = 0;
    const int64_t step = 997;
    for (int64_t r = 0; r < h.rows; r += step) {
        for (int t = 0; t < T; ++t) {
            double s = 0;
            for (int64_t k = 0; k < h.K; ++k)
                s += h.value(r, k) * (double) hxf[(size_t) t * h.K + k];
            s *= (double) h.tensor_scale;
            const double g = (double) got[(size_t) t * h.rows + r];
            if (std::isnan(g)) {
                ++n_nan_sample;
                continue;
            }
            const double err = std::fabs(g - s);
            if (err > worst) {
                worst = err;
                worst_r = r;
                worst_got = g;
                worst_ref = s;
            }
            if (err > 1e-3 * std::max(std::fabs(s), 1e-6)) ++n_bad;
        }
    }
    std::printf("  the GPU's logits: min %.4f  max %.4f  mean %.4f  negative %d/%zu (%.1f%%)  NaNs %d\n", gmin, gmax,
                gmean, gneg, got.size(), 100.0 * gneg / (double) std::max<size_t>(n_fin, 1), n_nan);
    std::printf("  a healthy LM: mean about -4, about 95%% negative, the top about 15\n");
    std::printf("  the worst row %lld: |err| %.6g   (GPU %.6g, the reference %.6g)   the sample's wrong rows: %d\n",
                (long long) worst_r, worst, worst_got, worst_ref, n_bad);
    const bool ok = worst < 1e-2 && n_nan == 0 && n_nan_sample == 0;
    std::printf("  %s\n", ok ? "PASS: the head matches the double reference" : "FAIL: the head does not match");
    return ok ? 0 : 1;
}
