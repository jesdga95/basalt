// tests/models/qwen4exp/kernels/lora_apply_parity.cpp - the LoRA apply kernel against a double-precision CPU reference.
//
// The factor weights are the real contract: BF16 bits, rank x in for A and out x rank for B.  The activation is FP32
// (decode) or FP16 (prefill), with a row stride wider than the width so a copy of the kernel cannot pass by reading
// the next row.  Positive, negative and zero scales; the switch off; a captured graph replayed on and off; a module
// the adapter does not name; and an invalid upload that must leave the loaded adapter intact.
#include "basalt/models/qwen4exp/kernels/lora.hpp"
#include "basalt/kernels/bf16_bits.hpp"

#include <cuda_fp16.h>
#include <cuda_runtime.h>

#include <algorithm>
#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <string>
#include <vector>

namespace {

using basalt::kernels::LoraItem;
using basalt::kernels::kLoraAttnQ;
using basalt::kernels::kLoraAttnQkvGate;
using basalt::kernels::kLoraOutput;
using basalt::kernels::kLoraSsmOut;

#define CK(x)                                                                                    \
    do {                                                                                         \
        const cudaError_t e_ = (x);                                                              \
        if (e_ != cudaSuccess) {                                                                 \
            std::printf("CUDA %s:%d %s: %s\n", __FILE__, __LINE__, #x, cudaGetErrorString(e_)); \
            std::exit(1);                                                                        \
        }                                                                                        \
    } while (0)

int failures = 0;
void check(bool ok, const std::string& what) {
    std::printf("%s   %s\n", ok ? "ok" : "FAIL", what.c_str());
    if (!ok) ++failures;
}

float q_bf(uint16_t h) { return basalt::kernels::f32_from_bf16(h); }

LoraItem make_item(int64_t layer, int module, int in, int out, int rank) {
    LoraItem it;
    it.layer = layer; it.module = module; it.in = in; it.out = out; it.rank = rank;
    it.a.resize((size_t) rank * in);
    it.b.resize((size_t) out * rank);
    for (size_t i = 0; i < it.a.size(); ++i)
        it.a[i] = basalt::kernels::bf16_from_f32((float) ((int) (i * 7 % 11) - 5) * 0.125f);
    for (size_t i = 0; i < it.b.size(); ++i)
        it.b[i] = basalt::kernels::bf16_from_f32((float) ((int) (i * 5 % 13) - 6) * 0.09375f);
    return it;
}

/// The same arithmetic in double, over a slice `[row_off, row_off + row_count)` of the BF16 factors.
void reference_slice(const LoraItem& it, int row_off, int row_count, const std::vector<float>& xf,
                     const std::vector<uint16_t>& xh, bool f16, int x_ld, int rows, float scale, int dst_ld,
                     std::vector<float>& dst) {
    for (int r = 0; r < rows; ++r) {
        std::vector<double> rx((size_t) it.rank);
        for (int j = 0; j < it.rank; ++j) {
            double a = 0.0;
            for (int i = 0; i < it.in; ++i) {
                const float x = f16 ? __half2float(__ushort_as_half(xh[(size_t) r * x_ld + i]))
                                    : xf[(size_t) r * x_ld + i];
                a += (double) q_bf(it.a[(size_t) j * it.in + i]) * (double) x;
            }
            rx[(size_t) j] = a;
        }
        for (int o = 0; o < row_count; ++o) {
            double acc = 0.0;
            for (int j = 0; j < it.rank; ++j)
                acc += (double) q_bf(it.b[(size_t) (row_off + o) * it.rank + j]) * rx[(size_t) j];
            dst[(size_t) r * dst_ld + o] = (float) ((double) dst[(size_t) r * dst_ld + o] + (double) scale * acc);
        }
    }
}

void reference(const LoraItem& it, const std::vector<float>& xf, const std::vector<uint16_t>& xh, bool f16,
               int x_ld, int rows, float scale, int dst_ld, std::vector<float>& dst) {
    reference_slice(it, 0, (int) it.out, xf, xh, f16, x_ld, rows, scale, dst_ld, dst);
}

std::vector<float> sentinel(size_t n) {
    std::vector<float> v(n);
    for (size_t i = 0; i < n; ++i) v[i] = 0.5f + (float) (i % 29) * 0.125f;
    return v;
}

bool same_bits(const std::vector<float>& a, const std::vector<float>& b) {
    return a.size() == b.size() && std::memcmp(a.data(), b.data(), a.size() * sizeof(float)) == 0;
}

/// One case in both activation contracts: `in` reads and `out` writes, rank `r`, rows with padded strides.
bool run_case(cudaStream_t s, int in, int out, int rank) {
    const int rows = 3, x_ld = in + 3, dst_ld = out + 2, dst_n = (rows + 2) * dst_ld;
    LoraItem it = make_item(0, kLoraSsmOut, in, out, rank);
    std::string err;
    const std::string tag = "r" + std::to_string(rank) + " " + std::to_string(in) + "x" + std::to_string(out);
    check(basalt::kernels::lora_upload({it}, 0.75f, err), tag + ": the adapter uploads");

    // ---- FP32 decode activation
    std::vector<float> xf((size_t) rows * x_ld);
    for (size_t i = 0; i < xf.size(); ++i) xf[i] = (float) ((int) (i * 3 % 17) - 8) * 0.0625f;
    float* dx = nullptr;
    float* dd = nullptr;
    CK(cudaMalloc(&dx, xf.size() * sizeof(float)));
    CK(cudaMalloc(&dd, (size_t) dst_n * sizeof(float)));
    CK(cudaMemcpy(dx, xf.data(), xf.size() * sizeof(float), cudaMemcpyHostToDevice));

    std::vector<float> host = sentinel((size_t) dst_n);
    const std::vector<float> base = host;
    std::vector<float> want = host;
    reference(it, xf, {}, false, x_ld, rows, 0.75f, dst_ld, want);
    CK(cudaMemcpy(dd, host.data(), host.size() * sizeof(float), cudaMemcpyHostToDevice));
    check(basalt::kernels::lora_apply(0, kLoraSsmOut, dx, false, x_ld, dd, dst_ld, rows, s, err),
          tag + ": FP32 apply launches");
    CK(cudaStreamSynchronize(s));
    CK(cudaMemcpy(host.data(), dd, host.size() * sizeof(float), cudaMemcpyDeviceToHost));
    bool close = true;
    for (int r = 0; r < rows && close; ++r)
        for (int o = 0; o < out; ++o)
            close = close && std::fabs(host[(size_t) r * dst_ld + o] - want[(size_t) r * dst_ld + o]) <= 2e-5f;
    check(close, tag + ": FP32 sums match the double reference");
    bool untouched = true;
    for (int r = 0; r < rows + 2; ++r)
        for (int o = 0; o < dst_ld; ++o)
            if (r >= rows || o >= out)
                untouched = untouched && host[(size_t) r * dst_ld + o] == base[(size_t) r * dst_ld + o];
    check(untouched, tag + ": padded columns and rows outside n_rows are untouched");

    // ---- FP16 prefill activation
    std::vector<uint16_t> xh((size_t) rows * x_ld);
    std::vector<float> xhf((size_t) rows * x_ld);
    for (size_t i = 0; i < xh.size(); ++i) {
        const __half h = __float2half_rn((float) ((int) (i * 5 % 19) - 9) * 0.046875f);
        xh[i] = __half_as_ushort(h);
        xhf[i] = __half2float(h);
    }
    CK(cudaMemcpy(dx, xh.data(), xh.size() * sizeof(uint16_t), cudaMemcpyHostToDevice));
    std::vector<float> host16 = sentinel((size_t) dst_n);
    std::vector<float> want16 = host16;
    reference(it, xhf, xh, true, x_ld, rows, 0.75f, dst_ld, want16);
    CK(cudaMemcpy(dd, host16.data(), host16.size() * sizeof(float), cudaMemcpyHostToDevice));
    check(basalt::kernels::lora_apply(0, kLoraSsmOut, dx, true, x_ld, dd, dst_ld, rows, s, err),
          tag + ": FP16 apply launches");
    CK(cudaStreamSynchronize(s));
    CK(cudaMemcpy(host16.data(), dd, host16.size() * sizeof(float), cudaMemcpyDeviceToHost));
    close = true;
    for (int r = 0; r < rows && close; ++r)
        for (int o = 0; o < out; ++o)
            close = close && std::fabs(host16[(size_t) r * dst_ld + o] - want16[(size_t) r * dst_ld + o]) <= 2e-5f;
    check(close, tag + ": FP16 sums match the double reference");

    // ---- negative scale
    check(basalt::kernels::lora_upload({it}, -0.75f, err), tag + ": a negative scale uploads");
    std::vector<float> hostn = sentinel((size_t) dst_n), wantn = hostn;
    reference(it, xhf, xh, true, x_ld, rows, -0.75f, dst_ld, wantn);
    CK(cudaMemcpy(dd, hostn.data(), hostn.size() * sizeof(float), cudaMemcpyHostToDevice));
    check(basalt::kernels::lora_apply(0, kLoraSsmOut, dx, true, x_ld, dd, dst_ld, rows, s, err), tag + ": negative apply launches");
    CK(cudaStreamSynchronize(s));
    CK(cudaMemcpy(hostn.data(), dd, hostn.size() * sizeof(float), cudaMemcpyDeviceToHost));
    close = true;
    for (int r = 0; r < rows && close; ++r)
        for (int o = 0; o < out; ++o)
            close = close && std::fabs(hostn[(size_t) r * dst_ld + o] - wantn[(size_t) r * dst_ld + o]) <= 2e-5f;
    check(close, tag + ": a negative scale subtracts the same product");

    // ---- zero scale and the switch off are exact no-ops
    check(basalt::kernels::lora_upload({it}, 0.0f, err), tag + ": a zero scale uploads");
    std::vector<float> zero = sentinel((size_t) dst_n);
    CK(cudaMemcpy(dd, zero.data(), zero.size() * sizeof(float), cudaMemcpyHostToDevice));
    check(basalt::kernels::lora_apply(0, kLoraSsmOut, dx, true, x_ld, dd, dst_ld, rows, s, err), tag + ": zero-scale apply launches");
    CK(cudaStreamSynchronize(s));
    std::vector<float> back((size_t) dst_n);
    CK(cudaMemcpy(back.data(), dd, back.size() * sizeof(float), cudaMemcpyDeviceToHost));
    check(same_bits(back, zero), tag + ": zero scale is bitwise no-op");

    check(basalt::kernels::lora_upload({it}, 0.75f, err), tag + ": the adapter uploads again");
    check(basalt::kernels::lora_set_enabled(false), tag + ": the switch turns off");
    std::vector<float> off = sentinel((size_t) dst_n);
    CK(cudaMemcpy(dd, off.data(), off.size() * sizeof(float), cudaMemcpyHostToDevice));
    check(basalt::kernels::lora_apply(0, kLoraSsmOut, dx, true, x_ld, dd, dst_ld, rows, s, err), tag + ": off apply launches");
    CK(cudaStreamSynchronize(s));
    CK(cudaMemcpy(back.data(), dd, back.size() * sizeof(float), cudaMemcpyDeviceToHost));
    check(same_bits(back, off), tag + ": the device switch off is bitwise no-op");
    check(basalt::kernels::lora_set_enabled(true), tag + ": the switch turns on");

    // ---- a module the adapter does not name is a no-op, not an error
    std::vector<float> miss = sentinel((size_t) dst_n);
    CK(cudaMemcpy(dd, miss.data(), miss.size() * sizeof(float), cudaMemcpyHostToDevice));
    check(basalt::kernels::lora_apply(7, kLoraAttnQ, dx, false, x_ld, dd, dst_ld, rows, s, err),
          tag + ": a module the adapter does not name is skipped");
    check(basalt::kernels::lora_apply(0, kLoraSsmOut, dx, false, in - 1, dd, dst_ld, rows, s, err) == false,
          tag + ": a leading dimension below the factor's width is refused");

    CK(cudaFree(dx));
    CK(cudaFree(dd));
    return true;
}

/// A captured graph holds the apply node; the same graph must apply when on and write nothing when off.
bool graph_replay(cudaStream_t s) {
    const int in = 9, out = 6, rank = 4, rows = 2, x_ld = in + 1, dst_ld = out + 1, dst_n = rows * dst_ld;
    LoraItem it = make_item(0, kLoraSsmOut, in, out, rank);
    std::string err;
    check(basalt::kernels::lora_upload({it}, 0.5f, err), "graph: the adapter uploads");
    std::vector<float> xf((size_t) rows * x_ld);
    for (size_t i = 0; i < xf.size(); ++i) xf[i] = (float) ((int) (i * 3 % 7) - 3) * 0.25f;
    float* dx = nullptr;
    float* dd = nullptr;
    CK(cudaMalloc(&dx, xf.size() * sizeof(float)));
    CK(cudaMalloc(&dd, (size_t) dst_n * sizeof(float)));
    CK(cudaMemcpy(dx, xf.data(), xf.size() * sizeof(float), cudaMemcpyHostToDevice));
    std::vector<float> host = sentinel((size_t) dst_n), want = host;
    reference(it, xf, {}, false, x_ld, rows, 0.5f, dst_ld, want);
    CK(cudaMemcpy(dd, host.data(), host.size() * sizeof(float), cudaMemcpyHostToDevice));

    cudaGraph_t graph = nullptr;
    cudaGraphExec_t exec = nullptr;
    CK(cudaStreamBeginCapture(s, cudaStreamCaptureModeThreadLocal));
    check(basalt::kernels::lora_apply(0, kLoraSsmOut, dx, false, x_ld, dd, dst_ld, rows, s, err), "graph: the apply is captured");
    CK(cudaStreamEndCapture(s, &graph));
    CK(cudaGraphInstantiate(&exec, graph, 0));

    CK(cudaGraphLaunch(exec, s));
    CK(cudaStreamSynchronize(s));
    std::vector<float> got((size_t) dst_n);
    CK(cudaMemcpy(got.data(), dd, got.size() * sizeof(float), cudaMemcpyDeviceToHost));
    bool close = true;
    for (int r = 0; r < rows && close; ++r)
        for (int o = 0; o < out; ++o) close = close && std::fabs(got[(size_t) r * dst_ld + o] - want[(size_t) r * dst_ld + o]) <= 2e-5f;
    check(close, "graph: an on replay applies");

    check(basalt::kernels::lora_set_enabled(false), "graph: the switch turns off");
    std::vector<float> off = sentinel((size_t) dst_n);
    CK(cudaMemcpy(dd, off.data(), off.size() * sizeof(float), cudaMemcpyHostToDevice));
    CK(cudaGraphLaunch(exec, s));
    CK(cudaStreamSynchronize(s));
    CK(cudaMemcpy(got.data(), dd, got.size() * sizeof(float), cudaMemcpyDeviceToHost));
    check(same_bits(got, off), "graph: the same graph replayed off is bitwise no-op");
    check(basalt::kernels::lora_set_enabled(true), "graph: the switch turns on again");

    CK(cudaGraphExecDestroy(exec));
    CK(cudaGraphDestroy(graph));
    CK(cudaFree(dx));
    CK(cudaFree(dd));
    return true;
}

/// A rejected upload leaves the adapter that was already loaded in place, switch and scale included.
bool invalid_upload_keeps_state(cudaStream_t s) {
    const int in = 8, out = 5, rank = 3, rows = 1, x_ld = in, dst_ld = out, dst_n = out;
    LoraItem good = make_item(0, kLoraSsmOut, in, out, rank);
    std::string err;
    check(basalt::kernels::lora_upload({good}, 0.25f, err), "invalid upload: a good adapter loads");
    LoraItem bad = good;
    bad.a.pop_back();
    check(!basalt::kernels::lora_upload({bad}, 9.0f, err), "invalid upload: the bad sizes are refused");
    basalt::kernels::LoraFactor f;
    check(basalt::kernels::lora_lookup(0, kLoraSsmOut, f), "invalid upload: the previous adapter is still loaded");
    check(basalt::kernels::lora_scale() == 0.25f, "invalid upload: the previous scale is still in force");
    std::vector<float> xf((size_t) rows * x_ld, 0.5f), dst = sentinel((size_t) dst_n), want = dst;
    reference(good, xf, {}, false, x_ld, rows, 0.25f, dst_ld, want);
    float* dx = nullptr;
    float* dd = nullptr;
    CK(cudaMalloc(&dx, xf.size() * sizeof(float)));
    CK(cudaMalloc(&dd, (size_t) dst_n * sizeof(float)));
    CK(cudaMemcpy(dx, xf.data(), xf.size() * sizeof(float), cudaMemcpyHostToDevice));
    CK(cudaMemcpy(dd, dst.data(), dst.size() * sizeof(float), cudaMemcpyHostToDevice));
    check(basalt::kernels::lora_apply(0, kLoraSsmOut, dx, false, x_ld, dd, dst_ld, rows, s, err),
          "invalid upload: the surviving adapter still applies");
    CK(cudaStreamSynchronize(s));
    CK(cudaMemcpy(dst.data(), dd, dst.size() * sizeof(float), cudaMemcpyDeviceToHost));
    bool close = true;
    for (int o = 0; o < out; ++o) close = close && std::fabs(dst[(size_t) o] - want[(size_t) o]) <= 2e-5f;
    check(close, "invalid upload: the output is the surviving adapter's");
    CK(cudaFree(dx));
    CK(cudaFree(dd));
    return true;
}

/// Multi-tile (> 4096 rows), fused row slicing, per-item scale, and global output.weight (layer -1).
bool slice_and_wide_case(cudaStream_t s) {
    const int in = 64, fused_out = 10096, rank = 6, rows = 2;
    const int row_off = 4096, row_count = 6000;
    const int head_out = 9000;
    LoraItem fused = make_item(1, kLoraAttnQkvGate, in, fused_out, rank);
    fused.scale = 0.5f;
    LoraItem head = make_item(-1, kLoraOutput, in, head_out, rank);
    head.scale = 1.0f;
    std::string err;
    check(basalt::kernels::lora_upload({fused, head}, 1.5f, err), "slice/wide: mixed-item adapter uploads");

    const int x_ld = in + 2, dst_ld = head_out + 4;
    std::vector<float> xf((size_t) rows * x_ld);
    for (size_t i = 0; i < xf.size(); ++i) xf[i] = (float) ((int) (i * 5 % 19) - 9) * 0.0625f;
    float* dx = nullptr;
    float* dd = nullptr;
    CK(cudaMalloc(&dx, xf.size() * sizeof(float)));
    CK(cudaMalloc(&dd, (size_t) rows * dst_ld * sizeof(float)));
    CK(cudaMemcpyAsync(dx, xf.data(), xf.size() * sizeof(float), cudaMemcpyHostToDevice, s));

    std::vector<float> host = sentinel((size_t) rows * dst_ld), want = host;
    want = host;
    reference_slice(fused, row_off, row_count, xf, {}, false, x_ld, rows, 0.75f, dst_ld, want);
    CK(cudaMemcpyAsync(dd, host.data(), host.size() * sizeof(float), cudaMemcpyHostToDevice, s));
    check(basalt::kernels::lora_apply_range(1, kLoraAttnQkvGate, row_off, row_count, dx, false, x_ld, dd, dst_ld,
                                            rows, s, err),
          "slice: apply_range launches across output tiles");
    CK(cudaMemcpyAsync(host.data(), dd, host.size() * sizeof(float), cudaMemcpyDeviceToHost, s));
    CK(cudaStreamSynchronize(s));
    bool ok_slice = true;
    for (int r = 0; r < rows && ok_slice; ++r)
        for (int o = 0; o < row_count; ++o) {
            const float diff = std::fabs(host[(size_t) r * dst_ld + o] - want[(size_t) r * dst_ld + o]);
            if (diff > 2e-5f) {
                std::printf("  slice mismatch r=%d o=%d got=%g want=%g diff=%g\n", r, o,
                            host[(size_t) r * dst_ld + o], want[(size_t) r * dst_ld + o], diff);
                ok_slice = false;
                break;
            }
        }
    check(ok_slice, "slice: multi-tile row_off + per-item scale matches double reference");

    host = sentinel((size_t) rows * dst_ld);
    want = host;
    reference(head, xf, {}, false, x_ld, rows, 1.5f, dst_ld, want);
    CK(cudaMemcpyAsync(dd, host.data(), host.size() * sizeof(float), cudaMemcpyHostToDevice, s));
    check(basalt::kernels::lora_apply(-1, kLoraOutput, dx, false, x_ld, dd, dst_ld, rows, s, err),
          "wide: global output.weight (layer -1) launches across output tiles");
    CK(cudaMemcpyAsync(host.data(), dd, host.size() * sizeof(float), cudaMemcpyDeviceToHost, s));
    CK(cudaStreamSynchronize(s));
    bool ok_head = true;
    for (int r = 0; r < rows && ok_head; ++r)
        for (int o = 0; o < head_out; ++o) {
            const float diff = std::fabs(host[(size_t) r * dst_ld + o] - want[(size_t) r * dst_ld + o]);
            if (diff > 2e-5f) {
                std::printf("  wide mismatch r=%d o=%d got=%g want=%g diff=%g\n", r, o,
                            host[(size_t) r * dst_ld + o], want[(size_t) r * dst_ld + o], diff);
                ok_head = false;
                break;
            }
        }
    check(ok_head, "wide: multi-tile output.weight matches double reference");

    check(!basalt::kernels::lora_apply_range(1, kLoraAttnQkvGate, row_off, fused_out, dx, false, x_ld, dd, dst_ld,
                                             rows, s, err),
          "slice: out-of-bounds row slice is refused");

    CK(cudaFree(dx));
    CK(cudaFree(dd));
    return true;
}

bool typed_bf16_case(cudaStream_t s) {
    const int in = 48, out = 72, rank = 12, rows = 3;
    const int x_ld = in + 4, dst_ld = out + 4;
    LoraItem it = make_item(2, basalt::kernels::kLoraAttnV, in, out, rank);
    std::string err;
    check(basalt::kernels::lora_upload({it}, 0.5f, err), "bf16: upload succeeds");

    std::vector<float> xf((size_t) rows * x_ld);
    for (size_t i = 0; i < xf.size(); ++i) xf[i] = (float) ((int) (i * 7 % 17) - 8) * 0.125f;
    std::vector<uint16_t> xb(xf.size());
    for (size_t i = 0; i < xf.size(); ++i) {
        xb[i] = basalt::kernels::bf16_from_f32(xf[i]);
        xf[i] = basalt::kernels::f32_from_bf16(xb[i]);
    }
    std::vector<float> host = sentinel((size_t) rows * dst_ld), want = host;
    for (float& v : want) v = basalt::kernels::f32_from_bf16(basalt::kernels::bf16_from_f32(v));
    std::vector<uint16_t> db(want.size());
    for (size_t i = 0; i < want.size(); ++i) db[i] = basalt::kernels::bf16_from_f32(want[i]);
    reference(it, xf, {}, false, x_ld, rows, 0.5f, dst_ld, want);

    uint16_t* dx = nullptr;
    uint16_t* dd = nullptr;
    CK(cudaMalloc(&dx, xb.size() * sizeof(uint16_t)));
    CK(cudaMalloc(&dd, db.size() * sizeof(uint16_t)));
    CK(cudaMemcpyAsync(dx, xb.data(), xb.size() * sizeof(uint16_t), cudaMemcpyHostToDevice, s));
    CK(cudaMemcpyAsync(dd, db.data(), db.size() * sizeof(uint16_t), cudaMemcpyHostToDevice, s));
    check(basalt::kernels::lora_apply_typed(2, basalt::kernels::kLoraAttnV, dx, basalt::kernels::kLoraBf16, x_ld, dd,
                                            basalt::kernels::kLoraBf16, dst_ld, rows, s, err),
          "bf16: typed apply launches");
    CK(cudaMemcpyAsync(db.data(), dd, db.size() * sizeof(uint16_t), cudaMemcpyDeviceToHost, s));
    CK(cudaStreamSynchronize(s));
    bool ok = true;
    for (int r = 0; r < rows && ok; ++r)
        for (int o = 0; o < out; ++o) {
            const float got = basalt::kernels::f32_from_bf16(db[(size_t) r * dst_ld + o]);
            const float exp = basalt::kernels::f32_from_bf16(basalt::kernels::bf16_from_f32(want[(size_t) r * dst_ld + o]));
            const float tol = std::max(5e-4f, 0.01f * std::fabs(exp));
            if (std::fabs(got - exp) > tol) {
                std::printf("  bf16 mismatch r=%d o=%d got=%g want=%g\n", r, o, got, exp);
                ok = false;
                break;
            }
        }
    check(ok, "bf16: dst matches double reference within BF16 precision");
    CK(cudaFree(dx));
    CK(cudaFree(dd));
    return true;
}

void bench_shape(cudaStream_t s, const char* label, int in, int out, int rank, int rows, bool x_f16) {
    LoraItem it = make_item(0, kLoraSsmOut, in, out, rank);
    std::string err;
    if (!basalt::kernels::lora_upload({it}, 1.0f, err)) {
        std::printf("FAIL bench upload (%s): %s\n", label, err.c_str());
        ++failures;
        return;
    }
    void* dx = nullptr;
    float* dd = nullptr;
    const size_t x_bytes = (size_t) rows * in * (x_f16 ? sizeof(__half) : sizeof(float));
    const size_t d_bytes = (size_t) rows * out * sizeof(float);
    CK(cudaMalloc(&dx, x_bytes));
    CK(cudaMalloc(&dd, d_bytes));
    CK(cudaMemsetAsync(dx, 0, x_bytes, s));
    CK(cudaMemsetAsync(dd, 0, d_bytes, s));

    const int warmup = 10, iters = 200;
    for (int i = 0; i < warmup; ++i) {
        if (!basalt::kernels::lora_apply(0, kLoraSsmOut, dx, x_f16, in, dd, out, rows, s, err)) {
            std::printf("FAIL bench warmup (%s): %s\n", label, err.c_str());
            ++failures;
            break;
        }
    }
    cudaEvent_t e0 = nullptr, e1 = nullptr;
    CK(cudaEventCreate(&e0));
    CK(cudaEventCreate(&e1));
    CK(cudaEventRecord(e0, s));
    for (int i = 0; i < iters; ++i) {
        if (!basalt::kernels::lora_apply(0, kLoraSsmOut, dx, x_f16, in, dd, out, rows, s, err)) {
            std::printf("FAIL bench iter (%s): %s\n", label, err.c_str());
            ++failures;
            break;
        }
    }
    CK(cudaEventRecord(e1, s));
    CK(cudaEventSynchronize(e1));
    float ms = 0.0f;
    CK(cudaEventElapsedTime(&ms, e0, e1));
    CK(cudaEventDestroy(e0));
    CK(cudaEventDestroy(e1));
    CK(cudaFree(dx));
    CK(cudaFree(dd));

    const double us = (double) ms * 1000.0 / iters;
    const double bytes = (double) (in + out) * rank * 2.0 + (double) x_bytes + 2.0 * (double) d_bytes;
    const double gbps = bytes / (us * 1e3);
    std::printf("  %-34s %7.2f us/call   (%.1f MB touched -> %5.1f GB/s)\n", label, us, bytes / 1e6, gbps);
}

void bench_kernel(cudaStream_t s) {
    std::printf("\nlora_apply_parity --bench:\n");
    bench_shape(s, "decode fp32  1x 2048->12288 r=64", 2048, 12288, 64, 1, false);
    bench_shape(s, "decode fp32  4x 2048->12288 r=64", 2048, 12288, 64, 4, false);
    bench_shape(s, "decode fp32  1x 2048->8192  r=32", 2048, 8192, 32, 1, false);
    bench_shape(s, "decode fp32  4x 2048->8192  r=32", 2048, 8192, 32, 4, false);
    bench_shape(s, "decode fp32  1x 4096->2048  r=32", 4096, 2048, 32, 1, false);
    bench_shape(s, "decode fp32  1x 2048->248320 r=37", 2048, 248320, 37, 1, false);
    bench_shape(s, "prefill fp16 64x 2048->12288 r=64", 2048, 12288, 64, 64, true);
}

}  // namespace

int main(int argc, char** argv) {
    bool do_bench = false;
    for (int i = 1; i < argc; ++i) {
        if (std::strcmp(argv[i], "--bench") == 0) do_bench = true;
    }
    int count = 0;
    if (cudaGetDeviceCount(&count) != cudaSuccess || count == 0) {
        std::printf("lora_apply_parity: no CUDA device\n");
        return 77;
    }
    CK(cudaSetDevice(0));
    cudaStream_t s = nullptr;
    CK(cudaStreamCreateWithFlags(&s, cudaStreamNonBlocking));

    run_case(s, 13, 7, 2);
    run_case(s, 13, 7, 8);
    run_case(s, 96, 300, 40);
    graph_replay(s);
    invalid_upload_keeps_state(s);
    slice_and_wide_case(s);
    typed_bf16_case(s);
    if (do_bench && failures == 0) bench_kernel(s);

    CK(cudaStreamDestroy(s));
    std::printf("%s\n", failures ? "FAILED" : "all passed");
    return failures ? 1 : 0;
}
