// tests/kernels/mmvq_wide_parity.cpp - bitwise exactness, CUDA Graph capture, and microbench for wide (ncols > 8)
// native_mmvq MMA kernels (Q8_0, Q6_K, Q5_K, Q4_K).
//
// Usage:
//   ./bin/mmvq_wide_parity [--bench]
#include "basalt/kernels/native_mmvq.hpp"
#include "basalt/kernels/pdl.hpp"

#include <cuda_runtime.h>

#include <algorithm>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstring>
#include <random>
#include <stdexcept>
#include <string>
#include <vector>

namespace {

struct FormatSpec {
    const char* name;
    int type;
    int block_elems;
    int block_bytes;
    int scale_at[2];
};

const FormatSpec FORMATS[] = {
    {"Q8_0", 8, 32, 34, {0, -1}},
    {"Q6_K", 14, 256, 210, {208, -1}},
    {"Q5_K", 13, 256, 176, {0, 2}},
    {"Q4_K", 12, 256, 144, {0, 2}},
};

struct Shape {
    int n_in;
    int n_out;
};

uint16_t sane_half(std::mt19937& rng) {
    const uint32_t r = rng();
    return uint16_t(((r >> 31) << 15) | ((5u + (r >> 10) % 5u) << 10) | (r & 0x3ffu));
}

bool ck(cudaError_t e, const char* what) {
    if (e == cudaSuccess) return true;
    std::printf("CUDA ERROR: %s: %s\n", what, cudaGetErrorString(e));
    return false;
}

void fill_weights(std::vector<uint8_t>& w, const FormatSpec& fmt, int n_in, int n_out, std::mt19937& rng) {
    const std::size_t wbytes = basalt::kernels::native_mmvq_weight_bytes(fmt.type, n_in, n_out);
    w.resize(wbytes);
    for (auto& b : w) b = uint8_t(rng() & 0xffu);
    const std::size_t n_blocks = std::size_t(n_out) * std::size_t(n_in / fmt.block_elems);
    for (std::size_t k = 0; k < n_blocks; ++k) {
        for (int at : fmt.scale_at) {
            if (at >= 0) {
                const uint16_t h = sane_half(rng);
                std::memcpy(&w[k * std::size_t(fmt.block_bytes) + std::size_t(at)], &h, 2);
            }
        }
    }
}

struct CaseBufs {
    uint8_t* w = nullptr;
    uint8_t* xq = nullptr;
    float* x = nullptr;
    float* y_wide = nullptr;
    float* y_ref = nullptr;
    ~CaseBufs() {
        cudaFree(w);
        cudaFree(xq);
        cudaFree(x);
        cudaFree(y_wide);
        cudaFree(y_ref);
    }
};

bool compare_case(const FormatSpec& fmt, int n_in, int n_out, int T, int w_off, int x_off, int y_off,
                  bool with_pdl, cudaStream_t s) {
    namespace K = basalt::kernels;
    const std::size_t wbytes = K::native_mmvq_weight_bytes(fmt.type, n_in, n_out);
    const std::size_t qcol = K::native_q8_1_bytes(n_in, 1);
    const std::size_t qall = K::native_q8_1_bytes(n_in, T);
    const std::size_t ybytes = std::size_t(T) * std::size_t(n_out) * sizeof(float);

    std::mt19937 rng(2026u + unsigned(fmt.type) * 131u + unsigned(n_in) * 7u + unsigned(n_out) * 3u + unsigned(T));
    std::vector<uint8_t> hw;
    fill_weights(hw, fmt, n_in, n_out, rng);
    std::vector<float> hx(std::size_t(T) * std::size_t(n_in));
    std::normal_distribution<float> nd(0.0f, 1.0f);
    for (float& v : hx) v = nd(rng);

    CaseBufs b;
    if (!ck(cudaMalloc(&b.w, wbytes + 16), "malloc w") ||
        !ck(cudaMalloc(&b.xq, qall + 16), "malloc xq") ||
        !ck(cudaMalloc(&b.x, hx.size() * sizeof(float)), "malloc x") ||
        !ck(cudaMalloc(&b.y_wide, ybytes + 16), "malloc y_wide") ||
        !ck(cudaMalloc(&b.y_ref, ybytes), "malloc y_ref")) {
        return false;
    }
    if (!ck(cudaMemcpy(b.w + w_off, hw.data(), wbytes, cudaMemcpyHostToDevice), "cpy w") ||
        !ck(cudaMemcpy(b.x, hx.data(), hx.size() * sizeof(float), cudaMemcpyHostToDevice), "cpy x") ||
        !ck(cudaMemset(b.y_wide, 0xfe, ybytes + 16), "memset y_wide") ||
        !ck(cudaMemset(b.y_ref, 0xfd, ybytes), "memset y_ref")) {
        return false;
    }

    K::native_quantize_q8_1(b.x, b.xq + x_off, n_in, T, s);
    float* yw = reinterpret_cast<float*>(reinterpret_cast<uint8_t*>(b.y_wide) + y_off);
    try {
        K::PdlScope pdl(with_pdl);
        K::native_mmvq(fmt.type, b.w + w_off, b.xq + x_off, yw, n_in, n_out, T, s);
        for (int j = 0; j < T; ++j) {
            K::native_mmvq(fmt.type, b.w + w_off, b.xq + x_off + std::size_t(j) * qcol,
                           b.y_ref + std::size_t(j) * n_out, n_in, n_out, 1, s);
        }
    } catch (const std::exception& e) {
        std::printf("FAIL %-4s %5dx%-6d T=%2d: exception: %s\n", fmt.name, n_in, n_out, T, e.what());
        return false;
    }
    if (!ck(cudaStreamSynchronize(s), "sync")) return false;

    const std::size_t n = std::size_t(T) * std::size_t(n_out);
    std::vector<uint32_t> aw(n), ar(n);
    if (!ck(cudaMemcpy(aw.data(), yw, ybytes, cudaMemcpyDeviceToHost), "d2h wide") ||
        !ck(cudaMemcpy(ar.data(), b.y_ref, ybytes, cudaMemcpyDeviceToHost), "d2h ref")) {
        return false;
    }

    long long diff = 0, nonfinite = 0;
    for (std::size_t i = 0; i < n; ++i) {
        float fw = 0.0f, fr = 0.0f;
        std::memcpy(&fw, &aw[i], 4);
        std::memcpy(&fr, &ar[i], 4);
        if (!std::isfinite(fw) || !std::isfinite(fr)) ++nonfinite;
        if (aw[i] != ar[i]) ++diff;
    }
    const bool ok = (diff == 0 && nonfinite == 0);
    if (!ok) {
        std::printf("FAIL %-4s %5dx%-6d T=%2d off=(%d,%d,%d) pdl=%d: diff=%lld nonfinite=%lld\n",
                    fmt.name, n_in, n_out, T, w_off, x_off, y_off, int(with_pdl), diff, nonfinite);
    }
    return ok;
}

bool test_graph_capture(cudaStream_t s) {
    namespace K = basalt::kernels;
    std::printf("\n=== CUDA Graph capture (ThreadLocal) ===\n");
    bool all_ok = true;
    for (const FormatSpec& fmt : FORMATS) {
        const int n_in = 1024, n_out = 3072, T = 35;
        const std::size_t wbytes = K::native_mmvq_weight_bytes(fmt.type, n_in, n_out);
        const std::size_t qall = K::native_q8_1_bytes(n_in, T);
        const std::size_t qcol = K::native_q8_1_bytes(n_in, 1);
        const std::size_t ybytes = std::size_t(T) * std::size_t(n_out) * sizeof(float);

        std::mt19937 rng(9001u + unsigned(fmt.type));
        std::vector<uint8_t> hw;
        fill_weights(hw, fmt, n_in, n_out, rng);
        std::vector<float> hx(std::size_t(T) * std::size_t(n_in));
        std::normal_distribution<float> nd(0.0f, 1.0f);
        for (float& v : hx) v = nd(rng);

        CaseBufs b;
        if (!ck(cudaMalloc(&b.w, wbytes), "g malloc w") ||
            !ck(cudaMalloc(&b.xq, qall), "g malloc xq") ||
            !ck(cudaMalloc(&b.x, hx.size() * sizeof(float)), "g malloc x") ||
            !ck(cudaMalloc(&b.y_wide, ybytes), "g malloc yw") ||
            !ck(cudaMalloc(&b.y_ref, ybytes), "g malloc yr")) {
            return false;
        }
        if (!ck(cudaMemcpy(b.w, hw.data(), wbytes, cudaMemcpyHostToDevice), "g cpy w") ||
            !ck(cudaMemcpy(b.x, hx.data(), hx.size() * sizeof(float), cudaMemcpyHostToDevice), "g cpy x") ||
            !ck(cudaMemset(b.y_wide, 0xfe, ybytes), "g memset yw") ||
            !ck(cudaMemset(b.y_ref, 0xfd, ybytes), "g memset yr")) {
            return false;
        }

        // Capture quantize + wide native_mmvq inside ThreadLocal CUDA graph capture (with PDL enabled)
        cudaGraph_t graph = nullptr;
        cudaGraphExec_t exec = nullptr;
        if (!ck(cudaStreamBeginCapture(s, cudaStreamCaptureModeThreadLocal), "begin capture")) return false;
        {
            K::PdlScope pdl(true);
            K::native_quantize_q8_1(b.x, b.xq, n_in, T, s);
            K::native_mmvq(fmt.type, b.w, b.xq, b.y_wide, n_in, n_out, T, s);
        }
        if (!ck(cudaStreamEndCapture(s, &graph), "end capture") ||
            !ck(cudaGraphInstantiate(&exec, graph, nullptr, nullptr, 0), "instantiate") ||
            !ck(cudaGraphLaunch(exec, s), "launch graph")) {
            if (exec) cudaGraphExecDestroy(exec);
            if (graph) cudaGraphDestroy(graph);
            return false;
        }

        for (int j = 0; j < T; ++j) {
            K::native_mmvq(fmt.type, b.w, b.xq + std::size_t(j) * qcol,
                           b.y_ref + std::size_t(j) * n_out, n_in, n_out, 1, s);
        }
        if (!ck(cudaStreamSynchronize(s), "graph sync")) {
            cudaGraphExecDestroy(exec);
            cudaGraphDestroy(graph);
            return false;
        }
        cudaGraphExecDestroy(exec);
        cudaGraphDestroy(graph);

        std::vector<uint32_t> aw(std::size_t(T) * n_out), ar(std::size_t(T) * n_out);
        if (!ck(cudaMemcpy(aw.data(), b.y_wide, ybytes, cudaMemcpyDeviceToHost), "g d2h w") ||
            !ck(cudaMemcpy(ar.data(), b.y_ref, ybytes, cudaMemcpyDeviceToHost), "g d2h r")) {
            return false;
        }
        long long diff = 0;
        for (std::size_t i = 0; i < aw.size(); ++i) diff += (aw[i] != ar[i]);
        std::printf("  %-4s T=%d graph capture: %s (%lld diffs)\n", fmt.name, T, diff == 0 ? "ok" : "FAIL", diff);
        if (diff != 0) all_ok = false;
    }
    return all_ok;
}

bool test_width_invariance_and_control(cudaStream_t s) {
    namespace K = basalt::kernels;
    std::printf("\n=== Position/width invariance & a changed code as control ===\n");
    bool all_ok = true;
    const int n_in = 2048, n_out = 3072, maxT = 64;
    const std::size_t qall = K::native_q8_1_bytes(n_in, maxT);

    for (const FormatSpec& fmt : FORMATS) {
        const std::size_t wbytes = K::native_mmvq_weight_bytes(fmt.type, n_in, n_out);
        std::mt19937 rng(5555u + unsigned(fmt.type));
        std::vector<uint8_t> hw;
        fill_weights(hw, fmt, n_in, n_out, rng);
        std::vector<float> hx(std::size_t(maxT) * n_in);
        std::normal_distribution<float> nd(0.0f, 1.0f);
        for (float& v : hx) v = nd(rng);
        // Copy column 0 into columns 7, 19, and 63 so we test position & width independence simultaneously.
        for (int dst : {7, 19, 63}) {
            std::copy_n(hx.data(), n_in, hx.data() + std::size_t(dst) * n_in);
        }

        CaseBufs b;
        if (!ck(cudaMalloc(&b.w, wbytes), "inv malloc w") ||
            !ck(cudaMalloc(&b.xq, qall), "inv malloc xq") ||
            !ck(cudaMalloc(&b.x, hx.size() * sizeof(float)), "inv malloc x") ||
            !ck(cudaMalloc(&b.y_wide, std::size_t(maxT) * n_out * sizeof(float)), "inv malloc yw") ||
            !ck(cudaMalloc(&b.y_ref, std::size_t(maxT) * n_out * sizeof(float)), "inv malloc yr")) {
            return false;
        }
        if (!ck(cudaMemcpy(b.w, hw.data(), wbytes, cudaMemcpyHostToDevice), "inv cpy w") ||
            !ck(cudaMemcpy(b.x, hx.data(), hx.size() * sizeof(float), cudaMemcpyHostToDevice), "inv cpy x")) {
            return false;
        }
        K::native_quantize_q8_1(b.x, b.xq, n_in, maxT, s);

        // Exact single-column reference for col 0
        K::native_mmvq(fmt.type, b.w, b.xq, b.y_ref, n_in, n_out, 1, s);
        std::vector<uint32_t> ref0(n_out), col(n_out);
        if (!ck(cudaStreamSynchronize(s), "inv sync ref") ||
            !ck(cudaMemcpy(ref0.data(), b.y_ref, std::size_t(n_out) * 4, cudaMemcpyDeviceToHost), "inv d2h ref")) {
            return false;
        }

        const int check_cases[][2] = {{15, 7}, {32, 19}, {64, 63}};
        long long inv_diffs = 0;
        for (const auto& cc : check_cases) {
            const int T = cc[0], pos = cc[1];
            K::native_mmvq(fmt.type, b.w, b.xq, b.y_wide, n_in, n_out, T, s);
            if (!ck(cudaStreamSynchronize(s), "inv sync wide") ||
                !ck(cudaMemcpy(col.data(), b.y_wide + std::size_t(pos) * n_out, std::size_t(n_out) * 4,
                               cudaMemcpyDeviceToHost), "inv d2h col")) {
                return false;
            }
            for (int r = 0; r < n_out; ++r) inv_diffs += (col[r] != ref0[r]);
        }

        // Negative control: with one activation code of column 0 off by one, column 0 of 16 must differ from the reference
        uint8_t* const code = (uint8_t*) b.xq + 4;
        uint8_t v = 0;
        if (!ck(cudaMemcpy(&v, code, 1, cudaMemcpyDeviceToHost), "ctrl read code")) return false;
        v ^= 1;
        if (!ck(cudaMemcpy(code, &v, 1, cudaMemcpyHostToDevice), "ctrl write code")) return false;
        K::native_mmvq(fmt.type, b.w, b.xq, b.y_wide, n_in, n_out, 16, s);
        if (!ck(cudaStreamSynchronize(s), "ctrl sync") ||
            !ck(cudaMemcpy(col.data(), b.y_wide, std::size_t(n_out) * 4, cudaMemcpyDeviceToHost), "ctrl d2h")) {
            return false;
        }
        long long ctrl_diffs = 0;
        for (int r = 0; r < n_out; ++r) ctrl_diffs += (col[r] != ref0[r]);
        const bool ok = (inv_diffs == 0) && (ctrl_diffs > 0);
        std::printf("  %-4s invariance diffs=%lld, control diffs=%lld: %s\n",
                    fmt.name, inv_diffs, ctrl_diffs, ok ? "ok" : "FAIL");
        if (!ok) all_ok = false;
    }
    return all_ok;
}

bool test_invalid_args(cudaStream_t s) {
    namespace K = basalt::kernels;
    uint8_t* buf = nullptr;
    if (!ck(cudaMalloc(&buf, 65536), "inv malloc")) return false;
    bool ok = true;
    auto expect_throw = [&](const char* label, auto fn) {
        try {
            fn();
            std::printf("FAIL invalid arg %s: did not throw\n", label);
            ok = false;
        } catch (const std::invalid_argument&) {
        } catch (const std::exception& e) {
            std::printf("FAIL invalid arg %s: wrong exception: %s\n", label, e.what());
            ok = false;
        }
    };
    expect_throw("null stream", [&] { K::native_mmvq(13, buf, buf, reinterpret_cast<float*>(buf), 256, 32, 16, nullptr); });
    expect_throw("misaligned w", [&] { K::native_mmvq(13, buf + 2, buf, reinterpret_cast<float*>(buf), 256, 32, 16, s); });
    expect_throw("n_out=0", [&] { K::native_mmvq(14, buf, buf, reinterpret_cast<float*>(buf), 256, 0, 16, s); });
    expect_throw("bad n_in", [&] { K::native_mmvq(14, buf, buf, reinterpret_cast<float*>(buf), 128, 32, 16, s); });
    cudaFree(buf);
    std::printf("invalid-arg validation: %s\n", ok ? "ok" : "FAIL");
    return ok;
}

void run_bench(cudaStream_t s) {
    namespace K = basalt::kernels;
    std::printf("\n=== --bench: wide exact MMA vs 8-col tiled baseline (L2-cold & L2-warm) ===\n");
    struct BenchCase {
        const char* label;
        FormatSpec fmt;
        int n_in, n_out;
    };
    const BenchCase cases[] = {
        {"Q6_K wo_b    8192->5120",  FORMATS[1], 8192, 5120},
        {"Q6_K q_b     1536->32768", FORMATS[1], 1536, 32768},
        {"Q6_K q_a     5120->1536",  FORMATS[1], 5120, 1536},
        {"Q6_K output  5120->129280",FORMATS[1], 5120, 129280},
        {"Q5_K shexp   5120->2048",  FORMATS[2], 5120, 2048},
        {"Q5_K shexp   2048->5120",  FORMATS[2], 2048, 5120},
        {"Q4_K dense   5120->5120",  FORMATS[3], 5120, 5120},
        {"Q8_0 shexp   5120->2048",  FORMATS[0], 5120, 2048},
        {"Q8_0 dense   8192->5120",  FORMATS[0], 8192, 5120},
    };
    cudaEvent_t e0 = nullptr, e1 = nullptr;
    cudaEventCreate(&e0);
    cudaEventCreate(&e1);

    for (const BenchCase& bc : cases) {
        const std::size_t wbytes = K::native_mmvq_weight_bytes(bc.fmt.type, bc.n_in, bc.n_out);
        // Rotate across enough copies to exceed 160 MiB L2 for cold timing (capped at 12 copies)
        const int n_copies = std::max(1, std::min(12, int((180ull * 1024 * 1024 + wbytes - 1) / wbytes)));
        std::vector<uint8_t*> ws(n_copies, nullptr);
        std::mt19937 rng(42u + unsigned(bc.n_in) + unsigned(bc.n_out));
        std::vector<uint8_t> hw;
        fill_weights(hw, bc.fmt, bc.n_in, bc.n_out, rng);
        bool alloc_ok = true;
        for (int c = 0; c < n_copies; ++c) {
            if (cudaMalloc(&ws[c], wbytes) != cudaSuccess ||
                cudaMemcpy(ws[c], hw.data(), wbytes, cudaMemcpyHostToDevice) != cudaSuccess) {
                alloc_ok = false;
                break;
            }
        }
        const int maxT = 64;
        const std::size_t qcol = K::native_q8_1_bytes(bc.n_in, 1);
        const std::size_t qall = K::native_q8_1_bytes(bc.n_in, maxT);
        uint8_t* xq = nullptr;
        float* dx = nullptr;
        float* dy = nullptr;
        if (!alloc_ok ||
            cudaMalloc(&xq, qall) != cudaSuccess ||
            cudaMalloc(&dx, std::size_t(maxT) * bc.n_in * sizeof(float)) != cudaSuccess ||
            cudaMalloc(&dy, std::size_t(maxT) * bc.n_out * sizeof(float)) != cudaSuccess) {
            for (auto* p : ws) cudaFree(p);
            cudaFree(xq); cudaFree(dx); cudaFree(dy);
            std::printf("skip %s (OOM)\n", bc.label);
            continue;
        }
        std::vector<float> hx(std::size_t(maxT) * bc.n_in);
        std::normal_distribution<float> nd(0.0f, 1.0f);
        for (float& v : hx) v = nd(rng);
        cudaMemcpy(dx, hx.data(), hx.size() * sizeof(float), cudaMemcpyHostToDevice);
        K::native_quantize_q8_1(dx, xq, bc.n_in, maxT, s);
        cudaStreamSynchronize(s);

        std::printf("\n%s (%.1f MiB, %d cold copies):\n", bc.label, double(wbytes) / (1024.0 * 1024.0), n_copies);
        for (int T : {16, 32, 48, 64}) {
            auto time_us = [&](bool wide, bool cold) {
                const int iters = wbytes > 100ull * 1024 * 1024 ? 12 : 48;
                auto launch_one = [&](int it) {
                    const uint8_t* wp = ws[cold ? (it % n_copies) : 0];
                    if (wide) {
                        K::native_mmvq(bc.fmt.type, wp, xq, dy, bc.n_in, bc.n_out, T, s);
                    } else {
                        for (int c0 = 0; c0 < T; c0 += 8) {
                            K::native_mmvq(bc.fmt.type, wp, xq + std::size_t(c0) * qcol,
                                           dy + std::size_t(c0) * bc.n_out, bc.n_in, bc.n_out,
                                           std::min(8, T - c0), s);
                        }
                    }
                };
                for (int w = 0; w < 6; ++w) launch_one(w);
                cudaEventRecord(e0, s);
                for (int it = 0; it < iters; ++it) launch_one(it);
                cudaEventRecord(e1, s);
                cudaEventSynchronize(e1);
                float ms = 0.0f;
                cudaEventElapsedTime(&ms, e0, e1);
                return double(ms) * 1000.0 / double(iters);
            };
            const double cold_base = time_us(false, true);
            const double cold_wide = time_us(true, true);
            const double warm_base = time_us(false, false);
            const double warm_wide = time_us(true, false);
            std::printf("  T=%2d | cold: base %7.1f us, wide %7.1f us (%5.2fx) | warm: base %7.1f us, wide %7.1f us (%5.2fx)\n",
                        T, cold_base, cold_wide, cold_base / cold_wide,
                        warm_base, warm_wide, warm_base / warm_wide);
        }
        for (auto* p : ws) cudaFree(p);
        cudaFree(xq); cudaFree(dx); cudaFree(dy);
    }
    cudaEventDestroy(e0);
    cudaEventDestroy(e1);
}

}  // namespace

int main(int argc, char** argv) {
    bool do_bench = false;
    for (int i = 1; i < argc; ++i) {
        if (std::string(argv[i]) == "--bench") do_bench = true;
    }

    int dev = 0;
    if (!ck(cudaGetDevice(&dev), "getDevice")) return 1;
    cudaDeviceProp prop{};
    if (!ck(cudaGetDeviceProperties(&prop, dev), "getDeviceProperties")) return 1;
    std::printf("device: %s (sm_%d%d, %d SMs)\n", prop.name, prop.major, prop.minor, prop.multiProcessorCount);

    cudaStream_t s = nullptr;
    if (!ck(cudaStreamCreate(&s), "streamCreate")) return 1;

    int failures = 0;
    int checked = 0;
    const int widths[] = {9, 10, 15, 16, 17, 23, 24, 25, 31, 32, 33, 47, 48, 63, 64, 72};

    std::printf("\n=== Bitwise exactness vs T single-column calls ===\n");
    for (const FormatSpec& fmt : FORMATS) {
        const Shape k_shapes[] = {
            {256, 1}, {256, 15}, {256, 17}, {512, 33}, {768, 63},
            {1024, 513}, {1280, 1000}, {1536, 4096}, {2048, 3072}, {5120, 576}, {5120, 1536},
        };
        const Shape q8_shapes[] = {
            {32, 1}, {32, 15}, {64, 17}, {512, 33}, {992, 63},
            {1024, 513}, {1056, 1000}, {2048, 3072}, {5120, 2048},
        };
        const Shape* shapes = (fmt.type == 8) ? q8_shapes : k_shapes;
        const int n_shapes = (fmt.type == 8) ? int(sizeof(q8_shapes) / sizeof(q8_shapes[0]))
                                             : int(sizeof(k_shapes) / sizeof(k_shapes[0]));
        int fmt_fail = 0, fmt_ok = 0;
        for (int si = 0; si < n_shapes; ++si) {
            for (int T : widths) {
                // Sweep all widths on representative shapes, subset on larger shapes to keep ctest fast
                if (shapes[si].n_out >= 1536 && T != 9 && T != 16 && T != 17 && T != 32 && T != 33 && T != 64) continue;
                const bool ok = compare_case(fmt, shapes[si].n_in, shapes[si].n_out, T, 0, 0, 0, false, s);
                ++checked;
                if (ok) ++fmt_ok; else ++fmt_fail;
            }
        }
        // Off-aligned pointers (4-byte aligned, not 16-byte) and PDL scope
        for (int T : {9, 16, 32, 49}) {
            const int n_in = (fmt.type == 8) ? 1056 : 1280;
            const bool ok1 = compare_case(fmt, n_in, 521, T, 4, 4, 4, false, s);
            const bool ok2 = compare_case(fmt, n_in, 521, T, 0, 0, 0, true, s);
            checked += 2;
            if (ok1) ++fmt_ok; else ++fmt_fail;
            if (ok2) ++fmt_ok; else ++fmt_fail;
        }
        std::printf("  %-4s: %d/%d shapes+widths bitwise identical (0 diffs)\n", fmt.name, fmt_ok, fmt_ok + fmt_fail);
        failures += fmt_fail;
    }

    if (!test_graph_capture(s)) ++failures;
    if (!test_width_invariance_and_control(s)) ++failures;
    if (!test_invalid_args(s)) ++failures;

    if (do_bench && failures == 0) run_bench(s);

    cudaStreamDestroy(s);
    std::printf("\nchecked=%d failures=%d: %s\n", checked, failures, failures == 0 ? "PASS" : "FAIL");
    return failures == 0 ? 0 : 1;
}
