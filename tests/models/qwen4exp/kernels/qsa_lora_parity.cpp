// Load a reproducible adapter, replay its two projections in a graph and compare to double precision.
#include "basalt/kernels/bf16_bits.hpp"
#include "basalt/kernels/f16_bits.hpp"
#include "basalt/models/qwen4exp/decode/layout.hpp"
#include "basalt/models/qwen4exp/kernels/qsa_lora.hpp"

#include <cuda_runtime.h>

#include <algorithm>
#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <filesystem>
#include <fstream>
#include <random>
#include <vector>

namespace {
using namespace basalt::core;
using namespace basalt::kernels;
constexpr int layer = 39, cols = 2048, rank = 8;
constexpr int widths[] = {8192, 512};

void check(bool ok, const char* why) {
    if (!ok) {
        std::printf("FAIL: %s\n", why);
        std::exit(1);
    }
}

void cu(cudaError_t result) {
    check(result == cudaSuccess, cudaGetErrorString(result));
}

template<class T>
void put(std::ofstream& file, const T& value) {
    file.write(reinterpret_cast<const char*>(&value), sizeof(value));
}

using Matrices = std::vector<std::vector<float>>;

Matrices fixture(const std::string& path) {
    std::ofstream file(path, std::ios::binary);
    file.write("TJLORA01", 8);
    put(file, uint32_t{1});
    put(file, uint32_t{2});
    std::mt19937 rng(2788);
    Matrices matrices;
    for (int proj = 0; proj < 2; ++proj) {
        put(file, layer);
        put(file, proj);
        put(file, cols);
        put(file, widths[proj]);
        put(file, rank);
        put(file, 2.0f);
        auto& w = matrices.emplace_back((cols + widths[proj]) * rank);
        for (auto& x : w) x = (int(rng() % 2001) - 1000) * 0.00001f;
        file.write(reinterpret_cast<const char*>(w.data()), (std::streamsize) (w.size() * sizeof(float)));
    }
    file.close();
    check(file.good(), "writing adapter");
    return matrices;
}

void parity(const QsaLoraProjection& p, const std::vector<float>& weights, int mode) {
    constexpr int max_rows = QsaLoraProjection::chunk + 1;
    std::mt19937 rng(72);
    std::vector<float> x(max_rows * cols), y(max_rows * p.out);
    std::vector<uint16_t> half(x.size()), bf(y.size());
    for (size_t i = 0; i < x.size(); ++i) {
        x[i] = (int(rng() % 2001) - 1000) * 0.001f;
        half[i] = f16_from_f32(x[i]);
        if (mode) x[i] = f32_from_f16(half[i]);
    }
    for (size_t i = 0; i < y.size(); ++i) {
        y[i] = (int(rng() % 2001) - 1000) * 0.001f;
        bf[i] = bf16_from_f32(y[i]);
        if (mode == 2) y[i] = f32_from_bf16(bf[i]);
    }
    for (int t : {7, max_rows - 1}) {
        std::copy_n(x.data(), cols, x.data() + t * cols);
        std::copy_n(half.data(), cols, half.data() + t * cols);
        std::copy_n(y.data(), p.out, y.data() + t * p.out);
        std::copy_n(bf.data(), p.out, bf.data() + t * p.out);
    }
    float* dx = nullptr;
    float* dy = nullptr;
    cu(cudaMalloc(&dx, x.size() * sizeof(float)));
    cu(cudaMalloc(&dy, y.size() * sizeof(float)));
    if (mode) cu(cudaMemcpy(dx, half.data(), half.size() * 2, cudaMemcpyHostToDevice));
    else cu(cudaMemcpy(dx, x.data(), x.size() * 4, cudaMemcpyHostToDevice));
    cudaStream_t stream;
    cu(cudaStreamCreate(&stream));
    std::vector<float> out(y.size()), first;
    double max_abs = 0, max_rel = 0;
    for (int rows : {1, 8, max_rows}) {
        if (mode == 2) cu(cudaMemcpy(dy, bf.data(), bf.size() * 2, cudaMemcpyHostToDevice));
        else cu(cudaMemcpy(dy, y.data(), y.size() * 4, cudaMemcpyHostToDevice));
        cudaGraph_t graph;
        cudaGraphExec_t exec;
        cu(cudaStreamBeginCapture(stream, cudaStreamCaptureModeGlobal));
        if (mode == 0) p.add(dx, dy, rows, stream);
        if (mode == 1) p.add((uint16_t*) dx, dy, rows, stream);
        if (mode == 2) p.add_bf16((uint16_t*) dx, (uint16_t*) dy, rows, stream);
        cu(cudaStreamEndCapture(stream, &graph));
        cu(cudaGraphInstantiate(&exec, graph, 0));
        cu(cudaGraphLaunch(exec, stream));
        cu(cudaStreamSynchronize(stream));
        if (mode == 2) {
            std::vector<uint16_t> got(rows * p.out);
            cu(cudaMemcpy(got.data(), dy, got.size() * 2, cudaMemcpyDeviceToHost));
            std::transform(got.begin(), got.end(), out.begin(), f32_from_bf16);
        } else {
            cu(cudaMemcpy(out.data(), dy, (size_t) rows * p.out * 4, cudaMemcpyDeviceToHost));
        }
        if (rows == 1) first.assign(out.begin(), out.begin() + p.out);
        for (int t : {0, rows - 1})
            check(std::memcmp(out.data() + t * p.out, first.data(), p.out * sizeof(float)) == 0, "row identity");
        for (int t = 0; t < rows; ++t) {
            double tmp[rank] = {};
            for (int r = 0; r < rank; ++r)
                for (int j = 0; j < cols; ++j)
                    tmp[r] += double(x[t * cols + j]) * weights[r * cols + j];
            for (int i = 0; i < p.out; ++i) {
                const int at = t * p.out + i;
                double ref = y[at];
                for (int r = 0; r < rank; ++r)
                    ref += 2.0 * tmp[r] * weights[(cols + i) * rank + r];
                const double diff = std::abs(out[at] - ref);
                max_abs = std::max(max_abs, diff);
                max_rel = std::max(max_rel, diff / std::max(1e-12, std::abs(ref)));
                check(diff <= 2e-7 + (mode == 2 ? 0.004 : 1e-6) * std::abs(ref), "CPU reference");
            }
        }
        if (mode == 0 && rows <= 8) {
            cudaEvent_t start, end;
            cu(cudaEventCreate(&start));
            cu(cudaEventCreate(&end));
            for (int i = 0; i < 20; ++i) cu(cudaGraphLaunch(exec, stream));
            cu(cudaEventRecord(start, stream));
            for (int i = 0; i < 1000; ++i) cu(cudaGraphLaunch(exec, stream));
            cu(cudaEventRecord(end, stream));
            cu(cudaEventSynchronize(end));
            float ms = 0;
            cu(cudaEventElapsedTime(&ms, start, end));
            const double bytes = 4.0 * (weights.size() + (size_t) rows * (cols + 2 * rank + 2 * p.out));
            std::printf("width=%d rows=%d %.4f us/call %.2f GB/s (logical)\n", p.out, rows, ms, bytes / (ms * 1000));
            cu(cudaEventDestroy(start));
            cu(cudaEventDestroy(end));
        }
        cu(cudaGraphExecDestroy(exec));
        cu(cudaGraphDestroy(graph));
    }
    std::printf("width=%d format=%d max_abs=%.8g max_rel=%.8g row_identity=ok\n", p.out, mode, max_abs, max_rel);
    cu(cudaStreamDestroy(stream));
    cu(cudaFree(dx));
    cu(cudaFree(dy));
}
}  // namespace

int main(int argc, char** argv) {
    if (argc == 3 && std::strcmp(argv[1], "--write-fixture") == 0) {
        fixture(argv[2]);
        return 0;
    }
    const auto path = std::filesystem::temp_directory_path() / ("qsa-lora-" + std::to_string(std::random_device{}()));
    const auto matrices = fixture(path.string());
    ModelGeometry g;
    g.n_layers = 40;
    g.n_embd = cols;
    g.n_head = 16;
    g.n_head_kv = 2;
    QsaLora lora;
    std::string err;
    if (!lora.load(path.string(), 1.0f, g, err)) check(false, err.c_str());
    check(lora.bytes() == 442368, "adapter allocation");
    check(!lora.layers()[3].v.active(), "untargeted layer");
    auto bad = g;
    bad.n_head = 24;
    check(!lora.load(path.string(), 1.0f, bad, err), "wrong geometry");
    std::filesystem::resize_file(path, std::filesystem::file_size(path) - 1);
    check(!lora.load(path.string(), 1.0f, g, err), "short payload");
    std::filesystem::remove(path);
    for (int mode : {0, 1, 2}) {
        parity(lora.layers()[layer].q, matrices[0], mode);
        parity(lora.layers()[layer].v, matrices[1], mode);
    }
    return 0;
}
