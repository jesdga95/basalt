// Verify dense and sparse Nano MQA with an independent, double-precision
// implementation of the ML5 indexer and softmax on the BF16 cache.
#include "models/nemochonk/attention.hpp"

#include <cuda_runtime.h>

#include <algorithm>
#include <array>
#include <cmath>
#include <cstdio>
#include <cstring>
#include <numeric>
#include <random>
#include <stdexcept>
#include <vector>

namespace {

using namespace basalt::models::nemochonk;
constexpr int channels = 16 * 256, width = 640, capacity = 32779;

void check(cudaError_t e) {
    if (e != cudaSuccess) throw std::runtime_error(cudaGetErrorString(e));
}

template <typename T>
T* allocate(size_t n) {
    T* p = nullptr;
    check(cudaMalloc(&p, sizeof(T) * n));
    return p;
}

uint16_t pack(float x) {
    uint32_t bits;
    std::memcpy(&bits, &x, sizeof(x));
    return uint16_t((bits + 0x7fffu + ((bits >> 16) & 1u)) >> 16);
}

float unpack(uint16_t b) {
    const uint32_t bits = uint32_t(b) << 16;
    float x;
    std::memcpy(&x, &bits, sizeof(x));
    return x;
}

struct Projections {
    float q[channels], k[256], v[256], iq[512], ik[128], iw[4];
};

std::vector<double> reference(const Projections& x, const uint16_t* kv, int n) {
    std::vector<int> selected(n);
    std::iota(selected.begin(), selected.end(), 0);
    if (n > 2048) {
        std::vector<double> scores(n);
        for (int j = 0; j < n; ++j) {
            const auto* key = kv + width * j + 512;
            for (int h = 0; h < 4; ++h) {
                double dot = 0;
                for (int i = 0; i < 128; ++i) dot += double(x.iq[h * 128 + i]) * unpack(key[i]);
                scores[j] += x.iw[h] / std::sqrt(4. * 128.) * std::max(dot, 0.);
            }
        }
        std::stable_sort(selected.begin(), selected.end(), [&](int a, int b) { return scores[a] > scores[b]; });
        selected.resize(2048);
    }
    std::vector<double> ref(channels), logits(selected.size());
    for (int h = 0; h < 16; ++h) {
        for (size_t j = 0; j < selected.size(); ++j) {
            const auto* key = kv + width * selected[j];
            double dot = 0.;
            for (int d = 0; d < 256; ++d) dot += double(x.q[h * 256 + d]) * unpack(key[d]);
            logits[j] = dot / std::sqrt(256.);
        }
        const double peak = *std::max_element(logits.begin(), logits.end());
        double denom = 0.;
        for (size_t j = 0; j < selected.size(); ++j) {
            const double w = std::exp(logits[j] - peak);
            denom += w;
            const auto* value = kv + width * selected[j] + 256;
            for (int d = 0; d < 256; ++d) ref[h * 256 + d] += w * unpack(value[d]);
        }
        for (int d = 0; d < 256; ++d) ref[h * 256 + d] /= denom;
    }
    return ref;
}

void run() {
    std::mt19937 rng(1731);
    std::normal_distribution<float> normal;
    std::vector<uint16_t> kv(size_t(capacity) * width);
    for (auto& b : kv) b = pack(normal(rng));
    auto* cache = allocate<uint16_t>(kv.size());
    auto* scratch = allocate<uint8_t>(attention_scratch_bytes(capacity));
    auto* x = allocate<Projections>(1);
    auto* pos = allocate<int>(1);
    auto* y = allocate<float>(channels);
    cudaStream_t stream{};
    check(cudaStreamCreateWithFlags(&stream, cudaStreamNonBlocking));
    check(cudaMemcpy(cache, kv.data(), kv.size() * sizeof(uint16_t), cudaMemcpyHostToDevice));
    auto launch = [&](int bucket) {
        attention(pos, capacity, bucket, x->q, x->k, x->v, bucket > 2048 ? x->iq : nullptr, x->ik,
                  bucket > 2048 ? x->iw : nullptr, cache, scratch, y, stream);
    };
    for (int bucket : {2048, 4096, capacity}) {
        cudaGraph_t graph{};
        cudaGraphExec_t exec{};
        check(cudaStreamBeginCapture(stream, cudaStreamCaptureModeThreadLocal));
        launch(bucket);
        check(cudaStreamEndCapture(stream, &graph));
        check(cudaGraphInstantiate(&exec, graph, 0));
        std::vector<int> lengths;
        if (bucket == 2048) lengths = {1, 64, 65, 2048, 17};
        else if (bucket == 4096) lengths = {2049, 3007, 4096};
        else lengths = {capacity};
        for (int n : lengths) {
            const int p = n - 1;
            Projections h{};
            for (auto& f : h.q) f = normal(rng);
            for (auto& f : h.k) f = normal(rng);
            for (auto& f : h.v) f = normal(rng);
            for (auto& f : h.ik) f = normal(rng);
            for (auto& f : h.iq) f = normal(rng);
            if (n == 3007) std::fill_n(h.iq, 512, 0.f);   // tied scores favor the first positions
            h.iw[0] = 0.9f;
            h.iw[1] = -0.5f;
            h.iw[2] = 0.3f;
            h.iw[3] = 1.05f;
            auto* expected = kv.data() + p * width;
            for (int i = 0; i < width; ++i)
                expected[i] = pack(i < 256 ? h.k[i] : i < 512 ? h.v[i - 256] : h.ik[i - 512]);
            const auto ref = reference(h, kv.data(), n);
            check(cudaMemcpy(x, &h, sizeof(h), cudaMemcpyHostToDevice));
            check(cudaMemcpy(pos, &p, sizeof(p), cudaMemcpyHostToDevice));
            check(cudaGraphLaunch(exec, stream));
            check(cudaStreamSynchronize(stream));
            std::array<uint16_t, width> row{};
            check(cudaMemcpy(row.data(), cache + p * width, sizeof(row), cudaMemcpyDeviceToHost));
            if (std::memcmp(row.data(), expected, sizeof(row))) throw std::runtime_error("cache row mismatch");
            std::array<float, channels> actual{}, replay{};
            check(cudaMemcpy(actual.data(), y, sizeof(actual), cudaMemcpyDeviceToHost));
            double peak = 0., error = 0.;
            for (int j = 0; j < channels; ++j) {
                if (!std::isfinite(actual[j])) throw std::runtime_error("nonfinite attention output");
                peak = std::max(peak, std::abs(ref[j]));
                error = std::max(error, std::abs(actual[j] - ref[j]));
            }
            std::printf("n=%d, bucket=%d, max abs %.7g, relative to token peak %.7g\n", n, bucket, error, error / peak);
            if (error > peak * 1e-5) throw std::runtime_error("attention mismatch");
            // Same token alone, using the largest bucket to exercise padding.
            check(cudaMemsetAsync(y, 0xff, sizeof(replay), stream));
            launch(capacity);
            check(cudaStreamSynchronize(stream));
            check(cudaMemcpy(replay.data(), y, sizeof(replay), cudaMemcpyDeviceToHost));
            if (std::memcmp(actual.data(), replay.data(), sizeof(actual)))
                throw std::runtime_error("bucket or graph changed output bits");
            if (n == 17 || n == 2048 || n == 2049 || n == capacity) {
                cudaEvent_t start{}, stop{};
                check(cudaEventCreate(&start));
                check(cudaEventCreate(&stop));
                check(cudaEventRecord(start, stream));
                constexpr int rounds = 32;
                for (int r = 0; r < rounds; ++r) check(cudaGraphLaunch(exec, stream));
                check(cudaEventRecord(stop, stream));
                check(cudaEventSynchronize(stop));
                float ms = 0;
                check(cudaEventElapsedTime(&ms, start, stop));
                const double us = ms * 1e3 / rounds;
                const double flops = 4. * channels * std::min(n, 2048) + (n > 2048 ? 2. * 512 * n : 0.);
                std::printf("  %.2f us/call, %.3f TFLOP/s (QK, PV and index dots)\n", us, flops / (us * 1e6));
                check(cudaEventDestroy(stop));
                check(cudaEventDestroy(start));
            }
        }
        check(cudaGraphExecDestroy(exec));
        check(cudaGraphDestroy(graph));
    }
    // Include a partial query tile, the sparse boundary and a block
    // straddling a power-of-two bucket. No row may see a later key.
    constexpr int batch = 19;
    std::vector<float> rows(batch*(channels+2*256+512+128+4));
    for (auto& f : rows) f = normal(rng);
    auto* q = allocate<float>(rows.size());
    auto* k = q+batch*channels;
    auto* v = k+batch*256;
    auto* iq = v+batch*256;
    auto* ik = iq+batch*512;
    auto* iw = ik+batch*128;
    auto* bp = allocate<int>(batch);
    auto* result = allocate<float>(batch*channels);
    check(cudaMemcpy(q, rows.data(), rows.size()*sizeof(float), cudaMemcpyHostToDevice));
    for (int first : {0, 2040, 4090}) {
        int positions[batch];
        std::iota(positions,positions+batch,first);
        const int bucket = first == 0 ? 2048 : first == 2040 ? 4096 : 8192;
        check(cudaMemcpy(bp,positions,sizeof(positions),cudaMemcpyHostToDevice));
        attention(bp,capacity,bucket,q,k,v,iq,ik,iw,cache,scratch,result,stream,batch);
        std::vector<float> batched(batch*channels), single(batch*channels);
        check(cudaMemcpyAsync(batched.data(),result,batched.size()*sizeof(float),cudaMemcpyDeviceToHost,stream));
        check(cudaMemcpyAsync(cache,kv.data(),kv.size()*sizeof(uint16_t),cudaMemcpyHostToDevice,stream));
        for (int i = 0; i < batch; ++i)
            attention(bp+i,capacity,bucket,q+i*channels,k+i*256,v+i*256,iq+i*512,ik+i*128,iw+i*4,
                      cache,scratch,result+i*channels,stream);
        check(cudaMemcpyAsync(single.data(),result,single.size()*sizeof(float),cudaMemcpyDeviceToHost,stream));
        check(cudaStreamSynchronize(stream));
        if (single != batched) throw std::runtime_error("batched attention differs from serial");
        check(cudaMemcpy(cache,kv.data(),kv.size()*sizeof(uint16_t),cudaMemcpyHostToDevice));
    }
    check(cudaFree(q));
    check(cudaFree(bp));
    check(cudaFree(result));
    check(cudaStreamDestroy(stream));
    check(cudaFree(y));
    check(cudaFree(pos));
    check(cudaFree(x));
    check(cudaFree(scratch));
    check(cudaFree(cache));
}

}  // namespace

int main() {
    try {
        run();
        std::puts("PASS");
        return 0;
    } catch (const std::exception& e) {
        std::printf("FAIL: %s\n", e.what());
        return 1;
    }
}
