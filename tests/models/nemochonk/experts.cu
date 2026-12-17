// CPU double reference and graph replay of the ten routed Nano experts.
#include "models/nemochonk/experts.hpp"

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
constexpr int L = 768, H = 4096, K = 10, N = 4;
static_assert(kExpertLatent == L && kExpertHidden == H && kExpertTopK == K);
static_assert(kExpertBytes == 3342336 && kExpertMatrixBytes == 1572864 && kExpertScaleBytes == 98304);

void check(cudaError_t e) {
    if (e != cudaSuccess) throw std::runtime_error(cudaGetErrorString(e));
}

template <typename T>
T* allocate(size_t n) {
    T* p = nullptr;
    check(cudaMalloc(&p, n * sizeof(T)));
    return p;
}

template <typename T>
T* upload(const std::vector<T>& values) {
    T* p = allocate<T>(values.size());
    check(cudaMemcpy(p, values.data(), values.size() * sizeof(T), cudaMemcpyHostToDevice));
    return p;
}

// Each pair of nibbles represents consecutive columns, unlike the GGUF layout.
double dot(const uint8_t* w, int row, int cols, const double* x) {
    static constexpr double code[16] = {0, .5, 1, 1.5, 2, 3, 4, 6, 0, -.5, -1, -1.5, -2, -3, -4, -6};
    const uint8_t* scales = w + kExpertMatrixBytes + row * (cols / 32);
    w += row * (cols / 2);
    double sum = 0;
    for (int j = 0; j < cols; j += 32) {
        const double scale = std::ldexp(1., int(scales[j / 32]) - 127);
        for (int k = j; k < j + 32; k += 2) {
            const int b = w[k / 2];
            sum += code[b & 15] * scale * x[k];
            sum += code[b >> 4] * scale * x[k + 1];
        }
    }
    return sum;
}

std::vector<float> verify(const char* label, const float* device, const std::vector<double>& ref) {
    std::vector<float> actual(ref.size());
    check(cudaMemcpy(actual.data(), device, actual.size() * sizeof(float), cudaMemcpyDeviceToHost));
    double peak = 0., err = 0.;
    for (int t = 0; t < N; ++t) {
        double d = 0., magnitude = 0.;
        for (size_t j = t * ref.size() / N; j < (t + 1) * ref.size() / N; ++j) {
            if (!std::isfinite(actual[j])) throw std::runtime_error("nonfinite result");
            d = std::max(d, std::abs(actual[j] - ref[j]));
            magnitude = std::max(magnitude, std::abs(ref[j]));
        }
        peak = std::max(peak, d);
        err = std::max(err, d / magnitude);
    }
    std::printf("  %s max abs %.7g, relative to token peak %.7g\n", label, peak, err);
    if (err > 1e-5) throw std::runtime_error("double reference mismatch");
    return actual;
}

// Exercise all router IDs without allocating a full layer: each table entry
// points at one of the forty parity blobs. The reference always runs on device.
void grouped(int n, int pool, int mapped_fraction, const uint8_t* blob, const uint8_t* mapped,
             cudaStream_t stream, std::mt19937& rng) {
    std::array<int, 512> order{};
    std::iota(order.begin(), order.end(), 0);
    std::shuffle(order.begin(), order.end(), rng);
    std::vector<const uint8_t*> host_table(512);
    for (int i = 0; i < pool; ++i) host_table[order[i]] = blob + (i % (N * K)) * kExpertBytes;
    std::vector<int> ids(n * K);
    std::vector<float> x(n * L), weights(n * K);
    std::normal_distribution<float> input;
    for (float& value : x) value = input(rng);
    for (int t = 0; t < n; ++t) {
        std::shuffle(order.begin(), order.begin() + pool, rng);
        std::copy_n(order.begin(), K, ids.begin() + t * K);
        float total = 0;
        for (int i = 0; i < K; ++i) total += weights[t * K + i] = 1.f + float(rng() % 100);
        for (int i = 0; i < K; ++i) weights[t * K + i] *= 3.16f / total;
    }

    auto* table = upload(host_table);
    auto* id = upload(ids);
    auto* gate = upload(weights);
    auto* in = upload(x);
    auto* scratch = allocate<uint8_t>(experts_scratch_bytes(n));
    const int count = n * (K * H + K * L + L);
    float* a = allocate<float>(count);
    float* b = a + n * K * H;
    float* y = b + n * K * L;
    for (int t = 0; t < n; ++t)
        experts(table, id + t * K, gate + t * K, in + t * L, a + t * K * H, b + t * K * L, y + t * L, stream);
    check(cudaStreamSynchronize(stream));
    std::vector<float> single(count), batch(count);
    check(cudaMemcpy(single.data(), a, count * sizeof(float), cudaMemcpyDeviceToHost));

    std::array<bool, 512> seen{};
    int total = 0, cold = 0;
    for (int e : ids) {
        if (seen[e]) continue;
        seen[e] = true;
        ++total;
        if (e % K < mapped_fraction) {
            host_table[e] = mapped + (host_table[e] - blob);
            ++cold;
        }
    }
    check(cudaMemcpy(table, host_table.data(), 512 * sizeof(*table), cudaMemcpyHostToDevice));
    check(cudaMemsetAsync(a, 0xff, count * sizeof(float), stream));
    cudaGraph_t graph{};
    cudaGraphExec_t exec{};
    check(cudaStreamBeginCapture(stream, cudaStreamCaptureModeThreadLocal));
    experts_batch(table, id, gate, in, a, b, y, n, scratch, stream);
    check(cudaStreamEndCapture(stream, &graph));
    check(cudaGraphInstantiate(&exec, graph, 0));
    cudaEvent_t start{}, stop{};
    check(cudaEventCreate(&start));
    check(cudaEventCreate(&stop));
    check(cudaEventRecord(start, stream));
    check(cudaGraphLaunch(exec, stream));
    check(cudaEventRecord(stop, stream));
    check(cudaEventSynchronize(stop));
    float ms = 0;
    check(cudaEventElapsedTime(&ms, start, stop));
    check(cudaMemcpy(batch.data(), a, count * sizeof(float), cudaMemcpyDeviceToHost));
    std::printf("batch n=%d, %d/%d active IDs mapped, %.2f us/call, %.2f us/token, %.2f GB/s mapped\n",
                n, cold, total, ms * 1e3, ms * 1e3 / n, double(cold) * kExpertBytes / (ms * 1e6));
    if (std::memcmp(batch.data(), single.data(), count * sizeof(float)))
        throw std::runtime_error("grouped output or intermediates differ from individual launches");
    check(cudaEventDestroy(stop));
    check(cudaEventDestroy(start));
    check(cudaGraphExecDestroy(exec));
    check(cudaGraphDestroy(graph));
    check(cudaFree(a));
    check(cudaFree(scratch));
    check(cudaFree(in));
    check(cudaFree(gate));
    check(cudaFree(id));
    check(cudaFree(table));
}

void run() {
    std::mt19937 rng(1729);
    std::array<int, 512> perm{};
    std::iota(perm.begin(), perm.end(), 0);
    std::shuffle(perm.begin(), perm.end(), rng);
    const std::vector<int> ids(perm.begin(), perm.begin() + N * K);
    std::vector<float> x(N * L), weights(N * K);
    std::vector<double> mid(N * K * H), partial(N * K * L), out(N * L);
    const size_t bytes = size_t(N) * K * kExpertBytes;
    uint8_t* host = nullptr;
    uint8_t* mapped = nullptr;
    check(cudaHostAlloc(&host, bytes, cudaHostAllocMapped));
    check(cudaHostGetDevicePointer(&mapped, host, 0));
    auto* blob = allocate<uint8_t>(bytes);
    for (int t = 0; t < N; ++t) {
        std::normal_distribution<float> input(0.f, t == 2 ? 18.f : 1.f);
        std::array<double, L> ref_x{};
        for (int i = 0; i < L; ++i) ref_x[i] = x[t * L + i] = input(rng);
        float total = 0;
        for (int i = 0; i < K; ++i) total += weights[t * K + i] = 1.f + float(rng() % 100);
        for (int i = t * K; i < (t + 1) * K; ++i) {
            weights[i] *= 3.16f / total;
            auto* p = host + i * kExpertBytes;
            auto* down = p + kExpertBytes / 2;
            for (auto* w : {p, down}) {
                for (int j = 0; j < kExpertMatrixBytes; ++j) w[j] = uint8_t(rng());
                for (int j = 0; j < kExpertScaleBytes; ++j)
                    w[kExpertMatrixBytes + j] = j % 137 == 0 ? 0 : uint8_t(117 + rng() % 6);
            }
            for (int r = 0; r < H; ++r) {
                const double a = 16. * std::tanh(std::max(0., dot(p, r, L, ref_x.data())) / 16.);
                mid[i * H + r] = a * a;
            }
            for (int r = 0; r < L; ++r) {
                partial[i * L + r] = dot(down, r, H, mid.data() + i * H);
                out[t * L + r] += weights[i] * partial[i * L + r];
            }
        }
    }
    check(cudaMemcpy(blob, host, bytes, cudaMemcpyHostToDevice));
    auto* table = allocate<const uint8_t*>(512);
    auto* id = upload(ids);
    auto* gate = upload(weights);
    auto* input = upload(x);
    auto* a = allocate<float>(N * K * H);
    auto* b = allocate<float>(N * K * L);
    auto* y = allocate<float>(N * L);
    auto* scratch = allocate<uint8_t>(experts_scratch_bytes(N));
    cudaStream_t stream{};
    check(cudaStreamCreateWithFlags(&stream, cudaStreamNonBlocking));
    auto launch = [&](int t) {
        experts(table, id + t * K, gate + t * K, input + t * L,
                a + t * K * H, b + t * K * L, y + t * L, stream);
    };
    cudaGraph_t graph{};
    cudaGraphExec_t exec{};
    check(cudaStreamBeginCapture(stream, cudaStreamCaptureModeThreadLocal));
    for (int t = 0; t < N; ++t) launch(t);
    check(cudaStreamEndCapture(stream, &graph));
    check(cudaGraphInstantiate(&exec, graph, 0));
    cudaEvent_t start{}, stop{};
    check(cudaEventCreate(&start));
    check(cudaEventCreate(&stop));
    std::vector<float> baseline;
    for (int on_host : {0, 5, K}) {
        std::array<const uint8_t*, 512> pointers{};
        for (int i = 0; i < N * K; ++i)
            pointers[ids[i]] = (i % K < on_host ? mapped : blob) + i * kExpertBytes;
        check(cudaMemcpy(table, pointers.data(), sizeof(pointers), cudaMemcpyHostToDevice));
        std::printf("%d/%d mapped host experts per token\n", on_host, K);
        check(cudaGraphLaunch(exec, stream));
        check(cudaStreamSynchronize(stream));
        verify("up", a, mid);
        verify("down", b, partial);
        const auto got = verify("mix", y, out);
        if (baseline.empty()) baseline = got;
        if (std::memcmp(got.data(), baseline.data(), got.size() * sizeof(float)))
            throw std::runtime_error("placement changed output bits");
        experts_batch(table, id, gate, input, a, b, y, N, scratch, stream);
        check(cudaStreamSynchronize(stream));
        verify("batch up", a, mid);
        verify("batch down", b, partial);
        const auto batch = verify("batch mix", y, out);
        if (std::memcmp(batch.data(), baseline.data(), got.size() * sizeof(float)))
            throw std::runtime_error("batch changed output bits");
        check(cudaMemsetAsync(y, 0xff, got.size() * sizeof(float), stream));
        for (int t = N - 1; t >= 0; --t) {
            launch(t);
            check(cudaStreamSynchronize(stream));
            std::array<float, L> single{};
            check(cudaMemcpy(single.data(), y + t * L, sizeof(single), cudaMemcpyDeviceToHost));
            if (std::memcmp(single.data(), baseline.data() + t * L, sizeof(single)))
                throw std::runtime_error("standalone launch differs from graph");
        }
        constexpr int rounds = 32;
        for (int trial = 0; trial < 3; ++trial) {
            check(cudaEventRecord(start, stream));
            for (int i = 0; i < rounds; ++i) check(cudaGraphLaunch(exec, stream));
            check(cudaEventRecord(stop, stream));
            check(cudaEventSynchronize(stop));
            float ms = 0;
            check(cudaEventElapsedTime(&ms, start, stop));
            const double us = ms * 1e3 / (N * rounds);
            std::printf("  %.2f us/call, %.2f GB/s (packed bytes), %.2f GB/s mapped\n",
                        us, K * kExpertBytes / (us * 1e3), on_host * kExpertBytes / (us * 1e3));
        }
    }
    check(cudaEventDestroy(stop));
    check(cudaEventDestroy(start));
    check(cudaGraphExecDestroy(exec));
    check(cudaGraphDestroy(graph));
    grouped(2, 10, K, blob, mapped, stream, rng);
    grouped(13, 30, 0, blob, mapped, stream, rng);
    grouped(51, 40, 5, blob, mapped, stream, rng);
    grouped(52, 40, 5, blob, mapped, stream, rng);
    grouped(256, 10, K, blob, mapped, stream, rng);
    grouped(256, 512, K, blob, mapped, stream, rng);
    grouped(1024, 512, K, blob, mapped, stream, rng);
    check(cudaStreamDestroy(stream));
    for (auto* p : {gate, input, a, b, y}) check(cudaFree(p));
    check(cudaFree(id));
    check(cudaFree(table));
    check(cudaFree(scratch));
    check(cudaFree(blob));
    check(cudaFreeHost(host));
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
