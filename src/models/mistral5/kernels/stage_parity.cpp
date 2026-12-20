// Mistral 5 RAM staging: compare mapped copies and masked merges exactly, then a routed
// expert with the resident GPU kernel, CPU tier and dequantized double-precision product.
#include "basalt/models/mistral5/kernels.hpp"
#include "basalt/ggml/ggml.h"
#include "basalt/kernels/cpu/native_expert.hpp"
#include "basalt/kernels/iq_kernels.hpp"
#include "basalt/kernels/native_mmvq.hpp"

#include <cuda_runtime.h>

#include <algorithm>
#include <cmath>
#include <cstdio>
#include <cstring>
#include <random>
#include <stdexcept>
#include <vector>

namespace {
using namespace basalt::models::mistral5;
namespace bk = basalt::kernels;
namespace cpu = bk::cpu;
constexpr int H = 768, F = 4096, K = 10, N = 3;
constexpr float cap = 16.f;
cudaStream_t stream;

void check(cudaError_t e) {
    if (e != cudaSuccess) throw std::runtime_error(cudaGetErrorString(e));
}
void require(bool ok, const char* message) {
    if (!ok) throw std::runtime_error(message);
}
template<class T> struct Buffer {
    T* dev = nullptr;
    T* host = nullptr;
    explicit Buffer(size_t n, bool mapped = false) {
        if (mapped) {
            check(cudaHostAlloc((void**) &host, n * sizeof(T), cudaHostAllocMapped));
            check(cudaHostGetDevicePointer((void**) &dev, host, 0));
        } else check(cudaMalloc((void**) &dev, n * sizeof(T)));
    }
    Buffer(const Buffer&) = delete;
    ~Buffer() { if (host) cudaFreeHost(host); else cudaFree(dev); }
    void put(const T* p, size_t n) { check(cudaMemcpy(dev, p, n * sizeof(T), cudaMemcpyHostToDevice)); }
    void get(T* p, size_t n) { check(cudaMemcpy(p, dev, n * sizeof(T), cudaMemcpyDeviceToHost)); }
};

template<class Op> void bench(const char* label, int count, size_t bytes, Op op) {
    cudaEvent_t a, b;
    check(cudaEventCreate(&a));
    check(cudaEventCreate(&b));
    for (int i = 0; i < 5; ++i) op();
    check(cudaEventRecord(a, stream));
    for (int i = 0; i < count; ++i) op();
    check(cudaEventRecord(b, stream));
    check(cudaEventSynchronize(b));
    float ms;
    check(cudaEventElapsedTime(&ms, a, b));
    const double us = ms * 1000. / count;
    std::printf("%s: %zu bytes, %.3f us/call, %.3f GB/s payload\n", label, bytes, us, bytes / (us * 1000.));
    check(cudaEventDestroy(a));
    check(cudaEventDestroy(b));
}

struct Fixture {
    Buffer<MoeBell> bell{1, true};
    Buffer<uint32_t> seq{1};
    Buffer<StagePlan> plans{kStagePasses};
    Buffer<int32_t> ids{kBatchCap * K};
    Buffer<unsigned long long> tab{512};
    Buffer<float> output{kBatchCap * K * H}, host_rows{kBatchCap * K * H, true};
    size_t bytes;
    Buffer<uint8_t> ram, scratch;
    explicit Fixture(size_t n) : bytes(n), ram(kRamStageCap * n, true), scratch(kRamStageCap * n) {
        *bell.host = {};
        bell.host->planned = bell.host->done = 7;
        seq.put(&bell.host->done, 1);
        check(cudaMemset(tab.dev, 0, 512 * sizeof(unsigned long long)));
        const unsigned long long resident = 1;
        tab.put(&resident, 1);
        std::vector<int32_t> choices(kBatchCap * K);
        for (int i = 0; i < kBatchCap * K; ++i) choices[i] = i % K;
        ids.put(choices.data(), choices.size());
    }
    void stage(int pass, int rows) {
        moe_stage(ids.dev + pass * kStageRows * K, rows * K, tab.dev, bell.dev, seq.dev, pass, plans.dev + pass,
                  scratch.dev, bytes, stream);
    }
    void merge(int rows, bool staged) {
        moe_merge(ids.dev, rows, K, tab.dev, host_rows.dev, output.dev, H, bell.dev, seq.dev, stream,
                  nullptr, 0, {}, staged ? plans.dev : nullptr);
    }
    void copies(std::mt19937& rng) {
        for (size_t i = 0; i < kRamStageCap * bytes; ++i) ram.host[i] = uint8_t(rng());
        auto& p = bell.host->stage[0];
        std::vector<uint8_t> copy(kRamStageCap * bytes);
        for (int n : {1, 2, 4, 8, 16, 0}) {
            p = {};
            p.count = n;
            for (int i = 0; i < n; ++i) {
                p.src[i] = (uintptr_t) (ram.dev + (kRamStageCap - 1 - i) * bytes);
                p.tok[i] = i / 2;
                p.dst[i] = i / 2 * K + 1 + i % 2;
                p.mask[i / 2] |= 1u << (1 + i % 2);
                p.start[i + 1] = i + 1;
            }
            const int rows = std::max(1, (n + 1) / 2);
            check(cudaMemset(scratch.dev, 0, copy.size()));
            stage(0, rows);
            StagePlan got;
            plans.get(&got, 1);
            require(got.count == n && got.start[n] == n, "wrong or stale plan");
            scratch.get(copy.data(), copy.size());
            for (int i = 0; i < n; ++i) {
                require(got.dst[i] == p.dst[i] && got.tok[i] == p.tok[i] && got.start[i] == i, "entry");
                require(!std::memcmp(copy.data() + i * bytes, ram.host + (kRamStageCap - 1 - i) * bytes, bytes), "copy");
            }
            require(std::all_of(copy.begin() + n * bytes, copy.end(), [](uint8_t v) { return !v; }), "copy overrun");
            bench("prepare + fetch", 32, n * bytes, [&] { stage(0, rows); });
        }
        // A completely resident pass must not consume the previous host plan.
        p.count = 1;
        check(cudaMemset(ids.dev, 0, K * sizeof(int32_t)));
        stage(0, 1);
        StagePlan empty;
        plans.get(&empty, 1);
        require(empty.count == 0 && empty.start[0] == 0, "resident pass");
        int32_t first[K];
        for (int j = 0; j < K; ++j) first[j] = j;
        ids.put(first, K);
    }
};

template<class T> void errors(const char* label, const std::vector<float>& got, const std::vector<T>& ref) {
    double mx = 0, rel = 0, sum = 0, norm = 0;
    for (size_t i = 0; i < got.size(); ++i) {
        const double diff = std::abs(double(got[i]) - ref[i]), mag = std::abs(double(ref[i]));
        mx = std::max(mx, diff);
        rel = std::max(rel, diff / std::max(mag, 1.e-12));
        sum += diff;
        norm += mag;
    }
    std::printf("%s max_abs %.8g max_rel %.8g relative_L1 %.8g\n", label, mx, rel, sum / norm);
    require(sum / norm < 0.02, "expert relative L1");
}

// Same distribution and cap as native_expert_parity_gateless. Accumulate in double
// using the actual quantized weight rows, not their unquantized inputs.
void run() {
    std::mt19937 rng(5);
    std::normal_distribution<float> weight(0.f, 0.05f), input(0.f, 8.f);
    cpu::NativeFmt f;
    std::string err;
    constexpr auto type = GGML_TYPE_MXFP4;
    require(cpu::native_fmt(type, type, H, F, f, err), "native format");
    cpu::native_fmt_gateless(f, cap);
    auto layout = bk::native_expert_layout(type, type, H, F);
    bk::native_expert_gateless(layout, cap);
    require(f.bytes == layout.bytes && f.down_off == layout.down_off, "weight layout");
    Fixture a(f.bytes);
    a.copies(rng);
    std::vector<float> x(N * H), prior(N * H), staged(N * H), resident(N * H);
    std::vector<double> hidden(N * F), ref(N * H);
    for (float& v : x) v = input(rng);
    auto matrix = [&](int rows, int cols, size_t offset, size_t stride, const auto& in, auto& out, bool relu) {
        const auto* traits = ggml_get_type_traits(type);
        std::vector<float> w(cols);
        for (int i = 0; i < rows; ++i) {
            uint8_t* row = a.ram.host + offset + i * stride;
            for (float& v : w) v = weight(rng);
            traits->from_float_ref(w.data(), row, cols);
            traits->to_float(row, w.data(), cols);
            for (int t = 0; t < N; ++t) {
                double d = 0;
                for (int j = 0; j < cols; ++j) d += double(w[j]) * in[t * cols + j];
                const double u = std::max(0., cap * std::tanh(d / cap));
                out[t * rows + i] = relu ? u * u : d;
            }
        }
    };
    matrix(F, H, 0, f.up_row, x, hidden, true);
    matrix(H, F, f.down_off, f.d_row, hidden, ref, false);
    std::vector<uint8_t> act(cpu::kNativeActBytes), hq(cpu::kNativeHBytes);
    std::vector<float> ff(F);
    for (int t = 0; t < N; ++t) {
        const void* in = act.data();
        const void* h = hq.data();
        float *temp = ff.data(), *out = prior.data() + t * H;
        cpu::native_quant_act(f, x.data() + t * H, act.data());
        cpu::native_gu_rows(f, a.ram.host, &in, 1, &temp, 0, F);
        cpu::native_quant_h(f, temp, hq.data());
        cpu::native_down_rows(f, a.ram.host, &h, 1, &out, 0, H);
    }

    Buffer<float> dx(kBatchCap * H);
    Buffer<uint8_t> q(kBatchCap * H / 32 * 36), tmp(bk::native_expert_scratch_bytes(layout, kRamStageCap));
    Buffer<uint8_t> local(f.bytes);
    local.put(a.ram.host, f.bytes);
    Buffer<StagePlan> direct(1);
    StagePlan d{};
    d.count = 1;
    d.ptr[0] = (uintptr_t) local.dev;
    d.start[1] = 1;
    direct.put(&d, 1);
    auto product = [&](StagePlan* plan, int entries) {
        bk::native_expert_grouped(layout, plan->ptr, plan->start, &plan->count, plan->dst, plan->tok,
                                  entries, entries, q.dev, tmp.dev, a.output.dev, stream);
    };
    for (int t = 0; t < N; ++t) {
        dx.put(x.data() + t * H, H);
        bk::native_quantize_q8_1(dx.dev, q.dev, H, 1, stream);
        product(direct.dev, 1);
        a.output.get(resident.data() + t * H, H);
    }

    int tested = 0;
    for (int rows : {1, 2, 4, 7, 8, 9, 16, 17, 64, 128}) {
        std::vector<float> xs(rows * H), expected(rows * K * H), out(expected.size());
        for (int r = 0; r < rows; ++r) {
            const int t = (rows - 1 - r) % N;
            std::copy_n(x.data() + t * H, H, xs.data() + r * H);
            for (int j = 0; j < K; ++j) {
                const int i = (r * K + j) * H;
                for (int c = 0; c < H; ++c) a.host_rows.host[i + c] = input(rng);
                if (j) std::copy_n(a.host_rows.host + i, H, expected.data() + i);
            }
        }
        dx.put(xs.data(), xs.size());
        bk::native_quantize_q8_1(dx.dev, q.dev, H, rows, stream);
        const size_t bytes = out.size() * sizeof(float);
        check(cudaMemset(a.output.dev, 0, bytes));
        a.merge(rows, false);
        a.output.get(out.data(), out.size());
        require(out == expected, "non-staged merge");
        check(cudaMemset(a.output.dev, 0, bytes));
        for (int first = 0; first < rows; first += kStageRows) {
            const int pass = first / kStageRows, n = std::min(kStageRows, rows - first);
            auto& p = a.bell.host->stage[pass];
            p = {};
            p.count = 1;
            p.src[0] = (uintptr_t) a.ram.dev;
            p.start[1] = n;
            for (int i = 0; i < n; ++i) {
                const int r = first + i, t = (rows - 1 - r) % N;
                p.mask[i] = 1u << 1;
                p.dst[i] = r * K + 1;
                p.tok[i] = r;
                std::copy_n(resident.data() + t * H, H, expected.data() + p.dst[i] * H);
            }
            a.stage(pass, n);
            product(a.plans.dev + pass, 2 * n);
        }
        a.merge(rows, true);
        a.output.get(out.data(), out.size());
        require(!std::memcmp(out.data(), expected.data(), bytes), "staged result, host row or resident row changed");
        // Exercise the production path separately: mapped weights, the original
        // latent rows, and CPU-order arithmetic rather than the resident product.
        check(cudaMemset(a.output.dev, 0, bytes));
        for (int first = 0; first < rows; first += kStageRows) {
            const int pass = first / kStageRows, n = std::min(kStageRows, rows - first);
            auto* plan = a.plans.dev + pass;
            moe_stage(a.ids.dev + first * K, n * K, a.tab.dev, a.bell.dev, a.seq.dev, pass, plan, nullptr, 0, stream);
            staged_product(plan, dx.dev, a.scratch.dev, a.output.dev, 2 * n, int(f.down_off), stream);
            for (int r = first; r < first + n; ++r)
                std::copy_n(prior.data() + ((rows - 1 - r) % N) * H, H, expected.data() + (r * K + 1) * H);
        }
        a.merge(rows, true);
        a.output.get(out.data(), out.size());
        require(!std::memcmp(out.data(), expected.data(), bytes), "mapped product differs from CPU or changed adjacent rows");
        if (rows <= kStageRows && (rows == 1 || rows == 4 || rows == 8))
            bench("mapped product", 100, rows * f.bytes, [&] {
                staged_product(a.plans.dev, dx.dev, a.scratch.dev, a.output.dev, 2 * rows, int(f.down_off), stream);
            });
        tested += rows;
        if (rows == 4) {
            for (int r = 0; r < N; ++r)
                std::copy_n(out.data() + (r * K + 1) * H, H, staged.data() + ((rows - 1 - r) % N) * H);
            bench("merge baseline", 500, rows * (K - 1) * H * sizeof(float), [&] { a.merge(rows, false); });
            bench("merge staged", 500, rows * (K - 2) * H * sizeof(float), [&] { a.merge(rows, true); });
            bench("grouped product", 100, f.bytes, [&] { product(a.plans.dev, 2 * rows); });
        }
    }
    std::printf("bitwise matched %d token rows (top %d); %zu bytes/expert\n", tested, K, f.bytes);
    errors("staged vs resident GPU", staged, resident);
    errors("staged vs CPU tier", staged, prior);
    errors("staged vs FP64", staged, ref);
    errors("CPU tier vs FP64", prior, ref);
}
} // namespace

int main() {
    try {
        check(cudaStreamCreate(&stream));
        run();
        check(cudaStreamDestroy(stream));
        return 0;
    } catch (const std::exception& e) {
        std::fprintf(stderr, "stage parity: %s\n", e.what());
        return 1;
    }
}
