#include "basalt/core/lora.hpp"
#include "basalt/ggml/ggml.h"
#include "basalt/kernels/lora_merge.hpp"
#include "basalt/log.hpp"
#include "models/qwen4exp/load/lora.hpp"
#include "../core/gguf_fixture.hpp"

#include <algorithm>
#include <chrono>
#include <cmath>
#include <cstring>
#include <random>

namespace {
using namespace basalt;
using namespace basalt::core;
using namespace basalt::kernels;
using namespace basalt::models::qwen4exp;

void require(bool ok, const std::string& err) {
    if (!ok) throw std::runtime_error(err);
}

void cuda_check(cudaError_t status) {
    if (status != cudaSuccess) throw std::runtime_error(cudaGetErrorString(status));
}

void host_tests() {
    std::string err;
    std::vector<LoraSpec> specs;
    require(append_lora_specs(R"(X:\path\one.gguf,Y:\my path\two.gguf:0.75)", specs, err), err);
    require(append_lora_specs(R"(Z:\three.gguf:-2e-1)", specs, err), err);
    require(specs.size() == 3 && specs[0].path == R"(X:\path\one.gguf)" && specs[0].scale == 1.0f &&
            specs[1].path == R"(Y:\my path\two.gguf)" && specs[1].scale == 0.75f &&
            specs[2].path == R"(Z:\three.gguf)" && specs[2].scale == -0.2f, "wrong Windows path or scale");
    for (auto bad : {R"(X:\path\foo.gguf:abc)", "bad.gguf:nan", "bad.gguf:+-1", "bad.gguf:1xx", "bad.gguf:", "ok.gguf,"})
        require(!append_lora_specs(bad, specs, err) && specs.size() == 3, "accepted malformed adapter list");

    const auto stamp = std::chrono::steady_clock::now().time_since_epoch().count();
    const auto path = std::filesystem::temp_directory_path() / ("basalt-lora-" + std::to_string(stamp) + ".gguf");
    struct Cleanup {
        std::filesystem::path path;
        ~Cleanup() { std::error_code ec; std::filesystem::remove(path, ec); }
    } cleanup{path};
    const auto keys = std::vector<fixture::Kv>{
        fixture::str("general.type", "adapter"), fixture::str("adapter.type", "lora"),
        fixture::str("general.architecture", "qwen4exp"), fixture::u32("adapter.lora.alpha", 6)};
    const std::string weight = "blk.0.attn_q.weight";
    std::vector<fixture::Tensor> tensors{{weight + ".lora_a", {256, 3}, 1}, {weight + ".lora_b", {3, 16}, 30}};
    auto write_factors = [&](bool change) {
        const auto gguf = fixture::write(path, keys, tensors);
        std::fstream f(path, std::ios::in | std::ios::out | std::ios::binary);
        for (size_t i = 0; i < tensors.size(); ++i) {
            f.seekp(gguf.data_start + gguf.offsets[i]);
            const auto& t = tensors[i];
            const uint16_t value = i == 0 ? (change ? 0x4000 : 0x3c00) : 0x3f80;
            for (uint64_t j = 0; j < t.shape[0] * t.shape[1]; ++j)
                f.write(reinterpret_cast<const char*>(&value), sizeof value);
        }
        require((bool) f, "failure writing synthetic LoRA payload");
    };

    write_factors(false);
    LoraAdapter adapter;
    require(load_lora({path.string(), 0.25f}, adapter, err), err);
    require(adapter.architecture == "qwen4exp" && adapter.sha256.size() == 64 && adapter.pairs.size() == 1,
            "wrong adapter metadata");
    auto& pair = adapter.pairs.front();
    require(pair.target == weight && pair.scale == 0.5f && pair.a.to_float().front() == 1.0f &&
            pair.b.to_float().back() == 1.0f, "wrong pair scale or factor data");

    WeightRef ref;
    ref.ne0 = 256;
    ref.ne1 = 16;
    ref.native_data = &ref;  // only the metadata is examined in this test
    ref.native_type = GGML_TYPE_Q6_K;
    require(validate_lora_target(pair, &ref, err), err);
    require(!validate_lora_target(pair, nullptr, err) && err.find("unknown") != err.npos, "accepted unknown target");
    ref.native_type = GGML_TYPE_Q5_0;
    require(!validate_lora_target(pair, &ref, err) && err.find("unsupported") != err.npos, "accepted Q5_0 target");
    ref.native_type = GGML_TYPE_Q8_0;
    ref.ne1 = 32;
    require(!validate_lora_target(pair, &ref, err) && err.find("shape") != err.npos, "accepted mismatched target shape");
    ref.native_data = nullptr;
    require(!validate_lora_target(pair, &ref, err), "accepted a weight without a NativeDense binding");

    const auto sha = adapter.sha256;
    adapter = {};
    write_factors(true);
    require(load_lora({path.string(), 0.25f}, adapter, err), err);
    require(sha != adapter.sha256, "same path with changed contents kept the same identity");
    adapter = {};
    tensors[1].shape[0] = 4;
    write_factors(false);
    require(!load_lora({path.string()}, adapter, err) && err.find("rank mismatch") != err.npos, "accepted bad rank");
    tensors.pop_back();
    write_factors(false);
    require(!load_lora({path.string()}, adapter, err) && err.find("unmatched") != err.npos, "accepted unmatched factor");
    tensors.push_back({weight + ".lora_b", {3, 16}, 30});
    fixture::write(path, keys, tensors, 1);
    require(!load_lora({path.string()}, adapter, err) && err.find("payload") != err.npos, "accepted truncated factor");

    model::GpuCards gpus;
    gpus.cards.resize(1);
    require(validate_lora_gpu(1, gpus, err), err);
    gpus.cards.resize(2);
    for (auto mode : {program::GpuMode::Peer, program::GpuMode::Split, program::GpuMode::Tensor}) {
        gpus.mode = mode;
        require(!validate_lora_gpu(1, gpus, err) && err.find("single GPU") != err.npos, "accepted multi-GPU mode");
    }
    gpus.mode = program::GpuMode::Split;
    gpus.cards.resize(1);
    require(!validate_lora_gpu(1, gpus, err), "accepted same-GPU layer split");
    log::info("basalt lora test", "Windows specs, GGUF pairs, content identity, target validation and GPU-mode refusal passed");
}

void gpu_case(LoraMerger& merger, ggml_type type, int in, int out, bool stacked, int rank = 32) {
    const auto* quant = ggml_get_type_traits(type);
    const int64_t n = (int64_t) in * out;
    const size_t bytes = (size_t) (n / quant->blck_size) * quant->type_size;
    std::mt19937 random(183);
    std::uniform_real_distribution<float> uniform(-1.0f, 1.0f);
    auto values = [&](size_t size, float amp) {
        std::vector<float> v(size);
        for (auto& x : v) x = uniform(random) * amp;
        return v;
    };
    auto base = values(n, 0.08f);
    std::fill_n(base.begin(), in, 0.0f);
    const auto a0 = values((size_t) in * rank, 0.065f);
    const auto b0 = values((size_t) out * rank, 0.065f);
    constexpr int rank2 = 11;
    const auto a1 = values((size_t) in * rank2, 0.04f);
    const auto b1 = values((size_t) out * rank2, 0.04f);
    const LoraMergeTerm terms[]{{a0.data(), b0.data(), rank, 0.8f}, {a1.data(), b1.data(), rank2, -0.41f},
                                {nullptr, nullptr, 1, 0.0f}};
    const size_t count = stacked ? 3 : 1;
    std::vector<uint8_t> original(bytes), actual(bytes), expected(bytes);
    quant->from_float_ref(base.data(), original.data(), n);
    quant->to_float(original.data(), base.data(), n);
    for (int row = 0; row < out; ++row) {
        for (int col = 0; col < in; ++col) {
            const size_t p = (size_t) row * in + col;
            double delta = 0;
            for (size_t i = 0; i < count; ++i) {
                const auto& t = terms[i];
                if (t.scale == 0.0f) continue;
                double dot = 0;
                for (int k = 0; k < t.rank; ++k)
                    dot += (double) t.a[(size_t) k * in + col] * t.b[(size_t) row * t.rank + k];
                delta += (double) t.scale * dot;
            }
            base[p] = (float) (base[p] + delta);
        }
    }
    quant->from_float_ref(base.data(), expected.data(), n);

    void* raw = nullptr;
    cuda_check(cudaMalloc(&raw, bytes));
    const auto release = [](void* p) { cudaFree(p); };
    std::unique_ptr<void, decltype(release)> d(raw, release);
    cuda_check(cudaMemcpy(d.get(), original.data(), bytes, cudaMemcpyHostToDevice));
    std::string err;
    LoraMerger closed;
    require(closed.merge(d.get(), type, in, out, terms + 2, 1, err), err);
    cuda_check(cudaMemcpy(actual.data(), d.get(), bytes, cudaMemcpyDeviceToHost));
    require(actual == original, "zero scale changed the native blocks");

    const auto start = std::chrono::steady_clock::now();
    require(merger.merge(d.get(), type, in, out, terms, count, err), err);
    const double ms = std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - start).count();
    cuda_check(cudaMemcpy(actual.data(), d.get(), bytes, cudaMemcpyDeviceToHost));
    require(actual != original, "nonzero scale did not change the native blocks");

    std::vector<float> dev(n), host(n);
    quant->to_float(actual.data(), dev.data(), n);
    quant->to_float(expected.data(), host.data(), n);
    double diff2 = 0, host2 = 0, worst = 0, reference_error = 0, actual_error = 0;
    size_t different_blocks = 0;
    for (size_t i = 0; i < bytes; i += quant->type_size)
        different_blocks += std::memcmp(actual.data() + i, expected.data() + i, quant->type_size) != 0;
    for (int64_t i = 0; i < n; ++i) {
        const double diff = (double) dev[i] - host[i];
        worst = (std::max)(worst, std::abs(diff));
        diff2 += diff * diff;
        host2 += (double) host[i] * host[i];
        const double exact = base[i];
        reference_error += (host[i] - exact) * (host[i] - exact);
        actual_error += (dev[i] - exact) * (dev[i] - exact);
    }
    const double rel = std::sqrt(diff2 / host2);
    log::info("basalt lora test", "%s %dx%d rank %d %s: max abs %.6g, relative L2 %.6g, %.1f us, %.3f weight GB/s",
              quant->type_name, in, out, rank, stacked ? "stacked" : "single", worst, rel, ms * 1000, 2 * bytes / (ms * 1e6));
    const double rmse_ratio = std::sqrt(actual_error / reference_error);
    log::info("basalt lora test", "%zu/%zu differing blocks, GPU/reference quantization RMSE %.6g",
              different_blocks, bytes / quant->type_size, rmse_ratio);
    // FP32 accumulation can move a value across a quantization boundary. Bound that difference and the
    // error introduced by requantizing the actual merged weights.
    const double worst_limit = type == GGML_TYPE_Q6_K ? 0.006 : 0.0015;
    require(worst < worst_limit && rel < 0.003 && rmse_ratio < 1.01,
            "GPU merge differs from FP64 + ggml reference");
}
} // namespace

int main(int argc, char** argv) {
    try {
        if (argc == 2 && std::strcmp(argv[1], "--host") == 0) {
            host_tests();
            return 0;
        }
        int count = 0;
        if (cudaGetDeviceCount(&count) != cudaSuccess || count == 0) return 77;
        LoraMerger merger;
        std::string err;
        require(merger.open(err), err);
        const auto start = std::chrono::steady_clock::now();
        for (auto type : {GGML_TYPE_Q8_0, GGML_TYPE_Q6_K}) {
            gpu_case(merger, type, 512, 17, false);
            gpu_case(merger, type, 512, 17, true);
        }
        gpu_case(merger, GGML_TYPE_Q8_0, 640, 2560, true);
        gpu_case(merger, GGML_TYPE_Q6_K, 2560, 10240, true);
        gpu_case(merger, GGML_TYPE_Q6_K, 8448, 3, true, 65);
        log::info("basalt lora test", "native merge and zero-scale parity passed in %.2f s",
                  std::chrono::duration<double>(std::chrono::steady_clock::now() - start).count());
        return 0;
    } catch (const std::exception& e) {
        log::error("basalt lora test", "%s", e.what());
        return 1;
    }
}
