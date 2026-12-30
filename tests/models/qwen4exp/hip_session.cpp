#include "moe_replay.hpp"
#ifdef ANDESITE_HOT_EXPERTS
#include "resident_batch.hpp"
#endif
#include "moe_dot_hip.hpp"
#include "basalt/core/hip.hpp"
#include "matched_worker.hpp"
#include "encoder_hip.hpp"
#include "matched_hip.hpp"
#include "matched_gdn_fixture.hpp"
#include "matched_q8_fixture.hpp"

#include <chrono>
#ifdef ANDESITE_HOT_EXPERTS
#include <hip/hip_runtime_api.h>
#endif

namespace {
using namespace basalt::models::qwen4exp;
using namespace basalt::core;

struct HipImage {
    void operator()(const basalt::vision::Mmproj& mp, const std::vector<float>& patches,
                    basalt::vision::Size size, std::vector<float>& out) const {
        namespace va = basalt::vision::amd;
        const size_t bytes = va::scratch_bytes(patches.size() / 768);
        if (HipDevice::memory().first < bytes) throw std::runtime_error("insufficient image budget");
        HipArena pool(bytes);
        HipModule module(vision_hip_source);
        va::encode(pool, 256, [&](auto x, auto w, auto y, va::Shape shape) {
            auto src = pool.storage().pointer(x.offset());
            auto weights = pool.storage().pointer(w.offset());
            auto dst = pool.storage().pointer(y.offset());
            void* args[]{&src, &weights, &dst, &shape};
            module.launch("vision", shape.groups, 256, args);
        }, mp, patches, size, out);
    }
};

struct Device {
    HipImage image_encoder() const { return {}; }
    using Arena = HipArena;
    using Matrix = GgufWeights<Arena>::Matrix;
    using Slice = Arena::Slice;
    struct Context {
        uint64_t alignment = 256;
    };

#ifdef ANDESITE_HOT_EXPERTS
    using Resident = matched::ResidentBatch<Device>;
    static constexpr unsigned resident_limit = 48;
    static constexpr unsigned dispatch_limit = 8;
    hipStream_t stream{};
    HipModule dot_kernel{(std::string("#define RESIDENT 1\n") + moe_dot_hip).c_str()};
    ~Device() { if (stream) (void)hipStreamDestroy(stream); }
    bool residency_enabled() const { return true; }
    auto available() const { return HipDevice::memory().first; }
    Arena make(size_t n) { return Arena(n); }

    void copy(Arena& pool, Slice weights, size_t offset, const void* src, size_t bytes) {
        if (!stream && hipStreamCreateWithFlags(&stream, hipStreamNonBlocking) != hipSuccess)
            throw std::runtime_error("expert stream creation failed");
        auto dst = pool.storage().pointer(weights.offset() + offset);
        if (hipMemcpyAsync(dst, src, bytes, hipMemcpyHostToDevice, stream) != hipSuccess) {
            (void)hipStreamSynchronize(stream);
            throw std::runtime_error("expert upload failed");
        }
    }
    void finish() {
        if (hipStreamSynchronize(stream) != hipSuccess) throw std::runtime_error("expert transfer failed");
    }
    void dot(Arena& pool, Slice in, Slice w, Slice out, matched::MoeShape shape, const void* data, float* y) {
        auto a = pool.storage().pointer(in.offset());
        auto b = pool.storage().pointer(w.offset());
        auto c = pool.storage().pointer(out.offset());
        void* args[]{&a, &b, &c, &shape.width, &shape.rows, &shape.type};
        transfer.upload(a, data, in.size());
        dot_kernel.enqueue("moe_dot", shape.rows / 8, 64, args);
        transfer.download(y, c, shape.rows * sizeof(float));
    }
#endif
    bool tiled = true;
    Arena& arena;
    HipModule module{matched_hip};
    Slice input, output;
    HipTransfer transfer{GgufSessionConfig::vocab * sizeof(float)};

    Device(const Context& gpu, Arena& a, const std::string&)
        : arena(a), input(a.allocate(matched::prompt_chunk * 128 * 9 * sizeof(uint32_t), gpu.alignment)),
          output(a.allocate(GgufSessionConfig::vocab * sizeof(float), gpu.alignment)) {}

    void* ptr(Slice s) { return arena.storage().pointer(s.offset()); }

    // Host work must complete without unwinding while a transfer is pending.
    struct Idle { void operator()() const noexcept {} };

    template<class Work = Idle>
    void delta(std::span<const float> prepared, Slice state, std::span<float> y, Work work = {}) {
        auto x = ptr(input);
        auto gates = static_cast<float*>(x) + 8192;
        auto z = ptr(state);
        void* args[]{&x, &gates, &z};
        transfer.upload(x, prepared.data(), prepared.size_bytes());
        module.enqueue("gdn", 32, 128, args);
        static_assert(std::is_nothrow_invocable_v<Work&>);
        work();
        transfer.download(y.data(), static_cast<float*>(z) + GgufSessionConfig::state_size, y.size_bytes());
    }

    template<class Work>
    void delta_verify(std::span<const float> prepared, Slice states, std::span<float> y, uint32_t bank, Work work) {
        auto x = ptr(input);
        auto gates = static_cast<float*>(x) + 8192;
        constexpr auto stride = GgufSessionConfig::state_size + 4096;
        auto z = static_cast<float*>(ptr(states)) + bank * stride;
        auto checkpoint = static_cast<float*>(ptr(states)) + (bank ^ 1) * stride;
        void* args[]{&x, &gates, &z, &checkpoint};
        transfer.upload(x, prepared.data(), matched::gdn_row * sizeof(float));
        module.enqueue("gdn_checkpoint", 32, 128, args);
        static_assert(std::is_nothrow_invocable_v<Work&>);
        work();
        transfer.download(y.data(), z + GgufSessionConfig::state_size, 4096 * sizeof(float));
        delta(prepared.subspan(matched::gdn_row), arena.slice(states, bank * stride * sizeof(float),
              stride * sizeof(float)), y.subspan(4096));
    }

    static void pack(std::span<const float> x, uint32_t* packed) {
        alignas(64) uint8_t row[128 * 34];
        ggml_get_type_traits_cpu_avx2(GGML_TYPE_Q8_0)->from_float(x.data(), row, x.size());
        const size_t blocks = x.size() / 32;
        for (size_t i = 0; i < blocks; ++i) {
            const auto* src = row + 34 * i;
            std::memcpy(packed + i * 8, src + 2, 32);
            packed[blocks * 8 + i] = uint32_t(src[0]) | (uint32_t(src[1]) << 8);
        }
    }

    std::vector<float> batch(Matrix w, std::span<const float> x) {
        const auto rows = matched::projection_rows(w.inner, w.cols, x.size());
        if (!tiled) throw std::logic_error("HIP prompt requires tiled weights");
        const auto stride = w.inner / 32 * 9;
        std::vector<uint32_t> packed(rows * stride);
        for (unsigned i = 0; i < rows; ++i)
            pack(x.subspan(i * w.inner, w.inner), packed.data() + i * stride);
        auto a = ptr(input), b = ptr(w.data), c = ptr(output);
        void* args[]{&a, &b, &c, &w.cols, &w.inner};
        std::vector<float> result(rows * w.cols);
        transfer.upload(a, packed.data(), packed.size() * sizeof(uint32_t));
        module.enqueue("q8_prompt", rows * (w.cols / 8), 64, args);
        transfer.download(result.data(), c, result.size() * sizeof(float));
        return result;
    }

    template<class Work = Idle>
    std::vector<float> apply(Matrix w, std::span<const float> x, Work work = {}) {
        if (x.size() != w.inner) throw std::logic_error("projection input width");
        auto a = ptr(input), b = ptr(w.data), c = ptr(output);
        void* args[]{&a, &b, &c, &w.cols, &w.inner};
        std::vector<float> result(w.cols);
        if (tiled) {
            // Quantize once per projection. Each block has eight code words
            // and one scale word, in separate arrays for the GPU dot loop.
            if (x.size() > 4096 || x.size() % 2048 || x.empty() || w.cols % 8)
                throw std::logic_error("invalid tiled activation shape");
            std::array<uint32_t, 128 * 9> packed;
            const size_t blocks = x.size() / 32;
            pack(x, packed.data());
            transfer.upload(a, packed.data(), blocks * 9 * sizeof(uint32_t));
        } else {
            transfer.upload(a, x.data(), x.size_bytes());
        }
        module.enqueue(tiled ? "q8_tiles" : "q8", (w.cols + 7) / 8, 64, args);
        static_assert(std::is_nothrow_invocable_v<Work&>);
        work();
        transfer.download(result.data(), c, w.cols * sizeof(float));
        return result;
    }
};
}  // namespace

void hip_matched(const char* path, const char* output) {
    matched::require_host();
    matched::verify(run_greedy(path, output,
        [](uint64_t bytes) { return HipArena(bytes); },
        [](HipArena& arena, const basalt::GgufModel& model) {
            return matched::Session<Device>(Device::Context{}, arena, model, "");
        }, HipDevice::memory));
}

void hip_matched_gdn() {
    HipArena arena(44 << 20);
    Device::Context context;
    Device device(context, arena, "");
    const auto scratch = arena.allocate(12352 * 2048 / 32 * 34, context.alignment);
    auto project = [&](auto weights, uint32_t inner, uint32_t cols, auto x, auto result) {
        using namespace std::chrono;
        auto data = arena.slice(scratch, 0, weights.size_bytes());
        if (device.tiled) matched::upload_q8_tiles(arena, data, 0, weights, inner, cols);
        else arena.upload(data, weights.data(), weights.size_bytes());
        const auto start = steady_clock::now();
        if (device.tiled && x.size() > inner) {
            const auto batch = device.batch({data, inner, cols}, x);
            std::copy(batch.begin(), batch.end(), result.begin());
        } else {
            for (size_t offset = 0; offset < x.size(); offset += inner) {
                const auto row = device.apply({data, inner, cols}, x.subspan(offset, inner));
                std::copy(row.begin(), row.end(), result.begin() + offset / inner * cols);
            }
        }
        return duration<double, std::micro>(steady_clock::now() - start).count();
    };
    device.tiled = false;
    check_matched_projections(project);
    check_tiled_projections(project);
    if (__builtin_cpu_supports("avx2") && __builtin_cpu_supports("fma") && __builtin_cpu_supports("f16c")) {
        device.tiled = true;
        check_tiled_projections(project);
    }
    const auto single = [&](auto x, auto state, auto y) {
        using namespace std::chrono;
        const auto start = steady_clock::now();
        device.delta(x, state, y);
        return duration<double, std::micro>(steady_clock::now() - start).count();
    };
    check_matched_gdn(arena, context.alignment, single);
    check_gdn_verification(arena, context.alignment, single, [&](auto x, auto states, auto y, uint32_t bank) {
        device.delta_verify(x, states, y, bank, []() noexcept {});
    });
}

void hip_worker(const char* path, const char* context, const char* option) {
    matched::run_worker<Device>(path, {}, "", HipDevice::memory().first,
                                [](uint64_t bytes) { return HipArena(bytes); }, context, option);
}


void hip_moe(const char* path, const char* root) {
    HipModule module(moe_dot_hip);
    HipArena arena(16 << 20);
    matched::replay_moe(path, root, arena, 256, [&](auto input, auto weight, auto output, matched::MoeShape shape) {
        auto a = arena.storage().pointer(input.offset());
        auto b = arena.storage().pointer(weight.offset());
        auto c = arena.storage().pointer(output.offset());
        void* args[]{&a, &b, &c, &shape.width, &shape.rows, &shape.type};
        module.launch("moe_dot", (shape.rows + 63) / 64, 64, args);
    });
}

void hip_picture(const char* projector, const char* path, const char* reference) {
    matched::check_picture(projector, path, reference, HipImage{});
}
