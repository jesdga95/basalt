#include "session_fixture.hpp"
#include "moe_replay.hpp"
#ifdef ANDESITE_HOT_EXPERTS
#include "resident_batch.hpp"
#endif
#include "matched_worker.hpp"

#include <filesystem>

namespace {
using namespace basalt::models::qwen4exp;
using Matrix = VulkanWeights::Matrix;
using Slice = VulkanArena::Slice;
using Values = std::vector<float>;

struct VulkanImage {
    const ComputeDevice& device;
    std::string directory;

    void operator()(const basalt::vision::Mmproj& mp, const Values& patches, basalt::vision::Size size,
                    Values& out) const {
        namespace va = basalt::vision::amd;
        const size_t bytes = va::scratch_bytes(patches.size() / 768);
        if (budget(device.physical).first < bytes) throw std::runtime_error("insufficient image budget");
        VulkanArena pool(bytes, device.physical, device.device, device.queue);
        if (!pool.storage().device_local()) throw std::runtime_error("image arena outside VRAM");
        basalt::core::VulkanKernel kernel(device, (directory + "/vision_encoder.spv").c_str(), sizeof(va::Shape));
        va::encode(pool, device.alignment, [&](Slice x, Slice w, Slice y, va::Shape shape) {
            const unsigned width = std::min(65535, shape.groups);
            kernel.run(pool, x, w, y, width, (shape.groups + width - 1) / width, &shape);
        }, mp, patches, size, out);
    }
};

// Two reusable compute pipelines. The host prepares inputs in reference order.
struct Device {
    using Arena = VulkanArena;
    using Context = ComputeDevice;
    VulkanArena& arena;
    const bool tiled;
    VulkanImage image;
    auto image_encoder() const { return image; }
#ifdef ANDESITE_HOT_EXPERTS
    using Resident = matched::ResidentBatch<Device>;
    static constexpr unsigned resident_limit = 24;
    // Keep enough misses on CPU to overlap the two resident projections.
    static constexpr unsigned dispatch_limit = 5;
    const ComputeDevice& ctx;
    std::unique_ptr<basalt::core::VulkanKernel> dot_kernel;
    bool residency_enabled() const { return bool(dot_kernel); }
    auto available() const { return budget(ctx.physical).first; }
    Arena make(size_t n) { return Arena(n, ctx.physical, ctx.device, ctx.queue); }

    void copy(Arena& pool, Slice weights, size_t offset, const void* src, size_t bytes) {
        if (!pool.storage().device_local()) throw std::runtime_error("expert arena outside VRAM");
        pool.upload(weights, src, bytes, offset);
    }
    void finish() {}
    void dot(Arena& pool, Slice in, Slice w, Slice, matched::MoeShape shape, const void* data, float* y) {
        pool.upload(in, data, in.size());
        dot_kernel->run(pool, in, w, projected, shape.rows / 8, 1, &shape, &readback);
        readback.download(projected, y, shape.rows * sizeof(float));
    }
#endif
    basalt::core::VulkanKernel project, recurrent, recurrent_chunk;
    std::unique_ptr<basalt::core::VulkanKernel> recurrent_verify;
    // Avoid uncached CPU reads from the device-local weight arena.
    VulkanArena readback;
    Slice input, projected;

    Device(const ComputeDevice& gpu, VulkanArena& a, const std::string& dir)
        : arena(a), tiled(gpu.integer_dot && std::filesystem::exists(dir + "/q8_tiles.spv")), image{gpu, dir},
#ifdef ANDESITE_HOT_EXPERTS
          ctx(gpu),
#endif
          project(gpu, (tiled ? dir + "/q8_tiles.spv" : gpu.integer_dot && std::filesystem::exists(dir + "/q8_dot.spv")
                                  ? dir + "/q8_dot.spv" : dir + "/q8_oracle.spv").c_str(), sizeof(::Shape)),
          recurrent(gpu, (dir + "/matched_gdn_split.spv").c_str(), 0),
          recurrent_chunk(gpu, (dir + "/matched_gdn_chunk.spv").c_str(), sizeof(uint32_t)),
          readback(VulkanSession::vocab * sizeof(float), gpu.physical, gpu.device, gpu.queue,
                   VK_MEMORY_PROPERTY_HOST_CACHED_BIT),
          input(a.allocate(matched::prompt_chunk * matched::gdn_row * sizeof(float), gpu.alignment)),
          projected(readback.allocate(VulkanSession::vocab * sizeof(float), gpu.alignment)) {
#ifdef ANDESITE_HOT_EXPERTS
        VkPhysicalDeviceSubgroupProperties subgroup{};
        subgroup.sType = VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_SUBGROUP_PROPERTIES;
        VkPhysicalDeviceProperties2 props{};
        props.sType = VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_PROPERTIES_2;
        props.pNext = &subgroup;
        vkGetPhysicalDeviceProperties2(gpu.physical, &props);
        const auto path = gpu.integer_dot && std::filesystem::exists(dir + "/moe_hot_dot.spv")
                              ? dir + "/moe_hot_dot.spv" : dir + "/moe_hot.spv";
        if (subgroup.subgroupSize >= 8 && (subgroup.supportedStages & VK_SHADER_STAGE_COMPUTE_BIT) &&
            (subgroup.supportedOperations & VK_SUBGROUP_FEATURE_SHUFFLE_BIT) && std::filesystem::exists(path))
            dot_kernel = std::make_unique<basalt::core::VulkanKernel>(gpu, path.c_str(), sizeof(matched::MoeShape));
#endif
    }

    // The callback touches only independent host buffers before the queue wait.
    struct Idle { void operator()() const noexcept {} };
    template<class Work = Idle>
    double delta(std::span<const float> x, Slice state, std::span<float> y, Work work = {}) {
        arena.upload(input, x.data(), x.size_bytes());
        static_assert(std::is_nothrow_invocable_v<Work&>);
        const double us = recurrent.run(arena, input, state, projected, 32, 1, {}, &readback,
                                        [](void* p) noexcept { (*static_cast<Work*>(p))(); }, &work);
        readback.download(projected, y.data(), y.size_bytes());
        return us;
    }

    template<class Work>
    void delta_chunk(std::span<const float> x, Slice state, std::span<float> y, uint32_t rows, Work work) {
        arena.upload(input, x.data(), x.size_bytes());
        static_assert(std::is_nothrow_invocable_v<Work&>);
        recurrent_chunk.run(arena, input, state, projected, 32, 1, &rows, &readback,
                            [](void* p) noexcept { (*static_cast<Work*>(p))(); }, &work);
        readback.download(projected, y.data(), y.size_bytes());
    }

    template<class Work>
    void delta_verify(std::span<const float> x, Slice states, std::span<float> y, uint32_t bank, Work work) {
        if (!recurrent_verify)
            recurrent_verify = std::make_unique<basalt::core::VulkanKernel>(
                image.device, (image.directory + "/matched_gdn_verify.spv").c_str(), sizeof(bank));
        arena.upload(input, x.data(), x.size_bytes());
        static_assert(std::is_nothrow_invocable_v<Work&>);
        recurrent_verify->run(arena, input, states, projected, 32, 1, &bank, &readback,
                              [](void* p) noexcept { (*static_cast<Work*>(p))(); }, &work);
        readback.download(projected, y.data(), y.size_bytes());
    }

    Values batch(Matrix w, std::span<const float> x) {
        const auto rows = matched::projection_rows(w.inner, w.cols, x.size());
        const ::Shape shape{rows, w.cols, w.inner};
        arena.upload(input, x.data(), x.size_bytes());
        project.run(arena, input, w.data, projected, (w.cols + 7) / 8, rows, &shape, &readback);
        Values result(rows * w.cols);
        readback.download(projected, result.data(), result.size() * sizeof(float));
        return result;
    }

    template<class Work = Idle>
    Values apply(Matrix w, std::span<const float> x, Work work = {}) {
        if (x.size() != w.inner) throw std::logic_error("projection input width");
        const ::Shape shape{1, w.cols, w.inner};
        arena.upload(input, x.data(), x.size_bytes());
        static_assert(std::is_nothrow_invocable_v<Work&>);
        project.run(arena, input, w.data, projected, (w.cols + 7) / 8, 1, &shape, &readback,
                    [](void* p) noexcept { (*static_cast<Work*>(p))(); }, &work);
        Values result(w.cols);
        readback.download(projected, result.data(), w.cols * sizeof(float));
        return result;
    }
};

}  // namespace

void qwen4_matched(const ComputeDevice& gpu, const std::string& directory, const char* path, const char* output) {
    matched::require_host();
    matched::verify(run_session<matched::Session<Device>>(gpu, directory, path, output));
}

void qwen4_worker(const ComputeDevice& gpu, const std::string& directory, const char* path,
                  const char* context, const char* option) {
    matched::run_worker<Device>(path, gpu, directory, budget(gpu.physical).first,
        [&](uint64_t bytes) { return VulkanArena(bytes, gpu.physical, gpu.device, gpu.queue); }, context, option);
}

void vulkan_moe(const ComputeDevice& gpu, const std::string& directory, const char* path, const char* root) {
    VulkanArena arena(16 << 20, gpu.physical, gpu.device, gpu.queue);
    if (!arena.storage().device_local()) throw std::runtime_error("MoE replay requires device-local weights");
    basalt::core::VulkanKernel kernel(gpu, (directory + "/moe_dot.spv").c_str(), sizeof(matched::MoeShape));
    matched::replay_moe(path, root, arena, gpu.alignment, [&](auto input, auto weight, auto output, matched::MoeShape shape) {
        kernel.run(arena, input, weight, output, (shape.rows + 63) / 64, 1, &shape);
    });
}

void vulkan_picture(const ComputeDevice& gpu, const std::string& directory, const char* projector, const char* path, const char* reference) {
    matched::check_picture(projector, path, reference, VulkanImage{gpu, directory});
}
