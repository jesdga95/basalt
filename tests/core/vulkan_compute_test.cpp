#include "vulkan_dispatch.hpp"

#include <algorithm>
#include <atomic>
#include <cstdio>
#include <cstring>
#include <random>
#include <stdexcept>
#include <vector>

#ifdef ANDESITE_MATCHED_QWEN4
void vulkan_picture(const ComputeDevice&, const std::string&, const char*, const char*, const char*);
void vulkan_moe(const ComputeDevice&, const std::string&, const char*, const char*);
void qwen4_worker(const ComputeDevice& gpu, const std::string& directory, const char* path,
                  const char* context, const char* option);
#endif

namespace {
std::atomic<unsigned> errors{0};

VKAPI_ATTR VkBool32 VKAPI_CALL report(VkDebugUtilsMessageSeverityFlagBitsEXT severity,
                                     VkDebugUtilsMessageTypeFlagsEXT,
                                     const VkDebugUtilsMessengerCallbackDataEXT* message, void*) {
    if (severity & VK_DEBUG_UTILS_MESSAGE_SEVERITY_ERROR_BIT_EXT) ++errors;
    std::printf("validation: %s\n", message->pMessage);
    return VK_FALSE;
}

struct Context {
    Context() = default;
    Context(const Context&) = delete;
    Context& operator=(const Context&) = delete;
    VkInstance instance{};
    VkDebugUtilsMessengerEXT messenger{};
    PFN_vkDestroyDebugUtilsMessengerEXT destroy{};
    VkDevice device{};

    ~Context() {
        if (device) vkDestroyDevice(device, nullptr);
        if (messenger) destroy(instance, messenger, nullptr);
        if (instance) vkDestroyInstance(instance, nullptr);
    }

    void init(bool validation) {
        VkApplicationInfo app{};
        app.sType = VK_STRUCTURE_TYPE_APPLICATION_INFO;
        app.apiVersion = VK_API_VERSION_1_1;
        const char* layer = "VK_LAYER_KHRONOS_validation";
        const char* extension = VK_EXT_DEBUG_UTILS_EXTENSION_NAME;
        VkDebugUtilsMessengerCreateInfoEXT debug{};
        debug.sType = VK_STRUCTURE_TYPE_DEBUG_UTILS_MESSENGER_CREATE_INFO_EXT;
        debug.messageSeverity = VK_DEBUG_UTILS_MESSAGE_SEVERITY_WARNING_BIT_EXT |
                                VK_DEBUG_UTILS_MESSAGE_SEVERITY_ERROR_BIT_EXT;
        debug.messageType = VK_DEBUG_UTILS_MESSAGE_TYPE_GENERAL_BIT_EXT | VK_DEBUG_UTILS_MESSAGE_TYPE_VALIDATION_BIT_EXT |
                            VK_DEBUG_UTILS_MESSAGE_TYPE_PERFORMANCE_BIT_EXT;
        debug.pfnUserCallback = report;
        VkInstanceCreateInfo info{};
        info.sType = VK_STRUCTURE_TYPE_INSTANCE_CREATE_INFO;
        info.pApplicationInfo = &app;
        if (!validation) {
            check_vk(vkCreateInstance(&info, nullptr, &instance), "vkCreateInstance");
            return;
        }
        info.pNext = &debug;
        info.enabledLayerCount = info.enabledExtensionCount = 1;
        info.ppEnabledLayerNames = &layer;
        info.ppEnabledExtensionNames = &extension;
        check_vk(vkCreateInstance(&info, nullptr, &instance), "vkCreateInstance with validation");
        auto create = reinterpret_cast<PFN_vkCreateDebugUtilsMessengerEXT>(
            vkGetInstanceProcAddr(instance, "vkCreateDebugUtilsMessengerEXT"));
        destroy = reinterpret_cast<PFN_vkDestroyDebugUtilsMessengerEXT>(
            vkGetInstanceProcAddr(instance, "vkDestroyDebugUtilsMessengerEXT"));
        if (!create || !destroy) throw std::runtime_error("missing debug utils entry points");
        check_vk(create(instance, &debug, nullptr, &messenger), "vkCreateDebugUtilsMessengerEXT");
    }
};

void exercise(const ComputeDevice& gpu, uint32_t count, const char* shader) {
    const auto alignment = gpu.alignment;
    const VkDeviceSize bytes = count * sizeof(uint32_t);
    const VkDeviceSize stride = (bytes + alignment - 1) & ~(alignment - 1);
    VulkanArena arena(2 * stride + bytes, gpu.physical, gpu.device, gpu.queue);
    const auto a = arena.allocate(bytes, alignment);
    const auto b = arena.allocate(bytes, alignment);
    const auto out = arena.allocate(bytes, alignment);
    std::mt19937 rng(42);
    std::vector<uint32_t> x(count), y(count), result(count);
    for (auto& v : x) v = rng();
    for (auto& v : y) v = rng();
    arena.upload(a, x.data(), bytes);
    arena.upload(b, y.data(), bytes);
    dispatch(gpu, arena, a, b, out, shader, (count + 63) / 64, 1);
    arena.download(out, result.data(), bytes);
    for (uint32_t i = 0; i < count; ++i) {
        if (result[i] != x[i] + y[i]) throw std::runtime_error("sum mismatch at element " + std::to_string(i));
    }
    std::printf("%u uint32 sums matched exactly\n", count);
}

void run(const char* shader, const std::string& mode, const char* fixture, const char* output, [[maybe_unused]] const char* reference) {
    Context ctx;
    // Keep full validation and timestamp queries in every test mode.
    const bool validation = mode != "--qwen4-worker";
    ctx.init(validation);
    uint32_t n = 0;
    check_vk(vkEnumeratePhysicalDevices(ctx.instance, &n, nullptr), "device count");
    std::vector<VkPhysicalDevice> devices(n);
    check_vk(vkEnumeratePhysicalDevices(ctx.instance, &n, devices.data()), "device list");
    for (auto physical : devices) {
        VkPhysicalDeviceProperties props{};
        vkGetPhysicalDeviceProperties(physical, &props);
        if (props.vendorID != 0x1002 || props.deviceType == VK_PHYSICAL_DEVICE_TYPE_CPU ||
            props.apiVersion < VK_API_VERSION_1_1) continue;
        vkGetPhysicalDeviceQueueFamilyProperties(physical, &n, nullptr);
        std::vector<VkQueueFamilyProperties> families(n);
        vkGetPhysicalDeviceQueueFamilyProperties(physical, &n, families.data());
        for (uint32_t family = 0; family < n; ++family) {
            if (!(families[family].queueFlags & VK_QUEUE_COMPUTE_BIT)) continue;
            float priority = 1.0f;
            VkDeviceQueueCreateInfo q{};
            q.sType = VK_STRUCTURE_TYPE_DEVICE_QUEUE_CREATE_INFO;
            q.queueFamilyIndex = family;
            q.queueCount = 1;
            q.pQueuePriorities = &priority;
            VkDeviceCreateInfo info{};
            info.sType = VK_STRUCTURE_TYPE_DEVICE_CREATE_INFO;
            info.queueCreateInfoCount = 1;
            info.pQueueCreateInfos = &q;
            bool integer_dot = false;
#ifdef VK_KHR_shader_integer_dot_product
            // Vulkan 1.1 supports packed dot products through an optional device extension.
            const char* extension = VK_KHR_SHADER_INTEGER_DOT_PRODUCT_EXTENSION_NAME;
            VkPhysicalDeviceShaderIntegerDotProductFeaturesKHR dot{};
            dot.sType = VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_SHADER_INTEGER_DOT_PRODUCT_FEATURES_KHR;
            uint32_t count = 0;
            check_vk(vkEnumerateDeviceExtensionProperties(physical, nullptr, &count, nullptr), "extension count");
            std::vector<VkExtensionProperties> extensions(count);
            check_vk(vkEnumerateDeviceExtensionProperties(physical, nullptr, &count, extensions.data()), "extensions");
            for (const auto& ext : extensions) {
                if (std::strcmp(ext.extensionName, extension)) continue;
                VkPhysicalDeviceFeatures2 features{};
                features.sType = VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_FEATURES_2;
                features.pNext = &dot;
                vkGetPhysicalDeviceFeatures2(physical, &features);
                if (dot.shaderIntegerDotProduct) {
                    info.pNext = &dot;
                    info.enabledExtensionCount = 1;
                    info.ppEnabledExtensionNames = &extension;
                    integer_dot = true;
                }
                break;
            }
#endif
            check_vk(vkCreateDevice(physical, &info, nullptr, &ctx.device), "vkCreateDevice");
            VkQueue queue{};
            vkGetDeviceQueue(ctx.device, family, 0, &queue);
            std::printf("Vulkan compute on %s, validation %s\n", props.deviceName, validation ? "enabled" : "disabled");
            ComputeDevice gpu{physical, ctx.device, queue, family,
                              std::max<VkDeviceSize>(256, props.limits.minStorageBufferOffsetAlignment),
                              validation && families[family].timestampValidBits == 64 ? props.limits.timestampPeriod : 0, props.limits, integer_dot};
#ifdef ANDESITE_MATCHED_QWEN4
            if (mode == "--matched-gdn") {
                matched_gdn_parity(gpu, shader);
                return;
            }
            if (mode == "--qwen4-worker") {
                qwen4_worker(gpu, shader, fixture, output, reference);
                return;
            }
            if (mode == "--qwen4-vision") {
                vulkan_picture(gpu, shader, fixture, output, reference);
                return;
            }
            if (mode == "--qwen4-moe") {
                vulkan_moe(gpu, shader, fixture, output);
                return;
            }
            if (mode == "--qwen4-matched") {
                qwen4_matched(gpu, shader, fixture, output);
                return;
            }
#endif
            if (mode == "--qwen4-ple") qwen4_ple(gpu, shader, fixture, output);
            else if (mode == "--qwen4-block0") qwen4_block0(gpu, shader, fixture, output);
            else if (mode == "--qwen4-head") qwen4_head(gpu, shader, fixture, output);
            else if (mode == "--qwen4-session") qwen4_session(gpu, shader, fixture, output);
            else if (mode == "--qwen4") qwen4_fixture(gpu, shader, fixture);
            else if (fixture) stq_attention_fixture(gpu, shader, fixture);
            else if (mode == "--attention") attention_parity(gpu, shader);
            else if (mode == "--stq") stq_parity(gpu, shader);
            else if (mode == "--parity") parity(gpu, shader);
            else for (uint32_t count : {1u, 256u, 4099u}) exercise(gpu, count, shader);
            return;
        }
    }
    throw std::runtime_error("no AMD Vulkan 1.1 compute device");
}
}  // namespace

int main(int argc, char** argv) {
    const std::string mode = argc > 2 ? argv[1] : "";
    bool session = mode == "--qwen4-session" || mode == "--qwen4-ple" ||
                   mode == "--qwen4-block0" || mode == "--qwen4-head";
    bool has_path = mode == "--stq-attention" || mode == "--qwen4";
    bool kernel = mode == "--parity" || mode == "--stq" || mode == "--attention";
#ifdef ANDESITE_MATCHED_QWEN4
    session |= mode == "--qwen4-worker" || mode == "--qwen4-vision" || mode == "--qwen4-matched" || mode == "--qwen4-moe";
    kernel |= mode == "--matched-gdn";
    has_path |= mode == "--qwen4-worker";
#endif
    const bool fixture = (argc == 4 && has_path) || (argc == 5 && session) ||
                         (argc == 6 && session && (mode == "--qwen4-vision" || mode == "--qwen4-worker"));
    if (argc != 2 && !fixture && !(argc == 3 && kernel)) return 1;
    try {
        run(argv[argc == 2 ? 1 : 2], mode, fixture ? argv[3] : nullptr, argc >= 5 ? argv[4] : nullptr,
            argc == 6 ? argv[5] : nullptr);
    } catch (const std::exception& e) {
        std::printf("Vulkan compute test failed: %s\n", e.what());
        return 1;
    }
    return errors.load() == 0 ? 0 : 1;
}
