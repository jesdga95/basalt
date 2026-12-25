// src/core/card_window.cpp - see include/basalt/core/card_window.hpp.
#include "basalt/core/card_window.hpp"

#if __has_include(<vulkan/vulkan.h>)
#include "basalt/platform/compiler.hpp"
#include "basalt/platform/dynlib.hpp"

#include <cuda_runtime.h>

#if defined(_WIN32)
#include "basalt/platform/win.hpp"
#define VK_USE_PLATFORM_WIN32_KHR 1
#endif
#include <vulkan/vulkan.h>

#include <algorithm>
#include <cstring>
#include <iterator>

namespace basalt::core {
namespace {

#if defined(_WIN32)
using Opaque = HANDLE;
constexpr bool kSeparate = true;
constexpr const char* kExtensions[] = {VK_KHR_EXTERNAL_MEMORY_WIN32_EXTENSION_NAME, VK_KHR_EXTERNAL_SEMAPHORE_WIN32_EXTENSION_NAME};
constexpr VkExternalMemoryHandleTypeFlagBits kExportHandle = VK_EXTERNAL_MEMORY_HANDLE_TYPE_OPAQUE_WIN32_BIT;
constexpr VkExternalSemaphoreHandleTypeFlagBits kExportSemaphore = VK_EXTERNAL_SEMAPHORE_HANDLE_TYPE_OPAQUE_WIN32_BIT;
#else
using Opaque = int;
constexpr bool kSeparate = false;
constexpr const char* kExtensions[] = {VK_KHR_EXTERNAL_MEMORY_FD_EXTENSION_NAME};
constexpr VkExternalMemoryHandleTypeFlagBits kExportHandle = VK_EXTERNAL_MEMORY_HANDLE_TYPE_OPAQUE_FD_BIT;
constexpr VkExternalSemaphoreHandleTypeFlagBits kExportSemaphore = VK_EXTERNAL_SEMAPHORE_HANDLE_TYPE_OPAQUE_FD_BIT;
#endif

template <class T>
T vk(VkStructureType type) {
    T x{};
    x.sType = type;
    return x;
}

struct Buffer {
    VkBuffer buf = VK_NULL_HANDLE;
    VkDeviceMemory mem = VK_NULL_HANDLE;
    uint64_t size = 0;
};

}  // namespace

#define BASALT_VK_DEVICE_CALLS(X)                                                                                               \
    X(vkCreateBuffer) X(vkGetBufferMemoryRequirements) X(vkAllocateMemory) X(vkBindBufferMemory) X(vkMapMemory)                  \
    X(vkGetDeviceQueue) X(vkCreateCommandPool) X(vkAllocateCommandBuffers) X(vkBeginCommandBuffer) X(vkEndCommandBuffer)         \
    X(vkCmdCopyBuffer) X(vkQueueSubmit) X(vkCreateSemaphore) X(vkGetSemaphoreCounterValue)

struct CardWindow::Impl {
    platform::DynLib lib;
    VkInstance inst = VK_NULL_HANDLE;
    VkPhysicalDevice phys = VK_NULL_HANDLE;
    VkPhysicalDeviceMemoryProperties kinds{};
    VkDevice dev = VK_NULL_HANDLE;
#define X(n) PFN_##n n = nullptr;
    BASALT_VK_DEVICE_CALLS(X)
#undef X
    PFN_vkGetDeviceProcAddr vkGetDeviceProcAddr = nullptr;
    Buffer region, window;
    cudaExternalMemory_t ext = nullptr;
    uint32_t family = 0;   // the queue's
    VkQueue queue = VK_NULL_HANDLE;
    VkCommandBuffer commands[kCopies] = {};
    VkSemaphore done = VK_NULL_HANDLE;   // counts the copies, for the host and for CUDA
    cudaExternalSemaphore_t done_cuda = nullptr;
    uint64_t started = 0;

    bool device(std::string& err);
    bool buffer(uint64_t bytes, bool mapped, bool shared, Buffer& out, std::string& err);
    bool share(void*& at, uint64_t bytes, std::string& err);
    bool copies(std::string& err);
};

// The card CUDA runs on, as a Vulkan device with one queue: a copy engine's where the window is separate.
bool CardWindow::Impl::device(std::string& err) {
    const auto no = [&](const char* what) { err = std::string("Vulkan: ") + what; return false; };
    lib = platform::DynLib::open_app(platform::DynLib::versioned_name("vulkan", 1));
    const auto gipa = lib ? lib.sym<PFN_vkGetInstanceProcAddr>("vkGetInstanceProcAddr") : nullptr;
    if (!gipa) return no("no loader");
#define I_(n) const auto n = (PFN_##n) gipa(inst, #n); if (!n) return no(#n)
    I_(vkCreateInstance);
    auto ai = vk<VkApplicationInfo>(VK_STRUCTURE_TYPE_APPLICATION_INFO);
    ai.apiVersion = VK_API_VERSION_1_3;
    auto ic = vk<VkInstanceCreateInfo>(VK_STRUCTURE_TYPE_INSTANCE_CREATE_INFO);
    ic.pApplicationInfo = &ai;
    if (vkCreateInstance(&ic, nullptr, &inst) != VK_SUCCESS) return no("no instance");
    I_(vkEnumeratePhysicalDevices); I_(vkGetPhysicalDeviceProperties2); I_(vkCreateDevice); I_(vkGetPhysicalDeviceMemoryProperties);
    I_(vkGetPhysicalDeviceQueueFamilyProperties);
    vkGetDeviceProcAddr = (PFN_vkGetDeviceProcAddr) gipa(inst, "vkGetDeviceProcAddr");
    int cd = 0;
    cudaDeviceProp prop{};
    if (cudaGetDevice(&cd) != cudaSuccess || cudaGetDeviceProperties(&prop, cd) != cudaSuccess) return no("no CUDA device");
    uint32_t n = 16;
    VkPhysicalDevice pd[16];
    vkEnumeratePhysicalDevices(inst, &n, pd);
    for (uint32_t i = 0; i < n; ++i) {
        auto id = vk<VkPhysicalDeviceIDProperties>(VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_ID_PROPERTIES);
        auto p2 = vk<VkPhysicalDeviceProperties2>(VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_PROPERTIES_2);
        p2.pNext = &id;
        vkGetPhysicalDeviceProperties2(pd[i], &p2);
        if (std::memcmp(id.deviceUUID, prop.uuid.bytes, 16) == 0) phys = pd[i];
    }
    if (!phys) return no("not the CUDA card");
    vkGetPhysicalDeviceMemoryProperties(phys, &kinds);
    VkQueueFamilyProperties families[16];
    n = 16;
    vkGetPhysicalDeviceQueueFamilyProperties(phys, &n, families);
    if (kSeparate) {
        constexpr VkQueueFlags all = VK_QUEUE_GRAPHICS_BIT | VK_QUEUE_COMPUTE_BIT | VK_QUEUE_TRANSFER_BIT;
        while (family < n && (families[family].queueFlags & all) != VK_QUEUE_TRANSFER_BIT) ++family;
        if (family == n) return no("the card has no copy engine");
    }
    const float prio = 1.f;
    auto qc = vk<VkDeviceQueueCreateInfo>(VK_STRUCTURE_TYPE_DEVICE_QUEUE_CREATE_INFO);
    qc.queueFamilyIndex = family;
    qc.queueCount = 1;
    qc.pQueuePriorities = &prio;
    auto v12 = vk<VkPhysicalDeviceVulkan12Features>(VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_VULKAN_1_2_FEATURES);
    v12.timelineSemaphore = VK_TRUE;
    auto dc = vk<VkDeviceCreateInfo>(VK_STRUCTURE_TYPE_DEVICE_CREATE_INFO);
    dc.pNext = &v12;
    dc.queueCreateInfoCount = 1;
    dc.pQueueCreateInfos = &qc;
    dc.enabledExtensionCount = (uint32_t) std::size(kExtensions);
    dc.ppEnabledExtensionNames = kExtensions;
    if (vkCreateDevice(phys, &dc, nullptr, &dev) != VK_SUCCESS) return no("no device");
#undef I_
#define X(n) if (!(n = (PFN_##n) vkGetDeviceProcAddr(dev, #n))) return no(#n);
    BASALT_VK_DEVICE_CALLS(X)
#undef X
    vkGetDeviceQueue(dev, family, 0, &queue);
    return true;
}

bool CardWindow::Impl::buffer(uint64_t bytes, bool mapped, bool shared, Buffer& out, std::string& err) {
    const auto no = [&](const char* what) { err = std::string("Vulkan: ") + what; return false; };
    auto eb = vk<VkExternalMemoryBufferCreateInfo>(VK_STRUCTURE_TYPE_EXTERNAL_MEMORY_BUFFER_CREATE_INFO);
    eb.handleTypes = kExportHandle;
    auto bc = vk<VkBufferCreateInfo>(VK_STRUCTURE_TYPE_BUFFER_CREATE_INFO);
    bc.pNext = shared ? &eb : nullptr;
    bc.size = bytes;
    bc.usage = VK_BUFFER_USAGE_TRANSFER_DST_BIT | VK_BUFFER_USAGE_TRANSFER_SRC_BIT | VK_BUFFER_USAGE_STORAGE_BUFFER_BIT;
    if (vkCreateBuffer(dev, &bc, nullptr, &out.buf) != VK_SUCCESS) return no("no buffer");
    VkMemoryRequirements mr;
    vkGetBufferMemoryRequirements(dev, out.buf, &mr);
    const VkMemoryPropertyFlags need = VK_MEMORY_PROPERTY_DEVICE_LOCAL_BIT | (mapped ? VK_MEMORY_PROPERTY_HOST_VISIBLE_BIT : 0);
    int type = -1;
    for (uint32_t i = 0; i < kinds.memoryTypeCount && type < 0; ++i) {
        const VkMemoryType& t = kinds.memoryTypes[i];
        if ((mr.memoryTypeBits >> i & 1) && (t.propertyFlags & need) == need && kinds.memoryHeaps[t.heapIndex].size > (1ull << 30)) type = (int) i;
    }
    if (type < 0) return no("the card's memory is not mapped whole (resizable BAR)");
    auto dd = vk<VkMemoryDedicatedAllocateInfo>(VK_STRUCTURE_TYPE_MEMORY_DEDICATED_ALLOCATE_INFO);
    dd.buffer = out.buf;
    auto ex = vk<VkExportMemoryAllocateInfo>(VK_STRUCTURE_TYPE_EXPORT_MEMORY_ALLOCATE_INFO);
    ex.pNext = &dd;
    ex.handleTypes = kExportHandle;
    auto ma = vk<VkMemoryAllocateInfo>(VK_STRUCTURE_TYPE_MEMORY_ALLOCATE_INFO);
    ma.pNext = shared ? (const void*) &ex : (const void*) &dd;
    ma.allocationSize = out.size = mr.size;
    ma.memoryTypeIndex = (uint32_t) type;
    if (vkAllocateMemory(dev, &ma, nullptr, &out.mem) != VK_SUCCESS || vkBindBufferMemory(dev, out.buf, out.mem, 0) != VK_SUCCESS)
        return no("no memory");
    return true;
}

// The region under a CUDA address.
bool CardWindow::Impl::share(void*& at, uint64_t bytes, std::string& err) {
#if defined(_WIN32)
    const auto take = (PFN_vkGetMemoryWin32HandleKHR) vkGetDeviceProcAddr(dev, "vkGetMemoryWin32HandleKHR");
    auto gi = vk<VkMemoryGetWin32HandleInfoKHR>(VK_STRUCTURE_TYPE_MEMORY_GET_WIN32_HANDLE_INFO_KHR);
#else
    const auto take = (PFN_vkGetMemoryFdKHR) vkGetDeviceProcAddr(dev, "vkGetMemoryFdKHR");
    auto gi = vk<VkMemoryGetFdInfoKHR>(VK_STRUCTURE_TYPE_MEMORY_GET_FD_INFO_KHR);
#endif
    gi.memory = region.mem;
    gi.handleType = kExportHandle;
    Opaque opaque{};
    if (!take || take(dev, &gi, &opaque) != VK_SUCCESS) { err = "Vulkan: cannot export the memory"; return false; }
    cudaExternalMemoryHandleDesc hd{};
#if defined(_WIN32)
    hd.type = cudaExternalMemoryHandleTypeOpaqueWin32;
    hd.handle.win32.handle = opaque;
#else
    hd.type = cudaExternalMemoryHandleTypeOpaqueFd;
    hd.handle.fd = opaque;   // CUDA's from here
#endif
    hd.size = region.size;
    hd.flags = cudaExternalMemoryDedicated;
    cudaExternalMemoryBufferDesc bd{};
    bd.size = bytes;
    cudaError_t ce = cudaImportExternalMemory(&ext, &hd);
#if defined(_WIN32)
    CloseHandle(opaque);   // CUDA holds the memory, not the handle
#endif
    if (ce == cudaSuccess) ce = cudaExternalMemoryGetMappedBuffer(&at, ext, &bd);
    if (ce == cudaSuccess) return true;
    err = std::string("CUDA import: ") + cudaGetErrorString(ce);
    (void) cudaGetLastError();
    return false;
}

bool CardWindow::Impl::copies(std::string& err) {
    auto cp = vk<VkCommandPoolCreateInfo>(VK_STRUCTURE_TYPE_COMMAND_POOL_CREATE_INFO);
    cp.flags = VK_COMMAND_POOL_CREATE_RESET_COMMAND_BUFFER_BIT;
    cp.queueFamilyIndex = family;
    VkCommandPool pool = VK_NULL_HANDLE;
    auto ca = vk<VkCommandBufferAllocateInfo>(VK_STRUCTURE_TYPE_COMMAND_BUFFER_ALLOCATE_INFO);
    ca.commandBufferCount = kCopies;
    auto st = vk<VkSemaphoreTypeCreateInfo>(VK_STRUCTURE_TYPE_SEMAPHORE_TYPE_CREATE_INFO);
    st.semaphoreType = VK_SEMAPHORE_TYPE_TIMELINE;
    auto es = vk<VkExportSemaphoreCreateInfo>(VK_STRUCTURE_TYPE_EXPORT_SEMAPHORE_CREATE_INFO);
    es.pNext = &st;
    es.handleTypes = kExportSemaphore;
    auto sc = vk<VkSemaphoreCreateInfo>(VK_STRUCTURE_TYPE_SEMAPHORE_CREATE_INFO);
    sc.pNext = &es;
    bool ok = vkCreateCommandPool(dev, &cp, nullptr, &pool) == VK_SUCCESS;
    ca.commandPool = pool;
    ok = ok && vkAllocateCommandBuffers(dev, &ca, commands) == VK_SUCCESS && vkCreateSemaphore(dev, &sc, nullptr, &done) == VK_SUCCESS;
    if (!ok) { err = "Vulkan: no copy commands"; return false; }
#if defined(_WIN32)
    const auto take = (PFN_vkGetSemaphoreWin32HandleKHR) vkGetDeviceProcAddr(dev, "vkGetSemaphoreWin32HandleKHR");
    auto gi = vk<VkSemaphoreGetWin32HandleInfoKHR>(VK_STRUCTURE_TYPE_SEMAPHORE_GET_WIN32_HANDLE_INFO_KHR);
    gi.semaphore = done;
    gi.handleType = kExportSemaphore;
    Opaque opaque{};
    if (!take || take(dev, &gi, &opaque) != VK_SUCCESS) { err = "Vulkan: cannot export the copy counter"; return false; }
    cudaExternalSemaphoreHandleDesc hd{};
    hd.type = cudaExternalSemaphoreHandleTypeTimelineSemaphoreWin32;
    hd.handle.win32.handle = opaque;
    const cudaError_t ce = cudaImportExternalSemaphore(&done_cuda, &hd);
    CloseHandle(opaque);
    if (ce != cudaSuccess) {
        err = std::string("CUDA import of the copy counter: ") + cudaGetErrorString(ce);
        (void) cudaGetLastError();
        return false;
    }
#endif
    return true;
}

CardWindow::~CardWindow() {
    if (!impl_) return;
    if (impl_->done) while (copied() < impl_->started) platform::cpu_relax();
    if (device_) cudaFree(device_);
    if (impl_->ext) cudaDestroyExternalMemory(impl_->ext);
    if (impl_->done_cuda) cudaDestroyExternalSemaphore(impl_->done_cuda);
    // the Vulkan device goes with the process: its destruction beside CUDA's teardown order is not worth a stall
    if (impl_->inst) (void) new platform::DynLib(std::move(impl_->lib));   // and its library with it
    delete impl_;
}

bool CardWindow::open(uint64_t bytes, uint64_t window, std::string& err) {
    if (impl_) return device_ != nullptr;
    impl_ = new Impl;
    Impl& u = *impl_;
    void *at = nullptr, *host = nullptr;
    if (!u.device(err) || !u.buffer(bytes, !kSeparate, true, u.region, err)) return false;
    if (kSeparate && (!u.buffer(std::min(bytes, window), true, false, u.window, err) || !u.copies(err))) return false;
    const Buffer& seen = kSeparate ? u.window : u.region;
    if (u.vkMapMemory(u.dev, seen.mem, 0, VK_WHOLE_SIZE, 0, &host) != VK_SUCCESS) { err = "Vulkan: cannot map the memory"; return false; }
    for (uint64_t o = 0; o < seen.size; o += 4096) (void) static_cast<const volatile uint8_t*>(host)[o];
    if (!u.share(at, bytes, err)) return false;
    device_ = (uint8_t*) at;
    host_ = (volatile uint8_t*) host;
    mapped_ = seen.size;
    return true;
}

uint64_t CardWindow::copy(const Part* parts, int n) {
    static_assert(sizeof(Part) == sizeof(VkBufferCopy));
    if (n < 1 || n > kParts) return 0;
    Impl& u = *impl_;
    const VkCommandBuffer c = u.commands[u.started % kCopies];
    auto bi = vk<VkCommandBufferBeginInfo>(VK_STRUCTURE_TYPE_COMMAND_BUFFER_BEGIN_INFO);
    bi.flags = VK_COMMAND_BUFFER_USAGE_ONE_TIME_SUBMIT_BIT;
    if (u.vkBeginCommandBuffer(c, &bi) != VK_SUCCESS) return 0;
    VkBufferCopy all[kParts];
    std::memcpy(all, parts, sizeof(Part) * (size_t) n);
    u.vkCmdCopyBuffer(c, u.window.buf, u.region.buf, (uint32_t) n, all);
    if (u.vkEndCommandBuffer(c) != VK_SUCCESS) return 0;
    const uint64_t number = u.started + 1;
    auto ts = vk<VkTimelineSemaphoreSubmitInfo>(VK_STRUCTURE_TYPE_TIMELINE_SEMAPHORE_SUBMIT_INFO);
    ts.signalSemaphoreValueCount = 1;
    ts.pSignalSemaphoreValues = &number;
    auto su = vk<VkSubmitInfo>(VK_STRUCTURE_TYPE_SUBMIT_INFO);
    su.pNext = &ts;
    su.commandBufferCount = 1;
    su.pCommandBuffers = &c;
    su.signalSemaphoreCount = 1;
    su.pSignalSemaphores = &u.done;
    if (u.vkQueueSubmit(u.queue, 1, &su, VK_NULL_HANDLE) != VK_SUCCESS) return 0;
    return u.started = number;
}

uint64_t CardWindow::copied() const {
    uint64_t n = 0;
    return impl_->vkGetSemaphoreCounterValue(impl_->dev, impl_->done, &n) == VK_SUCCESS ? n : UINT64_MAX;
}

bool CardWindow::order(CUstream_st* stream, uint64_t number) const {
    if (!impl_->done_cuda) return true;
    const uint64_t upto = copied();
    if (upto == UINT64_MAX) return false;
    if (number <= upto) return true;
    cudaExternalSemaphoreWaitParams wait{};
    wait.params.fence.value = number;
    return cudaWaitExternalSemaphoresAsync(&impl_->done_cuda, &wait, 1, stream) == cudaSuccess;
}

}  // namespace basalt::core

#else   // built without the Vulkan headers

namespace basalt::core {
struct CardWindow::Impl {};
CardWindow::~CardWindow() = default;
bool CardWindow::open(uint64_t, uint64_t, std::string& err) { err = "built without the Vulkan headers"; return false; }
uint64_t CardWindow::copy(const Part*, int) { return 0; }
uint64_t CardWindow::copied() const { return 0; }
bool CardWindow::order(CUstream_st*, uint64_t) const { return false; }
}  // namespace basalt::core

#endif
