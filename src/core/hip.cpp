#include "basalt/core/hip.hpp"

#include <hip/hip_runtime_api.h>
#include <hip/hiprtc.h>

#include <cstring>
#include <unordered_map>
#include <vector>

namespace basalt::core {
namespace {
void check(hipError_t result, const char* operation) {
    if (result != hipSuccess)
        throw HipStorage::Error((std::string(operation) + " " + hipGetErrorString(result)).c_str(), result);
}

void rtc(hiprtcResult result) {
    if (result != HIPRTC_SUCCESS) throw std::runtime_error(std::string("HIPRTC ") + hiprtcGetErrorString(result));
}

struct Program {
    hiprtcProgram program{};
    explicit Program(const char* source) {
        rtc(hiprtcCreateProgram(&program, source, "andesite.hip", 0, nullptr, nullptr));
    }
    ~Program() { (void)hiprtcDestroyProgram(&program); }
};
}  // namespace

HipDevice HipDevice::current() {
    int device, version;
    check(hipGetDevice(&device), "hipGetDevice");
    check(hipRuntimeGetVersion(&version), "hipRuntimeGetVersion");
    hipDeviceProp_t props{};
    check(hipGetDeviceProperties(&props, device), "hipGetDeviceProperties");
    return {props.name, props.gcnArchName, uint32_t(props.warpSize), uint32_t(props.sharedMemPerBlock),
            uint32_t(props.maxThreadsPerBlock), version};
}

std::pair<uint64_t, uint64_t> HipDevice::memory() {
    size_t free, total;
    check(hipMemGetInfo(&free, &total), "hipMemGetInfo");
    if (free > total) throw std::runtime_error("invalid HIP memory report");
    return {free, total - free};
}

HipStorage::Error::Error(const char* what, int code)
    : std::runtime_error(std::string(what) + " (code " + std::to_string(code) + ")") {}

HipStorage::HipStorage(uint64_t bytes) : size_(bytes) {
    check(hipMalloc(&data_, bytes), "hipMalloc");
}

HipStorage::~HipStorage() { (void)hipFree(data_); }

void* HipStorage::pointer(uint64_t offset) const {
    if (offset >= size_) throw Error("HIP pointer outside arena", -1);
    return static_cast<char*>(data_) + offset;
}

void HipStorage::upload(uint64_t offset, const void* src, uint64_t bytes) {
    check(hipMemcpy(pointer(offset), src, bytes, hipMemcpyHostToDevice), "HIP upload");
}

void HipStorage::download(uint64_t offset, void* dst, uint64_t bytes) {
    check(hipMemcpy(dst, pointer(offset), bytes, hipMemcpyDeviceToHost), "HIP download");
}

void HipStorage::synchronize() { check(hipDeviceSynchronize(), "hipDeviceSynchronize"); }

HipTransfer::HipTransfer(size_t capacity) : capacity_(capacity) {
    check(hipHostMalloc(&host_, capacity, hipHostMallocDefault), "HIP staging buffer");
}

HipTransfer::~HipTransfer() {
    (void)hipStreamSynchronize(nullptr);
    (void)hipHostFree(host_);
}

void HipTransfer::upload(void* device, const void* src, size_t bytes) {
    if (bytes > capacity_) throw std::out_of_range("HIP staged upload");
    if (pending_) throw std::logic_error("HIP upload requires prior download to complete");
    std::memcpy(host_, src, bytes);
    check(hipMemcpyAsync(device, host_, bytes, hipMemcpyHostToDevice, nullptr), "HIP staged upload");
    pending_ = true;
}

void HipTransfer::download(void* dst, const void* device, size_t bytes) {
    if (bytes > capacity_) throw std::out_of_range("HIP staged download");
    check(hipMemcpyAsync(host_, device, bytes, hipMemcpyDeviceToHost, nullptr), "HIP staged download");
    check(hipStreamSynchronize(nullptr), "HIP staging completion");
    pending_ = false;
    std::memcpy(dst, host_, bytes);
}

struct HipModule::Impl {
    hipModule_t module{};
    std::unordered_map<std::string, hipFunction_t> functions;
    HipDevice device = HipDevice::current();
    ~Impl() { if (module) (void)hipModuleUnload(module); }
};

HipModule::HipModule(const char* source) : impl_(std::make_unique<Impl>()) {
    Program p(source);
    const std::string target = "--gpu-architecture=" + impl_->device.arch;
    const char* options[]{target.c_str(), "-ffp-contract=off"};
    const auto result = hiprtcCompileProgram(p.program, 2, options);
    if (result != HIPRTC_SUCCESS) {
        size_t bytes = 0;
        rtc(hiprtcGetProgramLogSize(p.program, &bytes));
        std::vector<char> log(bytes + 1);
        rtc(hiprtcGetProgramLog(p.program, log.data()));
        throw std::runtime_error(std::string(hiprtcGetErrorString(result)) + "\n" + log.data());
    }
    size_t bytes = 0;
    rtc(hiprtcGetCodeSize(p.program, &bytes));
    std::vector<char> code(bytes);
    rtc(hiprtcGetCode(p.program, code.data()));
    check(hipModuleLoadData(&impl_->module, code.data()), "hipModuleLoadData");
}

HipModule::~HipModule() = default;

void HipModule::enqueue(const char* name, unsigned blocks, unsigned threads, void** arguments) {
    if (!blocks || !threads || threads > impl_->device.max_threads)
        throw std::invalid_argument("invalid HIP launch geometry");
    auto& fn = impl_->functions[name];
    if (!fn) check(hipModuleGetFunction(&fn, impl_->module, name), name);
    check(hipModuleLaunchKernel(fn, blocks, 1, 1, threads, 1, 1, 0, nullptr, arguments, nullptr), name);
}

void HipModule::launch(const char* name, unsigned blocks, unsigned threads, void** arguments) {
    enqueue(name, blocks, threads, arguments);
    check(hipDeviceSynchronize(), name);
}
}  // namespace basalt::core
