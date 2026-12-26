// src/core/green_ctx.cpp - a green context of the current card, through the driver entry points the runtime finds.
#include "basalt/core/green_ctx.hpp"

#include <cuda.h>
#include <cuda_runtime.h>
#include <mutex>

namespace basalt::core::green {

#if CUDA_VERSION >= 13010   // the first toolkit whose CUdevSmResource names the split step
namespace {
struct Fns {
    CUresult (CUDAAPI* device_get)(CUdevice*, int) = nullptr;
    CUresult (CUDAAPI* get_resource)(CUdevice, CUdevResource*, CUdevResourceType) = nullptr;
    CUresult (CUDAAPI* split)(CUdevResource*, unsigned*, const CUdevResource*, CUdevResource*, unsigned, unsigned) = nullptr;
    CUresult (CUDAAPI* desc)(CUdevResourceDesc*, CUdevResource*, unsigned) = nullptr;
    CUresult (CUDAAPI* create)(CUgreenCtx*, CUdevResourceDesc, CUdevice, unsigned) = nullptr;
    CUresult (CUDAAPI* stream_create)(CUstream*, CUgreenCtx, unsigned, int) = nullptr;
    bool ok = false;
};

template <class F> bool entry(const char* name, F& f) {
    void* p = nullptr;
    cudaDriverEntryPointQueryResult q{};
    // the entry points of the headers built against, whose structs these calls take
    const cudaError_t e = cudaGetDriverEntryPointByVersion(name, &p, CUDA_VERSION, cudaEnableDefault, &q);
    if (e != cudaSuccess || q != cudaDriverEntryPointSuccess || p == nullptr) {
        (void) cudaGetLastError();
        return false;
    }
    f = reinterpret_cast<F>(p);
    return true;
}

const Fns& fns() {
    static const Fns v = [] {
        Fns x;
        x.ok = entry("cuDeviceGet", x.device_get) && entry("cuDeviceGetDevResource", x.get_resource) &&
               entry("cuDevSmResourceSplitByCount", x.split) && entry("cuDevResourceGenerateDesc", x.desc) &&
               entry("cuGreenCtxCreate", x.create) && entry("cuGreenCtxStreamCreate", x.stream_create);
        return x;
    }();
    return v;
}

std::mutex g_mu;
CUgreenCtx g_ctx = nullptr;
int g_sms = 0, g_card = 0;
}  // namespace

bool init_half(std::string& why) {
    std::lock_guard<std::mutex> lock(g_mu);
    if (g_ctx != nullptr) return true;
    const Fns& f = fns();
    if (!f.ok) { why = "the driver has no green contexts"; return false; }
    int dev = 0;
    CUdevice d = 0;
    CUdevResource all{}, part{}, rest{};
    unsigned n = 1;
    CUdevResourceDesc desc = nullptr;
    if (cudaGetDevice(&dev) != cudaSuccess || f.device_get(&d, dev) != CUDA_SUCCESS ||
        f.get_resource(d, &all, CU_DEV_RESOURCE_TYPE_SM) != CUDA_SUCCESS) {
        why = "the card's SMs could not be read";
        return false;
    }
    const int half = half_share((int) all.sm.smCount, (int) all.sm.smCoscheduledAlignment, (int) all.sm.minSmPartitionSize);
    if (half <= 0) { why = "the card is too small to split"; return false; }
    if (f.split(&part, &n, &all, &rest, 0, (unsigned) half) != CUDA_SUCCESS || n != 1 ||
        f.desc(&desc, &part, 1) != CUDA_SUCCESS || f.create(&g_ctx, desc, d, CU_GREEN_CTX_DEFAULT_STREAM) != CUDA_SUCCESS) {
        g_ctx = nullptr;
        why = "the card could not be split at " + std::to_string(half) + " SMs";
        return false;
    }
    g_sms = (int) part.sm.smCount;
    g_card = (int) all.sm.smCount;
    return true;
}

int sms() { return g_sms; }
int card_sms() { return g_card; }

void* stream() {
    std::lock_guard<std::mutex> lock(g_mu);
    CUstream s = nullptr;
    if (g_ctx == nullptr || fns().stream_create(&s, g_ctx, CU_STREAM_NON_BLOCKING, 0) != CUDA_SUCCESS) return nullptr;
    return (void*) s;
}
#else
bool init_half(std::string& why) {
    why = "built with a toolkit before CUDA 13.1";
    return false;
}
int sms() { return 0; }
int card_sms() { return 0; }
void* stream() { return nullptr; }
#endif

}  // namespace basalt::core::green
