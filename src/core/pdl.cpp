// src/core/pdl.cpp - which kernels can start before the one ahead of them has finished (kernels/pdl.hpp).
#include <cuda_runtime.h>

#include <map>
#include <mutex>
#include <utility>

namespace basalt::kernels {

#if defined(CUDART_VERSION) && CUDART_VERSION >= 12030
bool pdl_kernel_ok(const void* func) {
    int dev = 0;
    if (cudaGetDevice(&dev) != cudaSuccess) {
        (void) cudaGetLastError();
        return false;
    }
    static std::mutex mu;
    static std::map<std::pair<const void*, int>, bool> known;
    std::lock_guard<std::mutex> lock(mu);
    const auto key = std::make_pair(func, dev);
    const auto it = known.find(key);
    if (it != known.end()) return it->second;
    int major = 0;
    cudaFuncAttributes fa{};
    bool ok = cudaDeviceGetAttribute(&major, cudaDevAttrComputeCapabilityMajor, dev) == cudaSuccess && major >= 9;
    if (ok) {
        if (cudaFuncGetAttributes(&fa, func) != cudaSuccess) {
            (void) cudaGetLastError();
            ok = false;
        } else {
            ok = fa.ptxVersion >= 90 && fa.binaryVersion >= 90;
        }
    }
    known[key] = ok;
    return ok;
}
#endif

}  // namespace basalt::kernels
