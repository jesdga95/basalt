// include/basalt/backend/cuda/dispatch/arch_dispatch.hpp
// Compile-time and runtime CUDA architecture classification and dispatch for Basalt-T4.
#pragma once

#include <cstddef>
#include <string>

namespace basalt::backend::cuda {

enum class GpuArch {
    Unknown,
    Turing,     // sm_75 (Tesla T4, RTX 20xx)
    Ampere,     // sm_80 / sm_86
    Ada,        // sm_89
    Hopper,     // sm_90
    Blackwell,  // sm_100 / sm_120 / sm_121
};

/// Classify a compute capability (major.minor) into a backend family.
inline constexpr GpuArch classify_cuda_arch(int major, int minor) {
    const int cc = major * 10 + minor;
    if (cc == 75) return GpuArch::Turing;
    if (cc == 80 || cc == 86) return GpuArch::Ampere;
    if (cc == 89) return GpuArch::Ada;
    if (cc == 90) return GpuArch::Hopper;
    if (cc == 100 || cc == 120 || cc == 121) return GpuArch::Blackwell;
    return GpuArch::Unknown;
}

/// Human-readable backend name.
inline const char* arch_backend_name(GpuArch arch) {
    switch (arch) {
        case GpuArch::Turing: return "turing";
        case GpuArch::Ampere: return "ampere";
        case GpuArch::Ada: return "ada";
        case GpuArch::Hopper: return "hopper";
        case GpuArch::Blackwell: return "blackwell";
        default: return "unknown";
    }
}

/// Feature capability summary used for explicit runtime dispatch (never silent CPU fallback).
struct ArchCapabilities {
    GpuArch arch = GpuArch::Unknown;
    int cc = 0;
    size_t max_optin_smem_bytes = 0;
    bool has_cp_async = false;
    bool has_ldmatrix = false;
    bool has_fp16_mma_1688 = false;
    bool has_fp16_mma_16816 = false;
    bool has_int8_mma_8816 = false;
    bool has_int8_mma_16832 = false;
    bool has_native_bf16 = false;
    bool has_native_fp8 = false;
    bool has_native_fp4 = false;
    bool has_tma = false;
    bool has_mbarrier = false;
    bool has_clusters = false;
    bool has_pdl = false;
    bool has_cuda_graphs = false;
};

inline constexpr ArchCapabilities query_arch_capabilities(int major, int minor) {
    ArchCapabilities c;
    c.arch = classify_cuda_arch(major, minor);
    c.cc = major * 10 + minor;
    switch (c.arch) {
        case GpuArch::Turing:
            c.max_optin_smem_bytes = 64u * 1024u;
            c.has_ldmatrix = true;
            c.has_fp16_mma_1688 = true;
            c.has_int8_mma_8816 = true;
            c.has_cuda_graphs = true;
            break;
        case GpuArch::Ampere:
            c.max_optin_smem_bytes = (c.cc == 80 ? 164u : 99u) * 1024u;
            c.has_cp_async = true;
            c.has_ldmatrix = true;
            c.has_fp16_mma_16816 = true;
            c.has_int8_mma_16832 = true;
            c.has_native_bf16 = true;
            c.has_cuda_graphs = true;
            break;
        case GpuArch::Ada:
            c.max_optin_smem_bytes = 99u * 1024u;
            c.has_cp_async = true;
            c.has_ldmatrix = true;
            c.has_fp16_mma_16816 = true;
            c.has_int8_mma_16832 = true;
            c.has_native_bf16 = true;
            c.has_native_fp8 = true;
            c.has_cuda_graphs = true;
            break;
        case GpuArch::Hopper:
            c.max_optin_smem_bytes = 227u * 1024u;
            c.has_cp_async = true;
            c.has_ldmatrix = true;
            c.has_fp16_mma_16816 = true;
            c.has_int8_mma_16832 = true;
            c.has_native_bf16 = true;
            c.has_native_fp8 = true;
            c.has_tma = true;
            c.has_mbarrier = true;
            c.has_clusters = true;
            c.has_pdl = true;
            c.has_cuda_graphs = true;
            break;
        case GpuArch::Blackwell:
            c.max_optin_smem_bytes = 99u * 1024u;
            c.has_cp_async = true;
            c.has_ldmatrix = true;
            c.has_fp16_mma_16816 = true;
            c.has_int8_mma_16832 = true;
            c.has_native_bf16 = true;
            c.has_native_fp8 = true;
            c.has_native_fp4 = true;
            c.has_tma = true;
            c.has_mbarrier = true;
            c.has_clusters = true;
            c.has_pdl = true;
            c.has_cuda_graphs = true;
            break;
        default:
            break;
    }
    return c;
}

/// Compile-time active backend derived from BASALT_CUDA_CC.
inline constexpr GpuArch active_compile_arch() {
#if defined(BASALT_CUDA_CC)
    return classify_cuda_arch(BASALT_CUDA_CC / 10, BASALT_CUDA_CC % 10);
#else
    return GpuArch::Blackwell;
#endif
}

}  // namespace basalt::backend::cuda
