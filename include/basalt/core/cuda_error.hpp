// include/basalt/core/cuda_error.hpp - CUDA's text for an error code, safe to append to a message.
#pragma once

#include <cuda_runtime.h>

#include <string>

namespace basalt::core {

/// cudaGetErrorString, or the bare code when it returns null: on Windows Arm64 the static runtime takes every call from
/// the driver's library, its error texts included, so without a driver it has none.
inline std::string cuda_error_text(cudaError_t e) {
    const char* text = cudaGetErrorString(e);
    return text ? text : "CUDA error " + std::to_string((int) e);
}

/// Formats `<scope>: <what>: <cuda_error_text(e)>` so prompt and session CUDA failures keep the driver's error.
inline std::string cuda_error_message(const char* scope, const char* what, cudaError_t e) {
    return std::string(scope) + ": " + what + ": " + cuda_error_text(e);
}

}  // namespace basalt::core
