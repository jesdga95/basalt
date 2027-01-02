#pragma once

#include <string>

namespace basalt::prefill::detail {

// Binding the stream resets the cuBLAS workspace. Keep track of the handle's actual stream even if the
// workspace call fails, so cleanup can drain that stream and restore the original binding.
template <class SetStream, class SetWorkspace>
bool bind_gemm_stream(void*& active, void* next, SetStream bind, SetWorkspace workspace, std::string& err) {
    if (const int status = bind(next); status != 0) {
        err = "prefill gemm: cublasSetStream: cuBLAS status " + std::to_string(status);
        return false;
    }
    active = next;
    if (const int status = workspace(); status != 0) {
        err = "prefill gemm: cublasSetWorkspace: cuBLAS status " + std::to_string(status);
        return false;
    }
    return true;
}

}  // namespace basalt::prefill::detail
