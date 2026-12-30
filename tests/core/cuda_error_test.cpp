// tests/core/cuda_error_test.cpp - cuda_error_text and cuda_error_message formatting (CPU only, no GPU).
#include "basalt/core/cuda_error.hpp"

#include <cstdio>
#include <cstdlib>
#include <string>

namespace {
int checks = 0;
void check(bool ok, const char* label) {
    ++checks;
    if (!ok) {
        std::fprintf(stderr, "FAIL: %s\n", label);
        std::exit(1);
    }
}
}  // namespace

int main() {
    using basalt::core::cuda_error_message;
    using basalt::core::cuda_error_text;

    const std::string oom = cuda_error_text(cudaErrorMemoryAllocation);
    check(!oom.empty(), "cuda_error_text returns non-empty text for OOM");

    const std::string msg = cuda_error_message("gemma4", "the prompt failed at the final sync", cudaErrorIllegalAddress);
    check(msg.rfind("gemma4: the prompt failed at the final sync: ", 0) == 0,
          "cuda_error_message preserves scope and detail prefix");
    check(msg.size() > std::string("gemma4: the prompt failed at the final sync: ").size(),
          "cuda_error_message appends CUDA error text");
    check(msg.find(cuda_error_text(cudaErrorIllegalAddress)) != std::string::npos,
          "cuda_error_message includes cuda_error_text output");

    const std::string launch = cuda_error_message("museglimmer", "the prompt failed", cudaErrorLaunchFailure);
    check(launch == "museglimmer: the prompt failed: " + cuda_error_text(cudaErrorLaunchFailure),
          "cuda_error_message matches expected format");

    const std::string unknown = cuda_error_text(static_cast<cudaError_t>(999999));
    check(!unknown.empty(), "cuda_error_text handles unknown error codes safely");

    std::printf("cuda_error_test: ok (%d checks)\n", checks);
    return 0;
}
