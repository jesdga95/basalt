// src/models/mistral5/queued_copy.hpp - a copy that has to be on its stream before anything reads what it brings.
#pragma once

#include "basalt/core/cuda_error.hpp"

#include <cuda_runtime.h>

#include <stdexcept>
#include <string>

namespace basalt::models::mistral5 {

/// Throws when a copy was refused with `e`. `what` names the copy in the error.
inline void require_queued(cudaError_t e, const char* what) {
    if (e != cudaSuccess) throw std::runtime_error(std::string("mistral5 prompt: cannot copy ") + what + ": " + core::cuda_error_text(e));
}

/// Queues a copy on `st`, or throws. A refused copy leaves the bytes that were there before, and waiting for the stream
/// does not tell. `what` names the copy in the error.
inline void queue_copy(void* dst, const void* src, size_t bytes, cudaMemcpyKind kind, cudaStream_t st, const char* what) {
    const cudaError_t e = cudaMemcpyAsync(dst, src, bytes, kind, st);
    if (e != cudaSuccess) (void) cudaGetLastError();
    require_queued(e, what);
}

}  // namespace basalt::models::mistral5
