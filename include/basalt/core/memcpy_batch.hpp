// include/basalt/core/memcpy_batch.hpp - a list of copies queued on a stream with one runtime call.
//
// Header-only, so the model libraries and the test programs that do not link `core` use it too.
#pragma once

#include <cuda_runtime_api.h>

#include <cstddef>
#include <vector>

namespace basalt::core {

/// Queues dsts[i] <- srcs[i], lens[i] bytes each, on `stream` as one batched copy. A call for each copy costs the host
/// about as long as the link takes to move a layer's worth of them, which leaves the launches of the kernels behind it
/// waiting; one call for the list does not. The sources are a card's memory or page-locked host memory, the destinations a
/// card's memory or page-locked host memory (a copy out of a card on that card's own stream included). Returns false,
/// with nothing queued, when the runtime has no batched copy or refuses this one: the caller copies one by one.
inline bool memcpy_batch_async([[maybe_unused]] const std::vector<void*>& dsts, [[maybe_unused]] const std::vector<const void*>& srcs,
                               [[maybe_unused]] const std::vector<size_t>& lens, [[maybe_unused]] cudaStream_t stream) {
#if CUDART_VERSION >= 13000
    if (dsts.empty()) return true;
    cudaMemcpyAttributes attrs{};
    attrs.srcAccessOrder = cudaMemcpySrcAccessOrderStream;
    size_t attrs_from = 0;
    if (cudaMemcpyBatchAsync(dsts.data(), srcs.data(), lens.data(), dsts.size(), &attrs, &attrs_from, 1, stream) == cudaSuccess)
        return true;
    (void) cudaGetLastError();
#endif
    return false;
}

}  // namespace basalt::core
