// A positional cache transfer drains both owners before backing and finishes every queued copy before returning.
#pragma once

#include "basalt/core/cell_copy_layout.hpp"
#include "basalt/core/on_device.hpp"

#include <cuda_runtime_api.h>

#include <string>
#include <utility>
#include <vector>

namespace basalt::core {

class CellCopyPlan {
public:
    void add_stream(int device, cudaStream_t stream);

    void rows(void* to, const void* from, size_t row_bytes, int64_t positions, int64_t to_pitch, int64_t from_pitch,
              int device, cudaStream_t to_stream, cudaStream_t from_stream);

    void contiguous(void* to, const void* from, size_t bytes, int device, cudaStream_t to_stream, cudaStream_t from_stream);

    bool valid(std::string& err) const;

    bool drain(std::string& err) const;

    // Back every destination before this call. A driver failure can leave copied rows, so the caller invalidates the slot.
    bool copy(std::string& err) const;

private:
    struct Stream { int device; cudaStream_t stream; };
    struct Span {
        void* to;
        const void* from;
        CellCopyRows layout;
        int device;
        cudaStream_t stream;
    };

    static cudaError_t selected(int device);

    std::vector<Stream> streams_;
    std::vector<Span> spans_;
};

}  // namespace basalt::core
