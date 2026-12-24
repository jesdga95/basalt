// Bounds for a positional cache copy, shared by packed and interleaved cell layouts.
#pragma once

#include <cstddef>
#include <cstdint>
#include <limits>

namespace basalt::core {

struct CellCopyRows {
    size_t row_bytes = 0;
    int64_t positions = 0;
    int64_t to_pitch = 0, from_pitch = 0;

    size_t pitch(int64_t stride) const { return stride == 0 ? row_bytes : (size_t) stride; }

    bool extent(int64_t stride, size_t& bytes) const {
        bytes = 0;
        if (positions < 0 || stride < 0 || (stride != 0 && (uint64_t) stride < row_bytes)) return false;
        if (positions == 0) return true;
        if (row_bytes == 0) return false;
        const uint64_t rows = (uint64_t) positions - 1;
        const size_t step = pitch(stride);
        if (rows > (std::numeric_limits<size_t>::max() - row_bytes) / step) return false;
        bytes = (size_t) rows * step + row_bytes;
        return true;
    }

    bool valid(const void* to, const void* from) const {
        size_t to_bytes = 0, from_bytes = 0;
        if (!extent(to_pitch, to_bytes) || !extent(from_pitch, from_bytes)) return false;
        if (positions == 0) return true;
        if (to == nullptr || from == nullptr) return false;
        const uintptr_t a = reinterpret_cast<uintptr_t>(to), b = reinterpret_cast<uintptr_t>(from);
        const uintptr_t end = std::numeric_limits<uintptr_t>::max();
        if (to_bytes > end - a || from_bytes > end - b) return false;
        return a + to_bytes <= b || b + from_bytes <= a;
    }
};

}  // namespace basalt::core
