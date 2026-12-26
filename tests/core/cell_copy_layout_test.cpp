// Positional copy bounds are checked without a device or a CUDA runtime.
#include "basalt/core/cell_copy_layout.hpp"

#include <array>
#include <cstdio>
#include <limits>

namespace {
int fails = 0;
int checks = 0;
void check(bool ok, const char* what) {
    ++checks;
    if (!ok) {
        std::printf("FAIL %s\n", what);
        ++fails;
    }
}
}  // namespace

int run_cell_copy_layout_test() {
    using basalt::core::CellCopyRows;
    fails = 0;
    checks = 0;
    std::array<uint8_t, 8192> buffers;
    void* to = buffers.data();
    const void* from = buffers.data() + 4096;
    for (size_t row = 0; row <= 32; ++row)
        for (int64_t positions = -1; positions <= 24; ++positions)
            for (int64_t stride = -1; stride <= 48; ++stride) {
                const CellCopyRows layout{row, positions, stride, stride};
                const bool expected = positions >= 0 && stride >= 0 &&
                                      (stride == 0 || (size_t) stride >= row) && (positions == 0 || row != 0);
                size_t bytes = 0;
                const bool fits = layout.extent(stride, bytes);
                check(fits == expected, "all small packed and strided shapes validate");
                check(layout.valid(to, from) == expected, "all small copy pairs validate");
                if (!expected) continue;
                size_t last = 0;
                for (int64_t p = 0; p < positions; ++p) last = (size_t) p * (stride == 0 ? row : (size_t) stride) + row;
                check(bytes == last, "the span ends at the last row, without trailing padding");
            }
    for (size_t row : {size_t(8), size_t(16), size_t(64), size_t(128), size_t(260), size_t(512)}) {
        const CellCopyRows packed{row, 4, 0, 0};
        const CellCopyRows pooled{row, 4, (int64_t) (row + 128), (int64_t) (row + 256)};
        size_t bytes = 0;
        check(packed.valid(to, from) && pooled.valid(to, from), "codes, scales and packed row formats validate");
        check(pooled.extent(pooled.to_pitch, bytes) && bytes == 4 * row + 3 * 128, "destination stride is independent");
        check(pooled.extent(pooled.from_pitch, bytes) && bytes == 4 * row + 3 * 256, "source stride is independent");
    }
    {
        const CellCopyRows empty{0, 0, 0, 0}, one{16, 1, 64, 64}, rows{16, 3, 64, 64};
        check(empty.valid(nullptr, nullptr), "no positions permit absent buffers");
        check(!one.valid(nullptr, from) && !one.valid(to, nullptr), "nonempty copies require both buffers");
        check(!one.valid(to, to), "self-copy is rejected");
        check(one.valid(to, buffers.data() + 16), "adjacent spans do not overlap");
        check(one.valid(buffers.data() + 16, to), "adjacency is symmetric");
        check(!one.valid(to, buffers.data() + 15), "one overlapping byte is rejected");
        check(!rows.valid(to, buffers.data() + 143), "strided spans reject overlap at the last row");
        check(rows.valid(to, buffers.data() + 144), "the last row's end is an exclusive bound");
        check(!CellCopyRows{16, 1, 15, 16}.valid(to, from) &&
              !CellCopyRows{16, 1, 16, 15}.valid(to, from), "both pitches must hold a row");
    }
    {
        const size_t max = std::numeric_limits<size_t>::max();
        const int64_t most = std::numeric_limits<int64_t>::max();
        size_t bytes = 0;
        check(!CellCopyRows{max, 2, 0, 0}.extent(0, bytes), "packed multiplication cannot wrap");
        check(!CellCopyRows{3, most, 0, 0}.extent(0, bytes), "a large position count cannot wrap");
        check(!CellCopyRows{16, most, most, most}.extent(most, bytes), "a large stride cannot wrap");
        check(CellCopyRows{max, 1, 0, 0}.extent(0, bytes) && bytes == max, "one row needs no stride multiplication");
        const uintptr_t end = std::numeric_limits<uintptr_t>::max();
        const void* near_end = reinterpret_cast<const void*>(end - 7);
        check(!CellCopyRows{8, 1, 0, 0}.valid(to, near_end), "source address arithmetic cannot wrap");
        check(!CellCopyRows{8, 1, 0, 0}.valid(const_cast<void*>(near_end), from), "destination address arithmetic cannot wrap");
    }
    if (fails == 0) std::printf("cell_copy_layout_test: %d checks passed\n", checks);
    return fails == 0 ? 0 : 1;
}
