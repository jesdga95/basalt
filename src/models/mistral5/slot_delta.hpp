#pragma once
#include <cstddef>
#include <cstdint>
#include <type_traits>

namespace basalt::models::mistral5 {
// A graph always consumes the same resident table. For a small number of
// changes a kernel argument replaces the full pinned copy before replay.
struct SlotDelta {
    static constexpr unsigned limit = 96;
    unsigned count{};
    unsigned index[limit]{};
    unsigned long long value[limit]{};

    void put(std::size_t offset, unsigned long long word) {
        if (count >= limit || offset > UINT32_MAX) {
            count = limit + 1;
            return;
        }
        index[count] = unsigned(offset);
        value[count++] = word;
    }
    bool fits() const { return count && count <= limit; }
};
static_assert(std::is_trivially_copyable_v<SlotDelta> && sizeof(SlotDelta) <= 1536);
} // namespace basalt::models::mistral5
