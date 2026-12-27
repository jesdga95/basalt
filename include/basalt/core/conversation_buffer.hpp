#pragma once

#include "basalt/platform/memory.hpp"

#include <algorithm>
#include <cstddef>
#include <cstdint>
#include <cstring>
#include <initializer_list>
#include <new>
#include <type_traits>
#include <utility>
#include <vector>

namespace basalt::core {

class ConversationSegmentPool;

// Snapshot-owned host storage. Appending never relocates existing payloads;
// only the small segment directory can move. No sharing or copy-on-write is
// needed because a parked image and its retained active buffers have one owner.
class ConversationBuffer {
public:
    static constexpr size_t segment_bytes = 16 * 1024 * 1024;
    // A fresh capture splits each buffer independently, including its exact tail.
    static void append_prefault_sizes(std::vector<size_t>& sizes, size_t bytes) {
        sizes.insert(sizes.end(), bytes / segment_bytes, segment_bytes);
        if (bytes % segment_bytes) sizes.push_back(bytes % segment_bytes);
    }

    ConversationBuffer() = default;
    ConversationBuffer(std::initializer_list<uint8_t> values);
    ConversationBuffer(const ConversationBuffer&) = default;
    ConversationBuffer& operator=(const ConversationBuffer&) = default;
    ConversationBuffer(ConversationBuffer&& other) noexcept;
    ConversationBuffer& operator=(ConversationBuffer&& other) noexcept {
        if (this == &other) return *this;
        segments_ = std::move(other.segments_);
        size_ = std::exchange(other.size_, 0);
        return *this;
    }

    size_t size() const { return size_; }
    bool empty() const { return size_ == 0; }
    size_t bytes() const {
        size_t n = segments_.capacity() * sizeof(Segment);
        for (const auto& segment : segments_) n += segment.capacity();
        return n;
    }
    size_t full_segments() const;
    // Includes the old directory while reserve allocates its replacement.
    // Saturation makes an overflowing estimate fail admission before resize.
    size_t allocation_peak(size_t n, bool compact_growth = false) const;
    void resize(size_t n, uint8_t value = 0) { grow_or_shrink(n, &value); }
    /// The same without writing the new bytes: for a caller that overwrites every one of them (a read from a file).
    void resize_for_overwrite(size_t n, ConversationSegmentPool* pool = nullptr, bool compact_growth = false) {
        grow_or_shrink(n, nullptr, pool, compact_growth);
    }
    void pop_back() { resize(size_ - 1); }

    // fn(pointer, count, absolute_offset); false aborts a transfer immediately.
    template<class Fn> bool visit(size_t offset, size_t count, Fn fn) {
        return visit_impl(*this, offset, count, fn);
    }
    template<class Fn> bool visit(size_t offset, size_t count, Fn fn) const {
        return visit_impl(*this, offset, count, fn);
    }
    bool read(void* target, size_t offset, size_t count) const;
    bool operator==(const ConversationBuffer& other) const;

private:
    // a segment's bytes are written by the caller (a fill value or a copy), never zeroed first by the vector itself
    template <class T>
    struct NoInit {
        using value_type = T;
        using is_always_equal = std::true_type;
        using propagate_on_container_move_assignment = std::true_type;
        template <class U> struct rebind { using other = NoInit<U>; };
        NoInit() = default;
        template <class U> NoInit(const NoInit<U>&) noexcept {}
        // A block of at least one huge page starts on a huge page boundary and asks for huge pages, where the system gives them
        // on request, so the copy of a conversation's cells into fresh memory faults 2 MiB at a time, not 4 KiB: the base page
        // faults were most of its time. Allocation and release choose by the same answer (fixed for the process). Elsewhere
        // alloc_reclaimable/free_reclaimable handle it.
        static constexpr size_t huge_bytes = size_t(2) << 20;
        static bool huge(size_t bytes) { return bytes >= huge_bytes && basalt::platform::hugepages_on_request(); }
        T* allocate(size_t n) {
            if (n > SIZE_MAX / sizeof(T)) throw std::bad_alloc();
            const size_t bytes = n * sizeof(T);
            if (!huge(bytes)) return static_cast<T*>(basalt::platform::alloc_reclaimable(bytes));
            void* p = basalt::platform::alloc_aligned(bytes, huge_bytes);
            if (!p) throw std::bad_alloc();
            basalt::platform::advise_hugepages(p, bytes);
            return static_cast<T*>(p);
        }
        void deallocate(T* p, size_t n) noexcept {
            const size_t bytes = n * sizeof(T);
            if (!huge(bytes)) basalt::platform::free_reclaimable(p, bytes);
            else basalt::platform::free_aligned(p);
        }
        template <class U> void construct(U* p) { ::new (static_cast<void*>(p)) U; }
        template <class U, class... A> void construct(U* p, A&&... a) { ::new (static_cast<void*>(p)) U(std::forward<A>(a)...); }
        template <class U> bool operator==(const NoInit<U>&) const noexcept { return true; }
        template <class U> bool operator!=(const NoInit<U>&) const noexcept { return false; }
    };
    using Segment = std::vector<uint8_t, NoInit<uint8_t>>;
    friend class ConversationSegmentPool;
    static Segment take_segment(ConversationSegmentPool* pool, size_t capacity);
    void grow_or_shrink(size_t n, const uint8_t* value, ConversationSegmentPool* pool = nullptr, bool compact_growth = false);
    // A fresh capture allocates exactly its payload. Later appends reserve
    // geometrically growing segments, bounded by 16 MiB. Small chat turns then
    // extend the final allocation instead of adding one transfer per turn.
    static size_t segment_capacity(size_t count, size_t previous, bool growing, bool compact_growth = false) {
        if (!growing) return count;
        // Retained media-sized tails must not fund another media-sized reserve for a short append.
        if (compact_growth) return std::max(count, std::min<size_t>(segment_bytes, 256 * 1024));
        return std::max(count, std::min(segment_bytes, std::max<size_t>(65536, std::min(previous, segment_bytes/2)*2)));
    }
    static bool add(size_t& n, size_t extra) {
        if (extra > SIZE_MAX - n) return false;
        n += extra;
        return true;
    }
    template<class Self, class Fn> static bool visit_impl(Self& self, size_t offset, size_t count, Fn fn) {
        if (offset > self.size_ || count > self.size_ - offset) return false;
        size_t begin = 0;
        for (auto& segment : self.segments_) {
            if (!count) break;
            const size_t end = begin + segment.size();
            if (offset < end) {
                const size_t n = std::min(count, end - offset);
                if (!fn(segment.data() + offset - begin, n, offset)) return false;
                offset += n; count -= n;
            }
            begin = end;
        }
        return count == 0;
    }
    std::vector<Segment> segments_;
    size_t size_ = 0;
};

// Only completed full segments are interchangeable without changing the image's allocation or copy layout.
class ConversationSegmentPool {
public:
    ConversationSegmentPool() = default;
    ConversationSegmentPool(ConversationSegmentPool&&) noexcept = default;
    ConversationSegmentPool& operator=(ConversationSegmentPool&&) noexcept = default;
    size_t bytes() const;
    size_t reusable_bytes(const std::vector<size_t>& sizes) const;
    // Keep compatible ready allocations for a replacement plan; discard only
    // unmatched allocations so obsolete tails cannot occupy the shared cap.
    std::vector<size_t> retain_for(const std::vector<size_t>& sizes);
    void clear(bool reclaim_heap = true);
    // A branch reserve lends whole segments. A smaller ready tail cannot fund one.
    void discard_tails();
    void trim(size_t segments, bool reclaim_heap = true);

    // Consumes a buffer that is no longer eligible for restore.
    void recycle(ConversationBuffer& buffer, size_t limit_bytes, bool tails = false);

private:
    friend class ConversationBuffer;
    static bool compatible(size_t capacity, size_t need);
    std::vector<ConversationBuffer::Segment> free_;
};

} // namespace basalt::core
