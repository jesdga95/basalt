#pragma once

#include <cstdint>
#include <cstdio>
#include <utility>

namespace basalt::core {

// One backend allocation per region. Slices borrow the arena and expire with it.
// Transfers complete before returning, so the caller can reuse host memory immediately.
template <class Storage>
class BufferArena {
    using Error = typename Storage::Error;

public:
    class Slice {
        friend class BufferArena;
        const BufferArena* owner_;
        uint64_t offset_, size_;
        Slice(const BufferArena* owner, uint64_t offset, uint64_t size)
            : owner_(owner), offset_(offset), size_(size) {}

    public:
        uint64_t offset() const { return offset_; }
        uint64_t size() const { return size_; }
    };

    template <class... Args>
    explicit BufferArena(uint64_t bytes, Args&&... args)
        : capacity_(bytes), storage_(checked_capacity(bytes), std::forward<Args>(args)...) {}
    BufferArena(const BufferArena&) = delete;
    BufferArena& operator=(const BufferArena&) = delete;

    uint64_t capacity() const { return capacity_; }
    uint64_t used() const { return used_; }
    uint64_t peak() const { return used_; }
    const Storage& storage() const { return storage_; }

    Slice slice(Slice parent, uint64_t offset, uint64_t bytes) const {
        check_range(parent, bytes, offset);
        return Slice(this, parent.offset_ + offset, bytes);
    }

    // Alignment is relative to the start of the backend buffer.
    Slice allocate(uint64_t bytes, uint64_t align = 256) {
        if (!align || (align & (align - 1)))
            throw Error("DeviceArena::allocate alignment must be a power of two", -1);
        if (!bytes) return Slice(this, used_, 0);
        const uint64_t padding = (uint64_t{0} - used_) & (align - 1);
        const uint64_t remaining = capacity_ - used_;
        if (padding > remaining || bytes > remaining - padding) {
            char msg[256];
            std::snprintf(msg, sizeof(msg),
                          "DeviceArena out of memory: asked for %llu B after %llu B (align %llu) in a %llu B region",
                          (unsigned long long) bytes, (unsigned long long) used_,
                          (unsigned long long) align, (unsigned long long) capacity_);
            throw Error(msg, -1);
        }
        const uint64_t start = used_ + padding;
        used_ = start + bytes;
        return Slice(this, start, bytes);
    }

    void upload(Slice dst, const void* src, uint64_t bytes, uint64_t offset = 0) {
        check_transfer(dst, src, bytes, offset);
        if (bytes) storage_.upload(dst.offset_ + offset, src, bytes);
    }

    void download(Slice src, void* dst, uint64_t bytes, uint64_t offset = 0) {
        check_transfer(src, dst, bytes, offset);
        if (bytes) storage_.download(src.offset_ + offset, dst, bytes);
    }

    void synchronize() { storage_.synchronize(); }

private:
    static uint64_t checked_capacity(uint64_t bytes) {
        if (!bytes) throw Error("DeviceArena of 0 bytes", -1);
        return bytes;
    }

    void check_range(Slice slice, uint64_t bytes, uint64_t offset) const {
        if (slice.owner_ != this) throw Error("DeviceArena: foreign slice", -1);
        if (offset > slice.size_ || bytes > slice.size_ - offset)
            throw Error("DeviceArena: transfer outside slice", -1);
    }

    void check_transfer(Slice slice, const void* host, uint64_t bytes, uint64_t offset) const {
        check_range(slice, bytes, offset);
        if (bytes && !host) throw Error("DeviceArena: null host buffer", -1);
    }

    const uint64_t capacity_;
    uint64_t used_ = 0;
    Storage storage_;
};

}  // namespace basalt::core
