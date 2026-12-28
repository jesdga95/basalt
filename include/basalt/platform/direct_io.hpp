#pragma once

#include <cstddef>
#include <cstdint>
#include <memory>
#include <span>
#include <string>

namespace basalt::platform {

// Read/write backing file with exact, aligned transfers. An open fails when
// unbuffered I/O is unavailable. The caller serializes batches and size changes.
class DirectIoFile {
public:
    struct Io {
        uint64_t offset;
        void* buffer;
        uint64_t bytes;
        std::string error;
    };

    DirectIoFile();
    ~DirectIoFile();
    DirectIoFile(const DirectIoFile&) = delete;
    DirectIoFile& operator=(const DirectIoFile&) = delete;

    // Creates missing parent directories and returns the alignment for this path,
    // or zero with an error on failure.
    static uint32_t alignment_for(const std::string& path, std::string& err);
    bool open_file(const std::string& path, uint32_t sector_size, std::string& err);
    void close_file() noexcept;
    bool is_open() const noexcept;
    bool bypasses_os_cache() const noexcept;
    uint64_t size() const noexcept;
    bool grow_to(uint64_t bytes, std::string& err);
    bool write_exact_at(uint64_t offset, const void* buffer, uint64_t bytes, std::string& err);
    bool read_exact_at(uint64_t offset, void* buffer, uint64_t bytes, std::string& err);
    bool batch(bool write, std::span<Io> requests, std::string& err);

    static void* alloc_aligned(std::size_t bytes) noexcept;
    static void free_aligned(void* p) noexcept;

private:
    struct Impl;
    std::unique_ptr<Impl> impl_;
};

}  // namespace basalt::platform
