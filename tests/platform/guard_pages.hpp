// tests/platform/guard_pages.hpp - host buffers with a page nothing may touch on either side, for the CPU kernels' tests.
//
// A SIMD load that runs a few bytes past a matrix reads whatever the heap keeps there and changes no output, so comparing
// outputs cannot see it.  Here the buffer's last byte is the last one before an inaccessible page (`at_end`), or its first
// byte the first one after such a page: an access outside on that side stops the program.  One buffer guards one side to
// the byte (the other has the rest of a page), so a check runs with both.
#pragma once

#include <cstddef>
#include <cstdint>
#include <cstdio>
#include <cstdlib>

#if defined(_WIN32)
#include "basalt/platform/win.hpp"
#else
#include <sys/mman.h>
#include <unistd.h>
#endif

namespace guard_pages {

class Buffer {
public:
    Buffer(size_t bytes, bool at_end) : bytes_(bytes) {
        const size_t page = page_bytes(), body = (bytes + page - 1) / page * page;
        total_ = body + 2 * page;
#if defined(_WIN32)
        base_ = static_cast<uint8_t*>(VirtualAlloc(nullptr, total_, MEM_RESERVE, PAGE_NOACCESS));
        const bool ok = base_ != nullptr && VirtualAlloc(base_ + page, body, MEM_COMMIT, PAGE_READWRITE) != nullptr;
#else
        void* const p = mmap(nullptr, total_, PROT_NONE, MAP_PRIVATE | MAP_ANONYMOUS, -1, 0);
        base_ = p == MAP_FAILED ? nullptr : static_cast<uint8_t*>(p);
        const bool ok = base_ != nullptr && mprotect(base_ + page, body, PROT_READ | PROT_WRITE) == 0;
#endif
        if (!ok) {
            std::printf("\nguard_pages: cannot allocate %zu bytes between guard pages\n", bytes);
            std::exit(1);
        }
        data_ = base_ + page + (at_end ? body - bytes : 0);
    }
    ~Buffer() {
#if defined(_WIN32)
        VirtualFree(base_, 0, MEM_RELEASE);
#else
        munmap(base_, total_);
#endif
    }
    Buffer(const Buffer&) = delete;
    Buffer& operator=(const Buffer&) = delete;

    uint8_t* data() const { return data_; }
    /// The buffer as floats: aligned for them when its size is a multiple of four.
    float* floats() const { return reinterpret_cast<float*>(data_); }
    size_t size() const { return bytes_; }

private:
    static size_t page_bytes() {
#if defined(_WIN32)
        SYSTEM_INFO si;
        GetSystemInfo(&si);
        return (size_t) si.dwPageSize;
#else
        return (size_t) sysconf(_SC_PAGESIZE);
#endif
    }

    size_t bytes_ = 0, total_ = 0;
    uint8_t* base_ = nullptr;
    uint8_t* data_ = nullptr;
};

}  // namespace guard_pages
