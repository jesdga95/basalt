// include/basalt/core/card_window.hpp - a region of the card's memory for CUDA, and a window through which drives write into it.
//
// Vulkan allocates both, from the memory that is the card's own and, for the window, visible to the host (resizable BAR).
// Linux: the window is the region. Windows puts memory that is both mapped and shared with CUDA into RAM without a word, so
// there the window is a smaller buffer of its own, and the card copies from it into the region.
#pragma once

#include <cstdint>
#include <string>

struct CUstream_st;

namespace basalt::core {

class CardWindow {
public:
    CardWindow() = default;
    ~CardWindow();
    CardWindow(const CardWindow&) = delete;
    CardWindow& operator=(const CardWindow&) = delete;

    /// A region of `bytes` on the current CUDA device. `window`: the most the window takes where it is separate.
    bool open(uint64_t bytes, uint64_t window, std::string& err);
    /// The region, for CUDA.
    uint8_t* device() const { return device_; }
    /// The window, `mapped()` bytes. Uncached: a read waits for the card, writes are combined.
    volatile uint8_t* host() const { return host_; }
    uint64_t mapped() const { return mapped_; }

    struct Part {
        uint64_t from, to, bytes;   ///< window byte, region byte
    };
    /// Where the window is separate: starts a copy of parts from the window into the region, on the card's copy engine. At most
    /// kCopies at a time, of kParts each, from one thread. Returns its number, or 0 when it could not start.
    static constexpr int kCopies = 64, kParts = 64;
    uint64_t copy(const Part* parts, int n);
    /// The copies up to this number are done. UINT64_MAX: the card no longer answers.
    uint64_t copied() const;
    /// CUDA work launched on `stream` from now on starts behind copy `number`; the host does not wait.
    bool order(CUstream_st* stream, uint64_t number) const;

private:
    struct Impl;
    Impl* impl_ = nullptr;
    uint8_t* device_ = nullptr;
    volatile uint8_t* host_ = nullptr;
    uint64_t mapped_ = 0;
};

}  // namespace basalt::core
