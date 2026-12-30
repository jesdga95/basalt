// src/models/mistral5/prompt_file_ring.hpp - a prompt pass's experts that only the pack file holds, read ahead of the copies in through a
// ring of host banks. No CUDA here: prompt_files.cpp page-locks the banks, queues the copies and tells when a bank's are over.
#pragma once

#include "basalt/core/file_reads.hpp"

#include <array>
#include <cstddef>
#include <cstdint>
#include <memory>
#include <string>
#include <vector>

namespace basalt::models::mistral5 {

/// The experts of a pass go through it in the order the layers take them, in batches of one layer each; batch i reads into bank
/// i % banks. So a layer's reads start while the layers before it are computed, as far ahead as the banks go.
class PromptFileRing {
public:
    static constexpr int kBatch = 8;   ///< the most experts of a bank
    static constexpr int kBanks = 4;   ///< the most banks
    static constexpr uint64_t kAlign = platform::DirectFile::alignment();

    struct Expert {
        uint64_t at = 0, bytes = 0;    ///< its place in the file
        int k = 0;                     ///< its slot in the layer's staging
    };
    /// An expert that landed in a bank.
    struct Landed {
        const uint8_t* from = nullptr;
        uint64_t bytes = 0;
        int k = 0;
    };
    /// The copies out of the banks. No bank is read into before the copies queued from it are over.
    class Copies {
    public:
        virtual ~Copies() = default;
        /// Whether the bank's last copies are over (none queued: they are), without waiting.
        virtual bool over(int bank) = 0;
        virtual bool wait(int bank, std::string& err) = 0;
        virtual bool queue(int bank, const std::vector<Landed>& experts, std::string& err) = 0;
    };

    PromptFileRing() = default;
    ~PromptFileRing() { close(); }
    PromptFileRing(const PromptFileRing&) = delete;
    PromptFileRing& operator=(const PromptFileRing&) = delete;

    /// The host bytes of `banks` banks for experts of up to `largest` bytes.
    static uint64_t bytes(uint64_t largest, int banks) { return stride(largest) * kBatch * (uint64_t) banks; }
    /// The banks that `room` bytes hold, up to kBanks.
    static int banks_in(uint64_t room, uint64_t largest);

    /// `path` is the pack, `fd` a descriptor of it, `end` where its experts end. `host` holds bytes(largest, banks) on a kAlign
    /// boundary and stays the caller's: it may go once the ring is closed.
    bool open(const std::string& path, int fd, uint64_t end, uint8_t* host, int banks, uint64_t largest, std::string& err);
    bool open(const std::string& path, int fd, const std::vector<std::string>& spill_paths, uint64_t section_offset,
              uint64_t section_bytes, const uint8_t* section_sha256, uint8_t* host, int banks, uint64_t largest,
              std::string& err);
    bool is_open() const { return reads_ != nullptr; }
    /// Whether an open ring's reads go around the file cache.
    bool unbuffered() const { return reads_->unbuffered(); }
    /// Waits for the reads that are out.
    void close();

    /// Starts a pass with nothing to read. What a pass before it read ahead and did not take is dropped.
    void begin_pass();
    /// One more expert of the pass, the layers in order.
    void add(int layer, const Expert& x);
    /// Starts reads into the banks that are free, without waiting.
    void read_ahead(Copies& copies);
    /// Queues the copies of all the layer's experts, each bank's as soon as it landed, and reads on into the banks that come free.
    /// False when an expert could not be read or copied; begin_pass() or close() then clears what is still out.
    bool take(int layer, Copies& copies, std::string& err);

private:
    struct Batch {
        int layer = 0, n = 0;
        std::array<Expert, kBatch> experts{};
    };
    /// The largest expert in whole pages, and one more for a start inside a page.
    static uint64_t stride(uint64_t largest) { return ((largest + kAlign - 1) / kAlign + 1) * kAlign; }
    int bank_of(size_t batch) const { return (int) (batch % (size_t) banks_); }
    size_t place(size_t batch, int i) const { return (size_t) bank_of(batch) * kBatch + (size_t) i; }
    uint8_t* slot(size_t batch, int i) const { return host_ + place(batch, i) * stride_; }
    bool fill(Copies& copies, bool wait, std::string& err);

    std::unique_ptr<core::FileReads> reads_;
    std::unique_ptr<core::FileReads::ReadState[]> states_;   // [banks][kBatch]
    std::vector<core::FileReads::Blob> blobs_;
    std::vector<Landed> landed_;
    uint8_t* host_ = nullptr;
    int banks_ = 0;
    uint64_t stride_ = 0, end_ = 0;
    std::vector<Batch> batches_;                             // the pass
    size_t taken_ = 0, issued_ = 0;                          // its batches whose copies are queued, and those read or being read
    size_t group_ = 0;                                       // the first batch of the reads that are out
};

}  // namespace basalt::models::mistral5
