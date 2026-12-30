// src/models/mistral5/prompt_file_ring.cpp - the reads of a prompt pass's file-only experts, ahead of their copies in.
#include "models/mistral5/prompt_file_ring.hpp"

#include <algorithm>
#include <atomic>
#include <utility>

namespace basalt::models::mistral5 {

int PromptFileRing::banks_in(uint64_t room, uint64_t largest) {
    return (int) std::min<uint64_t>(room / bytes(largest, 1), (uint64_t) kBanks);
}

bool PromptFileRing::open(const std::string& path, int fd, uint64_t end, uint8_t* host, int banks, uint64_t largest, std::string& err) {
    return open(path, fd, {}, 0, end, nullptr, host, banks, largest, err);
}

bool PromptFileRing::open(const std::string& path, int fd, const std::vector<std::string>& spill_paths, uint64_t section_offset,
                          uint64_t section_bytes, const uint8_t* section_sha256, uint8_t* host, int banks, uint64_t largest,
                          std::string& err) {
    close();
    if (!host || banks < 1 || reinterpret_cast<uintptr_t>(host) % kAlign != 0) {
        err = "no aligned banks for the file reads";
        return false;
    }
    auto reads = std::make_unique<core::FileReads>();
    if (!reads->open(path, fd, spill_paths, section_offset, section_bytes, section_sha256, err,
                     platform::FileCache::BypassOnLinux))
        return false;
    states_ = std::make_unique<core::FileReads::ReadState[]>((size_t) banks * kBatch);
    host_ = host, banks_ = banks, stride_ = stride(largest), end_ = section_offset + section_bytes;
    reads_ = std::move(reads);
    return true;
}

void PromptFileRing::close() {
    begin_pass();
    reads_.reset();
    states_.reset();
    host_ = nullptr, banks_ = 0;
}

void PromptFileRing::begin_pass() {
    if (reads_) {
        std::string dropped;   // a failure of a read nobody takes is nobody's
        (void) reads_->wait(dropped);
    }
    batches_.clear();
    taken_ = issued_ = group_ = 0;
}

void PromptFileRing::add(int layer, const Expert& x) {
    if (batches_.empty() || batches_.back().layer != layer || batches_.back().n == kBatch) {
        batches_.emplace_back();
        batches_.back().layer = layer;
    }
    Batch& b = batches_.back();
    b.experts[(size_t) b.n++] = x;
}

void PromptFileRing::read_ahead(Copies& copies) {
    std::string none;   // only a wait can fail
    (void) fill(copies, /*wait=*/false, none);
}

// Reads the next batches into the banks that are free. `wait`: the next batch to take must be on its way after it, so when it is not yet,
// its bank is waited for.
bool PromptFileRing::fill(Copies& copies, bool wait, std::string& err) {
    if (reads_->busy()) {
        // The reader takes one list at a time. When every batch out was taken, all of them have landed.
        for (size_t s = group_; s < issued_; ++s)
            for (int i = 0; i < batches_[s].n; ++i)
                if (states_[place(s, i)].load(std::memory_order_acquire) == core::FileReads::State::Pending) return true;
        std::string later;   // take() tells it, for the layer whose expert it is
        (void) reads_->wait(later);
    }
    group_ = issued_;
    blobs_.clear();
    while (issued_ < batches_.size() && issued_ - taken_ < (size_t) banks_) {
        const int bank = bank_of(issued_);
        if (!copies.over(bank)) {
            if (!wait || issued_ > taken_) break;
            if (!copies.wait(bank, err)) return false;
        }
        const Batch& b = batches_[issued_];
        for (int i = 0; i < b.n; ++i) {
            // The whole pages around an expert, as far as the experts go: they land in the bank with no copy on the way.
            const Expert& x = b.experts[(size_t) i];
            const uint64_t from = x.at / kAlign * kAlign, last = x.at + x.bytes;
            const uint64_t to = std::max(last, std::min((last + kAlign - 1) / kAlign * kAlign, end_));
            blobs_.push_back({from, to - from, slot(issued_, i), &states_[place(issued_, i)]});
        }
        ++issued_;
    }
    if (!blobs_.empty()) reads_->start(blobs_);
    return true;
}

bool PromptFileRing::take(int layer, Copies& copies, std::string& err) {
    if (taken_ < batches_.size() && batches_[taken_].layer < layer) {
        err = "layer " + std::to_string(batches_[taken_].layer) + "'s experts from the pack file were left out";
        return false;
    }
    while (taken_ < batches_.size() && batches_[taken_].layer == layer) {
        if (!fill(copies, /*wait=*/true, err)) return false;
        const Batch& b = batches_[taken_];
        landed_.clear();
        for (int i = 0; i < b.n; ++i) {
            if (std::string why; !reads_->wait_one(states_[place(taken_, i)], why)) {
                err = "layer " + std::to_string(layer) + ": " + why;
                return false;
            }
            const Expert& x = b.experts[(size_t) i];
            landed_.push_back({slot(taken_, i) + x.at % kAlign, x.bytes, x.k});
        }
        if (!copies.queue(bank_of(taken_), landed_, err)) return false;
        ++taken_;
    }
    read_ahead(copies);
    return true;
}

}  // namespace basalt::models::mistral5
