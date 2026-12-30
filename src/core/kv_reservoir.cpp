// src/core/kv_reservoir.cpp - the driver as a reservoir's page source (kv_reservoir.hpp).
#include "basalt/core/kv_reservoir.hpp"
#include "basalt/core/vmm.hpp"

namespace basalt::core {

PageSource vmm_page_source() {
    PageSource s;
    s.create = [](uint64_t bytes, bool* oom) { return vmm::create(bytes, oom); };
    s.release = [](unsigned long long h) { vmm::release(h); };
    return s;
}

bool KvReservoir::open(uint64_t granule, PageSource src) {
    const std::lock_guard<std::mutex> lk(mu_);
    if (gran_ > 0 || granule == 0) return false;
    src_ = std::move(src);
    gran_ = granule;
    open_.store(true, std::memory_order_release);
    return true;
}

bool KvReservoir::hold(uint64_t bytes, uint64_t granule, PageSource src, std::string& err) {
    const std::lock_guard<std::mutex> lk(mu_);
    if (floor_ > 0 || granule == 0 || bytes == 0 || (gran_ > 0 && gran_ != granule)) {
        err = "the KV floor is already held or empty";
        return false;
    }
    const bool opened = gran_ > 0;
    if (!opened) {
        src_ = std::move(src);
        gran_ = granule;
    }
    const uint64_t pages = (bytes + granule - 1) / granule, lack = pages > owned_ ? pages - owned_ : 0;
    const size_t had = free_.size();
    free_.reserve(had + (size_t) lack);
    for (uint64_t i = 0; i < lack; ++i) {
        const unsigned long long h = src_.create(granule, nullptr);
        if (h == 0) {
            err = "the card gave " + std::to_string(((owned_ + i) * granule) >> 20) + " of the " + std::to_string((pages * granule) >> 20) +
                  " MiB of the KV floor";
            while (free_.size() > had) {
                src_.release(free_.back());
                free_.pop_back();
            }
            if (!opened) gran_ = 0;
            return false;
        }
        free_.push_back(h);
    }
    owned_ += lack;
    floor_ = pages;
    open_.store(true, std::memory_order_release);
    return true;
}

unsigned long long KvReservoir::take(bool* out_of_memory) {
    const std::lock_guard<std::mutex> lk(mu_);
    if (out_of_memory) *out_of_memory = false;
    if (!free_.empty()) {
        const unsigned long long h = free_.back();   // the latest given first: warm in the TLB
        free_.pop_back();
        return h;
    }
    const unsigned long long h = src_.create(gran_, out_of_memory);
    if (h == 0) return 0;
    ++owned_;
    return h;
}

void KvReservoir::give(unsigned long long h) {
    if (h == 0) return;
    const std::lock_guard<std::mutex> lk(mu_);
    if (owned_ <= floor_) {
        free_.push_back(h);
        return;
    }
    src_.release(h);
    --owned_;
}

uint64_t KvReservoir::free_pages() const {
    const std::lock_guard<std::mutex> lk(mu_);
    return free_.size();
}

uint64_t KvReservoir::owned_pages() const {
    const std::lock_guard<std::mutex> lk(mu_);
    return owned_;
}

void KvReservoir::drop() {
    for (const unsigned long long p : free_) src_.release(p);
    free_.clear();
}

}  // namespace basalt::core
