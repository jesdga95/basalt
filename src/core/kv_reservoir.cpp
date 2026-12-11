// src/core/kv_reservoir.cpp - the fixed KV store. Read the header first.
#include "basalt/core/kv_reservoir.hpp"
#include "basalt/core/vmm.hpp"

#include <array>

namespace basalt::core {

namespace {
// one slot per device: a server holds at most a handful of cards, and the lookup is on every KV map
constexpr int kMaxDevices = 16;
std::array<KvReservoir*, kMaxDevices>& registry() {
    static std::array<KvReservoir*, kMaxDevices> r{};
    return r;
}
}  // namespace

KvReservoir::~KvReservoir() { release_all(); }

bool KvReservoir::create(int64_t granules, std::string& err) {
    release_all();
    if (granules <= 0) {
        err = "fixed KV pool: nothing to reserve";
        return false;
    }
    if (!vmm::supported() || (gran_ = vmm::granularity()) == 0) {
        err = "fixed KV pool: this driver or card has no virtual memory management (--kv-pool-tokens needs it)";
        return false;
    }
    all_.reserve((size_t) granules);
    for (int64_t i = 0; i < granules; ++i) {
        const unsigned long long h = vmm::create(gran_);
        if (h == 0) {
            err = "fixed KV pool: the card gave " + std::to_string((uint64_t) i * gran_ >> 20) + " of the " +
                  std::to_string((uint64_t) granules * gran_ >> 20) + " MiB asked for; a smaller --kv-pool-tokens fits";
            release_all();
            return false;
        }
        all_.push_back(h);
    }
    free_ = all_;
    total_ = granules;
    return true;
}

bool KvReservoir::take(int64_t n, std::vector<unsigned long long>& out) {
    if (n <= 0) return true;
    const std::lock_guard<std::mutex> lk(mu_);
    if ((int64_t) free_.size() < n) return false;
    // from the back: the most recently given handles are reused first (their pages are warm in the TLB)
    out.insert(out.end(), free_.end() - n, free_.end());
    free_.resize(free_.size() - (size_t) n);
    return true;
}

void KvReservoir::give(const std::vector<unsigned long long>& handles) {
    if (handles.empty()) return;
    const std::lock_guard<std::mutex> lk(mu_);
    free_.insert(free_.end(), handles.begin(), handles.end());
}

int64_t KvReservoir::free_granules() const {
    const std::lock_guard<std::mutex> lk(mu_);
    return (int64_t) free_.size();
}

void KvReservoir::release_all() {
    // the arenas have unmapped every handle by now (they close before the reservoir goes); release each one
    for (const unsigned long long h : all_) vmm::release(h);
    all_.clear();
    free_.clear();
    total_ = 0;
}

KvReservoir* KvReservoir::active(int dev) {
    return dev >= 0 && dev < kMaxDevices ? registry()[(size_t) dev] : nullptr;
}

void KvReservoir::set_active(int dev, KvReservoir* r) {
    if (dev >= 0 && dev < kMaxDevices) registry()[(size_t) dev] = r;
}

}  // namespace basalt::core
