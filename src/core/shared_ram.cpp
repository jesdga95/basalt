// src/core/shared_ram.cpp - see include/basalt/core/shared_ram.hpp.
#include "basalt/core/shared_ram.hpp"

#include "basalt/core/pinned.hpp"
#include "basalt/log.hpp"
#include "basalt/platform/clock.hpp"
#include "basalt/platform/shared_memory.hpp"

#include <atomic>
#include <cstdio>
#include <cstdlib>
#include <filesystem>
#include <thread>

namespace basalt::core {
namespace {

constexpr uint64_t kMagic = 0x4253534852414D31ull;  // "BSSHRAM1"
constexpr uint32_t kVersion = 1;
constexpr uint32_t kStateLoading = 1;
constexpr uint32_t kStateReady = 2;
constexpr uint32_t kStateFailed = 3;

struct Header {
    uint64_t magic;
    std::atomic<uint32_t> state;
    uint32_t version;
    uint64_t owner_pid;
    uint64_t capacity;
};

static_assert(sizeof(Header) <= 4096);

double seconds_since(std::chrono::steady_clock::time_point t0) {
    return std::chrono::duration<double>(std::chrono::steady_clock::now() - t0).count();
}

bool wait_for_ready(Header* hdr, const char* label) {
    const auto t0 = std::chrono::steady_clock::now();
    int checks = 0;
    while (true) {
        const uint32_t s = hdr->state.load(std::memory_order_acquire);
        if (s == kStateReady) return true;
        if (s == kStateFailed) return false;
        if (++checks % 10 == 0) {
            if (!platform::SharedMemoryRegion::pid_alive(hdr->owner_pid)) {
                basalt::log::warn("basalt", "%s shared RAM owner (pid %llu) exited before load completed",
                                  label, (unsigned long long) hdr->owner_pid);
                return false;
            }
            if (seconds_since(t0) > 600.0) {
                basalt::log::warn("basalt", "%s timed out waiting for shared RAM owner", label);
                return false;
            }
        }
        std::this_thread::sleep_for(std::chrono::milliseconds(20));
    }
}

}  // namespace

uint64_t mix_canonical_path(uint64_t h, const std::string& path) {
    std::error_code ec;
    const auto canon = std::filesystem::weakly_canonical(path, ec);
    const std::string p = ec ? path : canon.string();
    return fnv1a64(reinterpret_cast<const uint8_t*>(p.data()), (uint64_t) p.size(), h);
}

SharedRamRegion::SharedRamRegion() = default;
SharedRamRegion::~SharedRamRegion() { close(); }

std::string SharedRamRegion::env_group() {
    const char* v = std::getenv("BASALT_RAM_TABLE_SHARE");
    return (v && *v) ? std::string(v) : std::string();
}

std::string SharedRamRegion::make_key(const std::string& group, const std::string& tag, uint64_t fingerprint) {
    uint64_t h = 14695981039346656037ull;
    const uint8_t sep = 0xff;
    h = fnv1a64(reinterpret_cast<const uint8_t*>(group.data()), (uint64_t) group.size(), h);
    h = fnv1a64(&sep, 1, h);
    h = fnv1a64(reinterpret_cast<const uint8_t*>(tag.data()), (uint64_t) tag.size(), h);
    h = fnv1a64(&sep, 1, h);
    h = fnv1a64(reinterpret_cast<const uint8_t*>(&fingerprint), sizeof(fingerprint), h);
    char buf[48];
    std::snprintf(buf, sizeof(buf), "basalt_%s_%016llx", tag.c_str(), (unsigned long long) h);
    return buf;
}

bool SharedRamRegion::open(const std::string& key, uint64_t capacity, const char* label, bool defer_attach,
                           const std::function<bool(bool owner, uint64_t capacity)>& admit) {
    close();
    if (key.empty() || capacity == 0) return false;

    const uint64_t hdr_align = platform::SharedMemoryRegion::header_alignment();
    if (capacity > ~uint64_t{0} - hdr_align) return false;
    const uint64_t total = hdr_align + capacity;

    auto reg = platform::SharedMemoryRegion::open_or_attach(key, total);
    if (!reg || reg->base() == nullptr) return false;

    auto* hdr = static_cast<Header*>(reg->base());
    if (reg->is_owner()) {
        // Admission before anything attachable is published: a refused owner marks the fresh region failed
        // and closes it without ever writing the magic/loading state, so attachers racing this creation see
        // a failed open and fall back privately instead of committing to a region that will never publish.
        if (admit && !admit(true, capacity)) {
            hdr->state.store(kStateFailed, std::memory_order_release);
            reg->close();
            return false;
        }
        hdr->magic = kMagic;
        hdr->version = kVersion;
        hdr->owner_pid = platform::SharedMemoryRegion::current_pid();
        hdr->capacity = capacity;
        hdr->state.store(kStateLoading, std::memory_order_release);
        region_ = std::move(reg);
        data_ = static_cast<uint8_t*>(region_->base()) + hdr_align;
        capacity_ = capacity;
        is_owner_ = true;
        ready_marked_ = false;
        return true;
    }

    // Attacher admission is charged on the attacher's own incremental cost only (its predicate decides):
    // refusing here leaves the caller's private fallback intact, before any placement commits to the region.
    if (admit && !admit(false, capacity)) {
        reg->close();
        return false;
    }
    // Wait for the owner to publish the initialized header before reading its fields.
    // The platform exposes the newly zeroed mapping before the owner initializes it.
    uint32_t state = hdr->state.load(std::memory_order_acquire);
    for (int i = 0; i < 50 && state == 0; ++i) {
        std::this_thread::sleep_for(std::chrono::milliseconds(5));
        state = hdr->state.load(std::memory_order_acquire);
    }
    const bool ok = state != 0 && hdr->magic == kMagic && hdr->version == kVersion && hdr->capacity == capacity;
    if (!ok || (!defer_attach && !wait_for_ready(hdr, label))) {
        reg->close();
        return false;
    }
    region_ = std::move(reg);
    data_ = static_cast<uint8_t*>(region_->base()) + hdr_align;
    capacity_ = capacity;
    is_owner_ = false;
    ready_marked_ = !defer_attach;
    return true;
}

bool SharedRamRegion::await_ready(const char* label) {
    if (!region_ || is_owner_) return false;
    if (!ready_marked_) ready_marked_ = wait_for_ready(static_cast<Header*>(region_->base()), label);
    return ready_marked_;
}

void SharedRamRegion::mark_ready() {
    if (!region_ || !is_owner_ || ready_marked_) return;
    auto* hdr = static_cast<Header*>(region_->base());
    hdr->state.store(kStateReady, std::memory_order_release);
    ready_marked_ = true;
}

void SharedRamRegion::close() {
    if (region_) {
        if (is_owner_ && !ready_marked_ && region_->base() != nullptr) {
            auto* hdr = static_cast<Header*>(region_->base());
            hdr->state.store(kStateFailed, std::memory_order_release);
        }
        region_->close();
        region_.reset();
    }
    data_ = nullptr;
    capacity_ = 0;
    is_owner_ = false;
    ready_marked_ = false;
}

}  // namespace basalt::core
