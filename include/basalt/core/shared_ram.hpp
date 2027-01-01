// include/basalt/core/shared_ram.hpp - lifecycle wrapper over platform::SharedMemoryRegion for read-only model data
// shared across --gpu-mode pool replicas (n-gram table, RAM expert cache complement).
#pragma once

#include <cstdint>
#include <functional>
#include <memory>
#include <string>

namespace basalt::platform {
class SharedMemoryRegion;
}

namespace basalt::core {

/// Mixes the canonical form of `path` (the path as given when canonicalization fails) into the moving
/// fingerprint hash `h`: the path binding shared by the region fingerprint helpers below.
uint64_t mix_canonical_path(uint64_t h, const std::string& path);

class SharedRamRegion {
public:
    SharedRamRegion();
    ~SharedRamRegion();
    SharedRamRegion(const SharedRamRegion&) = delete;
    SharedRamRegion& operator=(const SharedRamRegion&) = delete;

    /// Returns BASALT_RAM_TABLE_SHARE when set and non-empty, else empty.
    static std::string env_group();

    /// Deterministic key for a shared region from a group name, short tag, and caller-provided fingerprint.
    static std::string make_key(const std::string& group, const std::string& tag, uint64_t fingerprint);

    /// Opens (owner) or attaches to the shared region `key` of `capacity` bytes (payload aligned for OS/THP).
    /// On success:
    /// - If `is_owner()` is true: caller must populate `data()` and call `mark_ready()` once populated.
    /// - An attacher waits for populated bytes unless defer_attach is set. In that case the caller
    ///   must successfully await_ready before reading any data.
    /// `admit`, when given, decides admission by role (`owner=true` creating the region, false attaching):
    /// evaluated before a new owner publishes anything attachable and before an attacher waits, so a refused
    /// owner fails the open (attachers see the failed state and fall back) instead of publishing then
    /// backing out, and an attacher is charged only its own incremental cost, not the creator's payload.
    bool open(const std::string& key, uint64_t capacity, const char* label, bool defer_attach = false,
              const std::function<bool(bool owner, uint64_t capacity)>& admit = nullptr);
    bool await_ready(const char* label);

    /// Signals waiting attachers that the owner has finished populating `data()`.
    void mark_ready();

    void close();

    bool valid() const { return data_ != nullptr; }
    bool is_owner() const { return is_owner_; }
    uint8_t* data() const { return data_; }
    uint64_t capacity() const { return capacity_; }

private:
    std::unique_ptr<platform::SharedMemoryRegion> region_;
    uint8_t* data_ = nullptr;
    uint64_t capacity_ = 0;
    bool is_owner_ = false;
    bool ready_marked_ = false;
};

}  // namespace basalt::core
