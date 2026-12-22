// include/basalt/core/shared_ram.hpp - lifecycle wrapper over platform::SharedMemoryRegion for read-only model data
// shared across --gpu-mode pool replicas (n-gram table, RAM expert cache complement).
#pragma once

#include <cstdint>
#include <memory>
#include <string>

namespace basalt::platform {
class SharedMemoryRegion;
}

namespace basalt::core {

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
    /// - If `is_owner()` is false: `open()` has already waited for the owner's `mark_ready()`, so `data()` holds the
    ///   populated bytes immediately.
    /// Returns false if shared backing is unavailable, capacity mismatches, or the owner failed before becoming ready.
    bool open(const std::string& key, uint64_t capacity, const char* label);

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
