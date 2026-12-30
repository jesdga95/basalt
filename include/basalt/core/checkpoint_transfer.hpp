// include/basalt/core/checkpoint_transfer.hpp - a conversation checkpoint's running state between the device and the host.
//
// Every model's checkpoint is the same job: a set of device regions copied into host bytes when it is taken and back
// when a request resumes from it.  The host bytes come from the pooled, page-locked blocks of CheckpointBytes
// (conversation_cache.hpp), so the copies run at link speed and need no staging by the driver.  copy_out and copy_in
// issue one async copy per region of a model's state (a ring and a compressor per layer) and synchronize once; a
// deferred save gathers the regions into one device buffer and copies each segment to the host from there.
//
//   copy_out / copy_in   the state lands (or is back) when the call returns;
//   CheckpointDeferral   the state is snapshotted on the device at once, in the order of the stream's own work, and
//                        reaches the host while the caller goes on; its bytes are valid after finish().
#pragma once

#include "basalt/core/checkpoint_regions.hpp"
#include "basalt/core/conversation_cache.hpp"

#include <cuda_runtime.h>

#include <algorithm>
#include <limits>
#include <string>
#include <vector>

namespace basalt::core {

/// Page-locks pooled checkpoint blocks: pass it to `CheckpointBytes::allocator_type::reserve`.  A lock is refused (the
/// block stays ordinary memory) on hosts with bounded host-memory registration or when the driver's registration
/// allowance cannot take it.
extern const HostPin kCheckpointPin;

/// Whether the host range is page-locked.
bool host_range_pinned(const void* p);
/// Before a device writes all of [host, host + bytes): with an integrated GPU, ordinary memory gets its pages now.  Such a
/// GPU writes it through this process's page tables and takes a fault for every page that is not there yet.  Nothing is
/// done for memory the driver knows (page-locked, on the device) or without an integrated GPU.
void map_copy_target(void* host, size_t bytes);

/// The regions of every segment into its host bytes; returns when they have landed.  The regions are read as they are
/// now: the caller has the stream idle of writes to them.
bool checkpoint_copy_out(const std::vector<SaveSegment>& segments, cudaStream_t stream, std::string& error);
/// The host bytes of every segment into its regions, queued on `stream` (the work after it sees them); returns once
/// the host bytes have been read, so they may be freed.
bool checkpoint_copy_in(const std::vector<RestoreSegment>& segments, cudaStream_t stream, std::string& error);

/// A running state's regions (both cards' for a split model) into the bytes after its head at `host`, or back from them, each
/// card's on its own stream: copy_out and copy_in for both.
bool running_copy_out(const RunningState& rs, uint8_t* host, std::string& error);
bool running_copy_in(const RunningState& rs, const uint8_t* host, std::string& error);

/// Saves a checkpoint off the caller's critical path.  save() copies the regions into a spare device buffer at device
/// speed, ordered after the stream's earlier work and before its later work, so decode may change the live state at
/// once; the spare then moves to the host on a side stream while the caller carries on.  Nothing may read, move-from or
/// free the segments' host bytes before finish() has returned true.  One save is in flight at a time: save() finishes the
/// previous one.  Host bytes that are not page-locked go through a single pinned bounce buffer and are copied on by
/// finish(); a save with more of them than the bounce buffer holds is made at once.
class CheckpointDeferral {
public:
    static constexpr size_t kBounceBytes = size_t(1) << 20;
    static constexpr size_t kMaxBounceBytes = size_t(128) << 20;
    static constexpr size_t bounce_bytes_for(size_t checkpoint_bytes, bool pool_locked) {
        if (pool_locked) return kBounceBytes;
        const size_t capped = checkpoint_bytes < kMaxBounceBytes ? checkpoint_bytes : kMaxBounceBytes;
        return capped > kBounceBytes ? capped : kBounceBytes;
    }
    /// Aggregate bounce bytes across every card's deferral buffer for a single-card or split checkpoint.
    static size_t aggregate_bounce_bytes(const std::vector<size_t>& card_bytes, bool pool_locked) {
        size_t total = 0;
        for (const size_t n : card_bytes) {
            if (n == 0) continue;
            const size_t b = bounce_bytes_for(n, pool_locked);
            total = b > std::numeric_limits<size_t>::max() - total ? std::numeric_limits<size_t>::max() : total + b;
        }
        return total;
    }
    /// Plans per-card bounce caps so every active card keeps at least `kBounceBytes` and the aggregate stays within
    /// `budget` (unlimited when `budget == std::numeric_limits<size_t>::max()`).
    static std::vector<size_t> plan_bounce_caps(const std::vector<size_t>& card_bytes, bool pool_locked, size_t budget) {
        std::vector<size_t> caps(card_bytes.size(), 0);
        size_t floor_total = 0;
        for (size_t i = 0; i < card_bytes.size(); ++i) {
            if (card_bytes[i] == 0) continue;
            caps[i] = kBounceBytes;
            floor_total = kBounceBytes > std::numeric_limits<size_t>::max() - floor_total
                              ? std::numeric_limits<size_t>::max()
                              : floor_total + kBounceBytes;
        }
        if (pool_locked || budget <= floor_total) return caps;
        size_t extra_room = budget - floor_total;
        for (size_t i = 0; i < card_bytes.size() && extra_room > 0; ++i) {
            if (card_bytes[i] == 0) continue;
            const size_t want = bounce_bytes_for(card_bytes[i], false);
            const size_t extra = want > kBounceBytes ? std::min(want - kBounceBytes, extra_room) : 0;
            caps[i] += extra;
            extra_room -= extra;
        }
        return caps;
    }
    CheckpointDeferral() = default;
    ~CheckpointDeferral();
    CheckpointDeferral(const CheckpointDeferral&) = delete;
    CheckpointDeferral& operator=(const CheckpointDeferral&) = delete;
    /// Allocates the spare buffer on the current device (a larger one replaces it); without one save() copies out at
    /// once.  Regions saved afterwards must lie on this device.  `max_bounce` caps the pinned bounce buffer when pooled
    /// blocks are pageable (clamped to at least `kBounceBytes`).
    bool reserve(size_t bytes, std::string& error, size_t max_bounce = kMaxBounceBytes);
    size_t capacity() const { return cap_; }
    size_t bounce_capacity() const { return bounce_cap_; }
    /// `key` names the save in flight (pending()): the address of the checkpoint's bytes.
    bool save(const std::vector<SaveSegment>& segments, cudaStream_t stream, const void* key, std::string& error);
    /// The running state's bytes back into its regions through the spare (the save in flight lands first); without a
    /// spare that holds them, a copy per region. Returns once the host bytes are free.
    bool restore(const std::vector<RestoreSegment>& segments, cudaStream_t stream, std::string& error);
    /// The key of the save still in flight (null: none).
    const void* pending() const { return dst_; }
    /// Waits for the host copy; false if it failed (the saved bytes are then unusable).
    bool finish(std::string& error);

private:
    struct Bounced {
        uint8_t* host;
        const uint8_t* bounce;
        size_t bytes;
    };
    void release();
    uint8_t* spare_ = nullptr;
    uint8_t* bounce_ = nullptr;
    size_t cap_ = 0;
    size_t bounce_cap_ = 0;
    int device_ = -1;
    cudaStream_t stream_ = nullptr;
    cudaEvent_t snapshot_ = nullptr, landed_ = nullptr;
    std::vector<Bounced> tail_;
    const void* dst_ = nullptr;
};

}  // namespace basalt::core
