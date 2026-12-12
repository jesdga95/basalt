// include/basalt/core/kv_reservoir.hpp - a fixed, preallocated store of device memory for the KV caches (--kv-pool-tokens).
//
// The elastic KV maps new physical memory from the driver as a conversation grows and gives it back when it ends, and
// takes the expert cache's tail when the card is short: its ceiling moves with whatever else is on the GPU. A
// reservoir makes that memory fixed, the way vLLM's KV cache is:
//
//   startup:  create(granules) ── cuMemCreate × N ──► free list of physical handles (VRAM held from here on)
//   grow:     KvArena::map  ── take(k)  ──► cuMemMap each handle under the arena's address range
//   shrink:   KvArena::unmap ── cuMemUnmap ──► give(handles) back to the free list (the VRAM stays this process's)
//
// Every handle is one allocation granule, so any extent (a whole number of granules) can be backed from any free
// handles: the store is shared by every session on the card, first come first served. Nothing is created or released
// after `create`, so the process's VRAM does not change while serving. One reservoir per device; `active(dev)` is the
// lookup the KV arenas use (null when the flag is off, which leaves the elastic KV exactly as it was).
#pragma once

#include <cstdint>
#include <mutex>
#include <string>
#include <vector>

namespace basalt::core {

class KvReservoir {
public:
    KvReservoir() = default;
    ~KvReservoir();
    KvReservoir(const KvReservoir&) = delete;
    KvReservoir& operator=(const KvReservoir&) = delete;

    /// Creates `granules` physical allocations of the current device's granularity on that device. False with `err`
    /// (and nothing held) when the driver has no virtual memory management or the card cannot give them all.
    bool create(int64_t granules, std::string& err);
    /// Takes `n` handles off the free list into `out` (appended). False, with nothing taken, when fewer are free.
    bool take(int64_t n, std::vector<unsigned long long>& out);
    /// Puts `handles` back on the free list (they must have come from `take` and be mapped nowhere now).
    void give(const std::vector<unsigned long long>& handles);

    uint64_t granule() const { return gran_; }
    int64_t total_granules() const { return total_; }
    int64_t free_granules() const;
    uint64_t total_bytes() const { return (uint64_t) total_ * gran_; }
    uint64_t free_bytes() const { return (uint64_t) free_granules() * gran_; }
    uint64_t taken_bytes() const { return total_bytes() - free_bytes(); }

    /// The reservoir registered for device `dev`, or null (the flag is off, or no reservoir on that card).
    static KvReservoir* active(int dev);
    /// Registers `r` as device `dev`'s reservoir (null unregisters). The caller keeps ownership; it outlives every arena.
    static void set_active(int dev, KvReservoir* r);

private:
    void release_all();
    mutable std::mutex mu_;   // a prompt read on a worker thread maps beside the serving thread
    std::vector<unsigned long long> free_;   // handles mapped nowhere
    std::vector<unsigned long long> all_;    // every handle `create` made, released by the destructor
    uint64_t gran_ = 0;
    int64_t total_ = 0;
};

}  // namespace basalt::core
