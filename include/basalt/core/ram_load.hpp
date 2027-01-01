// include/basalt/core/ram_load.hpp - RAM for the experts of a model's RAM tier: allocation, pinning and sizing.
//
// The bytes are read into it by the loader (loader.hpp).  Lookup of a placed blob stays with the model.
#pragma once

#include "basalt/platform/memory.hpp"

#include <algorithm>
#include <cstdlib>
#include <cstdint>
#include <functional>
#include <string>
#include <vector>

namespace basalt::platform {
struct HostMemory;
}

namespace basalt::core {

/// What a pin got.  A range the driver refuses is pinned slice by slice when it has slice bounds, below the shared-memory
/// budget; what stays unpinned is locked in the working set.
struct RamPin {
    uint64_t registered_bytes = 0;
    bool allocation_backed = false;   ///< pinned by the allocation; unpin_ram must not unregister it
    bool sliced = false;
    std::vector<uint64_t> slice_starts;
    std::vector<const uint8_t*> slice_devices;   ///< independent mapped aliases, when requested
    int slices = 0;
    uint64_t locked_bytes = 0;
    uint64_t lock_off = 0;
    std::string refused;     ///< the driver's answer to the whole range; empty when it took it
    bool capped = false;
    uint64_t cap = 0;
    std::string cap_why;
    std::string lock_note;
};

/// `register_bytes` 0 skips the driver.  `device`: receives the mapped alias, a range with none counting as refused.
RamPin pin_ram(void* base, uint64_t register_bytes, uint64_t lock_bytes, const std::vector<uint64_t>& bounds, bool mapped,
               const uint8_t** device = nullptr);
void unpin_ram(void* base, const RamPin& pin);

/// Registers `base` for `bytes` within `remaining` of the driver's pin budget: a span the budget does not cover whole is
/// registered slice by slice at `bounds`, and a span with no cut stays unregistered.
RamPin pin_ram_bounded(void* base, uint64_t bytes, uint64_t lock_bytes, const std::vector<uint64_t>& bounds,
                       bool mapped, const uint8_t** device = nullptr, uint64_t remaining = ~uint64_t(0));

/// Owns an expert RAM span. Pinning may come from host VMM, otherwise pin_ram registers it after the read.  A refused
/// host VMM mapping (vmm_capped) still leaves the driver's registration budget available for the landed copy, so the
/// span stays registrable: what the budget does not cover is registered slice by slice and the rest stays pageable.
/// Ordinary registrations must be removed before reset; allocation-backed pins live until reset.
class RamAllocation {
public:
    RamAllocation() = default;
    ~RamAllocation();
    RamAllocation(RamAllocation&& other) noexcept;
    RamAllocation& operator=(RamAllocation&& other) noexcept;
    RamAllocation(const RamAllocation&) = delete;
    RamAllocation& operator=(const RamAllocation&) = delete;
    /// `pin` permits allocation-backed pinning; ordinary memory is registered separately after the read.  `huge`: back
    /// ordinary memory with transparent huge pages (see pin_reaches_cma).  `all_devices`: map host VMM on all cards
    /// (true for shared/peer arenas, false for a card-private tier such as a per-card layer split).  `host_devices`: the
    /// cards that may read the arena (the model's cards); null with `all_devices` = every visible host-mappable card.
    /// `card_slots`: what the caller's own expert slots hold of the current card.  WDDM's limit on host VMM follows the
    /// VRAM that the rest of the model leaves, so it counts them as free.  `at`: where host VMM goes in a range the caller
    /// reserved for several spans (vmm::reserve) and releases after them.
    bool allocate(uint64_t bytes, bool pin = true, bool huge = true, bool all_devices = true,
                  const std::vector<int>* host_devices = nullptr, uint64_t card_slots = 0, uint8_t* at = nullptr);
    void reset();
    uint8_t* data() const { return data_; }
    uint64_t bytes() const { return bytes_; }
    uint64_t capacity() const { return capacity_; }
    bool allocation_pinned() const { return allocation_pinned_; }
    bool needs_registration() const { return data_ && !allocation_pinned_; }
private:
    friend struct RamAllocationFixture;
    uint8_t* data_ = nullptr;
    uint64_t bytes_ = 0, capacity_ = 0;
    bool allocation_pinned_ = false;
    bool vmm_capped_ = false;
    bool vmm_shared_ = false;
    bool vmm_placed_ = false;   ///< in the caller's range
    int vmm_device_ = -1;
};

/// WDDM keeps host VMM mapped into a card up to a multiple of the VRAM that is free there, less a headroom.
inline constexpr uint64_t kNvmlHeadroom = 512ull << 20, kNvmlPinRatio = 24,
                          kCudaHeadroom = 256ull << 20, kSlotsHeadroom = 64ull << 20;

/// The free VRAM of the cards a host VMM span is mapped into: the least of NVML's readings and of cudaMemGetInfo's.
struct MappedVram {
    int slots_device = -1;   ///< the card that holds the caller's own expert slots
    uint64_t slots = 0;      ///< and their bytes, which NVML counts as used there
    uint64_t nvml = ~uint64_t(0), cuda = ~uint64_t(0), cuda_other = ~uint64_t(0);
    uint64_t beside_slots = ~uint64_t(0);   ///< NVML's reading of the card with the slots, as it stands
    bool has_nvml = true;    ///< every card has an NVML reading

    void add(int device, uint64_t cuda_free, bool nvml_ok, uint64_t nvml_free) {
        cuda = std::min(cuda, cuda_free);
        if (slots == 0 || device != slots_device) cuda_other = std::min(cuda_other, cuda_free);
        else if (nvml_ok) beside_slots = nvml_free;
        if (nvml_ok) nvml = std::min(nvml, nvml_free + (device == slots_device ? slots : 0));
        else has_nvml = false;
    }
    /// True while every mapped card still keeps the headroom needed for later staging allocations.
    /// A card that already holds expert slots starts near the 256 MiB reserve, so it uses a lower floor, and NVML's reading:
    /// CUDA's is what WDDM leaves this process, which other programs can bring to 0 before the first span. Non-slot cards
    /// and NVML-less readings keep the full 256 MiB CUDA floor.
    bool has_headroom() const {
        // nvml stays at UINT64_MAX without readings. Keep every available reading even if another card has none.
        if (nvml <= kNvmlHeadroom) return false;
        if (!has_nvml) return cuda > kCudaHeadroom;
        return cuda_other > kCudaHeadroom && beside_slots > kSlotsHeadroom;
    }
    /// The host VMM they allow, from NVML's reading or, where a card has none, from cudaMemGetInfo's.
    uint64_t pin_limit() const {
        if (has_nvml) return nvml > kNvmlHeadroom ? (nvml - kNvmlHeadroom) * kNvmlPinRatio : 0;
        return cuda > kCudaHeadroom ? (cuda - kCudaHeadroom) * 64ull : 0;
    }
};

RamPin pin_ram(const RamAllocation& allocation, const std::vector<uint64_t>& bounds, bool mapped,
               const uint8_t** device = nullptr);
std::vector<RamPin> pin_ram_spans(const std::vector<RamAllocation>& allocations, bool mapped);

/// Keeps [base, base + bytes) of backed host memory that the CPU reads (an n-gram table: RamTable) in physical memory. Where the driver's registration is unbounded it page-locks the range, which no locked-memory limit
/// of the process caps; where registration draws on an adapter's shared-memory budget, which the expert tiers are
/// sized against, the working set holds it. Call it on a thread whose current device is the main card, before
/// anything is sized from that card's free memory: a registration takes pin_mapping_bytes on every card. False when
/// the range is not held, with the refusal in `note`.
bool hold_ram(void* base, uint64_t bytes, std::string& note);
/// Lets go of a range hold_ram holds, before it is freed.
void release_ram(void* base, uint64_t bytes);
/// Where a card reads a range hold_ram holds, `base` its start: the registration's device address, or nullptr where
/// the hold is not a registration with the driver (a card that wants the bytes then registers them itself).
const uint8_t* held_ram_device(const void* base);

/// Remaining portable-registration allowance across the visible adapters. A known exhausted budget is true/0.
bool host_pin_budget(uint64_t& limit, std::string& why);
/// What a small buffer pinned once the RAM tier is in may take: the least that budget and the limits the tier's host VMM keeps to (the
/// cards' free memory sets one) still leave; none once the driver refused it an allocation. Beside a tier in one card's host VMM the
/// reserve's cushion for delayed usage updates counts as left. False when neither is known.
bool host_pin_left(uint64_t& left);
/// The limit of a host VMM tier that is in: past `limit` by the reserve's cushion where the OS's budget (`os`) set it, never past what the
/// card's memory (`card`) allows.
inline uint64_t settled_pin_limit(uint64_t limit, uint64_t os, uint64_t card) {
    return limit == os && os < card ? os + std::min(platform::kPinCushion, card - os) : limit;
}
/// What a limit of `limit` bytes with `pinned` of them taken leaves of `budget`.
inline uint64_t pin_left(uint64_t budget, uint64_t limit, uint64_t pinned) {
    return std::min(budget, limit > pinned ? limit - pinned : 0);
}
/// DXGI non-local pin budget for host VMM allocations (`cuMemCreate(HOST)`), after the mapping reserve.
/// `all_devices` queries the shared multi-adapter allowance.
/// `devices`, when given, are the cards the mapping reaches (the model's cards), not every visible one.
bool host_vmm_pin_budget(uint64_t& limit, std::string& why, bool all_devices = false,
                         const std::vector<int>* devices = nullptr);
/// Remaining host VMM allocation budget in bytes for a single allocation with the same scope as
/// `RamAllocation::allocate()`, bounded by both the adapter's non-local pin budget and mapped VRAM headroom.
/// Returns false when host VMM is unavailable or unbounded.
bool host_vmm_available_budget(uint64_t& limit, std::string& why, bool all_devices = true,
                               const std::vector<int>* host_devices = nullptr, uint64_t card_slots = 0);
/// Extra peer headroom for shared host VMM when each peer byte replaces one byte of a RAM tier of `bytes`.
/// The peer takes whole multiples of `unit`. Zero when the reserve suffices or the budget is unknown.
uint64_t host_vmm_peer_reserve(int device, uint64_t reserve, uint64_t bytes, uint64_t unit);
/// Page-aligned cuts at whole-object boundaries; no object may span two registrations.
std::vector<uint64_t> ram_pin_slices(std::vector<uint64_t> starts, uint64_t end, uint64_t page, uint64_t target);
/// How many leading slices of `bounds` a registration budget of `cap` bytes pays for: the cuts stay contiguous from 0,
/// page aligned and inside `bytes`. A span whose request exceeds its budget registers these and keeps the rest pageable.
inline size_t ram_pin_capped_slices(const std::vector<uint64_t>& bounds, uint64_t bytes, uint64_t page, uint64_t cap) {
    uint64_t at = 0;
    size_t n = 0;
    for (size_t i = 0; i + 1 < bounds.size(); ++i) {
        const uint64_t off = bounds[i], end = bounds[i + 1];
        if (off != at || end <= off || end > bytes || !page || off % page || end % page || end > cap) break;
        at = end;
        ++n;
    }
    return n;
}
const uint8_t* ram_pin_alias(const std::vector<uint64_t>& starts, const std::vector<const uint8_t*>& devices, uint64_t off);

/// Kernel memory the GPU driver keeps beside `pinned` bytes of page-locked host memory (its per-page tracking): a plan
/// that pins counts it with them.
inline uint64_t pin_tracking_bytes(uint64_t pinned) { return pinned / 36; }

/// VRAM every card's context keeps for `pinned` bytes of registered host memory (its page tables: 8 bytes a 4 KiB page),
/// whether the context was made before the registration or after it.
inline uint64_t pin_mapping_bytes(uint64_t pinned) { return pinned / 512; }
/// VRAM mapping reserved per card for a RAM tier pin: capped by an explicit resident budget and by the compact expert set.
inline uint64_t pin_map_reserve_bytes(uint64_t ram_room, uint64_t resident_budget, uint64_t compact_total) {
    const uint64_t room = resident_budget > 0 && resident_budget < ram_room ? resident_budget : ram_room;
    return pin_mapping_bytes(room < compact_total ? room : compact_total);
}

/// Host memory an engine takes after its RAM tier has read the free RAM: the CUDA runtime's own host memory for the graphs it
/// captures, the first request's buffers, the second card's context.  The tier's plan leaves it free beside the reserve; the
/// serving RAM guard still holds the reserve alone, so the settled free RAM is above the guard and not on it.  Without it a
/// box with little RAM would start at or below its guard.
inline constexpr uint64_t kPostPlanHostBytes = 2ull << 30;

/// The reserve a RAM tier is sized against: the free RAM the user asked for (`reserve`, the guard's line) and the
/// allowance for what the engine takes after the sizing.  0 (the guard off) leaves nothing, as asked.
/// lab: LAB_POST_PLAN=MiB: that allowance, when it is known (a mixture-of-experts model on two cards took less than 0.5 GiB of it over whole runs)
inline uint64_t post_plan_bytes() {
    static const uint64_t b = [] { const char* v = std::getenv("LAB_POST_PLAN"); return v != nullptr ? (uint64_t) std::atoll(v) << 20 : kPostPlanHostBytes; }();
    return b;
}
inline uint64_t plan_reserve(uint64_t reserve) { return reserve > 0 ? reserve + post_plan_bytes() : 0; }

/// The reserve a RAM top-up is sized against.  Under the Windows driver model (`platform::kBoundHostRegistration`) a
/// top-up past the pin allowance is locked as ordinary memory and copied through CUDA staging while the start warms
/// up: leave the plan's reserve plus the guard's line again and the loading watchdog's floor (`platform::kRamHardFloor`;
/// the floor alone with the guard off).  Other platforms keep plan_reserve(): they have no such staging path.
inline uint64_t top_up_reserve(uint64_t reserve) {
    const uint64_t planned = plan_reserve(reserve);
    if constexpr (!platform::kBoundHostRegistration) return planned;
    if (reserve == 0) return platform::kRamHardFloor;
    constexpr uint64_t extra = kPostPlanHostBytes + platform::kRamHardFloor;
    return reserve > (UINT64_MAX - extra) / 2 ? UINT64_MAX : 2 * reserve + extra;
}

/// The bytes a RAM tier or copy of experts may take with `avail` bytes available: everything above `reserve`, less the
/// driver's tracking of its pages when it is `pinned`.  Every model sizes its tier with this, after it has allocated
/// (or held the RAM of) the host buffers it takes later, and with the file cache's keep (file_cache_keep) in `reserve`
/// when some experts stay in the file.
inline uint64_t ram_tier_room(uint64_t avail, uint64_t reserve, bool pinned) {
    const uint64_t above = avail > reserve ? avail - reserve : 0;
    return pinned ? above - (above + 36) / 37 : above;
}

/// Applies the full reserve to shared RAM and the capped reserve to the leaf, then deducts process-local
/// `extra` (file cache keep, planned allocations) from both.
inline uint64_t ram_tier_room(const platform::HostMemory& m, uint64_t reserve, bool pinned, uint64_t extra = 0) {
    return ram_tier_room(platform::ram_usable(m, reserve, pinned), extra, pinned);
}

/// The bytes of experts a tier or copy of experts may pack into `room_bytes` when `spare_bytes` of free places, none
/// larger than `max_spare_blob`, live beside them: `budget_bytes` when the room has that beside it, so a budget with
/// room to spare keeps every expert it was given, else the room minus the places: the places stay whole beside the
/// pack, and the coldest experts of the pack are the ones left to the file.  `budget_bytes` unchanged when the room
/// holds the places and at most one place beside them: such a room funds no places whatever the pack does, since the
/// check that follows reads the free RAM again and a little lower, and the caller reports them lost.
inline uint64_t ram_tier_pack_bytes(uint64_t budget_bytes, uint64_t room_bytes, uint64_t spare_bytes,
                                   uint64_t max_spare_blob) {
    if (spare_bytes == 0 || spare_bytes >= room_bytes) return budget_bytes;   // no places, or no room for them
    const uint64_t fits = room_bytes - spare_bytes;
    if (fits <= max_spare_blob) return budget_bytes;   // the places alone fill the room
    return budget_bytes < fits ? budget_bytes : fits;
}

/// Margin held below a known host-VMM budget when sizing a single auto-derived complement arena,
/// absorbing small concurrent driver usage fluctuations and granule rounding between planning and allocation.
inline constexpr uint64_t kPinnedArenaVmmMargin = 64ull << 20;

/// Bounds an auto-derived page-locked complement roof `room` by a known host VMM allowance `vmm_limit`
/// (0 = unknown/unbounded), reserving `margin` and rounding down to `granularity` (0 = no rounding).
/// If the tightened roof cannot cover `margin` plus one granularity unit, or cannot pack at least one
/// eligible expert (`min_expert_bytes`) beside `spare_bytes` (with largest spare `max_spare_blob`), keeps
/// `room` unchanged so the caller preserves its pageable RAM fallback instead of failing with zero experts.
inline uint64_t pinned_arena_vmm_bound(uint64_t room, uint64_t vmm_limit, uint64_t granularity,
                                       uint64_t min_expert_bytes = 0, uint64_t spare_bytes = 0,
                                       uint64_t max_spare_blob = 0,
                                       uint64_t margin = kPinnedArenaVmmMargin) {
    if (vmm_limit == 0 || vmm_limit <= margin) return room;
    uint64_t avail = vmm_limit - margin;
    if (granularity > 0) avail -= avail % granularity;
    if (avail == 0 || avail >= room) return room;
    if (min_expert_bytes > 0 &&
        ram_tier_pack_bytes(avail, avail, spare_bytes, max_spare_blob) < min_expert_bytes)
        return room;
    return avail;
}

/// What the experts a RAM tier leaves in the file read through the OS file cache, which must keep them for as long as
/// they are used: every expert of the model's largest layer (`layer_bytes`) and what one prompt chunk reads from the
/// file beside the layers it computes (`prompt_file_bytes`, 0 when it reads nothing more).
struct FileCache {
    uint64_t layer_bytes = 0;
    uint64_t prompt_file_bytes = 0;
};

/// The least RAM left to the OS file cache while any expert is read from the file.
inline constexpr uint64_t kMinFileCacheBytes = 4ull << 30;

/// The file cache's floor while `file_bytes` of `want_bytes` experts are read from the file: one prompt chunk's reads
/// and the file-held share of two layers (the one computed and the one read ahead), at least kMinFileCacheBytes; 0
/// when nothing is read from the file.  Pages evicted before their layer is over are read again at drive speed, and
/// with swap the reclaim moves the rest of the system out instead.
inline uint64_t file_cache_floor(uint64_t file_bytes, uint64_t want_bytes, const FileCache& c) {
    if (file_bytes == 0) return 0;
    const double share = want_bytes > file_bytes ? (double) file_bytes / (double) want_bytes : 1.0;
    const uint64_t pass = c.prompt_file_bytes + 2 * ((uint64_t) ((double) c.layer_bytes * share) + 1);
    return pass > kMinFileCacheBytes ? pass : kMinFileCacheBytes;
}

/// The RAM a tier sized by ram_tier_room(avail, reserve, pinned) also leaves free, toward `want_bytes` of experts: 0
/// when they all fit, else the file cache's floor for the ones left in the file.  That share depends on the floor, so
/// the iteration starts from all of them in the file and only goes down: the floor it ends on never undercounts.
/// The keep is at most what the tier is short of: every byte of it moves an expert into the file, so a larger keep
/// would leave more experts in the file to make room for the cache than RAM lacks, and fill that cache with them.
inline uint64_t file_cache_keep(uint64_t avail, uint64_t reserve, bool pinned, uint64_t want_bytes, const FileCache& c) {
    const uint64_t bare = ram_tier_room(avail, reserve, pinned);
    if (want_bytes <= bare) return 0;
    uint64_t file = want_bytes, keep = 0;
    for (int i = 0; i < 16; ++i) {
        keep = file_cache_floor(file, want_bytes, c);
        const uint64_t room = ram_tier_room(avail, reserve + keep, pinned);
        file = want_bytes - (room < want_bytes ? room : want_bytes);
    }
    const uint64_t short_bytes = want_bytes - bare;
    return keep < short_bytes ? keep : short_bytes;
}

/// The same keep for a tier that must fit two readings: `avail`, bounded by the commit charge where the OS has one (what
/// every allocation of the tier takes), and `avail_physical`, the RAM alone (what the OS file cache and the tier's pages
/// both take; the cache takes no commit charge).  The tier is sized beside `avail`, so the result is the part of the keep
/// that the commit-bounded room must give up: the keep less the RAM left above the commit-bounded room.  A reading
/// without a commit limit (`avail_physical` at or below `avail`, or 0) is file_cache_keep above, number for number.
inline uint64_t file_cache_keep(uint64_t avail, uint64_t avail_physical, uint64_t reserve, bool pinned, uint64_t want_bytes,
                                const FileCache& c) {
    if (avail_physical <= avail) return file_cache_keep(avail, reserve, pinned, want_bytes, c);
    const uint64_t bare = ram_tier_room(avail, reserve, pinned);
    if (want_bytes <= bare) return 0;
    // room(k): what fits both the commit-bounded room and the physical room less a keep of k
    const auto room_with = [&](uint64_t k) {
        const uint64_t phys = avail_physical > k ? avail_physical - k : 0;
        return ram_tier_room(phys < avail ? phys : avail, reserve, pinned);
    };
    uint64_t file = want_bytes, keep = 0;
    for (int i = 0; i < 16; ++i) {
        keep = file_cache_floor(file, want_bytes, c);
        const uint64_t room = room_with(keep);
        file = want_bytes - (room < want_bytes ? room : want_bytes);
    }
    const uint64_t phys = avail_physical > keep ? avail_physical - keep : 0;
    const uint64_t bite = avail - (phys < avail ? phys : avail);
    const uint64_t short_bytes = want_bytes - bare;
    return bite < short_bytes ? bite : short_bytes;
}

/// The keep of a tier read from `m` (see the overload above): the commit-bounded and the physical reading of the same
/// host, each with its own deductions (`reserve`, then `extra`); `extra` is what the tier takes besides the reserve.
inline uint64_t file_cache_keep(const platform::HostMemory& m, uint64_t reserve, bool pinned, uint64_t extra,
                                uint64_t want_bytes, const FileCache& c) {
    return file_cache_keep(platform::ram_usable(m, reserve, pinned), platform::ram_usable(m.physical(), reserve, pinned),
                           extra, pinned, want_bytes, c);
}

/// The part of a file-cache keep (file_cache_keep) a pinned tier leaves free beside it: the page cache can also sit in
/// the `unpinnable` RAM (available less pinnable, the CMA pageblocks), so only the rest comes out of the pinnable RAM.
inline uint64_t pinned_cache_keep(uint64_t keep, uint64_t unpinnable) {
    return keep - (keep < unpinnable ? keep : unpinnable);
}

/// Memory a pin takes whole large pages of: aligned to and padded to 2 MiB.
uint64_t ram_padded(uint64_t bytes);
uint8_t* alloc_ram(uint64_t bytes, bool huge = true);

/// Whether `bytes` of memory filled before its pin would take pages from the CMA pageblocks: the kernel serves movable
/// faults from them once their free pages outnumber the free pages outside them.  The pin moves every such page out,
/// and moving a huge page needs a free 2 MiB block outside them, which a fragmented host may not have, so such memory
/// takes base pages.
bool pin_reaches_cma(uint64_t bytes);
/// The same for the reading `m`.
bool pin_reaches_cma(uint64_t bytes, const platform::HostMemory& m);

/// Pins each span, stopping the driver at the shared-memory budget; the rest are locked.
std::vector<RamPin> pin_ram_spans(const std::vector<uint8_t*>& spans, const std::vector<uint64_t>& bytes, bool mapped);

}  // namespace basalt::core
