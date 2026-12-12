// include/basalt/platform/memory.hpp - keep a large host region resident.
//
// An unlocked expert arena is trimmed under memory pressure, which makes the CPU pool's speed vary between
// runs. With the n-gram table out of RAM there is headroom to lock it: mlock on Linux, the process working-set
// minimum plus VirtualLock on Windows.
#pragma once

#include <algorithm>
#include <atomic>
#include <cstdint>
#include <functional>
#include <optional>
#include <string>
#include <string_view>
#include <vector>

namespace basalt::platform {

struct LockResult {
    bool ok = false;
    uint64_t locked_bytes = 0;   ///< may be less than requested; the rest stays pageable
    std::string note;            ///< what was done or why it failed, for the startup print
};

/// Called with the bytes locked so far, after each chunk of a lock that was given one.
using LockProgress = std::function<void(uint64_t done)>;

/// Lock [p, p + bytes) into physical memory. Partial success is reported, not hidden. With `progress` the region is
/// locked in chunks (a prefix stays locked when a later chunk is refused) and `progress` hears each one finish.
LockResult lock_resident(void* p, uint64_t bytes, const LockProgress& progress = nullptr);

/// Undo lock_resident for the same region (best effort).
void unlock_resident(void* p, uint64_t bytes);

/// Host memory whose address is a multiple of `alignment`, which has to be a power of two: a range registered with
/// the driver as a whole, or filled by reads that bypass the OS cache, needs its first byte on a boundary.
/// `free_aligned` releases what this returns, and only what this returns. nullptr when the memory is not there.
void* alloc_aligned(size_t bytes, size_t alignment);
/// The matching release for `alloc_aligned`. A null is fine.
void free_aligned(void* p);

/// Hints to the OS to back [p, p + bytes) with transparent huge pages when available (MADV_HUGEPAGE on Linux;
/// no-op on Windows). A hint, never an error; null pointers and ranges smaller than 2 MiB are ignored. On Linux,
/// under a stalling defrag policy (`madvise`, `defer+madvise`, `always`), the hint is budgeted to the kernel's ready
/// contiguous 2 MiB pages (outside CMA, within cgroup non-reclaim headroom, minus a watermark margin and prior
/// unfaulted grants) so faults stay on the fast path instead of triggering synchronous reclaim and compaction. When
/// both `enabled` and `defrag` are `always`, any unbudgeted tail receives MADV_NOHUGEPAGE so default faults do not
/// stall either.
void advise_hugepages(void* p, uint64_t bytes);
/// The opposite hint: base pages for [p, p + bytes) whatever the system default (MADV_NOHUGEPAGE on Linux; no-op on
/// Windows).
void advise_no_hugepages(void* p, uint64_t bytes);

/// Whether a block of 2 MiB or more can ask for transparent huge pages here: Linux with the kernel's mode "always" or
/// "madvise". Never on Windows or macOS, or with the mode "never". Read once, so the answer is the same for the life of the
/// process: a caller may choose how to allocate by it and release the same way.
bool hugepages_on_request();

/// Whether the huge-page hint is held back from (all or part of) a region that is about to be filled (the defrag
/// policy would stall the fill): what is not hinted fills on base pages, and `collapse_hugepages` gives it its huge
/// pages afterwards.
bool hugepage_hint_withheld();

/// What `collapse_hugepages` did.
enum class Collapse {
    Done,        ///< the range's 2 MiB parts were collapsed into huge pages (MADV_COLLAPSE)
    Deferred,    ///< MADV_COLLAPSE is not available: the range is marked MADV_HUGEPAGE for khugepaged to collapse
    Unavailable  ///< no transparent huge pages here (not Linux, THP off) or the kernel refused
};

/// Collapses the 2 MiB-aligned part of [p, p + bytes), a filled anonymous region, into transparent huge pages once
/// its fill is done, so the fill itself never waits on compaction. Blocks while the kernel compacts: call it from a
/// thread the load does not wait for. Pages the kernel cannot move (pinned for the GPU) stay as they are.
Collapse collapse_hugepages(void* p, uint64_t bytes);

/// The transparent-hugepage mode named in `line`, one line of /sys/kernel/mm/transparent_hugepage/{defrag,enabled}
/// ("always defer defer+madvise [madvise] never"): the bracketed token is the mode in effect. Empty when the line
/// names none.
std::string thp_defrag_mode(std::string_view line);

/// Whether a huge-page fault that finds no free huge page would reclaim and compact memory synchronously in the
/// faulting thread under the defrag mode `mode`: `always` does it for every fault, `madvise` and
/// `defer+madvise` for MADV_HUGEPAGE ranges. `defer` and `never` fail fast and leave the work to kcompactd, and
/// an unknown mode reads as no stall.
bool thp_defrag_stalls(std::string_view mode);

/// Whether unmarked anonymous faults also reclaim and compact synchronously when no free huge page is ready
/// (`enabled == "always"` and `defrag == "always"`).
bool thp_default_faults_stall(std::string_view enabled, std::string_view defrag);

/// Ready contiguous huge-page bytes of size `huge_size` (default 2 MiB; read from `hpage_pmd_size` on Linux so
/// 4 KiB / 16 KiB / 64 KiB kernels all check their real PMD order) parsed from `/proc/buddyinfo` given base
/// `page_size`. Skips `zone DMA`, and skips `zone DMA32` on nodes that have `Normal`/`Movable`/`HighMem` (where
/// `lowmem_reserve` protects `DMA32` from user THP faults); across multiple populated NUMA nodes, returns the
/// smallest populated node's ready bytes times the populated node count so one fragmented node cannot stall faults.
/// Returns 0 on malformed text or invalid `page_size` / `huge_size`.
uint64_t thp_ready_huge_bytes(std::string_view buddyinfo, uint64_t page_size, uint64_t huge_size = 2ull << 20);

/// Inputs for deciding how many bytes of a huge-page request can safely take MADV_HUGEPAGE without triggering
/// synchronous reclaim or compaction under a stalling defrag policy.
struct ThpBudgetInput {
    std::string_view enabled;
    std::string_view defrag;
    uint64_t request = 0;
    uint64_t ready_huge = 0;
    uint64_t mem_free = 0;
    uint64_t cma_free = 0;
    uint64_t cgroup_free = ~uint64_t{0};
    uint64_t total_ram = 0;
    uint64_t outstanding = 0;
    uint64_t huge_size = 2ull << 20;
};

/// How many bytes (a multiple of `in.huge_size`, at most `in.request`) may safely receive MADV_HUGEPAGE without stalling.
uint64_t thp_safe_huge_bytes(const ThpBudgetInput& in);

/// Tracks unfaulted THP grants across sequential allocations before demand-faulting fills them. Uses this process's
/// resident size (`rss_bytes`) growth and virtual size (`vsize_bytes`) shrinkage to retire materialized or unmapped
/// grants without being skewed by other processes' memory changes.
struct ThpBudgetTracker {
    bool initialized = false;
    uint64_t last_rss = 0;
    uint64_t last_vsize = 0;
    uint64_t outstanding = 0;

    uint64_t reserve(ThpBudgetInput in, uint64_t rss_bytes, uint64_t vsize_bytes);
    void release(uint64_t bytes);
};

/// Asks the OS to give back what it holds for [off, off + bytes) of a mapped file view that starts at `base` and is
/// `view_bytes` long: the range widened to whole pages, because those are what can be given back, and clipped to the
/// view. False when the OS refused or the range leaves the view. Windows takes the pages out of the process's working
/// set (they then wait on the standby list as available memory) and does not report a refusal: it is a hint there.
bool drop_mapped_view(const void* base, uint64_t view_bytes, uint64_t off, uint64_t bytes);

/// What backs a host region from `alloc_region`.
enum class RegionBacking { LargePages, NormalPages };

/// A host region of `bytes` for a large arena, with the best page size the OS gives it: 2 MiB huge pages (hugetlb on
/// Linux, large pages on Windows) first, then ordinary pages the OS is asked to back with huge ones where it can.
/// `got` says which, and `note` says what was done or why the better one was refused, for the startup print. The
/// bytes are zero-filled and committed (Windows) or demand-faulted (Linux). A non-empty `shared_file` instead maps one
/// file whose first 4 KiB identify the pack (`shared_hash`, which must not be 0) and whose remaining bytes are the
/// region - Linux only, meant for tmpfs; elsewhere it fails with a note. `mapping_base` and `mapping_bytes` are what
/// `free_region` releases: the region itself, or the file mapping that its header precedes; both are 0 when nothing
/// was allocated. nullptr on failure.
void* alloc_region(uint64_t bytes, RegionBacking& got, std::string& note, const std::string& shared_file,
                   uint64_t shared_hash, void*& mapping_base, uint64_t& mapping_bytes);
/// Releases what `alloc_region` returned through `mapping_base` and `mapping_bytes`. A null is fine.
void free_region(void* mapping_base, uint64_t mapping_bytes);
/// A shared arena can outlive a replacement of its source at the same path. Empty if unavailable.
std::string arena_source_version(const std::string& path);
/// The source version recorded after a complete fill, or zero for an unfinished or incompatible region.
uint64_t shared_region_fill_id(const void* mapping_base, uint64_t shared_hash);
void mark_shared_region_filled(void* mapping_base, uint64_t shared_hash, uint64_t fill_id);

/// SettledVmm: a SingleVmm mapping whose allocations are all in, for a small buffer beside it.
enum class PinMapping { Portable, SingleVmm, SettledVmm, Shared };

/// The most host memory the GPU may map page-locked before its shared-memory segment is full, when the OS limits it
/// beneath the driver's own refusal (`why` names where the figure comes from); false when it does not, and the driver's
/// refusal is the limit.
bool pin_budget(uint64_t& limit, std::string& why, const char* luid = nullptr,
                uint32_t node_mask = 0, PinMapping mapping = PinMapping::Portable);

// Portable registrations consume each WDDM adapter's host-side non-local budget where it has one; an adapter with no
// dedicated video memory has none, and there the driver's own refusal is the limit. Host VMM instead backs the
// CPU tier without registering the same pages on every adapter; other platforms keep their existing allocation path.
#if defined(_WIN32)
inline constexpr bool kBoundHostRegistration = true;
inline constexpr bool kPreferHostVmm = true;
#else
inline constexpr bool kBoundHostRegistration = false;
inline constexpr bool kPreferHostVmm = false;
#endif
uint64_t system_page_size();
/// The part of a single host VMM mapping's reserve that covers delayed usage updates while the mapping grows.
inline constexpr uint64_t kPinCushion = 512ull << 20;
inline uint64_t pin_reserve(uint64_t budget, PinMapping mapping = PinMapping::Portable) {
    // A single host VMM mapping consumes one adapter's allowance.
    const bool single = mapping == PinMapping::SingleVmm || mapping == PinMapping::SettledVmm;
    const uint64_t proportional = budget / (single ? 50 : 20);
    return (proportional > (1ull << 30) ? proportional : (1ull << 30)) + (mapping == PinMapping::SingleVmm ? kPinCushion : 0);
}

/// The machine's physical RAM in bytes (0 when unknown).
uint64_t total_physical_memory();

/// Required cgroup-v2 usage counters for the conservative cache-reclaim allowance.
struct CgroupMemoryStat {
    uint64_t current = 0;
    uint64_t inactive_file = 0;
    uint64_t file_dirty = 0;
    uint64_t file_writeback = 0;
    bool valid = false;
    uint64_t file = 0;  // page cache, active + inactive; 0 when memory.stat does not report it
    uint64_t shmem = 0; // the part of `file` that is shared memory (pinned host buffers among it): never reclaimed
};

/// Parse a cgroup-v2 memory.stat text (inactive_file, file_dirty, file_writeback required; file and shmem optional).
/// False on a malformed or incomplete text.
bool parse_cgroup_memory_stat(const std::string& text, uint64_t current, CgroupMemoryStat& stat);

/// Calculate additional bytes under a finite cgroup limit after reclaiming clean file cache.
/// Returns false when the required memory.stat counters were unavailable.
bool cgroup_available_bytes(uint64_t limit, const CgroupMemoryStat& stat, uint64_t& bytes);

/// What the ZFS cache (ARC) gives back on demand, in bytes, from the text of its arcstats: the buffers its shrinker
/// reports to the kernel as evictable, down to the cache's minimum size.  These pages belong to ZFS and not to the page
/// cache, so MemAvailable leaves them out.  0 when a counter is missing.
uint64_t arc_evictable_bytes(const std::string& arcstats);
/// The same from a file, by default the system's own (platform::arcstats_path); 0 without ZFS.
uint64_t arc_evictable_memory(const std::string& path = "");

/// the RAM this process can get.  `available`: MemAvailable plus what the ZFS cache gives back (arc_evictable_bytes),
/// lowered to the room under the tightest cgroup limit;
/// `cgroup_limit`: that tightest limit itself (v2 memory.max of the group and its ancestors, or v1
/// memory.limit_in_bytes), ~0 when there is none - what a container can never exceed.  `pinnable`: the part of
/// `available` that page-locked memory may take: the CMA pageblocks (the larger of CmaTotal and CmaFree) are left out,
/// since a long-term pin moves its pages out of them and never into them.  `free`, `cma_free` and `cma_total`: the
/// host's free pages (MemFree), the free pages in its CMA pageblocks (CmaFree) and their size (CmaTotal), 0 where the
/// OS gives none of them; they are read even when a cgroup file is malformed.  `host_available` and `host_pinnable`:
/// the host readings before any cgroup cap; `cgroup_available`: the tightest cgroup room (~0 when unlimited).
struct HostMemory {
    uint64_t available = 0;
    uint64_t cgroup_limit = ~uint64_t{0};
    uint64_t pinnable = 0;
    uint64_t free = 0, cma_free = 0, cma_total = 0;
    uint64_t cgroup_free = ~uint64_t{0};
    uint64_t host_available = 0;
    uint64_t host_pinnable = 0;
    uint64_t cgroup_available = ~uint64_t{0};
    // Siblings share every ancestor above the visible leaf. Even a looser ancestor can bind after the full reserve.
    uint64_t ancestor_available = ~uint64_t{0}, ancestor_limit = ~uint64_t{0};
    // Where the OS charges allocations to a commit limit (Windows, commit_limited_memory): the free physical RAM and the
    // free commit charge. The host readings above are then the smaller of the two, because a new allocation takes both.
    // 0 and ~0 where there is no such limit.
    uint64_t physical_available = 0;
    uint64_t commit_available = ~uint64_t{0};

    /// Whether the commit charge, not the RAM, is what bounds a new allocation.
    bool commit_short() const { return physical_available > commit_available; }

    /// The same reading without the commit bound, for what judges the RAM and allocates nothing: the load watchdog, the
    /// RAM guard, the file cache. The driver charges GPU memory to the commit charge, so a low commit charge says nothing
    /// about the RAM. This reading itself where there is no commit limit.
    HostMemory physical() const {
        HostMemory m = *this;
        if (physical_available == 0) return m;
        m.available = m.pinnable = m.host_available = m.host_pinnable = physical_available;
        m.physical_available = 0;
        m.commit_available = ~uint64_t{0};
        return m;
    }

    uint64_t shared_room(bool pinned) const {
        const uint64_t host = host_available ? (pinned ? host_pinnable : host_available) : (pinned ? pinnable : available);
        return std::min(host, ancestor_available);
    }

    /// Placement by capacity ignores current usage but preserves both the shared and leaf ceilings.
    HostMemory capacity(uint64_t physical) const {
        HostMemory m;
        const uint64_t cma = host_available > host_pinnable ? host_available - host_pinnable : 0;
        m.host_available = physical;
        m.host_pinnable = physical > cma ? physical - cma : 0;
        m.ancestor_available = m.ancestor_limit = ancestor_limit;
        m.cgroup_available = m.cgroup_limit = cgroup_limit;
        m.available = std::min(physical, cgroup_limit);
        m.pinnable = std::min(m.host_pinnable, cgroup_limit);
        return m;
    }
};

/// This reads `meminfo`, `self_cgroup` and the cgroup tree under `cgroup_root` (the parameters are for tests; an
/// empty one is the system's own file, see platform::meminfo_path - and on a system with none, the OS's available-RAM
/// reading is the whole answer and no container limit is tighter than it).  A v1 memory controller line wins over the unified line (the hybrid layout): v1 reads
/// `<root>/memory/<path>` (memory.limit_in_bytes - memory.usage_in_bytes, clean inactive file cache counted as free),
/// v2 reads `<root>/<path>` (memory.max, memory.current, memory.stat).  A group not visible here is read at the mount's
/// root (a container's own namespace); groups without a readable limit add none; no cgroup file or line is MemAvailable
/// alone.  A ZFS cache's evictable part counts as available when `meminfo` is the system's own.  False when MemAvailable
/// is missing or a visible v2 limit or its memory.stat is malformed.
bool host_available_memory(HostMemory& m, const std::string& meminfo = "", const std::string& self_cgroup = "",
                           const std::string& cgroup_root = "");
/// The same with the ZFS cache's counters from `arcstats`; "" reads none beside a given `meminfo`.
bool host_available_memory(HostMemory& m, const std::string& meminfo, const std::string& self_cgroup,
                           const std::string& cgroup_root, const std::string& arcstats);

/// The RAM this process can get without paging, in bytes (0 when unknown): host_available_memory of the system's own
/// files, so a container's memory limit lowers it as it does the RAM tiers' plan; the OS reading where that fails.
uint64_t available_memory();
/// The same reading for page-locked memory: HostMemory::pinnable, or the OS reading less the CMA pageblocks where that
/// fails.
uint64_t pinnable_memory();
/// Page-locked host memory available right now, or nullopt when the OS gives no reading.
/// Distinguishes a known zero (e.g. all free RAM in CMA pageblocks) from an unknown reading.
std::optional<uint64_t> known_pinnable_memory();
/// What the OS could still commit, as a note for a failed allocation's message: "; <free> of commit charge free out of
/// <limit> (RAM plus page file), <ram> of RAM".  Windows charges GPU allocations and page-locked RAM to that limit, so
/// the note tells a full commit charge from a lack of RAM.  Empty where allocations are not charged to a commit limit.
std::string commit_headroom_note();
/// Commit charge still available to allocate (RAM plus page file less committed bytes), or nullopt where allocations
/// are not charged to a commit limit or the reading fails.
std::optional<uint64_t> available_commit();

/// The RAM left free for the rest of the system (--ram-reserve-mib): the expert tiers leave it, and while serving the
/// RAM guard holds that line.  0: nothing is kept and the guard is off.
uint64_t ram_reserve();
void set_ram_reserve(uint64_t bytes);
inline constexpr uint64_t kDefaultRamReserveBytes = 2ull << 30;

/// The system's commit charge, for --commit-reserve-mib's admission-time check.  Windows reads GetPerformanceInfo's
/// system-wide counters (the limit Windows actually enforces).  Every other platform reports `known == false`: Linux's
/// CommitLimit is not an enforced limit under every overcommit policy, so no admission policy is built on it.
struct CommitBudget {
    bool known = false;
    uint64_t committed = 0;   ///< CommitTotal * PageSize (Linux: Committed_AS)
    uint64_t limit = 0;       ///< CommitLimit * PageSize (RAM plus the page file on Windows)
    uint64_t physical = 0;    ///< PhysicalTotal * PageSize (Linux: MemTotal)
};
CommitBudget commit_budget();

/// The headroom the selected budget leaves: `limit`, or for physical_only the smaller of it and `physical`.  0 when the
/// budget is unknown or already at or past its limit.  This is the headroom now, not a reserve for an allocation.
inline uint64_t commit_headroom(const CommitBudget& b, bool physical_only) {
    if (!b.known) return 0;
    const uint64_t limit = physical_only && b.physical < b.limit ? b.physical : b.limit;
    return limit > b.committed ? limit - b.committed : 0;
}

/// Below this much available RAM a running request stops whatever the stall reading says: what a request still
/// allocates (its own buffers, a checkpoint) plus room for the OS to compress or drop other programs' idle pages.
inline constexpr uint64_t kRamHardFloor = 1ull << 30;
/// The hard floor paired with a serving guard `floor`: `kRamHardFloor` for reserves of 2 GiB and above, and
/// `floor / 2` below that so an explicit smaller `--ram-reserve-mib` (such as 1024) still keeps a `Low` grace
/// window between the guard and the hard floor.
inline uint64_t ram_hard_floor(uint64_t floor) {
    const uint64_t half = floor / 2;
    return half < kRamHardFloor ? half : kRamHardFloor;
}

/// Reserve held below the leaf limit: `--ram-reserve-mib` protects shared RAM while the container keeps at most
/// the default headroom (or a smaller explicit reserve) below its own ceiling.
inline uint64_t cgroup_ram_reserve(uint64_t reserve) {
    return reserve < kDefaultRamReserveBytes ? reserve : kDefaultRamReserveBytes;
}

/// The host and all ancestors keep the full reserve. Only the visible leaf gets the smaller cushion.
inline uint64_t ram_usable(const HostMemory& m, uint64_t reserve, bool pinned = true) {
    const uint64_t host = m.shared_room(pinned);
    const uint64_t host_room = host > reserve ? host - reserve : 0;
    if (m.cgroup_available == ~uint64_t{0}) return host_room;
    const uint64_t cg_res = cgroup_ram_reserve(reserve);
    const uint64_t cg_room = m.cgroup_available > cg_res ? m.cgroup_available - cg_res : 0;
    return host_room < cg_room ? host_room : cg_room;
}

/// Binding `(available, floor)` pair for the serving RAM guard and conversation admission. `commit`: `available` is the
/// free commit charge, not RAM.
struct RamGuardReading {
    uint64_t available = 0;
    uint64_t floor = 0;
    bool cgroup = false;
    bool commit = false;
};

/// Picks the tighter of the host reading against `host_floor` and any finite cgroup reading against `cg_floor`:
/// prefers critical over low, then the larger deficit, then the smaller margin.
inline RamGuardReading ram_guard_reading_for(const HostMemory& m, uint64_t host_floor, uint64_t cg_floor) {
    const uint64_t host = m.shared_room(false);
    if (m.cgroup_available == ~uint64_t{0}) return {host, host_floor, false, m.commit_short()};
    const uint64_t cg = m.cgroup_available;
    const uint64_t host_def = host < host_floor ? host_floor - host : 0;
    const uint64_t cg_def = cg < cg_floor ? cg_floor - cg : 0;
    if (host_def > 0 || cg_def > 0) {
        const bool host_crit = host_def > 0 && host < ram_hard_floor(host_floor);
        const bool cg_crit = cg_def > 0 && cg < ram_hard_floor(cg_floor);
        if (cg_crit != host_crit) return cg_crit ? RamGuardReading{cg, cg_floor, true} : RamGuardReading{host, host_floor, false};
        return cg_def >= host_def ? RamGuardReading{cg, cg_floor, true} : RamGuardReading{host, host_floor, false};
    }
    const uint64_t host_margin = host - host_floor;
    const uint64_t cg_margin = cg - cg_floor;
    return cg_margin <= host_margin ? RamGuardReading{cg, cg_floor, true} : RamGuardReading{host, host_floor, false};
}

/// Picks the tighter of the host reading against `floor + extra` and any finite cgroup reading against
/// `cgroup_ram_reserve(floor) + extra`.
inline RamGuardReading ram_guard_reading(const HostMemory& m, uint64_t floor, uint64_t extra = 0) {
    auto sat_add = [](uint64_t a, uint64_t b) { return a > ~uint64_t{0} - b ? ~uint64_t{0} : a + b; };
    return ram_guard_reading_for(m, sat_add(floor, extra), sat_add(cgroup_ram_reserve(floor), extra));
}

/// Effective reserve deducted from `m.pinnable` (or `m.available` when `!pinned`).
inline uint64_t effective_ram_reserve(const HostMemory& m, uint64_t reserve, bool pinned = true) {
    const uint64_t avail = pinned ? m.pinnable : m.available;
    const uint64_t usable = ram_usable(m, reserve, pinned);
    if (usable == 0) {
        const uint64_t host = m.host_available > 0 ? (pinned ? m.host_pinnable : m.host_available)
                                                   : (pinned ? m.pinnable : m.available);
        HostMemory domain = m;
        domain.host_available = host;
        domain.available = host;
        return ram_guard_reading(domain, reserve).floor;
    }
    return avail > usable ? avail - usable : 0;
}

/// The expert bytes one prompt chunk may read from the expert file for the slots it borrows from the GPU cache (the
/// chunk is sized to stay within it).
inline constexpr uint64_t kPromptFileReadBytes = 3584ull << 20;

/// The RAM a page-locked or fully resident allocation may take now: HostMemory::pinnable (`available` when it is not
/// `pinned`) less ram_reserve().  `known` is false when the OS gives no reading (nothing is refused then).
uint64_t ram_budget(bool* known = nullptr, bool pinned = true);

/// Commit charge left below which the OS is asked whether it still commits memory: a few of the buffers a load or a
/// request allocates.
inline constexpr uint64_t kCommitFloor = 64ull << 20;
/// Whether the OS commits `bytes` more now: they are committed and given back at once, untouched. Windows makes a
/// system-managed page file larger when a commit needs it. Always true where there is no commit limit.
bool can_commit(uint64_t bytes);
/// Whether the commit charge is used up: `free` is under kCommitFloor and the OS refuses that much more (`commits`, a
/// parameter for tests). The free figure alone does not say so, since the page file may still grow.
inline bool commit_exhausted(uint64_t free, bool (*commits)(uint64_t) = can_commit) {
    return free < kCommitFloor && !commits(kCommitFloor);
}
/// The error for a used-up commit charge: "commit charge used up<doing><commit_headroom_note()>; make the page file larger".
std::string commit_exhausted_message(const std::string& doing);

/// The free RAM the load watchdog keeps under a --ram-reserve-mib of `reserve`: kRamHardFloor, or a smaller reserve
/// itself, so a load is not held to more than was asked for. 0 (the guard off): no watchdog, as while serving.
inline uint64_t load_ram_floor(uint64_t reserve) { return reserve < kRamHardFloor ? reserve : kRamHardFloor; }

/// What ends a load at the reading `m`: too little RAM left (`floor`), or no commit charge. A low commit charge ends
/// nothing by itself: the load's GPU memory is charged to it, and what is left may be all the load still needs.
enum class LoadStop { None, Ram, Commit };
inline LoadStop load_stop(const HostMemory& m, uint64_t floor, bool (*commits)(uint64_t) = can_commit) {
    if (floor == 0) return LoadStop::None;
    const uint64_t ram = m.physical().available;
    if (ram > 0 && ram < floor) return LoadStop::Ram;
    return commit_exhausted(m.commit_available, commits) ? LoadStop::Commit : LoadStop::None;
}

/// Polls the free memory until `stop_memory_watchdog`.  When load_stop says so it prints a `basalt error:` line and
/// hard_exit(1)s, so a load that is exhausting RAM ends before the machine starts to swap.  A floor of 0 starts nothing.
void start_memory_watchdog(uint64_t floor_bytes);
/// Tells the watchdog the load builds a resident RAM copy of the experts (`resident`) and how big it is so far, so
/// its error names the copy's cap instead of the resident mode.
void watch_resident_ram(bool resident, uint64_t copy_bytes);
/// The line the watchdog prints when RAM runs out: `avail` bytes free, `resident` for the resident-copy mode with a
/// copy of `copy_bytes`, `reserve` the free RAM to keep. A budget flag is named only when it could shrink the copy.
std::string ram_exhausted_message(uint64_t avail, bool resident, uint64_t copy_bytes, uint64_t reserve);
/// Snapshot of the load watchdog's RAM check decision, including the limiting cgroup's counters when a cgroup binds.
struct RamLoadCheck {
    uint64_t available = 0;
    uint64_t host_available = 0;
    uint64_t floor = 0;
    std::string source;
    std::string group;
    bool leaf = false;
    uint64_t cgroup_limit = 0;
    uint64_t cgroup_current = 0;
    uint64_t cgroup_file = 0;
};
/// Reads the current host/cgroup memory figures into `out` for a load watchdog floor of `floor_bytes`.
bool ram_load_check_sample(uint64_t floor_bytes, RamLoadCheck& out, const std::string& meminfo = "",
                           const std::string& self_cgroup = "", const std::string& cgroup_root = "",
                           const std::string& arcstats = "");
/// Formats the watchdog's `RAM load check: ...` info line, adding cgroup limit/current/file when a cgroup binds.
std::string ram_load_check_message(const RamLoadCheck& check, uint64_t reserve_bytes);
void stop_memory_watchdog();

/// Whether an available-RAM reading of `avail` is below `floor` (a reading of 0, unknown, is not).
inline bool ram_below_floor(uint64_t avail, uint64_t floor) { return avail > 0 && avail < floor; }

/// Whether the guard gives the mapped view back now.  `avail` is the reading, `after` the high-water reading since
/// the last give-back (0 = none yet) and `since_ms` the time since it.  Within `lead` of `floor`, the first give-back
/// is due at once; later ones need the cooldown over and the reading down by `refill` since `after`, i.e. the view has
/// been read in again.  A reading that stays low with nothing refilling therefore causes no repeated give-backs.
inline bool reclaim_due(uint64_t avail, uint64_t floor, uint64_t lead, uint64_t after, uint64_t since_ms,
                        uint64_t refill = 256ull << 20, uint64_t cooldown_ms = 250) {
    const uint64_t band = floor > ~uint64_t{0} - lead ? ~uint64_t{0} : floor + lead;
    if (!ram_below_floor(avail, band)) return false;
    if (after == 0) return true;
    return since_ms >= cooldown_ms && after >= refill && avail <= after - refill;
}

/// Updates the post-reclaim high-water mark `after` as available RAM rises. Before the first give-back (`after == 0`)
/// it stays 0 so the first dip into the lead band reclaims immediately; afterwards it tracks the highest known reading
/// (both inside and above the lead band) so a transient low reading cannot latch future reclaims off, while edge-of-band
/// jitter still requires a full `refill` drop and `cooldown_ms` before reclaiming again.
inline uint64_t reclaim_after_update(uint64_t avail, uint64_t after) {
    return (after > 0 && avail > after) ? avail : after;
}

/// The guard's judgement of the RAM while serving. `Low`: below its floor, where the engine sheds what it can spare and
/// a request waits a while before it starts. `Critical`: where a running request stops.
enum class RamLevel { Ok, Low, Critical };

/// The shares of time (percent, averaged over ten seconds) in which some task, or every task, waited on memory, above
/// which RAM below the guard's floor is critical: tasks then wait on memory most of the time (thrashing). One program
/// reclaiming into compressed swap stays below them, even when it is the only task running and so stalls `full` too.
inline constexpr double kStallSomePct = 60.0;
inline constexpr double kStallFullPct = 40.0;
/// How long a request that arrives below the guard's floor waits for RAM to come back before it starts.
inline constexpr uint64_t kRamAdmitWaitMs = 30000;

/// Prompt tokens past the live conversation up to which a request only continues it (the server's wrap-up after a
/// thinking budget) rather than starting a turn of its own.
inline constexpr int64_t kRamContinueTokens = 256;
/// Whether a request that reads `fresh` tokens past the live conversation (`from_live`: it continues that
/// conversation) skips the admission wait: it adds little RAM and is part of a reply already streaming.
inline bool ram_continues_live(bool from_live, int64_t fresh) {
    return from_live && fresh >= 0 && fresh <= kRamContinueTokens;
}

/// The OS's memory-stall shares over the last ten seconds, in percent. `known` is false where the OS keeps none.
struct MemoryStalls {
    bool known = false;
    double some = 0.0;   ///< time some task waited on memory
    double full = 0.0;   ///< time every runnable task waited on memory
};
/// The stall reading now (Linux: /proc/pressure/memory; none on Windows).
MemoryStalls memory_stalls();
/// The `some` and `full` lines' avg10 of a pressure file's text; `known` false when either is missing.
MemoryStalls parse_memory_stalls(const std::string& text);

/// How long the reading must stay below the guard's floor, where the OS gives no stall reading, before that counts as
/// critical: the span the stall shares are averaged over, so a brief dip is judged as it is where the OS shows stalls.
inline constexpr uint64_t kRamSustainedMs = 10000;

/// How long the reading has been continuously below the floor, from the guard's samples (`now_ms` on any steady clock).
struct BelowFloorClock {
    int64_t since_ms = -1;   ///< when the current run below the floor began; -1 when not below
    /// Feeds one sample (`below`: the reading is under the floor) and returns the ms the run has lasted (0 when not below).
    uint64_t update(int64_t now_ms, bool below) {
        if (!below) {
            since_ms = -1;
            return 0;
        }
        if (since_ms < 0) since_ms = now_ms;
        return now_ms > since_ms ? (uint64_t) (now_ms - since_ms) : 0;
    }
};

/// A polling sample belongs to the running period in which it was started. Pause transitions and synchronous refreshes
/// are serialized by the judgement lock; polling takes an epoch without holding that lock during OS reads or view
/// reclamation.
class RamGuardEpoch {
    std::atomic<uint64_t> epoch_{0};

public:
    uint64_t sample() const { return epoch_.load(); }
    static bool paused(uint64_t epoch) { return (epoch & 1) != 0; }
    bool accepts(uint64_t epoch) const { return !paused(epoch) && sample() == epoch; }
    void set_paused(bool pause) {
        const uint64_t epoch = sample();
        if (pause != paused(epoch)) epoch_.store(epoch + 1);
    }
    /// Rejects any earlier polling sample while preserving the pause bit.
    void invalidate() { epoch_.store(sample() + 2); }
};

/// The guard's level for an available-RAM reading `avail` (0 = unknown) against `floor`, the hard floor `hard` and
/// the stall reading. Without a stall reading, below the floor is critical once the reading has stayed there for
/// `below_ms` >= kRamSustainedMs; a shorter dip is low. Under the hard floor it is critical at once.
inline RamLevel ram_level(uint64_t avail, uint64_t floor, uint64_t hard, const MemoryStalls& stalls,
                          uint64_t below_ms) {
    if (!ram_below_floor(avail, floor)) return RamLevel::Ok;
    if (avail < (hard < floor ? hard : floor)) return RamLevel::Critical;
    if (!stalls.known) return below_ms >= kRamSustainedMs ? RamLevel::Critical : RamLevel::Low;
    return stalls.some >= kStallSomePct || stalls.full >= kStallFullPct ? RamLevel::Critical : RamLevel::Low;
}

/// Whether a request that has waited `waited_ms` at admission keeps waiting at `level`.
inline bool ram_admit_waits(RamLevel level, uint64_t waited_ms, uint64_t limit_ms = kRamAdmitWaitMs) {
    return level != RamLevel::Ok && waited_ms < limit_ms;
}

/// The error a request stops with at RamLevel::Critical: the free RAM `avail` against the floor it fell under
/// (`hard`, or the guard's `floor` with the stalls that made it critical) and who took the RAM since the engine was
/// ready: `others` bytes by other programs, `own` by the engine. The budget flag is named only when the engine's own
/// growth is the larger part.
std::string ram_stop_message(uint64_t avail, uint64_t floor, uint64_t hard, const MemoryStalls& stalls,
                             uint64_t others, uint64_t own);

/// What the RAM guard with the floor `floor` judges at the reading `m`: the RAM against its floor, or, once the commit
/// charge is used up, that charge against kCommitFloor (critical: the request's next allocation would end the engine).
inline RamGuardReading guard_reading(const HostMemory& m, uint64_t floor, bool (*commits)(uint64_t) = can_commit) {
    if (floor > 0 && commit_exhausted(m.commit_available, commits)) return {m.commit_available, kCommitFloor, false, true};
    return ram_guard_reading(m.physical(), floor);
}
/// "RAM low (N MiB free < N MiB guard)", or the commit charge's words for a reading of it.
std::string ram_low_text(uint64_t avail, uint64_t floor, bool commit);

/// While serving: polls the free memory against `floor_bytes` (and, below it, memory_stalls()) and keeps the
/// level for ram_guard_level. Nothing is shrunk or exited here; the serve loop acts on the level.
void start_ram_guard(uint64_t floor_bytes);
/// Whether the free commit charge is below the guard's floor. Parked conversations then leave RAM, which gives their
/// charge back, but no request waits or stops for it.
bool ram_guard_commit_low();
/// The level of the guard's last reading. Requesting `avail`, `stalls`, `cgroup` or `commit` returns fields from that sample.
/// A floor-only read returns the configured floor.
RamLevel ram_guard_level(uint64_t* avail = nullptr, uint64_t* floor = nullptr, MemoryStalls* stalls = nullptr,
                         bool* cgroup = nullptr, bool* commit = nullptr);
/// How many times the RAM or the commit charge has gone below the floor since the guard started: the serve loop sheds
/// once per drop.
uint64_t ram_guard_drops();
/// Pauses the guard (`paused`): its readings are not judged, and the level stays the last one judged; for a sleeping
/// engine, whose GPU state the driver holds in RAM until the wake. Unpausing judges a fresh reading before it returns.
void ram_guard_pause(bool paused);
/// Takes a fresh memory reading and updates the guard's published level immediately when running and unpaused.
void ram_guard_refresh();
/// A successful Windows reading is bounded by both free physical RAM and remaining commit.
/// Zero means a failed query to the guard and the RAM planner. Encode exhaustion as one byte,
/// below a single page, so the guard still sees the hard floor and the planner sees a known limit.
inline uint64_t capped_commit_available(uint64_t avail_phys, uint64_t avail_commit) {
    const uint64_t available = avail_phys < avail_commit ? avail_phys : avail_commit;
    return available == 0 ? 1 : available;
}

/// The reading of an OS with a commit limit: `avail_phys` bytes of free RAM, `avail_commit` of free commit charge.
inline HostMemory commit_limited_memory(uint64_t avail_phys, uint64_t avail_commit) {
    HostMemory m;
    m.available = m.pinnable = m.host_available = m.host_pinnable = capped_commit_available(avail_phys, avail_commit);
    m.physical_available = avail_phys == 0 ? 1 : avail_phys;
    m.commit_available = avail_commit;
    return m;
}

/// Minimum allocation size backed directly by the OS on platforms whose CRT heap retains freed large blocks.
constexpr size_t kReclaimableAllocThreshold = 256 * 1024;

/// Allocates `bytes` of writable host memory that returns to the OS immediately on `free_reclaimable`.
/// On Windows, blocks at or above `kReclaimableAllocThreshold` use VirtualAlloc/VirtualFree so releasing parked
/// conversation buffers returns commit charge instead of stranding it in the CRT heap. Smaller blocks and POSIX
/// builds (where glibc uses mmap/munmap for large blocks) fall back to `::operator new`.
/// Throws `std::bad_alloc` on failure.
void* alloc_reclaimable(size_t bytes);
void free_reclaimable(void* p, size_t bytes) noexcept;

/// Hands the heap's free pages back to the OS (best effort).
void release_free_heap();
/// A mapped file view the guard gives back (drop_mapped_view) when a reading comes within 1 GiB of its floor, then
/// reads again; see reclaim_due for when it gives back again.
/// Windows keeps a view's pages in the process once read and does not count them as available, where Linux counts
/// them in MemAvailable; without this the guard would stop a request over pages the OS can reclaim.
/// A null `base` withdraws the view; once that returns, the guard no longer touches it, so it can be unmapped.
void ram_guard_reclaim_view(const void* base, uint64_t bytes);

/// Gives that view back now, whatever the reading: for an admission that needs more free RAM than the guard's lead
/// covers (a long conversation's image), so that it is not refused over pages the OS can reclaim.
void ram_guard_reclaim_now();

/// Whether the OS file cache could keep the `read_bytes` the expert file is read for, beside
/// `arena_bytes` of RAM held by the engine's own copy of the experts and `margin` for everything else, with `avail`
/// bytes of RAM available.  The file tier passes only the expert bytes it really reads from the file (the experts
/// outside its resident RAM copy) and the RAM that copy really holds.
inline bool file_cache_keeps(uint64_t avail, uint64_t arena_bytes, uint64_t read_bytes,
                             uint64_t margin = 4ull << 30) {
    const uint64_t room = avail > arena_bytes + margin ? avail - arena_bytes - margin : 0;
    return room >= read_bytes;
}

/// Whether every page of [p, p + bytes) of a mapped file view is in memory now.  Linux asks the page cache, and says yes
/// for a file this process neither owns nor may write; Windows sees only this process's working set, so there a page the
/// system still caches can count as absent.
bool in_memory(const void* p, uint64_t bytes);
struct ViewRange { const void* p; uint64_t bytes; };
/// Returns with the pages of these ranges of mapped file views in memory: those that were not are faulted in side by
/// side, with read-ahead, on threads that end with the call.  A range already in memory costs one query.
void bring_in(const std::vector<ViewRange>& ranges);
/// Writes a zero into every page of [p, p + bytes), so that each exists and is mapped into this process.  For memory whose
/// every byte is written next.
void map_fresh(void* p, uint64_t bytes);
/// Whether `advise_willneed` asks the OS for anything: it does on both platforms.
bool read_ahead_enabled();
/// Asks the OS to start bringing [p, p + bytes) of a mapped file view into memory, without waiting for the access.
/// A hint, never an error: the system skips what it will not prefetch and says nothing about it, and without the
/// hint the pages still arrive - one fault at a time, where they are touched.  The range is asked for in 128 KiB
/// windows, which keeps the reads in flight bounded.  Only a mapped view is reached this way.
void advise_willneed(const void* p, uint64_t bytes);
/// The same for several mapped ranges at once. The entries of one prefetch ask are read side by side, while a
/// separate ask per range serializes them; batching the ranges keeps the storage queue full. A hint, never an
/// error, and only a mapped view is reached this way.
void advise_willneed(const void* const* addrs, const uint64_t* sizes, size_t n);
/// The same for [offset, offset + bytes) of an open descriptor.  Linux asks its page cache.  Windows asks nothing:
/// the cache manager takes no range hint for a handle, and a read through a descriptor is a cached read unless the
/// caller opted out of that cache - which already reads ahead around a sequential reader.  Bytes reached only
/// through a descriptor are therefore warmed as they are read, not ahead of it.
void advise_willneed(int fd, uint64_t offset, uint64_t bytes);

}  // namespace basalt::platform
