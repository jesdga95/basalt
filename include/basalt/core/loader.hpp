// include/basalt/core/loader.hpp - the one reader of the model file: file ranges to host memory and to device memory.
//
// A model decides what goes where (its allocations, tiers, homes and spares) and describes it as a LoadPlan: items that
// each say "these bytes of the file land there", with an optional elementwise conversion on the way.  The Loader moves
// the bytes: unbuffered reads on a pool of threads, straight into host memory where the destination allows it and
// through pinned staging with asynchronous copies on per-device streams where it is device memory, so the drive, the
// bus and the conversion overlap.  Every byte placed adds to the one progress counter and to its part of the total:
// its destination's share, or the part the item names (load_progress.hpp).
//
// An item may instead copy bytes the same plan places (a second home of an expert, a stage's image of weights already on
// a card): the loader runs those after every file read of the plan is complete, so one run is one pass over the file.
// What must happen to the read bytes before those copies (a RAM tier registered with the driver) is a step of the plan,
// run between the two.
//
// A start places its whole plan in one run (place_start); its staging is sized to that plan and freed with it, and its
// copy streams are made before the start sizes anything (prepare).
#pragma once

#include <atomic>
#include <cstdint>
#include <functional>
#include <memory>
#include <string>
#include <utility>
#include <vector>

namespace basalt::platform { class OpenedFile; }

namespace basalt::core {

struct FileRange;

/// What the loader does to a range between the file and its destination.  The elements are little-endian.
enum class Conv : uint8_t {
    Copy,        ///< the bytes as they are
    Bf16High,    ///< f32 -> its high 16 bits (the bf16 encoding)
    ToF16,       ///< f32 -> fp16, round to nearest even
    WidenF16,    ///< fp16 -> f32, exact
    Bf16ToF32,   ///< bf16 -> f32, exact
    Bf16ToQ8_0,  ///< bf16 -> ggml's block_q8_0 (34 bytes per 32 elements), rounded as quantize_bf16_q8_0
    Bf16ToQ4_0,  ///< bf16 -> ggml's block_q4_0 (18 bytes per 32 elements), rounded as quantize_bf16_q4_0
};

/// The bytes a converted range of `in` file bytes takes at its destination.
uint64_t conv_out_bytes(Conv conv, uint64_t in);

/// `n` bf16 values (a multiple of 32) -> ggml's block_q8_0, rounded as ggml's reference quantizer does: per 32 values
/// d = amax / 127 stored as fp16, q = round(x / d).
void quantize_bf16_q8_0(const uint16_t* bf16, uint64_t n, uint8_t* blocks);
/// `n` bf16 values (a multiple of 32) -> ggml's block_q4_0, rounded as ggml's reference quantizer does: per 32 values
/// d = m / -8 stored as fp16 (m the value of the largest magnitude), q = min(15, trunc(x / d + 8.5)); values 0..15 of a
/// block in the low nibbles, 16..31 in the high ones.
void quantize_bf16_q4_0(const uint16_t* bf16, uint64_t n, uint8_t* blocks);

/// Host memory that another thread backs while a plan already names it.  The plan's items carry the addresses it is
/// planned at, and a worker waits until it is backed before it reads into it.
class HostSpan {
public:
    explicit HostSpan(uint8_t* planned) : planned_(planned) {}
    /// Called once, by the thread that backs it: where it landed, or null when nothing could back it.
    void backed(uint8_t* landed) {
        landed_ = landed;
        done_.store(true, std::memory_order_release);
        done_.notify_all();
    }
    /// Where the byte planned at `p` landed, once the span is backed; null when nothing could back it.
    uint8_t* at(const uint8_t* p) const {
        done_.wait(false, std::memory_order_acquire);
        return landed_ != nullptr ? landed_ + (p - planned_) : nullptr;
    }

private:
    const uint8_t* planned_;
    uint8_t* landed_ = nullptr;
    std::atomic<bool> done_{false};
};

struct LoadItem {
    // Host file reads sharing a completion run it once on the worker landing their last piece.
    // Distinct groups can finish concurrently. The callback must not throw.
    using Completion = std::shared_ptr<const std::function<void()>>;
    static constexpr uint64_t kOut = ~0ull;   ///< `count`: what the item adds to the bar is its destination bytes

    int file = 0;                    ///< LoadPlan::file()
    uint64_t off = 0;                ///< the range in the file ...
    uint64_t bytes = 0;              ///< ... of this many bytes
    const uint8_t* from = nullptr;   ///< a source in memory instead of the file: bytes this plan's file reads place
    int from_device = -1;            ///< `from` is memory of this device (-1: host memory); a device source is copied as is
    uint8_t* host = nullptr;         ///< the destination in host memory, or
    void* dev = nullptr;             ///< in memory of device `device`
    int device = 0;
    Conv conv = Conv::Copy;
    uint64_t count = kOut;           ///< bytes the bar counts for the item (0: counted elsewhere)
    const char* part = nullptr;      ///< a part of the start's total of its own, by this name (a string that outlives
                                      ///< the plan), instead of its destination's: `n-gram table`
    std::shared_ptr<const HostSpan> span{};   ///< what `host` is planned in, while another thread backs it
    Completion ready{};
};

/// An ordered list of items over a set of files.
class LoadPlan {
public:
    /// A file of the plan: by path, or by a descriptor the caller keeps open (the loader reads around the file cache
    /// through a descriptor of its own on the same file).
    struct File {
        std::string path;
        int fd = -1;
        std::shared_ptr<const platform::OpenedFile> owner{};
        int mirror_fd = -1;               ///< a checked second copy of this file's `mirror_lo` .. `mirror_hi` bytes
        uint64_t mirror_lo = 0, mirror_hi = 0;   ///< (a descriptor the caller owns and keeps open; the expert mirror)
        uint64_t mirror_extent = 0;       ///< the stretch each descriptor streams at once (0: the loader's default)
    };
    /// The index of `path` in this plan, using the checked pack descriptor when supplied.
    int file(const std::string& path, const std::shared_ptr<const platform::OpenedFile>& owner = {});
    /// The index of the range's file, retaining its checked pack descriptor when it has one.
    int file(const FileRange& range);
    /// The index of the open descriptor `fd`, added when new.
    int file_fd(int fd, std::shared_ptr<const platform::OpenedFile> owner = {});
    /// Reads of plan file `index` inside `lo` .. `hi` may run on the checked copy at `mirror_fd`: the loader
    /// sends the copy's alternating extents of those reads there (`extent` wide, 0: 16 MiB), so both disks
    /// stream the plan together with a contiguous read-ahead stream each, and retries a failed one on the
    /// original. Reads of other files, or of ranges outside the checked one, read as always.
    void set_mirror(int index, int mirror_fd, uint64_t lo, uint64_t hi, uint64_t extent = 0);
    /// Appends an item; a host item adjacent to the last in the file and in memory, with the same conversion and
    /// part, extends it.
    void add(LoadItem item);
    /// Appends every item of `other`, its files taken into this plan's.
    void append(const LoadPlan& other);
    /// Appends every item of `other` as append() does, except that one whose file range and conversion a device item of
    /// this plan already reads becomes a copy of that item's destination (made after the reads, counted once): the
    /// file is read once for both.
    void append_reusing(const LoadPlan& other);
    /// Every device item whose destination lies in [dev_base, dev_base + bytes) lands at the same offset of `host`
    /// instead: a host image of that device region, laid out as the region would be.
    void to_host(const void* dev_base, uint64_t bytes, uint8_t* host);
    /// Runs `step` once every file read of the plan has landed, before its copies from memory; a false fails the run.
    void after_reads(std::function<bool(std::string&)> step);
    const std::vector<File>& files() const { return files_; }
    const std::vector<LoadItem>& items() const { return items_; }
    const std::vector<std::function<bool(std::string&)>>& steps() const { return steps_; }
    bool empty() const { return items_.empty() && steps_.empty(); }
    /// The bytes the bar counts for the whole plan.
    uint64_t counted() const;
    /// The bytes the bar counts per part of the total, in the order a start places them: each card the plan writes
    /// (`cuda<N>`, `main_card` first, then the others by ordinal), then host memory (`ram`) and the parts items name
    /// (LoadItem::part), in the order the plan queues them.  A part the plan writes is listed even when it counts
    /// nothing; the bytes sum to counted().
    std::vector<std::pair<std::string, uint64_t>> counted_by_target(int main_card) const;

    /// The RAM the expert tiers of this start have planned into pinned memory: each tier adds its estimate when it
    /// plans, the split's tiers one after another, so the sum is what the load will commit against one machine's RAM.
    uint64_t planned_ram_bytes = 0;

private:
    std::vector<File> files_;
    std::vector<LoadItem> items_;
    std::vector<std::function<bool(std::string&)>> steps_;
    /// The index of another plan's file entry in this one, keeping its owner and any second copy it vouched for.
    int take_file(const File& f);
};

class Loader {
public:
    static constexpr uint64_t kChunk = 16ull << 20;   ///< what a thread reads at once

    explicit Loader(int threads = 16);   // 16 keeps both disks of an expert-mirror pair at their single-disk peak
    ~Loader();
    /// Makes its copy streams on `devices` now, which it keeps until it is destroyed: a start prepares its loader before
    /// it sizes anything from the free memory, so what the streams take on a card is not the caches'.  -1: the calling
    /// thread's current device.
    bool prepare(const std::vector<int>& devices, std::string& err);
    /// Pre-allocates the default pinned file-read staging buffers before model planning consumes pinned-memory headroom.
    bool preallocate_staging(std::string& err);
    Loader(const Loader&) = delete;
    Loader& operator=(const Loader&) = delete;

    /// Executes `plan`: its file reads, its steps, then its copies from memory; complete when it returns true.  False with `err` on
    /// the first failure (the rest of the plan is not read).  The calling thread's current device is as it was.
    bool run(const LoadPlan& plan, std::string& err);
    /// Frees the staging buffers (pinned when the plan wrote a card); the next run allocates them again.
    void release_staging();
    /// Whether every byte read so far came around the file cache (a file that would not open that way, or a read that
    /// fell back, says no).
    bool unbuffered() const;
    /// Whether the loader's live staging buffers are page-locked (false when unallocated or after falling back).
    bool staging_pinned() const;
    /// Fault injection for tests: fail pinned staging allocations (`cudaHostAlloc`) to exercise pageable fallback.
    void set_fail_pinned_staging(bool fail);

private:
    struct Impl;
    std::unique_ptr<Impl> impl_;
};

/// Minimum range and free-RAM margin required before a load uses and retains the OS page cache.
inline constexpr uint64_t kPageCacheMinBytes = 1ull << 30;
inline constexpr uint64_t kPageCacheMarginBytes = 32ull << 30;

/// Pure headroom predicate: true when `file_bytes` is at least kPageCacheMinBytes and both `available_bytes` and
/// `cgroup_limit_bytes` cover `file_bytes + extra_host_bytes + kPageCacheMarginBytes` without overflow.
bool page_cache_fits(uint64_t file_bytes, uint64_t extra_host_bytes,
                     uint64_t available_bytes, uint64_t cgroup_limit_bytes);

/// Live host-memory check using `platform::host_available_memory()`: the file pages against the free RAM above
/// `platform::ram_reserve()`, since they take no commit charge. Optionally writes that usable RAM to `available_bytes_out`.
bool should_keep_page_cache(uint64_t file_bytes, uint64_t extra_host_bytes = 0,
                            uint64_t* available_bytes_out = nullptr);

/// The one pass of a start: announces the bytes `plan` counts as the start's total and each destination's share of it,
/// then places them with `loader`, whose staging is freed after it (a start that serves keeps its loader, not its pinned
/// staging).
bool place_start(Loader& loader, const LoadPlan& plan, std::string& err);

}  // namespace basalt::core
