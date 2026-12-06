// src/ngram/ple_reader.cpp - see include/basalt/ngram/ple_reader.hpp.
#include "basalt/ngram/ple_reader.hpp"

#include "basalt/core/load_progress.hpp"
#include "basalt/core/spin_wait.hpp"
#include "basalt/log.hpp"
#include "basalt/platform/file.hpp"
#include "basalt/platform/mapped_file.hpp"
#include "basalt/platform/memory.hpp"

#include <algorithm>
#include <atomic>
#include <chrono>
#include <condition_variable>
#include <cstring>
#include <deque>
#include <exception>
#include <mutex>
#include <optional>
#include <thread>
#include <unordered_map>
#include <utility>

namespace basalt::ngram {

using platform::Completion;
using platform::DirectFile;
using platform::now_us;

double ReaderStats::percentile(double q) const {
    if (read_us.empty()) return 0.0;
    std::vector<float> v(read_us);
    const size_t k = std::min(v.size() - 1, (size_t) (q * (double) (v.size() - 1) + 0.5));
    std::nth_element(v.begin(), v.begin() + (ptrdiff_t) k, v.end());
    return v[k];
}

namespace {

constexpr size_t LATENCY_RING = 65536;
constexpr uint32_t WAYS = 8;
constexpr uint32_t EMPTY = 0xFFFFFFFFu;
constexpr double COLLECT_SPIN_US = 2000;   // how long `collect` spins before it sleeps on the condition variable

/// Set-associative row cache: 8 ways per set, round-robin replacement inside a set. Bounded by construction.
struct RowCache {
    uint64_t sets = 0;
    uint32_t rb = ROW_BYTES;        // bytes per row
    std::vector<uint32_t> keys;     // sets * WAYS
    std::vector<uint8_t> data;      // sets * WAYS * rb
    std::vector<uint8_t> next;      // per-set replacement pointer
    uint64_t used = 0;

    void init(uint64_t rows, uint32_t row_bytes = ROW_BYTES) {
        sets = rows / WAYS;
        rb = row_bytes;
        keys.assign(sets * WAYS, EMPTY);
        data.assign(sets * WAYS * rb, 0);
        next.assign(sets, 0);
        used = 0;
    }
    static uint64_t mix(uint32_t r) {
        uint64_t x = r * 0x9E3779B97F4A7C15ull;
        return x ^ (x >> 29);
    }
    const uint8_t* find(uint32_t row) const {
        if (sets == 0) return nullptr;
        const uint64_t s = mix(row) % sets;
        for (uint32_t w = 0; w < WAYS; ++w)
            if (keys[s * WAYS + w] == row) return &data[(s * WAYS + w) * rb];
        return nullptr;
    }
    void insert(uint32_t row, const uint8_t* bytes) {
        if (sets == 0) return;
        const uint64_t s = mix(row) % sets;
        for (uint32_t w = 0; w < WAYS; ++w)
            if (keys[s * WAYS + w] == row) return;
        const uint32_t w = next[s];
        next[s] = (uint8_t) ((w + 1) % WAYS);
        if (keys[s * WAYS + w] == EMPTY) ++used;
        keys[s * WAYS + w] = row;
        std::memcpy(&data[(s * WAYS + w) * rb], bytes, rb);
    }
};

struct Use {
    uint32_t row;
    uint32_t in_page;      // byte offset of the row's bytes inside the page
    uint8_t* dst;
    uint32_t bytes;        // the whole row, or its part on this page when the row straddles two pages
};

struct Job {
    uint64_t offset = 0;   // aligned file offset of one page
    uint32_t ticket = 0;
    std::vector<Use> uses;
    double issued_us = 0;
    bool keepalive = false;// no rows and no ticket: it only keeps the SSD awake (`set_keepalive`)
};

struct TicketState {
    uint32_t pending = 0;  // jobs not yet completed
    std::vector<std::pair<uint32_t, uint8_t*>> split;  // rows read in two parts: cached from `dst` on collect
};

}  // namespace

// THREADING. One worker thread owns every DirectFile call: it submits queued jobs
// and reaps completions, so `issue` on the caller's thread only builds jobs and wakes it (the per-read call
// cost stays off the host loop). `mu` guards everything below except `file`, which only the worker touches
// (plus `wake`, which is thread-safe), and `done_gen`. The worker holds `mu` only for bookkeeping: it moves queued
// jobs into slots under it and submits them without it, so an `issue` or `collect` never waits out the submissions.
// A slot taken from `free_slots` belongs to the worker until it returns it there.
struct PleReader::Impl {
    DirectFile file;
    std::optional<platform::MappedFile> mapped;
    const uint8_t* mapped_data = nullptr;
    std::string ram_path;
    void* ram_region = nullptr;
    void* ram_mapping_base = nullptr;
    uint64_t ram_mapping_bytes = 0;
    platform::RegionBacking ram_backing = platform::RegionBacking::NormalPages;
    std::string ram_note;
    std::atomic<bool> ram_loaded{false};
    std::mutex ram_mu;
    bool ram_mode = false;
    bool locked = false;
    std::thread collapse_thread;   // gives a table filled on base pages its huge pages, off the load's path
    uint64_t table_offset = 0;
    uint64_t n_rows = 0;
    uint32_t row_bytes = ROW_BYTES;
    uint32_t max_inflight = 0;
    uint8_t* slab = nullptr;              // max_inflight slots of one page
    std::vector<uint32_t> free_slots;
    std::vector<Job> inflight;            // indexed by slot
    std::vector<Completion> delayed;      // completed but held back by fault injection
    std::deque<Job> queue;                // not yet submitted
    std::unordered_map<uint32_t, TicketState> tickets;
    uint32_t next_ticket = 1;
    RowCache cache;
    ReaderStats stats;
    size_t ring_pos = 0;
    double delay_us = 0;
    std::string error;
    // the keep-alive (`set_keepalive`), steady-clock microseconds; `keep_us` 0 = off
    double keep_us = 0;
    double keep_window_us = 0;
    double last_issue_us = 0;             // the last `issue`
    double last_read_us = 0;              // the last read that went out, rows or keep-alive
    uint64_t rng = 0x9E3779B97F4A7C15ull;

    bool stop = false;
    std::mutex mu;
    std::condition_variable cv_work;      // worker: there is something to submit
    std::condition_variable cv_done;      // collectors: a ticket may have completed
    std::atomic<uint64_t> done_gen{0};    // bumped with every cv_done signal, for collectors that spin
    std::thread worker;
    struct Sent {
        uint32_t slot;
        bool ok;
        double submit_us;
    };
    std::vector<Sent> sending;            // the worker's batch of slots being submitted

    uint8_t* slot_buf(uint32_t s) { return slab + (size_t) s * PAGE; }
    /// Tells collectors that a ticket may have completed or the reader failed (`mu` held or not).
    void signal_done() {
        done_gen.fetch_add(1, std::memory_order_release);
        cv_done.notify_all();
    }
    bool busy() const { return free_slots.size() < max_inflight || !delayed.empty(); }

    void cancel_queued() {
        for (const Job& job : queue) {
            auto it = tickets.find(job.ticket);
            if (it != tickets.end() && it->second.pending > 0) --it->second.pending;
        }
        queue.clear();
    }

    void record_latency(double us) {
        stats.read_us_sum += us;
        if (stats.read_us.size() < LATENCY_RING) stats.read_us.push_back((float) us);
        else stats.read_us[ring_pos++ % LATENCY_RING] = (float) us;
    }

    /// Moves queued jobs into free slots and submits them, holding `lk` (on `mu`) only to take the slots and to
    /// account for the outcome. After a read that cannot go out the reader fails and takes no more work; a
    /// keep-alive read that cannot go out only turns the keep-alive off.
    void submit_queued(std::unique_lock<std::mutex>& lk) {
        sending.clear();
        while (!queue.empty() && !free_slots.empty()) {
            const uint32_t s = free_slots.back();
            free_slots.pop_back();
            inflight[s] = std::move(queue.front());
            queue.pop_front();
            sending.push_back(Sent{s, false, 0.0});
        }
        if (sending.empty()) return;
        lk.unlock();
        std::string serr;
        bool row_failed = false;
        for (Sent& x : sending) {
            if (row_failed) break;                 // the rest stay unsent
            Job& j = inflight[x.slot];
            j.issued_us = now_us();
            std::string kerr;
            x.ok = file.submit(j.offset, slot_buf(x.slot), PAGE, x.slot, j.keepalive ? kerr : serr);
            x.submit_us = now_us() - j.issued_us;
            if (!x.ok && !j.keepalive) row_failed = true;
        }
        lk.lock();
        for (const Sent& x : sending) {
            Job& j = inflight[x.slot];
            if (x.ok) {
                last_read_us = std::max(last_read_us, j.issued_us);
                if (!j.keepalive) {                // a keep-alive read counts when it completes (`finish`)
                    stats.submit_us += x.submit_us;
                    ++stats.reads;
                }
                continue;
            }
            if (j.keepalive) {                     // no more of them: the SSD may sleep as before
                keep_us = 0;
                j.keepalive = false;
            } else {
                j.uses.clear();
                auto it = tickets.find(j.ticket);
                if (it != tickets.end() && it->second.pending > 0) --it->second.pending;
            }
            free_slots.push_back(x.slot);
        }
        sending.clear();
        if (row_failed) {
            if (error.empty()) error = serr.empty() ? "PleReader: submit failed" : serr;
            cancel_queued();
            signal_done();
        }
    }

    /// When the next keep-alive read is due, or < 0 when none is: it is off, the reader failed, or no rows
    /// were asked for within the window (then the SSD may sleep; the next `issue` re-arms it).
    double keepalive_due(double now) const {
        if (keep_us <= 0 || !error.empty() || last_issue_us <= 0 || now - last_issue_us > keep_window_us) return -1;
        return last_read_us + keep_us;
    }

    /// One page of the table, a different one each time, so the SSD really reads (not its controller's buffer).
    void queue_keepalive() {
        rng ^= rng << 13;
        rng ^= rng >> 7;
        rng ^= rng << 17;
        const uint64_t first = table_offset / PAGE, end = (table_offset + n_rows * (uint64_t) row_bytes) / PAGE;
        Job j;
        j.offset = (first + (end > first ? rng % (end - first) : 0)) * PAGE;
        j.keepalive = true;
        queue.push_back(std::move(j));
    }

    bool finish(const Completion& c) {
        const uint32_t s = (uint32_t) c.tag;
        if (s >= inflight.size()) {
            error = "PleReader: invalid table-read completion";
            cancel_queued();
            return false;
        }
        Job& j = inflight[s];
        if (j.keepalive) {                         // no rows: it counts once it is done, with how long it took;
            if (c.ok) {                            // a failed one turns the keep-alive off, not the reader
                ++stats.keepalive_reads;
                stats.keepalive_us_max = std::max(stats.keepalive_us_max, now_us() - j.issued_us);
            } else {
                keep_us = 0;
            }
            j.keepalive = false;
            free_slots.push_back(s);
            return true;
        }
        if (!c.ok) {
            error = "PleReader: a table read failed";
            cancel_queued();
            j.uses.clear();
            auto it = tickets.find(j.ticket);
            if (it != tickets.end() && it->second.pending > 0) --it->second.pending;
            free_slots.push_back(s);
            return false;
        }
        record_latency(now_us() - j.issued_us);
        stats.bytes += c.bytes;
        const uint8_t* buf = slot_buf(s);
        for (const Use& u : j.uses) {
            if (u.in_page + u.bytes > c.bytes) {
                error = "PleReader: short read inside the table";
                cancel_queued();
                j.uses.clear();
                auto it = tickets.find(j.ticket);
                if (it != tickets.end() && it->second.pending > 0) --it->second.pending;
                free_slots.push_back(s);
                return false;
            }
        }
        for (const Use& u : j.uses) {
            std::memcpy(u.dst, buf + u.in_page, u.bytes);
            if (u.bytes == row_bytes) cache.insert(u.row, buf + u.in_page);
        }
        auto it = tickets.find(j.ticket);
        if (it != tickets.end() && it->second.pending > 0) --it->second.pending;
        j.uses.clear();
        free_slots.push_back(s);
        return true;
    }

    /// Completions (or wake packets) just returned by `file.wait`, applying fault injection.
    bool process(const Completion* got, int n) {
        bool ok = true;
        for (int i = 0; i < n; ++i) {
            if (got[i].tag == DirectFile::WAKE_TAG) continue;
            if (got[i].tag >= inflight.size()) {
                error = "PleReader: invalid table-read completion";
                cancel_queued();
                ok = false;
                continue;
            }
            if (delay_us > 0 && now_us() - inflight[(uint32_t) got[i].tag].issued_us < delay_us) {
                delayed.push_back(got[i]);
                ++stats.late_injected;
                continue;
            }
            if (!finish(got[i])) ok = false;   // drain the rest of this batch so no completed slot is stranded
        }
        return ok;
    }

    bool release_delayed() {
        const double now = now_us();
        for (size_t i = 0; i < delayed.size();) {
            if (now - inflight[(uint32_t) delayed[i].tag].issued_us >= delay_us) {
                const Completion c = delayed[i];
                delayed.erase(delayed.begin() + (ptrdiff_t) i);
                if (!finish(c)) return false;
            } else {
                ++i;
            }
        }
        return true;
    }

    void worker_loop() {
        std::unique_lock<std::mutex> lk(mu);
        for (;;) {
            // Idle: wait for work. While rows are being asked for, the wait ends in time for a keep-alive read.
            while (!(stop || !queue.empty() || busy())) {
                const double now = now_us();
                const double due = keepalive_due(now);
                if (due < 0) cv_work.wait(lk);
                else if (now >= due) queue_keepalive();
                else cv_work.wait_for(lk, std::chrono::microseconds(std::max<int64_t>(1000, (int64_t) (due - now))));
            }
            if (stop && !busy()) break;
            if (error.empty()) submit_queued(lk);
            if (!delayed.empty()) {
                if (!release_delayed() && error.empty()) error = "PleReader: read failed";
                signal_done();
            }
            if (!error.empty()) {
                signal_done();
                if (!busy()) { cv_work.wait(lk, [&] { return stop; }); break; }
            }
            if (!busy()) { signal_done(); continue; }
            // Block in the port WITHOUT the lock, so `issue` can queue work; `issue` wakes us with a packet.
            int timeout = -1;
            double nap_us = 0.0;
            if (!delayed.empty()) {
                const double now = now_us();
                double earliest = delay_us;
                for (const Completion& c : delayed) {
                    const double rem = delay_us - (now - inflight[(uint32_t) c.tag].issued_us);
                    if (rem < earliest) earliest = rem;
                }
                if (earliest <= 0.0) timeout = 0;
                else if (earliest >= 1000.0) timeout = (int) std::min<double>(earliest / 1000.0, 1000.0);
                else { timeout = 0; nap_us = earliest; }
            }
            lk.unlock();
            Completion got[64];
            const int n = file.wait(got, 64, timeout);
            if (n == 0 && nap_us > 0.0)
                std::this_thread::sleep_for(std::chrono::microseconds(std::max<int64_t>(50, (int64_t) nap_us)));
            lk.lock();
            if (n < 0 || (timeout < 0 && n == 0)) {
                if (error.empty()) error = "PleReader: I/O wait ended with reads in flight";
                cancel_queued();
                for (uint32_t s = 0; s < max_inflight; ++s) {
                    Job& j = inflight[s];
                    if (!j.uses.empty()) {
                        auto it = tickets.find(j.ticket);
                        if (it != tickets.end()) it->second.pending = 0;
                        j.uses.clear();
                    }
                    j.keepalive = false;
                }
                delayed.clear();
                free_slots.clear();
                for (uint32_t s = max_inflight; s-- > 0;) free_slots.push_back(s);
                signal_done();
                continue;
            }
            if (!process(got, n) && error.empty()) error = "PleReader: read failed";
            signal_done();
        }
    }

    // Streams `bytes` starting at `offset` from `path` into `dst` (allocated by `platform::alloc_region`) in 16 MiB
    // chunks across up to 4 concurrent workers, using unbuffered I/O when offset and destination are block-aligned so
    // the OS page cache does not double-buffer the table alongside anonymous RAM while keeping enough queue depth to
    // saturate NVMe and cloud block storage. Falls back to buffered `pread_all` + `advise_dontneed` for unaligned
    // offsets, tail bytes, or filesystems that refuse O_DIRECT.
    static bool read_table_into_region(const std::string& path, uint64_t offset, uint8_t* dst, uint64_t bytes,
                                       core::LoadProgress& prog, bool& used_direct, std::string& err) {
        used_direct = false;
        if (bytes == 0) return true;
        constexpr uint64_t kAlign = DirectFile::alignment();
        constexpr uint64_t kChunk = 16ull << 20;   // whole multiple of both 4 KiB direct blocks and 2 MiB huge pages
        constexpr uint64_t kMaxWorkers = 4;        // 64 MiB in flight: keeps NVMe / cloud block queues fed
        struct FdGuard {
            int fd = -1;
            ~FdGuard() {
                if (fd >= 0) platform::close_fd(fd);
            }
        };
        FdGuard ufd, bfd;
        bfd.fd = platform::open_fd_utf8(path);
        if (bfd.fd < 0) {
            err = "PleReader: cannot open " + path + " for RAM staging";
            return false;
        }
        const bool align_ok = (offset % kAlign) == 0 && (reinterpret_cast<uintptr_t>(dst) & (kAlign - 1)) == 0;
        const uint64_t bulk_bytes = align_ok ? (bytes / kAlign * kAlign) : bytes;
        const uint64_t tail_bytes = bytes - bulk_bytes;
        if (align_ok && bulk_bytes >= kAlign) ufd.fd = platform::open_unbuffered(path);

        const uint64_t n_chunks = (bulk_bytes + kChunk - 1) / kChunk;
        std::atomic<uint64_t> next_chunk{0};
        std::atomic<bool> direct_ok{ufd.fd >= 0};
        std::atomic<bool> any_direct{false};
        std::atomic<bool> failed{false};

        auto run_worker = [&]() {
            for (;;) {
                if (failed.load(std::memory_order_relaxed)) break;
                const uint64_t c = next_chunk.fetch_add(1, std::memory_order_relaxed);
                if (c >= n_chunks) break;
                const uint64_t pos = c * kChunk;
                const uint64_t step = std::min(kChunk, bulk_bytes - pos);
                bool ok = false;
                if (direct_ok.load(std::memory_order_acquire)) {
                    if (platform::pread_all(ufd.fd, dst + pos, step, offset + pos)) {
                        any_direct.store(true, std::memory_order_relaxed);
                        ok = true;
                    } else {
                        // Some filesystems accept O_DIRECT open but reject aligned pread (e.g. EINVAL); finish buffered.
                        direct_ok.store(false, std::memory_order_release);
                    }
                }
                if (!ok) {
                    if (!platform::pread_all(bfd.fd, dst + pos, step, offset + pos)) {
                        failed.store(true, std::memory_order_release);
                        break;
                    }
                    platform::advise_dontneed(bfd.fd, offset + pos, step);
                }
                prog.add(step);
            }
        };

        if (n_chunks > 0) {
            const unsigned hw = std::thread::hardware_concurrency();
            const uint64_t n_workers = std::min<uint64_t>({kMaxWorkers, n_chunks, hw > 0 ? (uint64_t) hw : 1ull});
            std::vector<std::thread> workers;
            workers.reserve(n_workers > 1 ? (size_t) (n_workers - 1) : 0);
            for (uint64_t w = 1; w < n_workers; ++w) workers.emplace_back(run_worker);
            run_worker();
            for (std::thread& t : workers) t.join();
        }
        if (failed.load(std::memory_order_acquire)) {
            err = "PleReader: reading table into RAM failed (" + path + ")";
            return false;
        }
        if (tail_bytes > 0) {
            if (!platform::pread_all(bfd.fd, dst + bulk_bytes, tail_bytes, offset + bulk_bytes)) {
                err = "PleReader: reading table into RAM failed (" + path + ")";
                return false;
            }
            platform::advise_dontneed(bfd.fd, offset + bulk_bytes, tail_bytes);
            prog.add(tail_bytes);
        }
        used_direct = any_direct.load(std::memory_order_relaxed);
        return true;
    }

    // Populates the RAM table on first use (into anonymous THP/large-page memory, falling back to a read-only file
    // mapping if allocation fails) and, when `lock_pages` is true, locks its pages afterwards so Linux THP PMDs are
    // already faulted in before mlock() sets VM_LOCKED.
    void stage_or_lock_ram(bool lock_pages) {
        std::lock_guard<std::mutex> rlk(ram_mu);
        if (!ram_mode) return;
        const uint64_t need = n_rows * (uint64_t) row_bytes;
        if (need == 0) {
            ram_loaded.store(true, std::memory_order_release);
            return;
        }

        if (!ram_loaded.load(std::memory_order_acquire)) {
            {
                std::lock_guard<std::mutex> lk(mu);
                if (!error.empty()) return;
            }
            platform::RegionBacking backing = platform::RegionBacking::NormalPages;
            std::string note;
            void* map_base = nullptr;
            uint64_t map_bytes = 0;
            void* p = platform::alloc_region(need, backing, note, "", 0, map_base, map_bytes);
            if (p != nullptr) {
                core::LoadProgress prog("ngram", need);
                bool used_direct = false;
                std::string rerr;
                const bool ok = read_table_into_region(ram_path, table_offset, static_cast<uint8_t*>(p), need, prog,
                                                       used_direct, rerr);
                prog.finish();
                if (!ok) {
                    platform::free_region(map_base, map_bytes);
                    basalt::log::error("basalt", "%s", rerr.c_str());
                    std::lock_guard<std::mutex> lk(mu);
                    error = std::move(rerr);
                    return;
                }
                ram_region = p;
                ram_mapping_base = map_base;
                ram_mapping_bytes = map_bytes;
                ram_backing = backing;
                ram_note = note;
                mapped_data = static_cast<const uint8_t*>(p);
                ram_loaded.store(true, std::memory_order_release);
                basalt::log::info("basalt", "PLE table %.2f GiB staged in anonymous RAM (%s, %s)",
                                  (double) need / (double) (1ull << 30), note.c_str(),
                                  used_direct ? "unbuffered" : "buffered");
            } else {
                basalt::log::warn("basalt", "PLE table anonymous allocation failed (%s): falling back to file mapping",
                                  note.c_str());
                std::string merr;
                std::optional<platform::MappedFile> mf = platform::MappedFile::open_ro(ram_path, &merr);
                if (!mf) {
                    basalt::log::error("basalt", "%s", merr.c_str());
                    std::lock_guard<std::mutex> lk(mu);
                    error = std::move(merr);
                    return;
                }
                if (table_offset > mf->size() || need > mf->size() - table_offset) {
                    const std::string oob = "PleReader: the table extends past the end of " + ram_path;
                    basalt::log::error("basalt", "%s", oob.c_str());
                    std::lock_guard<std::mutex> lk(mu);
                    error = oob;
                    return;
                }
                mapped = std::move(*mf);
                mapped_data = mapped->data() + table_offset;
                ram_note = "file mapping fallback (" + note + ")";
                ram_loaded.store(true, std::memory_order_release);
            }
        }

        if (!lock_pages || locked) return;

        if (ram_region != nullptr) {
            if (ram_backing == platform::RegionBacking::LargePages) {
                // MAP_HUGETLB / MEM_LARGE_PAGES allocations are already non-pageable and pinned in RAM.
                locked = true;
                return;
            }
            const uint64_t span = ram_mapping_bytes ? ram_mapping_bytes : need;
            const platform::LockResult lr = platform::lock_resident(ram_region, span);
            locked = lr.ok && lr.locked_bytes >= span;
            if (!locked) {
                basalt::log::warn("basalt", "PLE table lock incomplete (%s): anonymous pages remain resident but unlocked",
                                  lr.note.c_str());
            }
            // The fill ran on base pages when the kernel's defrag policy would have stalled it on compaction; every
            // token's row gathers read this table, so the pages are collapsed once it is in, while the engine starts.
            if (platform::hugepage_hint_withheld()) {
                void* region = ram_region;
                collapse_thread = std::thread([region, span] {
                    const auto t0 = std::chrono::steady_clock::now();
                    const platform::Collapse c = platform::collapse_hugepages(region, span);
                    const double s = std::chrono::duration<double>(std::chrono::steady_clock::now() - t0).count();
                    basalt::log::info("basalt", "PLE table %s (%.1f s)",
                                      c == platform::Collapse::Done       ? "collapsed into transparent huge pages"
                                      : c == platform::Collapse::Deferred ? "left to khugepaged for huge pages"
                                                                          : "stays on base pages (the kernel refused)",
                                      s);
                });
            }
            return;
        }

        if (mapped.has_value() && mapped_data != nullptr) {
            const uint64_t page = platform::system_page_size() ? platform::system_page_size() : (uint64_t) PAGE;
            const uintptr_t a0 = (uintptr_t) mapped_data & ~(uintptr_t) (page - 1);
            const uintptr_t a1 = (uintptr_t) mapped_data + (uintptr_t) need;
            const uint64_t span = (uint64_t) (a1 - a0);
            // Lock the mapped table's pages in RAM; where the OS refuses (low ulimit -l or working-set quota), touch
            // every page so the table lands in the OS page cache ahead of the first request.
            core::LoadProgress prog("ngram", span);
            uint64_t reported = 0;
            const platform::LockResult lr = platform::lock_view(
                (void*) a0, span, [&](uint64_t done) { prog.add(done - reported); reported = done; });
            locked = lr.ok && lr.locked_bytes >= span;
            if (!locked) {
                basalt::log::warn("basalt", "PLE table lock incomplete (%s): touching its pages instead", lr.note.c_str());
                volatile uint32_t sink = 0;
                for (uintptr_t p = a0 + (uintptr_t) reported; p < a1; p += page) {
                    sink = sink + *(const volatile uint8_t*) p;
                    if (((p - a0) & ((256u << 20) - 1)) == 0) {
                        const uint64_t pos = (uint64_t) (p - a0);
                        if (pos > reported) { prog.add(pos - reported); reported = pos; }
                    }
                }
                (void) sink;
            }
            prog.finish();
        }
    }
};

PleReader::PleReader() : impl_(new Impl) {}
PleReader::~PleReader() {
    close();
    delete impl_;
}

bool PleReader::open(const std::string& path, uint64_t table_offset, uint64_t n_rows, uint32_t max_inflight,
                     uint64_t cache_rows, std::string& err, uint32_t row_bytes) {
    close();
    if (max_inflight == 0 || max_inflight > 1024) { err = "PleReader: max_inflight must be 1..1024"; return false; }
    if (row_bytes == 0 || row_bytes > PAGE) { err = "PleReader: row_bytes must be 1..4096"; return false; }
    // the table is a section of the model file, which the expert source maps and the loaders read
    if (!impl_->file.open(path, err, 0, /*mapped_elsewhere=*/true)) return false;
    impl_->row_bytes = row_bytes;
    const uint64_t fsize = impl_->file.size();
    if (table_offset > fsize || n_rows > (fsize - table_offset) / (uint64_t) row_bytes) {
        err = "PleReader: the table extends past the end of " + path;
        close();
        return false;
    }
    impl_->table_offset = table_offset;
    impl_->n_rows = n_rows;
    impl_->max_inflight = max_inflight;
    impl_->slab = (uint8_t*) DirectFile::alloc_aligned((size_t) max_inflight * PAGE);
    if (impl_->slab == nullptr) { err = "PleReader: cannot allocate read buffers"; close(); return false; }
    impl_->inflight.assign(max_inflight, Job{});
    impl_->free_slots.clear();
    for (uint32_t s = max_inflight; s-- > 0;) impl_->free_slots.push_back(s);
    impl_->cache.init(cache_rows, row_bytes);
    impl_->error.clear();
    impl_->keep_us = 0;
    impl_->last_issue_us = impl_->last_read_us = 0;
    impl_->rng = 0x9E3779B97F4A7C15ull ^ (uint64_t) now_us();
    if (impl_->rng == 0) impl_->rng = 1;
    reset_stats();
    impl_->stop = false;
    {
        try {
            Impl* m = impl_;   // the worker keeps its own state when the reader is swapped
            impl_->worker = std::thread([m] { m->worker_loop(); });
        } catch (const std::exception& e) {
            err = std::string("PleReader: cannot create I/O worker: ") + e.what();
            close();
            return false;
        } catch (...) {
            err = "PleReader: cannot create I/O worker";
            close();
            return false;
        }
    }
    return true;
}

bool PleReader::open_ram(const std::string& path, uint64_t table_offset, uint64_t n_rows, std::string& err,
                         uint32_t row_bytes, bool lock) {
    close();
    if (row_bytes == 0 || row_bytes > PAGE) { err = "PleReader: row_bytes must be 1..4096"; return false; }
    if (n_rows > UINT64_MAX / (uint64_t) row_bytes) {
        err = "PleReader: the table extends past the end of " + path;
        return false;
    }
    const uint64_t need = n_rows * (uint64_t) row_bytes;
    uint64_t fsize = 0;
    if (!platform::file_size(path, fsize)) {
        err = "PleReader: cannot stat " + path;
        return false;
    }
    if (table_offset > fsize || need > fsize - table_offset) {
        err = "PleReader: the table extends past the end of " + path;
        return false;
    }
    const int probe_fd = platform::open_fd_utf8(path);
    if (probe_fd < 0) {
        err = "PleReader: cannot open " + path;
        return false;
    }
    platform::close_fd(probe_fd);

    Impl& m = *impl_;
    m.ram_path = path;
    m.mapped_data = nullptr;
    m.table_offset = table_offset;
    m.n_rows = n_rows;
    m.row_bytes = row_bytes;
    m.ram_mode = true;
    m.locked = false;
    m.ram_loaded.store(need == 0, std::memory_order_release);
    m.error.clear();
    reset_stats();
    if (lock) {
        lock_ram();
        std::string lerr;
        {
            std::lock_guard<std::mutex> lk(m.mu);
            lerr = m.error;
        }
        if (!lerr.empty()) {
            err = std::move(lerr);
            close();
            return false;
        }
    }
    return true;
}

void PleReader::lock_ram() {
    impl_->stage_or_lock_ram(/*lock_pages=*/true);
}

void PleReader::swap(PleReader& other) noexcept { std::swap(impl_, other.impl_); }

void PleReader::close() {
    Impl& m = *impl_;
    if (m.collapse_thread.joinable()) m.collapse_thread.join();   // before the table is released
    if (m.worker.joinable()) {
        {
            std::lock_guard<std::mutex> lk(m.mu);
            m.stop = true;
            m.queue.clear();                       // unsubmitted work is dropped; in-flight reads still drain
        }
        m.cv_work.notify_all();
        m.file.wake();
        m.worker.join();
    }
    // Outstanding reads must finish before their buffers are released (caller-thread mode, or a worker that
    // stopped on an error).
    if (m.file.is_open()) {
        while (m.free_slots.size() < m.max_inflight) {
            Completion c[64];
            const int n = m.file.wait(c, 64, -1);
            if (n == 0) break;
            for (int i = 0; i < n; ++i)
                if (c[i].tag != DirectFile::WAKE_TAG) m.free_slots.push_back((uint32_t) c[i].tag);
        }
    }
    m.file.close();
    {
        std::lock_guard<std::mutex> rlk(m.ram_mu);
        m.ram_loaded.store(false, std::memory_order_release);
        if (m.ram_mapping_base != nullptr) platform::free_region(m.ram_mapping_base, m.ram_mapping_bytes);
        m.ram_region = nullptr;
        m.ram_mapping_base = nullptr;
        m.ram_mapping_bytes = 0;
        m.ram_backing = platform::RegionBacking::NormalPages;
        m.ram_path.clear();
        m.ram_note.clear();
        m.mapped.reset();
        m.mapped_data = nullptr;
        m.ram_mode = false;
        m.locked = false;
    }
    m.n_rows = 0;
    DirectFile::free_aligned(m.slab);
    m.slab = nullptr;
    m.queue.clear();
    m.tickets.clear();
    m.delayed.clear();
    m.inflight.clear();
    m.free_slots.clear();
    m.max_inflight = 0;   // a later open that fails before its reads are set up has none to drain
    m.cache.init(0);
    m.stop = false;
    m.keep_us = 0;
    m.last_issue_us = m.last_read_us = 0;
}

bool PleReader::is_open() const { return impl_->ram_mode || impl_->file.is_open(); }
uint32_t PleReader::row_bytes() const { return impl_->row_bytes; }
bool PleReader::locked() const { return impl_->locked; }
bool PleReader::ram_staged() const {
    return impl_->ram_mode && impl_->ram_loaded.load(std::memory_order_acquire) && impl_->ram_region != nullptr;
}
const uint8_t* PleReader::ram_data() const {
    return impl_->ram_mode && impl_->ram_loaded.load(std::memory_order_acquire) ? impl_->mapped_data : nullptr;
}
uint64_t PleReader::ram_bytes() const { return impl_->ram_mode ? impl_->n_rows * (uint64_t) impl_->row_bytes : 0; }

void prefetch_mapped_rows(const uint8_t* base, uint64_t n_rows, uint32_t row_bytes, const uint32_t* rows, size_t count) {
    if (base == nullptr || rows == nullptr || row_bytes == 0 || count == 0) return;
    constexpr size_t kBatch = 256;
    const void* addrs[kBatch];
    uint64_t sizes[kBatch];
    size_t m = 0;
    for (size_t i = 0; i < count; ++i) {
        if (rows[i] >= n_rows) continue;
        addrs[m] = base + (uint64_t) rows[i] * row_bytes;
        sizes[m] = row_bytes;
        if (++m == kBatch) {
            platform::advise_willneed(addrs, sizes, m);
            m = 0;
        }
    }
    if (m > 0) platform::advise_willneed(addrs, sizes, m);
}

PleReader::Ticket PleReader::issue(const uint32_t* rows, size_t n, uint8_t* out_raw) {
    Impl& m = *impl_;
    if (m.ram_mode) {
        if (!m.ram_loaded.load(std::memory_order_acquire)) m.stage_or_lock_ram(/*lock_pages=*/false);
        const uint32_t rb = m.row_bytes;
        const uint64_t nr = m.n_rows;
        const uint8_t* base = m.mapped_data;
        const bool ok_data = nr == 0 || base != nullptr;
        if (ok_data) {
            const bool need_prefetch = m.mapped.has_value() && !m.locked;
            constexpr size_t kStep = 256;
            for (size_t i0 = 0; i0 < n; i0 += kStep) {
                const size_t k = std::min(kStep, n - i0);
                if (need_prefetch) prefetch_mapped_rows(base, nr, rb, rows + i0, k);
                for (size_t j = 0; j < k; ++j) {
                    const size_t i = i0 + j;
                    uint8_t* dst = out_raw + i * rb;
                    if (rows[i] >= nr) std::memset(dst, 0, rb);
                    else std::memcpy(dst, base + (uint64_t) rows[i] * rb, rb);
                }
            }
        }
        std::lock_guard<std::mutex> lk(m.mu);
        const uint32_t id = m.next_ticket++;
        if (m.next_ticket == 0) m.next_ticket = 1;
        m.stats.requests += n;
        m.tickets[id].pending = 0;
        return Ticket{id};
    }
    // A row the cache misses, by the page it starts on.
    struct Miss {
        uint64_t first;
        uint32_t in_page;
        uint32_t row;
        uint8_t* dst;
    };
    std::vector<Miss> miss;
    std::unique_lock<std::mutex> lk(m.mu);
    const uint32_t id = m.next_ticket++;
    if (m.next_ticket == 0) m.next_ticket = 1;
    const double now = now_us();
    const bool rearm = m.keep_us > 0 && (m.last_issue_us <= 0 || now - m.last_issue_us > m.keep_window_us);
    m.last_issue_us = now;
    const uint32_t rb = m.row_bytes;
    for (size_t i = 0; i < n; ++i) {
        uint8_t* dst = out_raw + i * rb;
        ++m.stats.requests;
        if (rows[i] >= m.n_rows) {
            std::memset(dst, 0, rb);
            continue;
        }
        if (const uint8_t* hit = m.cache.find(rows[i])) {
            std::memcpy(dst, hit, rb);
            ++m.stats.cache_hits;
            continue;
        }
        const uint64_t at = m.table_offset + (uint64_t) rows[i] * rb;
        const uint64_t first = at / PAGE * PAGE;
        miss.push_back(Miss{first, (uint32_t) (at - first), rows[i], dst});
    }
    if (miss.empty()) {
        m.tickets[id].pending = 0;
        lk.unlock();
        if (rearm) m.cv_work.notify_one();   // the keep-alive had lapsed: start it again
        return Ticket{id};
    }
    // the ticket is known before its reads are planned; it completes once every page it counts is read
    m.tickets[id].pending = 1;
    lk.unlock();
    // Expand every missed row into its 1 (or 2, when straddling a 4 KiB boundary) page slices, then sort and group
    // by page offset so any second page of a straddling row coalesces with rows starting on that same page.
    struct Part {
        uint64_t page;
        Use use;
    };
    std::vector<Part> parts;
    parts.reserve(miss.size() + miss.size() / 16 + 1);
    std::vector<std::pair<uint32_t, uint8_t*>> split;
    for (const Miss& x : miss) {
        const uint32_t head_bytes = std::min(rb, PAGE - x.in_page);
        parts.push_back(Part{x.first, Use{x.row, x.in_page, x.dst, head_bytes}});
        if (head_bytes < rb) {
            parts.push_back(Part{x.first + PAGE, Use{x.row, 0, x.dst + head_bytes, rb - head_bytes}});
            split.emplace_back(x.row, x.dst);
        }
    }
    std::stable_sort(parts.begin(), parts.end(), [](const Part& a, const Part& b) { return a.page < b.page; });
    std::vector<uint32_t> start;          // the first entry of `parts` for each unique page, then the end
    start.reserve(parts.size() + 1);
    for (size_t i = 0; i < parts.size(); ++i)
        if (i == 0 || parts[i].page != parts[i - 1].page) start.push_back((uint32_t) i);
    const size_t pages = start.size();
    start.push_back((uint32_t) parts.size());
    // The reads go out in a pseudo-random order over the whole request: a drive serves scattered pages faster
    // than one ascending sweep, and two adjacent pages read together stall each other. The order depends only
    // on the page count (fixed-seed Fisher-Yates); every row still lands at its own `dst`.
    std::vector<uint32_t> order(pages);
    for (size_t i = 0; i < pages; ++i) order[i] = (uint32_t) i;
    uint64_t seed = 0x9E3779B97F4A7C15ull;
    for (size_t i = pages; i > 1; --i) {
        seed += 0x9E3779B97F4A7C15ull;
        uint64_t z = seed;
        z = (z ^ (z >> 30)) * 0xBF58476D1CE4E5B9ull;
        z = (z ^ (z >> 27)) * 0x94D049BB133111EBull;
        z ^= z >> 31;
        std::swap(order[i - 1], order[(size_t) (z % i)]);
    }
    // Planned reads go to the worker in batches while the rest are planned, so the drive starts at once.
    constexpr size_t kBatch = 1024;
    std::vector<Job> jobs;
    jobs.reserve(std::min(pages, kBatch));
    bool first_batch = true;
    const uint64_t dedup = parts.size() - pages;
    auto flush = [&](bool last) {
        lk.lock();
        TicketState& ts = m.tickets[id];
        if (first_batch) {
            ts.pending = (uint32_t) pages;
            ts.split = std::move(split);
            m.stats.dedup_rows += dedup;
        }
        first_batch = false;
        // after a read failed the reader takes no more work: these pages count as done (collect reports it)
        const bool failed = !m.error.empty();
        if (failed) ts.pending -= std::min<uint32_t>(ts.pending, (uint32_t) jobs.size());
        else for (Job& j : jobs) m.queue.push_back(std::move(j));
        const bool any = !failed && !jobs.empty();
        if (failed) m.signal_done();
        jobs.clear();
        lk.unlock();
        if (any) {
            m.cv_work.notify_one();
            m.file.wake();                         // in case the worker is blocked in the port
        } else if (last && pages == 0) {
            m.signal_done();
        }
    };
    for (size_t p = 0; p < pages; ++p) {
        if (jobs.size() == kBatch) flush(false);
        const uint32_t a = start[order[p]], b = start[order[p] + 1];
        Job j;
        j.ticket = id;
        j.offset = parts[a].page;
        j.uses.reserve(b - a);
        for (uint32_t i = a; i < b; ++i) j.uses.push_back(parts[i].use);
        jobs.push_back(std::move(j));
    }
    flush(true);
    return Ticket{id};
}

bool PleReader::ready(Ticket t) const {
    Impl& m = *impl_;
    std::lock_guard<std::mutex> lk(m.mu);
    const auto it = m.tickets.find(t.id);
    return it == m.tickets.end() || it->second.pending == 0 || !m.error.empty();
}

bool PleReader::collect(Ticket t, std::string& err) {
    Impl& m = *impl_;
    const double start = now_us();
    std::unique_lock<std::mutex> lk(m.mu);
    auto it = m.tickets.find(t.id);
    if (it == m.tickets.end()) { err = "PleReader: unknown ticket"; return false; }
    const auto done = [&] {
        const auto current = m.tickets.find(t.id);
        return current == m.tickets.end() || current->second.pending == 0;
    };
    // Spin before sleeping: a decode ticket completes within a few page reads, and a thread woken from the
    // condition variable resumes late and often on another core. The lock is only taken when the worker signals.
    if (!done()) {
        core::SpinWait spin;
        while (!done() && now_us() - start < COLLECT_SPIN_US) {
            const uint64_t gen = m.done_gen.load(std::memory_order_acquire);
            lk.unlock();
            while (m.done_gen.load(std::memory_order_acquire) == gen && now_us() - start < COLLECT_SPIN_US) spin();
            lk.lock();
        }
        m.cv_done.wait(lk, done);
    }
    it = m.tickets.find(t.id);
    if (it == m.tickets.end()) { err = "PleReader: unknown ticket"; return false; }
    if (!m.error.empty()) {   // the ticket's reads are done: it goes, as on success
        err = m.error;
        m.tickets.erase(it);
        return false;
    }
    for (const auto& [row, dst] : it->second.split) m.cache.insert(row, dst);
    m.stats.wait_us += now_us() - start;
    m.tickets.erase(it);
    return true;
}

void PleReader::set_keepalive(double period_ms, double window_s) {
    Impl& m = *impl_;
    if (m.ram_mode) return;
    {
        std::lock_guard<std::mutex> lk(m.mu);
        m.keep_us = period_ms > 0 ? period_ms * 1000.0 : 0.0;
        m.keep_window_us = window_s > 0 ? window_s * 1e6 : 0.0;
        // The window starts now, so the first request after load finds the SSD awake too.
        if (m.keep_us > 0 && m.last_issue_us <= 0) m.last_issue_us = now_us();
    }
    m.cv_work.notify_all();
}

void PleReader::rearm_keepalive() {
    Impl& m = *impl_;
    if (m.ram_mode) return;
    {
        std::lock_guard<std::mutex> lk(m.mu);
        if (m.keep_us > 0) m.last_issue_us = now_us();
    }
    m.cv_work.notify_all();
}

void PleReader::set_injected_delay_us(double delay_us) {
    std::lock_guard<std::mutex> lk(impl_->mu);
    impl_->delay_us = delay_us < 0 ? 0 : delay_us;
}
const ReaderStats& PleReader::stats() const { return impl_->stats; }
ReaderStats PleReader::snapshot() const {
    Impl& m = *impl_;
    std::lock_guard<std::mutex> lk(m.mu);
    return m.stats;
}
void PleReader::reset_stats() {
    Impl& m = *impl_;
    std::lock_guard<std::mutex> lk(m.mu);          // the worker may be counting a keep-alive read
    m.stats = ReaderStats{};
    m.ring_pos = 0;
}
uint64_t PleReader::cache_capacity() const { return impl_->cache.sets * WAYS; }
uint64_t PleReader::cache_size() const { return impl_->cache.used; }

}  // namespace basalt::ngram
