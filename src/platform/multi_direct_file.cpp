// src/platform/multi_direct_file.cpp - multi-drive JSWQ unbuffered async file reader.
#include "basalt/platform/multi_direct_file.hpp"

#include <algorithm>
#include <atomic>
#include "basalt/platform/clock.hpp"
#include <condition_variable>
#include <deque>
#include <limits>
#include <memory>
#include <mutex>
#include <thread>
#include <unordered_map>
#include <utility>

namespace basalt::platform {
namespace {

constexpr uint64_t kAlign = DirectFile::alignment();

bool aligned_range(uint64_t off, uint64_t len) {
    return len > 0 && (off % kAlign) == 0 && (len % kAlign) == 0 && off <= UINT64_MAX - len;
}

bool valid_extents(const std::vector<DriveExtent>& extents, uint64_t file_size, std::string& err) {
    uint64_t prev_end = 0;
    for (size_t i = 0; i < extents.size(); ++i) {
        const DriveExtent& e = extents[i];
        if (!aligned_range(e.logical_offset, e.length) || !aligned_range(e.local_offset, e.length)) {
            err = "MultiDirectFile: extent is not sector-aligned";
            return false;
        }
        if (i > 0 && e.logical_offset < prev_end) {
            err = "MultiDirectFile: extents must be sorted and non-overlapping";
            return false;
        }
        if (e.local_offset + e.length > file_size) {
            err = "MultiDirectFile: extent lies past end of backing file";
            return false;
        }
        prev_end = e.logical_offset + e.length;
    }
    return true;
}

}  // namespace

// ------------------------------------------------------------------------------------------------ JswqScheduler

JswqScheduler::JswqScheduler(size_t drive_count, double initial_bw_bps) {
    reset(drive_count, initial_bw_bps);
}

void JswqScheduler::reset(size_t drive_count, double initial_bw_bps) {
    const double bw = std::clamp(initial_bw_bps, kMinBwBps, kMaxBwBps);
    drives_.assign(drive_count, State{});
    for (State& s : drives_) s.bw_bps = bw;
}

int JswqScheduler::select(const int* candidates, size_t count, uint32_t length) const {
    if (candidates == nullptr || count == 0) return -1;
    int best = -1;
    double best_score = std::numeric_limits<double>::infinity();
    for (size_t i = 0; i < count; ++i) {
        const int d = candidates[i];
        if (d < 0 || (size_t) d >= drives_.size()) continue;
        const State& s = drives_[(size_t) d];
        const double bw = std::max(s.bw_bps, kMinBwBps);
        const double score = static_cast<double>(s.in_flight_bytes + (uint64_t) length) / bw;
        if (best < 0 || score < best_score || (score == best_score && d < best)) {
            best = d;
            best_score = score;
        }
    }
    return best;
}

void JswqScheduler::on_submit(int drive, uint32_t length, double now) {
    if (drive < 0 || (size_t) drive >= drives_.size()) return;
    State& s = drives_[(size_t) drive];
    if (!s.busy) {
        s.busy = true;
        s.last_ts_us = now;
    }
    s.in_flight_bytes += length;
}

void JswqScheduler::on_complete(int drive, uint32_t submitted_length, uint32_t bytes_transferred, double now, bool ok) {
    if (drive < 0 || (size_t) drive >= drives_.size()) return;
    State& s = drives_[(size_t) drive];
    s.in_flight_bytes = s.in_flight_bytes >= submitted_length ? s.in_flight_bytes - submitted_length : 0;
    const bool idle = s.in_flight_bytes == 0;
    if (ok) {
        if (s.busy && now > s.last_ts_us) s.window_active_us += (now - s.last_ts_us);
        s.last_ts_us = now;
        ++s.reads;
        s.bytes += bytes_transferred;
        s.window_bytes += bytes_transferred;
        if (s.window_bytes > 0 && s.window_active_us >= kWindowUs) {
            const double dt_s = s.window_active_us * 1e-6;
            const double inst_bw = std::clamp(static_cast<double>(s.window_bytes) / dt_s, kMinBwBps, kMaxBwBps);
            s.bw_bps = s.samples == 0 ? inst_bw : (1.0 - kEmaAlpha) * s.bw_bps + kEmaAlpha * inst_bw;
            ++s.samples;
            s.window_bytes = 0;
            s.window_active_us = 0.0;
        }
        if (idle) s.busy = false;
    } else {
        ++s.errors;
        // failures inside one window count once: the reads queued on a drive tend to fail together
        if (s.errors == 1 || now - s.last_demote_us >= kWindowUs) {
            s.bw_bps = std::max(s.bw_bps * 0.5, kMinBwBps);
            s.last_demote_us = now;
        }
        if (idle) s.busy = false;
    }
}

DriveStats JswqScheduler::stats(int drive) const {
    if (drive < 0 || (size_t) drive >= drives_.size()) return {};
    const State& s = drives_[(size_t) drive];
    return DriveStats{s.reads, s.bytes, s.errors, s.in_flight_bytes, s.bw_bps};
}

// ------------------------------------------------------------------------------------------------ MultiDirectFile

struct MultiDirectFile::Impl {
    struct Drive {
        DirectFile file;
        bool is_primary = false;
        bool full_coverage = true;
        uint64_t logical_base = 0;
        uint64_t local_base = 0;
        uint64_t coverage_bytes = 0;
        std::vector<DriveExtent> extents;
        std::mutex inbox_mu;
        std::vector<ReadRequest> inbox;
        bool wake_pending = false;
        std::thread worker;

        bool resolve(uint64_t logical_offset, uint32_t length, uint64_t& local_offset) const {
            if (length == 0 || logical_offset > UINT64_MAX - length) return false;
            if (full_coverage) {
                if (logical_offset < logical_base) return false;
                const uint64_t rel = logical_offset - logical_base;
                if (coverage_bytes > 0) {
                    if (is_primary) {
                        // Allow a short read at the final aligned page on the primary file, matching DirectFile.
                        if (rel >= coverage_bytes) return false;
                    } else {
                        if (rel > coverage_bytes || (uint64_t) length > coverage_bytes - rel) return false;
                    }
                }
                if (rel > UINT64_MAX - local_base) return false;
                local_offset = local_base + rel;
                return true;
            }
            if (extents.empty()) return false;
            auto it = std::upper_bound(
                extents.begin(), extents.end(), logical_offset,
                [](uint64_t off, const DriveExtent& e) { return off < e.logical_offset; });
            if (it == extents.begin()) return false;
            --it;
            const uint64_t rel = logical_offset - it->logical_offset;
            if (rel > it->length || (uint64_t) length > it->length - rel) return false;
            local_offset = it->local_offset + rel;
            return true;
        }
    };

    struct InflightMeta {
        uint64_t user_tag = 0;
        uint32_t submitted_length = 0;
        int drive = 0;
    };

    std::vector<std::unique_ptr<Drive>> drives;
    bool direct_passthrough = false;
    bool open_state = false;

    mutable std::mutex mu;
    std::condition_variable cv;
    JswqScheduler sched;
    uint64_t next_id = 1;
    std::unordered_map<uint64_t, InflightMeta> inflight;
    std::deque<Completion> ready;
    std::atomic<bool> stop{false};
    bool failed = false;   // a drive's wait failed: wait() says so once `ready` is empty (under mu)

    // Single owner thread per DirectFile: submits queued ReadRequests and reaps completions on the same thread so
    // non-synchronized backends (such as Linux io_uring) never face concurrent submit() and wait() calls.
    void worker_loop(int drive_idx) {
        Drive& drv = *drives[(size_t) drive_idx];
        Completion buf[64];
        std::vector<ReadRequest> pending;
        pending.reserve(64);
        while (!stop.load(std::memory_order_acquire)) {
            pending.clear();
            {
                std::lock_guard<std::mutex> ilk(drv.inbox_mu);
                if (!drv.inbox.empty()) pending.swap(drv.inbox);
                drv.wake_pending = false;
            }
            if (!pending.empty()) {
                std::string sub_err;
                const size_t accepted = drv.file.submit_batch(pending.data(), pending.size(), sub_err);
                if (accepted < pending.size()) {
                    const double now = now_us();
                    bool pushed = false;
                    {
                        std::lock_guard<std::mutex> lk(mu);
                        for (size_t i = accepted; i < pending.size(); ++i) {
                            auto it = inflight.find(pending[i].tag);
                            if (it == inflight.end()) continue;
                            const InflightMeta meta = it->second;
                            inflight.erase(it);
                            sched.on_complete(meta.drive, meta.submitted_length, 0, now, false);
                            ready.push_back(Completion{meta.user_tag, 0, false, 0});
                            pushed = true;
                        }
                    }
                    if (pushed) cv.notify_one();
                }
            }
            // Wait for completions or a coalesced inbox/stop wake. Re-check inbox immediately if new items arrived
            // between the swap and wait().
            bool more_pending = false;
            {
                std::lock_guard<std::mutex> ilk(drv.inbox_mu);
                more_pending = !drv.inbox.empty();
            }
            if (more_pending) continue;
            const int n = drv.file.wait(buf, 64, -1);
            if (n <= 0) {
                if (stop.load(std::memory_order_acquire)) break;
                {
                    std::lock_guard<std::mutex> lk(mu);
                    failed = true;
                }
                cv.notify_all();
                break;
            }
            const double now = now_us();
            bool pushed = false;
            {
                std::lock_guard<std::mutex> lk(mu);
                for (int i = 0; i < n; ++i) {
                    if (buf[i].tag == DirectFile::WAKE_TAG) continue;
                    auto it = inflight.find(buf[i].tag);
                    if (it == inflight.end()) continue;
                    const InflightMeta meta = it->second;
                    inflight.erase(it);
                    sched.on_complete(meta.drive, meta.submitted_length, buf[i].bytes, now, buf[i].ok);
                    ready.push_back(Completion{meta.user_tag, buf[i].bytes, buf[i].ok, buf[i].os_error});
                    pushed = true;
                }
            }
            if (pushed) cv.notify_one();
        }
    }
};

MultiDirectFile::MultiDirectFile() : impl_(new Impl) {}

MultiDirectFile::~MultiDirectFile() {
    close();
    delete impl_;
}

bool MultiDirectFile::open_single(const std::string& path, std::string& err, int workers, FileCache cache,
                                  int backing_fd) {
    DriveSpec spec;
    spec.path = path;
    spec.workers = workers;
    spec.cache = cache;
    spec.backing_fd = backing_fd;
    spec.full_coverage = true;
    return open({spec}, err);
}

bool MultiDirectFile::open(const std::vector<DriveSpec>& specs, std::string& err) {
    close();
    if (specs.empty()) {
        err = "MultiDirectFile: at least one backing file is required";
        return false;
    }
    if (specs.size() > kMaxDrives) {
        err = "MultiDirectFile: too many backing files";
        return false;
    }

    std::vector<std::unique_ptr<Impl::Drive>> opened;
    opened.reserve(specs.size());
    for (size_t i = 0; i < specs.size(); ++i) {
        const DriveSpec& s = specs[i];
        auto d = std::make_unique<Impl::Drive>();
        d->is_primary = (i == 0);
        if (!d->file.open(s.path, err, s.workers, s.cache, s.backing_fd)) return false;
        const uint64_t fsz = d->file.size();
        d->full_coverage = s.full_coverage;
        if (s.full_coverage) {
            if ((s.logical_base % kAlign) != 0 || (s.local_base % kAlign) != 0) {
                err = "MultiDirectFile: base offsets must be sector-aligned for " + s.path;
                return false;
            }
            if (s.local_base > fsz) {
                err = "MultiDirectFile: local_base past end of " + s.path;
                return false;
            }
            const uint64_t avail = fsz - s.local_base;
            if (s.coverage_bytes > avail) {
                err = "MultiDirectFile: coverage_bytes past end of " + s.path;
                return false;
            }
            d->logical_base = s.logical_base;
            d->local_base = s.local_base;
            d->coverage_bytes = s.coverage_bytes != 0 ? s.coverage_bytes : avail;
        } else {
            if (!valid_extents(s.extents, fsz, err)) return false;
            d->extents = s.extents;
        }
        opened.push_back(std::move(d));
    }

    impl_->drives = std::move(opened);
    impl_->direct_passthrough = (impl_->drives.size() == 1 && impl_->drives[0]->full_coverage &&
                                 impl_->drives[0]->logical_base == 0 && impl_->drives[0]->local_base == 0);
    impl_->sched.reset(impl_->drives.size());
    impl_->next_id = 1;
    impl_->inflight.clear();
    impl_->ready.clear();
    impl_->stop.store(false, std::memory_order_release);
    impl_->open_state = true;

    if (!impl_->direct_passthrough) {
        try {
            for (size_t i = 0; i < impl_->drives.size(); ++i) {
                impl_->drives[i]->worker = std::thread([this, idx = (int) i] { impl_->worker_loop(idx); });
            }
        } catch (const std::exception& e) {
            close();
            err = std::string("MultiDirectFile: cannot start drive worker: ") + e.what();
            return false;
        }
    }
    return true;
}

void MultiDirectFile::close() {
    if (!impl_->open_state && impl_->drives.empty()) return;
    {
        std::lock_guard<std::mutex> lk(impl_->mu);
        impl_->stop.store(true, std::memory_order_release);
    }
    impl_->cv.notify_all();
    for (auto& d : impl_->drives) {
        if (d) d->file.wake();
    }
    for (auto& d : impl_->drives) {
        if (d && d->worker.joinable()) d->worker.join();
    }
    for (auto& d : impl_->drives) {
        if (d) d->file.close();
    }
    impl_->drives.clear();
    {
        std::lock_guard<std::mutex> lk(impl_->mu);
        impl_->inflight.clear();
        impl_->ready.clear();
        impl_->sched.reset(0);
        impl_->failed = false;
    }
    impl_->direct_passthrough = false;
    impl_->open_state = false;
}

bool MultiDirectFile::is_open() const { return impl_->open_state; }
size_t MultiDirectFile::drive_count() const { return impl_->drives.size(); }

bool MultiDirectFile::bypasses_cache() const {
    return impl_->open_state && !impl_->drives.empty() && impl_->drives[0]->file.bypasses_cache();
}

bool MultiDirectFile::needs_alignment() const {
    if (!impl_->open_state || impl_->drives.empty()) return true;
    if (impl_->direct_passthrough) return impl_->drives[0]->file.needs_alignment();
    return true;
}

uint64_t MultiDirectFile::size() const {
    return impl_->drives.empty() ? 0 : impl_->drives[0]->file.size();
}

bool MultiDirectFile::submit(uint64_t offset, void* buffer, uint32_t length, uint64_t tag, std::string& err) {
    if (!impl_->open_state) {
        err = "MultiDirectFile: not open";
        return false;
    }
    if (impl_->direct_passthrough) {
        return impl_->drives[0]->file.submit(offset, buffer, length, tag, err);
    }
    if (buffer == nullptr || length == 0 || (offset % kAlign) != 0 || (length % kAlign) != 0 ||
        (reinterpret_cast<uintptr_t>(buffer) % kAlign) != 0) {
        err = "MultiDirectFile: unaligned request";
        return false;
    }

    int candidates[kMaxDrives];
    uint64_t local_offs[kMaxDrives];
    size_t n_cand = 0;
    for (size_t i = 0; i < impl_->drives.size(); ++i) {
        uint64_t loff = 0;
        if (impl_->drives[i]->resolve(offset, length, loff)) {
            candidates[n_cand] = (int) i;
            local_offs[i] = loff;
            ++n_cand;
        }
    }
    if (n_cand == 0) {
        err = "MultiDirectFile: logical range has no covering drive";
        return false;
    }

    int chosen = -1;
    uint64_t internal_id = 0;
    const double now = now_us();
    {
        std::lock_guard<std::mutex> lk(impl_->mu);
        chosen = impl_->sched.select(candidates, n_cand, length);
        if (chosen < 0) {
            err = "MultiDirectFile: no candidate drive available";
            return false;
        }
        internal_id = impl_->next_id++;
        if (internal_id == 0 || internal_id == DirectFile::WAKE_TAG) internal_id = impl_->next_id++;
        impl_->inflight.emplace(internal_id, Impl::InflightMeta{tag, length, chosen});
        impl_->sched.on_submit(chosen, length, now);
    }
    Impl::Drive& drv = *impl_->drives[(size_t) chosen];
    bool need_wake = false;
    {
        std::lock_guard<std::mutex> ilk(drv.inbox_mu);
        drv.inbox.push_back(ReadRequest{local_offs[(size_t) chosen], buffer, length, internal_id});
        if (!drv.wake_pending) {
            drv.wake_pending = true;
            need_wake = true;
        }
    }
    if (need_wake) drv.file.wake();
    return true;
}

size_t MultiDirectFile::submit_batch(const ReadRequest* reqs, size_t count, std::string& err) {
    if (count == 0) return 0;
    if (!impl_->open_state) {
        err = "MultiDirectFile: not open";
        return 0;
    }
    if (impl_->direct_passthrough) {
        return impl_->drives[0]->file.submit_batch(reqs, count, err);
    }
    if (reqs == nullptr) {
        err = "MultiDirectFile: unaligned request";
        return 0;
    }
    const size_t nd = impl_->drives.size();
    std::vector<ReadRequest> per_drive[kMaxDrives];
    size_t accepted = 0;
    const double now = now_us();
    {
        std::lock_guard<std::mutex> lk(impl_->mu);
        for (size_t i = 0; i < count; ++i) {
            const ReadRequest& r = reqs[i];
            if (r.buffer == nullptr || r.length == 0 || (r.offset % kAlign) != 0 || (r.length % kAlign) != 0 ||
                (reinterpret_cast<uintptr_t>(r.buffer) % kAlign) != 0) {
                err = "MultiDirectFile: unaligned request";
                break;
            }
            int candidates[kMaxDrives];
            uint64_t local_offs[kMaxDrives];
            size_t n_cand = 0;
            for (size_t d = 0; d < nd; ++d) {
                uint64_t loff = 0;
                if (impl_->drives[d]->resolve(r.offset, r.length, loff)) {
                    candidates[n_cand] = (int) d;
                    local_offs[d] = loff;
                    ++n_cand;
                }
            }
            if (n_cand == 0) {
                err = "MultiDirectFile: logical range has no covering drive";
                break;
            }
            const int chosen = impl_->sched.select(candidates, n_cand, r.length);
            if (chosen < 0) {
                err = "MultiDirectFile: no candidate drive available";
                break;
            }
            uint64_t internal_id = impl_->next_id++;
            if (internal_id == 0 || internal_id == DirectFile::WAKE_TAG) internal_id = impl_->next_id++;
            impl_->inflight.emplace(internal_id, Impl::InflightMeta{r.tag, r.length, chosen});
            impl_->sched.on_submit(chosen, r.length, now);
            per_drive[(size_t) chosen].push_back(ReadRequest{local_offs[(size_t) chosen], r.buffer, r.length, internal_id});
            ++accepted;
        }
    }
    for (size_t d = 0; d < nd; ++d) {
        if (per_drive[d].empty()) continue;
        Impl::Drive& drv = *impl_->drives[d];
        bool need_wake = false;
        {
            std::lock_guard<std::mutex> ilk(drv.inbox_mu);
            drv.inbox.insert(drv.inbox.end(), per_drive[d].begin(), per_drive[d].end());
            if (!drv.wake_pending) {
                drv.wake_pending = true;
                need_wake = true;
            }
        }
        if (need_wake) drv.file.wake();
    }
    return accepted;
}

int MultiDirectFile::wait(Completion* out, int max, int timeout_ms) {
    if (!impl_->open_state || max <= 0 || out == nullptr) return 0;
    if (impl_->direct_passthrough) {
        return impl_->drives[0]->file.wait(out, max, timeout_ms);
    }
    std::unique_lock<std::mutex> lk(impl_->mu);
    auto has_work = [&] { return !impl_->ready.empty() || impl_->failed || impl_->stop.load(std::memory_order_acquire); };
    if (!has_work()) {
        if (timeout_ms == 0) return 0;
        if (timeout_ms < 0) {
            impl_->cv.wait(lk, has_work);
        } else {
            impl_->cv.wait_for(lk, std::chrono::milliseconds(timeout_ms), has_work);
        }
    }
    int n = 0;
    while (n < max && !impl_->ready.empty()) {
        out[n++] = impl_->ready.front();
        impl_->ready.pop_front();
    }
    return n;
}

void MultiDirectFile::wake() {
    if (!impl_->open_state) return;
    if (impl_->direct_passthrough) {
        impl_->drives[0]->file.wake();
        return;
    }
    {
        std::lock_guard<std::mutex> lk(impl_->mu);
        impl_->ready.push_back(Completion{WAKE_TAG, 0, true, 0});
    }
    impl_->cv.notify_all();
}

std::vector<DriveStats> MultiDirectFile::drive_stats() const {
    std::vector<DriveStats> out;
    std::lock_guard<std::mutex> lk(impl_->mu);
    const size_t n = impl_->sched.drive_count();
    out.reserve(n);
    for (size_t i = 0; i < n; ++i) out.push_back(impl_->sched.stats((int) i));
    return out;
}

}  // namespace basalt::platform
