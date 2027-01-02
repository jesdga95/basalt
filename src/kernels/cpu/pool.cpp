// src/kernels/cpu/pool.cpp - the CPU expert pool.  Read pool.hpp first; it explains the protocol.
#include "basalt/kernels/cpu/iq_planes.hpp"
#include "basalt/kernels/cpu/pool.hpp"
#include "basalt/ggml/ggml.h"
#include "basalt/core/progress.hpp"
#include "basalt/core/window_clock.hpp"
#include "basalt/kernels/cpu/cpu_quota.hpp"
#include "basalt/kernels/cpu/exl3_cpu.hpp"
#include "basalt/kernels/cpu/expert_layout.hpp"
#include "basalt/kernels/cpu/iq1_avx2.hpp"
#include "basalt/kernels/cpu/iq_avx2.hpp"
#include "basalt/kernels/cpu/mxfp4_avx2.hpp"
#include "basalt/kernels/cpu/mxfp4_avx512.hpp"
#include "basalt/kernels/cpu/pool_balance.hpp"
#include "basalt/kernels/cpu/swiglu.hpp"
#include "basalt/platform/clock.hpp"
#include "pool_bufs.hpp"

#include <algorithm>
#include <cmath>
#include <new>
#include "basalt/platform/compiler.hpp"
#include "basalt/platform/cpu.hpp"

#include <cstdio>
#include <cstdlib>
#include "basalt/log.hpp"

#include "sectors/planes.hpp"

namespace basalt::kernels::cpu {

namespace {
/// The logical CPUs the auto count of a hybrid CPU leaves free beside the host thread: an eighth, at least two. On 8 P-cores
/// and 16 E-cores without SMT whole replies were 4 to 6% slower with none or one free, where the workers moved between cores
/// far more often, and fastest with three. With 10 to 20 of those CPUs, two free were within 1% of the best count.
int spare_cpus(int cpus) { return std::max(2, cpus / 8); }

constexpr uint64_t pack_head(uint32_t epoch, uint32_t n, uint32_t i) {
    return ((uint64_t) epoch << 32) | ((uint64_t) n << 16) | (uint64_t) i;
}

struct NativeBatchGate {
    std::binary_semaphore& sem;
    void lock() { sem.acquire(); }
    void unlock() { sem.release(); }
};
}  // namespace

std::vector<int> physical_cores(bool skip_first, PoolAffinity affinity) {
    return detect_cpu_topology(skip_first, affinity).worker_cores;
}

int auto_pool_workers(int worker_cores, int p_cores, int e_cores, bool hybrid, double cpu_quota, PoolAffinity affinity, int cpus) {
    int n = worker_cores;
    if (hybrid && affinity != PoolAffinity::All) {
        // The P-cores but the host's.  The auto affinity adds the E-cores up to the spare CPUs, and at least half of them:
        // they run the expert kernels slower, but a layer's CPU share is split into many small tasks, so each still shortens it.
        n = std::max(1, p_cores - 1);
        if (affinity == PoolAffinity::Auto) {
            const int half = n + e_cores / 2, room = cpus > 0 ? cpus - 1 - spare_cpus(cpus) : worker_cores;
            n = std::min({n + e_cores, worker_cores, std::max(half, room)});   // never past the free cores
        }
    }
    // A CPU quota throttles the whole group once spent: the workers and the host thread together must fit it.
    if (cpu_quota > 0) {
        const int fit = std::max(1, (int) cpu_quota - 1);
        if (fit < n) n = fit;
    }
    return std::max(1, n);
}

int auto_pool_low_workers(int worker_cores, int p_cores, int e_cores, bool hybrid, double cpu_quota, int cpus) {
    const int low = auto_pool_workers(worker_cores, p_cores, e_cores / 2, hybrid, cpu_quota, PoolAffinity::Auto, 0);
    return low < auto_pool_workers(worker_cores, p_cores, e_cores, hybrid, cpu_quota, PoolAffinity::Auto, cpus) ? low : 0;
}

PoolCount auto_pool_count(int worker_cores, int p_cores, int p_threads, int e_cores, bool hybrid, double cpu_quota,
                          bool affinity_given, PoolAffinity affinity, int cpus, bool guest_topology) {
    const PoolAffinity pick = !affinity_given || affinity == PoolAffinity::Auto ? PoolAffinity::Auto
                              : affinity == PoolAffinity::PCores               ? PoolAffinity::PCores
                                                                               : PoolAffinity::All;
    const int base = auto_pool_workers(worker_cores, p_cores, e_cores, hybrid, cpu_quota, pick, cpus);
    if (affinity_given) return {base};
    if (hybrid) return {base, auto_pool_low_workers(worker_cores, p_cores, e_cores, true, cpu_quota, cpus)};
    // A single-class guest can hide hybrid cores. Only try fewer workers when neither SMT nor a quota limits the pool.
    if (guest_topology && p_threads <= p_cores && cpus == worker_cores + 1 && base == worker_cores && base >= 12)
        return {base, 2 * base / 3};
    if (p_cores <= 0 || p_threads <= p_cores) return {base};
    // Leave at least two logical processors beside the host thread on SMT hosts so OS/driver threads stay responsive.
    int high = std::min(base + (p_threads - p_cores) / 2, std::max(base, p_threads - 3));
    if (cpu_quota > 0) high = std::min(high, std::max(1, (int) cpu_quota - 1));
    return high > base ? PoolCount{high, base} : PoolCount{base};
}

PoolCount start_pool_workers(int given, bool affinity_given, PoolAffinity affinity, bool tune_guest) {
    if (given > 0) return {given};
    const CpuTopology topo = detect_cpu_topology(true);
    return auto_pool_count((int) topo.worker_cores.size(), topo.p_cores, topo.p_threads, topo.e_cores, topo.is_hybrid,
                           cgroup_cpu_quota(), affinity_given, affinity, topo.cpus, tune_guest && topo.guest_topology);
}

namespace {
/// The clock of one wait: the time is read every 1024 spins, and `progress` (any number that changes when the wait is
/// getting somewhere) restarts it.  `expired` is true once ExpertPool::kStall has passed without any.  It is armed by its
/// first reading, so it does not depend on how many spins that takes to come round.
class StallClock {
public:
    bool expired(uint32_t progress) {
        if ((++spins_ & 1023u) != 0) return false;
        const auto now = std::chrono::steady_clock::now();
        if (!armed_ || progress != seen_) {
            armed_ = true;
            seen_ = progress;
            t0_ = now;
            return false;
        }
        return now - t0_ > ExpertPool::kStall;
    }

private:
    uint32_t spins_ = 0, seen_ = 0;
    bool armed_ = false;
    std::chrono::steady_clock::time_point t0_{};
};

std::atomic<const ExpertPool*> g_diag_pool{nullptr};
void diag_active_pool(std::FILE* f) {
    if (const ExpertPool* p = g_diag_pool.load()) p->diag(f);
}
int64_t now_ms() {
    return std::chrono::duration_cast<std::chrono::milliseconds>(std::chrono::steady_clock::now().time_since_epoch())
        .count();
}
}  // namespace

uint32_t ExpertPool::parked_count() const {
    uint32_t p = 0;
    for (int i = 0; i < n_; ++i) {
        const int32_t st = wstate_[(size_t) i].s.load(std::memory_order_acquire);
        if (st == kParked || st == kSleeping) ++p;
    }
    return p;
}

void ExpertPool::diag(std::FILE* f) const {
    const uint64_t h = head_.load();
    std::fprintf(f, "  expert pool: epoch %u, batch epoch %u: %u of %u jobs claimed, %u done; %u of %d workers parked, "
                    "%u sleeping; mode %d\n", epoch_.load(), (uint32_t) (h >> 32), (uint32_t) h & 0xffffu,
                 (uint32_t) (h >> 16) & 0xffffu, done_.load(), parked_count(), n_, sleepers_.load(),
                 mode_.load(std::memory_order_relaxed));
    std::fprintf(f, "  expert pool active workers: %d\n", active_.load());
    std::fprintf(f, "  expert pool threads:");
    for (int i = 0; i < n_; ++i) {
        const int32_t s = wstate_[(size_t) i].s.load();
        if (s == kParked) std::fprintf(f, " w%d=parked", i);
        else if (s == kSleeping) std::fprintf(f, " w%d=sleeping", i);
        else if (s == kBetween) std::fprintf(f, " w%d=draining", i);
        else std::fprintf(f, " w%d=job%d", i, s);
    }
    const int32_t hs = hstate_.load();
    const char* hn = hs == kIdle ? "idle" : hs == kWaitParked ? "waiting for the workers to park"
                   : hs == kWaitDone ? "waiting for the jobs to finish" : "running a job";
    std::fprintf(f, "; host %s", hn);
    if (hs >= 0) std::fprintf(f, " %d", hs);
    std::fprintf(f, " for %lld ms\n", (long long) (now_ms() - hstate_ms_.load()));
}

ExpertPool::ExpertPool(int n_workers, int low_workers, PoolAffinity affinity)
    : affinity_(affinity), topo_(detect_cpu_topology(true, affinity)) {
    n_ = n_workers;
    if (n_ < 1) n_ = 1;
    active_.store(n_);
    wstate_.reset(new WorkerState[(size_t) n_]);
    for (int i = 0; i < n_; ++i) wstate_[(size_t) i].s.store(kBetween, std::memory_order_relaxed);
    hstate_ms_.store(now_ms());
    g_diag_pool.store(this);
    basalt::core::diag_pool_fn().store(&diag_active_pool);
    split_multi_.resize((size_t) kMaxSplitMulti);
    fused_.reset(new FusedExpert[(size_t) kMaxSplitMulti]);
    fused_blocks_.reset(new FusedBlocks[(size_t) kMaxSplitMulti]);
    threads_.reserve((size_t) n_);
    // On hybrid CPUs, `--pool-affinity p-cores` restricts every worker's processor mask to the performance cores so
    // the OS scheduler cannot migrate workers onto E-cores mid-layer.  `auto` and `all` stay unpinned (zero
    // default-path change), and non-hybrid multi-L3 hosts keep their L3-group placement below.
    bool placed = topo_.is_hybrid && affinity == PoolAffinity::PCores;
    for (int i = 0; i < n_; ++i) {
        threads_.emplace_back([this, i] { worker(i); });
        if (placed && !topo_.worker_cores.empty() &&
            !basalt::platform::pin_thread_to_cpus(threads_[(size_t) i], topo_.worker_cores)) {
            placed = false;
            basalt::log::warn("basalt", "expert pool: this OS places no worker within a core set, running on every core");
        }
    }
    if (!topo_.is_hybrid && n_ > 1) {
        std::vector<int> allowed = topo_.worker_cores;
        if (topo_.host_core >= 0) allowed.push_back(topo_.host_core);
        const int hcpu = basalt::platform::current_cpu();
        const auto plan = plan_l3_smt_worker_groups(n_, low_workers, hcpu >= 0 ? hcpu : topo_.host_core,
                                                    basalt::platform::cpu_l3_groups(/*respect_affinity=*/true), allowed);
        for (size_t i = 0; i < plan.size() && i < threads_.size(); ++i)
            (void) basalt::platform::pin_thread_to_cpus(threads_[i], plan[i]);
    }
    if (low_workers >= 1 && low_workers < n_) {
        tune_low_ = low_workers;
        basalt::log::info("basalt", "expert pool: comparing %d and %d workers over %d warm-up and %d measured "
                          "CPU decode batches", tune_low_, n_, kTuneRuns, kTuneRuns * kTuneBlocks);
    }
}

ExpertPool::ExpertPool(int n_workers, PoolAffinity affinity) : ExpertPool(n_workers, 0, affinity) {}

ExpertPool::ExpertPool(PoolCount n, PoolAffinity affinity) : ExpertPool(n.workers, n.low, affinity) {}

ExpertPool::~ExpertPool() {
    const ExpertPool* self = this;
    g_diag_pool.compare_exchange_strong(self, nullptr);
    idle_stop();
    stop_.store(true, std::memory_order_release);
    // wake the workers above the active count (they wait for a change of it, not of the epoch)
    active_.store(n_, std::memory_order_release);
    active_.notify_all();
    // Bump the epoch so a PARKED worker notices the stop flag rather than sleeping through it.
    publish();
    for (auto& t : threads_) t.join();
    if (tune_low_ > 0)
        basalt::log::info("basalt", "expert pool: comparison unfinished at shutdown (%d of %d CPU decode batches)",
                          tune_run_, kTuneRuns * (1 + kTuneBlocks));
}

void ExpertPool::publish() {
    // Both sides are seq_cst, and that is the whole lost-wakeup argument: a worker going to sleep does
    // `sleepers_++` and then reads `epoch_`, the host does `epoch_++` and then reads `sleepers_`.  In one total
    // order at least one of them sees the other's write - the worker sees the new epoch and does not sleep, or
    // the host sees the sleeper and notifies under the mutex the worker holds until it is inside `wait`.
    // On x86 the fetch_add is a locked xadd either way, so this costs the token path nothing.
    epoch_.fetch_add(1, std::memory_order_seq_cst);
    if (sleepers_.load(std::memory_order_seq_cst) != 0) {
        std::lock_guard<std::mutex> lk(sleep_mu_);
        sleep_cv_.notify_all();
    }
}

void ExpertPool::worker(int id) {
    uint32_t seen = 0;
    // ARRIVE at the park before the first wait, so `parked_count() == n_` is true once every thread is live:
    // a `set_active_workers` before the first batch waits for all workers to park.
    wstate_[(size_t) id].s.store(kParked, std::memory_order_release);
    for (;;) {
        // Park: wait for work.  `_mm_pause` rather than a bare spin because it yields the pipeline to the sibling
        // hyperthread and draws little power, which leaves the package's budget to the cores still working;
        // `epoch_` is bumped once per LAYER, not once per expert, so most of these iterations are spent here with
        // nothing to do.
        //
        // **AND NOTHING ELSE HAPPENS IN HERE**: no counter is bumped per iteration (a locked read-modify-write, five
        // workers against one cache line, would make the workers invalidate each other's caches and the very line the
        // host writes to publish work).  See the note on the atomics in pool.hpp.
        //
        // Once every `kYieldEvery` the worker yields its core, and after `kSpinBeforeSleep` with no work it sleeps.
        // The clock is read once every 64 checks.
        const auto parked_at = std::chrono::steady_clock::now();
        auto yield_at = parked_at + kYieldEvery;
        uint32_t spins = 0;
        while (epoch_.load(std::memory_order_acquire) == seen) {
            if (stop_.load(std::memory_order_relaxed)) return;
            basalt::platform::cpu_relax();
            if ((++spins & 63u) != 0) continue;
            const auto now = std::chrono::steady_clock::now();
            if (now - parked_at < spin_before_sleep_) {
                if (now >= yield_at) {
                    std::this_thread::yield();
                    yield_at = now + kYieldEvery;
                }
                continue;
            }
            std::unique_lock<std::mutex> lk(sleep_mu_);
            wstate_[(size_t) id].s.store(kSleeping, std::memory_order_release);
            sleepers_.fetch_add(1, std::memory_order_seq_cst);
            sleep_cv_.wait(lk, [&] {
                return epoch_.load(std::memory_order_seq_cst) != seen || stop_.load(std::memory_order_relaxed);
            });
            sleepers_.fetch_sub(1, std::memory_order_relaxed);
            wstate_[(size_t) id].s.store(kParked, std::memory_order_release);
        }
        if (stop_.load(std::memory_order_acquire)) return;
        // acquire: the batch this epoch published (`head`, and the description before it) is visible from here
        seen = epoch_.load(std::memory_order_acquire);
        // An inactive worker stays counted as parked and claims nothing.  It blocks until the active count reaches it:
        // spinning through every epoch would take power and cores from the active ones, and sleeping on `sleep_cv_`
        // would have every publish notify it.  Back in the park it joins the batches from the next epoch on.
        if (id >= active_.load(std::memory_order_acquire)) {
            for (int a; id >= (a = active_.load(std::memory_order_acquire)) && !stop_.load(std::memory_order_acquire);)
                active_.wait(a, std::memory_order_acquire);
            // Back to the park for the NEXT published epoch: with `seen` left at the epoch this worker went inactive
            // in, the park would pass at once and drain a batch already done while the host writes the next one.
            seen = epoch_.load(std::memory_order_acquire);
            continue;
        }

        // Drain: one claim per iteration, so a slow worker takes fewer experts and a fast one takes more, with no
        // schedule made ahead.  Only this epoch's jobs: if the host has already moved on, the claims fail and the
        // worker parks again.
        wstate_[(size_t) id].s.store(kBetween, std::memory_order_release);
        drain(id, seen);
        wstate_[(size_t) id].s.store(kParked, std::memory_order_release);
    }
}

int ExpertPool::claim(uint32_t epoch) {
    uint64_t h = head_.load(std::memory_order_acquire);
    for (;;) {
        if ((uint32_t) (h >> 32) != epoch) return -1;               // not the batch this thread woke for
        const uint32_t n = (uint32_t) (h >> 16) & 0xffffu, i = (uint32_t) h & 0xffffu;
        if (i >= n) return -1;                                       // exhausted
        if (head_.compare_exchange_weak(h, h + 1, std::memory_order_acq_rel, std::memory_order_acquire))
            return (int) i;
    }
}

uint32_t ExpertPool::begin_batch(int n) {
    if (n < 0 || n > 0xffff) {
        basalt::log::error("basalt", "expert pool batch of %d jobs is out of range", n);
        std::abort();
    }
    // Every job of the previous batch has completed (`wait_done`), and a claim of it can no longer succeed, so
    // nothing adds to `done` until this batch's first claim - which the release below orders after the reset.
    done_.store(0, std::memory_order_relaxed);
    const uint32_t e = epoch_.load(std::memory_order_relaxed) + 1;   // only the host bumps the epoch
    head_.store(pack_head(e, (uint32_t) n, 0), std::memory_order_release);
    publish();
    return e;
}

void ExpertPool::stalled() {
    // releases the GPU's wait on this layer's flag, then leaves: a fault report would hold the process and its device
    // memory while it is written
    basalt::core::end_engine(basalt::core::kStallExit);
}

void ExpertPool::host_idle() {
    hstate_.store(kIdle, std::memory_order_relaxed);
    hstate_ms_.store(now_ms(), std::memory_order_relaxed);
}

void ExpertPool::wait_parked(const char* what) {
    hstate_.store(kWaitParked, std::memory_order_relaxed);
    hstate_ms_.store(now_ms(), std::memory_order_relaxed);
    StallClock clock;
    YieldSpin spin(kYieldEvery);
    while (parked_count() != (uint32_t) n_) {
        spin();
        const uint32_t p = parked_count();
        if (clock.expired(p)) {
            basalt::log::error("basalt", "the CPU expert pool stalled %s (%u of %d workers parked) - stopping the engine "
                                 "so the server can start it again",
                         what, p, n_);
            stalled();
        }
    }
    host_idle();
}

void ExpertPool::wait_done(int n) {
    hstate_.store(kWaitDone, std::memory_order_relaxed);
    hstate_ms_.store(now_ms(), std::memory_order_relaxed);
    StallClock clock;
    YieldSpin spin(kYieldEvery);
    for (;;) {
        const uint32_t d = done_.load(std::memory_order_acquire);
        if (d >= (uint32_t) n) break;                                 // `>=`: never a wait that an overshoot outlives
        spin();
        if (clock.expired(d)) {                                       // progress restarts the clock
            basalt::log::error("basalt", "the CPU expert pool stalled: %u of %d jobs done, %u of %d workers parked - "
                                 "stopping the engine so the server can start it again",
                         d, n, parked_count(), n_);
            stalled();
        }
    }
    host_idle();
}

void ExpertPool::wait_ready(int e) {
    StallClock clock;
    YieldSpin spin(kYieldEvery);
    while (fused_[(size_t) e].ready.load(std::memory_order_acquire) == 0) {
        spin();
        if (clock.expired(done_.load(std::memory_order_relaxed))) {
            basalt::log::error("basalt", "the CPU expert pool stalled: the gate/up rows of expert %d of the batch did not finish "
                                 "(%u of %d tasks done, %u of %d workers parked) - stopping the engine so the server can "
                                 "start it again",
                         e, done_.load(), njobs_, parked_count(), n_);
            stalled();
        }
    }
}

int ExpertPool::claim_from(std::atomic<uint64_t>& head, uint32_t epoch, uint32_t limit) {
    uint64_t h = head.load(std::memory_order_acquire);
    for (;;) {
        if ((uint32_t) (h >> 32) != epoch) return -1;
        const uint32_t n = (uint32_t) (h >> 16) & 0xffffu, i = (uint32_t) h & 0xffffu;
        if (i >= n || i >= limit) return -1;
        if (head.compare_exchange_weak(h, h + 1, std::memory_order_acq_rel, std::memory_order_acquire)) return (int) i;
    }
}

int ExpertPool::part_row_tail(int part, int parts, int rows, int tail) {
    if (part <= 0) return 0;
    if (part >= parts) return rows;
    const int gran = rows / 16 >= parts && rows % 16 == 0 ? 16 : 1;
    const int blocks = rows / gran;
    const int small = (std::min)(tail, parts / 2), big = parts - small;
    const int64_t units = 4 * (int64_t) (std::min)(part, big) + (std::max)(0, part - big);
    const int64_t total = 4 * (int64_t) big + small;
    // If a short task would round down to zero, give each task one block before splitting the rest.
    if (blocks >= parts && blocks < total && small > 0)
        return (part + (int) ((blocks - parts) * units / total)) * gran;
    return (int) (blocks * units / total) * gran;
}

void ExpertPool::drain_groups(int id, uint32_t epoch) {
    const int G = n_groups_, mine = id >= 0 ? worker_group_[(size_t) id] : group_here();
    for (;;) {
        int g = 0, i = -1;
        for (int k = 0; k < G && i < 0; ++k) {
            g = (mine + k) % G;
            i = claim_from(ghead_[g].h, epoch, 0xffffu);
        }
        if (i < 0) break;
        if (id >= 0) wstate_[(size_t) id].s.store(i, std::memory_order_relaxed);
        else { hstate_.store(i, std::memory_order_relaxed); hstate_ms_.store(now_ms(), std::memory_order_relaxed); }
        run_group_task(g, i, epoch);
        done_.fetch_add(1, std::memory_order_release);
    }
}

void ExpertPool::run_group_task(int g, int i, uint32_t epoch) {
    const int n = fused_n_, pg = group_gu_parts_, pd = group_d_parts_, G = n_groups_;
    if (i < n * pg) {
        const int e = i % n, part = i / n;
        int lo = 0, hi = 0;
        group_rows(g, G, (int) nfmt_->n_ff, lo, hi);
        native_gu_range(e, lo + part_row_tail(part, pg, hi - lo, group_tail_),
                        lo + part_row_tail(part + 1, pg, hi - lo, group_tail_));
        FusedExpert& fe = fused_[(size_t) e];
        if (fe.gu_left.fetch_sub(1, std::memory_order_acq_rel) == 1) {
            native_quantize(e);
            fe.ready.store(1, std::memory_order_release);
        }
        return;
    }
    const int k = i - n * pg, e = k % n, part = k / n;
    int lo = 0, hi = 0;
    group_rows(g, G, (int) nfmt_->n_embd, lo, hi);
    const int gran = nfmt_->down_sectors ? fused_d_gran_ : 1;
    const int r0 = lo + gran * part_row_tail(part, pd, (hi - lo) / gran, group_tail_);
    const int r1 = lo + gran * part_row_tail(part + 1, pd, (hi - lo) / gran, group_tail_);
    const NativeFmt& jf = mjobs_[e].fmt ? *mjobs_[e].fmt : *nfmt_;
    if (fused_[(size_t) e].ready.load(std::memory_order_acquire) == 0)
        help_until_ready(e, epoch, mjobs_[e].blob + jf.down_off + (size_t) r0 * jf.d_row, (size_t) (r1 - r0) * jf.d_row);
    native_down_range(e, r0, r1);
}

void ExpertPool::help_until_ready(int e, uint32_t epoch, const uint8_t* down, size_t down_bytes) {
    StallClock clock;
    YieldSpin spin(kYieldEvery);
    const uint32_t gu_tasks = (uint32_t) (fused_n_ * group_gu_parts_);
    bool loaded = false;
    while (fused_[(size_t) e].ready.load(std::memory_order_acquire) == 0) {
        int g = 0, i = -1;
        for (; g < n_groups_ && i < 0; ++g) i = claim_from(ghead_[g].h, epoch, gu_tasks);
        if (i >= 0) {
            run_group_task(g - 1, i, epoch);
            done_.fetch_add(1, std::memory_order_release);
            continue;
        }
        if (!loaded) {   // nothing left to help with: this part's down rows into the cache meanwhile
            prefetch_until_ready(e, down, down_bytes);
            loaded = true;
            continue;
        }
        spin();
        if (clock.expired(done_.load(std::memory_order_relaxed))) {
            basalt::log::error("basalt", "the CPU expert pool stalled: the gate/up rows of expert %d of the grouped batch did "
                                 "not finish (%u of %d tasks done) - stopping the engine so the server can start it again",
                         e, done_.load(), njobs_);
            stalled();
        }
    }
}

void ExpertPool::drain(int id, uint32_t epoch) {
    // A late worker can see a newer mode, but its old epoch cannot claim a new job.
    // Acquire the group map too, since drain_groups reads it before the first claim.
    const int mode = mode_.load(std::memory_order_acquire);
    if (mode == 9) {
        drain_groups(id, epoch);
        return;
    }
    for (;;) {
        const int ci = claim(epoch);
        if (ci < 0) break;
        const uint32_t i = (uint32_t) ci;
        if (id >= 0) wstate_[(size_t) id].s.store(ci, std::memory_order_relaxed);
        else { hstate_.store(ci, std::memory_order_relaxed); hstate_ms_.store(now_ms(), std::memory_order_relaxed); }
        if (mode == 7) {
            idle_fn_(idle_ctx_, (int) i, active_.load(std::memory_order_relaxed), idle_halt_);
        } else if (mode == 10) {
            par_fn_(par_ctx_, par_base_ + ci);
        } else {
            // a native layer in one batch: gate/up parts, then down parts, each down part after its expert's quantize
            const int n = fused_n_, pg = fused_gu_parts_, pd = fused_d_parts_;
            if ((int) i < n * pg) {
                const int e = (int) i / pg, part = (int) i % pg;
                // a fused_stq_ batch: part 2k is the gate rows of the k-th cut, part 2k + 1 its up rows
                const int k = fused_stq_ ? part / 2 : part, cuts = fused_stq_ ? pg / 2 : pg;
                const int which = fused_stq_ ? part % 2 : -1;
                const int gtail = (fused_gu_gran_ == 1 && e < n - 1) ? 0 : fused_tail_;
                const int r0 = part_row_gran_tail(k, cuts, (int) nfmt_->n_ff, fused_gu_gran_, gtail);
                const int r1 = part_row_gran_tail(k + 1, cuts, (int) nfmt_->n_ff, fused_gu_gran_, gtail);
                native_gu_range(e, r0, r1, which);
                gu_rows_done(e, r0, r1, which);
            } else {
                const int k = (int) i - n * pg;
                const bool part_outer = !fused_stq_ && !nfmt_->down_sectors && fused_d_gran_ == 1;
                const int e = part_outer ? (k % n) : (k / pd);
                const int part = part_outer ? (k / n) : (k % pd);
                const int dtail = part_outer ? fused_d_tail_ : fused_tail_;
                const int r0 = part_row_gran_tail(part, pd, (int) nfmt_->n_embd, fused_d_gran_, dtail);
                const int r1 = part_row_gran_tail(part + 1, pd, (int) nfmt_->n_embd, fused_d_gran_, dtail);
                // every gate/up task is claimed before any down task, so this waits only for tasks already running;
                // the wait would leave the memory bus idle, so it first pulls this part's down rows into the cache
                const NativeFmt& jf = mjobs_[e].fmt ? *mjobs_[e].fmt : *nfmt_;
                if (fused_[(size_t) e].ready.load(std::memory_order_acquire) == 0) {
                    const ExpertJobMulti& mj = mjobs_[e];
                    if (mj.planes && !mj.planes_fill)
                        {
                        const IqPlanesLayout g = iq_planes_layout(jf);
                        prefetch_until_ready(e, mj.planes + g.down_off + (size_t) r0 * g.down_row, (size_t) (r1 - r0) * g.down_row);
                    }
                    else if (!jf.sparse_down)
                        prefetch_until_ready(e, mjobs_[e].blob + jf.down_off + (size_t) r0 * jf.d_row,
                                             (size_t) (r1 - r0) * jf.d_row);
                    if (fused_[(size_t) e].ready.load(std::memory_order_acquire) == 0) wait_ready(e);
                }
                native_down_range(e, r0, r1);
            }
        }
        done_.fetch_add(1, std::memory_order_release);
    }
}

int ExpertPool::part_row(int part, int parts, int rows) const {
    return part_row_tail(part, parts, rows, fused_tail_);
}

int ExpertPool::part_row_gran_split(int part, int parts, int rows, int gran, int tail) {
    const int nblk = rows / gran;
    if (parts >= nblk) return (std::min)(part, nblk) * gran;
    const int small = (std::min)(tail, parts / 2), big = parts - small;
    const int64_t denom = 4 * (int64_t) big + small;
    const int64_t units = 4 * (int64_t) (std::min)(part, big) + (std::max)(0, part - big);
    if (nblk >= denom) return (int) ((int64_t) nblk * units / denom) * gran;
    return (part + (int) ((int64_t) (nblk - parts) * units / denom)) * gran;
}

int ExpertPool::part_row_gran_tail(int part, int parts, int rows, int gran, int tail_req) {
    if (gran <= 1 || rows % gran != 0) return part_row_tail(part, parts, rows, tail_req);
    return part_row_gran_split(part, parts, rows, gran, tail_req);
}

int ExpertPool::part_row_gran(int part, int parts, int rows, int gran) const {
    return part_row_gran_tail(part, parts, rows, gran, fused_tail_);
}

int ExpertPool::set_active_workers(int k) {
    k = (std::min)((std::max)(k, 1), n_);
    // Wait for the other driver's batch before parking workers to change the count.
    batch_gate_.acquire();
    set_active_locked(k);
    batch_gate_.release();
    return k;
}

void ExpertPool::set_active_locked(int k) {
    idle_stop();
    wait_parked("before changing the active workers");
    active_.store(k, std::memory_order_release);
    active_.notify_all();
}

int ExpertPool::tune_count(int run, int low, int high) {
    const int b = run / kTuneRuns - 1;   // -1: the warm-up block
    if (b < 0) return high;
    if (b >= kTuneBlocks) return 0;
    return ((b + 1) >> 1) & 1 ? high : low;   // low, high, high, low, low, ...
}

int ExpertPool::tune_pick(int low, int high, double low_time, double high_time) {
    return low_time <= high_time * (1.0 + kTuneMargin) ? low : high;
}

void ExpertPool::tune_step(double ms, double bytes) {
    const int k = tune_count(tune_run_, tune_low_, n_);
    if (tune_run_ >= kTuneRuns) {
        tune_ms_[k == n_] += ms;
        tune_bytes_[k == n_] += bytes;
    }
    const int next = tune_count(++tune_run_, tune_low_, n_);
    if (next == 0) {
        const double t_low = tune_ms_[0] / tune_bytes_[0], t_high = tune_ms_[1] / tune_bytes_[1];
        const int pick = tune_pick(tune_low_, n_, t_low, t_high);
        basalt::log::info("basalt", "expert pool: %d active workers (measured %d: %.3f ms/GB, %d: %.3f ms/GB)", pick,
                          tune_low_, t_low * 1e9, n_, t_high * 1e9);
        tune_low_ = 0;
        if (pick != k) set_active_locked(pick);
    } else if (next != k) {
        set_active_locked(next);
    }
}

void ExpertPool::idle_start(IdleFn fn, void* ctx, int jobs) {
    if (n_ == 1 || fn == nullptr) return;
    // Native and parallel batches hold the gate until their last job completes. Drain a previous idle
    // batch too, before switching to the new callback and publishing the epoch.
    batch_gate_.acquire();
    idle_stop();
    idle_fn_ = fn;
    idle_ctx_ = ctx;
    idle_halt_.store(false, std::memory_order_relaxed);
    mode_.store(7, std::memory_order_relaxed);
    njobs_ = jobs > 0 ? jobs : active_.load(std::memory_order_relaxed);
    begin_batch(njobs_);   // the host does not drain it
    idle_live_ = true;
    batch_gate_.release();
}

bool ExpertPool::idle_finish(const void* ctx) {
    // A driver changing the batch first drains the claimed jobs under this gate.
    batch_gate_.acquire();
    const bool ours = idle_live_ && idle_ctx_ == ctx;
    if (ours) {
        wait_done(njobs_);
        idle_stop();
    }
    batch_gate_.release();
    return ours;
}

void ExpertPool::idle_stop() {
    if (!idle_live_) return;
    idle_halt_.store(true, std::memory_order_release);
    // Close the idle batch to new claims and wait for existing claims before the next batch resets done_.
    uint64_t h = head_.load(std::memory_order_acquire);
    uint32_t claimed = 0;
    for (;;) {
        const uint32_t n = (uint32_t) (h >> 16) & 0xffffu, i = (uint32_t) h & 0xffffu;
        claimed = i < n ? i : n;
        if (i >= n || head_.compare_exchange_weak(h, (h & ~(uint64_t) 0xffffu) | n, std::memory_order_acq_rel,
                                                  std::memory_order_acquire))
            break;
    }
    wait_done((int) claimed);
    idle_live_ = false;
    mode_.store(0, std::memory_order_relaxed);
}

void ExpertPool::run_phase(int mode, int n_tasks) {
    idle_stop();
    mode_.store(mode, std::memory_order_relaxed);
    njobs_ = n_tasks;
    const uint32_t e = begin_batch(n_tasks);
    drain(-1, e);
    wait_done(n_tasks);
}

int ExpertPool::split_multi_batch(const NativeFmt& f, ExpertJobMulti* jobs, int nb, double& gu_share) {
    mjobs_ = jobs;
    nfmt_ = &f;
    if (f.down_sectors && !sector_plans_tried_ && cpu_avx512_ok()) {
        sector_plans_tried_ = true;
        // If memory is tight, native_down_rows can still read the resident layout directly.
        sector_plans_.reset(new (std::nothrow) sectors::Plan[kMaxSplitMulti * MAXT]);
    }
    bool any_exl3 = exl3_supported(f.gu_type) || stq_pair_supported(f.gu_type) ||
                    exl3_supported(f.d_type) || stq_pair_supported(f.d_type);
    bool any_stq = stq_pair_supported(f.gu_type) || stq_pair_supported(f.d_type);
    for (int e = 0; (!any_exl3 || !any_stq) && e < nb; ++e)
        if (jobs[e].fmt) {
            any_exl3 = any_exl3 || exl3_supported(jobs[e].fmt->gu_type) || stq_pair_supported(jobs[e].fmt->gu_type) ||
                       exl3_supported(jobs[e].fmt->d_type) || stq_pair_supported(jobs[e].fmt->d_type);
            any_stq = any_stq || stq_pair_supported(jobs[e].fmt->gu_type) || stq_pair_supported(jobs[e].fmt->d_type);
        }
    const int threads = active_.load(std::memory_order_relaxed) + 1;
    // ALU-bound STQ/EXL3 on hybrid P+E cores benefits from finer work-stealing slices so P-cores absorb more
    // chunks and E-core stragglers do not stall the per-layer barrier.
    // Q5_K and Q6_K also benefit from shorter tails on hybrid CPUs when both projections use the AVX2 K-quant kernel.
    const auto fine_avx2 = [](int type) {
        return type == GGML_TYPE_Q4_K || type == GGML_TYPE_Q5_K || type == GGML_TYPE_Q6_K ||
               iq1_256_supported(type) || iq256_supported(type);
    };
    const bool hybrid_kq = topo_.is_hybrid && cpu_avx2_ok() && !cpu_avx512_ok() &&
                           (fine_avx2(f.gu_type) || fine_avx2(f.d_type));
    const int tpt = (any_exl3 && topo_.is_hybrid) || hybrid_kq
                        ? 16
                        : (cpu_avx512_ok() ? kTasksPerThread : (any_exl3 ? 12 : kTasksPerThreadAvx2));
    // One batch for the whole layer: an expert's down rows start once its own gate/up rows are done and quantized,
    // so there is no barrier between the three steps and the cores' speed differences cost one tail, not two.
    // The share of tasks follows the share of bytes of the two projections.
    gu_share = (double) f.down_off / (double) (f.down_off + f.d_row * (size_t) f.n_embd);
    fused_n_ = nb;
    fused_tail_ = threads;
    fused_d_tail_ = (threads + nb - 1) / nb;
    fused_gu_parts_ = (std::min)((int) f.n_ff, (std::max)(1, (int) std::lround(tpt * threads * gu_share / nb)));
    fused_d_parts_ = (std::min)((int) f.n_embd, (std::max)(1, (int) std::lround(tpt * threads * (1.0 - gu_share) / nb)));
    fused_gu_gran_ = 1;
    fused_d_gran_ = 1;
    if (f.down_sectors) {
        // Give each producer whole Q8_0 blocks. Grouped workers cut their own ranges.
        if (n_groups_ == 0 && !any_exl3 && f.n_ff % sectors::kQ8Block == 0) {
            fused_gu_gran_ = sectors::kQ8Block;
            fused_gu_parts_ = (std::min)(fused_gu_parts_, (int) f.n_ff / fused_gu_gran_);
            // Four or more full MXFP4 jobs are typically memory limited.
            // Limit the size of one fetch stream to four blocks so the last
            // job cannot leave a small subset of workers servicing a long run.
            if (nb >= 4 && f.gu_type == 39 && f.d_type == 39 && f.n_ff == 4096 &&
                f.n_embd == 768 && !topo_.is_hybrid && threads >= 8 && threads <= 20)
                fused_gu_parts_ = (std::max)(fused_gu_parts_, (int) f.n_ff / (4 * fused_gu_gran_));
        }
        // A whole tile shares the weight loads across both 32-row halves.
        fused_d_gran_ = 32;
        fused_d_parts_ = (std::min)(fused_d_parts_, (int) f.n_embd / fused_d_gran_);
        // A 64-output sector is shared by adjacent 32-output chunks.
        // Leave the entire producer queue intact. Pair only when the down
        // queue would split tiles and has at least three waves of work.
        if (n_groups_ == 0 && f.n_embd == 768 && f.n_ff == 4096 && f.gu_type == 39 &&
            f.d_type == 39 && !any_exl3 && !topo_.is_hybrid && nb * 12 >= 3 * threads &&
            fused_d_parts_ > 12) {
            fused_d_gran_ = 64;
            fused_d_parts_ = 12;
        }
        if (n_groups_ == 0 && f.n_embd % 64 == 0 && f.n_embd / 64 == threads) {
            fused_d_gran_ = 64;
            fused_d_parts_ = threads;
        }
    } else if (f.sparse_down) {   // column-major sparse down runs in 64- or 128-row blocks
        gu_share = 0.78;
        fused_gu_parts_ = (std::min)((int) f.n_ff, (std::max)(1, (int) std::lround(tpt * threads * gu_share / nb)));
        fused_d_gran_ = (f.n_embd % 128 == 0) ? 128 : 64;
        fused_d_parts_ = (std::max)(1, (int) f.n_embd / fused_d_gran_);
    }
    if (any_exl3) {
        fused_gu_gran_ = (any_stq && f.n_ff % 32 == 0) ? 32 : 16;
        fused_d_gran_ = kExl3Had;
        const int gu_blks = (std::max)(1, (int) f.n_ff / fused_gu_gran_);
        const int d_blks = (std::max)(1, (int) f.n_embd / fused_d_gran_);
        fused_gu_parts_ = (std::min)(fused_gu_parts_, gu_blks);
        // Keep down-proj at 128-row Hadamard block granularity (<=40 blocks) so E-core stragglers never hold 256-512 rows.
        fused_d_parts_ = topo_.is_hybrid ? d_blks : (std::min)(fused_d_parts_, d_blks);
    }
    if (nb > 0 && nb * (fused_gu_parts_ + fused_d_parts_) > 0xffff) {
        const int cap = (std::max)(2, 0xffff / nb);
        fused_gu_parts_ = (std::min)(fused_gu_parts_, (std::max)(1, cap / 2));
        fused_d_parts_ = (std::min)(fused_d_parts_, (std::max)(1, cap - fused_gu_parts_));
    }
    if (any_exl3) {
        if ((int) exl3_buf_.size() < nb) {
            exl3_buf_.reserve((size_t) nb);
            while (exl3_buf_.size() < (size_t) nb)
                exl3_buf_.emplace_back(std::make_unique_for_overwrite<Exl3PoolBuf>());
        }
        for (int e = 0; e < nb; ++e) {
            const int nt = (std::min)(jobs[e].nt, MAXT);
            for (int t = 0; t < nt; ++t) {
                exl3_buf_[(size_t) e]->g_state[t].store(0, std::memory_order_relaxed);
                exl3_buf_[(size_t) e]->u_state[t].store(0, std::memory_order_relaxed);
            }
        }
    }
    for (int e = 0; e < nb; ++e) {
        fused_[(size_t) e].gu_left.store(fused_gu_parts_, std::memory_order_relaxed);
        fused_[(size_t) e].ready.store(0, std::memory_order_relaxed);
    }
    // the split_by_groups lists cut rows their own way and keep the whole-expert quantize
    fused_stq_ = nb > 0 && n_groups_ == 0 && f.n_ff % kExl3Had == 0 && f.n_ff <= kNativeMaxFF &&
                 f.n_embd % kExl3Had == 0 && f.n_embd <= kExl3MaxN;
    for (int e = 0; fused_stq_ && e < nb; ++e) {
        const NativeFmt& jf = jobs[e].fmt ? *jobs[e].fmt : f;
        fused_stq_ = stq_pair_supported(jf.gu_type) && stq_pair_supported(jf.d_type) && jf.n_ff == f.n_ff &&
                     jf.n_embd == f.n_embd;
    }
    if (fused_stq_) {
        // gate and up apart doubles the gate/up tasks; the down rows in parts of about kStqDownRows rows, cut at 32
        // (two pair-major bands), so part_row_gran gives the last fused_tail_ parts a single cut
        fused_gu_parts_ *= 2;
        fused_d_gran_ = 32;
        fused_d_parts_ = (int) f.n_embd / kStqDownRows;
        for (int e = 0; e < nb; ++e) {
            FusedBlocks& fb = fused_blocks_[(size_t) e];
            fb.blocks_left.store((int) f.n_ff / kExl3Had, std::memory_order_relaxed);
            for (int b = 0; b < (int) f.n_ff / kExl3Had; ++b)
                fb.rows_left[b].store(2 * kExl3Had, std::memory_order_relaxed);
            for (int b = 0; b < (int) f.n_embd / kExl3Had; ++b) fb.out_left[b].store(kExl3Had, std::memory_order_relaxed);
        }
    }
    return nb * (fused_gu_parts_ + fused_d_parts_);
}

bool ExpertPool::start_split_multi_native(const NativeFmt& f, ExpertJobMulti* jobs, int n, const AfterDown* after) {
    if (n <= 0) return false;
    NativeBatchGate gate{batch_gate_};
    std::unique_lock hold(gate);
    pend_tasks_ = 0;
    pend_after_ = nullptr;
    if (n > kMaxSplitMulti) {
        // the whole layer runs here (no start/finish split), so this is where the host drains its share
        core::window_clock::Timer t(core::window_clock::Part::cpu_offload);
        run_split_multi_native_locked(f, jobs, n, after);
        hold.unlock();
        return false;
    }
    pend_t0_ = std::chrono::steady_clock::now();
    pend_after_ = after;
    int tasks = split_multi_batch(f, jobs, n, pend_gu_share_);
    idle_stop();
    batch_held_.store(true, std::memory_order_release);
    if (!f.sparse_down && n_groups_ > 0) {
        // each group's share of the rows in its own list, the same parts per expert in each
        const int G = n_groups_;
        group_gu_parts_ = (std::min)((int) f.n_ff / G, (std::max)(1, (fused_gu_parts_ + G - 1) / G));
        group_d_parts_ = (std::min)((int) f.n_embd / G, (std::max)(1, (fused_d_parts_ + G - 1) / G));
        group_tail_ = (std::max)(1, fused_tail_ / G);
        if (f.down_sectors) {
            // Equal spans keep the last down tasks from sharing the same input lines.
            group_tail_ = 0;
            group_d_parts_ = (std::min)(group_d_parts_, (int) f.n_embd / (G * fused_d_gran_));
        }
        for (int e = 0; e < n; ++e) fused_[(size_t) e].gu_left.store(G * group_gu_parts_, std::memory_order_relaxed);
        const int per = n * (group_gu_parts_ + group_d_parts_);
        tasks = G * per;
        mode_.store(9, std::memory_order_release);
        njobs_ = tasks;
        done_.store(0, std::memory_order_relaxed);
        const uint32_t ep = epoch_.load(std::memory_order_relaxed) + 1;
        head_.store(pack_head(ep, 0, 0), std::memory_order_relaxed);
        for (int g = 0; g < G; ++g) ghead_[g].h.store(pack_head(ep, (uint32_t) per, 0), std::memory_order_release);
        publish();
        pend_epoch_ = ep;
        pend_tasks_ = tasks;
        pend_n_ = n;
        hold.release();   // finish gives the published batch's gate back
        return true;
    }
    mode_.store(8, std::memory_order_relaxed);
    njobs_ = tasks;
    pend_epoch_ = begin_batch(tasks);
    pend_tasks_ = tasks;
    pend_n_ = n;
    hold.release();
    return true;
}

void ExpertPool::finish_split_multi_native() {
    // Only the driver whose start returned true owns the gate. Skip timing and release on a stray finish.
    if (!batch_held_.load(std::memory_order_acquire)) return;
    core::window_clock::Timer t(core::window_clock::Part::cpu_offload);
    if (pend_tasks_ > 0) {
        drain(-1, pend_epoch_);
        wait_done(pend_tasks_);
        if (pend_after_ != nullptr) {
            for (int e = 0; e < pend_n_; ++e)
                for (int t = 0; t < mjobs_[e].nt; ++t) (*pend_after_)(mjobs_[e], t, split_multi_[(size_t) e].ff[t]);
            pend_after_ = nullptr;
        }
        const double ms = std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - pend_t0_).count();
        ms_multi_gu += ms * pend_gu_share_;
        ms_multi_down += ms * (1.0 - pend_gu_share_);
        multi_bytes += (int64_t) pend_n_ * (int64_t) nfmt_->bytes;
        mode_.store(0, std::memory_order_relaxed);
        pend_tasks_ = 0;
        if (tune_low_ > 0) tune_step(ms, (double) pend_n_ * (double) nfmt_->bytes);
    }
    if (batch_held_.exchange(false, std::memory_order_acq_rel)) batch_gate_.release();
}

void ExpertPool::run_split_multi_native(const NativeFmt& f, ExpertJobMulti* jobs, int n, bool decode, const AfterDown* after) {
    core::window_clock::Timer t(core::window_clock::Part::cpu_offload);
    NativeBatchGate gate{batch_gate_};
    std::unique_lock hold(gate);
    const auto t0 = std::chrono::steady_clock::now();
    run_split_multi_native_locked(f, jobs, n, after);
    if (decode && tune_low_ > 0 && n > 0)
        tune_step(std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - t0).count(),
                  (double) n * (double) f.bytes);
}

void ExpertPool::run_split_multi_native_locked(const NativeFmt& f, ExpertJobMulti* jobs, int n, const AfterDown* after) {
    if (n <= 0) return;
    // more distinct experts than buffers: run them in batches
    for (int b0 = 0; b0 < n; b0 += kMaxSplitMulti) {
        const int nb = (std::min)(kMaxSplitMulti, n - b0);
        const auto a = std::chrono::steady_clock::now();
        double gu_share = 0;
        run_phase(8, split_multi_batch(f, jobs + b0, nb, gu_share));
        for (int e = 0; after != nullptr && e < nb; ++e)
            for (int t = 0; t < jobs[b0 + e].nt; ++t) (*after)(jobs[b0 + e], t, split_multi_[(size_t) e].ff[t]);
        // the three steps are not timed apart: the batch's time is shared out by the bytes of the two projections
        const double ms = std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - a).count();
        ms_multi_gu += ms * gu_share;
        ms_multi_down += ms * (1.0 - gu_share);
    }
    multi_bytes += (int64_t) n * (int64_t) f.bytes;
    mode_.store(0, std::memory_order_relaxed);
}

void ExpertPool::parallel_for(int n_tasks, ParallelFn fn, void* ctx) {
    if (n_tasks <= 0 || fn == nullptr) return;
    if (n_ <= 1 || active_.load(std::memory_order_relaxed) <= 1 || n_tasks == 1) {
        for (int i = 0; i < n_tasks; ++i) fn(ctx, i);
        return;
    }
    batch_gate_.acquire();
    par_fn_ = fn;
    par_ctx_ = ctx;
    // The batch head has a 16-bit count. Workers report indices in the caller's full range.
    for (int base = 0; base < n_tasks;) {
        par_base_ = base;
        const int chunk = (std::min)(0xffff, n_tasks - base);
        run_phase(10, chunk);
        base += chunk;
    }
    par_fn_ = nullptr;
    par_ctx_ = nullptr;
    mode_.store(0, std::memory_order_relaxed);
    batch_gate_.release();
}

}  // namespace basalt::kernels::cpu
