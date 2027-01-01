// include/basalt/kernels/cpu/pool.hpp - the CPU expert pool.
//
// A layer runs TEN experts against ONE activation, and the expert kernel is DRAM-bound, tracking core count almost
// exactly.  So the pool's job is not to be clever - it is to keep every physical core reading expert bytes for the
// whole layer, and to be cheap enough that ten dispatches per layer cost less than one expert.
//
// WHY A FLAT BATCH AND NOT A RING.  A lock-free SPMC ring is what you need when jobs arrive while others are still
// being computed.  Here they cannot: the host must SUM all ten outputs before the next layer starts, so a layer is a
// barrier by construction and the queue never holds more than one batch.  A ring would add a wrap-around to get
// wrong and buy nothing.  What is kept is the part that matters: `head`/`done` are single fetch_add counters, one
// claim per worker, no lock.
//
// THE COMPLETION PROTOCOL, because this is where a pool usually goes wrong.  `run()` returns once `done == n`; it
// does not wait for the workers to park again, and the next batch does not wait for them either, because every claim
// carries its batch: `head` is one 64-bit word `epoch | njobs | index`, a claim is a CAS that only succeeds for the
// epoch the worker woke for, and a late worker's claim simply fails.  A worker still in the drain loop of a finished
// batch, or one that wakes late from a sleep, reads the atomic mode to choose a queue. It reads job data only after a
// successful claim. The host keeps the batch description intact until each claimed job signals `done`. A batch ends
// with its last job, so a worker descheduled between claims holds up nobody.
#pragma once

#include "basalt/kernels/cpu/expert.hpp"
#include "basalt/kernels/cpu/native_expert.hpp"
#include "basalt/platform/clock.hpp"
#include "basalt/platform/cpu.hpp"

#include <atomic>
#include <cstdio>
#include <memory>
#include <condition_variable>
#include <cstdint>
#include <functional>
#include <mutex>
#include <semaphore>
#include <thread>
#include <vector>

namespace basalt::kernels::cpu {
namespace sectors { struct Plan; }

/// One expert for the `nt` tokens of a verify window that were routed to it.  Every token's output is bitwise the
/// single-token job's.
struct ExpertJobMulti {
    const uint8_t* blob = nullptr;
    int nt = 0;
    const ActQ* act[MAXT] = {};
    float* out[MAXT] = {};
    /// a native pack's activations (the layer's `vec_dot_type`), one per token.
    const void* nact[MAXT] = {};
    /// optional per-job format override for v8 per-expert layers (falls back to batch format when null).
    const NativeFmt* fmt = nullptr;
    /// optional bit planes of the expert (iq_planes.hpp), computed in place of the blob; `planes_fill`: written from the
    /// blob while the rows are computed.
    uint8_t* planes = nullptr;
    bool planes_fill = false;
};

/// How worker threads are allocated across physical/logical CPU cores.  `All` uses every core and is the default; the
/// hybrid-aware ones are opt-in (--pool-affinity auto|p-cores).
using PoolAffinity = platform::CpuAffinity;
using CpuTopology = platform::CpuTopology;

using platform::detect_cpu_topology;

/// One logical processor per PHYSICAL core, so a worker is never scheduled onto an SMT sibling of another worker:
/// `hardware_concurrency()/2` workers on logical processors 0..N/2 could put every worker on a sibling pair and halve
/// the useful bandwidth - which shows up as "the CPU path is slower than the model says" with no clue why.
///
/// `skip_first` drops the first core, which is reserved for the host loop.
std::vector<int> physical_cores(bool skip_first, PoolAffinity affinity = PoolAffinity::All);

/// The pool's worker count when the operator gave none: every physical core the affinity allows, except that a hybrid CPU
/// (`Auto` or `P-cores`) takes its P-cores less the host thread and then (`Auto`) every E-core, and a cgroup CPU quota
/// caps the workers and the host thread together.  `cpus`: the logical CPUs of all cores (0: not known); `Auto` leaves an
/// eighth of them, at least two, free beside the host thread as long as half the E-cores stay (a CPU with SMT siblings has
/// them free anyway).
/// A pure function of the machine's counts, so a model sizes its pool without the program layer.
int auto_pool_workers(int worker_cores, int p_cores, int e_cores, bool hybrid, double cpu_quota, PoolAffinity affinity, int cpus);
/// The smaller count the auto affinity's pool measures against auto_pool_workers on a hybrid CPU (ExpertPool's tuning):
/// half the E-cores, under the same caps.  0 when the two are equal (not hybrid, or the caps bind both).
int auto_pool_low_workers(int worker_cores, int p_cores, int e_cores, bool hybrid, double cpu_quota, int cpus);
/// A pool's start-up size: the threads it starts, and `low` (0: none), a smaller count it measures against them.
struct PoolCount {
    int workers = 1;
    int low = 0;
};
/// Pure start-up sizing from CPU topology counts and cgroup quota.  With default affinity (`!affinity_given`):
/// - hybrid CPUs compare all E-cores (capped so an eighth of logical CPUs, at least two, stay free) against half the
///   E-cores (auto_pool_low_workers);
/// - non-hybrid SMT CPUs (`p_threads > p_cores`) compare physical worker cores (`low`) against adding half the SMT
///   siblings (leaving at least two logical processors beside the host thread for the OS and GPU driver, and clamped
///   by `cpu_quota`), so ExpertPool's ABBA tuner keeps the SMT threads only when they beat physical cores by >2%.
/// - single-class guests without visible SMT compare the full count to two thirds when at least 12 workers fit.
PoolCount auto_pool_count(int worker_cores, int p_cores, int p_threads, int e_cores, bool hybrid, double cpu_quota,
                          bool affinity_given, PoolAffinity affinity, int cpus = 0, bool guest_topology = false);
/// The start-up worker count: `given` when positive (--pool-workers), else auto_pool_count over this machine's topology
/// and cgroup quota.  It holds whatever the quant and the cards, so no model decides it.
PoolCount start_pool_workers(int given, bool affinity_given, PoolAffinity affinity, bool tune_guest = true);

class ExpertPool {
public:
    static int part_row_gran_split(int part, int parts, int rows, int gran, int tail);
    /// `n_workers` is the worker count (at least 1); the caller sizes it (see auto_pool_workers).  Workers are never
    /// pinned to single cores: on hybrid CPUs with `PCores`, each worker's processor mask is restricted to the
    /// performance cores while the OS places workers inside them (`Auto` and `All` stay unpinned); on multi-L3
    /// non-hybrid hosts they are balanced across multi-core L3 groups.  Each worker owns one `ExpertScratch`, so
    /// nothing in the token path allocates.
    ///
    /// The host thread joins the drain: `run()` claims jobs itself instead of spinning on `done_`, so the pool uses
    /// every core.
    explicit ExpertPool(int n_workers, PoolAffinity affinity = PoolAffinity::All);
    /// `n.workers` threads; with `n.low` between 1 and the threads, the first decode windows' CPU shares measure `n.low`
    /// active workers against all of them and keep the faster count (the tuning, below).
    ExpertPool(PoolCount n, PoolAffinity affinity);
    /// The watchdog's view of the pool: the batch, the counters, every thread's state.
    void diag(std::FILE* f) const;
    ~ExpertPool();
    ExpertPool(const ExpertPool&) = delete;
    ExpertPool& operator=(const ExpertPool&) = delete;

    int workers() const { return n_; }
    /// How many of the workers take work.  The rest sleep until the count reaches them and never claim.
    int active_workers() const { return active_.load(std::memory_order_relaxed); }
    /// Change the active worker count live, clamped to 1..workers(); returns the count in effect.  The threads stay as
    /// created.  Host thread only, between batches: it waits for every worker to park first.  Work is split by the
    /// active count, so a given count always cuts the same tasks, and outputs do not depend on the count.
    int set_active_workers(int k);
    bool is_hybrid() const { return topo_.is_hybrid; }
    int p_cores() const { return topo_.p_cores; }
    int p_threads() const { return topo_.p_threads; }
    int e_cores() const { return topo_.e_cores; }
    PoolAffinity affinity() const { return affinity_; }

    /// A native pack's layer (ggml-cpu arithmetic, `nact` activations): every expert split by rows across all threads.
    /// The batch paths take turns: the protocol holds ONE batch at a time, so a pool shared by two tiers
    /// (ExpertTierSpec::shared_pool, the split's two cards) has its drivers block until the other's batch is done -
    /// which is what one worker budget for both cards means: all workers serve whichever card has CPU work.
    /// `decode`: the layer is a decode window's CPU share, which the tuning counts (start/finish pairs always count).
    /// `after`: called on the caller's thread for every job and token of it once their outputs stand, with the down
    /// product's FP32 input (not for the EXL3 family's formats, which keep none).
    using AfterDown = std::function<void(const ExpertJobMulti& job, int token, const float* h)>;
    void run_split_multi_native(const NativeFmt& f, ExpertJobMulti* jobs, int n, bool decode = false,
                                const AfterDown* after = nullptr);
    /// run_split_multi_native in two halves: start publishes the layer's batch, which the workers take while the caller
    /// does other work; finish joins them and returns once every part is done. A layer of more than kMaxSplitMulti
    /// experts runs whole in start. Returns true iff the batch was left running and the caller owns the pool gate until
    /// finish_split_multi_native (false for n <= 0 or n > kMaxSplitMulti, where the gate is not held). `jobs` and their
    /// buffers stay untouched until finish returns. One driver holds the pool from start to finish; another driver's
    /// batch waits for finish.
    bool start_split_multi_native(const NativeFmt& f, ExpertJobMulti* jobs, int n, const AfterDown* after = nullptr);
    void finish_split_multi_native();
    /// True when no async split-multi batch is active, the pool has no worker threads (so the host must drain it),
    /// or every task of the pending async batch has completed. It never blocks; only the driver whose start returned
    /// true may ask, and it still calls finish_split_multi_native.
    bool split_multi_done() const {
        return !batch_held_.load(std::memory_order_acquire) || n_ <= 0 || pend_tasks_ <= 0 ||
               done_.load(std::memory_order_acquire) >= (uint32_t) pend_tasks_;
    }

    /// Runs `fn(ctx, i)` for `i` in `[0, n_tasks)` across the pool's active workers and the calling thread.
    /// Non-reentrant (holds the pool batch gate); `fn` must not throw or call back into the pool.
    using ParallelFn = void (*)(void* ctx, int idx);
    void parallel_for(int n_tasks, ParallelFn fn, void* ctx);

    /// Pins worker i to the logical processors of `groups[i % groups.size()]` (one L3 cache each, platform::cpu_l3_groups)
    /// and from then on cuts each native batch's rows into one contiguous range per group (group_rows): a worker takes the
    /// tasks of its own group's range first and then the others', so what a group read into its L3 before the batch
    /// (warming the same ranges between batches) is read from there. A down task whose expert's gate/up rows are not done
    /// runs gate/up tasks of any group meanwhile, so no group waits on another group's unclaimed work. False, with
    /// nothing changed, unless 2..kMaxGroups groups and at least as many workers (and on Windows).
    /// `cores` (one list a group, optional): the processors the workers of a group stand on, one each, in turn; without it a worker may run on any of
    /// its group's, two of them on one core and one of them beside the host's thread.
    bool split_by_groups(const std::vector<std::vector<int>>& groups, const std::vector<std::vector<int>>& cores = {});
    static constexpr int kMaxGroups = 4;
    int groups() const { return n_groups_; }
    /// The group of the processor the calling thread runs on (0 without split_by_groups).
    int group_here() const;
    /// Warming (with split_by_groups): byte ranges read into the caches of the group that computes them, by the parked
    /// workers, until the next batch. warm_clear empties the list, warm_expert adds each group's rows of an expert's blob
    /// (its gate and up rows, then its down rows: the way a batch reads them), warm_start runs the list (again after a
    /// batch: on from where it stopped), warm_stop ends the work. One thread drives them, the one that runs the batches.
    /// lab: two threads that both run batches (LAB_PAIR) have a list each (`list` 0 or 1): while the other one's batch is at work, a list is neither emptied nor run, and that layer goes without.
    void warm_clear(int list = 0, bool mine = false);   ///< `mine`: the batch at work is this driver's own (it holds the gate)
    void warm_expert(const NativeFmt& f, const uint8_t* blob, int list = 0);
    void warm_start(int list = 0);
    void warm_stop() { idle_stop(); }
    /// Rows [lo, hi) of `rows` that group g of `groups` takes.
    static void group_rows(int g, int groups, int rows, int& lo, int& hi) {
        lo = (int) ((int64_t) rows * g / groups);
        hi = (int) ((int64_t) rows * (g + 1) / groups);
    }
    static constexpr int kMaxSplitMulti = 96;
    /// Row-range tasks per thread in each phase of the multi-token paths.  The cores differ in speed, so a thread
    /// that finishes early claims another: the more and smaller the tasks, the shorter the wait for the slowest one
    /// at the end of a phase, until the claim traffic and the short streams cost more than the tail they remove.
    static constexpr int kTasksPerThread = 12;
    static constexpr int kTasksPerThreadAvx2 = 8;   // the native multi-token path on AVX2
    /// Work for the parked workers between batches (not the host thread): `fn(ctx, job, workers, stop)` runs once per
    /// job index, `jobs` of them (0: one per active worker), with `workers` the active count, and must return soon after
    /// `stop` reads true.  A worker runs its jobs one after another, and a worker can miss the batch, so a job must not
    /// wait for a job after it in index order.  Returns at once unless a driver holds the batch gate (a batch in
    /// flight), which it waits for: the idle work must never overlap a batch, and the gate is what keeps the `mode_`
    /// switch to idle from racing a batch's in-flight claims.  The next batch, `idle_stop`
    /// or the destructor raises `stop`, ends the claims and waits for every claimed job to return, so the work never
    /// overlaps a batch; it must not write anything a batch reads.
    using IdleFn = void (*)(void* ctx, int worker, int workers, const std::atomic<bool>& stop);
    void idle_start(IdleFn fn, void* ctx, int jobs = 0);
    void idle_start_locked(IdleFn fn, void* ctx, int jobs);   // the caller holds the gate
    void idle_stop();
    /// Wait for all the submitted idle jobs for ctx. False if they were preempted or never published.
    /// Use only for bounded jobs that finish without a stop signal. A false result still drains claimed jobs.
    bool idle_finish(const void* ctx);
    /// The native batches' time shared out by bytes, accumulated ms: gate/up rows, the intermediate quantization, down rows.
    double ms_multi_gu = 0, ms_multi_q = 0, ms_multi_down = 0;
    int64_t multi_bytes = 0;

    /// Total `_mm_pause` iterations spent waiting are not counted - see the note on the
    /// atomics below.  Counting needs a LOCKED read-modify-write in the park loop, which would add to the
    /// contention being measured.
    long long pauses() const { return 0; }

    /// **A PARKED WORKER WAITS THIS LONG, THEN SLEEPS.**  The park spins (see `kYieldEvery`) because a layer's
    /// batches are microseconds apart and a wake-up from the OS costs more than that.  But a wait that never ends
    /// keeps every worker's core at 100% while the engine waits for a request.  Between requests the workers block on
    /// `sleep_cv_`.
    /// NOT only between requests: with most experts in VRAM many layers have no CPU work, so the workers also sleep
    /// mid-request - which the claim protocol above must survive.
    static constexpr std::chrono::milliseconds kSpinBeforeSleep{20};
    /// A parked worker pauses, and yields its core once every this long until the next batch or the sleep: a thread
    /// the OS queued behind it (a worker taken off this core in the middle of its task when the threads outnumber the
    /// cores, or another program's) waits at most this long.  With nothing else runnable the yield returns at once.
    /// Between the yields the spin makes no system call: one per check would draw power the cores still working lack.
    static constexpr std::chrono::microseconds kYieldEvery{50};
    /// A pool wait that sees no completion for this long is a bug; the engine stops with a message instead of
    /// spinning forever, and the server starts it again.
    static constexpr std::chrono::seconds kStall{60};

    /// **THE TUNING of a pool started with a low count** (PoolCount).  Only decode windows' CPU shares count: every
    /// start/finish pair (and a prompt's rows where they run as such windows), and the run_split_multi_native calls
    /// marked `decode`; a prompt's experts batched per expert do not.  A run is timed from its start to its return -
    /// what the host waits for, overlap included - and the time is divided by the experts' bytes it read, so the
    /// layers' different CPU shares weigh by their size.  Not per task: the task count follows the active count.
    /// Runs go in blocks of kTuneRuns: one warm-up block with every worker (first touches, cold caches), not counted,
    /// then kTuneBlocks blocks in the order low, high, high, low, ..., which cancels a steady drift.  A decode window
    /// runs one pair per layer with CPU experts, so a block spans a window or more of the model's layers.
    static constexpr int kTuneRuns = 128;
    static constexpr int kTuneBlocks = 8;
    /// The count `run` (0-based, pairs since the start) runs with: `low` or `high`, 0 once the measurement is over.
    static int tune_count(int run, int low, int high);
    /// The count kept from each count's time per byte: the fewer workers when within kTuneMargin of all of them, so
    /// a tie leaves the cores to the rest of the process.
    static constexpr double kTuneMargin = 0.02;
    static int tune_pick(int low, int high, double low_time, double high_time);

private:
    ExpertPool(int n_workers, int low_workers, PoolAffinity affinity);
    void worker(int id);
    void drain(int id, uint32_t epoch);
    void run_phase(int mode, int n_tasks);
    /// Rows [r0, r1) of expert `e` of the native batch: gate/up with SwiGLU into the split buffer, the intermediate's
    /// quantization, and the down projection into the job's outputs.
    /// `which`: 0 the gate rows only, 1 the up rows only (a fused_stq_ batch), -1 both.
    void native_gu_range(int e, int r0, int r1, int which = -1);
    void native_quantize(int e);
    /// After gate/up rows [r0, r1) of expert `e` (`which` as native_gu_range): the task that completes the expert's
    /// rows quantizes its intermediate, or with `fused_stq_` the task that completes a block's rows finishes that block.
    void gu_rows_done(int e, int r0, int r1, int which);
    /// After down rows [r0, r1) of expert `e` in a fused_stq_ batch: the task that completes a 128-row block of the
    /// output finishes it.
    void down_rows_done(int e, int r0, int r1);
    /// A down part that finds its expert's intermediate not yet quantized: prefetch its `bytes` of down rows at `p`
    /// while the gate/up parts finish, stopping early once they have.
    void prefetch_until_ready(int e, const uint8_t* p, size_t bytes) const;
    void native_down_range(int e, int r0, int r1);
    /// Claim the next job of batch `epoch`, or -1 (that batch is exhausted, or it is not the current one).
    int claim(uint32_t epoch);
    /// claim() on `head`, and only an index below `limit`.
    static int claim_from(std::atomic<uint64_t>& head, uint32_t epoch, uint32_t limit);
    /// The grouped native batch (mode 9): `id` >= 0 a worker, -1 the host thread.
    void drain_groups(int id, uint32_t epoch);
    /// Task i of group g's list: its gate/up parts of every expert, then its down parts.
    void run_group_task(int g, int i, uint32_t epoch);
    /// Before a down part of expert e: gate/up tasks of any group until e's intermediate is ready, then its `down_bytes`
    /// of down rows at `down` into the cache (prefetch_until_ready).
    void help_until_ready(int e, uint32_t epoch, const uint8_t* down, size_t down_bytes);
    /// Publish the batch whose description the caller has just written: reset `done`, then `head`, then the epoch.
    uint32_t begin_batch(int n);
    void host_idle();
    /// The host's waits, bounded by `kStall`.
    void wait_parked(const char* what);
    void wait_done(int n);
    /// The wait of a fused batch's down part for its expert's quantized intermediate, bounded the same way.
    void wait_ready(int e);
    /// After a stall was logged: release the GPU's waits, then stop the process.
    [[noreturn]] static void stalled();
    /// Bump `epoch_`, and wake the workers that went to sleep.  Every publish goes through here.
    void publish();
    /// set_active_workers with the gate held.
    void set_active_locked(int k);
    /// One finished pair of the tuning: its time and bytes, then the next run's count (gate held).
    void tune_step(double ms, double bytes);
    // the tuning: the low count (0 once done or never), pairs so far, and per count (low, high) its ms and bytes
    int tune_low_ = 0, tune_run_ = 0;
    double tune_ms_[2] = {}, tune_bytes_[2] = {};

    /// The batch paths' driver gate: the protocol holds ONE batch at a time (see run_split_multi_native).  A gate, not
    /// a mutex, because a start/finish pair's release may land on another thread (a decode window's finish_cpu runs
    /// on the joiner).  A pool shared by two tiers (ExpertTierSpec::shared_pool) has its drivers take turns.
    std::binary_semaphore batch_gate_{1};
    std::atomic<bool> batch_held_{false};   // a start/finish pair holds the gate
    void run_split_multi_native_locked(const NativeFmt& f, ExpertJobMulti* jobs, int n, const AfterDown* after = nullptr);   // the caller holds the gate
    int n_ = 0;
    /// Workers with id < active_ take work, the others block in `active_.wait`; written only while every worker is
    /// parked, before the next publish, and notified.
    std::atomic<int> active_{0};
    // ---- EACH ATOMIC GETS ITS OWN CACHE LINE.
    //
    // `head_`, `done_`, `parked_` and `epoch_` are the four that workers and the host contend on; sharing a cache
    // line they would invalidate each other on every access.  The line the host must WRITE to publish work
    // (`epoch_`) must not be hammered by the very threads waiting for it, so the parked spin carries no counter (a
    // locked read-modify-write per iteration) and `alignas(64)` stops the four sharing.  `parked_` is read only by
    // `set_active_workers` and the diagnostics.
    // Diagnostics: each worker's state (kParked, kSleeping, kBetween, or the job it runs) and the host's (kIdle,
    // kWaitParked, kWaitDone, or its job), printed by the serve watchdog through `diag`
    static constexpr int32_t kParked = -1, kSleeping = -2, kBetween = -3, kIdle = -10, kWaitParked = -11,
                             kWaitDone = -12;
    std::unique_ptr<std::atomic<int32_t>[]> wstate_;
    std::atomic<int32_t> hstate_{kIdle};
    std::atomic<int64_t> hstate_ms_{0};
    alignas(64) std::atomic<uint64_t> head_{0};   // epoch << 32 | njobs << 16 | next index
    alignas(64) std::atomic<uint32_t> done_{0};
    alignas(64) std::atomic<uint32_t> parked_{0};
    alignas(64) std::atomic<uint32_t> epoch_{0};
    alignas(64) std::atomic<bool> stop_{false};
    // The sleep after `kSpinBeforeSleep`.  `sleepers_` is how `publish` knows whether anyone needs waking, so the
    // token path pays one uncontended load per publish and never takes the mutex while the workers spin.
    alignas(64) std::atomic<uint32_t> sleepers_{0};
    std::mutex sleep_mu_;
    std::condition_variable sleep_cv_;
    std::chrono::microseconds spin_before_sleep_{kSpinBeforeSleep};
    std::vector<std::thread> threads_;
    // idle work (mode 7): one job per worker index
    IdleFn idle_fn_ = nullptr;
    void* idle_ctx_ = nullptr;
    bool idle_live_ = false;
    alignas(64) std::atomic<bool> idle_halt_{false};
    int njobs_ = 0;
    std::atomic<int> mode_{0};   // 7 idle work, 8 native, 9 grouped native, 10 parallel_for
    int par_base_ = 0;
    ParallelFn par_fn_ = nullptr;
    void* par_ctx_ = nullptr;
    ExpertJobMulti* mjobs_ = nullptr;
    struct SplitBufMulti {
        alignas(64) float ff[MAXT][kNativeMaxFF];
        alignas(64) float exl3_u[MAXT][kNativeMaxFF];   // pre-Hadamard up rows for 16-row EXL3 pool splitting
        ActQ a2[MAXT];
        alignas(64) uint8_t hq[MAXT][kNativeHBytes];   // native down activations
    };
    const NativeFmt* nfmt_ = nullptr;
    // run_split_multi_native's one batch per layer (mode 8): per expert, the gate/up parts left to do and whether its
    // intermediate is quantized
    struct alignas(64) FusedExpert {
        std::atomic<int> gu_left{0};
        std::atomic<int> ready{0};
    };
    std::unique_ptr<FusedExpert[]> fused_;
    // A batch whose experts are all STQ on both projections, with the same shapes in whole 128-row blocks
    // (`fused_stq_`), finishes an expert's intermediate a block at a time, and its tasks are finer: the gate and the up
    // rows of a part are two tasks, and the down rows come in parts smaller than the 128-row output blocks, each block
    // finished by the part that completes it.  Per expert, the rows each block of the intermediate and of the output
    // still waits for.
    struct FusedBlocks;
    std::unique_ptr<FusedBlocks[]> fused_blocks_;
    bool fused_stq_ = false;
    static constexpr int kStqDownRows = 64;   ///< a fused_stq_ batch's down rows per part, before the short tail parts
    // split_by_groups: the groups, each worker's, each logical processor's (-1: none), and per group the head of its
    // task list (epoch << 32 | tasks << 16 | next index); the gate/up and down parts per expert in each list
    int n_groups_ = 0;
    std::vector<int> worker_group_, cpu_group_;
    struct alignas(64) GroupHead {
        std::atomic<uint64_t> h{0};
    };
    GroupHead ghead_[kMaxGroups];
    int group_gu_parts_ = 1, group_d_parts_ = 1, group_tail_ = 1;
    /// part_row over `rows` rows with `tail` quarter-size parts at the end.
    static int part_row_tail(int part, int parts, int rows, int tail);
    // warming: per group its byte spans in the order they are read and the next one to claim
    struct WarmSpan {
        const uint8_t* p;
        uint32_t n;
    };
    struct WarmList {
        ExpertPool* pool = nullptr;
        bool skip = true;   // its owner's word: not to be filled or run until it could be emptied
        std::vector<WarmSpan> spans[kMaxGroups];
        std::atomic<int> next[kMaxGroups] = {};
    } warm_[2];
    mutable std::atomic<uint64_t> warm_sink_{0};
    static void warm_work(void* ctx, int worker, int workers, const std::atomic<bool>& stop);
    int fused_n_ = 0, fused_gu_parts_ = 1, fused_d_parts_ = 1, fused_tail_ = 1;
    int fused_gu_gran_ = 1, fused_d_gran_ = 1;
    /// The first row of `part` of `parts` over `rows` rows (`part == parts` gives `rows`): equal parts, then
    /// `fused_tail_` quarter-size ones.
    int part_row(int part, int parts, int rows) const;
    /// Granularity-aligned variant for STQ/EXL3 (exact multiples of `gran`, single-block tail, zero empty tasks).
    int part_row_gran(int part, int parts, int rows, int gran) const;
    /// Sets up one batch of at most kMaxSplitMulti experts: its parts per expert; the tasks it makes and the gate/up
    /// share of its bytes.
    int split_multi_batch(const NativeFmt& f, ExpertJobMulti* jobs, int n, double& gu_share);
    // a started batch: its epoch, tasks (0: none), experts, gate/up share and start
    uint32_t pend_epoch_ = 0;
    int pend_tasks_ = 0, pend_n_ = 0;
    const AfterDown* pend_after_ = nullptr;
    double pend_gu_share_ = 0;
    std::chrono::steady_clock::time_point pend_t0_{};
    std::unique_ptr<sectors::Plan[]> sector_plans_;
    bool sector_plans_tried_ = false;
    std::vector<SplitBufMulti> split_multi_;
    struct Exl3PoolBuf;
    std::vector<std::unique_ptr<Exl3PoolBuf>> exl3_buf_;   ///< lazy once-per-expert prepped Exl3Act cache (empty for non-EXL3/STQ)
    PoolAffinity affinity_ = PoolAffinity::All;
    CpuTopology topo_;
};

}  // namespace basalt::kernels::cpu
