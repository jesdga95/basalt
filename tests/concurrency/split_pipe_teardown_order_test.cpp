// tests/concurrency/split_pipe_teardown_order_test.cpp - the split-pipeline worker's teardown ordering.
//
// The serving core's split pipeline (Runtime::SplitPipe, src/program/serve/batch_round.cpp:574) runs card-1
// stage 1 on a worker thread against raw ModelSession* pointers captured at launch (make_job,
// batch_round.cpp:827; the worker's call is batch_round.cpp:605), while the sessions live in the derived
// runtime's members (SessionRuntime::sessions_, session_engine.cpp:1314). The worker must be joined before
// those members die - an error return (run_requests' Flow::error, runtime.cpp:601-616) or an unwinding
// exception destroys the derived members before ~Runtime's own stop_split_pipeline (runtime.cpp:21) would
// join it, and the worker still inside decode_batch_stage1 would touch freed sessions. ~SessionRuntime
// (session_engine.cpp:61) therefore joins the worker in the derived destructor, ahead of every member's
// destruction; this test pins that ordering.
//
// SplitPipe is TU-local to batch_round.cpp and SessionRuntime needs a loaded model plus a two-card split,
// so this test mirrors the structure exactly - a base whose destructor joins the worker, a derived whose
// members the worker touches, a pipe with the same launch/shutdown mechanics - and pins the ordering
// invariant with causal flags, no timing:
//   (1) the fixed ordering: the worker completes the in-flight job and exits before any session is destroyed;
//   (2) shutdown completes an in-flight job rather than abandoning it (the property (1) relies on);
//   (3) --demo-broken: the broken ordering lets the worker touch freed sessions - observable only under
//       -fsanitize=address (heap-use-after-free); a non-ASan build skips it (exit 77).
#include <atomic>
#include <condition_variable>
#include <cstdio>
#include <functional>
#include <memory>
#include <mutex>
#include <string>
#include <thread>
#include <vector>

// ASan detection, both compilers: GCC defines __SANITIZE_ADDRESS__; clang only has the builtin
// __has_feature(address_sanitizer). --demo-broken runs only when the build actually carries ASan.
#if defined(__has_feature)
#  if __has_feature(address_sanitizer)
#    define ASAN_BUILD 1
#  endif
#endif
#if defined(__SANITIZE_ADDRESS__)
#  define ASAN_BUILD 1
#endif

namespace {
int failures = 0;
void check(bool ok, const char* what) {
    std::printf("%s %s\n", ok ? "ok  " : "FAIL", what);
    if (!ok) ++failures;
}

// Causal order of the events the assertions compare: every participant stamps ++g_seq (seq_cst). The
// worker's stage-1 completion, the worker's exit, and each session's destruction are stamped through it.
std::atomic<int64_t> g_seq{0};
std::atomic<int64_t> g_worker_exited_at{0};

// What each session saw, recorded by its destructor (the destroying thread only, so plain appends are safe):
// the worker's stage-1 completion stamp, its own destruction stamp, whether the worker's marker write
// landed while it was alive, and how many of its payloads the worker read.
struct SessionFate {
    int64_t stage1_done_at = 0;
    int64_t destroyed_at = 0;
    bool marker_seen = false;
    int64_t reads = 0;
};
std::vector<SessionFate> g_fates;

void reset_world() {
    g_seq.store(0);
    g_worker_exited_at.store(0);
    g_fates.clear();
}

// Mirrors basalt::model::ModelSession: the worker's stage 1 reads its payload (the session's KV/window
// data) through the raw pointer captured at launch, and writes a marker into it.
struct FakeSession {
    explicit FakeSession(size_t n = 64) : payload(n, 0xA5) {}
    ~FakeSession() {
        SessionFate f;
        f.stage1_done_at = stage1_done_at.load();
        f.destroyed_at = ++g_seq;
        f.marker_seen = payload.size() > 32 && payload[32] == 0xC3;
        f.reads = stage1_reads.load();
        g_fates.push_back(f);
        destroyed_at.store(f.destroyed_at);
        payload.assign(payload.size(), 0x5A);   // poison what is left of it
    }
    std::vector<uint8_t> payload;
    std::atomic<int64_t> stage1_reads{0};
    std::atomic<int64_t> stage1_done_at{0};
    std::atomic<int64_t> destroyed_at{0};
};

// Mirrors Runtime::SplitPipe (src/program/serve/batch_round.cpp:574): the same mu/cv/stop/pending/done/cur
// mechanics, the same worker loop (wait for pending||stop; a picked-up job always completes; exit only when
// stop and nothing is pending), the same shutdown (stop, notify, join - an in-flight job finishes first,
// batch_round.cpp:638). stage1 stands in for the worker's decode_batch_stage1 call (batch_round.cpp:605);
// the real one is a model method, here it is injected so the test can gate it.
struct FakePipe {
    struct Job {
        std::vector<FakeSession*> ss;   // raw pointers, captured at launch - mirrors make_job's slot_session pointers
        std::vector<int> rq;            // per-slot decode positions - mirrors SplitPipeJob::rq
    };
    std::function<void(std::vector<FakeSession*>&, std::vector<int>&)> stage1;
    std::mutex mu;
    std::condition_variable cv;
    std::thread worker;
    bool stop = false;
    bool pending = false;
    bool done = false;
    std::unique_ptr<Job> cur;

    ~FakePipe() { shutdown(); }

    void ensure_worker() {
        if (worker.joinable()) return;
        stop = false;
        worker = std::thread([this] {
            for (;;) {
                Job* job = nullptr;
                {
                    std::unique_lock<std::mutex> lk(mu);
                    cv.wait(lk, [this] { return pending || stop; });
                    if (stop && !pending) {
                        g_worker_exited_at.store(++g_seq);   // the real worker just returns; the stamp is the mirror's
                        return;
                    }
                    pending = false;
                    job = cur.get();
                }
                stage1(job->ss, job->rq);   // runs unlocked, as the real stage 1 does (disjoint card)
                {
                    std::lock_guard<std::mutex> lk(mu);
                    done = true;
                }
                cv.notify_one();
            }
        });
    }

    void launch(std::unique_ptr<Job> job) {
        ensure_worker();
        {
            std::lock_guard<std::mutex> lk(mu);
            cur = std::move(job);
            done = false;
            pending = true;
        }
        cv.notify_one();
    }

    void shutdown() {
        if (!worker.joinable()) return;
        {
            std::lock_guard<std::mutex> lk(mu);
            stop = true;
        }
        cv.notify_one();
        worker.join();
    }
};

// Mirrors Runtime: owns the pipe; its destructor stops the pipeline (~Runtime, runtime.cpp:14) - too late
// for the derived class's members, which is why the derived destructor joins the worker first. freeing_done
// is set just before the join: every derived member is already destroyed at that point.
struct FakeBase {
    FakePipe pipe;
    std::atomic<bool> freeing_done{false};
    virtual ~FakeBase() {
        freeing_done.store(true);
        pipe.shutdown();
    }
};

// The broken ordering: it owns the sessions the worker touches and has no destructor, so the members are
// destroyed before ~FakeBase's stop joins the worker.
struct FakeDerivedBroken : FakeBase {
    std::vector<std::unique_ptr<FakeSession>> sessions_;
};

// The fixed ordering, as ~SessionRuntime (session_engine.cpp:61) does it: the derived destructor joins the
// worker before any member is destroyed. destroying marks the moment the destructor body begins - the
// sessions are still alive then, and stay alive until the join has returned.
struct FakeDerivedFixed : FakeBase {
    std::vector<std::unique_ptr<FakeSession>> sessions_;
    std::atomic<bool> destroying{false};
    ~FakeDerivedFixed() override {
        destroying.store(true);
        pipe.shutdown();   // the join ~SessionRuntime adds: stop_split_pipeline()
    }
};

// The worker's stage 1, gated: it announces that it holds the raw pointers, waits for the test to open the
// gate (the "GPU work" finishing while the command thread is already tearing down), then reads each
// session's payload through its pointer and writes the marker - the accesses decode_batch_stage1 makes. A
// payload still in its poison pattern is a live session; a poisoned one (0x5A) means the session was
// already destroyed, which is what the broken ordering produces.
std::function<void(std::vector<FakeSession*>&, std::vector<int>&)>
gated_stage1(std::atomic<bool>* in_stage1, std::atomic<bool>* gate_open) {
    return [in_stage1, gate_open](std::vector<FakeSession*>& ss, std::vector<int>& rq) {
        in_stage1->store(true);
        while (!gate_open->load(std::memory_order_acquire)) std::this_thread::yield();
        for (size_t i = 0; i < ss.size(); ++i) {
            FakeSession* s = ss[i];
            bool intact = true;
            for (uint8_t b : s->payload)
                if (b != 0xA5) { intact = false; break; }
            s->stage1_reads.fetch_add(intact ? 1 : 0);
            s->payload[32] = 0xC3;   // the marker write
            rq[i] += 1;
            s->stage1_done_at.store(++g_seq);
        }
    };
}

// (1) The fixed ordering, deterministically: the runtime is destroyed while the worker sits inside stage 1
// holding the sessions' raw pointers. With ~SessionRuntime joining the worker first, the job completes and
// the worker exits before any session is destroyed - and the worker's writes landed in live payloads.
void test_fixed_teardown_joins_worker_before_sessions_die() {
    reset_world();
    auto rt = std::make_unique<FakeDerivedFixed>();
    for (int i = 0; i < 2; ++i) rt->sessions_.push_back(std::make_unique<FakeSession>());
    std::atomic<bool> in_stage1{false}, gate_open{false};
    rt->pipe.stage1 = gated_stage1(&in_stage1, &gate_open);
    auto job = std::make_unique<FakePipe::Job>();
    for (auto& s : rt->sessions_) {
        job->ss.push_back(s.get());
        job->rq.push_back(0);
    }
    rt->pipe.launch(std::move(job));
    while (!in_stage1.load(std::memory_order_acquire)) std::this_thread::yield();   // the worker holds the pointers

    // The gate opens once the destructor body has begun: the mirror of the GPU finishing its stage 1 while
    // the command thread is blocked in the join inside ~SessionRuntime. The watcher takes the raw pointer
    // up front - by the time reset() has run, the object is gone.
    FakeDerivedFixed* raw = rt.get();
    std::thread watcher([&] {
        while (!raw->destroying.load(std::memory_order_acquire)) std::this_thread::yield();
        gate_open.store(true, std::memory_order_release);
    });
    rt.reset();   // blocks in the join until the worker has completed the job and exited
    watcher.join();

    check(g_fates.size() == 2, "(1) both sessions were destroyed");
    bool completed_first = true, exited_first = true, marker_landed = true, reads_seen = true;
    for (const SessionFate& f : g_fates) {
        completed_first = completed_first && f.stage1_done_at != 0 && f.destroyed_at != 0 &&
                          f.stage1_done_at < f.destroyed_at;
        exited_first = exited_first && g_worker_exited_at.load() != 0 && g_worker_exited_at.load() < f.destroyed_at;
        marker_landed = marker_landed && f.marker_seen;
        reads_seen = reads_seen && f.reads > 0;
    }
    check(completed_first, "(1) the in-flight job's stage 1 completed before the first session was destroyed");
    check(exited_first, "(1) the worker exited before the first session was destroyed (the join ran first)");
    check(marker_landed, "(1) the worker's writes landed in live payloads, not freed ones");
    check(reads_seen, "(1) the worker read every session's payload");
}

// (2) The property (1) relies on: shutdown completes a job the worker already picked up instead of
// abandoning it - the real SplitPipe::shutdown lets the in-flight job finish before the join returns
// (batch_round.cpp:638: the worker exits only when stop is set and nothing is pending).
void test_shutdown_completes_inflight_job() {
    reset_world();
    FakePipe pipe;
    FakeSession s;
    std::atomic<bool> in_stage1{false}, gate_open{false}, shutdown_begun{false};
    pipe.stage1 = gated_stage1(&in_stage1, &gate_open);
    auto job = std::make_unique<FakePipe::Job>();
    job->ss.push_back(&s);
    job->rq.push_back(0);
    pipe.launch(std::move(job));
    while (!in_stage1.load(std::memory_order_acquire)) std::this_thread::yield();

    std::thread watcher([&] {
        while (!shutdown_begun.load(std::memory_order_acquire)) std::this_thread::yield();
        gate_open.store(true, std::memory_order_release);
    });
    shutdown_begun.store(true);
    pipe.shutdown();   // blocks in the join until the worker has completed the in-flight job
    watcher.join();

    check(s.stage1_done_at.load() != 0, "(2) shutdown completed the in-flight job's stage 1");
    check(s.payload[32] == 0xC3, "(2) the job's marker write landed while the session was alive");
    check(g_worker_exited_at.load() != 0, "(2) the worker exited after completing the job");
    check(s.destroyed_at.load() == 0, "(2) the session outlived the shutdown - its owner destroys it next");
}

#ifdef ASAN_BUILD
// (3) The broken ordering, demonstrated: the runtime has no destructor, so the sessions are freed before
// ~FakeBase joins the worker; the gate then opens and the worker's stage 1 writes through the dangling
// pointers. Under -fsanitize=address this aborts with a heap-use-after-free report - the access
// ~SessionRuntime's join prevents. Run: ./split_pipe_teardown_order_test --demo-broken (built with
// -fsanitize=address).
void test_broken_teardown_touches_freed_sessions() {
    auto rt = std::make_unique<FakeDerivedBroken>();
    for (int i = 0; i < 2; ++i) rt->sessions_.push_back(std::make_unique<FakeSession>());
    std::atomic<bool> in_stage1{false}, gate_open{false};
    rt->pipe.stage1 = gated_stage1(&in_stage1, &gate_open);
    auto job = std::make_unique<FakePipe::Job>();
    for (auto& s : rt->sessions_) {
        job->ss.push_back(s.get());
        job->rq.push_back(0);
    }
    rt->pipe.launch(std::move(job));
    while (!in_stage1.load(std::memory_order_acquire)) std::this_thread::yield();

    // The gate opens once every derived member is destroyed (~FakeBase is about to join): the worker's
    // next access is to freed memory.
    FakeDerivedBroken* raw = rt.get();
    std::thread watcher([&] {
        while (!raw->freeing_done.load(std::memory_order_acquire)) std::this_thread::yield();
        gate_open.store(true, std::memory_order_release);
    });
    rt.reset();
    watcher.join();
    std::printf("FAIL: the broken ordering ran to completion without a use-after-free report\n");
    ++failures;
}
#endif
}  // namespace

int main(int argc, char** argv) {
    const bool demo_broken = argc > 1 && std::string(argv[1]) == "--demo-broken";
    if (demo_broken) {
#ifdef ASAN_BUILD
        test_broken_teardown_touches_freed_sessions();
        if (failures != 0) {
            std::printf("split_pipe_teardown_order_test: %d failure(s)\n", failures);
            return 1;
        }
        std::printf("split_pipe_teardown_order_test: the broken ordering was NOT caught\n");
        return 1;
#else
        std::printf("skip: --demo-broken needs a build with -fsanitize=address to observe the use-after-free\n");
        return 77;
#endif
    }
    test_fixed_teardown_joins_worker_before_sessions_die();
    test_shutdown_completes_inflight_job();
    if (failures != 0) {
        std::printf("split_pipe_teardown_order_test: %d failure(s)\n", failures);
        return 1;
    }
    std::printf("split_pipe_teardown_order_test: ok\n");
    return 0;
}