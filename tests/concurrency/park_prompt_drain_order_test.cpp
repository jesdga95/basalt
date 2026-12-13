// tests/concurrency/park_prompt_drain_order_test.cpp - the prompt-park's drain ordering.
//
// The serving core defers a conversation checkpoint's host write: CheckpointDeferral::save
// (src/core/checkpoint_transfer.cpp:191) queues the device-to-host copy on its own stream and records the
// save's key - the checkpoint's state_a bytes (src/program/serve/runtime.cpp:430); with the checkpoint
// pool page-locked (kCheckpointPin, session_engine.cpp:1006) the copy writes straight into those bytes
// (:240-247) and lands only when finish() waits for it (checkpoint_transfer.cpp:295-305). The contract is
// documented at src/program/serve/state.hpp:155-156: "Every reader of a checkpoint's bytes (a restore, a copy,
// a park) calls it first."
//
// park_current honours it (src/program/serve/session_engine.cpp:700). The prompt read's park must too:
// read_to's checkpoint_at (session_engine.cpp:2252) queues the save, and a yield a few lines later
// (:2256, also :2249 and :2209) parks - park_prompt's `sl.checks = runtime_.checks` (:2061) would copy
// every checkpoint's state bytes while that save may still be on its way: the copy reads bytes the
// copy-out is writing, and the parked slot's chain keeps the torn checkpoint (a later restore resumes
// from it). park_prompt (session_engine.cpp:2049) drains first, mirroring park_current; this test pins
// that ordering.
//
// The deferral's stream is a GPU stream and the checkpoint bytes are page-locked pool memory, so neither
// exists in a CPU test; this test mirrors the ownership graph exactly - a worker thread stands in for the
// copy-out stream, a gated two-phase write for the DMA's landing, causal stamps for the ordering - and
// pins the invariant with no timing:
//   (1) the fixed ordering: the save lands before the park's copy reads it - the parked chain holds the
//       complete checkpoint and the write completed first (causal stamps);
//   (2) the next checkpoint_at drains the save before this one lands first (checkpoint_at's entry drain,
//       session_engine.cpp:906), so a two-checkpoint park copies both complete;
//   (3) --demo-broken: the broken ordering copies mid-write - the torn bytes are observable in the copy
//       itself, in any build. The gate serialises the second half's write until after the copy, so the
//       demo is deterministic and TSan stays silent here by construction; the production race is real
//       (the DMA write and the vector copy overlap in time), and the drain is what makes the mirror's
//       accesses join-ordered - the normal-mode TSan run is clean.
#include <atomic>
#include <condition_variable>
#include <cstdio>
#include <cstring>
#include <mutex>
#include <string>
#include <thread>
#include <vector>

namespace {
int failures = 0;
void check(bool ok, const char* what) {
    std::printf("%s %s\n", ok ? "ok  " : "FAIL", what);
    if (!ok) ++failures;
}

// The mirrored shapes: a checkpoint's state is a head part (what capture_check memcpy'd from the session's
// record, runtime.cpp:426) and a region part (the bytes the deferred save writes, keyed at
// state_a.data() - the deferral's pending() key, checkpoint_transfer.cpp:253).
constexpr size_t kHead = 8;
constexpr size_t kRegion = 1024;
constexpr uint8_t kHeadMark = 0xA5;   // the head's pattern, written at capture, never touched by the save
constexpr uint8_t kFinal = 0xC3;      // what the region holds once the save has landed
constexpr uint8_t kZero = 0x00;       // the region's pre-save fill (the vector's value-initialisation)

// Causal order of the events the assertions compare: every participant stamps ++g_seq (seq_cst). The
// save's landing and the park's copy are stamped through it.
std::atomic<int64_t> g_seq{0};
std::atomic<int64_t> g_copy_at{0};

void reset_world() {
    g_seq.store(0);
    g_copy_at.store(0);
}

// Mirrors the conversation checkpoint (ConversationCheckpoint, include/basalt/core/conversation_cache.hpp:262):
// the ids and the state bytes the park copies.
struct FakeCheckpoint {
    std::vector<int64_t> ids;
    std::vector<uint8_t> state_a;   // PooledAlloc stands in: a plain vector, the same read/write pattern
};

// Mirrors CheckpointDeferral (checkpoint_transfer.cpp): save() queues the copy on the deferral's stream
// and records the key (:191, `dst_ = key` at :253); finish() waits for the copy to land, then drops the
// key (:295-305 - the event sync, the bounce memcpy and `dst_ = nullptr` in one step here); pending() is
// the key (include/basalt/core/checkpoint_transfer.hpp:45-46's contract: "Nothing may read, move-from or
// free the segments' host bytes before finish() has returned true"). The stream is a thread; the gated
// two-phase write stands in for the DMA's landing: the first half lands while the stream is busy, the
// second half only after finish() opens the gate - so a copy that skipped the drain deterministically
// catches the region mid-write instead of racing timing.
struct FakeDeferral {
    std::thread stream;
    uint8_t* host = nullptr;              // the region bytes' address - the real save's s.host
    size_t bytes = 0;
    const void* key = nullptr;            // pending(): the checkpoint's state_a address
    std::atomic<bool> mid_write{false};
    std::atomic<bool> gate{false};
    std::atomic<int64_t> write_done_at{0};

    ~FakeDeferral() {
        if (stream.joinable()) {
            gate.store(true, std::memory_order_release);
            stream.join();
        }
    }

    bool pending() const { return key != nullptr; }

    void save(uint8_t* h, size_t n, const void* k) {
        host = h;
        bytes = n;
        key = k;
        mid_write.store(false, std::memory_order_release);
        gate.store(false, std::memory_order_release);
        stream = std::thread([this] {
            std::memset(host, kFinal, bytes / 2);
            mid_write.store(true, std::memory_order_release);
            while (!gate.load(std::memory_order_acquire)) std::this_thread::yield();
            std::memset(host + bytes / 2, kFinal, bytes - bytes / 2);
            write_done_at.store(++g_seq);
        });
    }

    bool finish() {
        if (!pending()) return true;
        gate.store(true, std::memory_order_release);
        stream.join();
        key = nullptr;
        return true;
    }
};

// Mirrors the Runtime side the park reads: the checkpoint chain and the deferral (state.hpp:272-281 -
// the deferral is declared after the chain so its wait runs before the bytes are freed).
struct FakeRuntime {
    std::vector<FakeCheckpoint> checks;
    FakeDeferral ckd;
};

struct FakeSlot {
    std::vector<FakeCheckpoint> checks;
};

// Mirrors checkpoint_at (session_engine.cpp:901) -> capture_check (runtime.cpp:413) -> keep_check
// (runtime.cpp:396): the save before this one lands first, the capture memcpys the head, the save is
// queued keyed to the state bytes, and the checkpoint joins the chain.
void checkpoint_at(FakeRuntime& rt, int64_t id) {
    rt.ckd.finish();   // the save before this one lands first (session_engine.cpp:906)
    FakeCheckpoint c;
    c.ids = {id};
    c.state_a.assign(kHead + kRegion, kZero);
    std::memset(c.state_a.data(), kHeadMark, kHead);
    rt.ckd.save(c.state_a.data() + kHead, kRegion, c.state_a.data());
    rt.checks.push_back(std::move(c));
}

// Mirrors park_prompt (session_engine.cpp:2049): the slot takes the runtime's chain - `sl.checks =
// runtime_.checks` at :2061. drained=true takes the rt_.ckd_finish() drain the real park_prompt does; false is the broken
// ordering, which reads the chain while the save can still be writing into it.
void park_prompt(FakeRuntime& rt, FakeSlot& sl, bool drained) {
    if (drained) rt.ckd.finish();
    g_copy_at.store(++g_seq);
    sl.checks = rt.checks;
}

// The parked copy's completeness: every checkpoint's head is its mark and its region fully landed.
bool copy_complete(const FakeSlot& sl) {
    for (const FakeCheckpoint& c : sl.checks) {
        for (size_t i = 0; i < kHead; ++i)
            if (c.state_a[i] != kHeadMark) return false;
        for (size_t i = kHead; i < c.state_a.size(); ++i)
            if (c.state_a[i] != kFinal) return false;
    }
    return true;
}

// (1) The drained ordering, deterministically: the save is in flight when the park runs; the drain lands
// it first, so the parked chain holds the complete checkpoint and the copy read bytes after the write
// had landed - never during it.
void test_fixed_park_drains_before_copy() {
    reset_world();
    FakeRuntime rt;
    FakeSlot sl;
    checkpoint_at(rt, 100);
    while (!rt.ckd.mid_write.load(std::memory_order_acquire)) std::this_thread::yield();   // mid-write

    park_prompt(rt, sl, /*drained=*/true);

    check(sl.checks.size() == 1, "(1) the park took the runtime's chain");
    check(copy_complete(sl), "(1) the parked checkpoint is complete: head marked, region fully landed");
    check(rt.ckd.write_done_at != 0 && rt.ckd.write_done_at < g_copy_at.load(),
          "(1) the save landed before the park's copy read it (causal order)");
    check(!rt.ckd.pending(), "(1) the drain left nothing pending");
}

// (2) The chain of drains the real flow relies on (runtime.cpp:429: "every caller drains the pending
// save first ... so nothing but this checkpoint's own part is in flight here"): the second checkpoint_at
// lands the first save at its entry, the park lands the second - both checkpoints copy out complete.
void test_second_checkpoint_drains_the_first() {
    reset_world();
    FakeRuntime rt;
    FakeSlot sl;
    checkpoint_at(rt, 100);
    while (!rt.ckd.mid_write.load(std::memory_order_acquire)) std::this_thread::yield();
    checkpoint_at(rt, 200);   // the entry drain lands save #1 before save #2 is queued
    while (!rt.ckd.mid_write.load(std::memory_order_acquire)) std::this_thread::yield();

    park_prompt(rt, sl, /*drained=*/true);

    check(sl.checks.size() == 2, "(2) the park took both checkpoints");
    check(copy_complete(sl), "(2) both parked checkpoints are complete - each save landed before the copy");
    check(!rt.ckd.pending(), "(2) the drain left nothing pending");
}

// (3) The broken ordering, demonstrated: the park copies while the save is mid-write - no sanitizer
// needed, the torn bytes are in the copy itself (the second half of the region is still the pre-save
// fill). This is what a later restore from the parked chain would resume from. Run:
// ./park_prompt_drain_order_test --demo-broken.
void test_broken_park_copies_mid_write() {
    reset_world();
    FakeRuntime rt;
    FakeSlot sl;
    checkpoint_at(rt, 100);
    while (!rt.ckd.mid_write.load(std::memory_order_acquire)) std::this_thread::yield();   // mid-write

    park_prompt(rt, sl, /*drained=*/false);   // the broken ordering: the copy reads the chain as it is

    bool first_half_landed = true, second_half_torn = true;
    for (size_t i = 0; i < kRegion / 2; ++i)
        first_half_landed = first_half_landed && sl.checks[0].state_a[kHead + i] == kFinal;
    for (size_t i = kRegion / 2; i < kRegion; ++i)
        second_half_torn = second_half_torn && sl.checks[0].state_a[kHead + i] == kZero;

    rt.ckd.finish();   // let the stream land so nothing is left running
    check(first_half_landed, "(3) the copy caught the first half of the save");
    check(second_half_torn, "(3) the copy caught the second half still unwritten - the parked checkpoint is torn");
}
}  // namespace

int main(int argc, char** argv) {
    const bool demo_broken = argc > 1 && std::string(argv[1]) == "--demo-broken";
    if (demo_broken) {
        test_broken_park_copies_mid_write();
        if (failures != 0) {
            std::printf("park_prompt_drain_order_test: %d failure(s)\n", failures);
            return 1;
        }
        std::printf("park_prompt_drain_order_test: the broken ordering tore the parked copy\n");
        return 0;
    }
    test_fixed_park_drains_before_copy();
    test_second_checkpoint_drains_the_first();
    if (failures != 0) {
        std::printf("park_prompt_drain_order_test: %d failure(s)\n", failures);
        return 1;
    }
    std::printf("park_prompt_drain_order_test: ok\n");
    return 0;
}