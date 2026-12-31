// Regression coverage for adaptive expert promotion during in-flight FileReads batches
// (pageable and CUDA-pinned SSD spill, fetch_rows(), scalar fetch(), mixed batches, direct promote(),
// injected read failures, and control configurations). Compiled only when BASALT_TEST_INJECTION=1.
#ifdef BASALT_TEST_INJECTION
#include "basalt/platform/clock.hpp"
#include "basalt/platform/process.hpp"

#include <atomic>
#include <condition_variable>
#include <cstdlib>
#include <mutex>

namespace {

struct AdaptiveEnvScope {
    std::string prev;
    bool had = false;
    explicit AdaptiveEnvScope(bool enable) {
        if (const char* v = std::getenv("BASALT_ADAPTIVE_TIER")) {
            had = true;
            prev = v;
        }
        platform::set_env("BASALT_ADAPTIVE_TIER", enable ? "1" : "");
    }
    ~AdaptiveEnvScope() { platform::set_env("BASALT_ADAPTIVE_TIER", had ? prev : ""); }
};

struct FileReadGate {
    std::mutex mu;
    std::condition_variable cv;
    bool paused = false;
    bool released = false;
    bool succeed = true;
    uint8_t marker = 0xA5;
    size_t seen_blobs = 0;

    inline static std::atomic<FileReadGate*> active{nullptr};

    explicit FileReadGate(bool succeed_io = true, uint8_t fill = 0xA5)
        : succeed(succeed_io), marker(fill) {
        active.store(this, std::memory_order_release);
        core::FileReads::before_batch_for_test.store(&FileReadGate::on_batch);
    }

    ~FileReadGate() {
        release();
        core::FileReads::before_batch_for_test.store(nullptr);
        active.store(nullptr, std::memory_order_release);
    }

    static bool on_batch(const std::vector<core::FileReads::Blob>& batch) {
        FileReadGate* g = active.load(std::memory_order_acquire);
        if (!g) return true;
        for (const auto& b : batch) {
            if (b.dst && b.bytes > 0) std::memset(b.dst, g->marker, (size_t) b.bytes);
        }
        std::unique_lock<std::mutex> lk(g->mu);
        g->seen_blobs = batch.size();
        g->paused = true;
        g->cv.notify_all();
        g->cv.wait(lk, [&] { return g->released; });
        return g->succeed;
    }

    bool wait_paused(int secs = 5) {
        std::unique_lock<std::mutex> lk(mu);
        return cv.wait_for(lk, std::chrono::seconds(secs), [&] { return paused; });
    }

    void release() {
        {
            std::lock_guard<std::mutex> lk(mu);
            released = true;
        }
        cv.notify_all();
    }
};

bool verify_layer0_vram_exact(const core::ExpertTier& t, const std::vector<uint8_t>& data, uint64_t blob,
                              const char* tag) {
    std::vector<uint8_t> back((size_t) blob);
    bool all_ok = true;
    for (int e = 0; e < kExperts; ++e) {
        const auto* dev = t.locate(0, e).dev;
        if (!dev) continue;
        if (cudaMemcpy(back.data(), dev, (size_t) blob, cudaMemcpyDeviceToHost) != cudaSuccess) {
            std::fprintf(stderr, "%s: GPU readback failed for expert %d\n", tag, e);
            CHECK(false);
            all_ok = false;
            continue;
        }
        const uint8_t* expected = data.data() + (size_t) e * (size_t) blob;
        const auto bad = std::mismatch(back.begin(), back.end(), expected).first;
        if (bad != back.end()) {
            const size_t offset = (size_t) (bad - back.begin());
            std::fprintf(stderr, "%s: VRAM mismatch expert %d at %zu: expected %02x, got %02x\n",
                         tag, e, offset, (unsigned) expected[offset], (unsigned) *bad);
            CHECK(false);
            all_ok = false;
        }
    }
    return all_ok;
}

std::unique_ptr<core::ExpertTier> open_adaptive_spill_tier(const std::string& path, int fd,
                                                           const std::vector<uint8_t>& data, uint64_t blob,
                                                           const char* name, int pin_layers,
                                                           bool fetch_spill_hits) {
    core::ExpertTierSpec s;
    s.area = "basalt test";
    s.name = name;
    s.n_layers = kLayers;
    s.n_expert = kExperts;
    s.top_k = 2;
    s.n_embd = s.n_ff = kDim;
    for (int l = 0; l < kLayers; ++l)
        s.layers.push_back({kQ4K, kQ4K, (uint64_t) l * (uint64_t) kExperts * blob, blob, 0.f});
    s.path = path;
    s.fd = fd;
    s.range = core::FileRange(path, 0, data.size());
    s.diag_tier_ram = 16;
    s.diag_tier_vram = kSlots;
    s.diag_tier_pin_layers = pin_layers;
    s.fetch_scratch = 4;
    s.fetch_spill_hits = fetch_spill_hits;
    s.visit_reads = false;
    auto tier_ptr = std::make_unique<core::ExpertTier>(s);
    core::LoadPlan plan;
    std::string err;
    if (!tier_ptr->open(copies_only(), nullptr, plan, err) || !load_tier(*tier_ptr, plan, err)) {
        std::fprintf(stderr, "%s: spill setup failed: %s\n", name, err.c_str());
        CHECK(false);
        return nullptr;
    }
    const auto before = tier_ptr->residency_table();
    const auto seeded = std::count_if(before.begin(), before.begin() + kExperts, [](int32_t v) { return v >= 0; });
    if (!tier_ptr->reads_open() || tier_ptr->visit_reads() || tier_ptr->main_card_homes() != 0 ||
        seeded != kSlots) {
        std::fprintf(stderr, "%s: spill placement preconditions missing\n", name);
        CHECK(false);
        return nullptr;
    }
    return tier_ptr;
}

void run_single_held_case(const std::string& path, int fd, const std::vector<uint8_t>& data, uint64_t blob,
                          const char* tag, bool enable_adaptive, int pin_layers, bool fetch_spill_hits,
                          bool use_scalar_fetch, bool expect_promoted) {
    AdaptiveEnvScope env(enable_adaptive);
    auto tier_ptr = open_adaptive_spill_tier(path, fd, data, blob, tag, pin_layers, fetch_spill_hits);
    if (!tier_ptr) return;
    auto& t = *tier_ptr;
    const int32_t id = kExperts - 1;
    const int rows = 8;
    const int start[] = {0, rows};
    const uint8_t* expected = data.data() + (size_t) id * (size_t) blob;
    const auto before = t.residency_table();
    const bool ready_ok = !enable_adaptive || !fetch_spill_hits ||
                          (pin_layers == 0 ? t.test_spill_path_ready(0, blob)
                                           : t.test_pinned_spill_path_ready(0));
    CHECK(!t.locate(0, id).dev && !t.ram_blob(0, id));
    CHECK(ready_ok);
    CHECK(!std::all_of(expected, expected + blob, [](uint8_t b) { return b == 0xA5; }));
    if (!ready_ok || t.locate(0, id).dev || t.ram_blob(0, id)) return;

    std::string err;
    core::ExpertTier::Lookup lk{};
    bool paused = false;
    bool early_claim = false;
    bool landed = false;
    {
        FileReadGate gate(/*succeed_io=*/true, 0xA5);
        t.begin_token(rows);
        const bool looked = t.lookup(0, &id, 1, lk, err, &rows);
        paused = looked && lk.reading[0] && gate.wait_paused();
        if (paused) {
            CHECK(t.ram_blob(0, id) != nullptr);
            if (pin_layers == 0) CHECK(t.pinned_blob(0, id) == nullptr);
            const int nf = use_scalar_fetch ? t.fetch(0, lk) : t.fetch_rows(0, lk, start);
            CHECK(nf == 0);
            early_claim = t.residency_table() != before;
        }
        gate.release();
        landed = t.await_reads(err);
    }
    CHECK(paused && landed);
    if (!paused || !landed) {
        std::fprintf(stderr, "%s: reader gate missed or read failed: %s\n", tag, err.c_str());
        return;
    }
    CHECK(!early_claim);
    const uint8_t* ram = t.ram_blob(0, id);
    CHECK(ram != nullptr && std::memcmp(ram, expected, (size_t) blob) == 0);
    t.promote(0, lk);
    t.pump(-1, core::ExpertTier::kAllPieces);
    t.settle();
    const uint8_t* dev = t.locate(0, id).dev;
    if (expect_promoted) CHECK(dev != nullptr);
    const bool vram_ok = verify_layer0_vram_exact(t, data, blob, tag);
    if (!early_claim && vram_ok && (!expect_promoted || dev != nullptr))
        std::printf("expert_tier_test: %s ok\n", tag);
}

void run_mixed_batch_cases(const std::string& path, int fd, const std::vector<uint8_t>& data, uint64_t blob) {
    AdaptiveEnvScope env(true);
    // 1. Mixed ready + reading through fetch_rows(): defers promotion until post-drain, then promotes hotter candidate
    //    (file expert on window 1, ready RAM expert on window 2) with zero early claim and exact bytes.
    {
        const char* tag = "adaptive-spill-mixed-fetch-rows";
        auto tier_ptr = open_adaptive_spill_tier(path, fd, data, blob, tag, /*pin_layers=*/0, /*fetch_spill_hits=*/true);
        if (tier_ptr) {
            auto& t = *tier_ptr;
            int32_t ready_id = -1;
            for (int32_t e = 0; e < kExperts; ++e) {
                if (t.ram_blob(0, e) && !t.locate(0, e).dev) { ready_id = e; break; }
            }
            const int32_t file_id1 = kExperts - 1;
            const int32_t file_id2 = kExperts - 2;
            CHECK(ready_id >= 0 && !t.ram_blob(0, file_id1) && !t.ram_blob(0, file_id2));
            CHECK(t.test_spill_path_ready(0, blob));
            if (ready_id >= 0 && t.test_spill_path_ready(0, blob)) {
                std::string err;
                // Window 1: file_id1 (count 12) beats ready_id (count 8) after drain.
                {
                    const int32_t ids[2] = {ready_id, file_id1};
                    const int counts[2] = {8, 12};
                    const int start[3] = {0, 8, 20};
                    const auto before = t.residency_table();
                    core::ExpertTier::Lookup lk{};
                    bool paused = false, early_claim = false, landed = false;
                    {
                        FileReadGate gate(true, 0xA5);
                        t.begin_token(12);
                        const bool looked = t.lookup(0, ids, 2, lk, err, counts);
                        paused = looked && !lk.reading[0] && lk.reading[1] && gate.wait_paused();
                        if (paused) {
                            CHECK(t.fetch_rows(0, lk, start) == 0);
                            early_claim = t.residency_table() != before;
                        }
                        gate.release();
                        landed = t.await_reads(err);
                    }
                    CHECK(paused && landed && !early_claim);
                    t.promote(0, lk);
                    t.pump(-1, core::ExpertTier::kAllPieces);
                    t.settle();
                    CHECK(t.locate(0, file_id1).dev != nullptr);
                    verify_layer0_vram_exact(t, data, blob, tag);
                }
                // Window 2: ready_id (count 16) beats cold file_id2 (count 1) after drain.
                {
                    const int32_t ids[2] = {ready_id, file_id2};
                    const int counts[2] = {16, 1};
                    const int start[3] = {0, 16, 17};
                    const auto before = t.residency_table();
                    core::ExpertTier::Lookup lk{};
                    bool paused = false, early_claim = false, landed = false;
                    {
                        FileReadGate gate(true, 0xA5);
                        t.begin_token(16);
                        const bool looked = t.lookup(0, ids, 2, lk, err, counts);
                        paused = looked && !lk.reading[0] && lk.reading[1] && gate.wait_paused();
                        if (paused) {
                            CHECK(t.fetch_rows(0, lk, start) == 0);
                            early_claim = t.residency_table() != before;
                        }
                        gate.release();
                        landed = t.await_reads(err);
                    }
                    CHECK(paused && landed && !early_claim);
                    t.promote(0, lk);
                    t.pump(-1, core::ExpertTier::kAllPieces);
                    t.settle();
                    CHECK(t.locate(0, ready_id).dev != nullptr);
                    if (verify_layer0_vram_exact(t, data, blob, tag))
                        std::printf("expert_tier_test: %s ok\n", tag);
                }
            }
        }
    }

    // 2. Direct promote() while a file read is in flight (single-call learning loop pattern):
    //    window 1 skips reading file_id1 while letting ready_id progress; window 2 skips file_id2 while
    //    leaving the step latch open so the post-drain promote() still promotes file_id2 cleanly.
    {
        const char* tag = "adaptive-spill-direct-promote";
        auto tier_ptr = open_adaptive_spill_tier(path, fd, data, blob, tag, /*pin_layers=*/0, /*fetch_spill_hits=*/true);
        if (tier_ptr) {
            auto& t = *tier_ptr;
            int32_t ready_id = -1;
            for (int32_t e = 0; e < kExperts; ++e) {
                if (t.ram_blob(0, e) && !t.locate(0, e).dev) { ready_id = e; break; }
            }
            const int32_t file_id1 = kExperts - 1;
            const int32_t file_id2 = kExperts - 2;
            CHECK(ready_id >= 0 && !t.ram_blob(0, file_id1) && !t.ram_blob(0, file_id2));
            if (ready_id >= 0) {
                std::string err;
                // Window 1: direct promote() on {ready_id, file_id1} while file_id1 is paused.
                {
                    const int32_t ids[2] = {ready_id, file_id1};
                    const int counts[2] = {8, 12};
                    core::ExpertTier::Lookup lk{};
                    bool paused = false, landed = false;
                    {
                        FileReadGate gate(true, 0xA5);
                        t.begin_token(12);
                        const bool looked = t.lookup(0, ids, 2, lk, err, counts);
                        paused = looked && !lk.reading[0] && lk.reading[1] && gate.wait_paused();
                        if (paused) t.promote(0, lk);
                        gate.release();
                        landed = t.await_reads(err);
                    }
                    CHECK(paused && landed);
                    t.pump(-1, core::ExpertTier::kAllPieces);
                    t.settle();
                    CHECK(t.locate(0, ready_id).dev != nullptr);
                    CHECK(t.locate(0, file_id1).dev == nullptr);
                    verify_layer0_vram_exact(t, data, blob, tag);
                }
                // Window 2: direct promote() on file-only file_id2 while paused leaves step eligible for post-drain retry.
                {
                    const int count = 24;
                    const auto before = t.residency_table();
                    core::ExpertTier::Lookup lk{};
                    bool paused = false, early_claim = false, landed = false;
                    {
                        FileReadGate gate(true, 0xA5);
                        t.begin_token(count);
                        const bool looked = t.lookup(0, &file_id2, 1, lk, err, &count);
                        paused = looked && lk.reading[0] && gate.wait_paused();
                        if (paused) {
                            t.promote(0, lk);
                            early_claim = t.residency_table() != before;
                        }
                        gate.release();
                        landed = t.await_reads(err);
                    }
                    CHECK(paused && landed && !early_claim);
                    t.promote(0, lk);
                    t.pump(-1, core::ExpertTier::kAllPieces);
                    t.settle();
                    CHECK(t.locate(0, file_id2).dev != nullptr);
                    if (verify_layer0_vram_exact(t, data, blob, tag))
                        std::printf("expert_tier_test: %s ok\n", tag);
                }
            }
        }
    }
}

void run_failed_read_case(const std::string& path, int fd, const std::vector<uint8_t>& data, uint64_t blob,
                          const char* tag, int pin_layers) {
    AdaptiveEnvScope env(true);
    auto tier_ptr = open_adaptive_spill_tier(path, fd, data, blob, tag, pin_layers, /*fetch_spill_hits=*/true);
    if (!tier_ptr) return;
    auto& t = *tier_ptr;
    const int32_t id = kExperts - 1;
    const int rows = 8;
    const int start[] = {0, rows};
    const uint8_t* expected = data.data() + (size_t) id * (size_t) blob;
    const auto before = t.residency_table();
    const bool ready_ok = pin_layers == 0 ? t.test_spill_path_ready(0, blob)
                                          : t.test_pinned_spill_path_ready(0);
    CHECK(ready_ok && !t.locate(0, id).dev && !t.ram_blob(0, id));
    if (!ready_ok) return;

    std::string err;
    core::ExpertTier::Lookup lk{};
    bool paused = false, early_claim = false, landed = true;
    {
        FileReadGate gate(/*succeed_io=*/false, 0xA5);
        t.begin_token(rows);
        const bool looked = t.lookup(0, &id, 1, lk, err, &rows);
        paused = looked && lk.reading[0] && gate.wait_paused();
        if (paused) {
            CHECK(t.fetch_rows(0, lk, start) == 0);
            early_claim = t.residency_table() != before;
        }
        gate.release();
        landed = t.await_reads(err);
    }
    CHECK(paused && !landed && !early_claim);
    CHECK(t.ram_blob(0, id) == nullptr);
    // Even if a caller calls promote() after a failed wait, the invalidated expert must never be published.
    t.promote(0, lk);
    t.pump(-1, core::ExpertTier::kAllPieces);
    t.settle();
    CHECK(t.locate(0, id).dev == nullptr);
    verify_layer0_vram_exact(t, data, blob, tag);

    // Clean retry on the next window must recover and promote exact bytes.
    err.clear();
    core::ExpertTier::Lookup retry_lk{};
    t.begin_token(rows);
    CHECK(t.lookup(0, &id, 1, retry_lk, err, &rows));
    CHECK(retry_lk.reading[0]);
    CHECK(t.fetch_rows(0, retry_lk, start) == 0);
    CHECK(t.await_reads(err));
    const uint8_t* ram = t.ram_blob(0, id);
    CHECK(ram != nullptr && std::memcmp(ram, expected, (size_t) blob) == 0);
    t.promote(0, retry_lk);
    t.pump(-1, core::ExpertTier::kAllPieces);
    t.settle();
    CHECK(t.locate(0, id).dev != nullptr);
    if (verify_layer0_vram_exact(t, data, blob, tag))
        std::printf("expert_tier_test: %s ok\n", tag);
}

void check_adaptive_spill_race(const std::string& path, int fd, const std::vector<uint8_t>& data, uint64_t blob) {
    run_single_held_case(path, fd, data, blob, "adaptive-pageable-spill-fetch-rows",
                         /*enable_adaptive=*/true, /*pin_layers=*/0, /*fetch_spill_hits=*/true,
                         /*use_scalar_fetch=*/false, /*expect_promoted=*/true);
    run_single_held_case(path, fd, data, blob, "adaptive-pageable-spill-scalar-fetch",
                         /*enable_adaptive=*/true, /*pin_layers=*/0, /*fetch_spill_hits=*/true,
                         /*use_scalar_fetch=*/true, /*expect_promoted=*/true);
    run_mixed_batch_cases(path, fd, data, blob);
    run_failed_read_case(path, fd, data, blob, "adaptive-failed-read-pageable", /*pin_layers=*/0);
    run_failed_read_case(path, fd, data, blob, "adaptive-failed-read-pinned", /*pin_layers=*/-1);
    run_single_held_case(path, fd, data, blob, "control-adaptive-off-pageable",
                         /*enable_adaptive=*/false, /*pin_layers=*/0, /*fetch_spill_hits=*/true,
                         /*use_scalar_fetch=*/false, /*expect_promoted=*/false);
    run_single_held_case(path, fd, data, blob, "control-adaptive-on-pinned",
                         /*enable_adaptive=*/true, /*pin_layers=*/-1, /*fetch_spill_hits=*/true,
                         /*use_scalar_fetch=*/false, /*expect_promoted=*/true);
    run_single_held_case(path, fd, data, blob, "control-adaptive-on-no-spill-scratch",
                         /*enable_adaptive=*/true, /*pin_layers=*/0, /*fetch_spill_hits=*/false,
                         /*use_scalar_fetch=*/false, /*expect_promoted=*/true);
}

}  // namespace
#else
namespace {
inline void check_adaptive_spill_race(const std::string&, int, const std::vector<uint8_t>&, uint64_t) {}
}  // namespace
#endif
