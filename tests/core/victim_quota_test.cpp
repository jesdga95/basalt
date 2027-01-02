// Per-layer victim reserve selection (detail::select_victim_reserve): CPU-only layout checks.
#include "basalt/core/expert_source.hpp"
#include "basalt/core/loader.hpp"
#include "basalt/core/ram_load.hpp"
#include "basalt/ggml/ggml.h"
#include "basalt/kernels/cpu/expert_layout.hpp"
#include "basalt/platform/clock.hpp"
#include "basalt/platform/memory.hpp"

#include <cstdint>
#include <filesystem>
#include <fstream>
#include <iostream>
#include <sstream>
#include <stdexcept>
#include <string>
#include <system_error>
#include <utility>
#include <vector>

namespace fs = std::filesystem;

namespace {

void require(bool ok, const std::string& message) {
    if (!ok) throw std::runtime_error(message);
}

using basalt::core::detail::select_victim_reserve;

struct Fixture {
    std::vector<std::pair<int32_t, int32_t>> pairs;   // (layer, expert)
    std::vector<int32_t> slots;
    void add(int32_t layer, int32_t slot) {
        pairs.emplace_back(layer, (int32_t) pairs.size());
        slots.push_back(slot);
    }
    bool reserved_at(const std::vector<char>& reserved, int32_t slot) const {
        for (size_t i = 0; i < pairs.size(); ++i)
            if (slots[i] == slot) return reserved[i] != 0;
        throw std::runtime_error("slot not in fixture");
    }
};

Fixture two_layers() {
    Fixture f;
    for (int32_t s = 10; s < 20; ++s) f.add(0, s);   // layer 0: slots 10..19
    for (int32_t s = 20; s < 30; ++s) f.add(1, s);   // layer 1: slots 20..29
    return f;
}

void test_basic() {
    Fixture f = two_layers();
    std::vector<char> reserved;
    const int64_t marked = select_victim_reserve(f.pairs, f.slots, {3, 2}, 15, 28, reserved);
    require(marked == 5, "basic: count");
    // Coldest in [15, 28) per layer: layer 0 -> 19,18,17; layer 1 -> 27,26 (28 excluded).
    for (int32_t s : {17, 18, 19, 26, 27}) require(f.reserved_at(reserved, s), "basic: reserved slot");
    for (int32_t s : {10, 15, 16, 20, 25, 28, 29}) require(!f.reserved_at(reserved, s), "basic: unreserved slot");
}

void test_quota_above_candidates() {
    Fixture f = two_layers();
    std::vector<char> reserved;
    const int64_t marked = select_victim_reserve(f.pairs, f.slots, {100, 0}, 15, 28, reserved);
    require(marked == 5, "above: count");   // layer 0 slots 15..19, layer 1 quota 0
    for (int32_t s = 15; s < 20; ++s) require(f.reserved_at(reserved, s), "above: layer0 reserved");
    for (int32_t s = 20; s < 30; ++s) require(!f.reserved_at(reserved, s), "above: layer1 untouched");
}

void test_empty_range() {
    Fixture f = two_layers();
    std::vector<char> reserved;
    require(select_victim_reserve(f.pairs, f.slots, {5, 5}, 20, 20, reserved) == 0, "empty: lo==hi");
    require(select_victim_reserve(f.pairs, f.slots, {5, 5}, 25, 15, reserved) == 0, "empty: lo>hi");
    for (char r : reserved) require(r == 0, "empty: nothing marked");
}

void test_zero_quota_parity() {
    Fixture f = two_layers();
    std::vector<char> reserved;
    require(select_victim_reserve(f.pairs, f.slots, {0, 0}, 0, 30, reserved) == 0, "zero: count");
    for (char r : reserved) require(r == 0, "zero: nothing marked");
}

void test_bounds() {
    Fixture f = two_layers();
    std::vector<char> reserved;
    // Below lo never reserved; at/after hi never reserved (hi exclusive).
    const int64_t marked = select_victim_reserve(f.pairs, f.slots, {100, 100}, 18, 21, reserved);
    require(marked == 3, "bounds: count");   // layer0: 18,19; layer1: 20
    require(f.reserved_at(reserved, 18) && f.reserved_at(reserved, 19) && f.reserved_at(reserved, 20),
            "bounds: in-range reserved");
    require(!f.reserved_at(reserved, 17) && !f.reserved_at(reserved, 21), "bounds: out-of-range untouched");
}

struct TempDirectory {
    fs::path path;
    explicit TempDirectory(const fs::path& base = fs::temp_directory_path()) {
        static int counter = 0;
        const auto stamp = std::chrono::steady_clock::now().time_since_epoch().count();
        path = base / ("victim-quota-test-" + std::to_string(stamp) + "-" + std::to_string(counter++));
        std::error_code ec;
        fs::create_directories(path, ec);
        require(!ec, "could not create temp directory");
    }
    ~TempDirectory() {
        std::error_code ec;
        fs::remove_all(path, ec);
    }
};

struct PlannerResult {
    int64_t lent = -1, quota_hi = -1;
    uint64_t bytes = 0;
    int64_t spares_free = -1;
    bool resident[8] = {};
    int32_t slot_of[8] = {};
    bool resident_at_slot(int32_t slot) const {
        for (int e = 0; e < 8; ++e)
            if (slot_of[e] == slot) return resident[e];
        throw std::runtime_error("slot not in fixture");
    }
};

// One uniform layer of 8 experts, all resident in an 8-slot cache; plan with lend_from=4.
PlannerResult plan_fixture(const std::vector<int64_t>* quota, int64_t lo, int64_t hi, uint64_t headroom,
                           bool want_spares, uint64_t budget = 0) {
    using namespace basalt::core;
    using namespace basalt::kernels::cpu;
    constexpr int64_t experts = 8, embedding = 2048, feed_forward = 512;
    TempDirectory dir;
    NativeFmt fmt;
    std::string err;
    require(native_fmt(GGML_TYPE_IQ4_NL, GGML_TYPE_IQ4_NL, embedding, feed_forward, fmt, err),
            "uniform fmt unavailable: " + err);
    err.clear();
    std::ostringstream layout;
    layout << "0 " << GGML_TYPE_IQ4_NL << ' ' << GGML_TYPE_IQ4_NL << " 0 " << fmt.bytes << ' '
           << GGML_TYPE_IQ4_NL << '\n';
    require(expert_layout_load_text(layout.str(), 1, experts, err, embedding, feed_forward),
            "layout load failed: " + err);
    const uint64_t total = (uint64_t) fmt.bytes * (uint64_t) experts;
    {
        std::ofstream out(dir.path / "experts.bin", std::ios::binary | std::ios::trunc);
        require((bool) out, "could not create experts file");
        out.seekp((std::streamoff) (total - 1));
        out.put('\0');
        require((bool) out, "could not size experts file");
    }
    FileExpertSource src;
    require(src.open(FileRange((dir.path / "experts.bin").string()), 1, experts, err), "open failed: " + err);
    ExpertCache cache;
    require(cache.open(experts, 1, experts, (int64_t) fmt.bytes, err), "cache open failed: " + err);
    PlannerResult res;
    for (int32_t e = 0; e < experts; ++e) {
        const int32_t sl = cache.admit(0, e);
        require(sl >= 0 && cache.fill_slot(sl, src.blob(0, e), nullptr, err, (int64_t) fmt.bytes),
                "fill_slot failed: " + err);
        res.slot_of[e] = cache.slot_of(0, e);
    }
    if (want_spares) src.set_spares(1);
    LoadPlan reads;
    require(src.plan_cache_complement(reads, cache, err, /*pin=*/false, {}, 4, headroom, budget, nullptr, false,
                                      false, quota, lo, hi),
            "plan failed: " + err);
    Loader loader;
    require(loader.run(reads, err), "loader failed: " + err);
    require(src.finish_complement(loader.unbuffered(), err), "finish failed: " + err);
    res.lent = src.resident_lent_slots();
    res.quota_hi = src.quota_floor_slots();
    res.bytes = src.resident_bytes();
    res.spares_free = src.spares_free();
    for (int32_t e = 0; e < experts; ++e) res.resident[e] = src.has_resident(0, e);
    src.close();
    return res;
}

void test_planner_quota() {
    const std::vector<int64_t> quota{2};
    const PlannerResult a = plan_fixture(&quota, 4, 7, 0, true);
    require(a.resident_at_slot(4) && a.resident_at_slot(7), "planner: boundary slots backed");
    require(!a.resident_at_slot(5) && !a.resident_at_slot(6), "planner: reserved slots unbacked");
    require(a.lent == 2, "planner: backed lent count excludes reserved");
    require(a.quota_hi == 7, "planner: quota floor is highest reserved slot + 1");
    require(a.spares_free >= 1, "planner: spare places survive the quota");
    for (int32_t s = 0; s < 4; ++s) require(!a.resident_at_slot(s), "planner: core slots unbacked");

    const PlannerResult b = plan_fixture(nullptr, 4, 7, 0, true);
    require(b.lent == 4 && b.quota_hi == 0, "planner: null quota keeps old lent accounting");
    for (int32_t s = 4; s < 8; ++s) require(b.resident_at_slot(s), "planner: null quota backs whole tail");
    require(b.bytes > a.bytes, "planner: quota frees the reserved bytes");

    const std::vector<int64_t> zero{0};
    const PlannerResult d = plan_fixture(&zero, 4, 7, 0, true);
    require(d.lent == b.lent && d.quota_hi == 0 && d.bytes == b.bytes, "planner: zero quota parity");

    // Budget binds above prompt_hi (keep_from past the prompt region): nothing backed, reserve empty.
    const PlannerResult c = plan_fixture(&quota, 4, 7, (uint64_t) 1 << 62, false);
    require(c.lent == 0 && c.quota_hi == 0 && c.spares_free == 0, "planner: budget-bound suffix empty");
    for (int32_t s = 4; s < 8; ++s) require(!c.resident_at_slot(s), "planner: budget-bound tail unbacked");

    // Intermediate budget (explicit 2-blob budget through the lend-cap branch; base is 0 and no spares
    // are requested, so nothing rank-packs): the recharge pass backs one extra slot, the final
    // selection then reserves both cold prompt slots, leaving only the KV slot backed.
    const PlannerResult b0 = plan_fixture(nullptr, 4, 7, 0, false);
    require(b0.lent == 4 && b0.bytes % 4 == 0, "planner: stride derivation");
    const uint64_t stride = b0.bytes / 4;
    basalt::platform::HostMemory hm;
    require(basalt::platform::host_available_memory(hm), "planner: host memory reading");
    if (hm.available > basalt::platform::ram_reserve() + 8 * stride) {
        const PlannerResult e = plan_fixture(&quota, 4, 7, 0, false, 2 * stride);
        require(e.lent == 1 && e.quota_hi == 7 && e.bytes == stride, "planner: second-pass expansion counts");
        require(e.resident_at_slot(7) && !e.resident_at_slot(5) && !e.resident_at_slot(6),
                "planner: second-pass expansion membership");
        require(e.spares_free == 0, "planner: no spares requested");
    } else {
        std::cout << "victim_quota_test: intermediate case skipped (low RAM)\n";
    }
}

}  // namespace

int main() {
    try {
        test_basic();
        test_quota_above_candidates();
        test_empty_range();
        test_zero_quota_parity();
        test_bounds();
        test_planner_quota();
        std::cout << "victim_quota_test: PASS\n";
        return 0;
    } catch (const std::exception& error) {
        std::cerr << "victim_quota_test: " << error.what() << '\n';
        return 1;
    }
}
