#include "basalt/core/expert_source.hpp"
#include "basalt/core/ram_load.hpp"
#include "basalt/kernels/cpu/expert.hpp"
#include "basalt/kernels/cpu/expert_layout.hpp"
#include "basalt/platform/clock.hpp"

#include "basalt/kernels/cpu/exl3_cpu.hpp"
#include "basalt/kernels/cpu/native_expert.hpp"
#include "basalt/ggml/ggml.h"
#include "basalt/platform/compiler.hpp"
#include "basalt/platform/direct_file.hpp"
#include "basalt/platform/memory.hpp"
#include "basalt/platform/process.hpp"
#include "basalt/platform/system.hpp"

#include <cuda_runtime.h>

#include <algorithm>
#include <atomic>
#include <cstring>
#include <cstddef>
#include <cstdint>
#include <filesystem>
#include <fstream>
#include <iostream>
#include <limits>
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

struct TempDirectory {
    fs::path path;

    explicit TempDirectory(const fs::path& base = fs::temp_directory_path()) {
        const auto stamp = std::chrono::steady_clock::now().time_since_epoch().count();
        path = base / ("basalt-file-source-test-" + std::to_string(stamp));
        fs::create_directories(path);
    }

    ~TempDirectory() {
        std::error_code ignored;
        fs::remove_all(path, ignored);
    }
};

void create_experts(const fs::path& dir, uint64_t bytes, const std::vector<std::pair<uint64_t, char>>& markers = {}) {
    const fs::path file = dir / "experts.bin";
    {
        std::ofstream out(file, std::ios::binary | std::ios::trunc);
        require((bool) out, "could not create synthetic experts file");
        if (bytes > 0) {
            out.seekp((std::streamoff) (bytes - 1));
            out.put('\0');
        }
        require((bool) out, "could not size synthetic experts file");
    }
    for (const auto& [offset, marker] : markers) {
        require(offset < bytes, "synthetic marker lies beyond experts.bin");
        std::fstream file_out(file, std::ios::binary | std::ios::in | std::ios::out);
        require((bool) file_out, "could not open synthetic experts file for markers");
        file_out.seekp((std::streamoff) offset);
        file_out.put(marker);
        require((bool) file_out, "could not write synthetic expert marker");
    }
}

void check_file_size_rejection(basalt::core::FileExpertSource& source, const fs::path& dir, int64_t layers,
                               int64_t experts, uint64_t expected_bytes) {
    std::string err;
    source.close();
    fs::resize_file(dir / "experts.bin", expected_bytes - 1);
    require(!source.open(basalt::core::FileRange((dir / "experts.bin").string()), layers, experts, err),
            "a truncated expert file was accepted");
    require(!source.mapped() && !err.empty(), "truncated-file rejection left the source mapped or unreported");

    fs::resize_file(dir / "experts.bin", expected_bytes + 1);
    err.clear();
    require(!source.open(basalt::core::FileRange((dir / "experts.bin").string()), layers, experts, err),
            "an oversized expert file was accepted");
    require(!source.mapped() && !err.empty(), "oversized-file rejection left the source mapped or unreported");
}

void test_native_variable_layout() {
    using namespace basalt::core;
    using namespace basalt::kernels::cpu;
    constexpr int64_t layers = 2;
    constexpr int64_t experts = 3;
    constexpr int64_t embedding = 2560;
    constexpr int64_t feed_forward = 640;
    TempDirectory dir;

    NativeFmt first_fmt, second_fmt;
    std::string err;
    const bool first_ok = native_fmt(GGML_TYPE_IQ3_XXS, GGML_TYPE_IQ4_NL, embedding, feed_forward, first_fmt, err);
    require(first_ok, "IQ3_XXS/IQ4_NL synthetic format is unavailable: " + err);
    err.clear();
    const bool second_ok = native_fmt(GGML_TYPE_IQ2_XS, GGML_TYPE_IQ4_NL, embedding, feed_forward, second_fmt, err);
    require(second_ok, "IQ2_XS/IQ4_NL synthetic format is unavailable: " + err);
    require(first_fmt.bytes != second_fmt.bytes, "chosen native formats do not exercise variable layer sizes");

    const uint64_t layer0_bytes = (uint64_t) first_fmt.bytes * experts;
    const uint64_t total = layer0_bytes + (uint64_t) second_fmt.bytes * experts;
    std::ostringstream layout_text;
    layout_text << "0 " << GGML_TYPE_IQ3_XXS << ' ' << GGML_TYPE_IQ4_NL << " 0 " << first_fmt.bytes << '\n';
    layout_text << "1 " << GGML_TYPE_IQ2_XS << ' ' << GGML_TYPE_IQ4_NL << ' ' << layer0_bytes << ' '
                << second_fmt.bytes << '\n';
    create_experts(dir.path, total, {{0, 'a'}, {(uint64_t) first_fmt.bytes, 'b'},
                                  {2 * (uint64_t) first_fmt.bytes, 'e'}, {layer0_bytes, 'c'},
                                  {layer0_bytes + (uint64_t) second_fmt.bytes, 'd'},
                                  {layer0_bytes + 2 * (uint64_t) second_fmt.bytes, 'f'}, {total - 1, 'z'}});

    const bool layout_ok = expert_layout_load_text(layout_text.str(), layers, experts, err, 2560, 640);
    require(layout_ok, "could not load synthetic native layout: " + err);
    FileExpertSource source;
    bool opened = source.open(FileRange((dir.path / "experts.bin").string()), layers, experts, err);
    require(opened, "could not map the native experts: " + err);
    require(source.blobs() == layers * experts, "native blob count is wrong");
    const uint8_t* first = source.blob(0, 0);
    const uint8_t* second = source.blob(0, 1);
    const uint8_t* next_layer = source.blob(1, 0);
    const uint8_t* next_layer_second = source.blob(1, 1);
    require(first && second && next_layer && next_layer_second, "valid native blob lookup failed");
    require(second - first == (ptrdiff_t) first_fmt.bytes && next_layer - first == (ptrdiff_t) layer0_bytes &&
                next_layer_second - next_layer == (ptrdiff_t) second_fmt.bytes,
            "native per-layer expert stride is wrong");
    require(first[0] == 'a' && second[0] == 'b' && next_layer[0] == 'c' && next_layer_second[0] == 'd',
            "native blob lookup returned bytes from the wrong expert");
    require(source.blob(-1, 0) == nullptr && source.blob(0, -1) == nullptr &&
                source.blob(layers, 0) == nullptr && source.blob(0, experts) == nullptr,
            "native bounds check accepted an invalid layer or expert");
    require(source.reads() == 4, "invalid native lookups changed the read count");

    const int32_t advised[] = {0, 1, 2};
    source.advise_cpu(0, advised, 3);
    check_file_size_rejection(source, dir.path, layers, experts, total);
    create_experts(dir.path, total, {{layer0_bytes, 'c'}});
    err.clear();
    opened = source.open(FileRange((dir.path / "experts.bin").string()), layers, experts, err);
    require(opened, "source failed to reopen after size errors: " + err);
    const uint8_t* reopened = source.blob(1, 0);
    require(reopened && source.reads() == 1 && reopened[0] == 'c', "reopened native source kept stale state");
    source.advise_cpu(1, advised, 3);
    source.close();
}

void test_v8_mixed_layout() {
    using namespace basalt::core;
    using namespace basalt::kernels::cpu;
    constexpr int64_t layers = 2;
    constexpr int64_t experts = 3;
    constexpr int64_t embedding = 2560;
    constexpr int64_t feed_forward = 640;
    TempDirectory dir;

    NativeFmt wide_fmt, narrow_fmt, uniform_fmt;
    std::string err;
    require(native_fmt(GGML_TYPE_IQ3_XXS, GGML_TYPE_IQ4_NL, embedding, feed_forward, wide_fmt, err),
            "IQ3_XXS/IQ4_NL format failed: " + err);
    err.clear();
    require(native_fmt(GGML_TYPE_IQ2_XS, GGML_TYPE_IQ4_NL, embedding, feed_forward, narrow_fmt, err),
            "IQ2_XS/IQ4_NL format failed: " + err);
    err.clear();
    require(native_fmt(GGML_TYPE_IQ2_XXS, GGML_TYPE_IQ4_NL, embedding, feed_forward, uniform_fmt, err),
            "IQ2_XXS/IQ4_NL format failed: " + err);
    require(wide_fmt.bytes > narrow_fmt.bytes, "per-expert test formats need distinct sizes");

    // Layer 0: per-expert v8 (wide, narrow, wide); Layer 1: uniform (no e-lines).
    const uint64_t l0_bytes = wide_fmt.bytes + narrow_fmt.bytes + wide_fmt.bytes;
    const uint64_t l1_bytes = uniform_fmt.bytes * (uint64_t) experts;
    const uint64_t total = l0_bytes + l1_bytes;
    std::ostringstream layout_text;
    layout_text << "# experts v8: layer gu_type d_type offset max_blob_bytes up_type (n_expert 3, total " << total
                << ")\n";
    layout_text << "0 " << GGML_TYPE_IQ3_XXS << ' ' << GGML_TYPE_IQ4_NL << " 0 " << wide_fmt.bytes << ' '
                << GGML_TYPE_IQ3_XXS << '\n';
    layout_text << "1 " << GGML_TYPE_IQ2_XXS << ' ' << GGML_TYPE_IQ4_NL << ' ' << l0_bytes << ' '
                << uniform_fmt.bytes << ' ' << GGML_TYPE_IQ2_XXS << '\n';
    layout_text << "e 0 0 " << GGML_TYPE_IQ3_XXS << ' ' << GGML_TYPE_IQ4_NL << ' ' << GGML_TYPE_IQ3_XXS << ' '
                << wide_fmt.bytes << '\n';
    layout_text << "e 0 1 " << GGML_TYPE_IQ2_XS << ' ' << GGML_TYPE_IQ4_NL << ' ' << GGML_TYPE_IQ2_XS << ' '
                << narrow_fmt.bytes << '\n';
    layout_text << "e 0 2 " << GGML_TYPE_IQ3_XXS << ' ' << GGML_TYPE_IQ4_NL << ' ' << GGML_TYPE_IQ3_XXS << ' '
                << wide_fmt.bytes << '\n';

    const uint64_t o00 = 0, o01 = wide_fmt.bytes, o02 = wide_fmt.bytes + narrow_fmt.bytes;
    const uint64_t o10 = l0_bytes, o11 = l0_bytes + uniform_fmt.bytes, o12 = l0_bytes + 2 * uniform_fmt.bytes;
    create_experts(dir.path, total,
                   {{o00, 'A'}, {o01, 'B'}, {o02, 'C'}, {o10, 'D'}, {o11, 'E'}, {o12, 'F'}, {total - 1, 'Z'}});

    require(expert_layout_load_text(layout_text.str(), layers, experts, err, embedding, feed_forward),
            "mixed v8 layout failed to load: " + err);
    FileExpertSource source;
    require(source.open(FileRange((dir.path / "experts.bin").string()), layers, experts, err),
            "mixed v8 FileExpertSource::open failed: " + err);
    require(source.expert_bytes() == total, "mixed v8 expert_bytes() did not match exact total");

    const uint8_t* p00 = source.blob(0, 0);
    const uint8_t* p01 = source.blob(0, 1);
    const uint8_t* p02 = source.blob(0, 2);
    const uint8_t* p10 = source.blob(1, 0);
    const uint8_t* p11 = source.blob(1, 1);
    const uint8_t* p12 = source.blob(1, 2);
    require(p00 && p01 && p02 && p10 && p11 && p12, "mixed v8 blob() returned null on per-expert or uniform layer");
    require(p00[0] == 'A' && p01[0] == 'B' && p02[0] == 'C' && p10[0] == 'D' && p11[0] == 'E' && p12[0] == 'F',
            "mixed v8 blob() markers mismatched");
    require((uint64_t) (p01 - p00) == o01 && (uint64_t) (p02 - p00) == o02 &&
                (uint64_t) (p10 - p00) == o10 && (uint64_t) (p11 - p00) == o11 && (uint64_t) (p12 - p00) == o12,
            "mixed v8 blob offsets mismatched");

    int fd = -1;
    uint64_t off = 0;
    require(source.file_extent(0, 2, fd, off) && off == o02, "mixed v8 file_extent wrong on per-expert layer");
    require(source.file_extent(1, 2, fd, off) && off == o12, "mixed v8 file_extent wrong on uniform layer");
    source.close();
}

void test_complement_plan() {
    using namespace basalt::core::detail;
    require(in_pinned_prefix(32, 32, 64), "last fully registered blob should be pinned");
    require(!in_pinned_prefix(32, 33, 64), "a blob crossing the pin boundary must be staged");
    require(!in_pinned_prefix(64, 1, 64) && !in_pinned_prefix(UINT64_MAX, 2, 64), "invalid pinned range");
    std::vector<uint64_t> offsets;
    uint64_t bytes = 0;
    std::string error;
    require(make_cache_complement_plan(2, 3, {3, 5}, {{0, 1}, {1, 2}}, {}, offsets, bytes, error), error);
    require(bytes == 16 && offsets == std::vector<uint64_t>{0, kNoCacheComplement, 3, 6, 11, kNoCacheComplement},
            "wrong compact offsets for variable native layer sizes");
    const uint8_t resident[16] = {}, mapped[5] = {};
    require(cache_complement_blob_or_fallback(1, offsets, resident, mapped) == mapped,
            "GPU-resident expert lost mmap fallback");
    require(cache_complement_blob_or_fallback(4, offsets, resident, mapped) == resident + 11,
            "CPU miss did not use resident complement");
    require(!make_cache_complement_plan(2, 3, {3, 5}, {{0, 1}, {0, 1}}, {}, offsets, bytes, error)
            && offsets.empty() && bytes == 0, "duplicate pair accepted");
    require(!make_cache_complement_plan(2, 3, {3, 5}, {{0, 1}}, {{0, 1}}, offsets, bytes, error),
            "overlapping tiers accepted");
    require(!make_cache_complement_plan(2, 3, {3, 5}, {{2, 0}}, {}, offsets, bytes, error),
            "out-of-range pair accepted");
    require(!make_cache_complement_plan(2, 3, {0, 5}, {}, {}, offsets, bytes, error), "zero-size layer accepted");

    // An odd-sized layer must not take the following page-sized experts off the page grid.
    constexpr uint64_t page = 4096;
    require(make_cache_complement_plan(3, 3, {page, cache_complement_stride(page + 64, page), page},
                                        {{1, 0}, {1, 2}}, {}, offsets, bytes, error), error);
    std::vector<uint64_t> starts;
    for (uint64_t off : offsets)
        if (off != kNoCacheComplement) starts.push_back(off);
    const auto cuts = basalt::core::ram_pin_slices(starts, bytes, page, 2 * page);
    require(cuts == std::vector<uint64_t>({0, 2 * page, 5 * page, 7 * page, 8 * page}),
            "mixed expert sizes removed registration cuts");
}

void test_resident_lend_region() {
    using namespace basalt::core::detail;
    // four slots (sizes 5, 3, 3, 5); the experts no slot holds take 10 bytes
    const std::vector<uint64_t> slots{5, 3, 3, 5};
    require(choose_resident_keep_from(slots, 10, 9, 1) == -1, "a base larger than the budget was accepted");
    require(choose_resident_keep_from(slots, 10, 10, 1) == 4, "no room: the lend region must stay on the file");
    require(choose_resident_keep_from(slots, 10, 15, 1) == 3, "the last slot fits and must be kept first");
    require(choose_resident_keep_from(slots, 10, 17, 1) == 3, "a slot that does not fit ends the lend region's walk");
    require(choose_resident_keep_from(slots, 10, 18, 1) == 2, "two slots fit");
    require(choose_resident_keep_from(slots, 10, 100, 1) == 1, "the walk must stop at the lend region's first slot");
    require(choose_resident_keep_from(slots, 10, 100, -1) == 4, "no lend region kept slots in RAM");
    require(choose_resident_keep_from(slots, 10, 100, 9) == 4, "an out-of-range lend region kept slots in RAM");
    bool fit = false;
    require(choose_resident_room(slots, 10, 19, 1, 4, fit) == 3 && fit,
            "the swaps' free places must be placed before the lent slots");
    require(choose_resident_room(slots, 10, 15, 1, 6, fit) == 3 && !fit,
            "free places that do not fit must leave the whole budget to the lent slots");
    require(choose_resident_room(slots, 10, 100, 1, 0, fit) == 1 && !fit, "no free places asked for");
    require(choose_resident_keep_from({}, 0, 0, 0) == 0, "an empty cache");
    // a RAM budget keeps the lend region only when it holds the whole complement
    require(budget_lend_room(0, 10) == 0, "no budget");
    require(budget_lend_room(9, 10) == 0, "a budget short of the complement kept the lend region");
    require(budget_lend_room(10, 10) == 10, "a budget of exactly the complement must keep the lend region");
    require(budget_lend_room(68, 39) == 68, "a budget above the complement must give the lend region its rest");
    require(budget_lend_room(17, 10) - 10 == 7, "the lend region's room is what the budget has after the complement");
    // the caller asks with the complement plus the adaptive swaps' free places: a budget that holds the
    // experts but not the places keeps no lend region, so the places stay; one that holds both keeps it
    constexpr uint64_t experts = 3779, places = 75;   // 37.79 GiB and 749 MiB, in 10 MiB
    require(budget_lend_room(3700, experts + places) == 0, "a budget short of the experts kept the lend region");
    require(budget_lend_room(3800, experts + places) == 0, "a budget between the experts and the places kept the lend region");
    require(budget_lend_room(experts + places - 1, experts + places) == 0, "a budget one short of the places kept it");
    require(budget_lend_room(experts + places, experts + places) == experts + places, "a budget holding both must keep it");
    require(budget_lend_room(3900, experts + places) == 3900, "a budget above both must give the lend region its rest");
    // the page-locked roof: 45% of total RAM caps the room; the lend region stays under it, or shrinks to fit
    require(pinned_arena_roof(100, 100, 42) == 3 && pinned_arena_roof(2, 100, 42) == 2,
            "top-up shares the complement roof and respects available room");
    require(pinned_arena_roof(100, 100, 45) == 0 && pinned_arena_roof(100, 100, 60) == 0,
            "a full or oversized complement cannot grow");
    require(pinned_arena_roof(100, 0) == 100, "no total RAM reading: the room stands");
    require(pinned_arena_roof(100, 64) == 28 && pinned_arena_roof(20, 64) == 20, "the roof is 45% of total, or the room if lower");
    {
        const uint64_t roof = pinned_arena_roof(100000, 64 * 100);   // 2880
        const uint64_t cx = 570, sp = 60;                          // complement and swap places
        require(roof == 2880, "roof value");
        require(budget_lend_room(roof, cx + sp) == roof, "a complement under the roof kept no lend region");
        const std::vector<uint64_t> lent(100, 20);                 // a lend region of 2000
        bool fit2 = false;
        const int64_t keep = choose_resident_room(lent, cx, roof, 0, sp, fit2);
        require(fit2 && keep == 0, "a lend region that fits the roof beside the places must be kept whole");
        const int64_t shrunk = choose_resident_room(lent, cx, 1500, 0, sp, fit2);   // roof 1500: 870 left for slots
        require(fit2 && shrunk == 100 - 43, "a lend region past the roof must shrink to what the roof holds");
        require(budget_lend_room(500, cx + sp) == 0, "a complement past the roof keeps no lend region");
        require(complement_lend_room(true, false, roof, cx + sp) == roof, "a single card under the roof must keep the lend region");
        require(complement_lend_room(true, true, roof, cx + sp) == 0, "a peer start's derived roof kept a lend region");
        require(complement_lend_room(false, true, roof, cx + sp) == roof, "an explicit budget must not change on a peer start");
        require(complement_lend_room(true, false, 500, cx + sp) == 0, "a single card past the roof keeps no lend region");
    }
}

// A 62 GiB machine with swap, one card, a third of the experts left in the file: the tier leaves the OS
// file cache its floor beside the reserve, so the experts read from the file and the rest of the system keep their RAM.
void test_file_cache_keep() {
    using basalt::core::FileCache;
    using basalt::core::file_cache_floor;
    using basalt::core::file_cache_keep;
    using basalt::core::kMinFileCacheBytes;
    using basalt::core::ram_tier_room;
    constexpr uint64_t kGiB = 1ull << 30;
    const FileCache flash{(uint64_t) (1.6 * kGiB), 3584ull << 20};   // a layer's experts, one prompt chunk's reads
    const uint64_t avail = 55 * kGiB, reserve = 2 * kGiB, want = 67 * kGiB;
    const uint64_t keep = file_cache_keep(avail, reserve, true, want, flash);
    const uint64_t room = ram_tier_room(avail, reserve + keep, true);
    require(room < want, "a third of the experts stay in the file");
    require(keep >= kMinFileCacheBytes && keep >= flash.prompt_file_bytes, "the file cache keeps a prompt chunk's reads");
    require(file_cache_floor(want - room, want, flash) <= keep, "the floor for what is left in the file is kept");
    require(keep < 6 * kGiB, "the floor is a prompt chunk and two layers' file share, not more");
    // all of it fits: nothing is read from the file, nothing is kept
    require(file_cache_keep(avail, reserve, true, 40 * kGiB, flash) == 0, "a tier that holds every expert keeps no cache");
    require(file_cache_floor(0, want, flash) == 0, "no file reads, no floor");
    // small layers and no prompt reads: the minimum
    require(file_cache_keep(avail, reserve, false, want, FileCache{kGiB / 4, 0}) == kMinFileCacheBytes,
            "the file cache keeps at least its minimum");
    // everything in the file (no RAM above the reserve): the whole largest layer twice and a chunk
    require(file_cache_floor(want, want, FileCache{4 * kGiB, kGiB}) == 9 * kGiB + 2, "two whole layers and a chunk");
    // a sliver short (#905: 42.71 GiB free, a 4.2 GiB reserve, a 37.6 GiB complement page-locked): the cache keeps the
    // shortfall, not its whole floor, so about twice the sliver is left in the file instead of the floor and the sliver
    const uint64_t tight_avail = (uint64_t) (42.71 * kGiB), tight_reserve = (uint64_t) (4.2 * kGiB);
    const uint64_t tight_want = (uint64_t) (37.6 * kGiB);
    const uint64_t short_bytes = tight_want - ram_tier_room(tight_avail, tight_reserve, true);
    const uint64_t tight_keep = file_cache_keep(tight_avail, tight_reserve, true, tight_want, flash);
    const uint64_t tight_file = tight_want - ram_tier_room(tight_avail, tight_reserve + tight_keep, true);
    require(short_bytes > 0 && short_bytes < kGiB / 4, "the complement is a sliver short");
    require(tight_keep == short_bytes, "the keep is the shortfall");
    require(tight_file < kGiB / 2, "a sliver short leaves well under a GiB in the file");
    // short by more than the floor: the whole floor, as before
    require(file_cache_keep(30 * kGiB, tight_reserve, true, tight_want, flash) >= kMinFileCacheBytes,
            "a tier far short keeps the whole floor");
}

// Windows reading: the commit charge bounds what the tier allocates, the OS file cache takes RAM but no commit charge, so
// the keep bites only as far as the physical RAM is short (#4249: 19.6 GiB of RAM, 12.7 GiB of commit, 13.6 GiB of experts).
void test_file_cache_keep_commit() {
    using basalt::core::FileCache;
    using basalt::core::file_cache_keep;
    using basalt::core::kMinFileCacheBytes;
    using basalt::core::plan_reserve;
    using basalt::core::ram_tier_room;
    using basalt::platform::commit_limited_memory;
    constexpr uint64_t kGiB = 1ull << 30;
    const FileCache flash{(uint64_t) (1.6 * kGiB), 3584ull << 20};
    const uint64_t ram_res = 2 * kGiB, extra = plan_reserve(ram_res) - ram_res;
    const uint64_t want = (uint64_t) (13.6 * kGiB);
    const auto keep_of = [&](double phys, double commit) {
        return file_cache_keep(commit_limited_memory((uint64_t) (phys * kGiB), (uint64_t) (commit * kGiB)), ram_res, true, extra,
                               want, flash);
    };
    // commit-short with RAM to spare: the cache sits in RAM the commit bound does not count, so nothing is pushed out
    require(keep_of(19.6, 12.7) == 0, "a commit-short tier with RAM above it keeps no cache out of the commit room");
    // both short: the cache only gives up what the physical RAM lacks beyond the commit-bounded room
    const uint64_t both = keep_of(14.0, 12.7);
    require(both > 0 && both < keep_of(12.8, 12.7), "both short: only the RAM beyond the commit room is kept");
    require(keep_of(12.8, 12.7) >= kMinFileCacheBytes, "RAM barely above the commit room keeps nearly the whole floor");
    // RAM the tighter: the reading is the physical one, the keep as without a commit limit
    const uint64_t ram_only = file_cache_keep(commit_limited_memory(8 * kGiB, 40 * kGiB), ram_res, true, extra, want, flash);
    require(ram_only == file_cache_keep(8 * kGiB - ram_res, extra, true, want, flash),
            "RAM short only: the keep is the one without a commit limit");
    require(ram_only >= kMinFileCacheBytes, "RAM short only keeps the whole floor");
    // no commit limit: the same number as the scalar keep
    basalt::platform::HostMemory plain;
    plain.available = plain.pinnable = plain.host_available = plain.host_pinnable = 12 * kGiB;
    require(file_cache_keep(plain, ram_res, true, extra, want, flash) ==
                file_cache_keep(12 * kGiB - ram_res, extra, true, want, flash),
            "no commit limit: unchanged");
    // the reporter's room: 4 GiB of experts no longer go to the SSD for the cache
    const uint64_t usable_c = basalt::platform::ram_usable(commit_limited_memory((uint64_t) (19.6 * kGiB), (uint64_t) (12.7 * kGiB)),
                                                           ram_res, true);
    const uint64_t old_keep = file_cache_keep(usable_c, extra, true, want, flash);
    require(old_keep >= kMinFileCacheBytes && ram_tier_room(usable_c, extra, true) < want, "before: the cache cost the tier");
}

void test_plan_reserve() {
    using basalt::core::kPostPlanHostBytes;
    using basalt::core::plan_reserve;
    using basalt::core::ram_tier_room;
    constexpr uint64_t kGiB = 1ull << 30;
    require(plan_reserve(2 * kGiB) == 2 * kGiB + kPostPlanHostBytes, "the plan leaves the reserve and the late allowance");
    require(plan_reserve(0) == 0, "a guard that is off leaves nothing");
    // a tier sized against plan_reserve() still has the guard's line free after the engine takes its late memory, where one
    // sized against the reserve alone ends on it
    const uint64_t avail = 55 * kGiB, reserve = 2 * kGiB;
    const uint64_t on_line = avail - ram_tier_room(avail, reserve, false);
    const uint64_t with_allowance = avail - ram_tier_room(avail, plan_reserve(reserve), false);
    require(on_line == reserve, "sized by the reserve alone, the tier leaves exactly the guard's line");
    require(with_allowance - kPostPlanHostBytes >= reserve, "with the allowance, the late memory does not reach the guard");
    require(ram_tier_room(kPostPlanHostBytes, plan_reserve(reserve), true) == 0, "RAM below the plan's reserve leaves no room");
}

void test_ram_tier_room() {
    using basalt::core::ram_tier_room;
    using basalt::core::pin_tracking_bytes;
    constexpr uint64_t kGiB = 1ull << 30;
    constexpr uint64_t kBlob = 17407795;   // one expert, bytes
    // The gate and the keep-what-fits budget share ram_tier_room(); the budget packs whole experts into it, so what it
    // keeps always passes the gate, and the copy loses the shortfall plus less than one expert.
    auto kept = [&](uint64_t physical, uint64_t reserve, uint64_t complement) {
        const uint64_t budget = std::min(ram_tier_room(physical, reserve, true), complement);
        return budget / kBlob * kBlob;
    };
    const uint64_t physical = 78 * kGiB + kGiB / 6, reserve = 2 * kGiB;
    const uint64_t room = ram_tier_room(physical, reserve, true);
    require(room + pin_tracking_bytes(room) <= physical - reserve, "a pinned copy and its tracking fit above the reserve");
    require(physical - reserve - (room + pin_tracking_bytes(room)) < 64, "a pinned copy leaves no more than rounding");
    require(ram_tier_room(physical, reserve, false) == physical - reserve, "a pageable copy takes all above the reserve");
    require(ram_tier_room(10 * kGiB, 15 * kGiB, true) == 0, "a reserve above the RAM leaves no room");
    // the whole complement fits
    const uint64_t whole = 60 * kGiB;
    require(whole <= room && kept(physical, reserve, whole) > whole - kBlob, "a complement that fits was cut");
    // a small shortfall: the hottest experts that fit are kept, and the gate accepts them
    const uint64_t small = room + 700 * (1ull << 20);
    uint64_t k = kept(physical, reserve, small);
    require(k > 0 && k <= room, "a small shortfall must keep what fits");
    require(small - k < (small - room) + kBlob, "a small shortfall lost more than the shortfall");
    // a big shortfall keeps the room, not nothing
    k = kept(physical, reserve, 120 * kGiB);
    require(k <= room && room - k < kBlob, "a big shortfall must keep the whole room");
    // across readings: the kept bytes and their tracking never pass the reserve
    for (uint64_t gb = 20; gb <= 120; ++gb)
        for (uint64_t r = 0; r <= 16; r += 3) {
            const uint64_t avail = gb * kGiB + 12345, kb = kept(avail, r * kGiB, 200 * kGiB);
            require(kb + pin_tracking_bytes(kb) <= avail - std::min(avail, r * kGiB), "kept bytes went into the reserve");
        }
}

void test_resident_exchange() {
    using namespace basalt::core;
    using namespace basalt::core::detail;
    // 2 layers x 3 experts; the GPU holds (0,1) and (1,2): the compact copy holds the other four
    std::vector<uint64_t> offsets;
    uint64_t bytes = 0;
    std::string error;
    require(make_cache_complement_plan(2, 3, {3, 5}, {{0, 1}, {1, 2}}, {}, offsets, bytes, error), error);
    const std::vector<uint64_t> before = offsets;
    // (1,0) moves into the GPU, (1,2) leaves it: (1,2) takes (1,0)'s bytes' place
    require(exchange_cache_complement(offsets, 3, 5), "a valid exchange was refused");
    require(offsets[5] == before[3] && offsets[3] == kNoCacheComplement, "the exchange did not move the place");
    for (size_t i : {0u, 1u, 2u, 4u}) require(offsets[i] == before[i], "an exchange touched another expert");
    // the copy's size and its set of places are unchanged
    std::vector<uint64_t> a, b;
    for (uint64_t o : before) if (o != kNoCacheComplement) a.push_back(o);
    for (uint64_t o : offsets) if (o != kNoCacheComplement) b.push_back(o);
    std::sort(a.begin(), a.end());
    std::sort(b.begin(), b.end());
    require(a == b, "an exchange changed the compact copy's places");
    const std::vector<uint64_t> after = offsets;
    require(!exchange_cache_complement(offsets, 3, 0), "an `in` the copy does not hold was accepted");
    require(!exchange_cache_complement(offsets, 0, 2), "an `out` the copy holds already was accepted");
    require(!exchange_cache_complement(offsets, 0, 0), "a self-exchange was accepted");
    require(!exchange_cache_complement(offsets, 0, 6), "an out-of-range `out` was accepted");
    require(offsets == after, "a refused exchange changed the offsets");
    // and back: the copy is again what the plan makes for the original placement
    require(exchange_cache_complement(offsets, 5, 3), "the reverse exchange was refused");
    require(offsets == before, "exchanging back did not restore the plan");
}

void test_home_regions() {
    using namespace basalt::core::detail;
    // two regions after a 1000-byte complement: [1000, 1300) and [1300, 1400)
    std::vector<HomeRegion> regions(2);
    regions[0].base = 1000; regions[0].bytes = 300;
    regions[1].base = 1300; regions[1].bytes = 100;
    require(home_region_find(regions, 1000, 100) == 0 && home_region_find(regions, 1200, 100) == 0, "a place in region 0");
    require(home_region_find(regions, 1300, 100) == 1, "a place in region 1");
    require(home_region_find(regions, 1250, 100) == -1, "a place straddling two regions was found");
    require(home_region_find(regions, 999, 10) == -1 && home_region_find(regions, 1400, 1) == -1, "a place outside every region");
    // a region is used while any expert's place lies in it
    std::vector<uint64_t> offsets = {0, kNoCacheComplement, 1100, kNoCacheComplement};
    require(home_region_used(regions[0], offsets) && !home_region_used(regions[1], offsets), "region use");
    offsets[2] = kNoCacheComplement;   // the expert went back into a slot: its place is released
    require(!home_region_used(regions[0], offsets), "a region with no expert is still used");
    offsets[3] = 1399;
    require(home_region_used(regions[1], offsets), "the last byte of a region");
    // a release that leaves one expert in a region keeps the region; only the last release frees it
    offsets = {1000, 1100, 1200, 1300};
    offsets[0] = offsets[1] = kNoCacheComplement;
    require(home_region_used(regions[0], offsets), "a region with one expert left was called unused");
    offsets[2] = kNoCacheComplement;
    require(!home_region_used(regions[0], offsets) && home_region_used(regions[1], offsets), "release of the last expert");
}

void test_cgroup_memory_budget() {
    using namespace basalt::platform;
    constexpr uint64_t GiB = 1ull << 30;
    uint64_t bytes = 0;

    CgroupMemoryStat clean_cache{40 * GiB, 32 * GiB, 0, 0, true};
    require(cgroup_available_bytes(56 * GiB, clean_cache, bytes), "valid cgroup memory.stat was rejected");
    require(bytes == 48 * GiB - 56 * GiB / 64, "clean inactive file cache was not credited against the cgroup cap");

    CgroupMemoryStat dirty_cache{40 * GiB, 32 * GiB, 4 * GiB, 2 * GiB, true};
    require(cgroup_available_bytes(56 * GiB, dirty_cache, bytes), "valid dirty-cache counters were rejected");
    require(bytes == 42 * GiB - 56 * GiB / 64, "dirty/writeback pages were incorrectly counted as reclaimable");

    CgroupMemoryStat oversized_inactive{10 * GiB, 20 * GiB, 0, 0, true};
    require(cgroup_available_bytes(12 * GiB, oversized_inactive, bytes),
            "valid oversized inactive-file counter was rejected");
    require(bytes == 12 * GiB - 12 * GiB / 64, "inactive-file accounting exceeded charged current usage");

    const uint64_t max = std::numeric_limits<uint64_t>::max();
    CgroupMemoryStat large_counters{max, max, max - 1, max, true};
    require(cgroup_available_bytes(max, large_counters, bytes),
            "large memory.stat counters were rejected");
    require(bytes == 0, "dirty/writeback subtraction overflowed or escaped the usage cap");

    CgroupMemoryStat usage_over_limit{60 * GiB, 0, 0, 0, true};
    require(cgroup_available_bytes(56 * GiB, usage_over_limit, bytes),
            "valid over-limit memory counters were rejected");
    require(bytes == 0, "over-limit cgroup usage produced a positive budget");

    CgroupMemoryStat missing_stat{};
    bytes = 123;
    require(!cgroup_available_bytes(56 * GiB, missing_stat, bytes) && bytes == 0,
            "missing memory.stat counters did not fail closed");
}

// memory.stat text -> available bytes, with no /sys read.  A container's own reads sit on the active list, so the
// file total (active + inactive) is what counts as reclaimable.
void test_cgroup_memory_stat_text() {
    using namespace basalt::platform;
    constexpr uint64_t GiB = 1ull << 30;
    auto gib = [](uint64_t n) { return std::to_string(n * GiB); };
    CgroupMemoryStat stat;
    uint64_t bytes = 0;
    const uint64_t limit = 64 * GiB, current = 48 * GiB;

    // file present: mostly active pages (inactive alone would credit 2 GiB)
    require(parse_cgroup_memory_stat("anon 1\nfile " + gib(40) + "\ninactive_file " + gib(2) +
                                         "\nactive_file " + gib(38) + "\nfile_dirty 0\nfile_writeback 0\n",
                                     current, stat) && stat.file == 40 * GiB, "memory.stat with file was rejected");
    require(cgroup_available_bytes(limit, stat, bytes), "file present: available refused");
    require(bytes == (limit - (current - 40 * GiB)) - limit / 64, "active file pages were not counted reclaimable");

    // file missing: the inactive list alone
    require(parse_cgroup_memory_stat("inactive_file " + gib(2) + "\nfile_dirty 0\nfile_writeback 0\n", current, stat) &&
                stat.file == 0, "memory.stat without file was rejected");
    require(cgroup_available_bytes(limit, stat, bytes), "file missing: available refused");
    require(bytes == 17 * GiB, "file missing: wrong fallback to inactive_file");

    // dirty and writeback pages are not reclaimable
    require(parse_cgroup_memory_stat("file " + gib(40) + "\ninactive_file " + gib(10) + "\nfile_dirty " + gib(6) +
                                         "\nfile_writeback " + gib(2) + "\n", current, stat), "dirty text rejected");
    require(cgroup_available_bytes(limit, stat, bytes), "dirty: available refused");
    require(bytes == (limit - (current - 32 * GiB)) - limit / 64, "dirty/writeback pages counted reclaimable");

    // the margin never exceeds half of what is reclaimable
    require(parse_cgroup_memory_stat("file 640\ninactive_file 0\nfile_dirty 0\nfile_writeback 0\n", 1000, stat),
            "small text rejected");
    require(cgroup_available_bytes(64000, stat, bytes) && bytes == 64000 - 680, "margin exceeded half the reclaimable");

    // shared memory (pinned host buffers) is in `file` but never reclaimed
    require(parse_cgroup_memory_stat("file " + gib(40) + "\nshmem " + gib(30) + "\ninactive_file " + gib(2) +
                                         "\nfile_dirty 0\nfile_writeback 0\n", current, stat) && stat.shmem == 30 * GiB,
            "memory.stat with shmem was rejected");
    require(cgroup_available_bytes(limit, stat, bytes), "shmem: available refused");
    require(bytes == (limit - (current - 10 * GiB)) - limit / 64, "shared memory counted reclaimable");
    require(parse_cgroup_memory_stat("file " + gib(4) + "\nshmem " + gib(6) + "\ninactive_file " + gib(1) +
                                         "\nfile_dirty 0\nfile_writeback 0\n", current, stat) &&
                cgroup_available_bytes(limit, stat, bytes) && bytes == (limit - (current - 1 * GiB)) - 1 * GiB / 2,
            "shmem above file: the inactive list alone");
    // malformed text fails closed
    require(!parse_cgroup_memory_stat("inactive_file 1\nfile_dirty 0\n", current, stat), "missing writeback accepted");
    require(!parse_cgroup_memory_stat("file 1\nfile 2\ninactive_file 1\nfile_dirty 0\nfile_writeback 0\n", current, stat),
            "duplicate file accepted");
    require(!parse_cgroup_memory_stat("inactive_file x\n", current, stat), "non-numeric value accepted");
}

// The host RAM probe with fake /proc and cgroup trees: v2 (a limit, "max", a missing or malformed limit), v1
// (a limit, unlimited), and no cgroup line at all.
void test_host_memory() {
    using namespace basalt::platform;
    constexpr uint64_t GiB = 1ull << 30;
    HostMemory m;
    TempDirectory t;
    auto put = [&](const fs::path& rel, const std::string& text) {
        fs::create_directories((t.path / rel).parent_path());
        std::ofstream(t.path / rel) << text;
    };
    put("meminfo", "MemTotal: 134217728 kB\nMemAvailable: 104857600 kB\n");   // 100 GiB available
    const std::string mi = (t.path / "meminfo").string(), cg = (t.path / "cgroup").string(),
                      root = (t.path / "fs").string();
    auto probe = [&](const std::string& self) {
        put("cgroup", self);
        return host_available_memory(m, mi, cg, root);
    };
    // no cgroup line at all: MemAvailable alone
    require(probe("") && m.available == 100 * GiB && m.cgroup_limit == ~0ull &&
                m.host_available == 100 * GiB && m.host_pinnable == 100 * GiB && m.cgroup_available == ~0ull,
            "no cgroup: MemAvailable alone");
    // v2, a 48 GiB limit with 16 GiB charged, 4 GiB of it clean cache
    put("fs/cgroup.controllers", "memory\n");
    put("fs/box/memory.max", std::to_string(48 * GiB) + "\n");
    put("fs/box/memory.current", std::to_string(16 * GiB) + "\n");
    put("fs/box/memory.stat", "inactive_file " + std::to_string(4 * GiB) + "\nfile_dirty 0\nfile_writeback 0\n");
    require(probe("0::/box\n") && m.available == 36 * GiB - 48 * GiB / 64 && m.cgroup_limit == 48 * GiB &&
                m.host_available == 100 * GiB && m.host_pinnable == 100 * GiB && m.cgroup_available == m.available,
            "v2 limit");
    put("fs/box/memory.max", "max\n");
    require(probe("0::/box\n") && m.available == 100 * GiB && m.cgroup_limit == ~0ull, "v2 max");
    put("fs/box/memory.max", "48G\n");
    require(!probe("0::/box\n"), "v2 malformed limit accepted");
    fs::remove(t.path / "fs/box/memory.max");
    require(probe("0::/box\n") && m.available == 100 * GiB && m.cgroup_limit == ~0ull,
            "v2 group without memory.max (no memory controller there): MemAvailable alone");
    // v1: the memory controller's group (a hybrid line list), a 32 GiB limit with 10 GiB used
    put("fs/memory/docker/abc/memory.limit_in_bytes", std::to_string(32 * GiB) + "\n");
    put("fs/memory/docker/abc/memory.usage_in_bytes", std::to_string(10 * GiB) + "\n");
    put("fs/memory/memory.limit_in_bytes", "9223372036854771712\n");   // the root: unlimited
    put("fs/memory/memory.usage_in_bytes", std::to_string(50 * GiB) + "\n");
    require(probe("12:cpu,cpuacct:/docker/abc\n4:memory:/docker/abc\n1:name=systemd:/docker/abc\n") &&
            m.available == 22 * GiB && m.cgroup_limit == 32 * GiB, "v1 limit");
    put("fs/memory/docker/abc/memory.limit_in_bytes", "9223372036854771712\n");
    require(probe("4:memory:/docker/abc\n") && m.available == 100 * GiB && m.cgroup_limit == ~0ull, "v1 unlimited");
    // v1 memory.stat: the clean inactive file cache counts as free, dirty and writeback pages do not
    put("fs/memory/docker/abc/memory.limit_in_bytes", std::to_string(32 * GiB) + "\n");
    put("fs/memory/docker/abc/memory.stat", "cache 1\ntotal_inactive_file " + std::to_string(6 * GiB) +
                                            "\ntotal_dirty " + std::to_string(1 * GiB) + "\ntotal_writeback " +
                                            std::to_string(1 * GiB) + "\n");
    require(probe("4:memory:/docker/abc\n") && m.available == 26 * GiB - 32 * GiB / 64 && m.cgroup_limit == 32 * GiB,
            "v1 page cache counted as used");
    // a v1 group not visible here, and no limit at the mount's root: MemAvailable alone
    require(probe("4:memory:/elsewhere\n") && m.available == 100 * GiB && m.cgroup_limit == ~0ull,
            "v1 group not mounted");
    // no /proc/self/cgroup at all: MemAvailable alone
    require(host_available_memory(m, mi, (t.path / "missing").string(), root) && m.available == 100 * GiB &&
                m.cgroup_limit == ~0ull, "no cgroup file");
    // CMA pageblocks cannot back a long-term pin: the larger of CmaTotal and CmaFree (reported even with CmaTotal 0)
    // leaves `pinnable`, never `available`; a cgroup room below that caps both
    require(probe("") && m.pinnable == 100 * GiB, "no CmaFree: pinnable is the available RAM");
    put("meminfo", "MemTotal: 134217728 kB\nMemFree: 94371840 kB\nMemAvailable: 104857600 kB\nCmaTotal: 0 kB\n"
                   "CmaFree: 13631488 kB\n");
    require(probe("") && m.available == 100 * GiB && m.pinnable == 87 * GiB, "CmaFree left out of pinnable");
    require(m.free == 90 * GiB && m.cma_free == 13 * GiB && m.cma_total == 0, "MemFree, CmaFree and CmaTotal read");
    put("fs/box/memory.max", "48G\n");
    require(!probe("0::/box\n") && m.free == 90 * GiB && m.cma_free == 13 * GiB,
            "a malformed cgroup file keeps the meminfo figures");
    put("fs/box/memory.max", std::to_string(48 * GiB) + "\n");   // the v2 group above, its limit back
    require(probe("0::/box\n") && m.available == 36 * GiB - 48 * GiB / 64 && m.pinnable == m.available &&
                m.host_available == 100 * GiB && m.host_pinnable == 87 * GiB && m.cgroup_available == m.available,
            "a cgroup room below the pinnable RAM caps it");
    put("fs/box/memory.max", std::to_string(112 * GiB) + "\n");   // a room between the pinnable and available RAM
    require(probe("0::/box\n") && m.available == 100 * GiB - 112 * GiB / 64 && m.pinnable == 87 * GiB &&
                m.host_pinnable == 87 * GiB && m.cgroup_available == m.available,
            "a cgroup room above the pinnable RAM keeps CmaFree out");
    // cgroup v2 ceiling with a large host reserve: MemAvailable 115 GiB, memory.max 72 GiB, memory.current 0.5 GiB
    put("meminfo", "MemTotal: 134217728 kB\nMemAvailable: 120586240 kB\n");
    put("fs/box/memory.max", std::to_string(72 * GiB) + "\n");
    put("fs/box/memory.current", std::to_string(GiB / 2) + "\n");
    put("fs/box/memory.stat", "inactive_file 0\nfile_dirty 0\nfile_writeback 0\n");
    require(probe("0::/box\n") && m.available == 72 * GiB - GiB / 2 && m.host_available == 115 * GiB &&
                m.host_pinnable == 115 * GiB && m.cgroup_available == 72 * GiB - GiB / 2 &&
                ram_usable(m, 32 * GiB, true) == 70 * GiB - GiB / 2 &&
                effective_ram_reserve(m, 32 * GiB, true) == 2 * GiB,
            "v2 cgroup reserve applies against host RAM rather than cgroup ceiling");
    put("meminfo", "MemTotal: 134217728 kB\nMemAvailable: 104857600 kB\nCmaTotal: 20971520 kB\nCmaFree: 2097152 kB\n");
    require(probe("") && m.available == 100 * GiB && m.pinnable == 80 * GiB,
            "the cache in CMA pageblocks counted as pinnable");
    put("meminfo", "MemTotal: 134217728 kB\nMemAvailable: 104857600 kB\nCmaFree: 125829120 kB\n");
    require(probe("") && m.available == 100 * GiB && m.pinnable == 0, "CmaFree above MemAvailable: nothing pinnable");
    // a pinned fill whose end leaves fewer free pages outside the CMA pageblocks than in them takes base pages
    HostMemory cma{100 * GiB, ~0ull, 87 * GiB, 100 * GiB, 13 * GiB};
    HostMemory cached{100 * GiB, ~0ull, 87 * GiB, 23 * GiB, 13 * GiB};   // most of the RAM is page cache
    HostMemory cma_cached{100 * GiB, ~0ull, 87 * GiB, 40 * GiB, 0, 13 * GiB};   // the CMA pageblocks hold cache
    HostMemory room_only{100 * GiB, ~0ull, 80 * GiB, 95 * GiB, 2 * GiB, 20 * GiB};   // only the pinnable room says so
    HostMemory small_cma{100 * GiB, ~0ull, 100 * GiB, 1 * GiB, 32ull << 20};      // a CMA area below the floor
    require(!basalt::core::pin_reaches_cma(60 * GiB, cma) && basalt::core::pin_reaches_cma(80 * GiB, cma) &&
                basalt::core::pin_reaches_cma(1 * GiB, cached) && basalt::core::pin_reaches_cma(30 * GiB, cma_cached) &&
                !basalt::core::pin_reaches_cma(20 * GiB, cma_cached) &&
                basalt::core::pin_reaches_cma(70 * GiB, room_only) &&
                !basalt::core::pin_reaches_cma(99 * GiB, small_cma) &&
                !basalt::core::pin_reaches_cma(99 * GiB, HostMemory{100 * GiB, ~0ull, 100 * GiB}),
            "pin_reaches_cma");
    put("meminfo", "MemTotal: 134217728 kB\nMemAvailable: 104857600 kB\n");
    // no MemAvailable: the RAM cannot be determined
    put("meminfo-old", "MemTotal: 134217728 kB\nMemFree: 1024 kB\n");
    require(!host_available_memory(m, (t.path / "meminfo-old").string(), cg, root), "no MemAvailable accepted");
    // the system's own files (empty paths): some RAM, and no container limit where the OS keeps no accounting file
    require(host_available_memory(m) && m.available > 0, "this machine's RAM");
    if (basalt::platform::meminfo_path().empty()) require(m.cgroup_limit == ~0ull, "no cgroup limit without cgroup files");
    // available_memory() is that same reading (in a memory-limited cgroup, the room under the limit, not MemAvailable);
    // the two reads are moments apart, so they agree within a GiB
    const uint64_t avail = available_memory();
    require(host_available_memory(m) && avail > 0 && avail <= m.available + GiB && m.available <= avail + GiB,
            "available_memory() is not the host reading");
    // ram_budget() and pinnable_memory() take the pinnable reading
    bool known = false;
    const uint64_t pinnable = pinnable_memory(), budget = ram_budget(&known), reserve = ram_reserve();
    const uint64_t want = pinnable > reserve ? pinnable - reserve : 0;
    require(host_available_memory(m) && pinnable <= m.pinnable + GiB && m.pinnable <= pinnable + GiB && known &&
                budget <= want + GiB && want <= budget + GiB,
            "ram_budget() or pinnable_memory() is not the pinnable reading");
    // ram_budget(.., false), for memory that is not pinned, takes the available reading
    const uint64_t unpinned = ram_budget(&known, false), plain = avail > reserve ? avail - reserve : 0;
    require(known && unpinned <= plain + GiB && plain <= unpinned + GiB,
            "ram_budget(pinned=false) is not the available reading");
}

// A container whose own cgroup namespace shows its group as the mount's root, while /proc/self/cgroup names the
// group by its host path (not visible here): the limit is read at the root.  The hybrid layout (v1 controllers plus a
// unified line) reads the v1 memory controller.
void test_host_memory_namespaced() {
    using namespace basalt::platform;
    constexpr uint64_t GiB = 1ull << 30;
    const std::string id = "/docker/4f3c2a";
    struct Tree {
        TempDirectory t;
        void put(const fs::path& rel, const std::string& text) {
            fs::create_directories((t.path / rel).parent_path());
            std::ofstream(t.path / rel) << text;
        }
        bool probe(HostMemory& m, const std::string& self) {
            put("meminfo", "MemTotal: 134217728 kB\nMemAvailable: 104857600 kB\n");   // 100 GiB available
            put("cgroup", self);
            return host_available_memory(m, (t.path / "meminfo").string(), (t.path / "cgroup").string(),
                                         (t.path / "fs").string());
        }
    };
    HostMemory m;
    {   // hybrid (the rented container's layout): v1 controllers, memory among them, and a unified line
        Tree h;
        h.put("fs/memory/memory.limit_in_bytes", std::to_string(64 * GiB) + "\n");
        h.put("fs/memory/memory.usage_in_bytes", std::to_string(20 * GiB) + "\n");
        h.put("fs/memory/memory.stat", "total_inactive_file " + std::to_string(8 * GiB) +
                                       "\ntotal_dirty 0\ntotal_writeback 0\n");
        h.put("fs/unified/cgroup.controllers", "\n");
        const std::string self = "12:pids:" + id + "\n11:cpu,cpuacct:" + id + "\n4:memory:" + id +
                                 "\n1:name=systemd:" + id + "\n0::" + id + "\n";
        require(h.probe(m, self) && m.available == 52 * GiB - 64 * GiB / 64 && m.cgroup_limit == 64 * GiB, "hybrid layout");
        // the same without a limit on the container: MemAvailable alone
        h.put("fs/memory/memory.limit_in_bytes", "9223372036854771712\n");
        require(h.probe(m, self) && m.available == 100 * GiB && m.cgroup_limit == ~0ull, "hybrid, unlimited");
        // and without the v1 mount at all
        fs::remove_all(h.t.path / "fs/memory");
        require(h.probe(m, self) && m.available == 100 * GiB && m.cgroup_limit == ~0ull, "hybrid, no v1 mount");
    }
    {   // pure v1, the group's path hidden: read at the memory mount's root
        Tree v1;
        v1.put("fs/memory/memory.limit_in_bytes", std::to_string(16 * GiB) + "\n");
        v1.put("fs/memory/memory.usage_in_bytes", std::to_string(4 * GiB) + "\n");
        require(v1.probe(m, "4:memory:" + id + "\n3:cpuset:" + id + "\n") && m.available == 12 * GiB &&
                    m.cgroup_limit == 16 * GiB, "v1, hidden path");
    }
    {   // pure v2, the group's path hidden: read at the mount's root
        Tree v2;
        v2.put("fs/cgroup.controllers", "cpu memory pids\n");
        v2.put("fs/memory.max", std::to_string(48 * GiB) + "\n");
        v2.put("fs/memory.current", std::to_string(16 * GiB) + "\n");
        v2.put("fs/memory.stat", "inactive_file " + std::to_string(4 * GiB) + "\nfile_dirty 0\nfile_writeback 0\n");
        require(v2.probe(m, "0::" + id + "\n") && m.available == 36 * GiB - 48 * GiB / 64 && m.cgroup_limit == 48 * GiB,
                "v2, hidden path");
        // the host's own root (no memory.max): MemAvailable alone
        fs::remove(v2.t.path / "fs/memory.max");
        require(v2.probe(m, "0::/\n") && m.available == 100 * GiB && m.cgroup_limit == ~0ull, "v2, root group");
    }
    {   // no cgroup line at all
        Tree none;
        require(none.probe(m, "") && m.available == 100 * GiB && m.cgroup_limit == ~0ull, "no cgroup line");
    }
}

void test_arena_v8_mixed_layout() {
    if constexpr (!basalt::platform::kX86) return;
    int devices = 0;
    if (cudaGetDeviceCount(&devices) != cudaSuccess || devices <= 0) {
        (void) cudaGetLastError();
        return;
    }
    using namespace basalt::core;
    using namespace basalt::kernels::cpu;
    constexpr int64_t layers = 2;
    constexpr int64_t experts = 3;
    constexpr int64_t embedding = 2048;
    constexpr int64_t feed_forward = 512;
    TempDirectory dir;

    const int t40 = kStqPairTypeBase + (40 - 24) / 2;
    const int t32 = kStqPairTypeBase + (32 - 24) / 2;
    const int t24 = kStqPairTypeBase + (24 - 24) / 2;
    NativeFmt f40, f32_24, f24;
    std::string err;
    require(native_fmt(t40, t40, embedding, feed_forward, f40, err) &&
                native_fmt(t32, t24, embedding, feed_forward, f32_24, err) &&
                native_fmt(t24, t24, embedding, feed_forward, f24, err),
            "PAIR1 native_fmt unavailable for ArenaExpertSource v8 test: " + err);
    require(f40.bytes > f32_24.bytes && f32_24.bytes > f24.bytes, "PAIR1 mixed sizes not strictly ordered");

    const uint64_t l0_bytes = (uint64_t) f40.bytes + f32_24.bytes + f24.bytes;
    const uint64_t l1_bytes = (uint64_t) f24.bytes + f40.bytes + f24.bytes;
    const uint64_t total = l0_bytes + l1_bytes;
    std::ostringstream os;
    os << "# experts v8: layer gu_type d_type offset max_blob_bytes up_type (n_expert " << experts
       << ", total " << total << ")\n";
    os << "0 " << t40 << ' ' << t40 << " 0 " << f40.bytes << ' ' << t40 << '\n';
    os << "e 0 0 " << t40 << ' ' << t40 << ' ' << t40 << ' ' << f40.bytes << '\n';
    os << "e 0 1 " << t32 << ' ' << t24 << ' ' << t32 << ' ' << f32_24.bytes << '\n';
    os << "e 0 2 " << t24 << ' ' << t24 << ' ' << t24 << ' ' << f24.bytes << '\n';
    os << "1 " << t40 << ' ' << t40 << ' ' << l0_bytes << ' ' << f40.bytes << ' ' << t40 << '\n';
    os << "e 1 0 " << t24 << ' ' << t24 << ' ' << t24 << ' ' << f24.bytes << '\n';
    os << "e 1 1 " << t40 << ' ' << t40 << ' ' << t40 << ' ' << f40.bytes << '\n';
    os << "e 1 2 " << t24 << ' ' << t24 << ' ' << t24 << ' ' << f24.bytes << '\n';
    require(expert_layout_load_text(os.str(), layers, experts, err, embedding, feed_forward),
            "could not load synthetic v8 layout for ArenaExpertSource: " + err);
    const ExpertLayout& lay = expert_layout();

    std::vector<std::pair<uint64_t, char>> markers;
    const char head_marks[6] = {'A', 'B', 'C', 'D', 'E', 'F'};
    const char tail_marks[6] = {'a', 'b', 'c', 'd', 'e', 'f'};
    for (int64_t l = 0; l < layers; ++l) {
        for (int64_t e = 0; e < experts; ++e) {
            const uint64_t off = lay.blob_offset(l, e);
            const uint64_t sz = lay.blob_size(l, e);
            markers.emplace_back(off, head_marks[l * experts + e]);
            markers.emplace_back(off + sz - 1, tail_marks[l * experts + e]);
        }
    }
    create_experts(dir.path, total, markers);

    ExpertFiles files;
    files.experts = FileRange((dir.path / "experts.bin").string());
    ArenaExpertSource arena;
    require(arena.open(files, layers, experts, 2, err), "ArenaExpertSource::open failed on v8 mixed layout: " + err);
    require(arena.mapped() && arena.blobs() == layers * experts, "ArenaExpertSource v8 state mismatch");
    for (int64_t l = 0; l < layers; ++l) {
        for (int64_t e = 0; e < experts; ++e) {
            const uint8_t* p = arena.blob(l, e);
            const uint64_t sz = lay.blob_size(l, e);
            require(p != nullptr && p == arena.resident_blob(l, e), "ArenaExpertSource v8 blob pointer mismatch");
            require((char) p[0] == head_marks[l * experts + e] &&
                        (char) p[sz - 1] == tail_marks[l * experts + e],
                    "ArenaExpertSource v8 blob marker mismatch (layer overlap or truncation)");
        }
    }
    arena.close();
    if (!basalt::platform::arena_source_version(files.experts.path).empty()) {
        const auto backing = (dir.path / "reuse.arena").string();
        require(arena.open(files, layers, experts, 2, err, backing), "first fill: " + err);
        require(arena.blob(0, 0)[131072] == 0, "expected unmarked byte");
        arena.close();
        require(arena.open(files, layers, experts, 2, err, backing), "reuse: " + err);
        require(arena.load_gib_per_second() == 0, "a matching arena should skip loading");
        arena.close();
        fs::rename(dir.path / "experts.bin", dir.path / "previous.bin");
        markers.emplace_back(131072, 'Z');   // outside all three sampled regions
        create_experts(dir.path, total, markers);
        require(!arena.open(files, layers, experts, 2, err, backing) &&
                    err.find("shared arena source changed") != std::string::npos,
                "refuse stale expert bytes after a same-size pack replacement");
    }
}

void test_v8_spare_best_fit() {
    if constexpr (!basalt::platform::kX86) return;
    int devices = 0;
    if (cudaGetDeviceCount(&devices) != cudaSuccess || devices <= 0) {
        (void) cudaGetLastError();
        return;
    }
    using namespace basalt::core;
    using namespace basalt::kernels::cpu;
    constexpr int64_t layers = 1;
    constexpr int64_t experts = 3;
    constexpr int64_t embedding = 2048;
    constexpr int64_t feed_forward = 512;
    TempDirectory dir;

    const int t40 = kStqPairTypeBase + (40 - 24) / 2;
    const int t32 = kStqPairTypeBase + (32 - 24) / 2;
    const int t24 = kStqPairTypeBase + (24 - 24) / 2;
    NativeFmt f40, f32_24, f24;
    std::string err;
    require(native_fmt(t40, t40, embedding, feed_forward, f40, err) &&
                native_fmt(t32, t24, embedding, feed_forward, f32_24, err) &&
                native_fmt(t24, t24, embedding, feed_forward, f24, err),
            "PAIR1 native_fmt unavailable for v8 spare test: " + err);
    require(f40.bytes > f32_24.bytes && f32_24.bytes > f24.bytes, "PAIR1 sizes not ordered");

    const uint64_t total = (uint64_t) f40.bytes + f32_24.bytes + f24.bytes;
    std::ostringstream os;
    os << "# experts v8: layer gu_type d_type offset max_blob_bytes up_type (n_expert " << experts
       << ", total " << total << ")\n";
    os << "0 " << t40 << ' ' << t40 << " 0 " << f40.bytes << ' ' << t40 << '\n';
    os << "e 0 0 " << t40 << ' ' << t40 << ' ' << t40 << ' ' << f40.bytes << '\n';
    os << "e 0 1 " << t32 << ' ' << t24 << ' ' << t32 << ' ' << f32_24.bytes << '\n';
    os << "e 0 2 " << t24 << ' ' << t24 << ' ' << t24 << ' ' << f24.bytes << '\n';
    require(expert_layout_load_text(os.str(), layers, experts, err, embedding, feed_forward),
            "could not load synthetic v8 layout for spare test: " + err);

    create_experts(dir.path, total, {{0, 'L'}, {f40.bytes, 'M'}, {f40.bytes + f32_24.bytes, 'S'}});

    FileExpertSource src;
    require(src.open(FileRange((dir.path / "experts.bin").string()), layers, experts, err),
            "FileExpertSource::open failed: " + err);
    ExpertCache cache;
    require(cache.open(1, layers, experts, (int64_t) f40.bytes, err), "ExpertCache::open failed: " + err);
    const int32_t sl = cache.admit(0, 0);
    require(sl == 0 && cache.fill_slot(sl, src.blob(0, 0), nullptr, err, (int64_t) f40.bytes),
            "ExpertCache::fill_slot failed: " + err);
    src.set_spares(1);   // allocates at least 8 max-sized (f40) spare places
    require(src.pin_cache_complement(cache, err, /*pin=*/false, /*additional_gpu_pairs=*/{},
                                     /*lend_from_slot=*/-1, /*headroom_bytes=*/0),
            "pin_cache_complement failed: " + err);
    require(!src.has_resident(0, 0) && src.has_resident(0, 1) && src.has_resident(0, 2),
            "unexpected initial v8 complement residency");
    const int64_t init_spares = src.spares_free();
    require(init_spares >= 1, "expected at least 1 initial spare place");

    // Drain all initial large (f40) spares except one so the remaining pool has exactly one f40 place.
    std::vector<uint64_t> drained;
    while (src.spares_free() > 1) {
        uint64_t off_d = 0;
        require(src.spare_take(0, off_d, 0) != nullptr, "draining initial large spares failed");
        drained.push_back(off_d);
    }

    // Releasing small expert 2 adds a small (f24) free place beside the single large (f40) spare.
    require(src.spare_release(0, 2), "spare_release(0, 2) failed");
    require(src.spares_free() == 2, "expected 2 free places after release");

    // Taking for small expert 2 must pick the small f24 place (best-fit), leaving the large f40 place free.
    uint64_t off_small = 0, off_large = 0;
    uint8_t* p_small = src.spare_take(0, off_small, 2);
    require(p_small != nullptr, "spare_take for small expert failed");
    require(!src.spare_pinned(0, off_small, 2), "pageable spare reported as pinned");
    require(!src.spare_pinned(-1, off_small, 2), "invalid layer reported as pinned");
    uint8_t* p_large = src.spare_take(0, off_large, 0);
    require(p_large != nullptr && off_large != off_small,
            "spare_take for large expert failed (small take consumed the large spare)");

    // Return the small place, then land small expert 2 into the LARGE place and release it:
    // its true f40 capacity must be preserved (never shrunk to f24).
    src.spare_return(0, off_small);
    require(src.spare_land(0, 2, off_large), "spare_land small into large failed");
    require(src.spare_release(0, 2), "spare_release after landing small into large failed");

    uint64_t off_large2 = 0;
    require(src.spare_take(0, off_large2, 0) != nullptr && off_large2 == off_large,
            "large spare capacity shrank after holding a smaller v8 expert");

    // With only the small f24 place left, taking for large expert 0 must fail cleanly (no overflow).
    uint64_t off_fail = 0;
    require(src.spare_take(0, off_fail, 0) == nullptr, "oversized take accepted a smaller v8 place");
    src.spare_return(0, off_large2);
    for (uint64_t off_d : drained) src.spare_return(0, off_d);
    src.close();
    cache.close();
}


#include "file_expert_source_shared_test.inc"

}  // namespace

int main() {
    try {
        test_home_regions();
        test_complement_plan();
        test_resident_lend_region();
        test_resident_exchange();
        test_plan_reserve();
        test_ram_tier_room();
        test_file_cache_keep();
        test_file_cache_keep_commit();
        test_cgroup_memory_budget();
        test_cgroup_memory_stat_text();
        test_host_memory();
        test_host_memory_namespaced();
        test_native_variable_layout();
        test_v8_mixed_layout();
        test_arena_v8_mixed_layout();
        test_v8_spare_best_fit();
        test_shared_complement_pool();
        std::cout << "file_expert_source_test: PASS\n";
        return 0;
    } catch (const std::exception& error) {
        std::cerr << "file_expert_source_test: " << error.what() << '\n';
        return 1;
    }
}
