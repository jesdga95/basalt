#include "basalt/core/expert_source.hpp"
#include "basalt/core/loader.hpp"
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
        for (const uint64_t r : {roof, uint64_t{500}}) require(complement_lend_room(true, true, r, cx + sp) == complement_lend_room(true, false, r, cx + sp), "a peer start follows one card");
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

#include "file_expert_host_memory.inc"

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

}  // namespace

namespace basalt::core::detail {
struct FileExpertSourceTestAccess {
    static void set_geometry(FileExpertSource& s, int64_t layers, int64_t experts,
                             std::vector<uint64_t> layer_blob_bytes) {
        s.n_layers_ = layers;
        s.n_expert_ = experts;
        s.layer_blob_bytes_ = std::move(layer_blob_bytes);
    }
    static void set_complement(FileExpertSource& s, const uint8_t* host, uint64_t bytes,
                               std::vector<uint64_t> offsets, const uint8_t* device,
                               std::vector<uint64_t> slice_at, std::vector<const uint8_t*> slice_dev,
                               bool pinned, bool partial, uint64_t pin_limit, bool unpinned = false) {
        s.complement_ready_ = true;
        s.complement_host_ = host;
        s.complement_bytes_ = bytes;
        s.complement_offsets_ = std::move(offsets);
        s.complement_device_ = device;
        s.complement_slice_at_ = std::move(slice_at);
        s.complement_slice_dev_ = std::move(slice_dev);
        s.complement_pinned_ = pinned;
        s.complement_partial_ = partial;
        s.complement_pin_limit_ = pin_limit;
        s.unpinned_ = unpinned;
    }
    static void set_logical(FileExpertSource& s, std::vector<uint64_t> places) {
        s.logical_mode_ = !places.empty();
        s.logi_off_ = std::move(places);
    }
    static void set_top(FileExpertSource& s, const uint8_t* device, uint64_t bytes, bool pinned) {
        s.top_device_ = device;
        s.top_bytes_ = bytes;
        s.top_pinned_ = pinned;
    }
    static void set_homes(FileExpertSource& s, std::vector<HomeRegion> homes) {
        s.homes_ = std::move(homes);
    }
};
}  // namespace basalt::core::detail

namespace {

void test_sliced_complement_device_alias_and_pcie_layer() {
    using namespace basalt::core;
    using Access = basalt::core::detail::FileExpertSourceTestAccess;
    constexpr uint64_t kBlob = 4096;
    const uint8_t host_buf[4 * kBlob] = {};
    const uint8_t dev_slice0[2 * kBlob] = {};
    const uint8_t dev_slice1[2 * kBlob] = {};
    const uint8_t dev_top[kBlob] = {};
    const uint8_t dev_home[kBlob] = {};

    // 2 layers x 3 experts:
    // (0,0) in GPU cache (kNoCacheComplement)
    // (0,1) at offset 0 (slice 0)
    // (0,2) at offset 4096 (slice 0)
    // (1,0) at offset 8192 (slice 1)
    // (1,1) at offset 12288 (slice 1)
    // (1,2) in GPU cache (kNoCacheComplement)
    const std::vector<uint64_t> offsets = {
        detail::kNoCacheComplement, 0, kBlob,
        2 * kBlob, 3 * kBlob, detail::kNoCacheComplement,
    };

    FileExpertSource src;
    Access::set_geometry(src, 2, 3, {kBlob, kBlob});

    // 1) Sliced complement with complement_device_ == nullptr: must still serve device_alias and pcie_layer.
    Access::set_complement(src, host_buf, 4 * kBlob, offsets, /*device=*/nullptr,
                           {0, 2 * kBlob}, {dev_slice0, dev_slice1},
                           /*pinned=*/true, /*partial=*/true, /*pin_limit=*/4 * kBlob);
    require(src.pcie_layer(0) && src.pcie_layer(1), "sliced complement with null complement_device_ lost pcie_layer");
    require(!src.pcie_layer(-1) && !src.pcie_layer(2), "pcie_layer accepted out-of-range layer");
    require(src.device_alias(0, 0) == nullptr && src.device_alias(1, 2) == nullptr,
            "GPU-resident experts must not report a complement device_alias");
    require(src.device_alias(0, 1) == dev_slice0 && src.device_alias(0, 2) == dev_slice0 + kBlob,
            "slice 0 device_alias mismatch");
    require(src.device_alias(1, 0) == dev_slice1 && src.device_alias(1, 1) == dev_slice1 + kBlob,
            "slice 1 device_alias mismatch");

    // A replica's packed plan can leave expert zero out even when the layer has mapped experts.
    Access::set_logical(src, {0, 1, 0, 2, 3, 0});
    require(src.pcie_layer_logical(0) && src.pinned_logical(0, 1) && !src.pinned_logical(0, 2),
            "a sliced replica must keep mapped experts eligible according to its own packed plan");
    Access::set_logical(src, {});

    // 2) Partially pinned sliced complement: only slice 0 [0, 2*kBlob) is within complement_pin_limit_.
    Access::set_complement(src, host_buf, 4 * kBlob, offsets, /*device=*/nullptr,
                           {0}, {dev_slice0},
                           /*pinned=*/true, /*partial=*/true, /*pin_limit=*/2 * kBlob);
    require(src.pcie_layer(0) && src.pcie_layer(1), "partial sliced complement must advertise pcie_layer");
    require(src.pinned(0, 1) && src.device_alias(0, 1) == dev_slice0, "pinned prefix slice 0 failed");
    require(src.pinned(0, 2) && src.device_alias(0, 2) == dev_slice0 + kBlob, "pinned prefix slice 0 offset failed");
    require(!src.pinned(1, 0) && src.device_alias(1, 0) == nullptr, "unpinned tail must return null device_alias");
    require(!src.pinned(1, 1) && src.device_alias(1, 1) == nullptr, "unpinned tail end must return null device_alias");

    // 3) Unpinned (SLEEP) or not pinned: pcie_layer and device_alias must be disabled.
    Access::set_complement(src, host_buf, 4 * kBlob, offsets, /*device=*/nullptr,
                           {0, 2 * kBlob}, {dev_slice0, dev_slice1},
                           /*pinned=*/true, /*partial=*/true, /*pin_limit=*/4 * kBlob, /*unpinned=*/true);
    require(!src.pcie_layer(0) && !src.pcie_layer(1) && src.device_alias(0, 1) == nullptr,
            "unpinned sliced complement must not advertise PCIe access");

    Access::set_complement(src, host_buf, 4 * kBlob, offsets, /*device=*/nullptr,
                           {0, 2 * kBlob}, {nullptr, nullptr},
                           /*pinned=*/true, /*partial=*/true, /*pin_limit=*/4 * kBlob);
    require(!src.pcie_layer(0) && src.device_alias(0, 1) == nullptr,
            "all-null slice device pointers must not advertise PCIe access");

    // 3b) Mixed-null slice tables and mismatched slice vector lengths.
    Access::set_complement(src, host_buf, 4 * kBlob, offsets, /*device=*/nullptr,
                           {0, 2 * kBlob}, {nullptr, dev_slice1},
                           /*pinned=*/true, /*partial=*/true, /*pin_limit=*/4 * kBlob);
    require(src.pcie_layer(0) && src.pcie_layer(1), "mixed-null slice table must advertise pcie_layer");
    require(src.device_alias(0, 1) == nullptr && src.device_alias(0, 2) == nullptr,
            "null slice 0 must return null device_alias");
    require(src.device_alias(1, 0) == dev_slice1 && src.device_alias(1, 1) == dev_slice1 + kBlob,
            "mapped slice 1 must still return device_alias");

    Access::set_complement(src, host_buf, 4 * kBlob, offsets, /*device=*/nullptr,
                           {0, 2 * kBlob}, {dev_slice0, nullptr},
                           /*pinned=*/true, /*partial=*/true, /*pin_limit=*/4 * kBlob);
    require(src.pcie_layer(0) && src.device_alias(0, 1) == dev_slice0 && src.device_alias(1, 0) == nullptr,
            "mapped slice 0 + null slice 1 mismatch");

    Access::set_complement(src, host_buf, 4 * kBlob, offsets, /*device=*/nullptr,
                           {0, 2 * kBlob}, {dev_slice0},
                           /*pinned=*/true, /*partial=*/true, /*pin_limit=*/4 * kBlob);
    require(!src.pcie_layer(0) && src.device_alias(0, 1) == nullptr,
            "mismatched slice vector sizes must fail closed");

    // 4) Unpinned complement, but pinned top-up and home regions (expert 0 is in GPU cache).
    std::vector<uint64_t> top_home_offsets = {
        detail::kNoCacheComplement, 4 * kBlob, 5 * kBlob,
        detail::kNoCacheComplement, detail::kNoCacheComplement, detail::kNoCacheComplement,
    };
    Access::set_complement(src, host_buf, 4 * kBlob, top_home_offsets, /*device=*/nullptr,
                           {}, {}, /*pinned=*/false, /*partial=*/false, /*pin_limit=*/0);
    Access::set_top(src, dev_top, kBlob, /*pinned=*/true);
    detail::HomeRegion hr;
    hr.base = 5 * kBlob;
    hr.bytes = kBlob;
    hr.device = dev_home;
    hr.pinned = true;
    Access::set_homes(src, {hr});
    require(src.pcie_layer(0), "pinned top-up/home regions must advertise pcie_layer even when expert 0 is not in RAM");
    require(src.device_alias(0, 1) == dev_top, "top-up device_alias mismatch");
    require(src.device_alias(0, 2) == dev_home, "home region device_alias mismatch");

    // 4b) SLEEP-unpinned complement with pinned top-up/home regions still serves top-up/home aliases.
    Access::set_complement(src, host_buf, 4 * kBlob, top_home_offsets, /*device=*/nullptr,
                           {0, 2 * kBlob}, {dev_slice0, dev_slice1},
                           /*pinned=*/true, /*partial=*/true, /*pin_limit=*/4 * kBlob, /*unpinned=*/true);
    require(src.pcie_layer(0) && src.device_alias(0, 1) == dev_top && src.device_alias(0, 2) == dev_home,
            "SLEEP-unpinned complement must still preserve pinned top-up/home PCIe access");

    // Clear synthetic pointers before destructor runs close().
    Access::set_homes(src, {});
    Access::set_top(src, nullptr, 0, false);
}

#include "file_expert_source_shared_test.inc"

}  // namespace

int main() {
    try {
        test_home_regions();
        test_sliced_complement_device_alias_and_pcie_layer();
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
        test_shared_complement_heterogeneous();
        test_shared_canonical_adaptive_backing();
        test_shared_canonical_logical_parity();
        test_shared_packed_gate();
        test_shared_canonical_clears_victim_quota();
        test_shared_packed_fallback_sharing();
        test_shared_canonical_lend_only_attach();
        std::cout << "file_expert_source_test: PASS\n";
        return 0;
    } catch (const std::exception& error) {
        std::cerr << "file_expert_source_test: " << error.what() << '\n';
        return 1;
    }
}
