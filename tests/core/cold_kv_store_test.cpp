// Cold KV store layout, tier policies and test runner.
#include "cold_kv_store_test.hpp"

#include "basalt/platform/file.hpp"

#include <algorithm>
#include <cstring>
#include <filesystem>
#include <iostream>
#include <limits>
#include <numeric>
#include <random>

namespace cold_kv_test {
namespace fs = std::filesystem;

std::string g_dir;
std::string g_test_path;
std::string g_bench_path;
uint64_t g_checks = 0;

static void init_paths() {
    const auto module = basalt::platform::module_path();
    if (module.empty()) throw std::runtime_error("cannot locate test executable");
    const auto dir = fs::path(std::u8string(module.begin(), module.end())).parent_path();
    const auto utf8 = [](const fs::path& path) {
        const auto str = path.u8string();
        return std::string(str.begin(), str.end());
    };
    g_dir = utf8(dir);
    g_test_path = utf8(dir / "test_nvme.bin");
    g_bench_path = utf8(dir / "bench_nvme.bin");
}

uint64_t align_up_u64(uint64_t v, uint64_t a) { return ((v + a - 1) / a) * a; }

uint64_t splitmix_once(uint64_t x) {
    x += 0x9e3779b97f4a7c15ull;
    x = (x ^ (x >> 30)) * 0xbf58476d1ce4e5b9ull;
    x = (x ^ (x >> 27)) * 0x94d049bb133111ebull;
    return x ^ (x >> 31);
}

// Deterministic row pattern: identical bytes are generated independently for
// expected-reference comparison, so correctness never compares a buffer with
// itself. token is the global token position inside the layer.
void fill_row(uint8_t* dst, uint32_t layer, uint64_t token, uint32_t row_bytes) {
    uint64_t s = 0xd1b54a32d192ed03ull ^ (static_cast<uint64_t>(layer) * 0x9e3779b97f4a7c15ull) ^
                 (token * 0x94d049bb133111ebull);
    s = splitmix_once(s);
    if (s == 0) s = 0x9e3779b97f4a7c15ull;
    std::size_t i = 0;
    while (i < row_bytes) {
        s ^= s >> 12;
        s ^= s << 25;
        s ^= s >> 27;
        const uint64_t z = s * 2685821657736338717ull;
        const std::size_t n = std::min<std::size_t>(8, static_cast<std::size_t>(row_bytes) - i);
        std::memcpy(dst + i, &z, n);
        i += n;
    }
}

void fill_page(std::vector<uint8_t>& out, uint32_t layer, uint64_t page_idx, uint32_t page_tokens,
                      uint32_t row_bytes) {
    out.resize(static_cast<std::size_t>(page_tokens) * row_bytes);
    for (uint32_t r = 0; r < page_tokens; ++r) {
        fill_row(out.data() + static_cast<std::size_t>(r) * row_bytes, layer, page_idx * page_tokens + r, row_bytes);
    }
}

void fill_custom(std::vector<uint8_t>& out, std::size_t bytes, uint64_t seed) {
    out.resize(bytes);
    uint64_t s = splitmix_once(seed ^ 0xa5a5a5a5deadbeefull);
    if (s == 0) s = 0x9e3779b97f4a7c15ull;
    std::size_t i = 0;
    while (i < bytes) {
        s ^= s >> 12;
        s ^= s << 25;
        s ^= s >> 27;
        const uint64_t z = s * 2685821657736338717ull;
        const std::size_t n = std::min<std::size_t>(8, bytes - i);
        std::memcpy(out.data() + i, &z, n);
        i += n;
    }
}

std::vector<uint32_t> mistral_layers() {
    std::vector<uint32_t> v(kLayers, kMainRow);
    v[8] = kMtpRow;
    return v;
}

bool file_exists(const std::string& path) { return fs::exists(fs::path(std::u8string(path.begin(), path.end()))); }

PageKey key_of(uint64_t slot, uint64_t gen, uint32_t layer, uint64_t page_idx) {
    return PageKey{slot, gen, layer, page_idx};
}

void verify_page(ColdKvStore& store, uint64_t slot, uint64_t gen, uint32_t layer, uint64_t page_idx,
                        uint32_t page_tokens, uint32_t row_bytes, const std::vector<uint8_t>& expected,
                        const char* line_tag) {
    const std::size_t bytes = static_cast<std::size_t>(page_tokens) * row_bytes;
    if (expected.size() != bytes) throw TestFailure(std::string(line_tag) + ": expected page size mismatch");
    PosVec positions(static_cast<std::size_t>(page_tokens));
    for (uint32_t i = 0; i < page_tokens; ++i) positions[i] = static_cast<int32_t>(page_idx * page_tokens + i);
    AlignedBuffer dst(positions.size() * row_bytes);
    std::string err;
    ++g_checks;
    if (!store.gather_rows(slot, gen, layer, positions.data(), static_cast<int>(positions.size()), dst.ptr, err)) {
        throw TestFailure(std::string(line_tag) + ": gather_rows err=[" + err + "]");
    }
    if (std::memcmp(dst.u8(), expected.data(), bytes) != 0) {
        throw TestFailure(std::string(line_tag) + ": gather byte mismatch");
    }
}

void verify_positions(ColdKvStore& store, uint64_t slot, uint64_t gen, uint32_t layer,
                             const PosVec& positions, uint32_t row_bytes,const char* line_tag) {
    std::vector<uint8_t> expected(positions.size() * static_cast<std::size_t>(row_bytes));
    for (std::size_t i = 0; i < positions.size(); ++i) {
        fill_row(expected.data() + i * row_bytes, layer, static_cast<uint64_t>(positions[i]), row_bytes);
    }
    AlignedBuffer dst(expected.size());
    std::string err;
    ++g_checks;
    if (!store.gather_rows(slot, gen, layer, positions.data(), static_cast<int>(positions.size()), dst.ptr, err)) {
        throw TestFailure(std::string(line_tag) + ": gather_rows err=[" + err + "]");
    }
    if (std::memcmp(dst.u8(), expected.data(), expected.size()) != 0) {
        throw TestFailure(std::string(line_tag) + ": gather byte mismatch");
    }
}

// ------------------------------------------------------------------------------------------------

// Correctness tests
// ------------------------------------------------------------------------------------------------

static void test_init_and_layout() {
    // Invalid configurations must fail init cleanly with a message.
    {
        ColdKvConfig c;
        c.policy = TierPolicy::NvmeOnly;
        c.nvme_path = g_test_path;
        c.page_tokens = 0;
        ColdKvStore s(c);
        std::string err;
        REQUIRE(!s.init(err));
        REQUIRE(!err.empty());
    }
    {
        ColdKvConfig c;
        c.policy = TierPolicy::RamFirst;
        c.ram_budget_bytes = 10 * kMainLogical;
        c.row_bytes = 0;
        ColdKvStore s(c);
        std::string err;
        REQUIRE(!s.init(err));
        REQUIRE(!err.empty());
    }
    {
        ColdKvConfig c;
        c.policy = TierPolicy::NvmeOnly;
        c.nvme_path = "";
        ColdKvStore s(c);
        std::string err;
        REQUIRE(!s.init(err));
        REQUIRE(!err.empty());
    }
    {
        ColdKvConfig c;
        c.policy = TierPolicy::Auto;
        c.ram_budget_bytes = 0;
        c.nvme_path = "";
        ColdKvStore s(c);
        std::string err;
        REQUIRE(!s.init(err));
        REQUIRE(!err.empty());
    }
    {
        ColdKvConfig c;
        c.policy = TierPolicy::RamFirst;
        c.ram_budget_bytes = 0;
        c.nvme_path = "";
        ColdKvStore s(c);
        std::string err;
        REQUIRE(!s.init(err));
        REQUIRE(!err.empty());
    }
    {
        ColdKvConfig c;
        c.policy = TierPolicy::NvmeOnly;
        c.nvme_path = g_test_path;
        c.layer_row_bytes = {528, 0, 528};
        ColdKvStore s(c);
        std::string err;
        REQUIRE(!s.init(err));
        REQUIRE(!err.empty());
    }

    // Uniform main-layer layout: 32 * 528 = 16,896 B -> 4 KiB-aligned 20,480 B.
    {
        ColdKvConfig c;
        c.policy = TierPolicy::NvmeOnly;
        c.nvme_path = g_test_path;
        c.delete_file_on_close = true;
        c.page_tokens = kPageTokens;
        c.row_bytes = kMainRow;
        ColdKvStore s(c);
        std::string err;
        REQUIRE_OK(s.init(err), err);
        REQUIRE(s.initialized());
        REQUIRE(s.bypasses_os_cache());
        REQUIRE(s.page_tokens() == kPageTokens);
        REQUIRE(s.sector_size() >= 4096);
        REQUIRE(s.buffer_alignment() >= 4096);
        if (s.sector_size() == 4096) REQUIRE(s.buffer_alignment() == 4096);
        uint32_t rb = 0;
        REQUIRE(s.layer_row_bytes_for(0, rb));
        REQUIRE(rb == kMainRow);
        REQUIRE(s.logical_page_bytes(0) == kMainLogical);
        REQUIRE(s.nvme_page_bytes(0) == align_up_u64(kMainLogical, s.sector_size()));
        if (s.sector_size() == 4096) REQUIRE(s.nvme_page_bytes(0) == 20480);
        std::cout << "[layout] queried sector=" << s.sector_size() << " B, buffer alignment="
                  << s.buffer_alignment() << " B, main: logical=" << s.logical_page_bytes(0)
                  << " B, NVMe padded=" << s.nvme_page_bytes(0) << " B\n";
    }
    REQUIRE(!file_exists(g_test_path));

    // Mistral5 SDSA heterogeneous 8 main + 1 MTP layers.
    {
        ColdKvConfig c;
        c.policy = TierPolicy::NvmeOnly;
        c.nvme_path = g_test_path;
        c.delete_file_on_close = true;
        c.page_tokens = kPageTokens;
        c.layer_row_bytes = mistral_layers();
        ColdKvStore s(c);
        std::string err;
        REQUIRE_OK(s.init(err), err);
        REQUIRE(s.logical_page_bytes(0) == kMainLogical);
        REQUIRE(s.logical_page_bytes(7) == kMainLogical);
        REQUIRE(s.logical_page_bytes(8) == kMtpLogical);
        REQUIRE(s.nvme_page_bytes(0) == align_up_u64(kMainLogical, s.sector_size()));
        REQUIRE(s.nvme_page_bytes(8) == align_up_u64(kMtpLogical, s.sector_size()));
        if (s.sector_size() == 4096) {
            REQUIRE(s.nvme_page_bytes(0) == 20480);
            REQUIRE(s.nvme_page_bytes(8) == 32768);
        }
        uint32_t rb9 = 0;
        REQUIRE(!s.layer_row_bytes_for(9, rb9));
        REQUIRE(s.logical_page_bytes(9) == 0);
        std::vector<uint8_t> dummy(static_cast<std::size_t>(kMainLogical), 0x11);
        REQUIRE(!s.append_page(1, 1, 9, 0, dummy.data(), err));
        REQUIRE(!err.empty());
        std::cout << "[layout] Mistral5 9 layers: main logical=" << s.logical_page_bytes(0)
                  << " B / NVMe=" << s.nvme_page_bytes(0) << " B; MTP logical=" << s.logical_page_bytes(8)
                  << " B / NVMe=" << s.nvme_page_bytes(8) << " B\n";
    }
    REQUIRE(!file_exists(g_test_path));

    // Generic layout parameterization: 14 tokens/page, 96 B/row.
    {
        ColdKvConfig c;
        c.policy = TierPolicy::NvmeOnly;
        c.nvme_path = g_test_path;
        c.delete_file_on_close = true;
        c.page_tokens = 14;
        c.row_bytes = 96;
        ColdKvStore s(c);
        std::string err;
        REQUIRE_OK(s.init(err), err);
        REQUIRE(s.page_tokens() == 14);
        REQUIRE(s.logical_page_bytes(3) == 14ull * 96);
        REQUIRE(s.nvme_page_bytes(3) == align_up_u64(14ull * 96, s.sector_size()));
        std::vector<uint8_t> page;
        fill_page(page, 3, 9, 14, 96);
        REQUIRE_OK(s.append_page(1, 1, 3, 9, page.data(), err), err);
        verify_page(s, 1, 1, 3, 9, 14, 96, page, __FILE__ ":" "generic");
        AlignedBuffer pagebuf(static_cast<std::size_t>(s.nvme_page_bytes(3)));
        REQUIRE_OK(s.read_page(1, 1, 3, 9, pagebuf.ptr, err), err);
        REQUIRE(std::memcmp(pagebuf.u8(), page.data(), page.size()) == 0);
        for (std::size_t i = page.size(); i < s.nvme_page_bytes(3); ++i) REQUIRE(pagebuf.u8()[i] == 0);
    }
    REQUIRE(!file_exists(g_test_path));
}

static void test_ram_append_and_gather() {
    ColdKvConfig c;
    c.policy = TierPolicy::RamFirst;
    c.ram_budget_bytes = 16ull * kMainLogical;
    c.nvme_path = "";
    c.page_tokens = kPageTokens;
    c.row_bytes = kMainRow;
    ColdKvStore s(c);
    std::string err;
    REQUIRE_OK(s.init(err), err);
    REQUIRE(s.initialized());
    REQUIRE(!s.bypasses_os_cache());  // RAM-only store has no NVMe cache bypass claim
    REQUIRE(s.sector_size() == 4096);
    REQUIRE(s.logical_page_bytes(0) == kMainLogical);
    REQUIRE(s.nvme_page_bytes(0) == 20480);

    const std::vector<uint64_t> pages = {0, 1, 2, 5, 6, 7, 100, 101, 102, 1000, 1001, 1002};
    std::vector<std::vector<uint8_t>> refs(pages.size());
    for (std::size_t i = 0; i < pages.size(); ++i) {
        fill_page(refs[i], 0, pages[i], kPageTokens, kMainRow);
        REQUIRE_OK(s.append_page(1, 1, 0, pages[i], refs[i].data(), err), err);
        const PageKey k = key_of(1, 1, 0, pages[i]);
        REQUIRE(s.contains(k));
        REQUIRE(s.valid_tokens(k) == kPageTokens);
        REQUIRE(s.ref_count(k) == 1);
        REQUIRE(s.page_is_ram(k));
        REQUIRE(!s.page_is_nvme(k));
    }
    ColdKvStats st = s.stats();
    REQUIRE(st.ram_bytes == pages.size() * kMainLogical);
    REQUIRE(st.nvme_bytes == 0);
    REQUIRE(st.spill_count == 0);
    REQUIRE(st.page_entries == pages.size());
    REQUIRE(st.ram_records == pages.size());
    REQUIRE(st.nvme_records == 0);
    REQUIRE(st.nvme_page_writes == 0);
    REQUIRE(st.nvme_file_bytes == 0);

    // append_page must never overwrite an existing archived page.
    std::vector<uint8_t> replacement;
    fill_custom(replacement, kMainLogical, 0x12345678);
    REQUIRE(!s.append_page(1, 1, 0, 100, replacement.data(), err));
    REQUIRE(!err.empty());
    verify_page(s, 1, 1, 0, 100, kPageTokens, kMainRow, refs[6], __FILE__ ":" "append-dup");

    // Whole-page read on RAM: logical bytes + zero sector padding.
    AlignedBuffer pagebuf(20480);
    const ColdKvStats before_read = s.stats();
    REQUIRE_OK(s.read_page(1, 1, 0, 100, pagebuf.ptr, err), err);
    REQUIRE(std::memcmp(pagebuf.u8(), refs[6].data(), kMainLogical) == 0);
    for (std::size_t i = kMainLogical; i < 20480; ++i) REQUIRE(pagebuf.u8()[i] == 0);
    ColdKvStats after_read = s.stats();
    REQUIRE(after_read.ram_hits - before_read.ram_hits == kPageTokens);
    REQUIRE(after_read.nvme_page_reads == before_read.nvme_page_reads);

    // Cross-page gather, unsorted/duplicated positions, byte-for-byte reference.
    PosVec positions;
    positions.reserve(pages.size() * kPageTokens + 20);
    for (uint64_t p : pages) {
        for (uint32_t r = 0; r < kPageTokens; ++r) positions.push_back(static_cast<int32_t>(p * kPageTokens + r));
    }
    for (uint32_t r = 0; r < 20; ++r) positions.push_back(static_cast<int32_t>(6 * kPageTokens + r));
    std::mt19937_64 rng(0x51a7c0deull);
    std::shuffle(positions.begin(), positions.end(), rng);
    std::vector<uint8_t> expected(positions.size() * kMainRow);
    for (std::size_t i = 0; i < positions.size(); ++i) {
        fill_row(expected.data() + i * kMainRow, 0, static_cast<uint64_t>(positions[i]), kMainRow);
    }
    AlignedBuffer dst(positions.size() * kMainRow);
    const ColdKvStats before_g = s.stats();
    REQUIRE_OK(s.gather_rows(1, 1, 0, positions.data(), static_cast<int>(positions.size()), dst.ptr, err), err);
    REQUIRE(std::memcmp(dst.u8(), expected.data(), expected.size()) == 0);
    ColdKvStats after_g = s.stats();
    REQUIRE(after_g.gather_rows_total - before_g.gather_rows_total == positions.size());
    REQUIRE(after_g.ram_hits - before_g.ram_hits == positions.size());
    REQUIRE(after_g.nvme_page_reads == before_g.nvme_page_reads);
    REQUIRE(after_g.nvme_bytes_read == before_g.nvme_bytes_read);

    // Zero rows is a successful no-op.
    const ColdKvStats before_zero = s.stats();
    REQUIRE_OK(s.gather_rows(1, 1, 0, nullptr, 0, nullptr, err), err);
    REQUIRE(s.stats().gather_rows_total == before_zero.gather_rows_total);

    // Same page_idx in a different slot/gen is a distinct key.
    std::vector<uint8_t> other;
    fill_custom(other, kMainLogical, 0xfeedbeef);
    REQUIRE_OK(s.append_page(2, 2, 0, 0, other.data(), err), err);
    verify_page(s, 1, 1, 0, 0, kPageTokens, kMainRow, refs[0], __FILE__ ":" "slot1-isolated");
    verify_page(s, 2, 2, 0, 0, kPageTokens, kMainRow, other, __FILE__ ":" "slot2-own");
}

static void test_auto_spill_lru_coalesce() {
    {
        ColdKvConfig c;
        c.policy = TierPolicy::Auto;
        c.ram_budget_bytes = 5ull * kMainLogical;
        c.nvme_path = g_test_path;
        c.delete_file_on_close = true;
        c.page_tokens = kPageTokens;
        c.row_bytes = kMainRow;
        ColdKvStore s(c);
        std::string err;
        REQUIRE_OK(s.init(err), err);
        REQUIRE(s.bypasses_os_cache());
        const uint64_t padded = s.nvme_page_bytes(0);
        if (s.sector_size() == 4096) REQUIRE(padded == 20480);

        constexpr uint64_t kPages = 64;
        std::vector<std::vector<uint8_t>> refs(kPages);
        for (uint64_t p = 0; p < kPages; ++p) {
            fill_page(refs[p], 0, p, kPageTokens, kMainRow);
            REQUIRE_OK(s.append_page(1, 1, 0, p, refs[p].data(), err), err);
        }
        ColdKvStats st = s.stats();
        REQUIRE(st.ram_bytes == 5 * kMainLogical);
        REQUIRE(st.nvme_bytes == (kPages - 5) * padded);
        REQUIRE(st.spill_count == kPages - 5);
        REQUIRE(st.nvme_page_writes == kPages - 5);
        REQUIRE(st.ram_records == 5);
        REQUIRE(st.nvme_records == kPages - 5);
        REQUIRE(st.nvme_file_bytes == (kPages - 5) * padded);
        REQUIRE(st.nvme_page_reads == 0);
        for (uint64_t p = 0; p < kPages; ++p) {
            const PageKey k = key_of(1, 1, 0, p);
            if (p < kPages - 5) {
                REQUIRE(s.page_is_nvme(k));
                REQUIRE(!s.page_is_ram(k));
            } else {
                REQUIRE(s.page_is_ram(k));
                REQUIRE(!s.page_is_nvme(k));
            }
            REQUIRE(s.ref_count(k) == 1);
            REQUIRE(s.valid_tokens(k) == kPageTokens);
        }

        // Every token of all 64 pages, shuffled: 160 RAM rows + 1,888 NVMe rows
        // coalesced into exactly 59 distinct aligned page reads.
        PosVec positions(kPages * kPageTokens);
        std::iota(positions.begin(), positions.end(), 0);
        std::mt19937_64 rng(0x64c0a1e5ull);
        std::shuffle(positions.begin(), positions.end(), rng);
        std::vector<uint8_t> expected(positions.size() * kMainRow);
        for (std::size_t i = 0; i < positions.size(); ++i) {
            fill_row(expected.data() + i * kMainRow, 0, static_cast<uint64_t>(positions[i]), kMainRow);
        }
        AlignedBuffer dst(positions.size() * kMainRow);
        const ColdKvStats before_g = s.stats();
        REQUIRE_OK(s.gather_rows(1, 1, 0, positions.data(), static_cast<int>(positions.size()), dst.ptr, err), err);
        REQUIRE(std::memcmp(dst.u8(), expected.data(), expected.size()) == 0);
        ColdKvStats after_g = s.stats();
        REQUIRE(after_g.gather_rows_total - before_g.gather_rows_total == positions.size());
        REQUIRE(after_g.ram_hits - before_g.ram_hits == 5ull * kPageTokens);
        REQUIRE(after_g.nvme_page_reads - before_g.nvme_page_reads == kPages - 5);
        REQUIRE(after_g.nvme_bytes_read - before_g.nvme_bytes_read == (kPages - 5) * padded);
        REQUIRE(after_g.nvme_page_writes == before_g.nvme_page_writes);
        REQUIRE(after_g.spill_count == before_g.spill_count);

        // Whole-page reads: NVMe page 0 and RAM page 63.
        AlignedBuffer pagebuf(padded);
        const ColdKvStats before_r0 = s.stats();
        REQUIRE_OK(s.read_page(1, 1, 0, 0, pagebuf.ptr, err), err);
        REQUIRE(std::memcmp(pagebuf.u8(), refs[0].data(), kMainLogical) == 0);
        for (std::size_t i = kMainLogical; i < padded; ++i) REQUIRE(pagebuf.u8()[i] == 0);
        ColdKvStats after_r0 = s.stats();
        REQUIRE(after_r0.nvme_page_reads - before_r0.nvme_page_reads == 1);
        REQUIRE(after_r0.nvme_bytes_read - before_r0.nvme_bytes_read == padded);
        REQUIRE(after_r0.ram_hits == before_r0.ram_hits);

        const ColdKvStats before_r63 = s.stats();
        REQUIRE_OK(s.read_page(1, 1, 0, 63, pagebuf.ptr, err), err);
        REQUIRE(std::memcmp(pagebuf.u8(), refs[63].data(), kMainLogical) == 0);
        for (std::size_t i = kMainLogical; i < padded; ++i) REQUIRE(pagebuf.u8()[i] == 0);
        ColdKvStats after_r63 = s.stats();
        REQUIRE(after_r63.ram_hits - before_r63.ram_hits == kPageTokens);
        REQUIRE(after_r63.nvme_page_reads == before_r63.nvme_page_reads);
    }
    REQUIRE(!file_exists(g_test_path));

    // Explicit LRU touch order: reading page 0 must protect it when page 2 is appended.
    {
        ColdKvConfig c;
        c.policy = TierPolicy::Auto;
        c.ram_budget_bytes = 2ull * kMainLogical;
        c.nvme_path = g_test_path;
        c.delete_file_on_close = true;
        c.page_tokens = kPageTokens;
        c.row_bytes = kMainRow;
        ColdKvStore s(c);
        std::string err;
        REQUIRE_OK(s.init(err), err);
        const uint64_t padded = s.nvme_page_bytes(0);
        std::vector<std::vector<uint8_t>> refs(3);
        for (uint64_t p = 0; p < 3; ++p) fill_page(refs[p], 0, p, kPageTokens, kMainRow);
        REQUIRE_OK(s.append_page(1, 1, 0, 0, refs[0].data(), err), err);
        REQUIRE_OK(s.append_page(1, 1, 0, 1, refs[1].data(), err), err);
        AlignedBuffer pagebuf(padded);
        REQUIRE_OK(s.read_page(1, 1, 0, 0, pagebuf.ptr, err), err);  // touch page 0
        REQUIRE_OK(s.append_page(1, 1, 0, 2, refs[2].data(), err), err);
        const ColdKvStats st = s.stats();
        REQUIRE(st.spill_count == 1);
        REQUIRE(s.page_is_ram(key_of(1, 1, 0, 0)));
        REQUIRE(s.page_is_nvme(key_of(1, 1, 0, 1)));
        REQUIRE(s.page_is_ram(key_of(1, 1, 0, 2)));
        REQUIRE(st.ram_bytes == 2 * kMainLogical);
        REQUIRE(st.nvme_bytes == padded);
        verify_page(s, 1, 1, 0, 0, kPageTokens, kMainRow, refs[0], __FILE__ ":" "lru-p0");
        verify_page(s, 1, 1, 0, 1, kPageTokens, kMainRow, refs[1], __FILE__ ":" "lru-p1");
        verify_page(s, 1, 1, 0, 2, kPageTokens, kMainRow, refs[2], __FILE__ ":" "lru-p2");
    }
    REQUIRE(!file_exists(g_test_path));
}

static void test_policy_variants() {
    // NvmeOnly ignores the RAM budget and writes/reads every page directly.
    {
        ColdKvConfig c;
        c.policy = TierPolicy::NvmeOnly;
        c.ram_budget_bytes = 100ull * kMainLogical;
        c.nvme_path = g_test_path;
        c.delete_file_on_close = true;
        c.page_tokens = kPageTokens;
        c.row_bytes = kMainRow;
        ColdKvStore s(c);
        std::string err;
        REQUIRE_OK(s.init(err), err);
        REQUIRE(s.bypasses_os_cache());
        const uint64_t padded = s.nvme_page_bytes(0);
        std::vector<std::vector<uint8_t>> refs(4);
        for (uint64_t p = 0; p < 4; ++p) {
            fill_page(refs[p], 0, p, kPageTokens, kMainRow);
            REQUIRE_OK(s.append_page(1, 1, 0, p, refs[p].data(), err), err);
        }
        ColdKvStats st = s.stats();
        REQUIRE(st.ram_bytes == 0);
        REQUIRE(st.nvme_bytes == 4 * padded);
        REQUIRE(st.spill_count == 0);
        REQUIRE(st.ram_records == 0);
        REQUIRE(st.nvme_records == 4);
        REQUIRE(st.nvme_page_writes == 4);
        REQUIRE(st.nvme_file_bytes == 4 * padded);
        PosVec positions(4 * kPageTokens);
        std::iota(positions.begin(), positions.end(), 0);
        std::reverse(positions.begin(), positions.end());
        const ColdKvStats before = s.stats();
        verify_positions(s, 1, 1, 0, positions, kMainRow, __FILE__ ":" "nvmeonly");
        const ColdKvStats after = s.stats();
        REQUIRE(after.nvme_page_reads - before.nvme_page_reads == 4);
        REQUIRE(after.ram_hits == before.ram_hits);
        REQUIRE(after.nvme_bytes_read - before.nvme_bytes_read == 4 * padded);
        AlignedBuffer pagebuf(padded);
        REQUIRE_OK(s.read_page(1, 1, 0, 2, pagebuf.ptr, err), err);
        REQUIRE(std::memcmp(pagebuf.u8(), refs[2].data(), kMainLogical) == 0);
        for (std::size_t i = kMainLogical; i < padded; ++i) REQUIRE(pagebuf.u8()[i] == 0);
        st = s.stats();
        REQUIRE(st.ram_bytes == 0);
        REQUIRE(st.spill_count == 0);
    }
    REQUIRE(!file_exists(g_test_path));

    // Auto with zero RAM budget selects direct NVMe.
    {
        ColdKvConfig c;
        c.policy = TierPolicy::Auto;
        c.ram_budget_bytes = 0;
        c.nvme_path = g_test_path;
        c.delete_file_on_close = true;
        c.page_tokens = kPageTokens;
        c.row_bytes = kMainRow;
        ColdKvStore s(c);
        std::string err;
        REQUIRE_OK(s.init(err), err);
        const uint64_t padded = s.nvme_page_bytes(0);
        std::vector<std::vector<uint8_t>> refs(2);
        for (uint64_t p = 0; p < 2; ++p) {
            fill_page(refs[p], 0, p, kPageTokens, kMainRow);
            REQUIRE_OK(s.append_page(1, 1, 0, p, refs[p].data(), err), err);
        }
        const ColdKvStats st = s.stats();
        REQUIRE(st.ram_bytes == 0);
        REQUIRE(st.nvme_bytes == 2 * padded);
        REQUIRE(st.spill_count == 0);
        verify_page(s, 1, 1, 0, 0, kPageTokens, kMainRow, refs[0], __FILE__ ":" "auto0-p0");
        verify_page(s, 1, 1, 0, 1, kPageTokens, kMainRow, refs[1], __FILE__ ":" "auto0-p1");
    }
    REQUIRE(!file_exists(g_test_path));

    // Auto with positive budget uses RAM-first and LRU spill.
    {
        ColdKvConfig c;
        c.policy = TierPolicy::Auto;
        c.ram_budget_bytes = 3ull * kMainLogical;
        c.nvme_path = g_test_path;
        c.delete_file_on_close = true;
        c.page_tokens = kPageTokens;
        c.row_bytes = kMainRow;
        ColdKvStore s(c);
        std::string err;
        REQUIRE_OK(s.init(err), err);
        const uint64_t padded = s.nvme_page_bytes(0);
        std::vector<std::vector<uint8_t>> refs(6);
        for (uint64_t p = 0; p < 6; ++p) {
            fill_page(refs[p], 0, p, kPageTokens, kMainRow);
            REQUIRE_OK(s.append_page(1, 1, 0, p, refs[p].data(), err), err);
        }
        const ColdKvStats st = s.stats();
        REQUIRE(st.ram_bytes == 3 * kMainLogical);
        REQUIRE(st.nvme_bytes == 3 * padded);
        REQUIRE(st.spill_count == 3);
        REQUIRE(st.ram_records == 3);
        REQUIRE(st.nvme_records == 3);
        for (uint64_t p = 0; p < 6; ++p) {
            if (p < 3) REQUIRE(s.page_is_nvme(key_of(1, 1, 0, p)));
            else REQUIRE(s.page_is_ram(key_of(1, 1, 0, p)));
            verify_page(s, 1, 1, 0, p, kPageTokens, kMainRow, refs[p], __FILE__ ":" "auto-spill");
        }
    }
    REQUIRE(!file_exists(g_test_path));

    // RamFirst without NVMe: pure RAM, overflow is rejected without touching data.
    {
        ColdKvConfig c;
        c.policy = TierPolicy::RamFirst;
        c.ram_budget_bytes = 2ull * kMainLogical;
        c.nvme_path = "";
        c.page_tokens = kPageTokens;
        c.row_bytes = kMainRow;
        ColdKvStore s(c);
        std::string err;
        REQUIRE_OK(s.init(err), err);
        REQUIRE(!s.bypasses_os_cache());
        std::vector<uint8_t> p0, p1, p2;
        fill_page(p0, 0, 0, kPageTokens, kMainRow);
        fill_page(p1, 0, 1, kPageTokens, kMainRow);
        fill_page(p2, 0, 2, kPageTokens, kMainRow);
        REQUIRE_OK(s.append_page(1, 1, 0, 0, p0.data(), err), err);
        REQUIRE_OK(s.append_page(1, 1, 0, 1, p1.data(), err), err);
        const ColdKvStats before = s.stats();
        REQUIRE(!s.append_page(1, 1, 0, 2, p2.data(), err));
        REQUIRE(!err.empty());
        const ColdKvStats after = s.stats();
        REQUIRE(after.ram_bytes == before.ram_bytes);
        REQUIRE(after.page_entries == before.page_entries);
        REQUIRE(after.spill_count == 0);
        REQUIRE(!s.contains(key_of(1, 1, 0, 2)));
        verify_page(s, 1, 1, 0, 0, kPageTokens, kMainRow, p0, __FILE__ ":" "ram-only-p0");
        verify_page(s, 1, 1, 0, 1, kPageTokens, kMainRow, p1, __FILE__ ":" "ram-only-p1");
    }

    // Page larger than RAM budget but NVMe available: direct placement, no
    // pointless flushing of existing RAM pages.
    {
        ColdKvConfig c;
        c.policy = TierPolicy::RamFirst;
        c.ram_budget_bytes = kMainLogical / 2;
        c.nvme_path = g_test_path;
        c.delete_file_on_close = true;
        c.page_tokens = kPageTokens;
        c.row_bytes = kMainRow;
        ColdKvStore s(c);
        std::string err;
        REQUIRE_OK(s.init(err), err);
        const uint64_t padded = s.nvme_page_bytes(0);
        std::vector<uint8_t> p0;
        fill_page(p0, 0, 0, kPageTokens, kMainRow);
        REQUIRE_OK(s.append_page(1, 1, 0, 0, p0.data(), err), err);
        const ColdKvStats st = s.stats();
        REQUIRE(st.ram_bytes == 0);
        REQUIRE(st.nvme_bytes == padded);
        REQUIRE(st.spill_count == 0);
        REQUIRE(st.nvme_page_writes == 1);
        REQUIRE(s.page_is_nvme(key_of(1, 1, 0, 0)));
        verify_page(s, 1, 1, 0, 0, kPageTokens, kMainRow, p0, __FILE__ ":" "oversize-budget");
    }
    REQUIRE(!file_exists(g_test_path));
}

static void test_trim_after() {
    ColdKvConfig c;
    c.policy = TierPolicy::Auto;
    c.ram_budget_bytes = 3ull * kMainLogical;
    c.nvme_path = g_test_path;
    c.delete_file_on_close = true;
    c.page_tokens = kPageTokens;
    c.row_bytes = kMainRow;
    ColdKvStore s(c);
    std::string err;
    REQUIRE_OK(s.init(err), err);
    const uint64_t padded = s.nvme_page_bytes(0);
    std::vector<std::vector<uint8_t>> refs(6);
    for (uint64_t p = 0; p < 6; ++p) {
        fill_page(refs[p], 0, p, kPageTokens, kMainRow);
        REQUIRE_OK(s.append_page(1, 1, 0, p, refs[p].data(), err), err);
    }
    // After 6 pages with a 3-page budget: pages 0..2 on NVMe, pages 3..5 in RAM.
    REQUIRE(s.page_is_nvme(key_of(1, 1, 0, 2)));
    REQUIRE(s.page_is_ram(key_of(1, 1, 0, 3)));

    const int64_t max_pos = 3 * kPageTokens + 10;  // 106 inclusive -> page 3 keeps 11 rows
    REQUIRE_OK(s.trim_after(1, 1, max_pos, err), err);
    REQUIRE(s.contains(key_of(1, 1, 0, 0)));
    REQUIRE(s.contains(key_of(1, 1, 0, 1)));
    REQUIRE(s.contains(key_of(1, 1, 0, 2)));
    REQUIRE(s.contains(key_of(1, 1, 0, 3)));
    REQUIRE(!s.contains(key_of(1, 1, 0, 4)));
    REQUIRE(!s.contains(key_of(1, 1, 0, 5)));
    for (uint64_t p = 0; p < 3; ++p) REQUIRE(s.valid_tokens(key_of(1, 1, 0, p)) == kPageTokens);
    REQUIRE(s.valid_tokens(key_of(1, 1, 0, 3)) == 11);
    ColdKvStats st = s.stats();
    REQUIRE(st.page_entries == 4);
    REQUIRE(st.ram_records == 1);
    REQUIRE(st.nvme_records == 3);
    REQUIRE(st.ram_bytes == kMainLogical);
    REQUIRE(st.nvme_bytes == 3 * padded);

    // All retained positions (shuffled) gather exactly.
    PosVec valid(static_cast<std::size_t>(max_pos + 1));
    std::iota(valid.begin(), valid.end(), 0);
    std::mt19937_64 rng(0x7a1a7e5ull);
    std::shuffle(valid.begin(), valid.end(), rng);
    std::vector<uint8_t> expected(valid.size() * kMainRow);
    for (std::size_t i = 0; i < valid.size(); ++i) {
        fill_row(expected.data() + i * kMainRow, 0, static_cast<uint64_t>(valid[i]), kMainRow);
    }
    AlignedBuffer dst(valid.size() * kMainRow);
    const ColdKvStats before_g = s.stats();
    REQUIRE_OK(s.gather_rows(1, 1, 0, valid.data(), static_cast<int>(valid.size()), dst.ptr, err), err);
    REQUIRE(std::memcmp(dst.u8(), expected.data(), expected.size()) == 0);
    const ColdKvStats after_g = s.stats();
    REQUIRE(after_g.gather_rows_total - before_g.gather_rows_total == valid.size());
    REQUIRE(after_g.ram_hits - before_g.ram_hits == 11);
    REQUIRE(after_g.nvme_page_reads - before_g.nvme_page_reads == 3);
    REQUIRE(after_g.nvme_bytes_read - before_g.nvme_bytes_read == 3 * padded);

    // Position beyond the partial-page valid range must fail without writing dst.
    AlignedBuffer tiny(3 * kMainRow);
    std::memset(tiny.ptr, 0xab, 3 * kMainRow);
    const int32_t bad_positions[] = {0, static_cast<int32_t>(max_pos), static_cast<int32_t>(max_pos + 1)};
    const ColdKvStats before_bad = s.stats();
    REQUIRE(!s.gather_rows(1, 1, 0, bad_positions, 3, tiny.ptr, err));
    REQUIRE(!err.empty());
    for (std::size_t i = 0; i < 3 * kMainRow; ++i) REQUIRE(tiny.u8()[i] == 0xab);
    REQUIRE(s.stats().gather_rows_total == before_bad.gather_rows_total);
    REQUIRE(s.stats().ram_hits == before_bad.ram_hits);
    REQUIRE(s.last_fatal_error().empty());

    // Removed page, negative position and missing page all fail cleanly.
    const int32_t removed_pos[] = {5 * kPageTokens};
    REQUIRE(!s.gather_rows(1, 1, 0, removed_pos, 1, tiny.ptr, err));
    REQUIRE(!err.empty());
    const int32_t neg_pos[] = {-1};
    REQUIRE(!s.gather_rows(1, 1, 0, neg_pos, 1, tiny.ptr, err));
    REQUIRE(!err.empty());
    const int32_t missing_pos[] = {100 * kPageTokens};
    REQUIRE(!s.gather_rows(1, 1, 0, missing_pos, 1, tiny.ptr, err));
    REQUIRE(!err.empty());

    // read_page still returns the full stored physical page layout.
    AlignedBuffer pagebuf(padded);
    REQUIRE_OK(s.read_page(1, 1, 0, 3, pagebuf.ptr, err), err);
    REQUIRE(std::memcmp(pagebuf.u8(), refs[3].data(), kMainLogical) == 0);
    for (std::size_t i = kMainLogical; i < padded; ++i) REQUIRE(pagebuf.u8()[i] == 0);

    // Idempotent re-trim, then negative max_pos removes every page of the slot/gen.
    REQUIRE_OK(s.trim_after(1, 1, max_pos, err), err);
    REQUIRE(s.valid_tokens(key_of(1, 1, 0, 3)) == 11);
    const uint64_t file_before_clear = s.nvme_file_bytes();
    REQUIRE_OK(s.trim_after(1, 1, -1, err), err);
    for (uint64_t p = 0; p < 6; ++p) REQUIRE(!s.contains(key_of(1, 1, 0, p)));
    st = s.stats();
    REQUIRE(st.page_entries == 0);
    REQUIRE(st.ram_records == 0);
    REQUIRE(st.nvme_records == 0);
    REQUIRE(st.ram_bytes == 0);
    REQUIRE(st.nvme_bytes == 0);
    REQUIRE(s.nvme_file_bytes() == file_before_clear);
    REQUIRE(!s.gather_rows(1, 1, 0, bad_positions, 1, tiny.ptr, err));
    REQUIRE(!err.empty());
}

struct TestCase {
    const char* name;
    void (*fn)();
};

}  // namespace cold_kv_test

int main(int argc, char** argv) {
    using namespace cold_kv_test;
    std::ios::sync_with_stdio(false);
    bool run_tests = true;
    bool run_bench = true;
    for (int i = 1; i < argc; ++i) {
        const std::string a = argv[i];
        if (a == "--no-bench") run_bench = false;
        else if (a == "--bench-only") run_tests = false;
        else if (a == "--help") {
            std::cout << "usage: cold_kv_store_test [--no-bench] [--bench-only]\n";
            return 0;
        }
    }
    try {
        init_paths();
    } catch (const std::exception& e) {
        std::cerr << "FATAL init_paths: " << e.what() << "\n";
        return 2;
    }
    std::cout << "[test] staging dir: " << g_dir << "\n";
    std::cout << "[test] temp correctness file: " << g_test_path << "\n";
    std::cout << "[test] temp benchmark file:  " << g_bench_path << "\n";

    int failures = 0;
    if (run_tests) {
        const TestCase tests[] = {
            {"init_and_layout", test_init_and_layout},
            {"ram_append_and_gather", test_ram_append_and_gather},
            {"auto_spill_lru_coalesce", test_auto_spill_lru_coalesce},
            {"policy_variants", test_policy_variants},
            {"trim_after", test_trim_after},
            {"share_cow_and_extent_reclaim", test_share_cow_and_extent_reclaim},
            {"mistral_heterogeneous_layout", test_mistral_heterogeneous_layout},
            {"errors_and_short_read", test_errors_and_short_read},
        };
        for (const TestCase& t : tests) {
            const uint64_t before = g_checks;
            try {
                t.fn();
                std::cout << "[PASS] " << t.name << " (" << (g_checks - before) << " checks)\n";
            } catch (const TestFailure& e) {
                ++failures;
                std::cout << "[FAIL] " << t.name << ": " << e.what() << "\n";
            } catch (const std::exception& e) {
                ++failures;
                std::cout << "[FAIL] " << t.name << ": unexpected exception: " << e.what() << "\n";
            }
        }
        if (file_exists(g_test_path)) {
            ++failures;
            std::cout << "[FAIL] cleanup: " << g_test_path << " still exists after tests\n";
            std::error_code ec;
            fs::remove(fs::path(std::u8string(g_test_path.begin(), g_test_path.end())), ec);
        } else {
            std::cout << "[cleanup] test_nvme.bin is absent after correctness suite\n";
        }
        std::cout << "[tests] checks=" << g_checks << " failed_tests=" << failures << "\n";
    }

    if (run_bench) {
        if (failures != 0) {
            std::cout << "[bench] skipped because correctness tests failed\n";
        } else {
            try {
                run_benchmarks();
            } catch (const std::exception& e) {
                ++failures;
                std::cout << "[FAIL] benchmark: " << e.what() << "\n";
            }
            if (file_exists(g_bench_path)) {
                ++failures;
                std::cout << "[FAIL] cleanup: " << g_bench_path << " still exists\n";
                std::error_code ec;
                fs::remove(fs::path(std::u8string(g_bench_path.begin(), g_bench_path.end())), ec);
            } else {
                std::cout << "[cleanup] bench_nvme.bin is absent after benchmark\n";
            }
        }
    }

    std::cout << (failures == 0 ? "[RESULT] ALL PASS\n" : "[RESULT] FAILURES\n");
    return failures == 0 ? 0 : 1;
}
