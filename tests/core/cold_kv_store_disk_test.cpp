// Cold KV extent, short-read and heterogeneous-layer tests, with the optional benchmark.
#include "cold_kv_store_test.hpp"

#include <algorithm>
#include <cstring>
#include <filesystem>
#include <iostream>
#include <limits>
#include <numeric>

#include "basalt/platform/clock.hpp"

#include <cmath>
#include <cstdio>
#include <random>

namespace cold_kv_test {

static bool external_truncate(const std::string& path, uint64_t new_size) {
    std::error_code ec;
    std::filesystem::resize_file(std::filesystem::path(std::u8string(path.begin(), path.end())), new_size, ec);
    return !ec;
}

void test_share_cow_and_extent_reclaim() {
    {
        ColdKvConfig c;
        c.policy = TierPolicy::RamFirst;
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
        for (uint64_t p = 0; p < 3; ++p) {
            fill_page(refs[p], 0, p, kPageTokens, kMainRow);
            REQUIRE_OK(s.append_page(1, 1, 0, p, refs[p].data(), err), err);
        }
        // Budget 2: appending p2 spilled LRU p0 to NVMe; p1 and p2 stay in RAM.
        REQUIRE(s.page_is_nvme(key_of(1, 1, 0, 0)));
        REQUIRE(s.page_is_ram(key_of(1, 1, 0, 1)));
        REQUIRE(s.page_is_ram(key_of(1, 1, 0, 2)));
        const uint64_t high_initial = s.nvme_file_bytes();
        REQUIRE(high_initial == padded);

        // Share one NVMe page and one RAM page from slot 1 to slot 2.
        const ColdKvStats before_share = s.stats();
        REQUIRE_OK(s.share_page(key_of(1, 1, 0, 0), 2, 2, err), err);
        REQUIRE_OK(s.share_page(key_of(1, 1, 0, 1), 2, 2, err), err);
        const ColdKvStats after_share = s.stats();
        REQUIRE(after_share.ram_bytes == before_share.ram_bytes);
        REQUIRE(after_share.nvme_bytes == before_share.nvme_bytes);
        REQUIRE(after_share.spill_count == before_share.spill_count);
        REQUIRE(after_share.nvme_page_writes == before_share.nvme_page_writes);
        REQUIRE(after_share.nvme_file_bytes == before_share.nvme_file_bytes);
        REQUIRE(after_share.page_entries == before_share.page_entries + 2);
        for (uint64_t p = 0; p < 2; ++p) {
            REQUIRE(s.ref_count(key_of(1, 1, 0, p)) == 2);
            REQUIRE(s.ref_count(key_of(2, 2, 0, p)) == 2);
            REQUIRE(s.valid_tokens(key_of(2, 2, 0, p)) == kPageTokens);
            REQUIRE(s.page_is_nvme(key_of(2, 2, 0, p)) == (p == 0));
            REQUIRE(s.page_is_ram(key_of(2, 2, 0, p)) == (p == 1));
        }
        // Re-sharing to the same alias target is a no-op; refcount does not grow.
        REQUIRE_OK(s.share_page(key_of(1, 1, 0, 0), 2, 2, err), err);
        REQUIRE(s.ref_count(key_of(1, 1, 0, 0)) == 2);
        verify_page(s, 1, 1, 0, 0, kPageTokens, kMainRow, refs[0], __FILE__ ":" "share-p0-parent");
        verify_page(s, 2, 2, 0, 0, kPageTokens, kMainRow, refs[0], __FILE__ ":" "share-p0-child");
        verify_page(s, 1, 1, 0, 1, kPageTokens, kMainRow, refs[1], __FILE__ ":" "share-p1-parent");
        verify_page(s, 2, 2, 0, 1, kPageTokens, kMainRow, refs[1], __FILE__ ":" "share-p1-child");

        // Per-alias trim on a shared page: child keeps 6 tokens of page 2 (up to
        // global position 69); parent keeps all 32 tokens. Backing data is shared.
        REQUIRE_OK(s.share_page(key_of(1, 1, 0, 2), 4, 4, err), err);
        REQUIRE(s.ref_count(key_of(1, 1, 0, 2)) == 2);
        REQUIRE_OK(s.trim_after(4, 4, 2 * kPageTokens + 5, err), err);
        REQUIRE(s.valid_tokens(key_of(4, 4, 0, 2)) == 6);
        REQUIRE(s.valid_tokens(key_of(1, 1, 0, 2)) == kPageTokens);
        const int32_t parent_ok[] = {2 * static_cast<int32_t>(kPageTokens) + 10};
        const int32_t child_bad[] = {2 * static_cast<int32_t>(kPageTokens) + 10};
        std::vector<uint8_t> exp_one(kMainRow);
        fill_row(exp_one.data(), 0, static_cast<uint64_t>(parent_ok[0]), kMainRow);
        AlignedBuffer one(kMainRow);
        REQUIRE_OK(s.gather_rows(1, 1, 0, parent_ok, 1, one.ptr, err), err);
        REQUIRE(std::memcmp(one.u8(), exp_one.data(), kMainRow) == 0);
        REQUIRE(!s.gather_rows(4, 4, 0, child_bad, 1, one.ptr, err));
        REQUIRE(!err.empty());
        PosVec child_six(6);
        std::iota(child_six.begin(), child_six.end(), 2 * kPageTokens);
        verify_positions(s, 4, 4, 0, child_six, kMainRow, __FILE__ ":" "shared-trim-child");
        REQUIRE_OK(s.evict_slot(4, 4, err), err);
        REQUIRE(!s.contains(key_of(4, 4, 0, 2)));
        REQUIRE(s.ref_count(key_of(1, 1, 0, 2)) == 1);
        verify_page(s, 1, 1, 0, 2, kPageTokens, kMainRow, refs[2], __FILE__ ":" "parent-after-child-trim-evict");

        // CoW child write on shared NVMe page 0.
        std::vector<uint8_t> c0;
        fill_custom(c0, kMainLogical, 0xc0ffee01);
        REQUIRE_OK(s.write_page(2, 2, 0, 0, c0.data(), err), err);
        REQUIRE(s.ref_count(key_of(1, 1, 0, 0)) == 1);
        REQUIRE(s.ref_count(key_of(2, 2, 0, 0)) == 1);
        REQUIRE(s.page_is_nvme(key_of(1, 1, 0, 0)));  // parent keeps the original NVMe extent
        verify_page(s, 1, 1, 0, 0, kPageTokens, kMainRow, refs[0], __FILE__ ":" "cow-nvme-parent");
        verify_page(s, 2, 2, 0, 0, kPageTokens, kMainRow, c0, __FILE__ ":" "cow-nvme-child");
        REQUIRE(!s.share_page(key_of(1, 1, 0, 0), 2, 2, err));
        REQUIRE(!err.empty());
        REQUIRE(s.ref_count(key_of(1, 1, 0, 0)) == 1);

        // CoW child write on shared RAM page 1.
        std::vector<uint8_t> c1;
        fill_custom(c1, kMainLogical, 0xc0ffee02);
        REQUIRE_OK(s.write_page(2, 2, 0, 1, c1.data(), err), err);
        REQUIRE(s.ref_count(key_of(1, 1, 0, 1)) == 1);
        REQUIRE(s.ref_count(key_of(2, 2, 0, 1)) == 1);
        verify_page(s, 1, 1, 0, 1, kPageTokens, kMainRow, refs[1], __FILE__ ":" "cow-ram-parent");
        verify_page(s, 2, 2, 0, 1, kPageTokens, kMainRow, c1, __FILE__ ":" "cow-ram-child");

        // CoW in the other direction: parent is the writer, a newly shared child
        // must keep the old bytes.
        REQUIRE_OK(s.share_page(key_of(1, 1, 0, 1), 3, 9, err), err);
        REQUIRE(s.ref_count(key_of(1, 1, 0, 1)) == 2);
        REQUIRE(s.ref_count(key_of(3, 9, 0, 1)) == 2);
        verify_page(s, 3, 9, 0, 1, kPageTokens, kMainRow, refs[1], __FILE__ ":" "parent-cow-child-old");
        std::vector<uint8_t> c2;
        fill_custom(c2, kMainLogical, 0xc0ffee03);
        REQUIRE_OK(s.write_page(1, 1, 0, 1, c2.data(), err), err);
        REQUIRE(s.ref_count(key_of(1, 1, 0, 1)) == 1);
        REQUIRE(s.ref_count(key_of(3, 9, 0, 1)) == 1);
        verify_page(s, 1, 1, 0, 1, kPageTokens, kMainRow, c2, __FILE__ ":" "parent-cow-parent-new");
        verify_page(s, 3, 9, 0, 1, kPageTokens, kMainRow, refs[1], __FILE__ ":" "parent-cow-child-stays-old");
        verify_page(s, 2, 2, 0, 1, kPageTokens, kMainRow, c1, __FILE__ ":" "parent-cow-child2-unaffected");
        verify_page(s, 1, 1, 0, 0, kPageTokens, kMainRow, refs[0], __FILE__ ":" "untouched-p0");
        verify_page(s, 1, 1, 0, 2, kPageTokens, kMainRow, refs[2], __FILE__ ":" "untouched-p2");

        const uint64_t high_before_evict = s.nvme_file_bytes();
        // Evict child slot 2 (three aliases); parent and child3 survive.
        REQUIRE_OK(s.evict_slot(2, 2, err), err);
        for (uint64_t p = 0; p < 3; ++p) REQUIRE(!s.contains(key_of(2, 2, 0, p)));
        REQUIRE(s.stats().page_entries == 4);  // parent p0,p1,p2 + slot3/gen9 p1
        verify_page(s, 1, 1, 0, 0, kPageTokens, kMainRow, refs[0], __FILE__ ":" "evict2-parent-p0");
        verify_page(s, 1, 1, 0, 1, kPageTokens, kMainRow, c2, __FILE__ ":" "evict2-parent-p1");
        verify_page(s, 1, 1, 0, 2, kPageTokens, kMainRow, refs[2], __FILE__ ":" "evict2-parent-p2");
        verify_page(s, 3, 9, 0, 1, kPageTokens, kMainRow, refs[1], __FILE__ ":" "evict2-child3-p1");

        REQUIRE_OK(s.evict_slot(1, 1, err), err);
        REQUIRE(s.stats().page_entries == 1);
        verify_page(s, 3, 9, 0, 1, kPageTokens, kMainRow, refs[1], __FILE__ ":" "evict1-child3-p1");
        REQUIRE_OK(s.evict_slot(3, 9, err), err);
        ColdKvStats empty = s.stats();
        REQUIRE(empty.page_entries == 0);
        REQUIRE(empty.ram_bytes == 0);
        REQUIRE(empty.nvme_bytes == 0);
        REQUIRE(empty.ram_records == 0);
        REQUIRE(empty.nvme_records == 0);
        REQUIRE(s.nvme_file_bytes() == high_before_evict);  // high-water file does not shrink

        // NVMe extents are returned to the size-class free list and reused:
        // appending three pages again must not grow the file at all.
        const uint64_t spills_before_reuse = s.stats().spill_count;
        for (uint64_t p = 0; p < 3; ++p) {
            REQUIRE_OK(s.append_page(9, 9, 0, p, refs[p].data(), err), err);
        }
        const ColdKvStats reused = s.stats();
        REQUIRE(reused.page_entries == 3);
        REQUIRE(reused.spill_count == spills_before_reuse + 1);
        REQUIRE(reused.nvme_records == 1);
        REQUIRE(reused.ram_records == 2);
        REQUIRE(reused.nvme_bytes == padded);
        REQUIRE(s.nvme_file_bytes() == high_before_evict);
        REQUIRE(s.page_is_nvme(key_of(9, 9, 0, 0)));
        verify_page(s, 9, 9, 0, 0, kPageTokens, kMainRow, refs[0], __FILE__ ":" "reuse-p0");
        verify_page(s, 9, 9, 0, 1, kPageTokens, kMainRow, refs[1], __FILE__ ":" "reuse-p1");
        verify_page(s, 9, 9, 0, 2, kPageTokens, kMainRow, refs[2], __FILE__ ":" "reuse-p2");
    }
    REQUIRE(!file_exists(g_test_path));
}

void test_mistral_heterogeneous_layout() {
    {
        ColdKvConfig c;
        c.policy = TierPolicy::Auto;
        c.ram_budget_bytes = 2ull * kMainLogical;
        c.nvme_path = g_test_path;
        c.delete_file_on_close = true;
        c.page_tokens = kPageTokens;
        c.layer_row_bytes = mistral_layers();
        ColdKvStore s(c);
        std::string err;
        REQUIRE_OK(s.init(err), err);
        const uint64_t main_padded = s.nvme_page_bytes(0);
        const uint64_t mtp_padded = s.nvme_page_bytes(8);
        REQUIRE(s.logical_page_bytes(8) == kMtpLogical);
        if (s.sector_size() == 4096) {
            REQUIRE(main_padded == 20480);
            REQUIRE(mtp_padded == 32768);
        }
        std::vector<std::vector<uint8_t>> r0(2), r8(2);
        for (uint64_t p = 0; p < 2; ++p) {
            fill_page(r0[p], 0, p, kPageTokens, kMainRow);
            fill_page(r8[p], 8, p, kPageTokens, kMtpRow);
        }
        REQUIRE_OK(s.append_page(1, 1, 0, 0, r0[0].data(), err), err);
        REQUIRE_OK(s.append_page(1, 1, 0, 1, r0[1].data(), err), err);
        // MTP page is 32,768 B; the 33,792 B budget forces both 16,896 B main pages
        // to spill, while the MTP page fits in RAM.
        REQUIRE_OK(s.append_page(1, 1, 8, 0, r8[0].data(), err), err);
        ColdKvStats st = s.stats();
        REQUIRE(st.ram_bytes == kMtpLogical);
        REQUIRE(st.nvme_bytes == 2 * main_padded);
        REQUIRE(st.spill_count == 2);
        REQUIRE(st.nvme_page_writes == 2);
        REQUIRE(st.ram_records == 1);
        REQUIRE(st.nvme_records == 2);
        REQUIRE(s.page_is_nvme(key_of(1, 1, 0, 0)));
        REQUIRE(s.page_is_nvme(key_of(1, 1, 0, 1)));
        REQUIRE(s.page_is_ram(key_of(1, 1, 8, 0)));

        verify_page(s, 1, 1, 8, 0, kPageTokens, kMtpRow, r8[0], __FILE__ ":" "mtp-ram");
        AlignedBuffer pagebuf(static_cast<std::size_t>(std::max(main_padded, mtp_padded)));
        REQUIRE_OK(s.read_page(1, 1, 8, 0, pagebuf.ptr, err), err);
        REQUIRE(std::memcmp(pagebuf.u8(), r8[0].data(), kMtpLogical) == 0);
        for (std::size_t i = kMtpLogical; i < mtp_padded; ++i) REQUIRE(pagebuf.u8()[i] == 0);

        verify_page(s, 1, 1, 0, 0, kPageTokens, kMainRow, r0[0], __FILE__ ":" "main-nvme");
        REQUIRE_OK(s.read_page(1, 1, 0, 0, pagebuf.ptr, err), err);
        REQUIRE(std::memcmp(pagebuf.u8(), r0[0].data(), kMainLogical) == 0);
        for (std::size_t i = kMainLogical; i < main_padded; ++i) REQUIRE(pagebuf.u8()[i] == 0);

        // Appending a second MTP page spills the first MTP page to NVMe (32 KiB extent).
        REQUIRE_OK(s.append_page(1, 1, 8, 1, r8[1].data(), err), err);
        st = s.stats();
        REQUIRE(st.ram_bytes == kMtpLogical);
        REQUIRE(st.nvme_bytes == 2 * main_padded + mtp_padded);
        REQUIRE(st.spill_count == 3);
        REQUIRE(s.page_is_nvme(key_of(1, 1, 8, 0)));
        REQUIRE(s.page_is_ram(key_of(1, 1, 8, 1)));
        verify_page(s, 1, 1, 8, 0, kPageTokens, kMtpRow, r8[0], __FILE__ ":" "mtp-spilled");
        verify_page(s, 1, 1, 8, 1, kPageTokens, kMtpRow, r8[1], __FILE__ ":" "mtp-new");
    }
    REQUIRE(!file_exists(g_test_path));
}

void test_errors_and_short_read() {
    // Argument / state errors must not corrupt data or latch the store.
    {
        ColdKvConfig c;
        c.policy = TierPolicy::RamFirst;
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
        for (uint64_t p = 0; p < 3; ++p) {
            fill_page(refs[p], 0, p, kPageTokens, kMainRow);
            REQUIRE_OK(s.append_page(1, 1, 0, p, refs[p].data(), err), err);
        }
        REQUIRE(s.page_is_nvme(key_of(1, 1, 0, 0)));  // p0 is NVMe, p1/p2 RAM
        const ColdKvStats base = s.stats();
        PosVec valid32(kPageTokens);
        std::iota(valid32.begin(), valid32.end(), 0);
        const std::size_t payload = static_cast<std::size_t>(kPageTokens) * kMainRow;

        // Build a guaranteed-unaligned pointer with enough backing storage.
        const uint32_t align = s.buffer_alignment();
        std::vector<uint8_t> raw_unaligned(payload + align + 16);
        uint8_t* unaligned = raw_unaligned.data();
        if (reinterpret_cast<uintptr_t>(unaligned) % align == 0) ++unaligned;
        REQUIRE(reinterpret_cast<uintptr_t>(unaligned) % align != 0);

        REQUIRE(!s.gather_rows(1, 1, 0, valid32.data(), 32, unaligned, err));
        REQUIRE(!err.empty());
        REQUIRE(!s.gather_rows(1, 1, 0, valid32.data(), 32, nullptr, err));
        REQUIRE(!err.empty());
        REQUIRE(!s.gather_rows(1, 1, 0, nullptr, 32, raw_unaligned.data(), err));
        REQUIRE(!err.empty());
        REQUIRE(!s.gather_rows(1, 1, 0, valid32.data(), -1, raw_unaligned.data(), err));
        REQUIRE(!err.empty());
        const int32_t neg[] = {-1};
        REQUIRE(!s.gather_rows(1, 1, 0, neg, 1, raw_unaligned.data(), err));
        REQUIRE(!err.empty());
        const int32_t missing_page[] = {50 * kPageTokens};
        REQUIRE(!s.gather_rows(1, 1, 0, missing_page, 1, raw_unaligned.data(), err));
        REQUIRE(!err.empty());
        REQUIRE(!s.read_page(1, 1, 0, 0, nullptr, err));
        REQUIRE(!err.empty());
        REQUIRE(!s.read_page(1, 1, 0, 0, unaligned, err));
        REQUIRE(!err.empty());
        REQUIRE(!s.read_page(1, 1, 0, 99, raw_unaligned.data(), err));
        REQUIRE(!err.empty());
        REQUIRE(!s.append_page(1, 1, 0, 0, refs[0].data(), err));
        REQUIRE(!err.empty());
        REQUIRE(!s.append_page(1, 1, 0, 77, nullptr, err));
        REQUIRE(!err.empty());
        REQUIRE(!s.write_page(1, 1, 0, 77, nullptr, err));
        REQUIRE(!err.empty());
        REQUIRE(!s.share_page(key_of(1, 1, 0, 999), 9, 9, err));
        REQUIRE(!err.empty());
        const ColdKvStats after_errors = s.stats();
        REQUIRE(after_errors.gather_rows_total == base.gather_rows_total);
        REQUIRE(after_errors.ram_hits == base.ram_hits);
        REQUIRE(after_errors.nvme_page_reads == base.nvme_page_reads);
        REQUIRE(after_errors.nvme_page_writes == base.nvme_page_writes);
        REQUIRE(after_errors.ram_bytes == base.ram_bytes);
        REQUIRE(after_errors.nvme_bytes == base.nvme_bytes);
        REQUIRE(after_errors.page_entries == base.page_entries);
        REQUIRE(s.last_fatal_error().empty());

        // Store still works after every rejected argument.
        verify_positions(s, 1, 1, 0, valid32, kMainRow, __FILE__ ":" "errors-still-usable");
        REQUIRE(s.stats().gather_rows_total == base.gather_rows_total + kPageTokens);
        AlignedBuffer pagebuf(padded);
        REQUIRE_OK(s.read_page(1, 1, 0, 0, pagebuf.ptr, err), err);
        REQUIRE(std::memcmp(pagebuf.u8(), refs[0].data(), kMainLogical) == 0);

        // Destination collision for share_page: existing key holding a different record.
        std::vector<uint8_t> custom;
        fill_custom(custom, kMainLogical, 0x9999);
        REQUIRE_OK(s.write_page(7, 7, 0, 0, custom.data(), err), err);
        REQUIRE(!s.share_page(key_of(1, 1, 0, 0), 7, 7, err));
        REQUIRE(!err.empty());
        verify_page(s, 7, 7, 0, 0, kPageTokens, kMainRow, custom, __FILE__ ":" "share-collision-keeps-dst");
        verify_page(s, 1, 1, 0, 0, kPageTokens, kMainRow, refs[0], __FILE__ ":" "share-collision-keeps-src");

        // Empty-slot evict/trim are harmless successes.
        REQUIRE_OK(s.evict_slot(12345, 54321, err), err);
        REQUIRE_OK(s.trim_after(12345, 54321, 0, err), err);
    }
    REQUIRE(!file_exists(g_test_path));

    // External truncation after spill -> physical short read must fail closed.
    {
        ColdKvConfig c;
        c.policy = TierPolicy::RamFirst;
        c.ram_budget_bytes = 1ull * kMainLogical;
        c.nvme_path = g_test_path;
        c.delete_file_on_close = true;
        c.page_tokens = kPageTokens;
        c.row_bytes = kMainRow;
        ColdKvStore s(c);
        std::string err;
        REQUIRE_OK(s.init(err), err);
        REQUIRE(s.bypasses_os_cache());
        const uint64_t padded = s.nvme_page_bytes(0);
        std::vector<uint8_t> p0, p1;
        fill_page(p0, 0, 0, kPageTokens, kMainRow);
        fill_page(p1, 0, 1, kPageTokens, kMainRow);
        REQUIRE_OK(s.append_page(1, 1, 0, 0, p0.data(), err), err);
        REQUIRE_OK(s.append_page(1, 1, 0, 1, p1.data(), err), err);
        REQUIRE(s.page_is_nvme(key_of(1, 1, 0, 0)));
        REQUIRE(s.page_is_ram(key_of(1, 1, 0, 1)));
        REQUIRE(s.nvme_file_bytes() == padded);
        REQUIRE(external_truncate(g_test_path, 0));

        AlignedBuffer dst(padded);
        std::memset(dst.ptr, 0x5a, padded);
        REQUIRE(!s.read_page(1, 1, 0, 0, dst.ptr, err));
        REQUIRE(!err.empty());
        REQUIRE(!s.last_fatal_error().empty());
        REQUIRE(s.stats().nvme_page_reads == 0);  // failed read is not counted as a hit
        for (std::size_t i = 0; i < padded; ++i) REQUIRE(dst.u8()[i] == 0x5a);  // buffer untouched on failure

        PosVec positions(kPageTokens);
        std::iota(positions.begin(), positions.end(), 0);
        AlignedBuffer gdst(kPageTokens * kMainRow);
        std::memset(gdst.ptr, 0xab, kPageTokens * kMainRow);
        REQUIRE(!s.gather_rows(1, 1, 0, positions.data(), static_cast<int>(positions.size()), gdst.ptr, err));
        REQUIRE(!err.empty());
        REQUIRE(s.stats().gather_rows_total == 0);
        REQUIRE(s.stats().ram_hits == 0);
        for (std::size_t i = 0; i < kPageTokens * kMainRow; ++i) REQUIRE(gdst.u8()[i] == 0xab);
        // Latched error also blocks RAM page reads, writes and more I/O.
        REQUIRE(!s.read_page(1, 1, 0, 1, dst.ptr, err));
        REQUIRE(!err.empty());
        REQUIRE(!s.append_page(1, 1, 0, 2, p0.data(), err));
        REQUIRE(!err.empty());
        // Cleanup/eviction still works after the error.
        REQUIRE_OK(s.evict_slot(1, 1, err), err);
        REQUIRE(s.stats().page_entries == 0);
        REQUIRE(s.stats().ram_bytes == 0);
        REQUIRE(s.stats().nvme_bytes == 0);
    }
    REQUIRE(!file_exists(g_test_path));
}

// ------------------------------------------------------------------------------------------------
// Microbenchmark
// ------------------------------------------------------------------------------------------------

struct TimingSummary {
    std::size_t n = 0;
    double p50_us = 0;
    double p99_us = 0;
    double mean_us = 0;
};

static TimingSummary summarize_ns(std::vector<uint64_t> samples_ns) {
    TimingSummary out;
    if (samples_ns.empty()) return out;
    std::sort(samples_ns.begin(), samples_ns.end());
    const std::size_t n = samples_ns.size();
    auto rank = [n](double p) {
        const double r = std::ceil(p * static_cast<double>(n));
        std::size_t idx = r <= 1.0 ? 0 : static_cast<std::size_t>(r) - 1;
        if (idx >= n) idx = n - 1;
        return idx;
    };
    out.n = n;
    out.p50_us = static_cast<double>(samples_ns[rank(0.50)]) / 1000.0;
    out.p99_us = static_cast<double>(samples_ns[rank(0.99)]) / 1000.0;
    long double sum = 0;
    for (uint64_t v : samples_ns) sum += static_cast<long double>(v);
    out.mean_us = static_cast<double>(sum / static_cast<long double>(n)) / 1000.0;
    return out;
}

struct BenchResult {
    std::string label;
    TimingSummary main_layers;
    TimingSummary mtp_layer;
    TimingSummary round_total;
    std::size_t rounds = 0;
    double avg_nvme_pages_per_query_layer = 0;
    double avg_ram_rows_per_query_layer = 0;
};

static std::vector<uint32_t> layers_u32() {
    std::vector<uint32_t> v(kLayers, kMainRow);
    v[8] = kMtpRow;
    return v;
}

static uint32_t rb_for_bench_layer(uint32_t layer) { return layer == 8 ? kMtpRow : kMainRow; }

static std::vector<PosVec> make_random_banks(uint64_t seed, std::size_t bank_count, int count, uint32_t total_tokens) {
    std::mt19937_64 rng(seed);
    std::vector<PosVec> banks;
    banks.reserve(bank_count);
    std::vector<uint8_t> used(total_tokens);
    for (std::size_t b = 0; b < bank_count; ++b) {
        std::fill(used.begin(), used.end(), uint8_t{0});
        PosVec pos;
        pos.reserve(static_cast<std::size_t>(count));
        while (static_cast<int>(pos.size()) < count) {
            const uint32_t p = static_cast<uint32_t>(rng() % total_tokens);
            if (!used[p]) {
                used[p] = 1;
                pos.push_back(static_cast<int32_t>(p));
            }
        }
        std::sort(pos.begin(), pos.end());
        banks.push_back(std::move(pos));
    }
    return banks;
}

static uint32_t distinct_pages_in(const PosVec& pos) {
    std::vector<uint32_t> pages;
    pages.reserve(pos.size());
    for (int32_t p : pos) pages.push_back(static_cast<uint32_t>(p) / kPageTokens);
    std::sort(pages.begin(), pages.end());
    pages.erase(std::unique(pages.begin(), pages.end()), pages.end());
    return static_cast<uint32_t>(pages.size());
}

static void bench_fill_store(ColdKvStore& s, bool interleaved) {
    const uint32_t rbs[kLayers] = {kMainRow, kMainRow, kMainRow, kMainRow, kMainRow, kMainRow, kMainRow, kMainRow, kMtpRow};
    std::string err;
    if (interleaved) {
        std::vector<std::vector<uint8_t>> buf(kLayers);
        for (uint32_t l = 0; l < kLayers; ++l) buf[l].resize(static_cast<std::size_t>(kPageTokens) * rbs[l]);
        for (uint32_t p = 0; p < kPagesPerLayer; ++p) {
            for (uint32_t l = 0; l < kLayers; ++l) {
                fill_page(buf[l], l, p, kPageTokens, rbs[l]);
                if (!s.append_page(1, 1, l, p, buf[l].data(), err)) {
                    throw TestFailure("bench fill append failed: " + err);
                }
            }
        }
    } else {
        std::vector<uint8_t> buf;
        for (uint32_t l = 0; l < kLayers; ++l) {
            buf.resize(static_cast<std::size_t>(kPageTokens) * rbs[l]);
            for (uint32_t p = 0; p < kPagesPerLayer; ++p) {
                fill_page(buf, l, p, kPageTokens, rbs[l]);
                if (!s.append_page(1, 1, l, p, buf.data(), err)) {
                    throw TestFailure("bench fill append failed: " + err);
                }
            }
        }
    }
}

static std::vector<PosVec> make_mixed_banks(ColdKvStore& s, int nvme_rows, int total_rows, std::size_t bank_count,
                                            uint64_t seed) {
    std::vector<std::vector<uint32_t>> nvme_pages(kLayers), ram_pages(kLayers);
    for (uint32_t l = 0; l < kLayers; ++l) {
        for (uint32_t p = 0; p < kPagesPerLayer; ++p) {
            if (s.page_is_nvme(key_of(1, 1, l, p))) {
                nvme_pages[l].push_back(p);
            } else {
                REQUIRE(s.page_is_ram(key_of(1, 1, l, p)));
                ram_pages[l].push_back(p);
            }
        }
        REQUIRE(!nvme_pages[l].empty());
        REQUIRE(!ram_pages[l].empty());
    }
    std::mt19937_64 rng(seed);
    std::vector<uint8_t> used(kPagesPerLayer * kPageTokens);
    std::vector<PosVec> banks;
    banks.reserve(bank_count * kLayers);
    for (std::size_t b = 0; b < bank_count; ++b) {
        for (uint32_t l = 0; l < kLayers; ++l) {
            std::fill(used.begin(), used.end(), uint8_t{0});
            PosVec pos;
            pos.reserve(static_cast<std::size_t>(total_rows));
            auto sample = [&](const std::vector<uint32_t>& pool, int need) {
                while (need > 0) {
                    const uint32_t pg = pool[static_cast<std::size_t>(rng() % pool.size())];
                    const uint32_t row = static_cast<uint32_t>(rng() % kPageTokens);
                    const uint32_t token = pg * kPageTokens + row;
                    if (!used[token]) {
                        used[token] = 1;
                        pos.push_back(static_cast<int32_t>(token));
                        --need;
                    }
                }
            };
            sample(nvme_pages[l], nvme_rows);
            sample(ram_pages[l], total_rows - nvme_rows);
            REQUIRE(static_cast<int>(pos.size()) == total_rows);
            std::sort(pos.begin(), pos.end());
            banks.push_back(std::move(pos));
        }
    }
    return banks;
}

static BenchResult run_scenario(ColdKvStore& s, const std::string& label, const std::vector<PosVec>& banks,
                                int warmup_rounds, int sample_rounds, bool all_ram_expected, bool all_nvme_expected) {
    constexpr int kRows = 2048;
    const std::size_t max_row_bytes = kMtpRow;
    AlignedBuffer dst(static_cast<std::size_t>(kRows) * max_row_bytes);
    bool have_verify = false;
    ColdKvStats delta_sum;

    // Verify exact bytes and coalescing/accounting for the first bank of every
    // layer before any timing. All benchmarks also fail hard on a bad byte.
    for (uint32_t l = 0; l < kLayers; ++l) {
        const uint32_t rb = rb_for_bench_layer(l);
        const PosVec& pos = banks[static_cast<std::size_t>((l) % banks.size())];
        if (static_cast<int>(pos.size()) != kRows) throw TestFailure("bench bank row count mismatch");
        std::string err;
        const ColdKvStats before = s.stats();
        if (!s.gather_rows(1, 1, l, pos.data(), kRows, dst.ptr, err)) {
            throw TestFailure("bench verification gather failed: " + err);
        }
        const ColdKvStats after = s.stats();
        std::vector<uint8_t> exp_row(rb);
        for (int i = 0; i < kRows; ++i) {
            fill_row(exp_row.data(), l, static_cast<uint64_t>(pos[static_cast<std::size_t>(i)]), rb);
            if (std::memcmp(dst.u8() + static_cast<std::size_t>(i) * rb, exp_row.data(), rb) != 0) {
                throw TestFailure("bench byte verification failed");
            }
        }
        const uint64_t d_ram = after.ram_hits - before.ram_hits;
        const uint64_t d_reads = after.nvme_page_reads - before.nvme_page_reads;
        const uint64_t d_bytes = after.nvme_bytes_read - before.nvme_bytes_read;
        const uint64_t d_gather = after.gather_rows_total - before.gather_rows_total;
        uint64_t exp_ram = 0;
        std::vector<uint32_t> spilled_pages;
        for (int32_t p : pos) {
            const PageKey k = key_of(1, 1, l, static_cast<uint64_t>(p) / kPageTokens);
            if (s.page_is_nvme(k)) spilled_pages.push_back(static_cast<uint32_t>(p) / kPageTokens);
            else ++exp_ram;
        }
        std::sort(spilled_pages.begin(), spilled_pages.end());
        spilled_pages.erase(std::unique(spilled_pages.begin(), spilled_pages.end()), spilled_pages.end());
        const uint64_t exp_reads = spilled_pages.size();
        const uint64_t exp_bytes = exp_reads * s.nvme_page_bytes(l);
        if (d_gather != static_cast<uint64_t>(kRows) || d_ram != exp_ram || d_reads != exp_reads ||
            d_bytes != exp_bytes) {
            throw TestFailure("bench accounting mismatch in " + label);
        }
        if (all_ram_expected && (exp_ram != kRows || exp_reads != 0)) throw TestFailure("expected all RAM rows");
        if (all_nvme_expected && (exp_ram != 0 || exp_reads != distinct_pages_in(pos))) {
            throw TestFailure("expected all NVMe rows/pages");
        }
        delta_sum.ram_hits += d_ram;
        delta_sum.nvme_page_reads += d_reads;
        delta_sum.nvme_bytes_read += d_bytes;
        delta_sum.gather_rows_total += d_gather;
        have_verify = true;
    }
    if (!have_verify) throw TestFailure("missing verification");

    // Warm up (untimed).
    for (int r = 0; r < warmup_rounds; ++r) {
        for (uint32_t l = 0; l < kLayers; ++l) {
            const PosVec& pos = banks[static_cast<std::size_t>((r * kLayers + l) % banks.size())];
            std::string err;
            if (!s.gather_rows(1, 1, l, pos.data(), kRows, dst.ptr, err)) {
                throw TestFailure("bench warmup failed: " + err);
            }
        }
    }

    std::vector<uint64_t> all_calls_ns;
    std::vector<uint64_t> main_calls_ns;
    std::vector<uint64_t> mtp_calls_ns;
    std::vector<uint64_t> round_ns;
    all_calls_ns.reserve(static_cast<std::size_t>(sample_rounds) * kLayers);
    main_calls_ns.reserve(static_cast<std::size_t>(sample_rounds) * 8);
    mtp_calls_ns.reserve(static_cast<std::size_t>(sample_rounds));
    round_ns.reserve(static_cast<std::size_t>(sample_rounds));

    for (int r = 0; r < sample_rounds; ++r) {
        uint64_t round_elapsed = 0;
        for (uint32_t l = 0; l < kLayers; ++l) {
            const PosVec& pos = banks[static_cast<std::size_t>((r * kLayers + l) % banks.size())];
            std::string err;
            const auto t0 = std::chrono::steady_clock::now();
            const bool ok = s.gather_rows(1, 1, l, pos.data(), kRows, dst.ptr, err);
            const auto t1 = std::chrono::steady_clock::now();
            if (!ok) throw TestFailure("bench timed gather failed: " + err);
            const uint64_t ns = static_cast<uint64_t>(std::chrono::duration_cast<std::chrono::nanoseconds>(t1 - t0).count());
            all_calls_ns.push_back(ns);
            if (l < 8) main_calls_ns.push_back(ns);
            else mtp_calls_ns.push_back(ns);
            round_elapsed += ns;
        }
        round_ns.push_back(round_elapsed);
    }

    BenchResult res;
    res.label = label;
    res.rounds = static_cast<std::size_t>(sample_rounds);
    res.main_layers = summarize_ns(main_calls_ns);
    res.mtp_layer = summarize_ns(mtp_calls_ns);
    res.round_total = summarize_ns(round_ns);
    const TimingSummary all_calls = summarize_ns(all_calls_ns);
    res.avg_nvme_pages_per_query_layer = static_cast<double>(delta_sum.nvme_page_reads) / kLayers;
    res.avg_ram_rows_per_query_layer = static_cast<double>(delta_sum.ram_hits) / kLayers;

    std::cout << "[bench] " << label << "\n";
    std::cout << "  verification: bytes exact; 9 calls sampled, " << kRows << " rows/layer/call; "
              << "NVMe page reads per query-layer (avg over 9)=" << res.avg_nvme_pages_per_query_layer
              << ", RAM rows per query-layer=" << res.avg_ram_rows_per_query_layer << "\n";
    std::cout << "  all-layer call  us: n=" << all_calls.n << " P50=" << all_calls.p50_us
              << " P99=" << all_calls.p99_us << " mean=" << all_calls.mean_us << "\n";
    std::cout << "  8 main layers   us: n=" << res.main_layers.n << " P50=" << res.main_layers.p50_us
              << " P99=" << res.main_layers.p99_us << " mean=" << res.main_layers.mean_us << "\n";
    std::cout << "  MTP layer       us: n=" << res.mtp_layer.n << " P50=" << res.mtp_layer.p50_us
              << " P99=" << res.mtp_layer.p99_us << " mean=" << res.mtp_layer.mean_us << "\n";
    std::cout << "  9-layer query   us: n=" << res.round_total.n << " P50=" << res.round_total.p50_us
              << " P99=" << res.round_total.p99_us << " mean=" << res.round_total.mean_us << "\n";
    return res;
}

static void print_bench_table(const std::vector<BenchResult>& results) {
    std::cout << "\n=== Real G: NVMe / DDR4 gather_rows latency summary (microseconds) ===\n";
    std::cout << "scenario | main-layer P50/P99 | MTP P50/P99 | 9-layer query total P50/P99 | rounds\n";
    for (const BenchResult& r : results) {
        std::cout << r.label << " | " << r.main_layers.p50_us << "/" << r.main_layers.p99_us << " | "
                  << r.mtp_layer.p50_us << "/" << r.mtp_layer.p99_us << " | " << r.round_total.p50_us << "/"
                  << r.round_total.p99_us << " | " << r.rounds << "\n";
    }
}

void run_benchmarks() {
    std::vector<BenchResult> results;
    const uint64_t total_expected = kTotalLogical;

    // 1) Pure RAM store (DDR4) with all 512K x 9 layers resident.
    {
        std::cout << "\n[bench] building RAM-resident 512K x 9-layer store (" << total_expected << " B logical)...\n";
        ColdKvConfig c;
        c.policy = TierPolicy::RamFirst;
        c.ram_budget_bytes = total_expected;
        c.nvme_path = "";
        c.page_tokens = kPageTokens;
        c.layer_row_bytes = layers_u32();
        ColdKvStore s(c);
        std::string err;
        REQUIRE_OK(s.init(err), err);
        bench_fill_store(s, false);
        ColdKvStats st = s.stats();
        REQUIRE(st.ram_bytes == total_expected);
        REQUIRE(st.nvme_bytes == 0);
        REQUIRE(st.spill_count == 0);
        REQUIRE(st.page_entries == static_cast<uint64_t>(kLayers) * kPagesPerLayer);
        std::cout << "[bench] RAM store ready: ram_bytes=" << st.ram_bytes << ", records=" << st.ram_records
                  << ", spills=" << st.spill_count << "\n";

        PosVec concentrated(2048);
        for (int i = 0; i < 2048; ++i) concentrated[i] = static_cast<int32_t>(8192 * kPageTokens + i);
        std::vector<PosVec> fixed;
        fixed.push_back(concentrated);
        std::vector<PosVec> random_banks = make_random_banks(0x1122334455667788ull, 32, 2048, 1u << 19);
        uint64_t distinct_sum = 0;
        for (const auto& b : random_banks) distinct_sum += distinct_pages_in(b);
        std::cout << "[bench] random banks=32; mean distinct pages per 2,048 positions="
                  << static_cast<double>(distinct_sum) / random_banks.size() << " (concentrated=64)\n";

        results.push_back(run_scenario(s, "RAM 100% / 64 concentrated pages", fixed, 30, 1000, true, false));
        results.push_back(run_scenario(s, "RAM 100% / random scattered 2,048 positions", random_banks, 20, 1000, true, false));
        const ColdKvStats end = s.stats();
        REQUIRE(end.ram_bytes == total_expected);
        REQUIRE(end.spill_count == 0);
        REQUIRE(end.nvme_page_reads == 0);
        REQUIRE(end.nvme_bytes == 0);
    }
    std::cout << "[bench] RAM store released; file_exists(test)=" << file_exists(g_test_path) << "\n";

    // 2) NvmeOnly store: all 512K x 9 layers written directly to the G: NVMe file.
    {
        std::cout << "\n[bench] building NvmeOnly 512K x 9-layer store on " << g_bench_path << "...\n";
        ColdKvConfig c;
        c.policy = TierPolicy::NvmeOnly;
        c.ram_budget_bytes = 0;
        c.nvme_path = g_bench_path;
        c.delete_file_on_close = true;
        c.page_tokens = kPageTokens;
        c.layer_row_bytes = layers_u32();
        ColdKvStore s(c);
        std::string err;
        REQUIRE_OK(s.init(err), err);
        REQUIRE(s.bypasses_os_cache());
        bench_fill_store(s, false);
        const ColdKvStats st = s.stats();
        const uint64_t expected_nvme = 8ull * kPagesPerLayer * s.nvme_page_bytes(0) +
                                       static_cast<uint64_t>(kPagesPerLayer) * s.nvme_page_bytes(8);
        REQUIRE(st.ram_bytes == 0);
        REQUIRE(st.nvme_bytes == expected_nvme);
        REQUIRE(st.nvme_page_writes == static_cast<uint64_t>(kLayers) * kPagesPerLayer);
        REQUIRE(st.spill_count == 0);
        REQUIRE(st.nvme_file_bytes == expected_nvme);
        REQUIRE(s.nvme_file_bytes() == expected_nvme);
        std::cout << "[bench] NVMe store ready: nvme_bytes=" << st.nvme_bytes << " ("
                  << static_cast<double>(st.nvme_bytes) / (1024.0 * 1024.0 * 1024.0) << " GiB), sector="
                  << s.sector_size() << ", bypasses_os_cache=true, page writes=" << st.nvme_page_writes << "\n";

        PosVec concentrated(2048);
        for (int i = 0; i < 2048; ++i) concentrated[i] = static_cast<int32_t>(8192 * kPageTokens + i);
        std::vector<PosVec> fixed;
        fixed.push_back(concentrated);
        std::vector<PosVec> random_banks = make_random_banks(0x8877665544332211ull, 32, 2048, 1u << 19);
        uint64_t distinct_sum = 0;
        for (const auto& b : random_banks) distinct_sum += distinct_pages_in(b);
        std::cout << "[bench] random banks=32; mean distinct pages per 2,048 positions="
                  << static_cast<double>(distinct_sum) / random_banks.size() << " (concentrated=64)\n";

        results.push_back(run_scenario(s, "NVMe 100% / 64 concentrated pages", fixed, 3, 100, false, true));
        results.push_back(run_scenario(s, "NVMe 100% / random scattered ~1,925 pages (extra)", random_banks, 1, 20, false, true));
        REQUIRE(s.stats().ram_bytes == 0);
        REQUIRE(s.nvme_file_bytes() == expected_nvme);
    }
    REQUIRE(!file_exists(g_bench_path));
    std::cout << "[bench] NVMe-only store released and bench_nvme.bin deleted\n";

    // 3) Hybrid DRAM+NVMe store: 5% of logical bytes target NVMe; 95% of
    // Top-2,048 rows are sampled from RAM pages and 5% (102 rows) from NVMe.
    {
        std::cout << "\n[bench] building 95% RAM + 5% NVMe hybrid 512K x 9-layer store...\n";
        ColdKvConfig c;
        c.policy = TierPolicy::RamFirst;
        c.nvme_path = g_bench_path;
        c.delete_file_on_close = true;
        c.page_tokens = kPageTokens;
        c.layer_row_bytes = layers_u32();
        const uint64_t target_spill = total_expected * 5 / 100;
        c.ram_budget_bytes = total_expected - target_spill;
        ColdKvStore s(c);
        std::string err;
        REQUIRE_OK(s.init(err), err);
        REQUIRE(s.bypasses_os_cache());
        bench_fill_store(s, true);  // interleave layers so LRU spills spread across all 9 layers
        const ColdKvStats st = s.stats();
        REQUIRE(st.ram_bytes <= c.ram_budget_bytes);
        REQUIRE(st.spill_count > 0);
        REQUIRE(st.nvme_bytes > 0);
        REQUIRE(st.page_entries == static_cast<uint64_t>(kLayers) * kPagesPerLayer);
        // Count pages per tier for reporting and validate distribution.
        uint64_t nvme_pages_total = 0;
        for (uint32_t l = 0; l < kLayers; ++l) {
            uint64_t n_l = 0;
            const uint64_t padded_l = s.nvme_page_bytes(l);
            for (uint32_t p = 0; p < kPagesPerLayer; ++p) {
                if (s.page_is_nvme(key_of(1, 1, l, p))) {
                    ++n_l;
                    REQUIRE(!s.page_is_ram(key_of(1, 1, l, p)));
                } else {
                    REQUIRE(s.page_is_ram(key_of(1, 1, l, p)));
                }
            }
            nvme_pages_total += n_l;
            std::cout << "[bench] hybrid layer " << l << ": NVMe pages=" << n_l << "/" << kPagesPerLayer
                      << " (" << (100.0 * static_cast<double>(n_l) / kPagesPerLayer) << "%), padded_extent="
                      << padded_l << " B\n";
        }
        std::cout << "[bench] hybrid ready: ram_bytes=" << st.ram_bytes << " (" << (100.0 * static_cast<double>(st.ram_bytes) / total_expected)
                  << "% logical), nvme_bytes=" << st.nvme_bytes << " padded, spills=" << st.spill_count
                  << ", NVMe pages total=" << nvme_pages_total << "/" << (kLayers * kPagesPerLayer) << "\n";

        constexpr int kNvmeRows = 102;  // 102 / 2048 = 4.98% ~= 5%
        constexpr int kRamRows = 2048 - kNvmeRows;
        std::vector<PosVec> mixed_banks = make_mixed_banks(s, kNvmeRows, 2048, 16, 0x13579bdf2468ace0ull);
        std::cout << "[bench] mixed banks=16 x 9 layers; each query-layer selects " << kRamRows << " RAM rows + "
                  << kNvmeRows << " NVMe rows (" << (100.0 * kNvmeRows / 2048.0) << "% NVMe rows)\n";
        results.push_back(run_scenario(s, "95% RAM + 5% NVMe / mixed rows (1946 RAM + 102 NVMe)", mixed_banks, 5, 100, false, false));
    }
    REQUIRE(!file_exists(g_bench_path));
    std::cout << "[bench] hybrid store released and bench_nvme.bin deleted\n";

    print_bench_table(results);
}

}  // namespace cold_kv_test
