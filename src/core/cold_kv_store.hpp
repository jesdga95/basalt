// Inspired by HorizonKV (HKV) v0.5.4 by Ash Hart (MIT License).
// cold_kv_store.hpp — RAM-first / direct-I/O NVMe cold K/V page store for Basalt.
// Inspired by HorizonKV (Ash Hart, MIT), v0.5.4: bounded host/device KV tiers,
// ARC-style paging and prefix sharing. This file is an independent CPU-only
// implementation built for Mistral5 SDSA's exact 32-token page layout.
//
// MIT License
// Copyright (c) 2026 Basalt contributors (cold_kv_store staging implementation)
//
// Permission is hereby granted, free of charge, to any person obtaining a copy
// of this software and associated documentation files (the "Software"), to deal
// in the Software without restriction, including without limitation the rights
// to use, copy, modify, merge, publish, distribute, sublicense, and/or sell
// copies of the Software, and to permit persons to whom the Software is
// furnished to do so, subject to the following conditions:
//
// The above copyright notice and this permission notice shall be included in all
// copies or substantial portions of the Software.
//
// THE SOFTWARE IS PROVIDED "AS IS", WITHOUT WARRANTY OF ANY KIND, EXPRESS OR
// IMPLIED, INCLUDING BUT NOT LIMITED TO THE WARRANTIES OF MERCHANTABILITY,
// FITNESS FOR A PARTICULAR PURPOSE AND NONINFRINGEMENT. IN NO EVENT SHALL THE
// AUTHORS OR COPYRIGHT HOLDERS BE LIABLE FOR ANY CLAIM, DAMAGES OR OTHER
// LIABILITY, WHETHER IN AN ACTION OF CONTRACT, TORT OR OTHERWISE, ARISING FROM,
// OUT OF OR IN CONNECTION WITH THE SOFTWARE OR THE USE OR OTHER DEALINGS IN THE
// SOFTWARE.
#pragma once

#include <cstddef>
#include <cstdint>
#include <memory>
#include <span>
#include <string>
#include <vector>

namespace basalt::hkv {

// Storage policy.
//   RamFirst : keep sealed pages in RAM while they fit in ram_budget_bytes; spill
//              the least-recently-used RAM page to NVMe when adding a new page
//              would exceed the budget. A spilled page stays on NVMe (no
//              read-promotion) so scan traffic cannot thrash the RAM tier.
//              If nvme_path is empty this is pure RAM and overflow is rejected.
//   NvmeOnly : write every new page directly to NVMe; ram_bytes stays 0. The
//              RAM budget is ignored (a bounded aligned staging buffer is still
//              used). Requires nvme_path.
//   Auto     : choose at init: ram_budget_bytes == 0 => NvmeOnly; otherwise
//              RamFirst (pure RAM if nvme_path is empty, RAM+LRU spill if set).
enum class TierPolicy { RamFirst, NvmeOnly, Auto };

struct ColdKvConfig {
    TierPolicy policy = TierPolicy::Auto;
    uint64_t ram_budget_bytes = 0;
    // UTF-8 path of the temporary NVMe backing file. It is created/truncated on
    // init. If empty, no NVMe tier is opened (unless policy == NvmeOnly, which
    // then fails init).
    std::string nvme_path;
    // Delete nvme_path in the destructor (the file is owned by the store).
    bool delete_file_on_close = true;
    uint32_t page_tokens = 32;
    // Used for every layer when layer_row_bytes is empty. For Mistral5 SDSA
    // set layer_row_bytes = {528, 528, 528, 528, 528, 528, 528, 528, 1024}.
    uint32_t row_bytes = 528;
    // Optional per-layer row bytes, indexed by layer_id. When non-empty,
    // layer_id must be < size() and row_bytes above is ignored for layout.
    std::vector<uint32_t> layer_row_bytes;
};

// Live counters snapshot. All values are cumulative except the byte/count
// gauges (ram_bytes, nvme_bytes, nvme_file_bytes, page_entries, ram_records,
// nvme_records).
struct ColdKvStats {
    // Live bytes of KV payload currently resident in host RAM. RAM pages keep
    // only the logical bytes (e.g. 32 * 528 = 16,896 B, not the 20,480 B NVMe
    // sector padding); ram_budget_bytes is enforced against this value.
    uint64_t ram_bytes = 0;
    // Live sector-padded bytes currently allocated to NVMe extents (e.g.
    // 20,480 B per main-layer page, 32,768 B per MTP-layer page).
    uint64_t nvme_bytes = 0;
    // Token rows delivered from RAM: every gather_rows row served by a RAM
    // page, plus page_tokens for every read_page satisfied by a RAM page.
    uint64_t ram_hits = 0;
    // Physical page reads issued to the NVMe direct-I/O file. gather_rows
    // coalesces all rows of the same spilled page into one read, so this is
    // page-granularity, not row-granularity.
    uint64_t nvme_page_reads = 0;
    // Successful page writes issued to the NVMe direct-I/O file (LRU spills,
    // direct NvmeOnly/Auto writes and CoW replacements).
    uint64_t nvme_page_writes = 0;
    // Successful token-row requests served by gather_rows.
    uint64_t gather_rows_total = 0;
    // Successful RAM -> NVMe evictions caused by RAM budget pressure. Direct
    // NvmeOnly writes and CoW placements are not spills.
    uint64_t spill_count = 0;
    // Convenience byte counters (sector-padded NVMe transfer bytes).
    uint64_t nvme_bytes_read = 0;
    uint64_t nvme_bytes_written = 0;
    // Addressable (slot, gen, layer, page) aliases and unique backing records.
    uint64_t page_entries = 0;
    uint64_t ram_records = 0;
    uint64_t nvme_records = 0;
    // High-water file size of the temporary NVMe file; extents are recycled
    // inside it, so this does not shrink when records are evicted.
    uint64_t nvme_file_bytes = 0;
};

struct PageKey {
    uint64_t slot_id = 0;
    uint64_t gen_id = 0;
    uint32_t layer_id = 0;
    uint64_t page_idx = 0;

    bool operator==(const PageKey& o) const noexcept {
        return slot_id == o.slot_id && gen_id == o.gen_id && layer_id == o.layer_id && page_idx == o.page_idx;
    }
};

struct PageKeyHash {
    std::size_t operator()(const PageKey& k) const noexcept;
};

const char* tier_policy_name(TierPolicy policy) noexcept;

// Allocate/free page-aligned direct-I/O buffers. Returns nullptr for bytes == 0 or
// allocation failure. Buffers passed to read_page/gather_rows must be aligned
// to ColdKvStore::buffer_alignment() (a multiple of the device sector size and
// at least 4096 B). These helpers always satisfy that requirement.
[[nodiscard]] void* cold_kv_alloc_aligned(std::size_t bytes) noexcept;
void cold_kv_free_aligned(void* p) noexcept;

// Thread-safe (all methods serialize on one internal mutex), CPU-only store.
// All public methods taking `std::string& err` clear err on success and set a
// descriptive message on failure. A failed argument check never modifies the
// store. A failed NVMe read latches a fatal error; all later reads/writes fail
// closed until the store is destroyed, so a missing/short page is never skipped.
class ColdKvStore {
public:
    explicit ColdKvStore(ColdKvConfig config);
    ~ColdKvStore();
    ColdKvStore(const ColdKvStore&) = delete;
    ColdKvStore& operator=(const ColdKvStore&) = delete;
    ColdKvStore(ColdKvStore&&) = delete;
    ColdKvStore& operator=(ColdKvStore&&) = delete;

    // Validate layout, query the volume's physical/logical sector size (takes
    // max(4096, both)), create/open nvme_path with FILE_FLAG_NO_BUFFERING |
    // FILE_FLAG_OVERLAPPED (Windows) or O_DIRECT (Linux), and allocate the
    // bounded aligned staging buffer. No buffered fallback is attempted.
    bool init(std::string& err);
    bool initialized() const noexcept;

    // True only when an NVMe file is open and no OS file cache is used:
    // Windows FILE_FLAG_NO_BUFFERING, Linux O_DIRECT. False for a RAM-only store.
    bool bypasses_os_cache() const noexcept;
    uint32_t sector_size() const noexcept;
    uint32_t buffer_alignment() const noexcept;
    uint32_t page_tokens() const noexcept;
    // UTF-8 path of the backing file (empty for a RAM-only store).
    std::string nvme_path() const;

    // Layout queries. Return false / 0 for a layer that is not configured.
    bool layer_row_bytes_for(uint32_t layer_id, uint32_t& out_row_bytes) const noexcept;
    uint64_t logical_page_bytes(uint32_t layer_id) const noexcept;  // page_tokens * row_bytes
    uint64_t nvme_page_bytes(uint32_t layer_id) const noexcept;     // logical rounded up to sector_size

    // Append a full sealed page (rows = page_tokens * row_bytes bytes, any
    // source alignment). Fails if the exact PageKey already exists, so an
    // append can never silently overwrite an archived page. First-fit placement:
    // RAM if it fits (spilling LRU pages as needed), otherwise direct NVMe.
    bool append_page(uint64_t slot_id, uint64_t gen_id, uint32_t layer_id, uint64_t page_idx,
                     const void* rows, std::string& err);

    // Create or replace a full page. Replacing a page that is shared by any
    // other alias is copy-on-write: the other aliases keep the old record,
    // including its RAM/NVMe location, while this key gets an independent
    // record. `rows` is read before the new record is committed.
    bool write_page(uint64_t slot_id, uint64_t gen_id, uint32_t layer_id, uint64_t page_idx,
                    const void* rows, std::string& err);

    struct Write { PageKey key; const void* rows; };
    struct Read { PageKey key; void* aligned_rows; };
    bool write_pages(std::span<const Write> pages, std::string& err);
    bool read_pages(std::span<const Read> pages, std::string& err);

    // Share a sealed (complete) page from src with another slot/gen. The source
    // layer_id and page_idx are kept; dst_slot_id/dst_gen_id select the new
    // alias. Refcount is per backing record (# aliases). Sharing never copies
    // data or bytes; it preserves the source alias's valid_tokens. Sharing to
    // the exact same record is a no-op success; a destination key that holds a
    // different record is an error (use write_page for replacement).
    bool share_page(const PageKey& src, uint64_t dst_slot_id, uint64_t dst_gen_id, std::string& err);

    // Gather selected token rows into dst_aligned_buf, in the SAME order as
    // `positions` (positions need not be sorted; duplicates are allowed).
    // Every position is validated before any output is written. RAM rows are
    // copied directly from the RAM page; all requests for one NVMe-spilled page
    // are sorted together and that page is read exactly once into the bounded
    // aligned staging buffer, then the selected rows are copied out. dst must
    // be aligned to buffer_alignment() and hold count * row_bytes bytes.
    // count == 0 is a successful no-op (positions/dst may be null). Negative
    // count, negative positions, missing pages and rows >= valid_tokens fail.
    bool gather_rows(uint64_t slot_id, uint64_t gen_id, uint32_t layer_id, const int32_t* positions,
                     int count, void* dst_aligned_buf, std::string& err);

    // Whole-page read for a GPU page-cache miss. dst_aligned_buf must be
    // aligned to buffer_alignment() and have nvme_page_bytes(layer) capacity:
    // the first logical_page_bytes(layer) are the exact row data and the
    // remaining sector padding bytes are zero. On an NVMe hit the aligned page
    // is read straight into dst (zero extra staging copy).
    bool read_page(uint64_t slot_id, uint64_t gen_id, uint32_t layer_id, uint64_t page_idx,
                   void* dst_aligned_buf, std::string& err);

    // Keep token positions <= max_pos (inclusive) for this slot/gen:
    //   * pages starting after max_pos are removed (refcount decremented and
    //     RAM/NVMe storage released when the last alias goes away);
    //   * a page straddling max_pos gets valid_tokens = max_pos - page_start + 1
    //     for this alias only. The backing data is shared, so trimming one
    //     shared alias never changes another alias's valid_tokens.
    // max_pos < 0 removes every page of the slot/gen. Whole trimmed aliases
    // never resurrect; pages whose valid_tokens were reduced still reject
    // positions >= valid_tokens in gather_rows.
    bool trim_after(uint64_t slot_id, uint64_t gen_id, int64_t max_pos, std::string& err);

    // Remove every page alias of (slot_id, gen_id), releasing RAM and returning
    // NVMe extents to the free list when the last reference is dropped. Records
    // still shared by another slot remain untouched and readable there. This
    // is allowed even after a fatal read error (it performs no I/O). Succeeds
    // with zero pages removed.
    bool evict_slot(uint64_t slot_id, uint64_t gen_id, std::string& err);

    ColdKvStats stats() const;
    bool contains(const PageKey& key) const;
    uint32_t valid_tokens(const PageKey& key) const;  // 0 if absent
    uint32_t ref_count(const PageKey& key) const;     // 0 if absent
    bool page_is_ram(const PageKey& key) const;
    bool page_is_nvme(const PageKey& key) const;
    uint64_t nvme_file_bytes() const;
    std::string last_fatal_error() const;

private:
    struct Record;
    struct Entry;
    struct Impl;
    std::unique_ptr<Impl> impl_;
};

}  // namespace basalt::hkv
