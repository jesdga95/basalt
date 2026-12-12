// include/basalt/models/qwen4exp/decode/kv_arena.hpp - the elastic KV pools of one QSA layer.
//
// Each pool array (K and V codes, their scales) gets an address range sized for the whole context, but only the
// pages in use are backed by VRAM.  The addresses never move, so the captured graphs and every kernel argument that
// points into a pool stay valid; mapping more pages or giving the tail back changes only the backing.  The pools'
// layout is page-major ([page][kv_head][page_size][...]), so the first `n` pages of every array are a prefix of it.
#pragma once

#include <algorithm>
#include <cstdint>
#include <string>
#include <vector>

namespace basalt::core {

class KvReservoir;   // kv_reservoir.hpp: the fixed KV pool a map takes its memory from, when one is active

/// What a failed map says first when the driver has no VRAM left (the engine then treats the request as short of room, not as an error).
inline constexpr const char* kKvNoVram = "the driver has no VRAM for the KV pools";

class KvArena {
public:
    KvArena() = default;
    ~KvArena();
    KvArena(const KvArena&) = delete;
    KvArena& operator=(const KvArena&) = delete;

    /// Reserves one range per array, `page_bytes[i] * pages + tail_bytes[i]` bytes each (rounded up to the
    /// granularity).  The tail is a few rows past the last page that an array keeps once it has any page (the
    /// indexer's spare rows).  Nothing is backed yet.  Without the driver's virtual memory management each range is
    /// allocated whole instead (flat): `map` then only zeroes, `unmap` gives nothing back, and `grow_bytes` is 0.
    bool open(const std::vector<uint64_t>& page_bytes, int64_t pages, int64_t page_cells, std::string& err,
              const std::vector<uint64_t>& tail_bytes = {});
    /// Array `i` is a table, not a cache: every byte `map` backs is filled from `bytes` (from the same offset)
    /// instead of zeroed, as far as `bytes` reaches.
    void set_contents(size_t i, std::vector<uint8_t> bytes);
    /// `map` splits each array's new backing at the grid lines of `cells` cells (0: one mapping per call), so a mapping
    /// starts on a grid line or where an earlier `map` stopped; `unmap` gives back every mapping that starts at or above
    /// its cut, however few calls backed it.
    void set_extent_cells(int64_t cells) { extent_cells_ = std::max<int64_t>(cells, 0); }
    /// The pages are a ring (page p of a sequence lives at p % pages): at most `pages` are ever backed, and once they all are,
    /// the arena covers any number of cells. `margin_cells` cells past what `map` is asked for are backed too (the writes
    /// that run ahead of a sequence's end).
    void set_ring(int64_t margin_cells) { ring_ = true; margin_ = std::max<int64_t>(margin_cells, 0); }
    void close();
    bool valid() const { return !arrays_.empty(); }
    /// The ranges are allocated whole (no virtual memory management): `unmap` gives nothing back.
    bool flat() const { return flat_; }

    uint8_t* array(size_t i) const { return i < arrays_.size() ? arrays_[i].base : nullptr; }
    int64_t page_cells() const { return page_cells_; }
    int64_t max_cells() const { return pages_ * page_cells_; }
    /// The cells every array has backed now (a whole number of pages).
    int64_t cells() const { return cells_; }
    /// VRAM backing the arrays now, and what backing the first `cells` cells takes.
    uint64_t mapped_bytes() const;
    uint64_t bytes_for(int64_t cells) const;
    /// The VRAM `map(cells)` would add (0 when `cells` is covered already).
    uint64_t grow_bytes(int64_t cells) const;

    /// Backs at least the first `cells` cells (whole pages, at most the context).  The new bytes are zeroed on the
    /// legacy stream before this returns, so a fresh page reads as a page a fresh session zeroed.  On failure what was
    /// mapped stays and `err` says why.
    bool map(int64_t cells, std::string& err);
    /// Gives back the backing past the first `cells` cells, as far as whole mappings allow (a mapping that also holds
    /// cells below `cells` stays).  Waits for the device first.
    bool unmap(int64_t cells, std::string& err);
    /// The bytes `unmap(cells)` would release: whole mappings only, the same cut as `unmap`. 0: it changes nothing.
    uint64_t unmap_bytes(int64_t cells) const;

    /// The device the ranges were reserved on (where a fixed KV pool, KvReservoir::active, is looked up).
    int device() const { return dev_; }

private:
    // A mapping: either one physical allocation of its own (`handle`, from the driver: the elastic KV) or, with a
    // fixed KV pool, one granule-sized handle per granule taken from the device's KvReservoir (`pooled`, handle 0),
    // mapped back to back and given back to the reservoir instead of released.
    struct Extent { uint64_t off, bytes; unsigned long long handle; std::vector<unsigned long long> pooled; };
    // backs [va, va + bytes) from `r`: false with nothing mapped or taken when it is short or a map fails
    bool map_pooled(KvReservoir& r, uint8_t* va, uint64_t bytes, std::vector<unsigned long long>& handles);
    // unmaps a pooled extent granule by granule and gives its handles back to the reservoir it came from
    bool unmap_pooled(uint8_t* va, const Extent& x);
    struct Array {
        uint8_t* base = nullptr;
        uint64_t page_bytes = 0;
        uint64_t tail_bytes = 0;
        uint64_t reserved = 0;
        std::vector<uint8_t> contents;
        std::vector<Extent> extents;   // back to back from offset 0
        uint64_t mapped() const { return extents.empty() ? 0 : extents.back().off + extents.back().bytes; }
    };
    uint64_t need(const Array& a, int64_t cells) const;
    void recount();
    std::vector<Array> arrays_;
    int64_t pages_ = 0;
    int64_t page_cells_ = 0;
    int64_t cells_ = 0;
    int64_t extent_cells_ = 0;
    bool ring_ = false;
    int64_t margin_ = 0;
    uint64_t gran_ = 0;
    bool flat_ = false;   // no virtual memory management: every range is one cudaMalloc, backed from the start
    int dev_ = 0;         // the device `open` ran on
};

}  // namespace basalt::core
