// src/ngram/ple_reader_cache.hpp - internal cache and small-buffer containers for ple_reader.cpp.
#pragma once

#include "basalt/log.hpp"
#include "basalt/ngram/ple_reader.hpp"

#include <algorithm>
#include <cstddef>
#include <cstdint>
#include <cstdio>
#include <cstring>
#include <memory>
#include <new>
#include <string>
#include <vector>

namespace basalt::ngram::detail {

inline constexpr uint32_t WAYS = 8;
inline constexpr uint32_t EMPTY = 0xFFFFFFFFu;

/// Eight-way LRU. Each set keeps the most recent tag first. Slots never move.
struct RowCache {
    struct Entry { uint32_t row = EMPTY, slot = 0; };
    static constexpr size_t block_rows = 4096;
    std::vector<Entry> index;
    std::vector<std::unique_ptr<uint8_t[]>> blocks;
    size_t width = 0;

    uint64_t sets = 0;
    uint64_t used = 0;

    void init(uint64_t rows, uint32_t rb = ROW_BYTES) {
        sets = rows / WAYS;
        used = 0;
        const size_t capacity = sets * WAYS;
        width = rb;
        index = std::vector<Entry>(capacity);
        blocks = decltype(blocks)((capacity + block_rows - 1) / block_rows);
    }
    uint8_t* address(uint32_t slot) {
        return blocks[slot / block_rows].get() + (slot % block_rows) * width;
    }
    // Only the index is eager. Allocate packed blocks as new slots fill, not one block per hash bucket.
    // A miss already has the bytes in the caller's buffer, so a failed allocation can skip caching.
    // All lookups and insertions hold the reader mutex.
    uint8_t* touch(uint32_t row, const uint8_t* src) {
        if (!sets) return nullptr;
        const uint64_t x = row * 0x9E3779B97F4A7C15ull;
        const size_t set = (x ^ (x >> 29)) % sets;
        Entry* first = index.data() + set * WAYS;
        size_t i = 0;
        while (i < WAYS && first[i].row != row && first[i].row != EMPTY) ++i;
        const bool hit = i < WAYS && first[i].row == row;
        if (i == WAYS) --i;
        uint32_t slot = first[i].slot;
        if (!hit) {
            if (!src) return nullptr;
            if (first[i].row == EMPTY) {
                slot = uint32_t(used);
                const size_t b = slot / block_rows;
                if (!blocks[b]) {
                    const size_t count = std::min(block_rows, index.size() - b * block_rows);
                    blocks[b].reset(new(std::nothrow) uint8_t[count * width]);
                    if (!blocks[b]) return nullptr;
                }
                ++used;
            }
            std::memcpy(address(slot), src, width);
        }
        for (; i; --i) first[i] = first[i - 1];
        first[0] = {row, slot};
        return address(slot);
    }
    const uint8_t* find(uint32_t row) { return touch(row, nullptr); }
    void insert(uint32_t row, const uint8_t* bytes) { touch(row, bytes); }
#include "ple_row_file_lab.inc"
};

struct Use {
    uint32_t row;
    uint32_t in_page;      // byte offset of the row's bytes inside the page
    uint8_t* dst;
    uint32_t bytes;        // the whole row, or its part on this page when the row straddles two pages
};

struct UseList {
    Use first{};
    bool has_first = false;
    std::vector<Use> extra;

    bool empty() const { return !has_first; }
    size_t size() const { return (has_first ? 1u : 0u) + extra.size(); }
    void clear() {
        has_first = false;
        extra.clear();
    }
    void reserve(size_t n) {
        if (n > 1) extra.reserve(n - 1);
    }
    void push_back(const Use& u) {
        if (!has_first) {
            first = u;
            has_first = true;
        } else {
            extra.push_back(u);
        }
    }
    const Use& operator[](size_t i) const { return i == 0 ? first : extra[i - 1]; }
};

template <class T, size_t N>
struct SmallPod {
    T fixed[N];
    std::vector<T> heap;
    size_t count = 0;
    bool on_heap = false;

    T* data() { return on_heap ? heap.data() : fixed; }
    const T* data() const { return on_heap ? heap.data() : fixed; }
    size_t size() const { return on_heap ? heap.size() : count; }
    bool empty() const { return size() == 0; }
    T* begin() { return data(); }
    T* end() { return data() + size(); }
    const T* begin() const { return data(); }
    const T* end() const { return data() + size(); }
    T& operator[](size_t i) { return data()[i]; }
    const T& operator[](size_t i) const { return data()[i]; }
    void spill(size_t cap) {
        const size_t n = std::min(count, N);
        heap.reserve(std::max(cap, n));
        for (size_t i = 0; i < n; ++i) heap.push_back(fixed[i]);
        on_heap = true;
    }
    void reserve(size_t cap) {
        if (on_heap) heap.reserve(cap);
        else if (cap > N) spill(cap);
    }
    void resize(size_t n) {
        if (on_heap) {
            heap.resize(n);
        } else if (n <= N) {
            count = n;
        } else {
            spill(n);
            heap.resize(n);
        }
    }
    void push_back(const T& v) {
        if (!on_heap && count < N) {
            fixed[count++] = v;
        } else {
            if (!on_heap) spill(std::max<size_t>(N * 2, count + 1));
            heap.push_back(v);
        }
    }
};

}  // namespace basalt::ngram::detail
