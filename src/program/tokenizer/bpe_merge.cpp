#include "basalt/program/tokenizer.hpp"
#include "bpe_pair.hpp"

#include <algorithm>
#include <cstring>

namespace basalt::program {

constexpr size_t kScanMaxSymbols = 48;       // up to here the merge loop rescans; beyond, a heap picks the pair

int32_t Tokenizer::find_merge(int32_t left, int32_t right, uint32_t& rank) const {
    const uint64_t key = pair_key(left, right);
    size_t s = pair_slot(key, merge_mask_);
    for (;;) {
        const Merge& m = merges_[s];
        if (m.key == key) { rank = m.rank; return m.result; }
        if (m.key == ~0ull) return -1;
        s = (s + 1) & merge_mask_;
    }
}

void Tokenizer::merge_scan(int32_t* sym, size_t count, std::vector<int32_t>& out) const {
    uint32_t rank[kScanMaxSymbols];
    int32_t merged[kScanMaxSymbols];
    constexpr uint32_t kNone = 0xFFFFFFFFu;
    for (size_t i = 0; i + 1 < count; ++i) {
        uint32_t r;
        merged[i] = find_merge(sym[i], sym[i + 1], r);
        rank[i] = merged[i] >= 0 ? r : kNone;
    }
    for (;;) {
        size_t best = 0;
        uint32_t best_rank = kNone;
        for (size_t i = 0; i + 1 < count; ++i)
            if (rank[i] < best_rank) { best_rank = rank[i]; best = i; }
        if (best_rank == kNone) break;
        sym[best] = merged[best];
        if (best + 2 < count) std::memmove(sym + best + 1, sym + best + 2, (count - best - 2) * sizeof(int32_t));
        if (best + 3 < count) {
            std::memmove(rank + best + 1, rank + best + 2, (count - best - 3) * sizeof(uint32_t));
            std::memmove(merged + best + 1, merged + best + 2, (count - best - 3) * sizeof(int32_t));
        }
        --count;
        uint32_t r;
        if (best + 1 < count) {
            merged[best] = find_merge(sym[best], sym[best + 1], r);
            rank[best] = merged[best] >= 0 ? r : kNone;
        }
        if (best > 0) {
            merged[best - 1] = find_merge(sym[best - 1], sym[best], r);
            rank[best - 1] = merged[best - 1] >= 0 ? r : kNone;
        }
    }
    out.insert(out.end(), sym, sym + count);
}

// Short, plain pieces for a candidate continuation. The reader thread owns
// encode()'s memo and scratch, so use only immutable tables and local storage.
bool Tokenizer::encode_proposal(std::string_view text, std::vector<int32_t>& out) const {
    out.clear();
    if (spm_ || !ignore_merges_ || !pretokenize_ || !loaded() || text.empty() || text.size() > 512) return false;
    std::vector<size_t> ends;
    pretokenize_(text.data(), text.size(), ends);
    size_t start = 0;
    for (size_t end : ends) {
        if (end <= start || end > text.size()) return false;
        const std::string_view piece = text.substr(start, end - start);
        start = end;
        if (const int32_t id = whole_id(piece); id >= 0) {
            out.push_back(id);
            continue;
        }
        if (piece.size() > kScanMaxSymbols) return false;
        int32_t sym[kScanMaxSymbols];
        for (size_t i = 0; i < piece.size(); ++i) {
            sym[i] = byte_id_[(uint8_t) piece[i]];
            if (sym[i] < 0) return false;
        }
        merge_scan(sym, piece.size(), out);
    }
    return start == text.size();
}

bool Tokenizer::merge_piece(const uint8_t* p, size_t n, std::vector<int32_t>& out, std::string& err) {
    if (!whole_.empty()) {   // ignore_merges: a piece that is an entry is that token
        const int32_t id = whole_.find(std::string_view((const char*) p, n), raw_);
        if (id >= 0) { out.push_back(id); return true; }
    }
    if (spm_) {   // each character's entry, or its bytes' fallback tokens; U+2581 is a space
        auto decode_spm = [&](auto&& emit) {
            for (size_t i = 0; i < n;) {
                const uint8_t b = p[i];
                if (b < 0x80) {
                    emit(spm_ascii_[b]);
                    ++i;
                } else if (b == 0xE2 && i + 2 < n && p[i + 1] == 0x96 && p[i + 2] == 0x81) {
                    if (spm_space_id_ >= 0) {
                        emit(spm_space_id_);
                    } else {
                        emit(byte_id_[0xE2]);
                        emit(byte_id_[0x96]);
                        emit(byte_id_[0x81]);
                    }
                    i += 3;
                } else {
                    size_t len = (b >> 5) == 6 ? 2 : (b >> 4) == 14 ? 3 : (b >> 3) == 30 ? 4 : 1;
                    if (i + len > n) len = 1;
                    const int32_t id = chars_.find(std::string_view((const char*) p + i, len), raw_);
                    if (id >= 0) emit(id);
                    else
                        for (size_t j = 0; j < len; ++j) emit(byte_id_[p[i + j]]);
                    i += len;
                }
            }
        };
        if (n == 1 && p[0] < 0x80) {
            out.push_back(spm_ascii_[p[0]]);
            return true;
        }
        if (n <= kScanMaxSymbols) {
            int32_t sym[kScanMaxSymbols];
            size_t count = 0;
            decode_spm([&](int32_t id) { sym[count++] = id; });
            if (count == 0) return true;
            if (count == 1) { out.push_back(sym[0]); return true; }
            merge_scan(sym, count, out);
            return true;
        }
        sym_.resize(n);
        int32_t* dst = sym_.data();
        size_t count = 0;
        decode_spm([&](int32_t id) { dst[count++] = id; });
        sym_.resize(count);
        n = count;
        if (n == 0) return true;
        if (n == 1) { out.push_back(sym_[0]); return true; }
        if (n <= kScanMaxSymbols) {
            merge_scan(sym_.data(), n, out);
            return true;
        }
    } else {
        if (n == 1) {
            const int32_t id = byte_id_[p[0]];
            if (id < 0) { err = "a byte has no token in the vocabulary"; return false; }
            out.push_back(id);
            return true;
        }
        if (n <= kScanMaxSymbols) {
            int32_t sym[kScanMaxSymbols];
            for (size_t i = 0; i < n; ++i) {
                const int32_t id = byte_id_[p[i]];
                if (id < 0) { err = "a byte has no token in the vocabulary"; return false; }
                sym[i] = id;
            }
            merge_scan(sym, n, out);
            return true;
        }

        sym_.resize(n);
        for (size_t i = 0; i < n; ++i) {
            const int32_t id = byte_id_[p[i]];
            if (id < 0) { err = "a byte has no token in the vocabulary"; return false; }
            sym_[i] = id;
        }
    }
    // a long piece: a linked list of symbols and a min-heap of (rank, position); a stale entry is skipped
    auto greater = [](const HeapItem& a, const HeapItem& b) { return a.rank != b.rank ? a.rank > b.rank : a.pos > b.pos; };
    next_.resize(n);
    prev_.resize(n);
    dead_.assign(n, 0);
    heap_.clear();
    if (heap_.capacity() < n * 2) heap_.reserve(n * 2);
    for (size_t i = 0; i < n; ++i) {
        next_[i] = (int32_t) i + 1 < (int32_t) n ? (int32_t) i + 1 : -1;
        prev_[i] = (int32_t) i - 1;
    }
    for (size_t i = 0; i + 1 < n; ++i) {
        uint32_t r;
        const int32_t res = find_merge(sym_[i], sym_[i + 1], r);
        if (res >= 0) heap_.push_back({r, (uint32_t) i, sym_[i], sym_[i + 1], res});
    }
    std::make_heap(heap_.begin(), heap_.end(), greater);
    while (!heap_.empty()) {
        std::pop_heap(heap_.begin(), heap_.end(), greater);
        const HeapItem it = heap_.back();
        heap_.pop_back();
        const int32_t i = (int32_t) it.pos, j = next_[(size_t) i];
        if (dead_[(size_t) i] || sym_[(size_t) i] != it.left || j < 0 || sym_[(size_t) j] != it.right) continue;
        sym_[(size_t) i] = it.result;
        dead_[(size_t) j] = 1;
        const int32_t k = next_[(size_t) j];
        next_[(size_t) i] = k;
        uint32_t r;
        if (k >= 0) {
            prev_[(size_t) k] = i;
            const int32_t res = find_merge(sym_[(size_t) i], sym_[(size_t) k], r);
            if (res >= 0) { heap_.push_back({r, (uint32_t) i, sym_[(size_t) i], sym_[(size_t) k], res}); std::push_heap(heap_.begin(), heap_.end(), greater); }
        }
        const int32_t pv = prev_[(size_t) i];
        if (pv >= 0) {
            const int32_t res = find_merge(sym_[(size_t) pv], sym_[(size_t) i], r);
            if (res >= 0) { heap_.push_back({r, (uint32_t) pv, sym_[(size_t) pv], sym_[(size_t) i], res}); std::push_heap(heap_.begin(), heap_.end(), greater); }
        }
    }
    for (size_t i = 0; i < n; ++i)
        if (!dead_[i]) out.push_back(sym_[i]);
    return true;
}

}  // namespace basalt::program
