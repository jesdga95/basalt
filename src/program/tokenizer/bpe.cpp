// src/program/tokenizer/bpe.cpp - the byte-level BPE: table load, special-token split, piece memo, merge loop.
//
// A token is known by its raw bytes (the GPT-2 byte alphabet undone at load). A merge is an id pair with a rank and the
// id of the token it makes; a piece is merged by lowest rank first, the leftmost pair on a tie.
#include "basalt/program/tokenizer.hpp"

#include <algorithm>
#include <cstring>
#include <unordered_map>

#include "basalt/program/json_scan.hpp"
#include "unicode_flags.hpp"

namespace basalt::program {

namespace {

constexpr size_t kMemoMaxEntries = 200000;   // pieces remembered
constexpr size_t kMemoMaxPiece = 64;         // longer pieces are merged each time
constexpr size_t kScanMaxSymbols = 48;       // up to here the merge loop rescans; beyond, a heap picks the pair

// the byte-level spelling: a printable byte stands for itself, the others for U+0100 upward in byte order
struct ByteAlphabet {
    int16_t from_cp[324];
    ByteAlphabet() {
        for (auto& v : from_cp) v = -1;
        uint32_t next = 256;
        for (int b = 0; b < 256; ++b) {
            const bool plain = (b >= 33 && b <= 126) || (b >= 161 && b <= 172) || (b >= 174 && b <= 255);
            from_cp[plain ? (uint32_t) b : next++] = (int16_t) b;
        }
    }
};

// `key` spelled in the byte alphabet back to bytes; false if a character is outside the alphabet (the key then stands
// for its own UTF-8 bytes)
bool unspell(std::string_view key, std::string& out) {
    static const ByteAlphabet alpha;
    out.clear();
    bool pure = true;
    for (size_t i = 0; i < key.size();) {
        const uint32_t cp = json::next_cp(key, i);
        if (cp < 324 && alpha.from_cp[cp] >= 0) out += (char) alpha.from_cp[cp];
        else { pure = false; json::put_utf8(out, cp); }
    }
    return pure;
}

inline uint64_t hash_bytes(const char* p, size_t n) {
    uint64_t h = 0x9E3779B97F4A7C15ull ^ (n * 0xFF51AFD7ED558CCDull);
    while (n >= 8) {
        uint64_t w;
        std::memcpy(&w, p, 8);
        h = (h ^ w) * 0xFF51AFD7ED558CCDull;
        h ^= h >> 32;
        p += 8;
        n -= 8;
    }
    uint64_t w = 0;
    std::memcpy(&w, p, n);
    h = (h ^ w) * 0xC4CEB9FE1A85EC53ull;
    return h ^ (h >> 29);
}

inline uint64_t pair_key(int32_t left, int32_t right) { return ((uint64_t) (uint32_t) left << 32) | (uint32_t) right; }

inline size_t pair_slot(uint64_t key, uint64_t mask) { return (size_t) (((key * 0x9E3779B97F4A7C15ull) >> 24) & mask); }

}  // namespace

bool Tokenizer::load(std::string_view vocab_json, std::string_view merges_txt, std::string_view types_json,
                     std::string& err) {
    raw_.clear();
    detok_.clear();
    char_keys_.clear();
    special_.clear();
    whole_.clear();
    chars_.clear();
    merges_.clear();
    memo_.clear();
    memo_used_ = 0;
    memo_keys_.clear();
    memo_ids_.clear();
    std::fill(byte_id_, byte_id_ + 256, -1);
    (void) tokenizer::cpt_flag_table();   // built here, not on the first request

    std::vector<int8_t> types;
    {
        json::Scan sc{types_json};
        if (!sc.eat('[')) { err = "token_type.json: not an array"; return false; }
        if (!sc.eat(']')) {
            do {
                int64_t t = 0;
                if (!sc.integer(t)) { err = "token_type.json: bad entry"; return false; }
                types.push_back((int8_t) t);
            } while (sc.eat(','));
        }
    }

    // vocab.json: key text -> id; the raw bytes go to raw_[id]
    std::vector<std::pair<std::string, int64_t>> entries;
    int64_t max_id = -1;
    {
        json::Scan sc{vocab_json};
        if (!sc.eat('{')) { err = "vocab.json: not an object"; return false; }
        std::string key;
        if (!sc.eat('}')) {
            do {
                int64_t id = 0;
                if (!sc.str(key) || !sc.eat(':') || !sc.integer(id)) { err = "vocab.json: bad entry"; return false; }
                entries.emplace_back(key, id);
                max_id = std::max(max_id, id);
            } while (sc.eat(','));
            if (!sc.eat('}')) { err = "vocab.json: unterminated"; return false; }
        }
    }
    if (max_id < 0) { err = "vocab.json: empty"; return false; }
    raw_.assign((size_t) max_id + 1, std::string());
    special_.assign((size_t) max_id + 1, 0);
    std::vector<uint8_t> have((size_t) max_id + 1, 0);   // 1: an entry outside the byte alphabet, 2: a pure one
    std::unordered_map<std::string_view, int32_t> by_bytes;   // raw bytes -> id, load only
    by_bytes.reserve(entries.size() * 2);
    std::unordered_map<std::string_view, int32_t> by_text;   // with metaspace: an entry's own text -> id, load only
    if (metaspace_) by_text.reserve(entries.size() * 2);
    std::vector<Literal> literals_all;
    std::string bytes;
    for (auto& [key, id] : entries) {
        const bool pure = unspell(key, bytes);
        const int ty = (size_t) id < types.size() ? types[(size_t) id] : -1;
        if (ty == 3 || ty == 4) {
            bytes = key;   // an added token keeps its literal text
            literals_all.push_back({key, (int32_t) id, ty == 3});
            special_[(size_t) id] = 1;
        }
        raw_[(size_t) id] = bytes;
        have[(size_t) id] = pure ? 2 : 1;
        if (metaspace_) by_text.emplace(key, (int32_t) id);
    }
    // a pure token wins a bytes collision with an impure one; sentencepiece's byte-fallback tokens stand apart (a byte's
    // token in the tables is the character's)
    auto type_of = [&](size_t id) { return id < types.size() ? (int) types[id] : -1; };
    for (size_t id = 0; id < raw_.size(); ++id) {
        if (!have[id]) continue;
        if (spm_ && type_of(id) == 6) {   // <0xNN>: that byte
            const std::string& t = raw_[id];
            const auto hex = [](char c) { return c >= '0' && c <= '9' ? c - '0' : c >= 'A' && c <= 'F' ? c - 'A' + 10 : -1; };
            if (t.size() != 6 || t.compare(0, 3, "<0x") != 0 || t[5] != '>' || hex(t[3]) < 0 || hex(t[4]) < 0) {
                err = "token_type.json: a byte-fallback token that is not <0xNN>";
                return false;
            }
            raw_[id] = std::string(1, (char) (hex(t[3]) * 16 + hex(t[4])));
            byte_id_[(uint8_t) raw_[id][0]] = (int32_t) id;
            continue;
        }
        auto [it, fresh] = by_bytes.try_emplace(std::string_view(raw_[id]), (int32_t) id);
        if (!fresh && have[id] == 2 && have[(size_t) it->second] != 2) it->second = (int32_t) id;
    }
    if (metaspace_) {   // a token's U+2581 is the space the text holds: token_bytes() hands back the space. The bytes
                        // are the entry's own text -- the token "Ā" stands for the character "Ā", not for the byte
                        // 0x00 the GPT-2 alphabet would spell it as -- except the byte fallbacks (<0xNN>), which are
                        // the byte itself
        detok_.assign(raw_.size(), std::string());
        for (const auto& [key, id] : entries) {
            const size_t i = (size_t) id;
            if (i >= detok_.size()) continue;
            const int ty = (size_t) id < types.size() ? types[(size_t) id] : -1;
            if (ty == 6) {
                detok_[i] = raw_[i];   // the byte itself
                continue;
            }
            std::string& d = detok_[i];
            d.reserve(key.size());
            for (size_t j = 0; j < key.size();) {
                if (j + 2 < key.size() && (uint8_t) key[j] == 0xE2 && (uint8_t) key[j + 1] == 0x96 &&
                    (uint8_t) key[j + 2] == 0x81) {
                    d += ' ';
                    j += 3;
                } else {
                    d += key[j++];
                }
            }
        }
    }
    if (spm_) {
        for (int b = 0; b < 256; ++b)
            if (byte_id_[b] < 0) { err = "sentencepiece vocabulary without a byte-fallback token for every byte"; return false; }
        if (metaspace_) {
            // the raw-Unicode vocabulary: a piece's character is looked up by its own text -- the token "Ā" stands
            // for byte 0x00 in the GPT-2 alphabet, but the text "Ā" is not the text "\x00", and only the text
            // decides which entry a character is. The texts are kept in char_keys_ (stable storage: the map holds
            // views, and `entries` dies with this function)
            for (const auto& [key, id] : entries) {
                const int ty = (size_t) id < types.size() ? types[(size_t) id] : -1;
                if (ty == 3 || ty == 4 || key.empty()) continue;
                size_t i = 0;
                (void) json::next_cp(key, i);
                if (i != key.size()) continue;
                char_keys_.push_back(key);
                chars_.emplace(std::string_view(char_keys_.back()), id);
            }
        } else {
            for (const auto& [bytes_of, id] : by_bytes) {   // the one-character entries a piece starts from
                const int ty = type_of((size_t) id);
                size_t i = 0;
                if (ty == 3 || ty == 4 || bytes_of.empty()) continue;
                (void) json::next_cp(bytes_of, i);
                if (i == bytes_of.size()) chars_.emplace(bytes_of, id);
            }
        }
    } else {
        for (int b = 0; b < 256; ++b) {
            const char c = (char) b;
            auto it = by_bytes.find(std::string_view(&c, 1));
            if (it != by_bytes.end()) byte_id_[b] = it->second;
        }
    }
    // ignore_merges: the entries a piece can be (a literal is split off before the pieces)
    if (ignore_merges_)
        for (const auto& [bytes_of, id] : by_bytes) {
            const int ty = (size_t) id < types.size() ? types[(size_t) id] : -1;
            if (have[(size_t) id] == 2 && ty != 3 && ty != 4) whole_.emplace(bytes_of, id);
        }

    // merges.txt -> open-addressed table; a repeated pair keeps its last rank
    size_t n_merges = 0;
    for (char c : merges_txt) n_merges += c == '\n';
    n_merges += merges_txt.empty() ? 0 : 1;
    // a merges.txt saved with CRLF line ends reads like the LF one -- but a line whose right token is a carriage
    // return ("▁ \r" in a plain-llama vocabulary's) is not a CRLF end: a file is CRLF when every "\n" is preceded
    // by "\r", and an LF file's carriage returns are tokens
    size_t n_lf = 0, n_crlf = 0;
    for (size_t i = 0; i < merges_txt.size(); ++i)
        if (merges_txt[i] == '\n') {
            ++n_lf;
            if (i > 0 && merges_txt[i - 1] == '\r') ++n_crlf;
        }
    const bool crlf_file = n_lf > 0 && n_crlf == n_lf;
    size_t cap = 1024;
    while (cap < n_merges * 2) cap <<= 1;
    merges_.assign(cap, Merge());
    merge_mask_ = cap - 1;
    std::string l, r;
    uint32_t rank = 0;
    for (size_t pos = 0; pos < merges_txt.size(); ++rank) {
        size_t nl = merges_txt.find('\n', pos);
        if (nl == std::string_view::npos) nl = merges_txt.size();
        std::string_view line = merges_txt.substr(pos, nl - pos);
        if (crlf_file && !line.empty() && line.back() == '\r') line.remove_suffix(1);   // a CRLF file's line ends
        pos = nl + 1;
        const size_t sp = line.find(' ');
        if (sp == std::string_view::npos || line.find(' ', sp + 1) != std::string_view::npos) {
            err = "merges.txt: line " + std::to_string(rank) + " is not a pair";
            return false;
        }
        // with metaspace the tables are keyed by an entry's own text: the line's sides are looked up as they stand
        // (the token "Ā" is the text "Ā", not the byte 0x00 the GPT-2 alphabet would spell it as); otherwise the
        // sides are spelled in the byte alphabet back to the bytes the tables are keyed by
        if (metaspace_) {
            l.assign(line.substr(0, sp));
            r.assign(line.substr(sp + 1));
        } else {
            unspell(line.substr(0, sp), l);
            unspell(line.substr(sp + 1), r);
        }
        auto& table = metaspace_ ? by_text : by_bytes;
        auto li = table.find(l), ri = table.find(r);
        if (li == table.end() || ri == table.end()) {
            err = "merges.txt: merge " + std::to_string(rank) + " names a token outside the vocabulary";
            return false;
        }
        l += r;
        auto mi = table.find(l);
        if (mi == by_bytes.end()) {
            err = "merges.txt: merge " + std::to_string(rank) + " makes a token outside the vocabulary";
            return false;
        }
        const uint64_t key = pair_key(li->second, ri->second);
        size_t s = pair_slot(key, merge_mask_);
        while (merges_[s].key != ~0ull && merges_[s].key != key) s = (s + 1) & merge_mask_;
        merges_[s] = {key, rank, mi->second};
    }

    // special-token literals: type 4 always, type 3 with parse_special
    std::vector<Literal> four, three_four;
    for (auto& lit : literals_all) {
        three_four.push_back(lit);
        if (!lit.control) four.push_back(lit);
    }
    build_literals(always_, four);
    build_literals(all_, three_four);
    return true;
}

void Tokenizer::build_literals(LiteralSet& set, const std::vector<Literal>& all) {
    set = LiteralSet();
    set.lits = all;
    std::stable_sort(set.lits.begin(), set.lits.end(),
                     [](const Literal& a, const Literal& b) { return a.text.size() > b.text.size(); });
    for (uint32_t i = 0; i < set.lits.size(); ++i) {
        if (set.lits[i].text.empty()) continue;
        const uint8_t f = (uint8_t) set.lits[i].text[0];
        if (!set.first[f]) { set.first[f] = true; ++set.distinct_first; set.single_first = f; }
        set.by_first[f].push_back(i);
    }
    if (set.distinct_first != 1) set.single_first = -1;
}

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

bool Tokenizer::merge_piece(const uint8_t* p, size_t n, std::vector<int32_t>& out, std::string& err) {
    if (!whole_.empty()) {   // ignore_merges: a piece that is an entry is that token
        const auto it = whole_.find(std::string_view((const char*) p, n));
        if (it != whole_.end()) { out.push_back(it->second); return true; }
    }
    if (spm_) {   // each character's entry, or its bytes' fallback tokens
        sym_.clear();
        for (size_t i = 0; i < n;) {
            const uint8_t b = p[i];
            size_t len = b < 0x80 ? 1 : (b >> 5) == 6 ? 2 : (b >> 4) == 14 ? 3 : (b >> 3) == 30 ? 4 : 1;
            if (i + len > n) len = 1;
            std::string_view ch((const char*) p + i, len);
            if (metaspace_) {
                if (ch == " ") ch = "\xE2\x96\x81";   // a space is the delimiter: U+2581's entry; U+2581 stays
            } else if (ch == "\xE2\x96\x81") {
                ch = " ";   // U+2581 in the text is a space; the tables spell the space mark as a space
            }
            const auto it = chars_.find(ch);
            if (it != chars_.end()) sym_.push_back(it->second);
            else
                for (size_t j = 0; j < len; ++j) sym_.push_back(byte_id_[p[i + j]]);
            i += len;
        }
        n = sym_.size();
    } else {
        if (n == 1) {
            const int32_t id = byte_id_[p[0]];
            if (id < 0) { err = "a byte has no token in the vocabulary"; return false; }
            out.push_back(id);
            return true;
        }
        if (n <= kScanMaxSymbols) {
            int32_t sym[kScanMaxSymbols];
            uint32_t rank[kScanMaxSymbols];
            int32_t merged[kScanMaxSymbols];
            for (size_t i = 0; i < n; ++i) {
                const int32_t id = byte_id_[p[i]];
                if (id < 0) { err = "a byte has no token in the vocabulary"; return false; }
                sym[i] = id;
            }
            size_t count = n;
            const uint32_t kNone = 0xFFFFFFFFu;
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
                std::memmove(rank + best, rank + best + 1, (count - best - 1) * sizeof(uint32_t));
                std::memmove(merged + best, merged + best + 1, (count - best - 1) * sizeof(int32_t));
                --count;
                uint32_t r;
                if (best + 1 < count) {
                    merged[best] = find_merge(sym[best], sym[best + 1], r);
                    rank[best] = merged[best] >= 0 ? r : kNone;
                } else {
                    rank[best] = kNone;
                }
                if (best > 0) {
                    merged[best - 1] = find_merge(sym[best - 1], sym[best], r);
                    rank[best - 1] = merged[best - 1] >= 0 ? r : kNone;
                }
            }
            out.insert(out.end(), sym, sym + count);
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

void Tokenizer::memo_grow() {
    const size_t cap = memo_.empty() ? 4096 : memo_.size() * 2;
    std::vector<MemoEntry> bigger(cap);
    for (const MemoEntry& e : memo_) {
        if (e.key_len == 0) continue;
        size_t s = (size_t) e.hash & (cap - 1);
        while (bigger[s].key_len != 0) s = (s + 1) & (cap - 1);
        bigger[s] = e;
    }
    memo_.swap(bigger);
}

bool Tokenizer::encode_plain(std::string_view text, std::vector<int32_t>& out, std::string& err) {
    pretokenize_(text.data(), text.size(), ends_);
    size_t begin = 0;
    for (const size_t end : ends_) {
        const char* p = text.data() + begin;
        const size_t n = end - begin;
        begin = end;
        // the Metaspace prepend rule: the piece that opens the sequence (its run starts at the text's offset 0) gets
        // a U+2581 in front when it is neither empty nor already open. The rewritten piece is what the memo
        // remembers and the merger merges, so a piece with and without the mark are different memos.
        std::string opened;
        const char* q = p;
        size_t m = n;
        if (metaspace_ && ms_opens_ && n > 0 && p[0] != ' ' &&
            !(n >= 3 && (uint8_t) p[0] == 0xE2 && (uint8_t) p[1] == 0x96 && (uint8_t) p[2] == 0x81)) {
            opened.reserve(n + 3);
            opened += "\xE2\x96\x81";
            opened.append(p, n);
            q = opened.data();
            m = n + 3;
        }
        const bool memoable = m <= kMemoMaxPiece;
        uint64_t h = 0;
        size_t slot = 0;
        if (memoable) {
            if (memo_.empty()) memo_grow();
            h = hash_bytes(q, m);
            slot = (size_t) h & (memo_.size() - 1);
            bool hit = false;
            while (memo_[slot].key_len != 0) {
                const MemoEntry& e = memo_[slot];
                if (e.hash == h && e.key_len == m && std::memcmp(memo_keys_.data() + e.key_off, q, m) == 0) {
                    out.insert(out.end(), memo_ids_.begin() + e.ids_off, memo_ids_.begin() + e.ids_off + e.ids_len);
                    hit = true;
                    break;
                }
                slot = (slot + 1) & (memo_.size() - 1);
            }
            if (hit) continue;
        }
        const size_t before = out.size();
        if (!merge_piece((const uint8_t*) q, m, out, err)) return false;
        if (memoable && memo_used_ < kMemoMaxEntries) {
            if ((memo_used_ + 1) * 2 > memo_.size()) {
                memo_grow();
                slot = (size_t) h & (memo_.size() - 1);
                while (memo_[slot].key_len != 0) slot = (slot + 1) & (memo_.size() - 1);
            }
            memo_[slot] = {h, (uint32_t) memo_keys_.size(), (uint32_t) m, (uint32_t) memo_ids_.size(),
                           (uint32_t) (out.size() - before)};
            memo_keys_.append(q, m);
            memo_ids_.insert(memo_ids_.end(), out.begin() + (std::ptrdiff_t) before, out.end());
            ++memo_used_;
        }
    }
    return true;
}

bool Tokenizer::encode(std::string_view text, bool parse_special, const std::vector<Span>& plain,
                       const std::vector<size_t>& cuts, std::vector<int32_t>& out, std::string& err) {
    out.clear();
    err.clear();
    if (!loaded()) { err = "the tokenizer is not loaded"; return false; }
    out.reserve(text.size() / 3 + 16);
    const LiteralSet& set = parse_special ? all_ : always_;
    size_t pos = 0, scan = 0;
    const size_t n = text.size();
    // text[a, b) between literals, pre-tokenized afresh at each cut inside it; runs come in text order
    size_t next_cut = 0;
    auto encode_run = [&](size_t a, size_t b) -> bool {
        while (next_cut < cuts.size() && cuts[next_cut] <= a) ++next_cut;
        for (; next_cut < cuts.size() && cuts[next_cut] < b; ++next_cut) {
            ms_opens_ = a == 0;   // the Metaspace prepend rule: only the piece opening the sequence (offset 0)
            if (!encode_plain(text.substr(a, cuts[next_cut] - a), out, err)) return false;
            a = cuts[next_cut];
        }
        ms_opens_ = a == 0;
        return encode_plain(text.substr(a, b - a), out, err);
    };
    while (scan < n && !set.lits.empty()) {
        // the next position at which a literal starts
        size_t at = scan;
        const Literal* hit = nullptr;
        while (at < n) {
            if (set.single_first >= 0) {
                const void* f = std::memchr(text.data() + at, set.single_first, n - at);
                if (f == nullptr) { at = n; break; }
                at = (size_t) ((const char*) f - text.data());
            } else {
                while (at < n && !set.first[(uint8_t) text[at]]) ++at;
                if (at >= n) break;
            }
            for (uint32_t idx : set.by_first[(uint8_t) text[at]]) {
                const Literal& lit = set.lits[idx];
                if (lit.text.size() <= n - at && std::memcmp(text.data() + at, lit.text.data(), lit.text.size()) == 0) {
                    hit = &lit;
                    break;
                }
            }
            if (hit != nullptr) break;
            ++at;
        }
        if (hit == nullptr) break;
        const size_t end = at + hit->text.size();
        bool inside = false;
        for (const Span& s : plain) inside = inside || (s.begin <= at && at < s.end);
        scan = end;
        if (inside) continue;
        if (at > pos && !encode_run(pos, at)) return false;
        out.push_back(hit->id);
        pos = end;
    }
    if (pos < n && !encode_run(pos, n)) return false;
    return true;
}

}  // namespace basalt::program
