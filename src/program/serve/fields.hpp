// src/program/serve/fields.hpp - predict tabular output only when its varying fields can all
// be located in three consecutive lines of this request. This is a source
// of plain token proposals only. No output, sampler or tokenizer state here.
#pragma once

#include <algorithm>
#include <cstdint>
#include <string>
#include <string_view>
#include <vector>

namespace basalt::program::serve::fields {
using View = std::string_view;

struct Row {
    static constexpr int limit = 16;
    int n = 0;
    View gap[limit + 1], word[limit];
    bool parse(View s) {
        n = 0;
        if (s.empty() || s.size() > 256) return false;
        auto kind = [](char c) {
            if (c >= '0' && c <= '9') return 1;
            if ((c >= 'A' && c <= 'Z') || (c >= 'a' && c <= 'z')) return 2;
            return 0;
        };
        for (size_t i = 0; ; ) {
            size_t begin = i;
            while (i < s.size() && !kind(s[i])) {
                if ((unsigned char) s[i] > 126 || (s[i] < ' ' && s[i] != '\t' && s[i] != '\r' && s[i] != '\n')) return false;
                ++i;
            }
            gap[n] = s.substr(begin, i - begin);
            if (i == s.size()) return n > 0;
            if (n == limit) return false;
            begin = i++;
            while (i < s.size() && kind(s[i]) == kind(s[begin])) ++i;
            word[n++] = s.substr(begin, i - begin);
        }
    }
    bool same(const Row& v) const {
        return n == v.n && std::equal(gap, gap + n + 1, v.gap);
    }
};

inline bool recent(View text, View delim, Row (&ex)[3], View& partial) {
    size_t end = text.rfind(delim);
    if (end == View::npos) return false;
    partial = text.substr(end + delim.size());
    if (partial.size() > 256) return false;
    for (int r = 2; r >= 0; --r) {
        if (end < delim.size()) return false;
        size_t prev = text.rfind(delim, end - delim.size());
        if (prev == View::npos || !ex[r].parse(text.substr(prev + delim.size(), end - prev))) return false;
        if (r < 2 && !ex[r].same(ex[2])) return false;
        end = prev;
    }
    int changes = 0;
    for (int j = 0; j < ex[0].n; ++j)
        changes += ex[0].word[j] != ex[1].word[j] || ex[1].word[j] != ex[2].word[j];
    return changes >= 2;
}

// Find a unique input run and a unique input column per varying field.
// Stable output and punctuation are copied exactly from the last full row.
inline bool continue_rows(View source, const Row (&ex)[3], View partial, std::string& tail) {
    Row last[3];
    int n = 0;
    bool found = false;
    const Row& e = ex[2];
    while (!source.empty()) {
        const size_t pos = source.find('\n');
        if (pos == View::npos) break;
        Row& row = last[n % 3];
        const bool parsed = row.parse(source.substr(0, pos));
        source.remove_prefix(pos + 1);
        if (!parsed) { n = 0; continue; }
        if (++n < 3 || !row.same(last[n % 3]) || !row.same(last[(n + 1) % 3])) continue;
        int candidate[Row::limit];
        bool ok = true;
        for (int j = 0; j < e.n && ok; ++j) {
            candidate[j] = -1;
            if (ex[0].word[j] == e.word[j] && ex[1].word[j] == e.word[j]) continue;
            for (int i = 0; i < row.n; ++i) {
                if (row.word[i] != e.word[j] || last[n % 3].word[i] != ex[0].word[j] ||
                    last[(n + 1) % 3].word[i] != ex[1].word[j]) continue;
                if (candidate[j] >= 0) { ok = false; break; }
                candidate[j] = i;
            }
            if (candidate[j] < 0) ok = false;
        }
        if (!ok) continue;
        if (found) return false;
        found = true;
        tail.clear();
        View ahead = source;
        for (int r = 0; !ahead.empty() && r < 8 && tail.size() < 512; ++r) {
            size_t stop = ahead.find('\n');
            Row next;
            if (!next.parse(ahead.substr(0, stop)) || !row.same(next)) break;
            for (int j = 0; j < e.n; ++j) {
                tail.append(e.gap[j]);
                tail.append(candidate[j] < 0 ? e.word[j] : next.word[candidate[j]]);
            }
            tail.append(e.gap[e.n]);
            if (stop == View::npos) break;
            ahead.remove_prefix(stop + 1);
        }
    }
    if (!found || tail.size() <= partial.size() || tail.compare(0, partial.size(), partial) != 0) return false;
    tail.erase(0, partial.size());
    return true;
}

// Recompute on the current anchor. A stop, different request, grammar,
// truncated prefix or failed check must never inherit a speculative tail.
template<class R, class S>
int forecast(const R& rt, const S& sl, int cap, int32_t* out) {
    const int64_t prompt = (int64_t) sl.ids.size() + 1 - sl.produced;
    if (cap < 8 || sl.produced < 20 || prompt < 20 || (sl.guard && sl.guard->on())) return 0;
    const int n = (int) std::min<int64_t>(sl.produced, 192);
    auto last = [&](int back) { return rt.token_bytes(back ? sl.ids[sl.ids.size() - back] : sl.x); };
    int lines = 0, records = 0, kept = 0;
    for (; kept < n; ++kept) {
        const View t = last(kept);
        if (t.empty()) break;
        lines += t.find('\n') != View::npos;
        records += t.find('}') != View::npos;
        if (lines >= 4 || records >= 4) break;
    }
    if (lines < 4 && records < 4) return 0;
    std::string out_text;
    for (int i = kept; i >= 0; --i) out_text.append(last(i));
    Row ex[3];
    View partial;
    if (!(lines >= 4 && recent(out_text, "\n", ex, partial)) &&
        !(records >= 4 && recent(out_text, "},", ex, partial))) return 0;
    const int64_t begin = std::max<int64_t>(0, prompt - 4096);
    std::string source;
    for (int64_t i = begin; i < prompt; ++i) {
        View t = rt.token_bytes(sl.ids[(size_t) i]);
        if (t.empty()) source.append("\n\n");
        else source.append(t);
        if (source.size() > 32768) return 0;
    }
    std::string tail;
    if (!continue_rows(source, ex, partial, tail)) return 0;
    std::vector<int32_t> ids;
    if (!rt.text_tokenizer.encode_proposal(View(tail).substr(0, 512), ids)) return 0;
    const int avail = std::min(cap - 1, (int) ids.size());
    const int k = avail >= 31 ? 31 : avail >= 15 ? 15 : avail >= 11 ? 11 : avail >= 7 ? 7 : 0;
    for (int i = 0; i < k; ++i)
        if (ids[i] < 0 || ids[i] >= rt.n_vocab || rt.token_bytes(ids[i]).empty()) return 0;
    std::copy_n(ids.begin(), k, out);
    return k;
}
}  // namespace basalt::program::serve::fields
