// src/program/grammar/json_key_guard.cpp - per-object duplicate JSON key tracking and dead-end lookahead for Guard.
#include "basalt/program/grammar/guard.hpp"

#include <algorithm>
#include <bit>
#include <cstdint>
#include <string>
#include <string_view>
#include <vector>

#include "basalt/program/json_scan.hpp"
#include "grammar_arena.hpp"
#include "grammar_pattern_set.hpp"

namespace basalt::program::grammar {

namespace {

bool is_json_ws(char c) { return c == ' ' || c == '\t' || c == '\n' || c == '\r'; }

int hex_digit(char c) {
    if (c >= '0' && c <= '9') return c - '0';
    if (c >= 'a' && c <= 'f') return c - 'a' + 10;
    if (c >= 'A' && c <= 'F') return c - 'A' + 10;
    return -1;
}

uint32_t valid_cp_count(uint32_t lo, uint32_t hi_excl) {
    if (lo >= hi_excl) return 0;
    uint32_t n = hi_excl - lo;
    const uint32_t ov_lo = (std::max)(lo, 0xD800u);
    const uint32_t ov_hi = (std::min)(hi_excl, 0xE000u);
    if (ov_hi > ov_lo) n -= ov_hi - ov_lo;
    return n;
}

}  // namespace

void Guard::JsonKeyState::reset() {
    stack.clear();
    keys.clear();
    cur_key.clear();
    mode = Mode::Idle;
    key_esc = KeyEsc::None;
    str_esc = false;
    after_comma = false;
    surr_slash = false;
    hex_left = 0;
    hex_val = 0;
    high_surr = 0;
}

bool Guard::JsonKeyState::fast_unaffected(std::string_view bytes) const {
    if (bytes.empty()) return true;
    switch (mode) {
        case Mode::Idle:
            for (char c : bytes)
                if (c == '{' || c == '"') return false;
            return true;
        case Mode::TopString:
        case Mode::ValStr:
            if (str_esc) return false;
            for (char c : bytes)
                if (c == '"' || c == '\\') return false;
            return true;
        case Mode::ValAtom:
            for (char c : bytes)
                if (c == ',' || c == '}' || c == ']' || is_json_ws(c)) return false;
            return true;
        default:
            return false;
    }
}

bool Guard::JsonKeyState::step_bytes(std::string_view bytes, bool& need_lookahead) {
    auto flush_surr = [&] {
        if (high_surr != 0) {
            json::put_utf8(cur_key, high_surr);
            high_surr = 0;
            surr_slash = false;
        }
    };
    auto pop_frame = [&] {
        if (stack.empty()) return;
        const Frame f = stack.back();
        stack.pop_back();
        if (f.is_object) keys.resize(f.key_begin);
        after_comma = false;
        mode = stack.empty() ? Mode::Idle : Mode::AfterVal;
    };

    for (char c : bytes) {
        switch (mode) {
            case Mode::Idle:
                if (c == '{') {
                    stack.push_back({(uint32_t) keys.size(), true});
                    after_comma = false;
                    mode = Mode::KeyWait;
                } else if (c == '"') {
                    str_esc = false;
                    mode = Mode::TopString;
                }
                break;

            case Mode::TopString:
                if (str_esc) str_esc = false;
                else if (c == '\\') str_esc = true;
                else if (c == '"') mode = Mode::Idle;
                break;

            case Mode::KeyWait:
                if (is_json_ws(c)) {
                    break;
                } else if (c == '"') {
                    cur_key.clear();
                    key_esc = KeyEsc::None;
                    hex_left = 0;
                    hex_val = 0;
                    high_surr = 0;
                    surr_slash = false;
                    mode = Mode::KeyStr;
                } else if (c == '}') {
                    pop_frame();
                }
                break;

            case Mode::KeyStr:
                if (key_esc == KeyEsc::Hex) {
                    const int d = hex_digit(c);
                    if (d < 0) {
                        key_esc = KeyEsc::None;
                        hex_left = 0;
                        hex_val = 0;
                        flush_surr();
                        break;
                    }
                    hex_val = (uint16_t) ((hex_val << 4) | (uint16_t) d);
                    if (--hex_left == 0) {
                        key_esc = KeyEsc::None;
                        const uint32_t v = hex_val;
                        hex_val = 0;
                        if (high_surr != 0) {
                            if (v >= 0xDC00u && v <= 0xDFFFu) {
                                const uint32_t cp =
                                    0x10000u + (((uint32_t) (high_surr - 0xD800u)) << 10) + (v - 0xDC00u);
                                high_surr = 0;
                                surr_slash = false;
                                json::put_utf8(cur_key, cp);
                            } else {
                                flush_surr();
                                if (v >= 0xD800u && v <= 0xDBFFu) high_surr = (uint16_t) v;
                                else json::put_utf8(cur_key, v);
                            }
                        } else if (v >= 0xD800u && v <= 0xDBFFu) {
                            high_surr = (uint16_t) v;
                            surr_slash = false;
                        } else {
                            json::put_utf8(cur_key, v);
                        }
                    }
                } else if (key_esc == KeyEsc::Backslash) {
                    key_esc = KeyEsc::None;
                    if (c == 'u') {
                        key_esc = KeyEsc::Hex;
                        hex_left = 4;
                        hex_val = 0;
                        surr_slash = false;
                    } else {
                        flush_surr();
                        switch (c) {
                            case 'n': cur_key += '\n'; break;
                            case 't': cur_key += '\t'; break;
                            case 'r': cur_key += '\r'; break;
                            case 'b': cur_key += '\b'; break;
                            case 'f': cur_key += '\f'; break;
                            default: cur_key += c; break;
                        }
                    }
                } else if (c == '\\') {
                    key_esc = KeyEsc::Backslash;
                    if (high_surr != 0) surr_slash = true;
                } else if (c == '"') {
                    flush_surr();
                    if (!stack.empty() && stack.back().is_object) {
                        const size_t begin = stack.back().key_begin;
                        for (size_t i = begin; i < keys.size(); ++i) {
                            if (keys[i] == cur_key) return false;
                        }
                    }
                    keys.push_back(std::move(cur_key));
                    cur_key.clear();
                    after_comma = false;
                    mode = Mode::AfterKey;
                } else {
                    flush_surr();
                    cur_key += c;
                }
                break;

            case Mode::AfterKey:
                if (c == ':') mode = Mode::ValWait;
                break;

            case Mode::ValWait:
                if (is_json_ws(c)) {
                    break;
                } else if (c == '{') {
                    stack.push_back({(uint32_t) keys.size(), true});
                    after_comma = false;
                    mode = Mode::KeyWait;
                } else if (c == '[') {
                    stack.push_back({(uint32_t) keys.size(), false});
                    after_comma = false;
                    mode = Mode::ValWait;
                } else if (c == ']') {
                    pop_frame();
                } else if (c == '"') {
                    str_esc = false;
                    mode = Mode::ValStr;
                } else {
                    mode = Mode::ValAtom;
                }
                break;

            case Mode::ValStr:
                if (str_esc) str_esc = false;
                else if (c == '\\') str_esc = true;
                else if (c == '"') mode = Mode::AfterVal;
                break;

            case Mode::ValAtom:
                if (is_json_ws(c)) {
                    mode = Mode::AfterVal;
                } else if (c == ',') {
                    if (!stack.empty() && stack.back().is_object) {
                        after_comma = true;
                        mode = Mode::KeyWait;
                    } else {
                        mode = Mode::ValWait;
                    }
                } else if (c == '}' || c == ']') {
                    pop_frame();
                }
                break;

            case Mode::AfterVal:
                if (is_json_ws(c)) {
                    break;
                } else if (c == ',') {
                    if (!stack.empty() && stack.back().is_object) {
                        after_comma = true;
                        mode = Mode::KeyWait;
                    } else {
                        mode = Mode::ValWait;
                    }
                } else if (c == '}' || c == ']') {
                    pop_frame();
                }
                break;
        }
    }

    need_lookahead = cur_seen_nonempty() && ((mode == Mode::KeyWait && after_comma) || mode == Mode::KeyStr);
    return true;
}

struct JsonKeyAccess {
    static bool mid_utf8(const GrammarState& st) { return st.active_ && st.utf8_.n_remain > 0; }

    // Finds the byte offset in `tail + bytes` where an inactive lazy GrammarState fires, or npos if it stays inactive.
    static size_t lazy_fire_offset(const GrammarState& st, std::string_view bytes, int32_t token_id,
                                   std::string& combined) {
        for (int32_t t : st.triggers_.tokens) {
            if (t == token_id) {
                combined.assign(bytes.data(), bytes.size());
                return 0;
            }
        }
        const size_t prev_tail = st.tail_.size();
        combined = st.tail_;
        combined.append(bytes.data(), bytes.size());
        size_t from = std::string::npos;
        for (const std::string& w : st.triggers_.words) {
            if (w.empty()) continue;
            const size_t lo = prev_tail >= w.size() ? prev_tail - w.size() + 1 : 0;
            const size_t p = combined.find(w, lo);
            if (p != std::string::npos) from = (std::min)(from, p);
        }
        if (st.patterns_) {
            for (size_t i = 0; i < st.patterns_->src.size(); ++i) {
                const size_t mb = st.patterns_->max_bytes[i];
                const size_t lo = mb > 0 && prev_tail >= mb - 1 ? prev_tail - (mb - 1) : 0;
                const size_t p = st.patterns_->find(i, combined, lo);
                if (p != std::string::npos) {
                    from = (std::min)(from, p);
                    break;
                }
            }
        }
        return from;
    }

    // True when `st` (positioned at post-comma KeyWait or inside KeyStr) admits at least one JSON key closing `"`
    // whose decoded string is not in the current object's seen key set.
    static bool has_fresh_key(const GrammarState& st, const Guard::JsonKeyState& jk) {
        if (!jk.cur_seen_nonempty()) return true;
        if (!st.active_ || !st.g_ || !st.arena_ || st.set_id_ == 0) return false;
        const Grammar& g = *st.g_;
        GrammarState::Arena& a = *st.arena_;
        const size_t key_begin = jk.stack.back().key_begin;
        const size_t key_end = jk.keys.size();
        const uint16_t* ascii_cls = g.ascii_classes();
        const uint32_t wide_base = g.wide_base();
        const uint32_t n_cls = g.class_count();
        const uint32_t quote_cls = ascii_cls[(unsigned char) '"'];
        const uint32_t bs_cls = ascii_cls[(unsigned char) '\\'];

        int budget = 4096;

        auto collect_prefix_info = [&](std::string_view prefix, bool& exact, std::vector<uint32_t>& next_cps) {
            exact = false;
            next_cps.clear();
            for (size_t i = key_begin; i < key_end; ++i) {
                const std::string& k = jk.keys[i];
                if (k.size() < prefix.size() || k.compare(0, prefix.size(), prefix) != 0) continue;
                if (k.size() == prefix.size()) {
                    exact = true;
                } else {
                    size_t pos = prefix.size();
                    const uint32_t cp = json::next_cp(k, pos);
                    if (std::find(next_cps.begin(), next_cps.end(), cp) == next_cps.end()) next_cps.push_back(cp);
                }
            }
        };

        std::function<bool(int32_t, std::string&, bool)> dfs_plain;
        std::function<bool(int32_t, std::string&, Guard::JsonKeyState::KeyEsc, uint8_t, uint16_t, uint16_t)> dfs_esc;

        dfs_plain = [&](int32_t set_id, std::string& prefix, bool allow_bs) -> bool {
            if (set_id == 0) return false;
            if (--budget <= 0 || a.set_has_token(set_id)) return true;
            bool exact = false;
            std::vector<uint32_t> next_cps;
            collect_prefix_info(prefix, exact, next_cps);
            if (!exact && next_cps.empty()) return true;
            if (!exact && a.set_step_cls(set_id, quote_cls) != 0) return true;

            if (next_cps.empty()) {
                for (uint32_t cls = 0; cls < n_cls; ++cls) {
                    if (a.set_step_cls(set_id, cls) == 0) continue;
                    if (cls < wide_base) {
                        const uint64_t lo = a.cls_ascii_lo[cls] & ~(1ull << (unsigned) '"');
                        const uint64_t hi = allow_bs ? a.cls_ascii_hi[cls]
                                                     : (a.cls_ascii_hi[cls] & ~(1ull << (unsigned) ('\\' - 64)));
                        if ((lo | hi) != 0) return true;
                    } else {
                        return true;
                    }
                }
                return false;
            }

            uint64_t seen_lo = 0, seen_hi = 0;
            for (uint32_t cp : next_cps) {
                if (cp < 64u) seen_lo |= 1ull << cp;
                else if (cp < 128u) seen_hi |= 1ull << (cp - 64u);
            }
            const uint64_t mask_lo = seen_lo | (1ull << (unsigned) '"');
            const uint64_t mask_hi = seen_hi | (1ull << (unsigned) ('\\' - 64));

            for (uint32_t cls = 0; cls < n_cls; ++cls) {
                if (a.set_step_cls(set_id, cls) == 0) continue;
                if (cls < wide_base) {
                    if (((a.cls_ascii_lo[cls] & ~mask_lo) | (a.cls_ascii_hi[cls] & ~mask_hi)) != 0) return true;
                } else {
                    const uint32_t lo_cp = g.class_rep(cls);
                    const uint32_t hi_excl = cls + 1 < n_cls ? g.class_rep(cls + 1) : 0x110000u;
                    uint32_t in_cls = 0;
                    for (uint32_t cp : next_cps)
                        if (cp >= lo_cp && cp < hi_excl) ++in_cls;
                    if (valid_cp_count(lo_cp, hi_excl) > in_cls) return true;
                }
            }

            const size_t saved_len = prefix.size();
            for (uint32_t cp : next_cps) {
                const int32_t ns = a.set_step_cls(set_id, g.char_class(cp));
                if (ns == 0) continue;
                json::put_utf8(prefix, cp);
                if (dfs_plain(ns, prefix, true)) {
                    prefix.resize(saved_len);
                    return true;
                }
                prefix.resize(saved_len);
            }
            if (allow_bs) {
                const int32_t bs_next = a.set_step_cls(set_id, bs_cls);
                if (bs_next != 0 && dfs_esc(bs_next, prefix, Guard::JsonKeyState::KeyEsc::Backslash, 0, 0, 0))
                    return true;
            }
            return false;
        };

        dfs_esc = [&](int32_t set_id, std::string& prefix, Guard::JsonKeyState::KeyEsc esc, uint8_t hex_left,
                      uint16_t hex_val, uint16_t high_surr) -> bool {
            if (set_id == 0) return false;
            if (--budget <= 0 || a.set_has_token(set_id)) return true;
            const size_t saved_len = prefix.size();
            if (esc == Guard::JsonKeyState::KeyEsc::Hex) {
                static constexpr char kHex[] = "0123456789abcdefABCDEF";
                // Deduplicate case-equivalent (nibble, next_set) transitions.
                int32_t seen_ns[16];
                for (int i = 0; i < 16; ++i) seen_ns[i] = -1;
                for (char hc : kHex) {
                    if (hc == '\0') break;
                    const int d = hex_digit(hc);
                    const int32_t ns = a.set_step_cls(set_id, ascii_cls[(unsigned char) hc]);
                    if (ns == 0) continue;
                    if (seen_ns[d] == ns) continue;
                    seen_ns[d] = ns;
                    const uint16_t nv = (uint16_t) ((hex_val << 4) | (uint16_t) d);
                    if (hex_left > 1) {
                        if (dfs_esc(ns, prefix, Guard::JsonKeyState::KeyEsc::Hex, (uint8_t) (hex_left - 1), nv,
                                    high_surr))
                            return true;
                    } else {
                        const uint32_t v = nv;
                        bool ok = false;
                        if (high_surr != 0) {
                            if (v >= 0xDC00u && v <= 0xDFFFu) {
                                const uint32_t cp =
                                    0x10000u + (((uint32_t) (high_surr - 0xD800u)) << 10) + (v - 0xDC00u);
                                json::put_utf8(prefix, cp);
                                ok = dfs_plain(ns, prefix, true);
                            } else {
                                json::put_utf8(prefix, high_surr);
                                if (v >= 0xD800u && v <= 0xDBFFu) {
                                    ok = dfs_esc(ns, prefix, Guard::JsonKeyState::KeyEsc::None, 0, 0, (uint16_t) v);
                                } else {
                                    json::put_utf8(prefix, v);
                                    ok = dfs_plain(ns, prefix, true);
                                }
                            }
                        } else if (v >= 0xD800u && v <= 0xDBFFu) {
                            ok = dfs_esc(ns, prefix, Guard::JsonKeyState::KeyEsc::None, 0, 0, (uint16_t) v);
                        } else {
                            json::put_utf8(prefix, v);
                            ok = dfs_plain(ns, prefix, true);
                        }
                        prefix.resize(saved_len);
                        if (ok) return true;
                    }
                }
                return false;
            }
            if (esc == Guard::JsonKeyState::KeyEsc::Backslash) {
                static constexpr char kEscs[] = "\"\\/bfnrtu";
                for (char ec : kEscs) {
                    if (ec == '\0') break;
                    const int32_t ns = a.set_step_cls(set_id, ascii_cls[(unsigned char) ec]);
                    if (ns == 0) continue;
                    bool ok = false;
                    if (ec == 'u') {
                        ok = dfs_esc(ns, prefix, Guard::JsonKeyState::KeyEsc::Hex, 4, 0, high_surr);
                    } else {
                        if (high_surr != 0) json::put_utf8(prefix, high_surr);
                        switch (ec) {
                            case 'n': prefix += '\n'; break;
                            case 't': prefix += '\t'; break;
                            case 'r': prefix += '\r'; break;
                            case 'b': prefix += '\b'; break;
                            case 'f': prefix += '\f'; break;
                            default: prefix += ec; break;
                        }
                        ok = dfs_plain(ns, prefix, true);
                    }
                    prefix.resize(saved_len);
                    if (ok) return true;
                }
                return false;
            }
            // esc == None with high_surr != 0: either '\' opens a low-surrogate escape or another byte flushes high_surr.
            const int32_t bs_next = a.set_step_cls(set_id, bs_cls);
            if (bs_next != 0 &&
                dfs_esc(bs_next, prefix, Guard::JsonKeyState::KeyEsc::Backslash, 0, 0, high_surr))
                return true;
            json::put_utf8(prefix, high_surr);
            const bool ok = dfs_plain(set_id, prefix, false);
            prefix.resize(saved_len);
            return ok;
        };

        if (jk.mode == Guard::JsonKeyState::Mode::KeyWait) {
            if (st.utf8_.n_remain != 0) return true;
            int32_t s = st.set_id_;
            int32_t after_q = a.set_step_cls(s, quote_cls);
            if (after_q == 0) {
                const std::string fp = st.forced_prefix(32);
                int32_t ws_s = s;
                for (char c : fp) {
                    if (!is_json_ws(c)) break;
                    ws_s = a.set_step_cls(ws_s, ascii_cls[(unsigned char) c]);
                    if (ws_s == 0) break;
                }
                if (ws_s != 0) after_q = a.set_step_cls(ws_s, quote_cls);
                if (after_q == 0) {
                    for (char wc : {' ', '\n', '\t', '\r'}) {
                        const int32_t ws1 = a.set_step_cls(s, ascii_cls[(unsigned char) wc]);
                        if (ws1 != 0) {
                            after_q = a.set_step_cls(ws1, quote_cls);
                            if (after_q != 0) break;
                        }
                    }
                }
            }
            if (after_q == 0) return false;
            std::string prefix;
            return dfs_plain(after_q, prefix, true);
        }

        // Mode::KeyStr
        if (st.utf8_.n_remain > 0) {
            size_t lead = jk.cur_key.size();
            while (lead > 0 && ((unsigned char) jk.cur_key[lead - 1] & 0xC0u) == 0x80u) --lead;
            if (lead > 0) --lead;
            std::string base(jk.cur_key.data(), lead);
            bool exact = false;
            std::vector<uint32_t> next_cps;
            collect_prefix_info(base, exact, next_cps);
            if (next_cps.empty()) return true;
            uint32_t rlo[2] = {}, rhi[2] = {};
            const int nr = utf8_partial_ranges(st.utf8_.value, st.utf8_.n_remain, rlo, rhi);
            for (int r = 0; r < nr; ++r) {
                const uint32_t c_start = g.char_class(rlo[r]);
                const uint32_t c_end = g.char_class(rhi[r]);
                for (uint32_t cls = c_start; cls <= c_end; ++cls) {
                    const int32_t ns = a.set_step_cls(st.set_id_, cls);
                    if (ns == 0) continue;
                    const uint32_t cls_lo = g.class_rep(cls);
                    const uint32_t cls_hi = (cls + 1 < n_cls ? g.class_rep(cls + 1) : 0x110000u) - 1u;
                    const uint32_t ov_lo = (std::max)(rlo[r], cls_lo);
                    const uint32_t ov_hi = (std::min)(rhi[r], cls_hi);
                    if (ov_lo > ov_hi) continue;
                    uint32_t in_seen = 0;
                    for (uint32_t cp : next_cps)
                        if (cp >= ov_lo && cp <= ov_hi) ++in_seen;
                    if (ov_hi - ov_lo + 1u > in_seen) return true;
                    const size_t saved_len = base.size();
                    for (uint32_t cp : next_cps) {
                        if (cp < ov_lo || cp > ov_hi) continue;
                        json::put_utf8(base, cp);
                        if (dfs_plain(ns, base, true)) return true;
                        base.resize(saved_len);
                    }
                }
            }
            return false;
        }

        std::string prefix = jk.cur_key;
        if (jk.key_esc != Guard::JsonKeyState::KeyEsc::None || jk.high_surr != 0)
            return dfs_esc(st.set_id_, prefix, jk.key_esc, jk.hex_left, jk.hex_val, jk.high_surr);
        return dfs_plain(st.set_id_, prefix, true);
    }
};

bool Guard::accept_with_keys(State& s, int32_t token, const std::string& b) const {
    if (!s.st.active()) {
        bool has_open = false, has_comma = false;
        for (char c : b) {
            if (c == '{' || c == '"') has_open = true;
            else if (c == ',') has_comma = true;
        }
        if (!has_open) return s.st.accept(b, token);
        std::string combined;
        const size_t from = JsonKeyAccess::lazy_fire_offset(s.st, b, token, combined);
        if (from == std::string::npos) return s.st.accept(b, token);
        if (!has_comma) {
            if (!s.st.accept(b, token)) return false;
            if (s.st.active()) {
                bool need_la = false;
                s.jk.step_bytes(std::string_view(combined.data() + from, combined.size() - from), need_la);
            }
            return true;
        }
        GrammarState next_st = s.st.clone();
        if (!next_st.accept(b, token)) return false;
        JsonKeyState next_jk;
        bool need_la = false;
        const std::string_view suffix(combined.data() + from, combined.size() - from);
        if (!next_jk.step_bytes(suffix, need_la)) return false;
        if (need_la && next_st.active() && !JsonKeyAccess::has_fresh_key(next_st, next_jk)) return false;
        if (!next_st.active()) next_jk.reset();
        s.st = std::move(next_st);
        s.jk = std::move(next_jk);
        return true;
    }

    if (s.jk.fast_unaffected(b)) {
        if (!s.st.accept(b, token)) return false;
        if (!s.st.active()) s.jk.reset();
        return true;
    }

    JsonKeyState next_jk = s.jk;
    bool need_la = false;
    if (!next_jk.step_bytes(b, need_la)) return false;
    if (!need_la) {
        if (!s.st.accept(b, token)) return false;
        if (!s.st.active()) next_jk.reset();
        s.jk = std::move(next_jk);
        return true;
    }

    GrammarState next_st = s.st.clone();
    if (!next_st.accept(b, token)) return false;
    if (next_st.active() && !JsonKeyAccess::has_fresh_key(next_st, next_jk)) return false;
    if (!next_st.active()) next_jk.reset();
    s.st = std::move(next_st);
    s.jk = std::move(next_jk);
    return true;
}

bool Guard::accept_header_call_with_keys(State& s, int32_t token, const std::string& b) const {
    GrammarState cs = s.st.clone();
    const std::string& hdr = pv_.vocab->bytes(pv_.block_header);
    if (!cs.accept(hdr, pv_.block_header) || !cs.accept(b, token)) return false;
    JsonKeyState next_jk = s.jk;
    bool need_la = false;
    if (!next_jk.step_bytes(hdr, need_la) || !next_jk.step_bytes(b, need_la)) return false;
    if (need_la && cs.active() && !JsonKeyAccess::has_fresh_key(cs, next_jk)) return false;
    if (!cs.active()) next_jk.reset();
    s.st = std::move(cs);
    s.jk = std::move(next_jk);
    return true;
}

void Guard::forbid_dup_keys(size_t n_words, const uint32_t*& bits) {
    const size_t n = pv_.vocab->size();
    bool copied = (bits == mask_bits_.data());
    auto forbid = [&](int32_t tok) {
        if (!copied) {
            mask_bits_.assign(bits, bits + n_words);
            bits = mask_bits_.data();
            copied = true;
        }
        mask_bits_[(size_t) tok >> 5] &= ~(1u << (unsigned) ((uint32_t) tok & 31u));
    };
    auto bit_set = [&](int32_t tok) -> bool {
        return tok >= 0 && (size_t) tok < n &&
               ((bits[(size_t) tok >> 5] >> (unsigned) ((uint32_t) tok & 31u)) & 1u) != 0u;
    };
    auto is_special = [&](int32_t tok) -> bool {
        return tok == pv_.think_open || tok == pv_.think_close || tok == pv_.block_header || tok == pv_.answer_open ||
               is_end(tok);
    };

    const bool active = state_.st.active();
    const bool header_call = state_.blocks && state_.phase == Phase::opened && state_.header_starts_call;

    auto check_token = [&](int32_t tok) {
        if (!bit_set(tok) || is_special(tok)) return;
        const std::string& b = pv_.vocab->bytes(tok);
        if (b.empty()) return;
        if (!active) {
            if (b.find('{') == std::string::npos || b.find(',') == std::string::npos) return;
            State copy = state_;
            if (!accept_with_keys(copy, tok, b)) forbid(tok);
            return;
        }
        if (state_.jk.fast_unaffected(b)) return;
        JsonKeyState next_jk = state_.jk;
        bool need_la = false;
        bool ok = next_jk.step_bytes(b, need_la);
        if (ok && need_la) {
            GrammarState next_st = state_.st.clone();
            if (next_st.accept(b, tok)) {
                ok = !next_st.active() || JsonKeyAccess::has_fresh_key(next_st, next_jk);
            } else if (header_call) {
                State copy = state_;
                ok = accept_header_call_with_keys(copy, tok, b);
            }
        } else if (!ok && header_call) {
            State copy = state_;
            ok = accept_header_call_with_keys(copy, tok, b);
        }
        if (!ok) forbid(tok);
    };

    size_t pop = 0;
    for (size_t w = 0; w < n_words; ++w) pop += (size_t) std::popcount(bits[w]);
    if (pop == 0) return;

    const bool need_all = pop <= 2048 ||
                          (active && state_.jk.mode == JsonKeyState::Mode::KeyStr && state_.jk.cur_seen_nonempty() &&
                           (state_.jk.key_esc != JsonKeyState::KeyEsc::None || state_.jk.high_surr != 0 ||
                            JsonKeyAccess::mid_utf8(state_.st)));
    if (need_all) {
        for (size_t w = 0; w < n_words; ++w) {
            uint32_t m = bits[w];
            while (m) {
                const unsigned bit = (unsigned) std::countr_zero(m);
                m &= m - 1u;
                const size_t id = (w << 5) | bit;
                if (id < n) check_token((int32_t) id);
            }
        }
        return;
    }

    if (!active || !state_.jk.cur_seen_nonempty() ||
        (state_.jk.mode != JsonKeyState::Mode::KeyWait && state_.jk.mode != JsonKeyState::Mode::KeyStr)) {
        for (int32_t tok : pv_.vocab->json_comma_tokens()) check_token(tok);
        return;
    }

    for (int32_t tok : pv_.vocab->json_key_tokens()) check_token(tok);
    if (state_.jk.mode == JsonKeyState::Mode::KeyStr) {
        const size_t key_begin = state_.jk.stack.back().key_begin;
        const size_t key_end = state_.jk.keys.size();
        const std::string& pfx = state_.jk.cur_key;
        std::vector<int32_t> prefs;
        for (size_t i = key_begin; i < key_end; ++i) {
            const std::string& k = state_.jk.keys[i];
            if (k.size() <= pfx.size() || k.compare(0, pfx.size(), pfx) != 0) continue;
            pv_.vocab->prefix_matches(std::string_view(k).substr(pfx.size()), prefs);
            for (int32_t id : prefs) check_token(id);
        }
    }
}

}  // namespace basalt::program::grammar
