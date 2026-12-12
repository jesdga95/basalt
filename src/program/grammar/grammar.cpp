// src/program/grammar/grammar.cpp - see grammar.hpp. The vocabulary, the trigger patterns, and the grammar state's feed, accept and
// forced-text members.
#include "basalt/program/grammar/grammar.hpp"

#include "grammar_arena.hpp"
#include "grammar_pattern_set.hpp"

#include <algorithm>
#include <atomic>
#include <regex>
#include <stdexcept>

namespace basalt::program::grammar {

// --------------------------------------------------------------------------------------------- vocabulary

Vocab::Vocab(std::vector<std::string> bytes, std::vector<int32_t> end_ids)
    : bytes_(std::move(bytes)), end_ids_(std::move(end_ids)) {
    static std::atomic<uint64_t> next_id{1};
    id_ = next_id.fetch_add(1);
    struct BuildNode {
        uint32_t first_child = 0;
        uint32_t next_sibling = 0;
        int32_t first_token = -1;
        uint8_t byte = 0;
    };
    std::vector<BuildNode> build(1);
    next_token_.assign(bytes_.size(), -1);
    std::vector<uint8_t> is_end(bytes_.size(), 0);
    for (int32_t e : end_ids_) if (e >= 0 && (size_t) e < bytes_.size()) is_end[(size_t) e] = 1;
    for (size_t t = 0; t < bytes_.size(); ++t) {
        if (bytes_[t].empty() || is_end[t]) continue;
        uint32_t cur = 0;
        for (unsigned char b : bytes_[t]) {
            uint32_t c = build[cur].first_child;
            while (c != 0 && build[c].byte != b) c = build[c].next_sibling;
            if (c == 0) {
                c = (uint32_t) build.size();
                BuildNode n;
                n.byte = b;
                n.next_sibling = build[cur].first_child;
                build.push_back(n);
                build[cur].first_child = c;
            }
            cur = c;
        }
        next_token_[t] = build[cur].first_token;
        build[cur].first_token = (int32_t) t;
    }
    // Compact the trie into DFS preorder with children ordered by byte value so walks scan linearly and skip dead
    // subtrees in O(1).
    nodes_.reserve(build.size());
    nodes_.push_back({(uint32_t) build.size(), -1, 0});
    struct Frame {
        uint32_t idx;
        uint32_t depth;
        bool exit;
    };
    std::vector<Frame> stk;
    std::vector<uint32_t> kids;
    auto push_children = [&](uint32_t parent, uint32_t depth) {
        kids.clear();
        for (uint32_t c = build[parent].first_child; c != 0; c = build[c].next_sibling) kids.push_back(c);
        std::sort(kids.begin(), kids.end(), [&](uint32_t a, uint32_t b) { return build[a].byte > build[b].byte; });
        for (uint32_t c : kids) stk.push_back({c, depth, false});
    };
    push_children(0, 1);
    while (!stk.empty()) {
        const Frame f = stk.back();
        stk.pop_back();
        if (f.exit) {
            nodes_[f.idx].skip = (uint32_t) nodes_.size();
            continue;
        }
        const uint32_t flat_idx = (uint32_t) nodes_.size();
        nodes_.push_back({0, build[f.idx].first_token, (f.depth << 8) | build[f.idx].byte});
        if (f.depth > max_depth_) max_depth_ = f.depth;
        stk.push_back({flat_idx, 0, true});
        push_children(f.idx, f.depth + 1);
    }
    nodes_[0].skip = (uint32_t) nodes_.size();
}

int32_t Vocab::longest_match(std::string_view text, size_t& len) const {
    len = 0;
    if (nodes_.empty() || text.empty()) return -1;
    uint32_t cur = 0;
    int32_t best = -1;
    size_t best_len = 0;
    for (size_t pos = 0; pos < text.size(); ++pos) {
        const uint8_t target = (uint8_t) text[pos];
        const uint32_t end = nodes_[cur].skip;
        uint32_t child = 0;
        for (uint32_t c = cur + 1; c < end; c = nodes_[c].skip) {
            const uint8_t b = (uint8_t) (nodes_[c].depth_byte & 0xFFu);
            if (b == target) {
                child = c;
                break;
            }
            if (b > target) break;
        }
        if (child == 0) break;
        cur = child;
        if (nodes_[cur].first_token >= 0) {
            best = nodes_[cur].first_token;
            best_len = pos + 1;
        }
    }
    len = best_len;
    return best;
}

// --------------------------------------------------------------------------------------------- state

// Static upper bound on the byte length of any match of an unanchored ECMAScript regex.
// Returns 0 (unbounded) for anchors, word boundaries, lookarounds, backreferences, open-ended quantifiers, or
// anything exceeding kMaxBound, so the caller falls back to scanning the full tail.
static size_t pattern_max_match_bytes(std::string_view p) {
    constexpr size_t kMaxBound = 4096;
    struct Parser {
        std::string_view s;
        size_t i = 0;

        bool disj(size_t& out) {
            size_t best = 0;
            for (;;) {
                size_t cur = 0;
                if (!alt(cur)) return false;
                best = (std::max)(best, cur);
                if (i < s.size() && s[i] == '|') { ++i; continue; }
                break;
            }
            out = best;
            return true;
        }

        bool alt(size_t& out) {
            size_t total = 0;
            while (i < s.size() && s[i] != '|' && s[i] != ')') {
                size_t atom_len = 0;
                if (!atom(atom_len)) return false;
                if (!quant(atom_len)) return false;
                if (atom_len > kMaxBound - total) return false;
                total += atom_len;
            }
            out = total;
            return true;
        }

        bool atom(size_t& out) {
            const char c = s[i++];
            if (c == '^' || c == '$' || c == '*' || c == '+' || c == '?' || c == '{') return false;
            if (c == '.') { out = 1; return true; }
            if (c == '\\') {
                if (i >= s.size()) return false;
                const char e = s[i++];
                if (e == 'b' || e == 'B' || e == 'k' || (e >= '1' && e <= '9')) return false;
                if (e == '0') {
                    if (i < s.size() && s[i] >= '0' && s[i] <= '9') return false;
                    out = 1;
                    return true;
                }
                if (e == 'x') {
                    if (i + 2 > s.size()) return false;
                    for (int k = 0; k < 2; ++k) {
                        const char h = s[i++];
                        const bool hex = (h >= '0' && h <= '9') || (h >= 'a' && h <= 'f') || (h >= 'A' && h <= 'F');
                        if (!hex) return false;
                    }
                    out = 1;
                    return true;
                }
                if (e == 'u') {
                    if (i + 4 > s.size()) return false;
                    for (int k = 0; k < 4; ++k) {
                        const char h = s[i++];
                        const bool hex = (h >= '0' && h <= '9') || (h >= 'a' && h <= 'f') || (h >= 'A' && h <= 'F');
                        if (!hex) return false;
                    }
                    out = 1;
                    return true;
                }
                if (e == 'c') {
                    if (i >= s.size()) return false;
                    const char ch = s[i++];
                    if (!((ch >= 'a' && ch <= 'z') || (ch >= 'A' && ch <= 'Z'))) return false;
                    out = 1;
                    return true;
                }
                out = 1;
                return true;
            }
            if (c == '[') {
                if (i < s.size() && s[i] == '^') ++i;
                while (i < s.size() && s[i] != ']') {
                    if (s[i] == '\\') {
                        if (i + 1 >= s.size()) return false;
                        i += 2;
                        continue;
                    }
                    if (s[i] == '[' && i + 1 < s.size() && (s[i + 1] == ':' || s[i + 1] == '.' || s[i + 1] == '='))
                        return false;
                    ++i;
                }
                if (i >= s.size()) return false;
                ++i;
                out = 1;
                return true;
            }
            if (c == '(') {
                if (i < s.size() && s[i] == '?') {
                    if (i + 1 >= s.size() || s[i + 1] != ':') return false;
                    i += 2;
                }
                if (!disj(out)) return false;
                if (i >= s.size() || s[i] != ')') return false;
                ++i;
                return true;
            }
            out = 1;
            return true;
        }

        bool parse_uint(size_t& v) {
            if (i >= s.size() || s[i] < '0' || s[i] > '9') return false;
            size_t n = 0;
            while (i < s.size() && s[i] >= '0' && s[i] <= '9') {
                const size_t d = (size_t) (s[i++] - '0');
                if (n > (kMaxBound - d) / 10) return false;
                n = n * 10 + d;
            }
            v = n;
            return true;
        }

        bool quant(size_t& len) {
            if (i >= s.size()) return true;
            const char q = s[i];
            if (q == '*' || q == '+') return false;
            if (q == '?') {
                ++i;
                if (i < s.size() && s[i] == '?') ++i;
            } else if (q == '{') {
                ++i;
                size_t lo = 0, hi = 0;
                if (!parse_uint(lo)) return false;
                hi = lo;
                if (i < s.size() && s[i] == ',') {
                    ++i;
                    if (i >= s.size() || s[i] == '}') return false;
                    if (!parse_uint(hi) || hi < lo) return false;
                }
                if (i >= s.size() || s[i] != '}') return false;
                ++i;
                if (i < s.size() && s[i] == '?') ++i;
                if (hi > 0 && len > kMaxBound / hi) return false;
                len *= hi;
            } else {
                return true;
            }
            if (i < s.size() && (s[i] == '*' || s[i] == '+' || s[i] == '?' || s[i] == '{')) return false;
            return true;
        }
    };
    Parser parser{p, 0};
    size_t bound = 0;
    if (!parser.disj(bound) || parser.i != p.size()) return 0;
    return bound;
}

bool Triggers::valid(std::string& err) const {
    for (const std::string& p : patterns) {
        try {
            std::regex re(p);
        } catch (const std::regex_error& e) {
            err = "trigger pattern '" + p + "': " + e.what();
            return false;
        }
    }
    return true;
}

GrammarState::GrammarState(std::shared_ptr<const Grammar> g, Triggers triggers)
    : g_(std::move(g)), arena_(std::make_shared<Arena>(g_.get())), triggers_(std::move(triggers)) {
    size_t longest = 0;
    for (const std::string& w : triggers_.words) longest = (std::max)(longest, w.size());
    tail_keep_ = longest > 0 ? longest - 1 : 0;
    if (!triggers_.patterns.empty()) {
        std::string err;
        if (!triggers_.valid(err)) throw std::invalid_argument(err);
        auto set = std::make_shared<PatternSet>();
        for (const std::string& p : triggers_.patterns) {
            set->re.emplace_back(p);
            set->src.push_back(p);
            const size_t mb = pattern_max_match_bytes(p);
            set->max_bytes.push_back(mb);
            if (mb == 0) set->all_bounded = false;
            else set->max_keep = (std::max)(set->max_keep, mb - 1);
        }
        patterns_ = std::move(set);
    }
    reset();
}

int32_t GrammarState::root_set() const {
    std::vector<uint32_t> out;
    Arena& a = *arena_;
    uint32_t sub = g_->rule_start(g_->root());
    for (;;) {
        uint32_t s = end_of_seq(a.el(sub)) ? 0 : a.push(0, sub);
        const int32_t cid = a.closure_id(s);
        const std::vector<uint32_t>& c = a.sets[(size_t) cid];
        out.insert(out.end(), c.begin(), c.end());
        while (!end_of_seq(a.el(sub))) ++sub;
        if (a.el(sub).type == ElemType::Alt) ++sub;
        else break;
    }
    std::sort(out.begin(), out.end());
    out.erase(std::unique(out.begin(), out.end()), out.end());
    return a.intern_set(std::move(out));
}

int32_t GrammarState::word_root_set() const {
    const int32_t r = root_set();
    if (r == 0) return 0;
    Arena& a = *arena_;
    if (!a.set_has_token(r)) return r;
    std::vector<uint32_t> text;
    for (uint32_t s : a.sets[(size_t) r]) {
        if (s == 0 || !a.is_token(a.nodes[s].elem)) text.push_back(s);
    }
    return text.empty() ? 0 : a.intern_set(std::move(text));
}

void GrammarState::reset() {
    active_ = !triggers_.lazy();
    utf8_ = Utf8{};
    tail_.clear();
    pieces_.clear();
    set_id_ = root_set();
}

bool GrammarState::accepting() const {
    if (!active_) return true;
    return utf8_.n_remain == 0 && arena_ != nullptr && arena_->set_accepts(set_id_);
}

// Feeds bytes through the interned stack set. False on a byte that no stack accepts.
bool GrammarState::feed(const std::string_view& bytes, int32_t& set_id, Utf8& u) const {
    Arena& a = *arena_;
    const Grammar& g = *g_;
    const uint16_t* ascii_cls = g.ascii_classes();
    int32_t cur = set_id;
    for (unsigned char b : bytes) {
        if (u.n_remain == 0 && b < 0x80) {
            cur = a.set_step_cls(cur, ascii_cls[b]);
            if (cur == 0) return false;
            continue;
        }
        uint32_t cp;
        if (u.n_remain == 0) {
            if (b >= 0xC2 && b <= 0xDF) {
                u = {(uint32_t) (b & 0x1F), 1};
                continue;
            } else if (b >= 0xE0 && b <= 0xEF) {
                u = {(uint32_t) (b & 0x0F), 2};
                continue;
            } else if (b >= 0xF0 && b <= 0xF4) {
                u = {(uint32_t) (b & 0x07), 3};
                continue;
            } else {
                return false;
            }
        } else {
            if ((b & 0xC0) != 0x80) return false;
            if (u.n_remain == 2 && ((u.value == 0 && b < 0xA0) || (u.value == 0x0D && b >= 0xA0))) return false;
            if (u.n_remain == 3 && ((u.value == 0 && b < 0x90) || (u.value == 4 && b >= 0x90))) return false;
            u.value = (u.value << 6) | (b & 0x3F);
            if (--u.n_remain > 0) continue;
            cp = u.value;
            if (cp > 0x10FFFF || (cp >= 0xD800 && cp <= 0xDFFF)) return false;
        }
        cur = a.set_step_cls(cur, g.char_class(cp));
        if (cur == 0) return false;
    }
    if (u.n_remain > 0 && !a.partial_ok_set(cur, u.value, u.n_remain)) return false;
    set_id = cur;
    return true;
}

// Advances `set_id` over one token: a stack waiting for a token reference takes the token by id, the others read its
// bytes. False if no stack survives.
bool GrammarState::advance(int32_t& set_id, Utf8& u, std::string_view bytes, int32_t token_id) const {
    Arena& a = *arena_;
    if (set_id == 0) return false;
    if (!a.set_has_token(set_id)) return feed(bytes, set_id, u);
    std::vector<uint32_t> text, out;
    for (uint32_t s : a.sets[(size_t) set_id]) {
        if (s == 0 || !a.is_token(a.nodes[s].elem)) {
            text.push_back(s);
        } else if (token_id >= 0 && a.token_matches(a.nodes[s].elem, (uint32_t) token_id)) {
            uint32_t e = a.nodes[s].elem;
            uint32_t ns = a.nodes[s].parent;
            if (!end_of_seq(a.el(e + 1))) ns = a.push(ns, e + 1);
            const int32_t cid = a.closure_id(ns);
            const std::vector<uint32_t>& c = a.sets[(size_t) cid];
            out.insert(out.end(), c.begin(), c.end());
        }
    }
    Utf8 nu = u;
    if (!text.empty()) {
        int32_t tid = a.intern_set(std::move(text));
        if (feed(bytes, tid, nu)) {
            const std::vector<uint32_t>& survived = a.sets[(size_t) tid];
            out.insert(out.end(), survived.begin(), survived.end());
            u = nu;
        }
    }
    std::sort(out.begin(), out.end());
    out.erase(std::unique(out.begin(), out.end()), out.end());
    if (out.empty()) return false;
    set_id = a.intern_set(std::move(out));
    return true;
}

// Starts the grammar from the root and feeds it the output from `from` on (the replay of the buffered tokens when
// patterns are in use); on failure the state is unchanged.
bool GrammarState::fire(size_t from, bool by_token, int32_t token_id, std::string_view bytes) {
    int32_t st = root_set();
    Utf8 u;
    if (by_token) {
        if (!advance(st, u, bytes, token_id)) return false;
    } else if (patterns_) {
        for (const Piece& p : pieces_) {
            if (p.end <= from) continue;
            size_t b = (std::max)(p.begin, from);
            if (!advance(st, u, std::string_view(tail_).substr(b, p.end - b), p.token)) return false;
        }
    } else if (!advance(st, u, std::string_view(tail_).substr(from), -1)) {
        return false;
    }
    set_id_ = st;
    utf8_ = u;
    active_ = true;
    tail_.clear();
    pieces_.clear();
    if (arena_->set_only_empty(set_id_) && utf8_.n_remain == 0) reset();
    return true;
}

bool GrammarState::accept(std::string_view bytes, int32_t token_id) {
    if (!g_) return true;
    if (active_) {
        int32_t st = set_id_;
        Utf8 u = utf8_;
        if (!advance(st, u, bytes, token_id)) return false;
        set_id_ = st;
        utf8_ = u;
        if (triggers_.lazy() && arena_->set_only_empty(set_id_) && utf8_.n_remain == 0) reset();
        return true;
    }
    for (int32_t t : triggers_.tokens) {
        if (t == token_id) return fire(0, true, token_id, bytes);
    }
    // text trigger: look for a word or a pattern in the output so far plus this token
    const size_t prev_tail = tail_.size();
    const size_t prev_pieces = pieces_.size();
    tail_.append(bytes.data(), bytes.size());
    size_t from = std::string::npos;
    for (const std::string& w : triggers_.words) {
        if (w.empty()) continue;
        size_t lo = prev_tail >= w.size() ? prev_tail - w.size() + 1 : 0;
        size_t p = tail_.find(w, lo);
        if (p != std::string::npos) from = (std::min)(from, p);
    }
    if (patterns_) {
        pieces_.push_back({token_id, prev_tail, tail_.size()});
        for (size_t i = 0; i < patterns_->src.size(); ++i) {
            const size_t mb = patterns_->max_bytes[i];
            const size_t lo = mb > 0 && prev_tail >= mb - 1 ? prev_tail - (mb - 1) : 0;
            size_t p = patterns_->find(i, tail_, lo);
            if (p != std::string::npos) {
                from = (std::min)(from, p);
                break;
            }
        }
    }
    if (from == std::string::npos) {
        if (!patterns_) {
            if (tail_.size() > tail_keep_) tail_.erase(0, tail_.size() - tail_keep_);
        } else if (patterns_->all_bounded) {
            const size_t keep = (std::max)(tail_keep_, patterns_->max_keep);
            if (tail_.size() > keep * 2 + 256) {
                const size_t drop = tail_.size() - keep;
                tail_.erase(0, drop);
                size_t first = 0;
                while (first < pieces_.size() && pieces_[first].end <= drop) ++first;
                if (first > 0) pieces_.erase(pieces_.begin(), pieces_.begin() + (std::ptrdiff_t) first);
                for (Piece& pc : pieces_) {
                    pc.begin = pc.begin > drop ? pc.begin - drop : 0;
                    pc.end -= drop;
                }
            }
        }
        return true;
    }
    if (fire(from, false, token_id, bytes)) return true;
    tail_.resize(prev_tail);
    if (patterns_) pieces_.resize(prev_pieces);
    return false;
}

bool GrammarState::allows(std::string_view bytes, int32_t token_id) const {
    if (!g_) return true;
    if (active_) {
        int32_t st = set_id_;
        Utf8 u = utf8_;
        return advance(st, u, bytes, token_id);
    }
    GrammarState copy = *this;
    return copy.accept(bytes, token_id);
}

namespace {

// True when the character class starting at `elem` matches only one Unicode code point.
bool single_forced_cp(const Grammar& g, uint32_t elem, uint32_t& cp_out) {
    const Element* p = &g.elements()[elem];
    if (p->type != ElemType::Char) return false;
    uint32_t lo = p->value, hi = lo;
    if (p[1].type == ElemType::CharRngUpper) { hi = p[1].value; p += 2; }
    else { p += 1; }
    if (lo != hi) return false;
    const uint32_t cp = lo;
    if (cp > 0x10FFFFu || (cp >= 0xD800u && cp <= 0xDFFFu)) return false;
    while (p->type == ElemType::CharAlt) {
        uint32_t alo = p->value, ahi = alo;
        if (p[1].type == ElemType::CharRngUpper) { ahi = p[1].value; p += 2; }
        else { p += 1; }
        if (alo != cp || ahi != cp) return false;
    }
    cp_out = cp;
    return true;
}

size_t utf8_len(uint32_t cp) {
    if (cp < 0x80u) return 1;
    if (cp < 0x800u) return 2;
    if (cp < 0x10000u) return 3;
    return 4;
}

void append_utf8(std::string& out, uint32_t cp) {
    if (cp < 0x80u) {
        out.push_back((char) cp);
    } else if (cp < 0x800u) {
        out.push_back((char) (0xC0u | (cp >> 6)));
        out.push_back((char) (0x80u | (cp & 0x3Fu)));
    } else if (cp < 0x10000u) {
        out.push_back((char) (0xE0u | (cp >> 12)));
        out.push_back((char) (0x80u | ((cp >> 6) & 0x3Fu)));
        out.push_back((char) (0x80u | (cp & 0x3Fu)));
    } else {
        out.push_back((char) (0xF0u | (cp >> 18)));
        out.push_back((char) (0x80u | ((cp >> 12) & 0x3Fu)));
        out.push_back((char) (0x80u | ((cp >> 6) & 0x3Fu)));
        out.push_back((char) (0x80u | (cp & 0x3Fu)));
    }
}

}  // namespace

std::string GrammarState::forced_prefix(size_t max_bytes) const {
    if (!active_ || !g_ || !arena_ || set_id_ == 0 || utf8_.n_remain != 0 || max_bytes == 0) return {};
    Arena& a = *arena_;
    const Grammar& g = *g_;
    std::string out;
    int32_t cur = set_id_;
    while (out.size() < max_bytes) {
        if (cur == 0 || a.set_accepts(cur) || a.set_has_token(cur)) break;
        const std::vector<uint32_t>& st = a.sets[(size_t) cur];
        if (st.empty()) break;
        uint32_t cp0 = 0;
        if (!single_forced_cp(g, a.nodes[st[0]].elem, cp0)) break;
        bool same = true;
        for (size_t i = 1; i < st.size(); ++i) {
            uint32_t cp = 0;
            if (!single_forced_cp(g, a.nodes[st[i]].elem, cp) || cp != cp0) {
                same = false;
                break;
            }
        }
        if (!same) break;
        if (out.size() + utf8_len(cp0) > max_bytes) break;
        const int32_t next = a.set_step_cls(cur, g.char_class(cp0));
        if (next == 0) break;
        append_utf8(out, cp0);
        cur = next;
    }
    return out;
}

bool GrammarState::forced_token(int32_t& token_id) const {
    if (!active_ || !g_ || !arena_ || set_id_ == 0 || utf8_.n_remain != 0) return false;
    const Arena& a = *arena_;
    if (a.set_accepts(set_id_) || !a.set_has_token(set_id_)) return false;
    const std::vector<uint32_t>& st = a.sets[(size_t) set_id_];
    if (st.empty()) return false;
    uint32_t tid = 0;
    for (size_t i = 0; i < st.size(); ++i) {
        const uint32_t s = st[i];
        if (s == 0) return false;
        const Element& e = a.el(a.nodes[s].elem);
        if (e.type != ElemType::Token) return false;
        if (i == 0) tid = e.value;
        else if (e.value != tid) return false;
    }
    if (tid > 0x7FFFFFFFu) return false;
    token_id = (int32_t) tid;
    return true;
}

std::vector<std::vector<Element>> GrammarState::stack_elements() const {
    std::vector<std::vector<Element>> out;
    if (!g_ || !arena_ || set_id_ == 0) return out;
    const Arena& a = *arena_;
    for (uint32_t s : a.sets[(size_t) set_id_]) {
        std::vector<Element> st;
        for (uint32_t n = s; n != 0; n = a.nodes[n].parent) st.push_back(a.el(a.nodes[n].elem));
        std::reverse(st.begin(), st.end());
        out.push_back(std::move(st));
    }
    return out;
}

}  // namespace basalt::program::grammar
