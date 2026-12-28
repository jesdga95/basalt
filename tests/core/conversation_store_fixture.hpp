// tests/core/conversation_store_fixture.hpp - what the split conversation_store_test translation units share.
#pragma once

#include "basalt/core/conversation_store.hpp"
#include "basalt/models/qwen4exp/kernels/qsa.hpp"
#include "basalt/platform/clock.hpp"
#include "basalt/platform/file.hpp"
#include "basalt/platform/system.hpp"

#include <algorithm>
#include <array>
#include <atomic>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <limits>
#include <map>
#include <memory>
#include <mutex>
#include <new>
#include <random>
#include <string>
#include <thread>
#include <type_traits>
#include <vector>

namespace basalt::core {
struct ConversationStoreFixture {
    static size_t lose_read_buffers(ConversationStore& st) {
        for (auto& b : st.read_bufs_) {
            basalt::platform::DirectFile::free_aligned(b->p);
            b->p = nullptr;
        }
        return st.read_bufs_.size();
    }
    static size_t read_buffers(const ConversationStore& st) { return st.read_bufs_.size(); }
    static std::unique_lock<std::timed_mutex> hold_writer(ConversationStore& st) {
        return std::unique_lock<std::timed_mutex>(st.write_mu_);
    }
    static size_t ahead_holds(const ConversationStore& st) {
        size_t n = 0;
        for (const auto& [name, leases] : st.behind_held_)
            for (const auto& [lease, count] : leases) n += (size_t) count;
        return n;
    }
};
}  // namespace basalt::core

namespace conversation_store_test {
using namespace basalt::core;

inline std::atomic<size_t> fail_new_of{0};
inline int failures = 0;
#define CHECK(c)                                                                 \
    do {                                                                         \
        if (!(c)) {                                                              \
            std::fprintf(stderr, "FAIL %s:%d: %s\n", __FILE__, __LINE__, #c);    \
            ++failures;                                                          \
        }                                                                        \
    } while (0)

inline std::mt19937_64 rng(7);

inline void fill(CheckpointBytes& b, size_t n) {
    b.resize(n);
    for (auto& x : b) x = (uint8_t) rng();
}
inline void fill(ConversationBuffer& b, size_t n) {
    b.resize(n);
    b.visit(0, n, [](uint8_t* p, size_t c, size_t) { for (size_t i = 0; i < c; ++i) p[i] = (uint8_t) rng(); return true; });
}
inline ConversationCheckpoint state(const std::vector<int32_t>& ids, size_t len) {
    ConversationCheckpoint c;
    c.ids.assign(ids.begin(), ids.begin() + (std::ptrdiff_t) len);
    fill(c.state_a, (3u << 20) + 123);
    fill(c.state_b, 1024);
    fill(c.state_c, 12 * 3 * 512);
    fill(c.state_d, 12 * 512);
    fill(c.state_e, 12 * 4);
    return c;
}

constexpr int64_t kPage = 64, kHeads = 2, kDim = 128, kIdx = 128;

inline ConversationKv kv_layer(int64_t tokens, bool index) {
    ConversationKv k;
    k.format = 1;
    k.cells = (tokens + kPage - 1) / kPage * kPage;
    k.heads = kHeads;
    k.head_dim = kDim;
    k.page_size = kPage;
    k.idx_dim = kIdx;
    k.pooled_rows = index ? tokens / basalt::kernels::qsa_real_shapes().idx_block + 1 : 0;
    fill(k.k, (size_t) (k.cells * kHeads * kDim));
    fill(k.v, (size_t) (k.cells * kHeads * kDim));
    fill(k.k_scale, (size_t) (k.cells * kHeads * 4));
    fill(k.v_scale, (size_t) (k.cells * kHeads * 4));
    if (index) fill(k.pooled, (size_t) (k.pooled_rows * kIdx * 4));
    return k;
}

inline SavedConversation image(const std::vector<int32_t>& ids, const std::vector<size_t>& checks) {
    SavedConversation s;
    for (size_t i = 0; i < s.geometry.size(); ++i) s.geometry[i] = (int64_t) i + 1;
    s.layer_lo = 0;
    s.layer_hi = 48;
    s.live = state(ids, ids.size());
    for (size_t c : checks) s.checkpoints.push_back(state(ids, c));
    s.kv.push_back(kv_layer((int64_t) ids.size(), true));
    s.kv.push_back(kv_layer((int64_t) ids.size(), true));
    s.kv.push_back(kv_layer((int64_t) ids.size(), false));   // the draft layer: no indexer
    return s;
}

inline bool prefix_of(const ConversationBuffer& part, const ConversationBuffer& whole) {
    if (part.size() > whole.size()) return false;
    std::vector<uint8_t> a(part.size()), b(part.size());
    return part.read(a.data(), 0, a.size()) && whole.read(b.data(), 0, b.size()) && a == b;
}

inline uint64_t dir_bytes(const std::string& dir, size_t* count = nullptr) {
    std::vector<basalt::platform::DirFile> files;
    uint64_t n = 0;
    if (basalt::platform::list_files(dir, files))
        for (const auto& f : files) n += f.bytes;
    if (count) *count = files.size();
    return n;
}

inline bool same_state(const ConversationCheckpoint& a, const ConversationCheckpoint& b) {
    return a.state_a == b.state_a && a.state_b == b.state_b && a.state_c == b.state_c && a.state_d == b.state_d && a.state_e == b.state_e;
}

// the checks every cut image passes: live = the state at `at`, K/V the prefix up to it
inline void check_cut(const SavedConversation& got, const SavedConversation& src, int64_t at, const ConversationCheckpoint& want) {
    CHECK((int64_t) got.live.ids.size() == at);
    CHECK(std::equal(got.live.ids.begin(), got.live.ids.end(), src.live.ids.begin()));
    CHECK(same_state(got.live, want));
    CHECK(got.geometry == src.geometry && got.layer_lo == src.layer_lo && got.layer_hi == src.layer_hi);
    CHECK(got.kv.size() == src.kv.size());
    for (size_t i = 0; i < got.kv.size() && i < src.kv.size(); ++i) {
        const ConversationKv& k = got.kv[i];
        CHECK(k.cells == (at + kPage - 1) / kPage * kPage);
        CHECK(k.held_from == src.kv[i].held_from);   // a draft layer's held cells, or not known (-1)
        CHECK(k.k.size() == (size_t) (k.cells * kHeads * kDim) && prefix_of(k.k, src.kv[i].k));
        CHECK(k.v.size() == (size_t) (k.cells * kHeads * kDim) && prefix_of(k.v, src.kv[i].v));
        CHECK(prefix_of(k.k_scale, src.kv[i].k_scale) && prefix_of(k.v_scale, src.kv[i].v_scale));
        const int64_t rows = src.kv[i].pooled_rows > 0 ? at / basalt::kernels::qsa_real_shapes().idx_block + 1 : 0;
        CHECK(k.pooled_rows == rows && k.pooled.size() == (size_t) (rows * kIdx * 4) && prefix_of(k.pooled, src.kv[i].pooled));
    }
    // the chain: the root, then the state at the match once more when it is a checkpoint
    CHECK(!got.checkpoints.empty() && got.checkpoints.front().ids.size() == src.checkpoints.front().ids.size() &&
          same_state(got.checkpoints.front(), src.checkpoints.front()));
    if (at == (int64_t) src.live.ids.size()) {
        CHECK(got.checkpoints.size() == 1);
    } else {
        CHECK(got.checkpoints.size() == 2 && (int64_t) got.checkpoints[1].ids.size() == at &&
              same_state(got.checkpoints[1], want));
    }
}

using Src = ConversationCheckpoint::Source;

// a chat of `ids` with a checkpoint of the given source at each length
inline SavedConversation chat(const std::vector<int32_t>& ids, const std::vector<std::pair<size_t, Src>>& checks) {
    SavedConversation s = image(ids, {});
    for (const auto& c : checks) {
        s.checkpoints.push_back(state(ids, c.first));
        s.checkpoints.back().source = c.second;
    }
    return s;
}

inline void copy_state_bytes(ConversationCheckpoint& to, const ConversationCheckpoint& from) {
    to.state_a = from.state_a; to.state_b = from.state_b; to.state_c = from.state_c; to.state_d = from.state_d; to.state_e = from.state_e;
}

// state files in `dir` ("<identity>-s<key>.bcs")
inline size_t state_files(const std::string& dir) {
    std::vector<basalt::platform::DirFile> files;
    size_t n = 0;
    if (basalt::platform::list_files(dir, files))
        for (const auto& f : files) n += f.name.size() > 18 && f.name[17] == 's';
    return n;
}

inline void remove_dir(const std::string& dir) {
    std::vector<basalt::platform::DirFile> left;
    if (basalt::platform::list_files(dir, left))
        for (const auto& f : left) basalt::platform::remove_file(dir + "/" + f.name);
    basalt::platform::remove_file(dir);
}

// the K/V of `kv` read through its sink into buffers shaped like `shapes`: every byte once
inline bool read_kv(ConversationKvRead& kv, const std::vector<ConversationKv>& shapes, std::vector<ConversationKv>& out,
             std::string& err) {
    out = shapes;
    if (kv.layers() != out.size()) return false;
    std::vector<std::array<ConversationBuffer*, 5>> bufs;
    std::vector<std::vector<uint8_t>> seen(out.size() * 5);
    for (size_t i = 0; i < out.size(); ++i) {
        ConversationKv& k = out[i];
        bufs.push_back({&k.k, &k.v, &k.k_scale, &k.v_scale, &k.pooled});
        for (int b = 0; b < 5; ++b) {
            if (!bufs[i][(size_t) b]->empty()) return false;   // shapes only
            bufs[i][(size_t) b]->resize((size_t) kv.bytes(i, b));
            seen[i * 5 + (size_t) b].assign((size_t) kv.bytes(i, b), 0);
        }
    }
    std::mutex mu;
    bool once = true;
    const bool ok = kv.read([&](size_t layer, int part, uint64_t off, const uint8_t* src, uint64_t n) {
        if (layer >= out.size() || part < 0 || part >= 5) return false;
        {
            std::lock_guard<std::mutex> lk(mu);
            std::vector<uint8_t>& got = seen[layer * 5 + (size_t) part];
            if (off + n > got.size()) return false;
            for (uint64_t j = off; j < off + n; ++j) once = once && got[j]++ == 0;
        }
        return bufs[layer][(size_t) part]->visit(off, n, [&](uint8_t* q, size_t c, size_t at) {
            std::memcpy(q, src + (at - off), c);
            return true;
        });
    }, err);
    for (const auto& got : seen)
        for (uint8_t c : got) once = once && c == 1;
    return ok && once;
}

inline bool same_kv(const std::vector<ConversationKv>& a, const std::vector<ConversationKv>& b) {
    if (a.size() != b.size()) return false;
    for (size_t i = 0; i < a.size(); ++i)
        if (!(a[i].k == b[i].k && a[i].v == b[i].v && a[i].k_scale == b[i].k_scale && a[i].v_scale == b[i].v_scale &&
              a[i].pooled == b[i].pooled && a[i].cells == b[i].cells && a[i].pooled_rows == b[i].pooled_rows &&
              a[i].format == b[i].format && a[i].held_from == b[i].held_from))
            return false;
    return true;
}

// the files of `dir` of one kind: 'b' a K/V block, 's' a state, 0 a conversation
inline std::vector<std::string> files_of(const std::string& dir, char kind) {
    std::vector<basalt::platform::DirFile> files;
    std::vector<std::string> names;
    if (basalt::platform::list_files(dir, files))
        for (const auto& f : files)
            if (kind == 0 ? f.name.size() == 16 + 1 + 16 + 4 : f.name.size() == 16 + 1 + 17 + 4 && f.name[17] == kind)
                names.push_back(f.name);
    return names;
}

// the stores of these cases index pooled rows as kv_layer makes them
struct Store : ConversationStore {
    Store() { set_row_cells(basalt::kernels::qsa_real_shapes().idx_block); }
};

// conversations of every stored shape: {tokens, checkpoints, a live state of this size or the usual one}
struct Shape {
    size_t tokens;
    std::vector<size_t> checks;
    size_t state;
};
inline const Shape kShapes[] = {
    {9001, {1000}, 0},                            // the live state stored, a tail past two whole blocks
    {13001, {2048, 4096, 9500}, 0},               // stored as of its last checkpoint
    {4096, {}, (17u << 20) + 5},                  // one whole block, no tail; a live state over two write buffers
    {8191, {4096, 8191}, 0},                      // a checkpoint at the live end
    {300, {7}, 0},                                // no whole block
    {13001, {1000, 2048, 4096, 6000, 9500}, 0},   // five checkpoint boundaries
};

inline SavedConversation shaped(const Shape& c, std::vector<int32_t>& ids) {
    ids.resize(c.tokens);
    for (size_t i = 0; i < ids.size(); ++i) ids[i] = (int32_t) (i * 13 + c.tokens);
    SavedConversation img = image(ids, c.checks);
    if (c.state) fill(img.live.state_a, c.state);
    img.kv.back().held_from = c.tokens % 2 ? 37 : -1;   // the draft layer's held cells: known, or not
    return img;
}

// the prompt that continues `ids` cut at `at`
inline std::vector<int32_t> prompt_at(const std::vector<int32_t>& ids, size_t at) {
    std::vector<int32_t> p(ids.begin(), ids.begin() + (std::ptrdiff_t) at);
    p.push_back(-7);
    return p;
}

// `m` of `st` read whole and with its K/V left where it is: the same states, the same K/V through the sink, once
inline void check_kv_read(ConversationStore& st, const ConversationStore::Match& m) {
    std::string err;
    SavedConversation whole, part;
    std::unique_ptr<ConversationKvRead> kv;
    CHECK(st.load(m, whole, err));
    CHECK(st.load(m, part, err, &kv) && kv != nullptr);
    if (!kv) return;
    CHECK(part.live.ids == whole.live.ids && same_state(part.live, whole.live));
    CHECK(part.checkpoints.size() == whole.checkpoints.size());
    for (size_t i = 0; i < part.checkpoints.size() && i < whole.checkpoints.size(); ++i)
        CHECK(same_state(part.checkpoints[i], whole.checkpoints[i]));
    std::vector<ConversationKv> got;
    CHECK(read_kv(*kv, part.kv, got, err) && same_kv(got, whole.kv));
}

// bytes a source only copies out (as from a device), never in place: `budget` copies at most, then a failure
template <class Bytes>
ConversationBytes copy_only(const Bytes& b, int* budget, uint64_t* largest) {
    ConversationBytes r;
    r.size = b.size();
    r.read = [&b, budget, largest](uint64_t o, uint8_t* d, uint64_t n) {
        if (budget && (*budget)-- <= 0) return false;
        if (largest) *largest = std::max(*largest, n);
        if constexpr (std::is_same_v<Bytes, ConversationBuffer>) {
            return b.read(d, o, n);
        } else {
            std::memcpy(d, b.data() + o, n);
            return true;
        }
    };
    return r;
}

// `s` as a write reads a session: its state through readers
inline ConversationSource source(const SavedConversation& s, int* budget = nullptr, uint64_t* largest = nullptr) {
    ConversationSource r;
    r.geometry = s.geometry;
    r.layer_lo = s.layer_lo;
    r.layer_hi = s.layer_hi;
    r.adapter = s.adapter;
    r.ids = &s.live.ids;
    r.imgs = &s.live.imgs;
    for (const auto& c : s.checkpoints) r.checkpoints.push_back(&c);
    r.live = {copy_only(s.live.state_a, budget, largest), copy_only(s.live.state_b, budget, largest),
              copy_only(s.live.state_c, budget, largest), copy_only(s.live.state_d, budget, largest),
              copy_only(s.live.state_e, budget, largest)};
    for (const ConversationKv& kv : s.kv) {
        ConversationKvSource k;
        k.format = kv.format;
        k.cells = kv.cells;
        k.heads = kv.heads;
        k.head_dim = kv.head_dim;
        k.page_size = kv.page_size;
        k.pooled_rows = kv.pooled_rows;
        k.idx_dim = kv.idx_dim;
        k.held_from = kv.held_from;
        k.parts = {copy_only(kv.k, budget, largest), copy_only(kv.v, budget, largest),
                   copy_only(kv.k_scale, budget, largest), copy_only(kv.v_scale, budget, largest),
                   copy_only(kv.pooled, budget, largest)};
        r.kv.push_back(std::move(k));
    }
    return r;
}

// every file of a directory, by name
inline std::map<std::string, std::vector<uint8_t>> dir_files(const std::string& dir) {
    std::map<std::string, std::vector<uint8_t>> out;
    std::vector<basalt::platform::DirFile> files;
    if (!basalt::platform::list_files(dir, files)) return out;
    for (const auto& f : files) {
        std::vector<uint8_t>& b = out[f.name];
        b.resize((size_t) f.bytes);
        std::FILE* fp = basalt::platform::open_file_utf8(dir + "/" + f.name, "rb");
        if (!fp || std::fread(b.data(), 1, b.size(), fp) != b.size()) b.clear();
        if (fp) std::fclose(fp);
    }
    return out;
}

void the_writers_are_told_apart(const std::string& dir, uint64_t id);
void written_from_source(const std::string& dir, uint64_t id);
void rewritten_kv_not_stale(const std::string& dir, uint64_t id);
void write_ahead_limits_and_release(const std::string& dir, uint64_t id);
void write_ahead_generation_proof(const std::string& dir, uint64_t id);
void cleared_store(const std::string& dir, uint64_t id);
void failed_write_keeps_stored(const std::string& dir, uint64_t id);
void put_failure_keeps_stored(const std::string& dir, uint64_t id);
void dir_lock_fail_closed(const std::string& dir, uint64_t id);
void permanent_blockers_after_open(const std::string& dir, uint64_t id);
void index_leaves_the_loads_buffers(const std::string& dir, uint64_t id);
void index_before_name(const std::string& dir, uint64_t id);
void failed_allocation_in_load(const std::string& dir, uint64_t id);
void failed_allocation_in_writer(const std::string& dir, uint64_t id);
void stale_match(const std::string& dir, uint64_t id);
void touched_evicted_last(const std::string& dir, uint64_t id);
void written_within_budget(const std::string& dir, uint64_t id);
void queued_writes_count_against_budget(const std::string& dir, uint64_t id);
void read_held_files_count_against_budget(const std::string& dir, uint64_t id);
void refusal_releases_after_lru_trim(const std::string& dir, uint64_t id);
void same_name_again(const std::string& dir, uint64_t id);
void interrupted_write(const std::string& dir, uint64_t id);
void write_within_a_write(const std::string& dir, uint64_t id);
void ram_tier_to_store(const std::string& dir, uint64_t id);
void put_room_names_the_check(const std::string& dir, uint64_t id);
void kv_left_in_files(const std::string& dir, uint64_t id);
void kept_apart_by_adapter(const std::string& dir, uint64_t id);
void read_without_buffers(const std::string& dir, uint64_t id);
void bad_block_after_its_reader_left(const std::string& dir, uint64_t id);
void compressed_rows(const std::string& dir);
void fp16_pooled_rows(const std::string& dir);
}  // namespace conversation_store_test
