// The disk tier of the conversation cache (conversation_store.hpp): a parked image written, matched by its live tokens
// and checkpoints, read back cut at the match (from the write queue and from the files, in a fresh store as after a
// restart; inside a K/V block, on a block's edge and in the tail), refused when a payload byte of a shared block changed
// or the identity differs, written again a turn on with only its new state, stored as of its last checkpoint when its
// live end is a reply past it, the directory kept to its budget (an image larger than the budget not written), an image
// larger than the writer's queue cap not written, and only a chat's root and last three turn-end states written (a cut
// at a state not written goes back to the nearest one before it, refcounts of a shared root kept). A read that leaves
// the K/V in its files gives the same bytes through its sink as a whole read. A conversation written from its source a
// buffer at a time (as from a session's device buffers) leaves the same files as the queued write of its image, and a
// write that fails leaves the files and the index as they were; one the budget does not hold is refused or reported,
// and the budget does not count what a read still holds open; one that fails before its entry is indexed leaves the
// copy it would replace. A match reads the entry it matched or none, and one touched is evicted last. A read buffer
// that could not be allocated is allocated again by the next read, and the conversation stays. A write asked from
// within a write on the same thread is refused instead of waiting for itself.
#include "basalt/core/conversation_store.hpp"
#include "basalt/models/qwen4exp/kernels/qsa.hpp"
#include "basalt/platform/file.hpp"
#include "basalt/platform/system.hpp"

#include <algorithm>
#include <array>
#include <atomic>
#include <chrono>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <filesystem>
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

using namespace basalt::core;

// The test's operator new: one allocation of `fail_new_of` bytes fails (0: none), or of up to kFailSlack bytes more,
// which a standard library may add to align a large block.  Its delete frees through a pointer, which the compiler
// does not pair with a new it sees.
namespace {
std::atomic<size_t> fail_new_of{0};
constexpr size_t kFailSlack = 64;
void free_new(void* p) { std::free(p); }
void (*volatile release)(void*) = free_new;
}  // namespace

void* operator new(std::size_t n) {
    size_t want = fail_new_of.load();
    if (want != 0 && n >= want && n < want + kFailSlack && fail_new_of.compare_exchange_strong(want, 0))
        throw std::bad_alloc();
    if (void* p = std::malloc(n != 0 ? n : 1)) return p;
    throw std::bad_alloc();
}
void operator delete(void* p) noexcept { release(p); }
void operator delete(void* p, std::size_t) noexcept { release(p); }

namespace {
int failures = 0;
#define CHECK(c)                                                                 \
    do {                                                                         \
        if (!(c)) {                                                              \
            std::fprintf(stderr, "FAIL %s:%d: %s\n", __FILE__, __LINE__, #c);    \
            ++failures;                                                          \
        }                                                                        \
    } while (0)

std::mt19937_64 rng(7);

void fill(CheckpointBytes& b, size_t n) {
    b.resize(n);
    for (auto& x : b) x = (uint8_t) rng();
}
void fill(ConversationBuffer& b, size_t n) {
    b.resize(n);
    b.visit(0, n, [](uint8_t* p, size_t c, size_t) { for (size_t i = 0; i < c; ++i) p[i] = (uint8_t) rng(); return true; });
}
ConversationCheckpoint state(const std::vector<int32_t>& ids, size_t len) {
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

ConversationKv kv_layer(int64_t tokens, bool index) {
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

SavedConversation image(const std::vector<int32_t>& ids, const std::vector<size_t>& checks) {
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

bool prefix_of(const ConversationBuffer& part, const ConversationBuffer& whole) {
    if (part.size() > whole.size()) return false;
    std::vector<uint8_t> a(part.size()), b(part.size());
    return part.read(a.data(), 0, a.size()) && whole.read(b.data(), 0, b.size()) && a == b;
}

uint64_t dir_bytes(const std::string& dir, size_t* count = nullptr) {
    std::vector<basalt::platform::DirFile> files;
    uint64_t n = 0;
    if (basalt::platform::list_files(dir, files))
        for (const auto& f : files) n += f.bytes;
    if (count) *count = files.size();
    return n;
}

bool same_state(const ConversationCheckpoint& a, const ConversationCheckpoint& b) {
    return a.state_a == b.state_a && a.state_b == b.state_b && a.state_c == b.state_c && a.state_d == b.state_d && a.state_e == b.state_e;
}

// the checks every cut image passes: live = the state at `at`, K/V the prefix up to it
void check_cut(const SavedConversation& got, const SavedConversation& src, int64_t at, const ConversationCheckpoint& want) {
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
SavedConversation chat(const std::vector<int32_t>& ids, const std::vector<std::pair<size_t, Src>>& checks) {
    SavedConversation s = image(ids, {});
    for (const auto& c : checks) {
        s.checkpoints.push_back(state(ids, c.first));
        s.checkpoints.back().source = c.second;
    }
    return s;
}

void copy_state_bytes(ConversationCheckpoint& to, const ConversationCheckpoint& from) {
    to.state_a = from.state_a; to.state_b = from.state_b; to.state_c = from.state_c; to.state_d = from.state_d; to.state_e = from.state_e;
}

// state files in `dir` ("<identity>-s<key>.bcs")
size_t state_files(const std::string& dir) {
    std::vector<basalt::platform::DirFile> files;
    size_t n = 0;
    if (basalt::platform::list_files(dir, files))
        for (const auto& f : files) n += f.name.size() > 18 && f.name[17] == 's';
    return n;
}

void remove_dir(const std::string& dir) {
    std::vector<basalt::platform::DirFile> left;
    if (basalt::platform::list_files(dir, left))
        for (const auto& f : left) basalt::platform::remove_file(dir + "/" + f.name);
    basalt::platform::remove_file(dir);
}

// the K/V of `kv` read through its sink into buffers shaped like `shapes`: every byte once
bool read_kv(ConversationKvRead& kv, const std::vector<ConversationKv>& shapes, std::vector<ConversationKv>& out,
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

bool same_kv(const std::vector<ConversationKv>& a, const std::vector<ConversationKv>& b) {
    if (a.size() != b.size()) return false;
    for (size_t i = 0; i < a.size(); ++i)
        if (!(a[i].k == b[i].k && a[i].v == b[i].v && a[i].k_scale == b[i].k_scale && a[i].v_scale == b[i].v_scale &&
              a[i].pooled == b[i].pooled && a[i].cells == b[i].cells && a[i].pooled_rows == b[i].pooled_rows &&
              a[i].format == b[i].format && a[i].held_from == b[i].held_from))
            return false;
    return true;
}

// the files of `dir` of one kind: 'b' a K/V block, 's' a state, 0 a conversation
std::vector<std::string> files_of(const std::string& dir, char kind) {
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
const Shape kShapes[] = {
    {9001, {1000}, 0},                            // the live state stored, a tail past two whole blocks
    {13001, {2048, 4096, 9500}, 0},               // stored as of its last checkpoint
    {4096, {}, (17u << 20) + 5},                  // one whole block, no tail; a live state over two write buffers
    {8191, {4096, 8191}, 0},                      // a checkpoint at the live end
    {300, {7}, 0},                                // no whole block
    {13001, {1000, 2048, 4096, 6000, 9500}, 0},   // only the last three turn ends' states written
};

SavedConversation shaped(const Shape& c, std::vector<int32_t>& ids) {
    ids.resize(c.tokens);
    for (size_t i = 0; i < ids.size(); ++i) ids[i] = (int32_t) (i * 13 + c.tokens);
    SavedConversation img = image(ids, c.checks);
    if (c.state) fill(img.live.state_a, c.state);
    img.kv.back().held_from = c.tokens % 2 ? 37 : -1;   // the draft layer's held cells: known, or not
    return img;
}

// the prompt that continues `ids` cut at `at`
std::vector<int32_t> prompt_at(const std::vector<int32_t>& ids, size_t at) {
    std::vector<int32_t> p(ids.begin(), ids.begin() + (std::ptrdiff_t) at);
    p.push_back(-7);
    return p;
}

// `m` of `st` read whole and with its K/V left where it is: the same states, the same K/V through the sink, once
void check_kv_read(ConversationStore& st, const ConversationStore::Match& m) {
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
ConversationSource source(const SavedConversation& s, int* budget = nullptr, uint64_t* largest = nullptr) {
    ConversationSource r;
    r.geometry = s.geometry;
    r.layer_lo = s.layer_lo;
    r.layer_hi = s.layer_hi;
    r.cvec = s.cvec;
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
std::map<std::string, std::vector<uint8_t>> dir_files(const std::string& dir) {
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
}  // namespace

// The two writers told apart by the figures: a write of a source puts the conversation on disk with no image of it in
// RAM and is a streamed write; a queued write of an image the caller captured is not, whatever it wrote.
void the_writers_are_told_apart(const std::string& dir, uint64_t id) {
    std::string err;
    std::vector<int32_t> ids, more;
    const SavedConversation streamed = shaped(kShapes[0], ids);
    const SavedConversation captured = shaped(kShapes[1], more);
    Store st;
    CHECK(st.open(dir, id, 1ull << 30, err));
    CHECK(st.write(source(streamed), err));
    CHECK(st.stats().written == 1 && st.stats().streamed == 1);
    CHECK(st.stats().streamed_bytes > 0 && st.stats().streamed_bytes == st.stats().written_bytes);
    CHECK(st.put(SavedConversation(captured), 1ull << 30));
    st.flush();
    CHECK(st.stats().written == 2 && st.stats().streamed == 1);   // an image the caller held is not a streamed write
    CHECK(st.stats().written_bytes > st.stats().streamed_bytes);
    CHECK(st.stats().whole_bytes >= st.stats().written_bytes);
    const uint64_t files = st.stats().files;
    CHECK(st.write(source(streamed), err));   // the same conversation again: written, not newly stored
    st.flush();
    CHECK(st.stats().written == 3 && st.stats().streamed == 2 && st.stats().files == files);
}

// A conversation written from its source: the files of the queued write of its image, read back the same, whole and
// with the K/V left in them; no read of the source larger than a write buffer.
void written_from_source(const std::string& dir, uint64_t id) {
    std::string err;
    for (const Shape& c : kShapes) {
        const std::string qdir = dir + "-q", ddir = dir + "-d";
        std::vector<int32_t> ids;
        const SavedConversation img = shaped(c, ids);
        {
            Store q;
            CHECK(q.open(qdir, id, 1ull << 30, err));
            CHECK(q.put(SavedConversation(img), 1ull << 30));
            q.flush();
            CHECK(q.stats().written == 1);
        }
        Store d;
        CHECK(d.open(ddir, id, 1ull << 30, err));
        uint64_t largest = 0;
        CHECK(d.write(source(img, nullptr, &largest), err));
        CHECK(largest > 0 && largest <= (8ull << 20));
        size_t deepest = 0;
        for (size_t k : c.checks) deepest = std::max(deepest, k);
        const bool trimmed = deepest >= 2 && deepest < c.tokens && c.tokens - deepest <= 4096;   // stored as of it
        CHECK(d.queued_bytes() == 0 && d.stats().written == 1);
        CHECK(d.holds(img.live.ids, img.live.imgs, img.cvec) == !trimmed);
        const auto qf = dir_files(qdir), df = dir_files(ddir);
        CHECK(!qf.empty() && qf == df);
        const std::vector<int32_t> p = prompt_at(ids, ids.size());
        {   // after a restart, beside the queued write's files
            Store restarted, baseline;
            CHECK(restarted.open(ddir, id, 1ull << 30, err) && baseline.open(qdir, id, 1ull << 30, err));
            const auto m = restarted.best(p.data(), p.size(), {}, true);
            const auto qm = baseline.best(p.data(), p.size(), {}, true);
            SavedConversation got, want;
            CHECK(m.tokens == (int64_t) (trimmed ? deepest : c.tokens) && restarted.load(m, got, err));
            CHECK(qm.tokens == m.tokens && baseline.load(qm, want, err));
            CHECK(got.live.ids == want.live.ids && same_state(got.live, want.live) && same_kv(got.kv, want.kv));
            CHECK(got.kv.size() == img.kv.size() && got.kv.back().held_from == img.kv.back().held_from);   // held_from kept
            CHECK(got.checkpoints.size() == want.checkpoints.size());
            for (size_t i = 0; i < got.checkpoints.size() && i < want.checkpoints.size(); ++i)
                CHECK(got.checkpoints[i].ids == want.checkpoints[i].ids &&
                      same_state(got.checkpoints[i], want.checkpoints[i]));
        }
        check_kv_read(d, d.best(p.data(), p.size(), {}, true));
        remove_dir(qdir);
        remove_dir(ddir);
    }
    {
        // a source that fails partway: nothing indexed, nothing left behind
        std::vector<int32_t> ids;
        const SavedConversation img = shaped(kShapes[0], ids);
        Store d;
        CHECK(d.open(dir, id, 1ull << 30, err));
        int budget = 20;
        CHECK(!d.write(source(img, &budget), err));
        CHECK(d.stats().files == 0 && dir_bytes(dir) == 0);
        CHECK(d.write(source(img), err) && d.stats().files == 1);
        remove_dir(dir);
    }
}

// A write that fails, or that the index changed under, leaves the stored copy of the conversation and what it refers
// to readable, after a restart too; a write of a conversation a read holds open replaces it where the platform lets it.
void failed_write_keeps_stored(const std::string& dir, uint64_t id) {
    std::vector<int32_t> old_ids(300);
    for (size_t i = 0; i < old_ids.size(); ++i) old_ids[i] = (int32_t) (i * 3 + 1);
    const SavedConversation old = chat(old_ids, {{old_ids.size(), ConversationCheckpoint::kTurnEnd}});
    const SavedConversation same = image(old_ids, {});
    std::vector<int32_t> longer_ids = old_ids;
    longer_ids.resize(5000, 19);
    const SavedConversation longer = chat(longer_ids, {{old_ids.size(), ConversationCheckpoint::kTurnEnd}});
    const std::vector<int32_t> prompt = prompt_at(old_ids, old_ids.size());
    std::string err;
    const auto holds_old = [&](ConversationStore& d) {
        const auto match = d.best(prompt.data(), prompt.size(), {}, true);
        SavedConversation got;
        CHECK(match.tokens == (int64_t) old_ids.size() && d.load(match, got, err));
        CHECK(same_state(got.live, old.checkpoints[0]) && same_kv(got.kv, old.kv));
    };
    {
        Store d;
        CHECK(d.open(dir, id, 1ull << 30, err));
        CHECK(d.write(source(old), err));
        const auto before = dir_files(dir);
        for (const SavedConversation* replacement : {&same, &longer}) {
            int budget = 0;
            CHECK(!d.write(source(*replacement, &budget), err));
            CHECK(d.stats().files == 1 && dir_files(dir) == before);
            holds_old(d);
        }
        // an image queued during the write changes the index: the write is refused, neither entry is lost
        std::vector<int32_t> other_ids(300, 777);
        SavedConversation other = image(other_ids, {});
        ConversationSource concurrent = source(same);
        const auto read = concurrent.kv[0].parts[0].read;
        bool queued = false;
        concurrent.kv[0].parts[0].read = [&](uint64_t off, uint8_t* dst, uint64_t n) {
            if (!queued) {
                queued = true;
                CHECK(d.put(std::move(other), 1ull << 30));
            }
            return read(off, dst, n);
        };
        CHECK(!d.write(concurrent, err) && queued);
        d.flush();
        CHECK(d.stats().files == 2);
        holds_old(d);
    }
    {
        Store d;
        CHECK(d.open(dir, id, 1ull << 30, err));
        holds_old(d);
        const auto match = d.best(prompt.data(), prompt.size(), {}, true);
        std::unique_ptr<ConversationKvRead> held;
        SavedConversation shape;
        CHECK(d.load(match, shape, err, &held) && held);
        std::vector<ConversationKv> got;
        if (d.write(source(same), err)) {   // the read goes on in the file it opened
            CHECK(held && read_kv(*held, shape.kv, got, err) && same_kv(got, old.kv));
        } else {
            held.reset();
            CHECK(d.write(source(same), err));
        }
        held.reset();
        const auto updated = d.best(prompt.data(), prompt.size(), {}, true);
        SavedConversation replacement;
        CHECK(updated.tokens == (int64_t) old_ids.size() && d.load(updated, replacement, err));
        CHECK(same_state(replacement.live, same.live) && same_kv(replacement.kv, same.kv));
        CHECK(d.stats().files == 2 && files_of(dir, 0).size() == 2 && files_of(dir, 's').empty());
    }
    remove_dir(dir);
    // what a write that was cut short left behind goes at open once it is an hour old; a newer one may be in progress
    CHECK(basalt::platform::make_dirs(dir));
    const std::string cut = "000000000000002a-0000000000000001.bcs.7.tmp";
    const std::string fresh = "000000000000002a-0000000000000002.bcs.7.tmp";
    for (const std::string& name : {cut, fresh}) {
        std::FILE* f = basalt::platform::open_file_utf8(dir + "/" + name, "wb");
        CHECK(f != nullptr);
        if (f) { std::fputc(1, f); std::fclose(f); }
    }
    {
        std::error_code ec;
        const std::string utf8 = dir + "/" + cut;
        std::filesystem::last_write_time(std::filesystem::path(std::u8string(utf8.begin(), utf8.end())),
                                         std::filesystem::file_time_type::clock::now() - std::chrono::hours(2), ec);
        CHECK(!ec);
        Store d;
        CHECK(d.open(dir, id, 1ull << 30, err));
        uint64_t bytes = 0;
        CHECK(!basalt::platform::file_size(dir + "/" + cut, bytes));
        CHECK(basalt::platform::file_size(dir + "/" + fresh, bytes));
        CHECK(d.stats().bytes == 0);
    }
    remove_dir(dir);
}

// A write's entry in the index is made before its file takes the conversation's name: an allocation that fails there
// leaves the stored copy it would replace as it was, after a restart too.
void index_before_name(const std::string& dir, uint64_t id) {
    std::string err;
    std::vector<int32_t> ids;
    const SavedConversation x = shaped(kShapes[0], ids);
    const SavedConversation y = shaped(kShapes[0], ids);   // the same tokens, other bytes: the same file name
    const std::vector<int32_t> p = prompt_at(ids, ids.size());
    const auto holds = [&](ConversationStore& st, const SavedConversation& want) {
        const auto m = st.best(p.data(), p.size(), {}, true);
        SavedConversation got;
        CHECK(m.tokens == (int64_t) ids.size() && st.load(m, got, err));
        CHECK(same_state(got.live, want.live) && same_kv(got.kv, want.kv));
    };
    {
        Store st;
        CHECK(st.open(dir, id, 1ull << 30, err));
        CHECK(st.write(source(x), err));
        fail_new_of = ids.size() * sizeof(int32_t);   // the entry's tokens
        CHECK(!st.write(source(y), err) && err == "conversation store: allocation failed");
        CHECK(fail_new_of == 0 && st.stats().written == 1);
        fail_new_of = 0;
        CHECK(st.stats().files == 1);
        holds(st, x);
    }
    Store st;
    CHECK(st.open(dir, id, 1ull << 30, err));
    holds(st, x);
    CHECK(st.write(source(y), err));
    holds(st, y);
    remove_dir(dir);
}

// A match names its entry: once the index has changed under it, a load reads that entry where it is now, and refuses
// once it has left the index, never reading the conversation that took its place.
void stale_match(const std::string& dir, uint64_t id) {
    std::string err;
    const auto ids_of = [](size_t n, int salt) {
        std::vector<int32_t> v(n);
        for (size_t i = 0; i < v.size(); ++i) v[i] = (int32_t) (i * 23 + (size_t) salt);
        return v;
    };
    const std::vector<int32_t> a_ids = ids_of(9001, 1), b_ids = ids_of(9001, 2);
    const SavedConversation b = image(b_ids, {1000});
    const auto next_turn = [](std::vector<int32_t> ids) {
        const size_t turn = ids.size();
        for (int i = 0; i < 5000; ++i) ids.push_back(11 + i);
        return image(ids, {1000, turn});
    };
    Store st;
    CHECK(st.open(dir, id, 1ull << 30, err));
    CHECK(st.put(image(a_ids, {1000}), 1ull << 30) && st.put(SavedConversation(b), 1ull << 30));
    st.flush();
    const std::vector<int32_t> p = prompt_at(b_ids, b_ids.size());
    const auto m = st.best(p.data(), p.size(), {}, true);
    CHECK(m.tokens == (int64_t) b_ids.size());
    // a's next turn takes a's place: b's moves
    CHECK(st.put(next_turn(a_ids), 1ull << 30));
    st.flush();
    SavedConversation got;
    CHECK(st.load_bytes(m) > 0 && st.load(m, got, err));
    CHECK(got.live.ids == b_ids && same_state(got.live, b.live) && same_kv(got.kv, b.kv));
    // b's next turn takes b's: the match is gone
    CHECK(st.put(next_turn(b_ids), 1ull << 30));
    st.flush();
    CHECK(st.load_bytes(m) == 0 && !st.load(m, got, err));
    CHECK(st.stats().files == 2 && st.stats().dropped == 2);
    remove_dir(dir);
}

// A match that is touched is evicted last: with the budget holding two of three conversations, the one matched and
// touched before the third is written stays, and the least recently used other goes.
void touched_evicted_last(const std::string& dir, uint64_t id) {
    std::string err;
    const auto ids_of = [](size_t n, int salt) {
        std::vector<int32_t> v(n);
        for (size_t i = 0; i < v.size(); ++i) v[i] = (int32_t) (i * 29 + (size_t) salt);
        return v;
    };
    const std::vector<int32_t> a_ids = ids_of(9001, 1), b_ids = ids_of(9001, 2), c_ids = ids_of(9001, 3);
    uint64_t three = 0;   // the bytes of all three, as the budget counts them
    {
        Store sizes;
        CHECK(sizes.open(dir + "-sizes", id, 1ull << 40, err));
        for (const auto* ids : {&a_ids, &b_ids, &c_ids}) CHECK(sizes.put(image(*ids, {1000}), 1ull << 30));
        sizes.flush();
        three = sizes.stats().bytes;
    }
    remove_dir(dir + "-sizes");
    for (const bool touched : {false, true}) {
        Store st;
        CHECK(st.open(dir, id, three - 1, err));
        CHECK(st.put(image(a_ids, {1000}), 1ull << 30));
        st.flush();
        CHECK(st.put(image(b_ids, {1000}), 1ull << 30));
        st.flush();
        const std::vector<int32_t> p = prompt_at(a_ids, a_ids.size());
        const auto m = st.best(p.data(), p.size(), {}, true);
        CHECK(m.tokens == (int64_t) a_ids.size());
        if (touched) st.touch(m);
        CHECK(st.put(image(c_ids, {1000}), 1ull << 30));
        st.flush();
        CHECK(st.stats().files == 2 && st.holds(c_ids, {}, true));
        CHECK(st.holds(a_ids, {}, true) == touched && st.holds(b_ids, {}, true) == !touched);
        remove_dir(dir);
    }
}

// A write from a source against the budget: a conversation larger than it is not begun, one its files exceed is
// written but not put in place, so it evicts nothing, and the files of a dropped conversation that a read still holds
// open do not push the one just written out.
void written_within_budget(const std::string& dir, uint64_t id) {
    std::string err;
    std::vector<int32_t> ids, other(9001);
    const SavedConversation x = shaped(kShapes[0], ids);
    for (size_t i = 0; i < other.size(); ++i) other[i] = (int32_t) (i * 5 + 2);
    const SavedConversation y = image(other, {1000});
    const uint64_t state = source(x).bytes();
    {   // what may_take() says of it: what write() then does
        Store closed, st;
        CHECK(!closed.may_take(1));
        CHECK(st.open(dir, id, state, err));
        CHECK(st.may_take(state) && !st.may_take(state + 1));
        Store wide;
        CHECK(wide.open(dir, id, 1ull << 62, err));
        CHECK(!wide.may_take(basalt::platform::disk_free_bytes(dir)));
    }
    {
        Store st;
        CHECK(st.open(dir, id, state - 1, err));
        CHECK(!st.may_take(state));
        uint64_t largest = 0;
        CHECK(!st.write(source(x, nullptr, &largest), err) && largest == 0);
        CHECK(st.stats().files == 0 && st.stats().written == 0 && dir_bytes(dir) == 0);
    }
    {
        Store st;
        CHECK(st.open(dir, id, state + 4096, err));   // its state, not the files' tables beside it
        CHECK(!st.write(source(x), err));
        const auto s = st.stats();
        CHECK(s.files == 0 && s.written == 0 && s.evicted == 0 && dir_bytes(dir) == 0);
        // what the budget held before it stays
        std::vector<int32_t> small(300);
        for (size_t i = 0; i < small.size(); ++i) small[i] = (int32_t) (i * 7 + 3);
        CHECK(st.write(source(image(small, {})), err));
        CHECK(!st.write(source(x), err));
        CHECK(st.stats().files == 1 && st.stats().evicted == 0 && st.holds(small, {}, true));
    }
    remove_dir(dir);
    uint64_t one = 0;
    {
        Store st;
        CHECK(st.open(dir, id, 1ull << 30, err));
        CHECK(st.write(source(x), err));
        one = dir_bytes(dir);
    }
    Store st;
    CHECK(st.open(dir, id, one + one / 2, err));
    const std::vector<int32_t> p = prompt_at(ids, ids.size());
    const auto m = st.best(p.data(), p.size(), {}, true);
    SavedConversation whole, part;
    std::unique_ptr<ConversationKvRead> kv;
    CHECK(m.tokens == (int64_t) ids.size() && st.load(m, whole, err) && st.load(m, part, err, &kv) && kv);
    CHECK(st.write(source(y), err));   // the budget drops x, whose files the read holds
    CHECK(st.stats().files == 1 && st.stats().evicted == 1 && dir_bytes(dir) > one);
    std::vector<ConversationKv> got;
    CHECK(kv && read_kv(*kv, part.kv, got, err) && same_kv(got, whole.kv));
    kv.reset();
    CHECK(files_of(dir, 0).size() == 1 && files_of(dir, 'b').size() == 2);
    const std::vector<int32_t> q = prompt_at(other, other.size());
    check_kv_read(st, st.best(q.data(), q.size(), {}, true));
    remove_dir(dir);
}

// A conversation queued again under the name of the file a read holds open: written, its new file stays when the read
// closes; not written, the old file goes then.  A write from a source of a conversation that is queued takes its place
// in the queue's books.  The RAM figures of a write and of a read that leaves the K/V in its files.
void same_name_again(const std::string& dir, uint64_t id) {
    std::string err;
    std::vector<int32_t> ids;
    const SavedConversation x = shaped(kShapes[0], ids);
    const std::vector<int32_t> p = prompt_at(ids, ids.size());
    for (bool fails : {false, true}) {
        Store st;
        CHECK(st.open(dir, id, 1ull << 30, err));
        CHECK(st.put(SavedConversation(x), 1ull << 30));
        st.flush();
        const auto m = st.best(p.data(), p.size(), {}, true);
        SavedConversation whole, part;
        std::unique_ptr<ConversationKvRead> kv;
        CHECK(m.tokens == (int64_t) ids.size() && st.load(m, whole, err) && st.load(m, part, err, &kv) && kv);
        const std::vector<std::string> names = files_of(dir, 0);
        CHECK(names.size() == 1);
        if (names.empty()) return;
        const std::string path = dir + "/" + names[0];
        // (a directory where the write's temporary file goes: the write of the conversation file fails)
        const std::string blocker = path + "." + std::to_string((long long) basalt::platform::process_id()) + ".tmp";
        if (fails) CHECK(basalt::platform::make_dirs(blocker));
        CHECK(st.put(SavedConversation(x), 1ull << 30));
        st.flush();
        const bool again = st.stats().files == 1;   // (not where a file open for a read cannot be replaced)
        CHECK(!(fails && again));
        std::vector<ConversationKv> got;
        CHECK(kv && read_kv(*kv, part.kv, got, err) && same_kv(got, whole.kv));
        kv.reset();
        uint64_t sz = 0;
        CHECK(basalt::platform::file_size(path, sz) == again);
        CHECK(files_of(dir, 'b').size() == (again ? 2u : 0u));
        if (again) check_kv_read(st, st.best(p.data(), p.size(), {}, true));
        if (fails) basalt::platform::remove_file(blocker);
        remove_dir(dir);
    }
    {
        Store st;
        CHECK(st.open(dir, id, 1ull << 30, err));
        CHECK(st.put(SavedConversation(x), 1ull << 30));
        CHECK(st.write(source(x), err));
        st.flush();
        CHECK(st.queued_bytes() == 0 && st.stats().files == 1 && files_of(dir, 0).size() == 1);
        const auto m = st.best(p.data(), p.size(), {}, true);
        SavedConversation got;
        CHECK(m.tokens == (int64_t) ids.size() && st.load(m, got, err));
        CHECK(same_state(got.live, x.live) && same_kv(got.kv, x.kv));
        check_kv_read(st, m);
        // a read with the K/V left in its files: the tokens three times, the state at the match three times, the read
        // buffers; a whole read takes the K/V beside them
        const uint64_t live = x.live.state_a.size() + x.live.state_b.size() + x.live.state_c.size() +
                              x.live.state_d.size() + x.live.state_e.size();
        const uint64_t cells = ids.size() + 4, rows = cells / basalt::kernels::qsa_real_shapes().idx_block + 1;
        uint64_t kv_bytes = 0;
        for (const ConversationKv& k : got.kv)
            kv_bytes += cells * (uint64_t) (2 * kHeads * kDim + 2 * kHeads * 4) +
                        (k.pooled_rows > 0 ? rows * (uint64_t) (kIdx * 4) : 0);
        const uint64_t states = (uint64_t) ids.size() * 12 + live * 3;
        CHECK(st.load_bytes(m, false) == states + (32ull << 20));
        CHECK(st.load_bytes(m) == states + kv_bytes);
        CHECK(ConversationStore::write_bytes(1000) == (10ull << 20) + 8000);
        remove_dir(dir);
    }
}

// A write from a source says how it moves, and one whose source runs out of memory partway ends as a failed write:
// nothing left behind, and the writer thread goes on, writing every block file of a conversation queued meanwhile.
void interrupted_write(const std::string& dir, uint64_t id) {
    std::string err;
    std::vector<int32_t> ids;
    const SavedConversation x = shaped(kShapes[0], ids);
    {
        Store st;
        CHECK(st.open(dir, id, 1ull << 30, err));
        for (int upto : {0, 7, 20, 45}) {
            ConversationSource src = source(x);
            int left = upto;
            const auto failing = [&left](ConversationBytes& b) {
                b.read = [read = b.read, &left](uint64_t o, uint8_t* d, uint64_t n) {
                    if (left-- <= 0) throw std::bad_alloc();
                    return read(o, d, n);
                };
            };
            for (auto& part : src.live) failing(part);
            for (auto& layer : src.kv)
                for (auto& part : layer.parts) failing(part);
            CHECK(!st.write(src, err));
            CHECK(st.stats().files == 0 && dir_bytes(dir) == 0);
        }
        CHECK(st.put(SavedConversation(x), 1ull << 30));
        int waits = 0;
        st.flush([&] { ++waits; });   // (about once a second: a write this short may end before the first)
        CHECK(st.queued_bytes() == 0 && waits < 60);
        CHECK(st.stats().written == 1 && st.write(source(x), err) && st.stats().files == 1);
        remove_dir(dir);
    }
    {
        Store st;
        CHECK(st.open(dir, id, 1ull << 30, err));
        int moved = 0;
        CHECK(st.write(source(x), err, [&] { ++moved; }) && moved > 0);
        remove_dir(dir);
    }
    // the same conversation queued while such a write fails partway: it writes every block file it refers to, the
    // ones the failed write had begun too
    for (int upto = 0; upto < 120; upto += 3) {
        Store st;
        CHECK(st.open(dir, id, 1ull << 30, err));
        ConversationSource src = source(x);
        int left = upto;
        const auto failing = [&](ConversationBytes& b) {
            b.read = [read = b.read, &left, &st, &x](uint64_t o, uint8_t* d, uint64_t n) {
                if (left-- == 0) {
                    CHECK(st.put(SavedConversation(x), 1ull << 30));
                    throw std::bad_alloc();
                }
                return read(o, d, n);
            };
        };
        for (auto& part : src.live) failing(part);
        for (auto& layer : src.kv)
            for (auto& part : layer.parts) failing(part);
        if (st.write(src, err)) {   // fewer reads than `upto`: nothing failed
            remove_dir(dir);
            break;
        }
        st.flush();
        const std::vector<int32_t> p = prompt_at(ids, ids.size());
        const auto m = st.best(p.data(), p.size(), {}, true);
        SavedConversation got;
        CHECK(m.tokens == (int64_t) ids.size() && st.load(m, got, err) && same_kv(got.kv, x.kv));
        remove_dir(dir);
    }
}

// A write() asked from the progress of a write on the same thread is refused at once instead of waiting for itself;
// the outer write goes on, and the store takes the other conversation once it is done. Another thread is not told
// that it writes.
void write_within_a_write(const std::string& dir, uint64_t id) {
    std::string err;
    std::vector<int32_t> xi, yi;
    const SavedConversation x = shaped(kShapes[0], xi), y = shaped(kShapes[3], yi);
    Store st;
    CHECK(st.open(dir, id, 1ull << 30, err));
    CHECK(!st.writing_here());
    int asked = 0;
    bool inner = true, here = false, elsewhere = true;
    CHECK(st.write(source(x), err, [&] {
        if (asked++ > 0) return;
        here = st.writing_here();
        std::string e;
        inner = st.write(source(y), e);
        CHECK(e == "conversation store: a write is in progress on this thread");
        std::thread([&] { elsewhere = st.writing_here(); }).join();
    }));
    CHECK(asked > 0 && here && !inner && !elsewhere && !st.writing_here());
    CHECK(st.holds(x.live.ids, x.live.imgs, x.cvec) && !st.holds(y.live.ids, y.live.imgs, y.cvec));
    CHECK(st.write(source(y), err) && st.stats().files == 2);
    remove_dir(dir);
}

// Conversations parked in RAM leave for the store until a condition holds: the longest parked first, one the store
// holds without a write, the others written and read back; a short one and one over the budget stay, and one whose
// write failed goes back to the cache, an idle slot's as one, with no more given up after it.
void ram_tier_to_store(const std::string& dir, uint64_t id) {
    std::string err;
    const auto ids_of = [](size_t n, int salt) {
        std::vector<int32_t> v(n);
        for (size_t i = 0; i < v.size(); ++i) v[i] = (int32_t) (i * 17 + (size_t) salt);
        return v;
    };
    const std::vector<int32_t> s_ids = ids_of(300, 1), b_ids = ids_of(9001, 2), c_ids = ids_of(9001, 3),
                               d_ids = ids_of(9001, 4), e_ids = ids_of(9001, 5);
    const SavedConversation b = image(b_ids, {1000}), c = image(c_ids, {1000});
    Store st;
    CHECK(st.open(dir, id, 1ull << 30, err));
    CHECK(st.put(SavedConversation(b), 1ull << 30));
    st.flush();
    ConversationCache cache(1ull << 30, 8);
    cache.set_spill(true);
    CHECK(cache.put(image(s_ids, {7})) && cache.put(SavedConversation(b)));
    cache.put_slot(SavedConversation(c), 4);
    CHECK(cache.put(image(d_ids, {1000})) && cache.put(image(e_ids, {1000})) && cache.size() == 5);
    const auto stored = [&](const SavedConversation& k) { return st.holds(k.live.ids, k.live.imgs, k.cvec); };
    const auto parked = [&](const std::vector<int32_t>& ids) {
        return cache.best(prompt_at(ids, ids.size()), {}, true).tokens == (int64_t) ids.size();
    };
    int asked = 0, waited = 0;
    auto moved = conversation_cache_to_store(cache, st, 4096, stored, [&] { return ++asked > 2; }, [&] { ++waited; });
    // b left without a write, c was written, then the condition held: d and e stay, and the short one before them
    CHECK(moved.admitted && moved.left == 2 && moved.written == 1 && waited > 0 &&
          moved.bytes == SavedConversation(b).bytes() + SavedConversation(c).bytes());
    CHECK(asked == 3 && cache.size() == 3 && parked(s_ids) && !parked(b_ids) && !parked(c_ids) && parked(d_ids));
    CHECK(st.stats().written == 2 && st.queued_bytes() == 0 && cache.take_spilled().empty());
    const std::vector<int32_t> p = prompt_at(c_ids, c_ids.size());
    const auto m = st.best(p.data(), p.size(), {}, true);
    SavedConversation got;
    CHECK(m.tokens == (int64_t) c_ids.size() && st.load(m, got, err));
    CHECK(same_state(got.live, c.live) && same_kv(got.kv, c.kv));
    // the write of d fails (a directory where its temporary file goes): it stays parked, and e is not given up after it
    const auto blocker_of = [&](const std::string& in, const SavedConversation& k) {
        std::string name;
        {
            Store scratch;
            CHECK(scratch.open(dir + "-name", id, 1ull << 30, err) && scratch.put(SavedConversation(k), 1ull << 30));
            scratch.flush();
            const std::vector<std::string> names = files_of(dir + "-name", 0);
            CHECK(names.size() == 1);
            if (!names.empty()) name = names[0];
        }
        remove_dir(dir + "-name");
        return in + "/" + name + "." + std::to_string((long long) basalt::platform::process_id()) + ".tmp";
    };
    const std::string blocker = blocker_of(dir, image(d_ids, {1000}));
    CHECK(basalt::platform::make_dirs(blocker));
    const size_t parked_bytes = cache.bytes();
    moved = conversation_cache_to_store(cache, st, 4096, stored, [] { return false; });
    CHECK(!moved.admitted && moved.left == 0 && moved.written == 0 && moved.bytes == 0);
    CHECK(cache.size() == 3 && cache.bytes() == parked_bytes && parked(d_ids) && parked(e_ids));
    CHECK(st.stats().written == 2 && !st.holds(d_ids, {}, true));
    basalt::platform::remove_file(blocker);
    // nothing in the way: one write per call, e first (the longest parked), then d; the short one stays whatever the
    // condition
    moved = conversation_cache_to_store(cache, st, 4096, stored, [] { return false; });
    CHECK(!moved.admitted && moved.left == 1 && moved.written == 1 && cache.size() == 2 && parked(d_ids));
    CHECK(st.holds(e_ids, {}, true) && !st.holds(d_ids, {}, true) && st.stats().written == 3);
    moved = conversation_cache_to_store(cache, st, 4096, stored, [] { return false; });
    CHECK(!moved.admitted && moved.left == 1 && moved.written == 1 && cache.size() == 1 && parked(s_ids));
    CHECK(st.holds(d_ids, {}, true) && st.stats().written == 4);
    // after its one write a call still gives up what the store holds already: f is written, e leaves without a write
    const std::vector<int32_t> f_ids = ids_of(9001, 6);
    {
        ConversationCache order(1ull << 30, 8);
        CHECK(order.put(image(f_ids, {1000})) && order.put(image(e_ids, {1000})));
        moved = conversation_cache_to_store(order, st, 4096, stored, [] { return false; });
        CHECK(moved.left == 2 && moved.written == 1 && order.size() == 0 && st.holds(f_ids, {}, true));
    }
    // an idle slot's conversation whose write fails goes back as an idle slot's
    {
        Store other;
        CHECK(other.open(dir + "-slot", id, 1ull << 30, err));
        const std::string c_blocker = blocker_of(dir + "-slot", c);
        CHECK(basalt::platform::make_dirs(c_blocker));
        ConversationCache slots(1ull << 30, 8);
        slots.put_slot(SavedConversation(c), 4);
        moved = conversation_cache_to_store(slots, other, 4096, [](const SavedConversation&) { return false; },
                                            [] { return false; });
        CHECK(moved.left == 0 && moved.written == 0 && slots.size() == 1 && slots.slot_size() == 1 &&
              slots.slot_bytes() == SavedConversation(c).bytes());
        basalt::platform::remove_file(c_blocker);
    }
    remove_dir(dir + "-slot");
    // a store whose budget is smaller than the conversation takes none of it
    Store small;
    CHECK(small.open(dir + "-small", id, SavedConversation(c).bytes() - 1, err));
    ConversationCache other(1ull << 30, 8);
    CHECK(other.put(SavedConversation(c)));
    moved = conversation_cache_to_store(other, small, 4096, [](const SavedConversation&) { return false; },
                                        [] { return false; });
    CHECK(moved.left == 0 && other.size() == 1 && small.stats().written == 0);
    remove_dir(dir + "-small");
    remove_dir(dir);
}

// A read with the K/V left in its files, or in the queued image: the same bytes through the sink as a whole read, at
// the live end and at every checkpoint.  The files read once; a sink that refuses leaves the conversation stored, a
// block that fails its hash drops it; a conversation dropped while such a read holds its files keeps them until then.
void kv_left_in_files(const std::string& dir, uint64_t id) {
    std::string err;
    for (const Shape& c : kShapes) {
        std::vector<int32_t> ids;
        const SavedConversation img = shaped(c, ids);
        Store st;
        CHECK(st.open(dir, id, 1ull << 30, err));
        CHECK(st.put(SavedConversation(img), 1ull << 30));
        const auto queued = st.best(prompt_at(ids, ids.size()).data(), ids.size() + 1, {}, true);
        CHECK(queued.tokens > 0);
        check_kv_read(st, queued);   // out of the write queue, when the writer has not reached it yet
        st.flush();
        std::vector<size_t> ends = c.checks;
        ends.push_back(c.tokens);
        for (size_t at : ends) {
            const auto m = st.best(prompt_at(ids, at).data(), at + 1, {}, true);
            if (m.tokens != (int64_t) at) continue;   // a state that is not stored
            check_kv_read(st, m);
            SavedConversation part;
            std::unique_ptr<ConversationKvRead> kv;
            const auto take = [](size_t, int, uint64_t, const uint8_t*, uint64_t) { return true; };
            CHECK(st.load(m, part, err, &kv) && kv && kv->read(take, err) && !kv->read(take, err));
        }
        remove_dir(dir);
    }
    std::vector<int32_t> ids;
    const SavedConversation x = shaped(kShapes[0], ids);
    const std::vector<int32_t> p = prompt_at(ids, ids.size());
    {
        Store st;
        CHECK(st.open(dir, id, 1ull << 30, err));
        CHECK(st.put(SavedConversation(x), 1ull << 30));
        st.flush();
        const auto m = st.best(p.data(), p.size(), {}, true);
        SavedConversation whole, part;
        std::unique_ptr<ConversationKvRead> kv;
        CHECK(m.tokens == (int64_t) ids.size() && st.load(m, whole, err) && st.load(m, part, err, &kv) && kv);
        const std::vector<std::string> xname = files_of(dir, 0);
        CHECK(xname.size() == 1 && files_of(dir, 'b').size() == 2);
        // its next turn, with K/V of its own, supersedes it while the read holds its files
        std::vector<int32_t> next = ids;
        for (int i = 0; i < 5000; ++i) next.push_back(5 + i);
        CHECK(st.put(image(next, {1000, ids.size()}), 1ull << 30));
        st.flush();
        uint64_t sz = 0;
        CHECK(st.stats().files == 1 && !xname.empty() && basalt::platform::file_size(dir + "/" + xname[0], sz));
        CHECK(files_of(dir, 'b').size() == 2 + 3);
        std::vector<ConversationKv> got;
        CHECK(kv && read_kv(*kv, part.kv, got, err) && same_kv(got, whole.kv));
        kv.reset();
        CHECK(!xname.empty() && !basalt::platform::file_size(dir + "/" + xname[0], sz));
        CHECK(files_of(dir, 0).size() == 1 && files_of(dir, 'b').size() == 3);
        remove_dir(dir);
    }
    {
        Store st;
        CHECK(st.open(dir, id, 1ull << 30, err));
        CHECK(st.put(SavedConversation(x), 1ull << 30));
        st.flush();
        const auto m = st.best(p.data(), p.size(), {}, true);
        SavedConversation part;
        std::unique_ptr<ConversationKvRead> kv;
        CHECK(st.load(m, part, err, &kv) && kv);
        CHECK(kv && !kv->read([](size_t, int, uint64_t, const uint8_t*, uint64_t) { return false; }, err));
        CHECK(st.stats().files == 1);   // the sink refused: the files are as good as they were
        check_kv_read(st, m);
        const std::vector<std::string> blocks = files_of(dir, 'b');
        std::FILE* f = blocks.empty() ? nullptr : basalt::platform::open_file_utf8(dir + "/" + blocks[0], "r+b");
        CHECK(f != nullptr);
        if (f) {
            basalt::platform::fseek64(f, 3 * 4096 + 100, SEEK_SET);
            const int ch = std::fgetc(f);
            basalt::platform::fseek64(f, 3 * 4096 + 100, SEEK_SET);
            std::fputc(ch ^ 0x33, f);
            std::fclose(f);
        }
        CHECK(st.load(m, part, err, &kv) && kv);   // the states check out; the block is read with the K/V
        std::vector<ConversationKv> got;
        CHECK(kv && !read_kv(*kv, part.kv, got, err));
        kv.reset();
        // the bad block goes, and the other one with it once nothing refers to it
        CHECK(st.stats().files == 0 && files_of(dir, 'b').empty());
        remove_dir(dir);
    }
}

namespace basalt::core {
struct ConversationStoreFixture {
    // the read buffers as an allocation that failed leaves them; how many there were
    static size_t lose_read_buffers(ConversationStore& st) {
        for (auto& b : st.read_bufs_) {
            basalt::platform::DirectFile::free_aligned(b->p);
            b->p = nullptr;
        }
        return st.read_bufs_.size();
    }
};
}  // namespace basalt::core

// A read buffer that could not be allocated is allocated again by the next read, whole or with the K/V left in its
// files, and the conversation stays stored.
void read_without_buffers(const std::string& dir, uint64_t id) {
    std::string err;
    std::vector<int32_t> ids;
    const SavedConversation x = shaped(kShapes[0], ids);
    const std::vector<int32_t> p = prompt_at(ids, ids.size());
    Store st;
    CHECK(st.open(dir, id, 1ull << 30, err));
    CHECK(st.put(SavedConversation(x), 1ull << 30));
    st.flush();
    const auto m = st.best(p.data(), p.size(), {}, true);
    SavedConversation got;
    CHECK(m.tokens == (int64_t) ids.size() && st.load(m, got, err));
    CHECK(ConversationStoreFixture::lose_read_buffers(st) > 0);
    CHECK(st.load(m, got, err) && st.stats().files == 1);
    CHECK(same_state(got.live, x.live) && same_kv(got.kv, x.kv));
    CHECK(ConversationStoreFixture::lose_read_buffers(st) > 0);
    check_kv_read(st, m);
    CHECK(st.stats().files == 1 && st.stats().dropped == 0);
    remove_dir(dir);
}

// A read with the K/V left in its files that finds a bad block after its conversation left the index (its next turn
// superseded it): the block goes, and so does another conversation that shares it.
void bad_block_after_its_reader_left(const std::string& dir, uint64_t id) {
    std::string err;
    std::vector<int32_t> ids;
    const SavedConversation x = shaped(kShapes[0], ids);
    // y: the same tokens and K/V up to its whole blocks, another tail, no checkpoint (x's next turn leaves it be)
    SavedConversation y = x;
    for (size_t i = 8500; i < y.live.ids.size(); ++i) y.live.ids[i] = -100 - (int32_t) i;
    y.checkpoints.clear();
    Store st;
    CHECK(st.open(dir, id, 1ull << 30, err));
    CHECK(st.put(SavedConversation(x), 1ull << 30));
    st.flush();
    std::vector<std::string> blocks = files_of(dir, 'b');
    std::sort(blocks.begin(), blocks.end());
    CHECK(st.put(SavedConversation(y), 1ull << 30));
    st.flush();
    std::vector<std::string> both = files_of(dir, 'b');
    std::sort(both.begin(), both.end());
    CHECK(st.stats().files == 2 && blocks.size() == 2 && both == blocks);   // y uses x's blocks
    const std::vector<int32_t> p = prompt_at(ids, ids.size()), q = prompt_at(y.live.ids, y.live.ids.size());
    const auto m = st.best(p.data(), p.size(), {}, true);
    SavedConversation part;
    std::unique_ptr<ConversationKvRead> kv;
    CHECK(m.tokens == (int64_t) ids.size() && st.load(m, part, err, &kv) && kv);
    std::vector<int32_t> next = ids;
    for (int i = 0; i < 5000; ++i) next.push_back(5 + i);
    CHECK(st.put(image(next, {1000, ids.size()}), 1ull << 30));
    st.flush();
    CHECK(st.stats().files == 2 && st.best(q.data(), q.size(), {}, true).tokens == (int64_t) y.live.ids.size());
    std::FILE* f = blocks.empty() ? nullptr : basalt::platform::open_file_utf8(dir + "/" + blocks[0], "r+b");
    CHECK(f != nullptr);
    if (f) {
        basalt::platform::fseek64(f, 3 * 4096 + 100, SEEK_SET);
        const int ch = std::fgetc(f);
        basalt::platform::fseek64(f, 3 * 4096 + 100, SEEK_SET);
        std::fputc(ch ^ 0x33, f);
        std::fclose(f);
    }
    std::vector<ConversationKv> got;
    CHECK(kv && !read_kv(*kv, part.kv, got, err));
    kv.reset();
    // left: x's next turn and its own blocks
    CHECK(st.stats().files == 1 && st.best(q.data(), q.size(), {}, true).tokens < (int64_t) y.live.ids.size());
    const std::vector<std::string> left = files_of(dir, 'b');
    CHECK(left.size() == 3);
    for (const std::string& b : blocks) CHECK(std::find(left.begin(), left.end(), b) == left.end());
    remove_dir(dir);
}

// A model with compressed caches: its layers hold rows of `page_size` cells, no scales or pooled rows, and only one
// part of running state.
void compressed_rows(const std::string& dir) {
    constexpr uint64_t kLatentRow = 1024, kKeyRow = 256;
    std::vector<int32_t> ids(9000);
    for (size_t i = 0; i < ids.size(); ++i) ids[i] = (int32_t) (i * 11 + 5);
    const auto running = [&](size_t len) {
        ConversationCheckpoint c;
        c.ids.assign(ids.begin(), ids.begin() + (std::ptrdiff_t) len);
        fill(c.state_a, 1u << 20);
        return c;
    };
    SavedConversation src;
    src.live = running(ids.size());
    src.checkpoints.push_back(running(4097));
    src.checkpoints.back().source = ConversationCheckpoint::kRoot;
    src.checkpoints.push_back(running(5000));
    for (int ratio : {1, 2, 2, 1}) {
        ConversationKv k;
        const int64_t rows = (int64_t) ids.size() / ratio + 1;
        k.page_size = ratio;
        k.cells = rows * ratio;
        fill(k.k, (size_t) rows * kLatentRow);
        fill(k.v, (size_t) rows * kKeyRow);
        src.kv.push_back(std::move(k));
    }
    const auto check_at = [&](const SavedConversation& got, int64_t at, const ConversationCheckpoint& c) {
        CHECK((int64_t) got.live.ids.size() == at);
        CHECK(got.live.state_a == c.state_a);
        CHECK(got.kv.size() == src.kv.size());
        for (size_t i = 0; i < got.kv.size() && i < src.kv.size(); ++i) {
            const int64_t r = src.kv[i].page_size, rows = (at + r - 1) / r;
            CHECK(got.kv[i].page_size == r);
            CHECK(got.kv[i].cells == rows * r);
            CHECK(got.kv[i].k.size() == (size_t) rows * kLatentRow);
            CHECK(got.kv[i].v.size() == (size_t) rows * kKeyRow);
            CHECK(prefix_of(got.kv[i].k, src.kv[i].k));
            CHECK(prefix_of(got.kv[i].v, src.kv[i].v));
        }
    };
    std::string err;
    {
        ConversationStore st;
        st.set_row_cells(1);
        CHECK(st.open(dir, 77, 1ull << 30, err));
        SavedConversation copy = src;
        CHECK(st.put(std::move(copy), 1ull << 30));
        st.flush();
        CHECK(st.stats().written == 1);
    }
    ConversationStore st;   // a restart: only the files
    st.set_row_cells(1);
    CHECK(st.open(dir, 77, 1ull << 30, err));
    std::vector<int32_t> p(ids.begin(), ids.begin() + 4200);
    p.push_back(-5);
    auto m = st.best(p.data(), p.size(), {}, true);
    CHECK(m.tokens == 4097);
    SavedConversation got;
    CHECK(st.load(m, got, err));   // odd: the last row of a ratio 2 layer is only half under the match
    check_at(got, 4097, src.checkpoints[0]);
    p.assign(ids.begin(), ids.begin() + 7000);
    p.push_back(-5);
    m = st.best(p.data(), p.size(), {}, true);
    CHECK(m.tokens == 5000);
    SavedConversation got2;
    CHECK(st.load(m, got2, err));
    check_at(got2, 5000, src.checkpoints[1]);
}

// Cell-major KV with fp16 pooled indexer rows (page_size = 1, row_cells = 4): both the queued-RAM load and a
// restart disk load cut cleanly at positions that are not multiples of row_cells.
void fp16_pooled_rows(const std::string& dir) {
    constexpr int64_t kRowBytes = 656, kPool = 4, kPoolDim = 64, kPoolRowBytes = kPoolDim * 2;
    std::vector<int32_t> ids(9001);
    for (size_t i = 0; i < ids.size(); ++i) ids[i] = (int32_t) (i * 11 + 3);
    auto running = [&](size_t len) {
        ConversationCheckpoint c;
        c.ids.assign(ids.begin(), ids.begin() + (std::ptrdiff_t) len);
        fill(c.state_a, 1u << 20);
        return c;
    };
    SavedConversation src;
    src.live = running(ids.size());
    src.checkpoints.push_back(running(4097));
    src.checkpoints.back().source = ConversationCheckpoint::kRoot;
    src.checkpoints.push_back(running(5003));
    for (int l = 0; l < 2; ++l) {
        ConversationKv k;
        k.format = 1;
        k.page_size = 1;
        k.cells = (int64_t) ids.size();
        k.pooled_rows = (int64_t) ids.size() / kPool + 1;
        k.idx_dim = kPoolDim;
        fill(k.k, (size_t) k.cells * kRowBytes);
        fill(k.pooled, (size_t) k.pooled_rows * kPoolRowBytes);
        src.kv.push_back(std::move(k));
    }
    const auto check_at = [&](const SavedConversation& got, int64_t at, const ConversationCheckpoint& c) {
        CHECK((int64_t) got.live.ids.size() == at);
        CHECK(got.live.state_a == c.state_a);
        CHECK(got.kv.size() == src.kv.size());
        const int64_t want_rows = at / kPool + 1;
        for (size_t i = 0; i < got.kv.size() && i < src.kv.size(); ++i) {
            CHECK(got.kv[i].page_size == 1);
            CHECK(got.kv[i].cells == at);
            CHECK(got.kv[i].pooled_rows == want_rows);
            CHECK(got.kv[i].k.size() == (size_t) at * kRowBytes && prefix_of(got.kv[i].k, src.kv[i].k));
            CHECK(got.kv[i].pooled.size() == (size_t) want_rows * kPoolRowBytes &&
                  prefix_of(got.kv[i].pooled, src.kv[i].pooled));
        }
    };
    std::string err;
    {
        ConversationStore st;
        st.set_row_cells(kPool);
        CHECK(st.open(dir, 88, 1ull << 30, err));
        SavedConversation copy = src;
        CHECK(st.put(std::move(copy), 1ull << 30));
        // read from the write queue before flush (exercises kv_part_bytes on fp16 pooled rows)
        std::vector<int32_t> q(ids.begin(), ids.begin() + 4500);
        q.push_back(-5);
        auto mq = st.best(q.data(), q.size(), {}, true);
        CHECK(mq.tokens == 4097);
        SavedConversation gotq;
        CHECK(st.load(mq, gotq, err));
        check_at(gotq, 4097, src.checkpoints[0]);
        st.flush();
        CHECK(st.stats().written == 1);
    }
    ConversationStore st;   // fresh store from disk
    st.set_row_cells(kPool);
    CHECK(st.open(dir, 88, 1ull << 30, err));
    std::vector<int32_t> p(ids.begin(), ids.begin() + 6000);
    p.push_back(-5);
    auto m = st.best(p.data(), p.size(), {}, true);
    CHECK(m.tokens == 5003);
    SavedConversation got;
    CHECK(st.load(m, got, err));
    check_at(got, 5003, src.checkpoints[1]);
    CHECK(st.stats().files == 1);
}

int main() {
    const std::string dir = basalt::platform::temp_dir() + "/basalt-store-test-" +
                            std::to_string((long long) basalt::platform::process_id());
    std::vector<int32_t> ids(10000);
    for (size_t i = 0; i < ids.size(); ++i) ids[i] = (int32_t) (i * 7 + 3);
    const SavedConversation src = [&] {   // its live end far past the last checkpoint
        SavedConversation c = image(ids, {2048, 4096, 5000});
        c.checkpoints[0].source = ConversationCheckpoint::kRoot;
        c.kv.back().held_from = 1234;   // the draft layer's pages hold its own cells from there
        return c;
    }();
    const uint64_t id = 42;
    {
        ConversationStore st;
        st.set_row_cells(4);
        std::string err;
        CHECK(st.open(dir, id, 1ull << 30, err));
        SavedConversation copy = src;
        CHECK(st.put(std::move(copy), 1ull << 30));
        CHECK(st.holds(src.live.ids, src.live.imgs, src.cvec));
        // a prompt past the turn checkpoint but off the live tokens: the checkpoint
        std::vector<int32_t> p(ids.begin(), ids.begin() + 9500);
        p.push_back(-5);
        auto m = st.best(p.data(), p.size(), {}, true);
        CHECK(m.tokens == 5000);
        SavedConversation got;
        CHECK(st.load(m, got, err));   // possibly still queued: out of RAM
        check_cut(got, src, 5000, src.checkpoints[2]);
        st.flush();
        CHECK(st.stats().written == 1);
        SavedConversation got2;
        CHECK(st.load(m, got2, err));   // from the files: a whole block and part of the next
        check_cut(got2, src, 5000, src.checkpoints[2]);
        // a cut on the first block's edge: its cells from one block, the pooled row past them from the next
        std::vector<int32_t> q(ids.begin(), ids.begin() + 4500);
        q.push_back(-5);
        auto m2 = st.best(q.data(), q.size(), {}, true);
        CHECK(m2.tokens == 4096);
        SavedConversation got3;
        CHECK(st.load(m2, got3, err));
        check_cut(got3, src, 4096, src.checkpoints[1]);
        // another control-vector state or another picture never matches
        CHECK(st.best(p.data(), p.size(), {}, false).tokens == 0);
        CHECK(st.best(p.data(), p.size(), {ConversationImageKey{4500, 9}}, true).tokens == 4096);
    }
    {
        // a fresh store on the same directory: the index comes from the file (as after a restart)
        ConversationStore st;
        st.set_row_cells(4);
        std::string err;
        CHECK(st.open(dir, id, 1ull << 30, err));
        CHECK(st.stats().files == 1);
        std::vector<int32_t> p = ids;
        p.push_back(1);
        auto m = st.best(p.data(), p.size(), {}, true);
        CHECK(m.tokens == 10000);
        SavedConversation got;
        CHECK(st.load(m, got, err));
        check_cut(got, src, 10000, src.live);
        // another identity sees nothing
        ConversationStore other;
        other.set_row_cells(4);
        CHECK(other.open(dir, id + 1, 1ull << 30, err));
        CHECK(other.best(p.data(), p.size(), {}, true).tokens == 0);
    }
    {
        // the same conversation a turn on, with the bytes it had: only its new state and its tail are written; its live
        // end a reply past the turn's checkpoint, it is stored as of that checkpoint
        ConversationStore st;
        st.set_row_cells(4);
        std::string err;
        CHECK(st.open(dir, id, 1ull << 30, err));
        std::vector<int32_t> ids2 = ids;
        for (int i = 0; i < 300; ++i) ids2.push_back(91 + i);
        SavedConversation next = src;
        next.live = state(ids2, ids2.size());
        next.checkpoints.push_back(state(ids2, ids.size()));
        next.checkpoints.back().state_a = src.live.state_a;   // the turn's checkpoint: the state the conversation had
        next.checkpoints.back().state_b = src.live.state_b;
        next.checkpoints.back().state_c = src.live.state_c;
        next.checkpoints.back().state_d = src.live.state_d;
        next.checkpoints.back().state_e = src.live.state_e;
        next.live.ids = ids2;
        SavedConversation longer = image(ids2, {});
        for (size_t i = 0; i < next.kv.size(); ++i) {   // the old cells' bytes, then new ones
            ConversationKv k = longer.kv[i];
            const ConversationKv& old = src.kv[i];
            k.held_from = old.held_from;   // a turn on, its draft pages hold its own cells from the same cell
            ConversationBuffer* to[5] = {&k.k, &k.v, &k.k_scale, &k.v_scale, &k.pooled};
            const ConversationBuffer* from[5] = {&old.k, &old.v, &old.k_scale, &old.v_scale, &old.pooled};
            for (int b = 0; b < 5; ++b) {
                std::vector<uint8_t> tmp(from[b]->size());
                from[b]->read(tmp.data(), 0, tmp.size());
                to[b]->visit(0, tmp.size(), [&](uint8_t* q, size_t c, size_t at) { std::memcpy(q, tmp.data() + at, c); return true; });
            }
            next.kv[i] = std::move(k);
        }
        const uint64_t before = dir_bytes(dir);
        const SavedConversation keep = next;
        CHECK(st.put(std::move(next), 1ull << 30));
        st.flush();
        const auto s = st.stats();
        CHECK(s.files == 1 && s.written == 1);
        // the turn's checkpoint and its tail; no live state, no block and no old checkpoint again
        CHECK(s.written_bytes < (uint64_t) (keep.live.state_a.size() + 3 * (2u << 20)));
        CHECK(dir_bytes(dir) < before + s.written_bytes);   // the old conversation file is gone
        std::vector<int32_t> p = ids2;
        p.push_back(1);
        auto m = st.best(p.data(), p.size(), {}, true);
        CHECK(m.tokens == (int64_t) ids.size());
        SavedConversation got;
        CHECK(st.load(m, got, err));
        for (size_t i = 0; i < got.kv.size(); ++i) CHECK(prefix_of(got.kv[i].k, keep.kv[i].k) && prefix_of(got.kv[i].pooled, keep.kv[i].pooled));
        CHECK(got.live.ids.size() == ids.size() && same_state(got.live, src.live));
        // the chain keeps the checkpoint the state came from
        CHECK(got.checkpoints.size() == 2 && got.checkpoints.back().ids.size() == ids.size() &&
              same_state(got.checkpoints.back(), src.live));
        // the old turn's prefix still reads back from the shared files
        std::vector<int32_t> q(ids.begin(), ids.begin() + 9500);
        q.push_back(-5);
        auto m2 = st.best(q.data(), q.size(), {}, true);
        CHECK(m2.tokens == 5000);
        SavedConversation got2;
        CHECK(st.load(m2, got2, err));
        check_cut(got2, src, 5000, src.checkpoints[2]);
    }
    {
        // a fresh store again: the conversation stored as of its checkpoint reads back from the checkpoint's state file
        ConversationStore st;
        st.set_row_cells(4);
        std::string err;
        CHECK(st.open(dir, id, 1ull << 30, err));
        std::vector<int32_t> p = ids;
        p.push_back(1);
        auto m = st.best(p.data(), p.size(), {}, true);
        CHECK(m.tokens == (int64_t) ids.size());
        SavedConversation got;
        CHECK(st.load(m, got, err));
        CHECK(got.live.ids.size() == ids.size() && same_state(got.live, src.live));
    }
    {
        // one changed payload byte of a shared block: the read fails, the conversation and the block go
        std::vector<basalt::platform::DirFile> files;
        CHECK(basalt::platform::list_files(dir, files));
        std::string block;
        uint64_t block_bytes = 0;
        for (const auto& f : files)
            if (f.name.size() > 18 && f.name[17] == 'b') { block = f.name; block_bytes = f.bytes; }
        CHECK(!block.empty());
        const std::string path = dir + "/" + block;
        std::FILE* f = block.empty() ? nullptr : basalt::platform::open_file_utf8(path, "r+b");
        CHECK(f != nullptr);
        if (f) {
            basalt::platform::fseek64(f, (int64_t) block_bytes - 8192, SEEK_SET);
            const int c = std::fgetc(f);
            basalt::platform::fseek64(f, (int64_t) block_bytes - 8192, SEEK_SET);
            std::fputc(c ^ 0x5a, f);
            std::fclose(f);
        }
        ConversationStore st;
        st.set_row_cells(4);
        std::string err;
        CHECK(st.open(dir, id, 1ull << 30, err));
        CHECK(st.stats().files == 1);
        std::vector<int32_t> p = ids;
        p.push_back(1);
        auto m = st.best(p.data(), p.size(), {}, true);
        CHECK(m.tokens > 0);
        SavedConversation got;
        CHECK(!st.load(m, got, err));
        CHECK(st.stats().files == 0);
        uint64_t sz = 0;
        CHECK(!basalt::platform::file_size(path, sz));
    }
    {
        // the budget: a second conversation pushes the least recently used one out
        ConversationStore st;
        st.set_row_cells(4);
        std::string err;
        SavedConversation a = src;
        const uint64_t one = a.bytes();
        CHECK(st.open(dir, id, one + one / 2, err));
        CHECK(st.put(std::move(a), 1ull << 30));
        st.flush();
        std::vector<int32_t> ids2(ids.size());
        for (size_t i = 0; i < ids2.size(); ++i) ids2[i] = (int32_t) (i * 5 + 1);
        SavedConversation b = image(ids2, {4096});
        CHECK(st.put(std::move(b), 1ull << 30));
        st.flush();
        const auto s = st.stats();
        CHECK(s.files == 1 && s.evicted == 1);
        std::vector<int32_t> p = ids2;
        p.push_back(0);
        CHECK(st.best(p.data(), p.size(), {}, true).tokens == 10000);
        // the same conversation a turn later supersedes it
        std::vector<int32_t> ids3 = ids2;
        for (int i = 0; i < 300; ++i) ids3.push_back(77);
        SavedConversation c = image(ids3, {4096, 10000});
        CHECK(st.put(std::move(c), 1ull << 30));
        st.flush();
        CHECK(st.stats().files == 1);
        p = ids3;
        p.push_back(0);
        CHECK(st.best(p.data(), p.size(), {}, true).tokens == 10000);   // as of its checkpoint, 300 tokens back
    }
    {
        // only the root and the last three turn ends are written; strides and older turn ends are not
        const std::string d2 = dir + "-keep";
        std::vector<int32_t> a(12000);
        for (size_t i = 0; i < a.size(); ++i) a[i] = (int32_t) (i * 11 + 5);
        const Src T = ConversationCheckpoint::kTurnEnd, P = ConversationCheckpoint::kPeriodic, R = ConversationCheckpoint::kRoot;
        const SavedConversation sa = chat(a, {{1000, R}, {3000, P}, {4000, T}, {5000, P}, {6000, T}, {7000, T},
                                              {8000, T}, {9000, T}, {9500, P}});
        std::string err;
        {
            ConversationStore st;
            st.set_row_cells(4);
            CHECK(st.open(d2, id, 1ull << 30, err));
            SavedConversation copy = sa;
            CHECK(st.put(std::move(copy), 1ull << 30));
            st.flush();
            CHECK(st.stats().written == 1);
            CHECK(state_files(d2) == 4);   // root 1000, turn ends 7000, 8000, 9000
            // a cut at a state that was not written goes back to the nearest one before it
            std::vector<int32_t> p(a.begin(), a.begin() + 6500);
            p.push_back(-5);
            auto m = st.best(p.data(), p.size(), {}, true);
            CHECK(m.tokens == 1000);
            SavedConversation got;
            CHECK(st.load(m, got, err));
            CHECK(got.live.ids.size() == 1000 && same_state(got.live, sa.checkpoints[0]));
            CHECK(got.kv.size() == sa.kv.size());
            for (size_t i = 0; i < got.kv.size(); ++i)
                CHECK(prefix_of(got.kv[i].k, sa.kv[i].k) && prefix_of(got.kv[i].pooled, sa.kv[i].pooled));
            // past a stride: the turn end before it, with the root beside
            p.assign(a.begin(), a.begin() + 9700);
            p.push_back(-5);
            m = st.best(p.data(), p.size(), {}, true);
            CHECK(m.tokens == 9000);
            SavedConversation g2;
            CHECK(st.load(m, g2, err));
            CHECK(same_state(g2.live, sa.checkpoints[7]));
            CHECK(g2.checkpoints.size() == 2 && g2.checkpoints[0].ids.size() == 1000 &&
                  g2.checkpoints[0].source == R && same_state(g2.checkpoints[0], sa.checkpoints[0]) &&
                  g2.checkpoints[1].source == T);
            // the live end is a reply past the last turn end: stored as of it
            p = a;
            p.push_back(-5);
            CHECK(st.best(p.data(), p.size(), {}, true).tokens == 9000);
        }
        {
            ConversationStore st;
            st.set_row_cells(4);   // after a restart the kinds come from the file
            CHECK(st.open(d2, id, 1ull << 30, err));
            std::vector<int32_t> p(a.begin(), a.begin() + 8200);
            p.push_back(-5);
            auto m = st.best(p.data(), p.size(), {}, true);
            CHECK(m.tokens == 8000);
            SavedConversation got;
            CHECK(st.load(m, got, err));
            CHECK(same_state(got.live, sa.checkpoints[6]) && got.checkpoints.size() == 2 &&
                  got.checkpoints[0].source == R && got.checkpoints[1].source == T);
        }
        remove_dir(d2);
        // two chats that share a root: its state file is shared, and stays while either chat is stored
        const std::string d3 = dir + "-share";
        std::vector<int32_t> b = a;
        for (size_t i = 1500; i < b.size(); ++i) b[i] = (int32_t) (i * 13 + 2);
        SavedConversation sb = chat(b, {{1000, R}, {7000, T}, {8000, T}, {9000, T}});
        copy_state_bytes(sb.checkpoints[0], sa.checkpoints[0]);
        {
            SavedConversation first = sa;
            ConversationStore probe;
            CHECK(probe.open(d3, id, 1ull << 30, err));
            CHECK(probe.put(std::move(first), 1ull << 30));
            probe.flush();
        }
        const uint64_t one = dir_bytes(d3);
        ConversationStore st;
        st.set_row_cells(4);
        CHECK(st.open(d3, id, one + one / 4, err));
        CHECK(st.stats().files == 1 && state_files(d3) == 4);
        CHECK(st.put(SavedConversation(sb), 1ull << 30));
        st.flush();
        CHECK(st.stats().files == 1 && st.stats().evicted == 1);   // the first chat went out of the budget
        CHECK(state_files(d3) == 4);   // its three turn ends are gone; the shared root stays with the second
        std::vector<int32_t> p(b.begin(), b.begin() + 7500);
        p.push_back(-5);
        auto m = st.best(p.data(), p.size(), {}, true);
        CHECK(m.tokens == 7000);
        SavedConversation got;
        CHECK(st.load(m, got, err));
        CHECK(same_state(got.live, sb.checkpoints[1]) && same_state(got.checkpoints[0], sa.checkpoints[0]));
        remove_dir(d3);
    }
    kv_left_in_files(dir + "-kv", id);
    written_from_source(dir + "-source", id);
    the_writers_are_told_apart(dir + "-tellers", id);
    failed_write_keeps_stored(dir + "-failed", id);
    index_before_name(dir + "-index", id);
    stale_match(dir + "-stale", id);
    touched_evicted_last(dir + "-touched", id);
    written_within_budget(dir + "-budget", id);
    same_name_again(dir + "-again", id);
    interrupted_write(dir + "-interrupted", id);
    write_within_a_write(dir + "-within", id);
    ram_tier_to_store(dir + "-tiers", id);
    read_without_buffers(dir + "-buffers", id);
    bad_block_after_its_reader_left(dir + "-reader-left", id);
    {
        // live slack 0: the reply past the last turn end is stored whole, not cut back to the checkpoint
        const std::string d0 = dir + "-slack";
        std::vector<int32_t> a(12000);
        for (size_t i = 0; i < a.size(); ++i) a[i] = (int32_t) (i * 11 + 5);
        const Src T = ConversationCheckpoint::kTurnEnd, P = ConversationCheckpoint::kPeriodic, R = ConversationCheckpoint::kRoot;
        const SavedConversation sa = chat(a, {{1000, R}, {3000, P}, {4000, T}, {5000, P}, {6000, T}, {7000, T},
                                              {8000, T}, {9000, T}, {9500, P}});
        ConversationStore st;
        st.set_row_cells(4);
        std::string err;
        CHECK(st.open(d0, id, 1ull << 30, err));
        st.set_live_slack(0);
        CHECK(st.put(SavedConversation(sa), 1ull << 30));
        std::vector<int32_t> p = a;
        p.push_back(-5);
        CHECK(st.best(p.data(), p.size(), {}, true).tokens == (int64_t) a.size());
        st.flush();
        remove_dir(d0);
    }
    {
        const std::string dir2 = dir + "-rows";
        compressed_rows(dir2);
        std::vector<basalt::platform::DirFile> rows_left;
        if (basalt::platform::list_files(dir2, rows_left))
            for (const auto& f : rows_left) basalt::platform::remove_file(dir2 + "/" + f.name);
        basalt::platform::remove_file(dir2);
    }
    {
        const std::string dir3 = dir + "-fp16pool";
        fp16_pooled_rows(dir3);
        std::vector<basalt::platform::DirFile> pool_left;
        if (basalt::platform::list_files(dir3, pool_left))
            for (const auto& f : pool_left) basalt::platform::remove_file(dir3 + "/" + f.name);
        basalt::platform::remove_file(dir3);
    }
    {
        // Stale Match::index TOCTOU: erasing an earlier entry shifts indices in entries_.
        // 1) A match on a surviving entry must still resolve to that entry (not its shifted neighbor).
        // 2) A match on a dropped/superseded entry must miss cleanly without loading or deleting its shifted neighbor.
        const std::string dir4 = dir + "-toctou";
        std::string err;
        ConversationStore st;
        st.set_row_cells(4);
        CHECK(st.open(dir4, id, 1ull << 30, err));
        auto seq = [](int32_t base, size_t n) {
            std::vector<int32_t> v(n);
            for (size_t i = 0; i < n; ++i) v[i] = base + (int32_t) i;
            return v;
        };
        const std::vector<int32_t> a = seq(10000, 500), b = seq(20000, 500), c = seq(30000, 500);
        const SavedConversation sa = chat(a, {{200, Src::kRoot}, {500, Src::kTurnEnd}}),
                                sb = chat(b, {{200, Src::kRoot}, {500, Src::kTurnEnd}}),
                                sc = chat(c, {{200, Src::kRoot}, {500, Src::kTurnEnd}});
        CHECK(st.put(SavedConversation(sa), 1ull << 30));
        CHECK(st.put(SavedConversation(sb), 1ull << 30));
        CHECK(st.put(SavedConversation(sc), 1ull << 30));
        st.flush();

        std::vector<int32_t> pa = a, pb = b;
        pa.push_back(-1);
        pb.push_back(-1);
        const auto ma = st.best(pa.data(), pa.size(), {}, true);
        const auto mb = st.best(pb.data(), pb.size(), {}, true);
        CHECK(ma.tokens == 500 && mb.tokens == 500);

        // Supersede A (drops entry 0, shifting B and C down by 1).
        std::vector<int32_t> a2 = a;
        for (int i = 0; i < 100; ++i) a2.push_back(90000 + i);
        SavedConversation sa2 = chat(a2, {{200, Src::kRoot}, {500, Src::kTurnEnd}, {600, Src::kTurnEnd}});
        CHECK(st.put(std::move(sa2), 1ull << 30));
        st.flush();

        // Surviving match B must load B (not C, which now sits at B's old index).
        SavedConversation got_b;
        CHECK(st.load_bytes(mb) > 0);
        CHECK(st.load(mb, got_b, err));
        CHECK(got_b.live.ids == b && same_state(got_b.live, sb.checkpoints[1]));

        // Stale match A (superseded) must return false without loading B or deleting B from disk.
        const size_t dropped_before = st.stats().dropped;
        SavedConversation got_a;
        CHECK(st.load_bytes(ma) == 0);
        CHECK(!st.load(ma, got_a, err));
        CHECK(st.stats().dropped == dropped_before);

        // Also test mismatched-length neighbor: load() must not hit "no state at the match" and delete the neighbor.
        const std::vector<int32_t> d = seq(40000, 520), e = seq(50000, 700);
        const SavedConversation sd = chat(d, {{200, Src::kRoot}, {520, Src::kTurnEnd}}),
                                se = chat(e, {{300, Src::kRoot}, {700, Src::kTurnEnd}});
        CHECK(st.put(SavedConversation(sd), 1ull << 30));
        CHECK(st.put(SavedConversation(se), 1ull << 30));
        st.flush();
        std::vector<int32_t> pd = d, pe = e;
        pd.push_back(-1);
        pe.push_back(-1);
        const auto md = st.best(pd.data(), pd.size(), {}, true);
        CHECK(md.tokens == 520);
        std::vector<int32_t> d2 = d;
        for (int i = 0; i < 80; ++i) d2.push_back(95000 + i);
        CHECK(st.put(chat(d2, {{200, Src::kRoot}, {520, Src::kTurnEnd}, {600, Src::kTurnEnd}}), 1ull << 30));
        st.flush();
        const size_t dropped_before2 = st.stats().dropped;
        SavedConversation got_d;
        CHECK(!st.load(md, got_d, err));
        CHECK(st.stats().dropped == dropped_before2);
        const auto me = st.best(pe.data(), pe.size(), {}, true);
        SavedConversation got_e;
        CHECK(me.tokens == 700 && st.load(me, got_e, err) && got_e.live.ids == e);
        remove_dir(dir4);
    }
    {
        // Hybrid pooled-only (ratio=128) + per-position (k/v, no pooled rows) layout:
        // verifies multi-block writes, cuts on exact 4096-cell block boundaries, queued & reopened loads.
        const std::string dir5 = dir + "-hybrid";
        remove_dir(dir5);
        constexpr int64_t kRatio = 128, kHcaRow = 528, kDsaRow = 592, kIdxRow = 72;
        std::vector<int32_t> hids(13000);   // > 8192 + kLiveSlack (4096) so the live tail is stored too
        for (size_t i = 0; i < hids.size(); ++i) hids[i] = (int32_t) (i * 31 + 7);
        SavedConversation hsrc;
        hsrc.live = state(hids, hids.size());
        for (size_t ck : {size_t(2048), size_t(4096), size_t(5000), size_t(8192)})
            hsrc.checkpoints.push_back(state(hids, ck));
        hsrc.checkpoints[0].source = ConversationCheckpoint::kRoot;
        // Layer 0: HCA compressed cache (pooled-only, k/v empty)
        {
            ConversationKv k;
            k.format = 1;
            k.page_size = 1;
            k.cells = (int64_t) hids.size();
            k.heads = 1;
            k.head_dim = 512;
            k.idx_dim = 512;
            k.pooled_rows = k.cells / kRatio + 1;
            fill(k.pooled, (size_t) (k.pooled_rows * kHcaRow));
            hsrc.kv.push_back(std::move(k));
        }
        // Layer 1: DSA latent + indexer cache (k/v per position, pooled_rows = 0)
        {
            ConversationKv k;
            k.format = 1;
            k.page_size = 1;
            k.cells = (int64_t) hids.size();
            k.heads = 1;
            k.head_dim = 576;
            k.idx_dim = 128;
            k.pooled_rows = 0;
            fill(k.k, (size_t) (k.cells * kDsaRow));
            fill(k.v, (size_t) (k.cells * kIdxRow));
            hsrc.kv.push_back(std::move(k));
        }
        auto check_hybrid = [&](const SavedConversation& got, int64_t at, const ConversationCheckpoint& want) {
            CHECK((int64_t) got.live.ids.size() == at && same_state(got.live, want));
            CHECK(got.kv.size() == 2);
            if (got.kv.size() != 2) return;
            const ConversationKv& hca = got.kv[0];
            const int64_t rows = at / kRatio + 1;
            CHECK(hca.format == 1 && hca.page_size == 1 && hca.cells == at && hca.pooled_rows == rows);
            CHECK(hca.k.size() == 0 && hca.v.size() == 0 && hca.pooled.size() == (size_t) (rows * kHcaRow));
            CHECK(prefix_of(hca.pooled, hsrc.kv[0].pooled));
            const ConversationKv& dsa = got.kv[1];
            CHECK(dsa.format == 1 && dsa.page_size == 1 && dsa.cells == at && dsa.pooled_rows == 0);
            CHECK(dsa.k.size() == (size_t) (at * kDsaRow) && dsa.v.size() == (size_t) (at * kIdxRow) && dsa.pooled.size() == 0);
            CHECK(prefix_of(dsa.k, hsrc.kv[1].k) && prefix_of(dsa.v, hsrc.kv[1].v));
        };
        {
            ConversationStore st;
            st.set_row_cells(kRatio);
            std::string err;
            CHECK(st.open(dir5, 99, 1ull << 30, err));
            CHECK(st.put(SavedConversation(hsrc), 1ull << 30));
            // Queued RAM cut at 5000
            std::vector<int32_t> p5(hids.begin(), hids.begin() + 6000);
            p5.push_back(-9);
            auto m5 = st.best(p5.data(), p5.size(), {}, true);
            CHECK(m5.tokens == 5000);
            SavedConversation got;
            CHECK(st.load(m5, got, err));
            check_hybrid(got, 5000, hsrc.checkpoints[2]);
            st.flush();
            CHECK(st.stats().written == 1);
            // Disk cuts at 4096 (block edge), 5000 (mid-block), 8192 (second block edge)
            for (const auto& [cut_at, ck_idx] : std::vector<std::pair<int64_t, size_t>>{{4096, 1}, {5000, 2}, {8192, 3}}) {
                std::vector<int32_t> pc(hids.begin(), hids.begin() + (size_t) cut_at + 100);
                pc.push_back(-9);
                auto mc = st.best(pc.data(), pc.size(), {}, true);
                CHECK(mc.tokens == cut_at);
                SavedConversation gc;
                CHECK(st.load(mc, gc, err));
                check_hybrid(gc, cut_at, hsrc.checkpoints[ck_idx]);
            }
        }
        {
            // Reopen store and load full 13000-token live conversation (3 blocks + tail) from disk
            ConversationStore st;
            st.set_row_cells(kRatio);
            std::string err;
            CHECK(st.open(dir5, 99, 1ull << 30, err));
            std::vector<int32_t> pf = hids;
            pf.push_back(-9);
            auto mf = st.best(pf.data(), pf.size(), {}, true);
            CHECK(mf.tokens == 13000);
            SavedConversation gf;
            CHECK(st.load(mf, gf, err));
            check_hybrid(gf, 13000, hsrc.live);
        }
        remove_dir(dir5);
    }
    {
        // Queue cap & disk fits overflow guards, row_cells == 0 guard, and corrupt shared part cascading drop.
        const std::string dir6 = dir + "-hardening";
        std::string err;
        ConversationStore st;
        st.set_row_cells(0);   // must clamp to >= 1 instead of dividing by zero
        CHECK(st.open(dir6, id, 1ull << 30, err));
        CHECK(!st.fits(std::numeric_limits<uint64_t>::max(), std::numeric_limits<uint64_t>::max()));

        auto seq = [](int32_t base, size_t n) {
            std::vector<int32_t> v(n);
            for (size_t i = 0; i < n; ++i) v[i] = base + (int32_t) i;
            return v;
        };
        const std::vector<int32_t> a = seq(60000, 600);
        SavedConversation sa = chat(a, {{200, Src::kRoot}, {600, Src::kTurnEnd}});
        // Keep only non-pooled K/V so row_cells == 0 (clamped to 1) round-trips cleanly without divide-by-zero.
        sa.kv = {kv_layer((int64_t) a.size(), false)};

        // The queue's cap bounds the images on their way to the disk together, so also each alone (no uint64 wrap at
        // either end).
        CHECK(conversation_queue_takes(0, 4ull << 30, 4ull << 30));
        CHECK(!conversation_queue_takes(0, (4ull << 30) + 1, 4ull << 30));
        CHECK(conversation_queue_takes(1ull << 30, 3ull << 30, 4ull << 30));
        CHECK(!conversation_queue_takes(1ull << 30, (3ull << 30) + 1, 4ull << 30));
        CHECK(!conversation_queue_takes(0, 1, 0));
        CHECK(!conversation_queue_takes(0, std::numeric_limits<uint64_t>::max(), std::numeric_limits<uint64_t>::max() - 1));
        CHECK(!conversation_queue_takes(std::numeric_limits<uint64_t>::max(), std::numeric_limits<uint64_t>::max(),
                                        std::numeric_limits<uint64_t>::max()));

        // An image larger than the cap is not written, whatever the budget and the volume hold.
        CHECK(!st.fits(sa.bytes(), 16));
        CHECK(!st.takes(sa.bytes(), 16));
        CHECK(!st.put(SavedConversation(sa), 16));
        CHECK(st.queued_bytes() == 0);
        st.flush();
        CHECK(st.stats().files == 0 && st.stats().written == 0);

        // One the cap holds exactly is.
        CHECK(st.takes(sa.bytes(), sa.bytes()));
        CHECK(st.put(SavedConversation(sa), sa.bytes()));
        st.flush();
        CHECK(st.queued_bytes() == 0);
        CHECK(st.stats().files == 1 && st.stats().written == 1);

        // Load with row_cells == 0 works cleanly without divide-by-zero.
        std::vector<int32_t> pa = a;
        pa.push_back(-1);
        const auto ma = st.best(pa.data(), pa.size(), {}, true);
        CHECK(ma.tokens == 600 && st.load_bytes(ma) > 0);
        SavedConversation got_ok;
        CHECK(st.load(ma, got_ok, err) && got_ok.live.ids == a);
        remove_dir(dir6);

        // An image larger than the whole budget is not written: it would push every other conversation out, then
        // itself. The conversation the store holds stays.
        const std::string dir8 = dir + "-over-budget";
        const std::vector<int32_t> big_ids = seq(90000, 20000);
        const SavedConversation big = chat(big_ids, {{200, Src::kRoot}, {20000, Src::kTurnEnd}});
        const uint64_t budget8 = sa.bytes() * 2;
        CHECK(big.bytes() > budget8);
        ConversationStore st8;
        st8.set_row_cells(4);
        CHECK(st8.open(dir8, id, budget8, err));
        CHECK(st8.put(SavedConversation(sa), 1ull << 30));
        st8.flush();
        CHECK(!st8.fits(big.bytes(), 1ull << 30));
        CHECK(!st8.put(SavedConversation(big), 1ull << 30));
        CHECK(st8.queued_bytes() == 0);
        st8.flush();
        CHECK(st8.stats().files == 1 && st8.stats().written == 1 && st8.stats().evicted == 0);
        std::vector<int32_t> pbig = big_ids;
        pbig.push_back(-1);
        CHECK(st8.best(pbig.data(), pbig.size(), {}, true).tokens == 0);
        CHECK(st8.best(pa.data(), pa.size(), {}, true).tokens == 600);
        remove_dir(dir8);

        // Corrupt a shared root state file referenced by two chats: loading the first must fail,
        // delete the corrupt state file, drop BOTH on-disk entries referencing it, and GC their orphaned parts.
        const std::string dir7 = dir + "-corrupt-shared";
        ConversationStore st2;
        st2.set_row_cells(4);
        CHECK(st2.open(dir7, id, 1ull << 30, err));
        std::vector<int32_t> lb = a;
        for (size_t i = 300; i < lb.size(); ++i) lb[i] = 70000 + (int32_t) i;
        SavedConversation ra = chat(a, {{200, Src::kRoot}, {600, Src::kTurnEnd}});
        SavedConversation rb = chat(lb, {{200, Src::kRoot}, {600, Src::kTurnEnd}});
        ra.checkpoints[0].state_a.assign(65536, 0x33);   // distinct small size so the shared root file is uniquely identifiable
        copy_state_bytes(rb.checkpoints[0], ra.checkpoints[0]);
        CHECK(st2.put(SavedConversation(ra), 1ull << 30));
        CHECK(st2.put(SavedConversation(rb), 1ull << 30));
        st2.flush();
        CHECK(st2.stats().files == 2 && state_files(dir7) == 3);

        std::vector<basalt::platform::DirFile> files7;
        CHECK(basalt::platform::list_files(dir7, files7));
        std::string root_file;
        uint64_t root_bytes = std::numeric_limits<uint64_t>::max();
        for (const auto& f : files7) {
            if (f.name.size() > 18 && f.name[17] == 's' && f.bytes < root_bytes) {
                root_file = dir7 + "/" + f.name;
                root_bytes = f.bytes;
            }
        }
        CHECK(!root_file.empty() && root_bytes > 8192 && root_bytes < (1u << 20));
        {
            std::FILE* fp = basalt::platform::open_file_utf8(root_file, "r+b");
            CHECK(fp != nullptr);
            if (fp) {
                CHECK(basalt::platform::fseek64(fp, (int64_t) root_bytes - 4096, SEEK_SET) == 0);
                const int c = std::fgetc(fp);
                CHECK(c != EOF);
                CHECK(basalt::platform::fseek64(fp, (int64_t) root_bytes - 4096, SEEK_SET) == 0);
                CHECK(std::fputc(c ^ 0x5a, fp) != EOF);
                std::fclose(fp);
            }
        }
        std::vector<int32_t> qa(a.begin(), a.begin() + 250);
        qa.push_back(-9);
        const auto mra = st2.best(qa.data(), qa.size(), {}, true);
        CHECK(mra.tokens == 200);
        SavedConversation dummy;
        CHECK(!st2.load(mra, dummy, err));
        CHECK(st2.stats().files == 0 && state_files(dir7) == 0);
        std::vector<int32_t> qb(lb.begin(), lb.begin() + 250);
        qb.push_back(-9);
        CHECK(st2.best(qb.data(), qb.size(), {}, true).tokens == 0);
        remove_dir(dir7);
    }
    std::vector<basalt::platform::DirFile> left;
    if (basalt::platform::list_files(dir, left))
        for (const auto& f : left) basalt::platform::remove_file(dir + "/" + f.name);
    basalt::platform::remove_file(dir);
    if (failures) {
        std::fprintf(stderr, "conversation_store_test: %d failures\n", failures);
        return 1;
    }
    std::printf("conversation_store_test: ok\n");
    return 0;
}
