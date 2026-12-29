// The disk tier of the conversation cache (conversation_store.hpp): a parked image written, matched by its live tokens
// and checkpoints, read back cut at the match (from the write queue and from the files, in a fresh store as after a
// restart; inside a K/V block, on a block's edge and in the tail), refused when a payload byte of a shared block changed
// or the identity differs, written again a turn on with only its new state, stored as of its last checkpoint when its
// live end is a reply past it, the directory kept to its budget (an image larger than the budget not written), an image
// larger than the writer's queue cap not written, and older turn and periodic checkpoints retained until eviction. A read that leaves
// the K/V in its files gives the same bytes through its sink as a whole read. A conversation written from its source a
// buffer at a time (as from a session's device buffers) leaves the same files as the queued write of its image, and a
// write that fails leaves the files and the index as they were; one the budget does not hold is refused or reported,
// and the budget counts what a read still holds open and what a write has queued; one that fails before its entry is
// indexed leaves the copy it would replace. A match reads the entry it matched or none, and one touched is evicted
// last. A read buffer that could not be allocated is allocated again by the next read, and the conversation stays. A
// write asked from within a write on the same thread is refused instead of waiting for itself.
#include "conversation_store_fixture.hpp"

#include <filesystem>

using namespace conversation_store_test;

namespace conversation_store_test {
void xxh64_and_parallel_hash_parity();
}  // namespace conversation_store_test


// The test's operator new: one allocation of `fail_new_of` bytes fails (0: none), or of up to kFailSlack bytes more,
// which a standard library may add to align a large block.  Its delete frees through a pointer, which the compiler
// does not pair with a new it sees.
namespace {
constexpr size_t kFailSlack = 64;
thread_local unsigned picture_allocations_until_failure = 0;
void free_new(void* p) { std::free(p); }
void (*volatile release)(void*) = free_new;
}  // namespace

void* operator new(std::size_t n) {
    if (n == sizeof(ConversationImageKey) && picture_allocations_until_failure > 0 &&
        --picture_allocations_until_failure == 0)
        throw std::bad_alloc();
    size_t want = fail_new_of.load();
    if (want != 0 && n >= want && n < want + kFailSlack && fail_new_of.compare_exchange_strong(want, 0))
        throw std::bad_alloc();
    if (void* p = std::malloc(n != 0 ? n : 1)) return p;
    throw std::bad_alloc();
}
void operator delete(void* p) noexcept { release(p); }
void operator delete(void* p, std::size_t) noexcept { release(p); }


// Two stores open on one directory, as two processes are: each finds what the other wrote, and neither's clean-up
// removes a file the other refers to; a file neither refers to goes while both are open.
void shared_by_stores(const std::string& dir, uint64_t id) {
    std::string err;
    std::vector<int32_t> xi, yi(9001);
    const SavedConversation x = shaped(kShapes[0], xi);
    for (size_t i = 0; i < yi.size(); ++i) yi[i] = (int32_t) (i * 11 + 5);
    const SavedConversation y = image(yi, {1000});
    const std::vector<int32_t> px = prompt_at(xi, xi.size()), py = prompt_at(yi, yi.size());
    const auto look_again = [] { std::this_thread::sleep_for(std::chrono::milliseconds(1100)); };
    std::string orphan;
    {
        Store b;
        CHECK(b.open(dir, id, 1ull << 30, err));
        {
            Store a;
            CHECK(a.open(dir, id, 1ull << 30, err));
            CHECK(a.write(source(x), err));
            look_again();   // a store looks at what the others stored at most once a second
            const auto m = b.best(px.data(), px.size(), {}, 0);
            SavedConversation got;
            CHECK(m.tokens == (int64_t) xi.size() && b.load(m, got, err) && same_kv(got.kv, x.kv));
            // b's write runs its clean-up: a's files stay, and both conversations read back from either store
            CHECK(b.write(source(y), err));
            CHECK(files_of(dir, 0).size() == 2 && files_of(dir, 'b').size() == 4);
            look_again();
            for (Store* s : {&a, &b}) {
                const auto mx = s->best(px.data(), px.size(), {}, 0);
                const auto my = s->best(py.data(), py.size(), {}, 0);
                SavedConversation gx, gy;
                CHECK(mx.tokens == (int64_t) xi.size() && s->load(mx, gx, err) && same_kv(gx.kv, x.kv));
                CHECK(my.tokens == (int64_t) yi.size() && s->load(my, gy, err) && same_kv(gy.kv, y.kv));
            }
            // a block file nothing refers to, as a write cut short leaves it, and no write in progress: it goes
            const std::vector<std::string> blocks = files_of(dir, 'b');
            CHECK(!blocks.empty());
            if (blocks.empty()) return;
            orphan = blocks[0].substr(0, 18) + "00000000000000ab.bcs";
            std::FILE* f = basalt::platform::open_file_utf8(dir + "/" + orphan, "wb");
            CHECK(f != nullptr);
            if (f) { std::fputc(1, f); std::fclose(f); }
            std::vector<int32_t> small(300, 3);
            CHECK(b.write(source(image(small, {})), err));
            uint64_t sz = 0;
            CHECK(!basalt::platform::file_size(dir + "/" + orphan, sz));
        }
        // a has gone: every conversation is still whole after b's next clean-up
        std::vector<int32_t> other(300, 4);
        CHECK(b.write(source(image(other, {})), err));
        look_again();
        const auto mx = b.best(px.data(), px.size(), {}, 0);
        SavedConversation gx;
        CHECK(mx.tokens == (int64_t) xi.size() && b.load(mx, gx, err) && same_kv(gx.kv, x.kv));
    }
    remove_dir(dir);
}

// A conversation and its start as an earlier turn stored it, sharing the K/V blocks under the start (cut out by a load).
void conversation_and_start(const std::string& dir, uint64_t id, int32_t seed, SavedConversation& whole, SavedConversation& start) {
    std::vector<int32_t> ids(21001);
    for (size_t i = 0; i < ids.size(); ++i) ids[i] = (int32_t) (i * 7 + (size_t) seed);
    whole = image(ids, {1000, 9001});
    std::string err;
    {
        Store c;
        CHECK(c.open(dir, id, 1ull << 30, err) && c.write(source(whole), err));
        const std::vector<int32_t> p = prompt_at(ids, 9001);
        const auto m = c.best(p.data(), p.size(), {}, 0);
        CHECK(m.tokens == 9001 && c.load(m, start, err));
    }
    remove_dir(dir);
}

bool loads_whole(Store& st, const SavedConversation& c) {
    const std::vector<int32_t> p = prompt_at(c.live.ids, c.live.ids.size());
    const auto m = st.best(p.data(), p.size(), {}, 0);
    SavedConversation got;
    std::string err;
    return m.tokens == (int64_t) c.live.ids.size() && st.load(m, got, err) && same_kv(got.kv, c.kv);
}

// Two stores on one directory, the second with only a conversation's start in its index when the first continues it: what
// the second removes leaves the continued one whole.
void continued_by_another_store(const std::string& dir, uint64_t id) {
    std::string err;
    SavedConversation whole, start;
    conversation_and_start(dir + "-cut", id, 3, whole, start);
    {
        Store a, b;
        CHECK(a.open(dir, id, 1ull << 30, err) && a.write(source(start), err));
        CHECK(b.open(dir, id, 1ull << 30, err));
        CHECK(a.write(source(whole), err));
        CHECK(b.write(source(image(std::vector<int32_t>(300, 3), {})), err));
        std::this_thread::sleep_for(std::chrono::milliseconds(1100));   // a store looks at the directory once a second
        CHECK(loads_whole(a, whole) && loads_whole(b, whole));
    }
    remove_dir(dir);
}

// A full directory whose conversations another open store wrote: a write evicts the least recently used ones and their
// files, keeps the newer ones, and is itself kept.
void full_of_another_stores(const std::string& dir, uint64_t id) {
    std::string err;
    const auto convo = [](int32_t seed) {
        std::vector<int32_t> ids(9001);
        for (size_t i = 0; i < ids.size(); ++i) ids[i] = (int32_t) (i * 5 + (size_t) seed);
        return image(ids, {1000});
    };
    const SavedConversation one = convo(1), two = convo(2), three = convo(3), four = convo(4);
    {
        Store a, b;
        CHECK(a.open(dir, id, 1ull << 30, err) && a.write(source(one), err));
        const uint64_t each = dir_bytes(dir);
        std::this_thread::sleep_for(std::chrono::milliseconds(1100));   // apart in the files' times
        CHECK(a.write(source(two), err));
        std::this_thread::sleep_for(std::chrono::milliseconds(1100));
        CHECK(a.write(source(three), err));
        const uint64_t budget = each * 3 + each / 2;
        CHECK(b.open(dir, id, budget, err));
        std::this_thread::sleep_for(std::chrono::milliseconds(1100));
        CHECK(b.write(source(four), err));
        CHECK(b.stats().evicted == 1);
        CHECK(dir_bytes(dir) <= budget);
        CHECK(loads_whole(b, four) && loads_whole(b, three) && loads_whole(b, two) && !loads_whole(b, one));
    }
    remove_dir(dir);
}

// While another store writes, a store under its budget's pressure removes no file the write may be about to refer to, and
// evicts no more than it would otherwise.
void full_while_another_writes(const std::string& dir, uint64_t id) {
    std::string err;
    SavedConversation whole, start;
    conversation_and_start(dir + "-cut", id, 11, whole, start);
    std::vector<int32_t> later(9001, 5);
    const SavedConversation kept = image(later, {1000});
    {
        Store a, b;
        CHECK(a.open(dir, id, 1ull << 30, err) && a.write(source(start), err));
        std::this_thread::sleep_for(std::chrono::milliseconds(1100));
        CHECK(a.write(source(kept), err));
        const uint64_t full = dir_bytes(dir);
        std::atomic<bool> writing{false}, go{false};
        ConversationSource src = source(whole);
        for (auto& layer : src.kv)
            for (auto& part : layer.parts)
                if (part.read)
                    part.read = [read = part.read, &writing, &go](uint64_t o, uint8_t* d, uint64_t n) {
                        writing = true;
                        while (!go) std::this_thread::sleep_for(std::chrono::milliseconds(5));
                        return read(o, d, n);
                    };
        bool ok = false;
        std::string werr;
        std::thread w([&] { ok = a.write(src, werr); });
        // the source is read before the write takes the lock when its blocks are hashed first: let the first pass through
        while (!writing) std::this_thread::sleep_for(std::chrono::milliseconds(5));
        CHECK(b.open(dir, id, full - 1, err));   // over its budget at once: evicts the start's conversation
        CHECK(b.stats().evicted == 1 && loads_whole(b, kept));
        go = true;
        w.join();
        CHECK(ok);
        std::this_thread::sleep_for(std::chrono::milliseconds(1100));
        CHECK(loads_whole(a, whole));
    }
    remove_dir(dir);
}

// A failed picture-key allocation must leave the live reply ready to trim again.
void retry_after_picture_trim_failure(const std::string& dir, uint64_t id) {
    std::string err;
    std::vector<int32_t> ids;
    SavedConversation original = shaped({307, {204}, 0}, ids);
    original.live.imgs = {{10, 1}, {260, 2}};
    original.checkpoints.front().imgs = {{10, 1}};
    const auto& checkpoint = original.checkpoints.front();
    auto retry = original;
    {
        Store st;
        CHECK(st.open(dir, id, 1ull << 30, err));
        bool failed = false;
        {
            auto held = ConversationStoreFixture::hold_writer(st);
            picture_allocations_until_failure = 2;   // validation filters the same keys before the trim does
            try {
                st.put(std::move(retry), 1ull << 30);
            } catch (const std::bad_alloc&) {
                failed = true;
            }
            CHECK(failed && picture_allocations_until_failure == 0);
            picture_allocations_until_failure = 0;
            CHECK(st.queued_bytes() == 0 && st.stats().files == 0);
            CHECK(retry.live.ids == ids && retry.live.imgs == original.live.imgs &&
                  same_state(retry.live, original.live) && same_kv(retry.kv, original.kv));
            CHECK(retry.checkpoints.size() == 1 && retry.checkpoints.front().ids == checkpoint.ids &&
                  retry.checkpoints.front().imgs == checkpoint.imgs && same_state(retry.checkpoints.front(), checkpoint));
        }
        CHECK(st.put(std::move(retry), 1ull << 30));
        st.flush();
        CHECK(st.stats().written == 1 && st.holds(checkpoint.ids, checkpoint.imgs, original.adapter));
    }
    {
        Store st;
        CHECK(st.open(dir, id, 1ull << 30, err));
        const auto p = prompt_at(ids, ids.size());
        const auto m = st.best(p.data(), p.size(), original.live.imgs, original.adapter);
        CHECK(st.holds(checkpoint.ids, checkpoint.imgs, original.adapter));
        SavedConversation got;
        CHECK(m.tokens == 204 && st.load(m, got, err));
        CHECK(got.live.ids == checkpoint.ids && got.live.imgs == checkpoint.imgs && same_state(got.live, checkpoint));
        CHECK(got.kv.size() == original.kv.size());
        for (size_t i = 0; i < got.kv.size() && i < original.kv.size(); ++i) {
            CHECK(prefix_of(got.kv[i].k, original.kv[i].k) && prefix_of(got.kv[i].v, original.kv[i].v));
        }
    }
    remove_dir(dir);
}

int main() {
    const auto path = std::filesystem::temp_directory_path() /
                      ("basalt-store-test-" + std::to_string((long long) basalt::platform::process_id()));
    std::error_code scratch_error;
    // One exclusively owned root contains malformed lock paths that individual cases deliberately leave behind.
    if (!std::filesystem::create_directory(path, scratch_error)) {
        std::fprintf(stderr, "conversation_store_test: scratch directory exists or cannot be created\n");
        return 1;
    }
    const auto utf8_path = (path / "case").u8string();
    const std::string dir(utf8_path.begin(), utf8_path.end());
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
        CHECK(st.holds(src.live.ids, src.live.imgs, src.adapter));
        // a prompt past the turn checkpoint but off the live tokens: the checkpoint
        std::vector<int32_t> p(ids.begin(), ids.begin() + 9500);
        p.push_back(-5);
        auto m = st.best(p.data(), p.size(), {}, 0);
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
        auto m2 = st.best(q.data(), q.size(), {}, 0);
        CHECK(m2.tokens == 4096);
        SavedConversation got3;
        CHECK(st.load(m2, got3, err));
        check_cut(got3, src, 4096, src.checkpoints[1]);
        // another adapter or another picture never matches
        CHECK(st.best(p.data(), p.size(), {}, 1).tokens == 0);
        CHECK(st.best(p.data(), p.size(), {ConversationImageKey{4500, 9}}, 0).tokens == 4096);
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
        auto m = st.best(p.data(), p.size(), {}, 0);
        CHECK(m.tokens == 10000);
        SavedConversation got;
        CHECK(st.load(m, got, err));
        check_cut(got, src, 10000, src.live);
        // another identity sees nothing
        ConversationStore other;
        other.set_row_cells(4);
        CHECK(other.open(dir, id + 1, 1ull << 30, err));
        CHECK(other.best(p.data(), p.size(), {}, 0).tokens == 0);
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
        next.checkpoints.pop_back();   // the saved 5000-token checkpoint is absent from the new image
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
        CHECK(s.files == 2 && s.written == 1);
        // the turn's checkpoint and its tail; no live state, no block and no old checkpoint again
        CHECK(s.written_bytes < (uint64_t) (keep.live.state_a.size() + 3 * (2u << 20)));
        CHECK(dir_bytes(dir) == before + s.written_bytes);
        std::vector<int32_t> p = ids2;
        p.push_back(1);
        auto m = st.best(p.data(), p.size(), {}, 0);
        CHECK(m.tokens == (int64_t) ids.size());
        SavedConversation got;
        CHECK(st.load(m, got, err));
        for (size_t i = 0; i < got.kv.size(); ++i) CHECK(prefix_of(got.kv[i].k, keep.kv[i].k) && prefix_of(got.kv[i].pooled, keep.kv[i].pooled));
        CHECK(got.live.ids.size() == ids.size() && same_state(got.live, src.live));
        p.assign(ids.begin(), ids.begin() + 9500);
        p.push_back(-5);
        m = st.best(p.data(), p.size(), {}, 0);
        CHECK(m.tokens == 5000);
        SavedConversation older;
        CHECK(st.load(m, older, err));
        check_cut(older, src, 5000, src.checkpoints[2]);
        // the chain keeps the checkpoint the state came from
        CHECK(got.checkpoints.size() == 2 && got.checkpoints.back().ids.size() == ids.size() &&
              same_state(got.checkpoints.back(), src.live));
        // the old turn's prefix still reads back from the shared files
        std::vector<int32_t> q(ids.begin(), ids.begin() + 9500);
        q.push_back(-5);
        auto m2 = st.best(q.data(), q.size(), {}, 0);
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
        auto m = st.best(p.data(), p.size(), {}, 0);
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
        CHECK(st.stats().files == 2);
        std::vector<int32_t> p = ids;
        p.push_back(1);
        auto m = st.best(p.data(), p.size(), {}, 0);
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
        CHECK(st.best(p.data(), p.size(), {}, 0).tokens == 10000);
        // the next image exceeds the budget, so the previous one is evicted
        std::vector<int32_t> ids3 = ids2;
        for (int i = 0; i < 300; ++i) ids3.push_back(77);
        SavedConversation c = image(ids3, {4096, 10000});
        CHECK(st.put(std::move(c), 1ull << 30));
        st.flush();
        CHECK(st.stats().files == 1 && st.stats().evicted == 2);
        p = ids3;
        p.push_back(0);
        CHECK(st.best(p.data(), p.size(), {}, 0).tokens == 10000);   // as of its checkpoint, 300 tokens back
    }
    {
        // the root, older turns and periodic checkpoints all reach disk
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
            const SavedConversation sparse = chat(a, {{1000, R}, {9500, P}});
            CHECK(st.write(source(sparse), err));
            CHECK(st.holds_checkpoints(sparse.checkpoints, sparse.adapter));
            CHECK(!st.holds_checkpoints(sa.checkpoints, sa.adapter));
            SavedConversation copy = sa;
            CHECK(st.put(std::move(copy), 1ull << 30));
            CHECK(st.holds_checkpoints(sa.checkpoints, sa.adapter));
            st.flush();
            CHECK(st.stats().written == 2 && st.stats().files == 2);
            CHECK(state_files(d2) == sa.checkpoints.size() + sparse.checkpoints.size());
            CHECK(st.holds_checkpoints(sa.checkpoints, sa.adapter));
            CHECK(!st.holds_checkpoints(sa.checkpoints, sa.adapter + 1));
            // A cut at an older turn uses that exact checkpoint.
            std::vector<int32_t> p(a.begin(), a.begin() + 6500);
            p.push_back(-5);
            auto m = st.best(p.data(), p.size(), {}, 0);
            CHECK(m.tokens == 6000);
            SavedConversation got;
            CHECK(st.load(m, got, err));
            CHECK(got.live.ids.size() == 6000 && same_state(got.live, sa.checkpoints[4]));
            CHECK(got.kv.size() == sa.kv.size());
            for (size_t i = 0; i < got.kv.size(); ++i)
                CHECK(prefix_of(got.kv[i].k, sa.kv[i].k) && prefix_of(got.kv[i].pooled, sa.kv[i].pooled));
            // past a stride: the periodic checkpoint, with the root beside
            p.assign(a.begin(), a.begin() + 9700);
            p.push_back(-5);
            m = st.best(p.data(), p.size(), {}, 0);
            CHECK(m.tokens == 9500);
            SavedConversation g2;
            CHECK(st.load(m, g2, err));
            CHECK(same_state(g2.live, sa.checkpoints[8]));
            CHECK(g2.checkpoints.size() == 2 && g2.checkpoints[0].ids.size() == 1000 &&
                  g2.checkpoints[0].source == R && same_state(g2.checkpoints[0], sa.checkpoints[0]) &&
                  g2.checkpoints[1].source == P);
            // the live end is a reply past the last checkpoint: stored as of it
            p = a;
            p.push_back(-5);
            CHECK(st.best(p.data(), p.size(), {}, 0).tokens == 9500);
            // A streamed save can have the same end with fewer checkpoints than the queued save.
            CHECK(st.write(source(sparse), err));
            CHECK(st.stats().files == 2);
            std::vector<int32_t> later = a;
            later.push_back(77);
            CHECK(st.put(chat(later, {{1000, R}, {9500, P}, {12000, T}}), 1ull << 30));
            st.flush();
            CHECK(st.stats().files == 3 && st.stats().evicted == 0);
        }
        {
            ConversationStore st;
            st.set_row_cells(4);   // after a restart the kinds come from the file
            CHECK(st.open(d2, id, 1ull << 30, err));
            CHECK(st.stats().files == 3 && st.holds_checkpoints(sa.checkpoints, sa.adapter));
            std::vector<int32_t> p(a.begin(), a.begin() + 5200);
            p.push_back(-5);
            auto m = st.best(p.data(), p.size(), {}, 0);
            CHECK(m.tokens == 5000);
            SavedConversation got;
            CHECK(st.load(m, got, err));
            CHECK(same_state(got.live, sa.checkpoints[3]) && got.checkpoints.size() == 2 &&
                  got.checkpoints[0].source == R && got.checkpoints[1].source == P);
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
        CHECK(st.stats().files == 1 && state_files(d3) == 9);
        CHECK(st.put(SavedConversation(sb), 1ull << 30));
        st.flush();
        CHECK(st.stats().files == 1 && st.stats().evicted == 1);   // the first chat went out of the budget
        CHECK(state_files(d3) == 4);   // the shared root stays with the second
        std::vector<int32_t> p(b.begin(), b.begin() + 7500);
        p.push_back(-5);
        auto m = st.best(p.data(), p.size(), {}, 0);
        CHECK(m.tokens == 7000);
        SavedConversation got;
        CHECK(st.load(m, got, err));
        CHECK(same_state(got.live, sb.checkpoints[1]) && same_state(got.checkpoints[0], sa.checkpoints[0]));
        remove_dir(d3);
    }
    kv_left_in_files(dir + "-kv", id);
    written_from_source(dir + "-source", id);
    the_writers_are_told_apart(dir + "-tellers", id);
    cleared_store(dir + "-cleared", id);
    failed_write_keeps_stored(dir + "-failed", id);
    put_failure_keeps_stored(dir + "-put-failure", id);
    dir_lock_fail_closed(dir + "-dirlock", id);
    permanent_blockers_after_open(dir + "-blockers", id);
    index_leaves_the_loads_buffers(dir + "-index-buffers", id);
    index_before_name(dir + "-index", id);
    retry_after_picture_trim_failure(dir + "-picture-trim", id);
    failed_allocation_in_load(dir + "-allocload", id);
    failed_allocation_in_writer(dir + "-allocwrite", id);
    stale_match(dir + "-stale", id);
    touched_evicted_last(dir + "-touched", id);
    written_within_budget(dir + "-budget", id);
    queued_writes_count_against_budget(dir + "-queued-budget", id);
    read_held_files_count_against_budget(dir + "-readheld-budget", id);
    refusal_releases_after_lru_trim(dir + "-lru-trim", id);
    same_name_again(dir + "-again", id);
    interrupted_write(dir + "-interrupted", id);
    xxh64_and_parallel_hash_parity();
    write_within_a_write(dir + "-within", id);
    ram_tier_to_store(dir + "-tiers", id);
    put_room_names_the_check(dir + "-room", id);
    read_without_buffers(dir + "-buffers", id);
    bad_block_after_its_reader_left(dir + "-reader-left", id);
    shared_by_stores(dir + "-shared", id);
    kept_apart_by_adapter(dir + "-shared", id);
    continued_by_another_store(dir + "-continued", id);
    full_of_another_stores(dir + "-full", id);
    full_while_another_writes(dir + "-writing", id);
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
        const auto ma = st.best(pa.data(), pa.size(), {}, 0);
        const auto mb = st.best(pb.data(), pb.size(), {}, 0);
        CHECK(ma.tokens == 500 && mb.tokens == 500);

        // Rewrite A (drops entry 0, shifting B and C down by 1).
        CHECK(st.put(SavedConversation(sa), 1ull << 30));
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
        const auto md = st.best(pd.data(), pd.size(), {}, 0);
        CHECK(md.tokens == 520);
        CHECK(st.put(SavedConversation(sd), 1ull << 30));
        st.flush();
        const size_t dropped_before2 = st.stats().dropped;
        SavedConversation got_d;
        CHECK(!st.load(md, got_d, err));
        CHECK(st.stats().dropped == dropped_before2);
        const auto me = st.best(pe.data(), pe.size(), {}, 0);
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
            auto m5 = st.best(p5.data(), p5.size(), {}, 0);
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
                auto mc = st.best(pc.data(), pc.size(), {}, 0);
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
            auto mf = st.best(pf.data(), pf.size(), {}, 0);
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
        const auto ma = st.best(pa.data(), pa.size(), {}, 0);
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
        CHECK(st8.best(pbig.data(), pbig.size(), {}, 0).tokens == 0);
        CHECK(st8.best(pa.data(), pa.size(), {}, 0).tokens == 600);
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
        const auto mra = st2.best(qa.data(), qa.size(), {}, 0);
        CHECK(mra.tokens == 200);
        SavedConversation dummy;
        CHECK(!st2.load(mra, dummy, err));
        CHECK(st2.stats().files == 0 && state_files(dir7) == 0);
        std::vector<int32_t> qb(lb.begin(), lb.begin() + 250);
        qb.push_back(-9);
        CHECK(st2.best(qb.data(), qb.size(), {}, 0).tokens == 0);
        remove_dir(dir7);
    }
    // the --ablate file's word in the disk cache's identity: every byte counts, and a file that does not read in full has none
    {
        const std::string bank = dir + "/bank-read.bin";
        CHECK(!conversation_store_hash_file_full(dir + "/bank-absent.bin", 2).has_value());   // never there
        auto write_bank = [&](const std::vector<uint8_t>& v) {
            std::FILE* fp = basalt::platform::open_file_utf8(bank, "wb");
            CHECK(fp != nullptr);
            if (!fp) return;
            CHECK(std::fwrite(v.data(), 1, v.size(), fp) == v.size());
            std::fclose(fp);
        };
        std::vector<uint8_t> bytes(8192, 7);
        write_bank(bytes);
        const std::optional<uint64_t> first = conversation_store_hash_file_full(bank, 2);
        CHECK(first.has_value());
        CHECK(conversation_store_hash_file_full(bank, 2) == first);   // a complete read is deterministic
        bytes[4096] ^= 0x5a;
        write_bank(bytes);
        const std::optional<uint64_t> second = conversation_store_hash_file_full(bank, 2);
        CHECK(second.has_value() && second != first);
        basalt::platform::remove_file(bank);
        CHECK(!conversation_store_hash_file_full(bank, 2).has_value());   // gone after a good read
    }
    std::vector<basalt::platform::DirFile> left;
    if (basalt::platform::list_files(dir, left))
        for (const auto& f : left) basalt::platform::remove_file(dir + "/" + f.name);
    basalt::platform::remove_file(dir);
    std::filesystem::remove_all(path, scratch_error);
    CHECK(!scratch_error);
    CHECK(!std::filesystem::exists(path, scratch_error) && !scratch_error);
    if (failures) {
        std::fprintf(stderr, "conversation_store_test: %d failures\n", failures);
        return 1;
    }
    std::printf("conversation_store_test: ok\n");
    return 0;
}
