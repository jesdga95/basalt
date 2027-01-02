// tests/core/conversation_store_tier_cases.cpp - conversation_store_test cases for the tiers: a write within a write, the RAM tier to
// the store, K/V left in files, read buffers lost and the compressed and fp16 pooled rows.
#include "conversation_store_fixture.hpp"
#include "../../src/core/conversation_store_format.hpp"

using namespace basalt::core;

namespace conversation_store_test {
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
    CHECK(st.holds(x.live.ids, x.live.imgs, x.adapter) && !st.holds(y.live.ids, y.live.imgs, y.adapter));
    CHECK(st.write(source(y), err) && st.stats().files == 2);
    // the counters say which route the two conversations took: both were written from a source, so no image of
    // either was ever held, and the writer's queue never carried a byte of them
    CHECK(st.stats().written == 2 && st.stats().streamed == 2 && st.stats().streamed_bytes > 0 &&
          st.queued_bytes() == 0);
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
    const auto stored = [&](const SavedConversation& k) { return st.holds(k.live.ids, k.live.imgs, k.adapter); };
    const auto parked = [&](const std::vector<int32_t>& ids) {
        return cache.best(prompt_at(ids, ids.size()), {}, 0).tokens == (int64_t) ids.size();
    };
    int asked = 0, waited = 0;
    auto moved = conversation_cache_to_store(cache, st, 4096, stored, [&] { return ++asked > 2; }, [&] { ++waited; });
    // b left without a write, c was written, then the condition held: d and e stay, and the short one before them
    CHECK(moved.admitted && moved.left == 2 && moved.written == 1 && waited > 0 &&
          moved.bytes == SavedConversation(b).bytes() + SavedConversation(c).bytes());
    CHECK(asked == 3 && cache.size() == 3 && parked(s_ids) && !parked(b_ids) && !parked(c_ids) && parked(d_ids));
    CHECK(st.stats().written == 2 && st.queued_bytes() == 0 && cache.take_spilled().empty());
    const std::vector<int32_t> p = prompt_at(c_ids, c_ids.size());
    const auto m = st.best(p.data(), p.size(), {}, 0);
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
    CHECK(st.stats().written == 2 && !st.holds(d_ids, {}, 0));
    basalt::platform::remove_file(blocker);
    // nothing in the way: one write per call, e first (the longest parked), then d; the short one stays whatever the
    // condition
    moved = conversation_cache_to_store(cache, st, 4096, stored, [] { return false; });
    CHECK(!moved.admitted && moved.left == 1 && moved.written == 1 && cache.size() == 2 && parked(d_ids));
    CHECK(st.holds(e_ids, {}, 0) && !st.holds(d_ids, {}, 0) && st.stats().written == 3);
    moved = conversation_cache_to_store(cache, st, 4096, stored, [] { return false; });
    CHECK(!moved.admitted && moved.left == 1 && moved.written == 1 && cache.size() == 1 && parked(s_ids));
    CHECK(st.holds(d_ids, {}, 0) && st.stats().written == 4);
    // after its one write a call still gives up what the store holds already: f is written, e leaves without a write
    const std::vector<int32_t> f_ids = ids_of(9001, 6);
    {
        ConversationCache order(1ull << 30, 8);
        CHECK(order.put(image(f_ids, {1000})) && order.put(image(e_ids, {1000})));
        moved = conversation_cache_to_store(order, st, 4096, stored, [] { return false; });
        CHECK(moved.left == 2 && moved.written == 1 && order.size() == 0 && st.holds(f_ids, {}, 0));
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

// put_room() names the check that would refuse an image and counts nothing: a store that is not open, an image over
// the budget, one over the RAM a write may hold, one behind a queue that is already full, and room.
void put_room_names_the_check(const std::string& dir, uint64_t id) {
    std::string err;
    std::vector<int32_t> xi;
    const SavedConversation x = shaped(kShapes[0], xi);
    const uint64_t bytes = SavedConversation(x).bytes();
    Store closed;
    CHECK(closed.put_room(bytes, 1ull << 30) == ConversationStore::PutRoom::Closed);
    Store st;
    CHECK(st.open(dir, id, 1ull << 30, err));
    CHECK(st.put_room((1ull << 30) + 1, 1ull << 30) == ConversationStore::PutRoom::Budget);
    CHECK(st.put_room(bytes, bytes - 1) == ConversationStore::PutRoom::QueueCap);
    CHECK(st.put_room(bytes, 1ull << 30) == ConversationStore::PutRoom::Ok);
    // One image before a queue whose RAM is exactly its own fills it: the same question says so, and asking it still
    // counts no refusal.  (The writer has not reached it yet, as in the reads that expect the queued image.)
    const uint64_t refused = st.stats().refused_budget + st.stats().refused_volume + st.stats().refused_queue;
    CHECK(st.put(SavedConversation(x), bytes));
    CHECK(st.put_room(bytes, bytes) == ConversationStore::PutRoom::QueueFull);
    CHECK(st.stats().refused_budget + st.stats().refused_volume + st.stats().refused_queue == refused);
    st.flush();
    remove_dir(dir);
    // An open KV read pins x so it cannot be evicted: put_room() reports Budget (matching fits()) without counting
    // a refusal, and reports Ok once the read finishes and releases the pin.
    {
        std::vector<int32_t> next = xi;
        for (int i = 0; i < 5000; ++i) next.push_back(5 + i);
        const SavedConversation later = image(next, {1000, xi.size()});
        const uint64_t later_bytes = SavedConversation(later).bytes();
        const std::vector<int32_t> p = prompt_at(xi, xi.size());
        Store pinned;
        CHECK(pinned.open(dir, id, later_bytes + (1ull << 20), err));
        CHECK(pinned.put(SavedConversation(x), 1ull << 30));
        pinned.flush();
        const auto m = pinned.best(p.data(), p.size(), {}, 0);
        SavedConversation part;
        std::unique_ptr<ConversationKvRead> kv;
        CHECK(m.tokens == (int64_t) xi.size() && pinned.load(m, part, err, &kv) && kv);
        const uint64_t before_refused = pinned.stats().refused_budget + pinned.stats().refused_volume +
                                        pinned.stats().refused_queue;
        CHECK(pinned.put_room(later_bytes, 1ull << 30) == ConversationStore::PutRoom::Budget);
        CHECK(pinned.stats().refused_budget + pinned.stats().refused_volume + pinned.stats().refused_queue ==
              before_refused);
        CHECK(!pinned.fits(later_bytes, 1ull << 30));
        kv.reset();
        CHECK(pinned.put_room(later_bytes, 1ull << 30) == ConversationStore::PutRoom::Ok);
        remove_dir(dir);
    }
}

// A read with the K/V left in its files, or in the queued image: the same bytes through the sink as a whole read, at
// the live end and at every checkpoint.  The files read once; a sink that refuses leaves the conversation stored, a
// block that fails its hash drops it; the budget cannot evict a conversation until its read finishes.
void kv_left_in_files(const std::string& dir, uint64_t id) {
    std::string err;
    for (const Shape& c : kShapes) {
        std::vector<int32_t> ids;
        const SavedConversation img = shaped(c, ids);
        Store st;
        CHECK(st.open(dir, id, 1ull << 30, err));
        CHECK(st.put(SavedConversation(img), 1ull << 30));
        const auto queued = st.best(prompt_at(ids, ids.size()).data(), ids.size() + 1, {}, 0);
        CHECK(queued.tokens > 0);
        check_kv_read(st, queued);   // out of the write queue, when the writer has not reached it yet
        st.flush();
        std::vector<size_t> ends = c.checks;
        ends.push_back(c.tokens);
        for (size_t at : ends) {
            const auto m = st.best(prompt_at(ids, at).data(), at + 1, {}, 0);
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
        std::vector<int32_t> next = ids;
        for (int i = 0; i < 5000; ++i) next.push_back(5 + i);
        SavedConversation later = image(next, {1000, ids.size()});
        Store st;
        CHECK(st.open(dir, id, later.bytes() + (1ull << 20), err));
        CHECK(st.put(SavedConversation(x), 1ull << 30));
        st.flush();
        const auto m = st.best(p.data(), p.size(), {}, 0);
        SavedConversation whole, part;
        std::unique_ptr<ConversationKvRead> kv;
        CHECK(m.tokens == (int64_t) ids.size() && st.load(m, whole, err) && st.load(m, part, err, &kv) && kv);
        const std::vector<std::string> xname = files_of(dir, 0);
        CHECK(xname.size() == 1 && files_of(dir, 'b').size() == 2);
        // The read pins x. Its next turn can reclaim that space only once the read finishes.
        const auto before = st.stats();
        CHECK(!st.put(SavedConversation(later), 1ull << 30));
        const auto refused = st.stats();
        CHECK(refused.refused_budget == 1 && refused.evicted == 0 && refused.files == 1);
        CHECK(refused.counted == before.counted && refused.counted <= refused.budget);
        std::vector<ConversationKv> got;
        CHECK(kv && read_kv(*kv, part.kv, got, err) && same_kv(got, whole.kv));
        kv.reset();
        CHECK(st.put(std::move(later), 1ull << 30));
        st.flush();
        const auto after = st.stats();
        CHECK(after.evicted == 1 && after.files == 1 && after.counted <= after.budget);
        uint64_t sz = 0;
        CHECK(!xname.empty() && !basalt::platform::file_size(dir + "/" + xname[0], sz));
        CHECK(files_of(dir, 0).size() == 1 && files_of(dir, 'b').size() == 3);
        remove_dir(dir);
    }
    {
        Store st;
        CHECK(st.open(dir, id, 1ull << 30, err));
        CHECK(st.put(SavedConversation(x), 1ull << 30));
        st.flush();
        const auto m = st.best(p.data(), p.size(), {}, 0);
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

}  // namespace conversation_store_test

namespace conversation_store_test {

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
    const auto m = st.best(p.data(), p.size(), {}, 0);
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

// A read that finds a bad K/V block after clear(): the block goes, and so does another conversation that shares it.
void bad_block_after_its_reader_left(const std::string& dir, uint64_t id) {
    std::string err;
    std::vector<int32_t> ids;
    const SavedConversation x = shaped(kShapes[0], ids);
    // y: the same tokens and K/V up to its whole blocks, another tail, no checkpoint
    SavedConversation y = x;
    for (size_t i = 8500; i < y.live.ids.size(); ++i) y.live.ids[i] = -100 - (int32_t) i;
    y.checkpoints.clear();
    std::vector<int32_t> next = ids;
    for (int i = 0; i < 5000; ++i) next.push_back(5 + i);
    SavedConversation later = image(next, {1000, ids.size()});
    Store st;
    CHECK(st.open(dir, id, 1ull << 30, err));
    CHECK(st.put(SavedConversation(x), 1ull << 30));
    st.flush();
    std::vector<std::string> blocks = files_of(dir, 'b');
    std::sort(blocks.begin(), blocks.end());
    const std::vector<int32_t> p = prompt_at(ids, ids.size()), q = prompt_at(y.live.ids, y.live.ids.size());
    const auto m = st.best(p.data(), p.size(), {}, 0);
    SavedConversation part;
    std::unique_ptr<ConversationKvRead> kv;
    CHECK(m.tokens == (int64_t) ids.size() && st.load(m, part, err, &kv) && kv);
    CHECK(st.clear().conversations == 1 && st.stats().files == 0);
    CHECK(files_of(dir, 'b').size() == 2);   // the read still holds both blocks
    CHECK(st.put(SavedConversation(y), 1ull << 30));
    st.flush();
    std::vector<std::string> both = files_of(dir, 'b');
    std::sort(both.begin(), both.end());
    CHECK(st.stats().files == 1 && blocks.size() == 2 && both == blocks);   // y uses x's blocks
    CHECK(st.put(std::move(later), 1ull << 30));
    st.flush();
    CHECK(st.stats().files == 2 && st.best(q.data(), q.size(), {}, 0).tokens == (int64_t) y.live.ids.size());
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
    CHECK(st.stats().files == 1 && st.best(q.data(), q.size(), {}, 0).tokens < (int64_t) y.live.ids.size());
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
    auto m = st.best(p.data(), p.size(), {}, 0);
    CHECK(m.tokens == 4097);
    SavedConversation got;
    CHECK(st.load(m, got, err));   // odd: the last row of a ratio 2 layer is only half under the match
    check_at(got, 4097, src.checkpoints[0]);
    p.assign(ids.begin(), ids.begin() + 7000);
    p.push_back(-5);
    m = st.best(p.data(), p.size(), {}, 0);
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
        auto mq = st.best(q.data(), q.size(), {}, 0);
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
    auto m = st.best(p.data(), p.size(), {}, 0);
    CHECK(m.tokens == 5003);
    SavedConversation got;
    CHECK(st.load(m, got, err));
    check_at(got, 5003, src.checkpoints[1]);
    CHECK(st.stats().files == 1);
}
// One conversation read by the base model and with two adapters: each finds its own state alone, also after a reopen. The
// base's file has the header it had before there were adapters: 1 beside the kind, no position.
void kept_apart_by_adapter(const std::string& dir, uint64_t id) {
    std::string err;
    std::vector<int32_t> ids;
    const uint64_t adapters[] = {0, 0x1111222233334444ull, 0xfeedfacecafebeefull};
    std::vector<SavedConversation> runs;
    for (uint64_t a : adapters) {
        runs.push_back(shaped(kShapes[0], ids));   // other bytes in each
        runs.back().adapter = a;
    }
    const std::vector<int32_t> prompt = prompt_at(ids, ids.size());
    for (int turn = 0; turn < 2; ++turn) {
        Store st;
        CHECK(st.open(dir, id, 1ull << 30, err));
        for (size_t i = 0; i < runs.size(); ++i) {
            const SavedConversation& r = runs[i];
            if (turn == 0) {
                CHECK(st.best(prompt.data(), prompt.size(), {}, r.adapter).tokens == 0 && !st.holds(r.live.ids, r.live.imgs, r.adapter));
                CHECK(st.write(source(r), err));
            }
            const auto m = st.best(prompt.data(), prompt.size(), {}, r.adapter);
            SavedConversation got;
            CHECK(m.tokens == (int64_t) ids.size() && st.load(m, got, err) && got.adapter == r.adapter && same_kv(got.kv, r.kv));
            size_t seen = 0;
            st.each_live(r.adapter, [&](const std::vector<int32_t>&, const auto& imgs) { seen += imgs == r.live.imgs; });
            CHECK(seen == 1);
        }
        CHECK(st.best(prompt.data(), prompt.size(), {}, 5).tokens == 0);
    }
    size_t base = 0;
    for (const auto& [name, bytes] : dir_files(dir)) {
        conversation_store_format::Header h;
        if (bytes.size() < sizeof h) continue;
        std::memcpy(&h, bytes.data(), sizeof h);
        CHECK(h.one == 1);
        base += h.file_kind == 0 && h.position == 0;
    }
    CHECK(base == 1);
    remove_dir(dir);
}

// Under value eviction the disk tier evicts a newer lower-value conversation ahead of an older reused one (both from
// disk restores and from RAM-spill hits) without evicting the newly written conversation, while default LRU evicts
// the older one first.
void value_eviction_keeps_reused_conversation(const std::string& dir, uint64_t id) {
    auto make_conv = [](int32_t seed) {
        std::vector<int32_t> ids(48);
        for (size_t i = 0; i < ids.size(); ++i) ids[i] = seed * 1000 + (int32_t) i;
        return image(ids, {});
    };
    const SavedConversation a = make_conv(1), b = make_conv(2), c = make_conv(3);
    // Measure one written conversation's on-disk footprint so budget holds 2 conversations but not 3.
    uint64_t one_bytes = 0;
    {
        const std::string probe_dir = dir + "-probe";
        remove_dir(probe_dir);
        Store probe;
        std::string err;
        CHECK(probe.open(probe_dir, id, 1ull << 30, err));
        CHECK(probe.write(source(a), err));
        one_bytes = probe.stats().counted;
        CHECK(one_bytes > 0);
        remove_dir(probe_dir);
    }
    const uint64_t two_budget = one_bytes * 2 + one_bytes / 2;
    const std::vector<int32_t> pa = prompt_at(a.live.ids, a.live.ids.size());
    const std::vector<int32_t> pb = prompt_at(b.live.ids, b.live.ids.size());

    // 1. Default LRU vs value eviction after disk restores (load() increments hits and propagates out.hits).
    // Also verifies that writing a new 0-hit conversation C when both A (4 hits) and B (1 hit) have hits keeps C
    // and the higher-value A while evicting the lower-value existing entry B.
    for (bool val : {false, true}) {
        const std::string d = dir + (val ? "-val" : "-lru");
        remove_dir(d);
        Store st;
        std::string err;
        CHECK(st.open(d, id, two_budget, err, val));
        CHECK(st.write(source(a), err));
        const auto m = st.best(pa.data(), pa.size(), {}, 0);
        CHECK(m.tokens == (int64_t) a.live.ids.size());
        SavedConversation got;
        for (uint32_t r = 1; r <= 4; ++r) {
            CHECK(st.load(m, got, err));
            CHECK(got.hits == r);
        }
        // Write B after A's restores (so B is more recently used than A) and give B 1 hit, then write C (0 hits).
        CHECK(st.write(source(b), err));
        const auto mb = st.best(pb.data(), pb.size(), {}, 0);
        CHECK(mb.tokens == (int64_t) b.live.ids.size());
        CHECK(st.load(mb, got, err) && got.hits == 1);
        CHECK(st.write(source(c), err));
        CHECK(st.stats().evicted >= 1);
        if (val) {
            CHECK(st.holds(a.live.ids, {}, 0));
            CHECK(!st.holds(b.live.ids, {}, 0));
            CHECK(st.holds(c.live.ids, {}, 0));
        } else {
            CHECK(!st.holds(a.live.ids, {}, 0));
            CHECK(st.holds(b.live.ids, {}, 0));
            CHECK(st.holds(c.live.ids, {}, 0));
        }
        remove_dir(d);
    }

    // 2. RAM-tier reuse hits carried through put() survive into disk value eviction.
    {
        const std::string d = dir + "-spill";
        remove_dir(d);
        Store st;
        std::string err;
        CHECK(st.open(d, id, two_budget, err, true));
        // Neither the shared score nor a disk spill may truncate or wrap a 64-bit RAM hit count at 32 bits.
        CHECK(conversation_eviction_score(1, 1u << 20, 0xffffffffULL, 0.0) == 4294967296.0);
        CHECK(conversation_eviction_score(1, 1u << 20, 1ULL << 32, 0.0) == 4294967297.0);
        SavedConversation hot = make_conv(11);
        hot.hits = 1ULL << 32;
        SavedConversation cold = make_conv(12);
        SavedConversation third = make_conv(13);
        const auto hot_ids = hot.live.ids, cold_ids = cold.live.ids, third_ids = third.live.ids;
        CHECK(st.put(std::move(hot), 1ull << 30));
        st.flush();
        CHECK(st.put(std::move(cold), 1ull << 30));
        st.flush();
        CHECK(st.put(std::move(third), 1ull << 30));
        st.flush();
        CHECK(st.stats().evicted >= 1);
        CHECK(st.holds(hot_ids, {}, 0));
        CHECK(!st.holds(cold_ids, {}, 0));
        CHECK(st.holds(third_ids, {}, 0));
        const auto phot = prompt_at(hot_ids, hot_ids.size());
        const auto mh = st.best(phot.data(), phot.size(), {}, 0);
        SavedConversation loaded;
        CHECK(mh.tokens == (int64_t) hot_ids.size() && st.load(mh, loaded, err) && loaded.hits == (1ULL << 32) + 1);
        remove_dir(d);
    }

    // 3. Growing conversation via write() inherits prefix hits so newer turns do not reset to 0 and lose to older turns.
    {
        const std::string d = dir + "-grow-write";
        remove_dir(d);
        Store st;
        std::string err;
        CHECK(st.open(d, id, two_budget, err, true));
        CHECK(st.write(source(a), err));
        const auto ma = st.best(pa.data(), pa.size(), {}, 0);
        SavedConversation got;
        for (uint32_t r = 1; r <= 4; ++r) CHECK(st.load(ma, got, err) && got.hits == r);

        std::vector<int32_t> grow_ids = a.live.ids;
        for (int i = 0; i < 16; ++i) grow_ids.push_back(9000 + i);
        const SavedConversation a_grow = image(grow_ids, {});
        CHECK(st.write(source(a_grow), err));
        const auto pa_grow = prompt_at(a_grow.live.ids, a_grow.live.ids.size());
        const auto mg = st.best(pa_grow.data(), pa_grow.size(), {}, 0);
        CHECK(mg.tokens == (int64_t) a_grow.live.ids.size());
        CHECK(st.load(mg, got, err) && got.hits == 5);   // inherited 4 from prefix + 1 from this load

        // Write B (1 hit) and then C (0 hits) under 2-snapshot budget -> B is evicted, grown A stays.
        CHECK(st.write(source(b), err));
        const auto mb = st.best(pb.data(), pb.size(), {}, 0);
        CHECK(st.load(mb, got, err) && got.hits == 1);
        CHECK(st.write(source(c), err));
        CHECK(st.holds(a_grow.live.ids, {}, 0));
        CHECK(!st.holds(b.live.ids, {}, 0));
        CHECK(st.holds(c.live.ids, {}, 0));
        remove_dir(d);
    }

    // 4. Tight 1.5-snapshot put() budget: evict_locked() evicts the shorter prefix BEFORE drop_previous_locked(),
    // so prefix hit inheritance must run prior to trimming in put().
    {
        const std::string d = dir + "-grow-put-tight";
        remove_dir(d);
        Store st;
        std::string err;
        const uint64_t one_half_budget = one_bytes + one_bytes / 2;
        CHECK(st.open(d, id, one_half_budget, err, true));
        SavedConversation base = make_conv(21);
        base.hits = 5;
        std::vector<int32_t> ext_ids = base.live.ids;
        for (int i = 0; i < 16; ++i) ext_ids.push_back(21000 + i);
        SavedConversation ext = image(ext_ids, {});   // ext.hits == 0
        CHECK(st.put(std::move(base), 1ull << 30));
        st.flush();
        CHECK(st.put(std::move(ext), 1ull << 30));
        st.flush();
        CHECK(st.stats().evicted >= 1);
        const auto pe = prompt_at(ext_ids, ext_ids.size());
        const auto me = st.best(pe.data(), pe.size(), {}, 0);
        SavedConversation got;
        CHECK(me.tokens == (int64_t) ext_ids.size() && st.load(me, got, err));
        CHECK(got.hits == 6);   // inherited 5 before base was evicted + 1 from load
        remove_dir(d);
    }

    // 5. Image prefix rules & same-snapshot rewrite: adding an image at the new turn inherits prefix hits,
    // changing an earlier image does not, and rewriting the same snapshot preserves max(old.hits, fresh.hits).
    {
        const std::string d = dir + "-imgs-rewrite";
        remove_dir(d);
        Store st;
        std::string err;
        CHECK(st.open(d, id, 1ull << 30, err, true));
        SavedConversation base = make_conv(31);
        const ConversationImageKey img_early{10, 0xAAAULL};
        const ConversationImageKey img_early_alt{10, 0xBBBULL};
        const ConversationImageKey img_late{52, 0xCCCULL};
        base.live.imgs = {img_early};
        base.hits = 5;
        const std::vector<int32_t> base_ids = base.live.ids;
        CHECK(st.put(SavedConversation(base), 1ull << 30));
        st.flush();

        // Same-snapshot rewrite with lower fresh.hits keeps old.hits (5), then higher fresh.hits (8) wins.
        SavedConversation same_low = base;
        same_low.hits = 1;
        CHECK(st.put(std::move(same_low), 1ull << 30));
        st.flush();
        const auto pb_img = prompt_at(base_ids, base_ids.size());
        SavedConversation got;
        auto m = st.best(pb_img.data(), pb_img.size(), {img_early}, 0);
        CHECK(m.tokens == (int64_t) base_ids.size() && st.load(m, got, err) && got.hits == 6);
        SavedConversation same_high = base;
        same_high.hits = 8;
        CHECK(st.put(std::move(same_high), 1ull << 30));
        st.flush();

        // Adding a new image at the new turn inherits the 8 hits.
        std::vector<int32_t> ext_ids = base_ids;
        for (int i = 0; i < 16; ++i) ext_ids.push_back(31000 + i);
        SavedConversation added_img = image(ext_ids, {});
        added_img.live.imgs = {img_early, img_late};
        CHECK(st.put(std::move(added_img), 1ull << 30));
        st.flush();
        const auto pe = prompt_at(ext_ids, ext_ids.size());
        m = st.best(pe.data(), pe.size(), {img_early, img_late}, 0);
        CHECK(m.tokens == (int64_t) ext_ids.size() && st.load(m, got, err) && got.hits == 9);

        // Changing an earlier image does NOT inherit the prefix's hits.
        SavedConversation changed_img = image(ext_ids, {});
        changed_img.live.imgs = {img_early_alt, img_late};
        CHECK(st.put(std::move(changed_img), 1ull << 30));
        st.flush();
        m = st.best(pe.data(), pe.size(), {img_early_alt, img_late}, 0);
        CHECK(m.tokens == (int64_t) ext_ids.size() && st.load(m, got, err) && got.hits == 1);
        remove_dir(d);
    }
}

}  // namespace conversation_store_test
