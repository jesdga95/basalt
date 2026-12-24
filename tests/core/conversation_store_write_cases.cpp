// tests/core/conversation_store_write_cases.cpp - conversation_store_test cases for the writers: queued and streamed writes,
// failures, the budget and the same name written again.
#include "conversation_store_fixture.hpp"
#include "../../src/core/conversation_store_format.hpp"

using namespace basalt::core;

namespace conversation_store_test {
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

// clear() drops this setting's conversations, queued or written, and the files nothing uses; another setting's files in the
// folder stay, a store opened on the folder afterwards finds nothing of this setting's, and the store takes writes again.
void cleared_store(const std::string& dir, uint64_t id) {
    std::string err;
    std::vector<int32_t> ids, more;
    const SavedConversation a = shaped(kShapes[0], ids);
    const SavedConversation other = shaped(kShapes[1], more);
    {
        Store st;
        CHECK(st.open(dir, id + 1, 1ull << 30, err));
        CHECK(st.write(source(other), err));
    }
    const auto others = dir_files(dir);
    CHECK(!others.empty());
    const std::vector<int32_t> p = prompt_at(ids, ids.size());
    Store st;
    CHECK(st.open(dir, id, 1ull << 30, err));
    CHECK(st.clear().conversations == 0);   // nothing stored yet
    CHECK(st.write(source(a), err));
    CHECK(st.put(SavedConversation(other), 1ull << 30));   // one more, which the writer may still hold
    st.flush();
    const auto stored = dir_files(dir);
    CHECK(stored.size() > others.size() && st.stats().files == 2);
    const auto gone = st.clear();
    CHECK(gone.conversations == 2 && gone.bytes > 0);
    CHECK(st.stats().files == 0 && st.queued_bytes() == 0);
    CHECK(st.best(p.data(), p.size(), {}, true).tokens == 0);
    CHECK(dir_files(dir) == others);   // this setting's files are gone, the other's are as they were
    {
        Store again;
        CHECK(again.open(dir, id, 1ull << 30, err));
        CHECK(again.stats().files == 0 && again.best(p.data(), p.size(), {}, true).tokens == 0);
    }
    // an image still queued when clear() runs is never stored, or its file is removed when the writer ends
    CHECK(st.put(SavedConversation(a), 1ull << 30));
    CHECK(st.clear().conversations == 1);
    st.flush();
    CHECK(!st.holds(a.live.ids, a.live.imgs, a.cvec) && st.stats().files == 0);
    CHECK(dir_files(dir) == others);
    CHECK(st.write(source(a), err) && st.holds(a.live.ids, a.live.imgs, a.cvec));   // usable again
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
    const SavedConversation same = chat(old_ids, {{old_ids.size(), ConversationCheckpoint::kTurnEnd}});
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
        CHECK(same_state(replacement.live, same.checkpoints[0]) && same_kv(replacement.kv, same.kv));
        CHECK(d.stats().files == 2 && files_of(dir, 0).size() == 2 && files_of(dir, 's').size() == 1);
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

// A host allocation that fails while a conversation is read back (Windows refuses one at its commit limit, whatever
// RAM is free) ends that load with an error, not with an exception out of the store: the file stays, and the next load
// of the same match reads it.
void failed_allocation_in_load(const std::string& dir, uint64_t id) {
    std::string err;
    std::vector<int32_t> ids;
    const SavedConversation x = shaped(kShapes[0], ids);
    const std::vector<int32_t> p = prompt_at(ids, ids.size());
    Store st;
    CHECK(st.open(dir, id, 1ull << 30, err));
    CHECK(st.write(source(x), err));
    const auto m = st.best(p.data(), p.size(), {}, true);
    CHECK(m.tokens == (int64_t) ids.size());
    SavedConversation got;
    fail_new_of = ids.size() * sizeof(int32_t);   // the entry's tokens, copied at the start of the read
    CHECK(!st.load(m, got, err) && err == "conversation store: allocation failed");
    CHECK(fail_new_of == 0 && st.stats().files == 1);
    fail_new_of = 0;
    CHECK(st.load(m, got, err));
    CHECK(same_state(got.live, x.live) && same_kv(got.kv, x.kv));
    remove_dir(dir);
}

// A host allocation that fails inside the background writer() thread drops the queued write cleanly instead of
// terminating the process; the store stays usable and a later write succeeds and reloads.
void failed_allocation_in_writer(const std::string& dir, uint64_t id) {
    std::string err;
    std::vector<int32_t> ids;
    const SavedConversation x = shaped(kShapes[0], ids);
    const std::vector<int32_t> p = prompt_at(ids, ids.size());
    uint64_t table_bytes = 0;
    {
        Store probe;
        CHECK(probe.open(dir + "-probe", id, 1ull << 30, err));
        CHECK(probe.write(source(x), err));
        const std::vector<std::string> files = files_of(dir + "-probe", 0);
        CHECK(files.size() == 1);
        if (!files.empty()) {
            const std::string path = dir + "-probe/" + files[0];
            uint64_t file_bytes = 0;
            conversation_store_format::ReadFd rf(path);
            conversation_store_format::Header h{};
            std::vector<conversation_store_format::Section> tab;
            std::vector<uint64_t> hashes;
            CHECK(rf.fd >= 0 && basalt::platform::file_size(path, file_bytes) &&
                  conversation_store_format::read_index(rf.fd, file_bytes, h, tab, hashes, err));
            table_bytes = h.table_bytes;
        }
        remove_dir(dir + "-probe");
    }
    CHECK(table_bytes > 0);
    Store st;
    CHECK(st.open(dir, id, 1ull << 30, err));
    {
        auto held = ConversationStoreFixture::hold_writer(st);
        CHECK(st.put(SavedConversation(x), 1ull << 30));
        fail_new_of = x.kv.size() * 5 * sizeof(uint64_t);   // fails rates(img.kv.size()) inside write_job()
    }
    st.flush();
    CHECK(fail_new_of == 0);
    fail_new_of = 0;
    CHECK(st.stats().dropped == 1 && st.stats().files == 0 && st.queued_bytes() == 0 && files_of(dir, 0).empty());
    {
        auto held = ConversationStoreFixture::hold_writer(st);
        CHECK(st.put(SavedConversation(x), 1ull << 30));
        fail_new_of = table_bytes;   // fails table.resize() inside writer()'s post-write read_index()
    }
    st.flush();
    CHECK(fail_new_of == 0);
    fail_new_of = 0;
    CHECK(st.stats().dropped == 2 && st.stats().files == 0 && st.queued_bytes() == 0 && files_of(dir, 0).empty());
    CHECK(st.put(SavedConversation(x), 1ull << 30));
    st.flush();
    CHECK(st.stats().files == 1);
    const auto m = st.best(p.data(), p.size(), {}, true);
    SavedConversation got;
    CHECK(m.tokens == (int64_t) ids.size() && st.load(m, got, err));
    CHECK(same_state(got.live, x.live) && same_kv(got.kv, x.kv));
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
    Store st;
    CHECK(st.open(dir, id, 1ull << 30, err));
    CHECK(st.put(image(a_ids, {1000}), 1ull << 30) && st.put(SavedConversation(b), 1ull << 30));
    st.flush();
    const std::vector<int32_t> p = prompt_at(b_ids, b_ids.size());
    const auto m = st.best(p.data(), p.size(), {}, true);
    CHECK(m.tokens == (int64_t) b_ids.size());
    // Rewriting a replaces its entry and shifts b.
    CHECK(st.put(image(a_ids, {1000}), 1ull << 30));
    st.flush();
    SavedConversation got;
    CHECK(st.load_bytes(m) > 0 && st.load(m, got, err));
    CHECK(got.live.ids == b_ids && same_state(got.live, b.live) && same_kv(got.kv, b.kv));
    // Rewriting b invalidates its old match.
    CHECK(st.put(SavedConversation(b), 1ull << 30));
    st.flush();
    CHECK(st.load_bytes(m) == 0 && !st.load(m, got, err));
    CHECK(st.stats().files == 2 && st.stats().evicted == 0);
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
// written but not put in place, so it evicts nothing. A read-held conversation that cannot be evicted leaves
// insufficient room for a new write, without removing the current conversation.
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
    {   // A direct streamed write reserves its footprint while reading its source.
        Store direct;
        CHECK(direct.open(dir + "-active", id, std::max(state, one) + 1, err));
        bool attempted = false;
        CHECK(direct.write(source(x), err, [&] {
            if (attempted) return;
            attempted = true;
            CHECK(direct.stats().counted >= state);
            CHECK(!direct.put(SavedConversation(y), 1ull << 30));
            CHECK(direct.stats().refused_budget == 1);
        }));
        CHECK(attempted && direct.holds(ids, {}, true));
        CHECK(direct.stats().counted == dir_bytes(dir + "-active"));
        remove_dir(dir + "-active");
    }
    Store st;
    CHECK(st.open(dir, id, one + one / 2, err));
    const std::vector<int32_t> p = prompt_at(ids, ids.size());
    const auto m = st.best(p.data(), p.size(), {}, true);
    SavedConversation whole, part;
    std::unique_ptr<ConversationKvRead> kv;
    CHECK(m.tokens == (int64_t) ids.size() && st.load(m, whole, err) && st.load(m, part, err, &kv) && kv);
    // The read holds x's files. Refuse y before writing anything, without losing x.
    CHECK(!st.may_take(source(y).bytes()));
    CHECK(!st.write(source(y), err));
    CHECK(st.stats().files == 1 && st.stats().evicted == 0 && st.holds(ids, {}, true));
    CHECK(st.stats().counted <= st.stats().budget);
    std::vector<ConversationKv> got;
    CHECK(kv && read_kv(*kv, part.kv, got, err) && same_kv(got, whole.kv));   // the read goes on, undestroyed
    kv.reset();
    CHECK(dir_bytes(dir) == one);   // the original conversation is still indexed
    CHECK(!st.holds(other, {}, true));
    CHECK(st.write(source(y), err) && st.holds(other, {}, true));
    CHECK(st.stats().counted <= st.stats().budget);
    remove_dir(dir);
}

// A queued write counts against the budget: the queued image counts by its estimate before any file exists, and a
// second image that cannot stay beside it is refused while the first write is still queued or under way (nothing is
// evictable, so no write is evicted early).
void queued_writes_count_against_budget(const std::string& dir, uint64_t id) {
    std::string err;
    std::vector<int32_t> ids, other(9001);
    for (size_t i = 0; i < other.size(); ++i) other[i] = (int32_t) (i * 5 + 2);
    const SavedConversation a = shaped(kShapes[1], ids);   // the largest shape: its write takes milliseconds
    const SavedConversation b = image(other, {1000});
    Store st;
    CHECK(st.open(dir, id, a.bytes(), err));   // a budget one image fills exactly: two cannot stay together
    {
        auto held = ConversationStoreFixture::hold_writer(st);
        CHECK(st.put(SavedConversation(a), 1ull << 30));
        CHECK(st.stats().counted > 0 && st.queued_bytes() > 0);   // before any file exists
        CHECK(!st.put(SavedConversation(b), 1ull << 30));   // nothing evictable: a's write is not evicted early
        CHECK(st.stats().refused_budget == 1);
    }
    st.flush();
    CHECK(st.stats().written >= 1);
    remove_dir(dir);
}

// Files a read holds open count against the budget: after clear() dropped the conversation, the part files its read
// still holds stay counted and the read is not destroyed; an image that does not fit what is left is refused (nothing
// is evictable), and once the read is closed the held files go and the refusal gives way to admission.
void read_held_files_count_against_budget(const std::string& dir, uint64_t id) {
    std::string err;
    std::vector<int32_t> ids, other(9001);
    for (size_t i = 0; i < other.size(); ++i) other[i] = (int32_t) (i * 5 + 2);
    const SavedConversation x = shaped(kShapes[0], ids);
    const SavedConversation y = image(other, {1000});
    uint64_t x_files = 0, held = 0;
    {   // measure x's footprint on disk and the part files a read of x still holds after clear() dropped its entry
        Store probe;
        CHECK(probe.open(dir + "-sizes", id, 1ull << 30, err));
        CHECK(probe.write(source(x), err));
        x_files = probe.stats().counted;   // x's files as the budget counts them
        const std::vector<int32_t> p = prompt_at(ids, ids.size());
        const auto m = probe.best(p.data(), p.size(), {}, true);
        SavedConversation pw;
        std::unique_ptr<ConversationKvRead> pkv;
        CHECK(m.tokens == (int64_t) ids.size() && probe.load(m, pw, err, &pkv) && pkv);
        CHECK(probe.clear().conversations == 1);
        held = probe.stats().counted;   // the read-held part files
        CHECK(held > 0);
        pkv.reset();
        remove_dir(dir + "-sizes");
    }
    // the budget leaves room for x's files and for y alone, but not for the read-held files beside y: y is refused
    // while the read is open (nothing evictable makes room), and admitted once the read closed and the held files went
    const uint64_t budget = std::max(x_files, y.bytes()) + (4ull << 20);
    Store st;
    CHECK(st.open(dir, id, budget, err));
    CHECK(st.write(source(x), err));
    const std::vector<int32_t> p = prompt_at(ids, ids.size());
    const auto m = st.best(p.data(), p.size(), {}, true);
    SavedConversation whole, part;
    std::unique_ptr<ConversationKvRead> kv;
    CHECK(m.tokens == (int64_t) ids.size() && st.load(m, whole, err) && st.load(m, part, err, &kv) && kv);
    CHECK(st.clear().conversations == 1);
    CHECK(st.stats().files == 0 && st.stats().counted > 0);   // the read still holds x's part files: they count
    CHECK(st.stats().counted == dir_bytes(dir));   // includes the conversation file held by the read
    CHECK(!st.put(SavedConversation(y), 1ull << 30));   // nothing evictable: the held files beside y are over budget
    CHECK(st.stats().refused_budget == 1);
    std::vector<ConversationKv> got;
    CHECK(kv && read_kv(*kv, part.kv, got, err) && same_kv(got, whole.kv));   // the read goes on, undestroyed
    kv.reset();
    CHECK(st.stats().counted == 0);   // the read closed: the held files went
    CHECK(st.put(SavedConversation(y), 1ull << 30));
    st.flush();
    CHECK(st.stats().files == 1 && st.holds(y.live.ids, y.live.imgs, y.cvec));
    remove_dir(dir);
}

// Refusal at the projected budget boundary, then release after an LRU trim: while a's write is queued, a second
// image is refused (nothing is evictable).  Once a is on disk and jobless, the same image is over the projected
// boundary but room is made by evicting a (LRU), and it is queued and written.
void refusal_releases_after_lru_trim(const std::string& dir, uint64_t id) {
    std::string err;
    std::vector<int32_t> ids, other(13001);
    for (size_t i = 0; i < other.size(); ++i) other[i] = (int32_t) (i * 5 + 2);
    const SavedConversation a = shaped(kShapes[1], ids);   // the largest shape: its write takes milliseconds
    const SavedConversation b = image(other, {1000});
    uint64_t files_bytes = 0;
    {   // measure what a's files hold once written: the budget holds them, and not a and b together
        Store probe;
        CHECK(probe.open(dir + "-sizes", id, 1ull << 30, err));
        CHECK(probe.put(SavedConversation(a), 1ull << 30));
        probe.flush();
        files_bytes = probe.stats().bytes;
        remove_dir(dir + "-sizes");
    }
    Store st;
    CHECK(st.open(dir, id, std::max<uint64_t>(a.bytes(), files_bytes) + 1, err));
    {
        auto held = ConversationStoreFixture::hold_writer(st);
        CHECK(st.put(SavedConversation(a), 1ull << 30));
        CHECK(!st.put(SavedConversation(b), 1ull << 30));   // the projected total is over and nothing is evictable
        CHECK(st.stats().refused_budget == 1);
    }
    st.flush();   // a is written; its files fit the budget, so nothing was trimmed
    // a is on disk and jobless now: the second put(b) is over the projected boundary, makes room by evicting a
    // (LRU trim), and is queued — race-free
    CHECK(st.fits(b.bytes(), 1ull << 30));   // reclaimable blocks are part of the LRU room, not only metadata
    CHECK(st.put(SavedConversation(b), 1ull << 30));
    CHECK(st.stats().evicted >= 1);
    st.flush();
    CHECK(st.stats().files == 1 && st.holds(b.live.ids, b.live.imgs, b.cvec));
    remove_dir(dir);

}

// A conversation queued again under the name of the file a read holds open: written, its new file stays when the read
// closes; not written, the old file stays too - a failed replacement never drops the snapshot it would replace.
// A write from a source of a conversation that is queued takes its place in the queue's books.  The RAM figures
// of a write and of a read that leaves the K/V in its files.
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
        const bool again = st.stats().files == 1;   // written or not, exactly one conversation stays
        CHECK(again);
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

namespace {

// Independent scalar reference XXH64 implementation used only for parity verification.
uint64_t ref_xxh64(const void* data, size_t n, uint64_t seed) {
    constexpr uint64_t P1 = 11400714785074694791ull;
    constexpr uint64_t P2 = 14029467366897019727ull;
    constexpr uint64_t P3 = 1609587929392839161ull;
    constexpr uint64_t P4 = 9650029242287828579ull;
    constexpr uint64_t P5 = 2870177450012600261ull;
    auto rl = [](uint64_t x, int r) { return (x << r) | (x >> (64 - r)); };
    auto ld64 = [](const uint8_t* p) { uint64_t v; std::memcpy(&v, p, 8); return v; };
    auto ld32 = [](const uint8_t* p) { uint32_t v; std::memcpy(&v, p, 4); return v; };
    auto rd = [&](uint64_t acc, uint64_t in) { return rl(acc + in * P2, 31) * P1; };
    auto mg = [&](uint64_t acc, uint64_t v) { return (acc ^ rd(0, v)) * P1 + P4; };
    const uint8_t* p = static_cast<const uint8_t*>(data);
    size_t rem = n;
    uint64_t h;
    if (rem >= 32) {
        uint64_t a = seed + P1 + P2, b = seed + P2, c = seed, d = seed - P1;
        while (rem >= 32) {
            a = rd(a, ld64(p));
            b = rd(b, ld64(p + 8));
            c = rd(c, ld64(p + 16));
            d = rd(d, ld64(p + 24));
            p += 32;
            rem -= 32;
        }
        h = rl(a, 1) + rl(b, 7) + rl(c, 12) + rl(d, 18);
        h = mg(h, a);
        h = mg(h, b);
        h = mg(h, c);
        h = mg(h, d);
    } else {
        h = seed + P5;
    }
    h += static_cast<uint64_t>(n);
    while (rem >= 8) { h = rl(h ^ rd(0, ld64(p)), 27) * P1 + P4; p += 8; rem -= 8; }
    if (rem >= 4) { h = rl(h ^ static_cast<uint64_t>(ld32(p)) * P1, 23) * P2 + P3; p += 4; rem -= 4; }
    while (rem > 0) { h = rl(h ^ static_cast<uint64_t>(*p) * P5, 11) * P1; ++p; --rem; }
    h ^= h >> 33;
    h *= P2;
    h ^= h >> 29;
    h *= P3;
    h ^= h >> 32;
    return h;
}

}  // namespace

// Verifies 2x-unrolled XXH64, streaming Xxh64Stream prefix hashing, and parallel hash_srcs against scalar references.
void xxh64_and_parallel_hash_parity() {
    namespace fmt = basalt::core::conversation_store_format;
    const uint64_t seeds[] = {0ull, 1ull, 2ull, 7ull, 131ull, 0x9e3779b185ebca87ull, UINT64_MAX};

    // Known canonical XXH64 empty-input vector and nullptr handling.
    CHECK(conversation_store_hash(nullptr, 0, 0) == 0xef46db3751d8e999ull);
    for (uint64_t seed : seeds) {
        CHECK(conversation_store_hash(nullptr, 0, seed) == ref_xxh64(nullptr, 0, seed));
        fmt::Xxh64Stream s(seed);
        CHECK(s.digest() == ref_xxh64(nullptr, 0, seed));
        s.update(nullptr, 0);
        CHECK(s.digest() == ref_xxh64(nullptr, 0, seed));
    }

    // Lengths 0..512 and unaligned offsets 0..15 across multiple seeds.
    std::vector<uint8_t> buf(600);
    for (size_t i = 0; i < buf.size(); ++i) buf[i] = static_cast<uint8_t>((i * 223 + 37) ^ (i >> 3));
    for (uint64_t seed : seeds) {
        for (size_t len = 0; len <= 512; ++len) {
            const uint64_t want = ref_xxh64(buf.data(), len, seed);
            CHECK(conversation_store_hash(buf.data(), len, seed) == want);
        }
        for (size_t off = 1; off < 16; ++off) {
            for (size_t len : {size_t(0), size_t(1), size_t(4), size_t(7), size_t(8), size_t(15), size_t(31),
                               size_t(32), size_t(33), size_t(63), size_t(64), size_t(65), size_t(95), size_t(96),
                               size_t(127), size_t(128), size_t(129), size_t(257)}) {
                CHECK(conversation_store_hash(buf.data() + off, len, seed) == ref_xxh64(buf.data() + off, len, seed));
            }
        }
    }

    // Non-destructive streaming digest at every byte boundary 0..256 and across diverse chunk sizes.
    for (uint64_t seed : {uint64_t(0), uint64_t(1), uint64_t(0x123456789abcdef0ull)}) {
        fmt::Xxh64Stream byte_stream(seed);
        CHECK(byte_stream.digest() == ref_xxh64(buf.data(), 0, seed));
        for (size_t i = 0; i < 256; ++i) {
            byte_stream.update(buf.data() + i, 1);
            CHECK(byte_stream.digest() == ref_xxh64(buf.data(), i + 1, seed));
        }
        for (size_t step : {size_t(3), size_t(7), size_t(13), size_t(31), size_t(32), size_t(33),
                            size_t(63), size_t(64), size_t(65), size_t(97)}) {
            byte_stream.reset(seed);
            size_t pos = 0;
            while (pos < 512) {
                const size_t n = std::min(step, size_t(512) - pos);
                byte_stream.update(buf.data() + pos, n);
                pos += n;
                CHECK(byte_stream.digest() == ref_xxh64(buf.data(), pos, seed));
            }
        }
    }

    // Multi-MB one-shot + streaming parity.
    {
        const size_t big_n = (3u << 20) + 137;
        std::vector<uint8_t> big(big_n);
        for (size_t i = 0; i < big_n; ++i) big[i] = static_cast<uint8_t>((i * 131 + 19) ^ (i >> 11));
        const uint64_t want = ref_xxh64(big.data(), big_n, 42);
        CHECK(conversation_store_hash(big.data(), big_n, 42) == want);
        fmt::Xxh64Stream s(42);
        size_t pos = 0;
        for (size_t chunk : {size_t(17), size_t(32), size_t(65537), size_t(1u << 20), size_t(500000), big_n}) {
            const size_t n = std::min(chunk, big_n - pos);
            s.update(big.data() + pos, n);
            pos += n;
            CHECK(s.digest() == ref_xxh64(big.data(), pos, 42));
            if (pos == big_n) break;
        }
        CHECK(s.digest() == want);
    }

    // Incremental prefix key_from_ids_hash parity against key_of (with empty, sorted, and unsorted images).
    {
        std::vector<int32_t> ids(fmt::kBlockCells * 8);
        for (size_t i = 0; i < ids.size(); ++i) ids[i] = static_cast<int32_t>(i * 37 - 11);
        const std::vector<std::vector<ConversationImageKey>> img_sets = {
            {},
            {{100, 0xaaa1ull}, {4096, 0xbbb2ull}, {12287, 0xccc3ull}, {20000, 0xddd4ull}},
            {{20000, 0xddd4ull}, {100, 0xaaa1ull}, {12288, 0xeee5ull}, {4095, 0xfff6ull}},
        };
        for (bool cvec : {true, false}) {
            for (const auto& imgs : img_sets) {
                fmt::Xxh64Stream stream(cvec ? 1 : 2);
                for (int64_t b = 0; b < 8; ++b) {
                    const size_t c0 = static_cast<size_t>(b * fmt::kBlockCells);
                    stream.update(ids.data() + c0, static_cast<size_t>(fmt::kBlockCells) * sizeof(int32_t));
                    const size_t len = c0 + static_cast<size_t>(fmt::kBlockCells);
                    CHECK(fmt::key_from_ids_hash(stream.digest(), len, imgs) == fmt::key_of(ids.data(), len, imgs, cvec));
                }
            }
        }
    }

    // Parallel hash_srcs parity: multi-source, single-large-source, mixed view+copy, kLive seed, and failure.
    {
        fmt::Aligned stage(fmt::kStage);
        CHECK(stage.p != nullptr);

        // Multi-source viewable payload across heterogeneous sources.
        std::vector<std::vector<uint8_t>> bufs(6);
        const size_t sizes[6] = {(2u << 20) + 17, (3u << 20), 65539, (4u << 20) + 511, 13, (1u << 20) + 1};
        for (size_t i = 0; i < 6; ++i) {
            bufs[i].resize(sizes[i]);
            for (size_t j = 0; j < sizes[i]; ++j) bufs[i][j] = static_cast<uint8_t>((i * 53 + j * 19) ^ (j >> 7));
        }
        fmt::Srcs srcs;
        for (size_t i = 0; i < 6; ++i)
            fmt::add(srcs, fmt::kK + static_cast<uint32_t>(i % 5), static_cast<uint32_t>(i), sizes[i],
                     fmt::host_bytes(bufs[i].data(), sizes[i]));
        // Add a kLive-indexed source to verify 32-bit wrap seed parity.
        fmt::add(srcs, fmt::kGdn, fmt::kLive, sizes[2], fmt::host_bytes(bufs[2].data(), sizes[2]));
        const uint64_t total_blocks = fmt::number_blocks(srcs);
        std::vector<uint64_t> got;
        CHECK(fmt::hash_srcs(srcs, stage, got));
        CHECK(got.size() == total_blocks);
        for (const auto& s : srcs) {
            const uint64_t seed = s.s.kind * 131u + s.s.index;
            for (uint64_t from = 0; from < s.s.bytes; from += fmt::kBlock) {
                const uint64_t n = std::min(fmt::kBlock, s.s.bytes - from);
                const uint8_t* p = s.view(from, n);
                CHECK(p != nullptr && got[s.s.first_hash + from / fmt::kBlock] == ref_xxh64(p, static_cast<size_t>(n), seed));
            }
        }

        // Single large viewable source spanning multiple hash blocks.
        {
            const size_t single_n = (6u << 20) + 29;
            std::vector<uint8_t> single_buf(single_n);
            for (size_t j = 0; j < single_n; ++j) single_buf[j] = static_cast<uint8_t>((j * 41 + 9) ^ (j >> 9));
            fmt::Srcs single;
            fmt::add(single, fmt::kGdn, 0, single_n, fmt::host_bytes(single_buf.data(), single_n));
            const uint64_t n_blk = fmt::number_blocks(single);
            std::vector<uint64_t> got_single;
            CHECK(fmt::hash_srcs(single, stage, got_single));
            CHECK(got_single.size() == n_blk);
            const uint64_t seed = single[0].s.kind * 131u + single[0].s.index;
            for (uint64_t from = 0; from < single_n; from += fmt::kBlock) {
                const uint64_t n = std::min(fmt::kBlock, static_cast<uint64_t>(single_n) - from);
                CHECK(got_single[from / fmt::kBlock] == ref_xxh64(single_buf.data() + from, static_cast<size_t>(n), seed));
            }
        }

        // Mixed viewable + copy-only blocks in the same Srcs list.
        fmt::Srcs mixed;
        fmt::add(mixed, fmt::kK, 0, sizes[3], fmt::host_bytes(bufs[3].data(), sizes[3]));
        {
            ConversationBytes alternating;
            alternating.size = sizes[1];
            const uint8_t* raw = bufs[1].data();
            alternating.read = [raw](uint64_t o, uint8_t* d, uint64_t n) {
                std::memcpy(d, raw + o, static_cast<size_t>(n));
                return true;
            };
            alternating.view = [raw](uint64_t o, uint64_t) -> const uint8_t* {
                return ((o / fmt::kBlock) % 2 == 0) ? (raw + o) : nullptr;
            };
            fmt::add(mixed, fmt::kV, 0, sizes[1], std::move(alternating));
        }
        fmt::number_blocks(mixed);
        std::vector<uint64_t> got_mixed;
        CHECK(fmt::hash_srcs(mixed, stage, got_mixed));
        for (const auto& s : mixed) {
            const uint64_t seed = s.s.kind * 131u + s.s.index;
            for (uint64_t from = 0; from < s.s.bytes; from += fmt::kBlock) {
                const uint64_t n = std::min(fmt::kBlock, s.s.bytes - from);
                std::vector<uint8_t> tmp(static_cast<size_t>(n));
                CHECK(s.copy(from, tmp.data(), n));
                CHECK(got_mixed[s.s.first_hash + from / fmt::kBlock] == ref_xxh64(tmp.data(), tmp.size(), seed));
            }
        }

        // Copy failure returns false cleanly.
        fmt::Srcs failing;
        fmt::add(failing, fmt::kK, 0, sizes[3], fmt::host_bytes(bufs[3].data(), sizes[3]));
        ConversationBytes bad;
        bad.size = sizes[1];
        bad.read = [](uint64_t, uint8_t*, uint64_t) { return false; };
        fmt::add(failing, fmt::kV, 0, sizes[1], std::move(bad));
        fmt::number_blocks(failing);
        std::vector<uint64_t> bad_hashes;
        CHECK(!fmt::hash_srcs(failing, stage, bad_hashes));
    }
}

// A queued replacement of a persisted snapshot that fails to write leaves the persisted snapshot alone: put()
// used to remove the previous file at queue time, before the replacement had been written, so any write
// failure after that - a writer-lock timeout included - lost both copies.  The failure here is forced by
// putting a directory where the write's temporary file goes (the same blocker same_name_again uses), and the
// second half holds the writer lock briefly, which a queued write must wait out and then land.
void put_failure_keeps_stored(const std::string& dir, uint64_t id) {
    std::string err;
    std::vector<int32_t> ids(8192);
    for (size_t i = 0; i < ids.size(); ++i) ids[i] = (int32_t) (i * 7 + 3);
    const SavedConversation img = image(ids, {});
    {
        Store st;
        CHECK(st.open(dir, id, 1ull << 30, err));
        CHECK(st.put(SavedConversation(img), 1ull << 30));
        st.flush();
        CHECK(st.stats().files == 1 && st.holds(ids, {}, 0));
        const std::vector<std::string> names = files_of(dir, 0);
        CHECK(names.size() == 1);
        if (names.empty()) return;
        const std::string path = dir + "/" + names[0];
        uint64_t sz = 0;
        CHECK(basalt::platform::file_size(path, sz) && sz > 0);
        // the replacement cannot be written: its temporary file is a directory
        const std::string blocker = path + "." + std::to_string((long long) basalt::platform::process_id()) + ".tmp";
        CHECK(basalt::platform::make_dirs(blocker));
        CHECK(st.put(SavedConversation(img), 1ull << 30));
        st.flush();
        CHECK(st.stats().files == 1 && basalt::platform::file_size(path, sz) && st.holds(ids, {}, 0));
        SavedConversation got;
        const std::vector<int32_t> p = prompt_at(ids, ids.size());
        const auto m = st.best(p.data(), p.size(), {}, 0);
        CHECK(m.tokens == (int64_t) ids.size() && st.load(m, got, err) && same_kv(got.kv, img.kv));
        std::error_code ec;
        std::filesystem::remove_all(std::filesystem::path(std::u8string(blocker.begin(), blocker.end())), ec);
        // a writer lock held briefly: the queued write waits for it and lands
        basalt::platform::FileLock held;
        CHECK(basalt::platform::lock_file(dir + "/.shared/writer", held));
        CHECK(st.put(SavedConversation(img), 1ull << 30));
        std::this_thread::sleep_for(std::chrono::milliseconds(300));
        basalt::platform::unlock_file(held);
        st.flush();
        CHECK(st.stats().files == 1 && st.holds(ids, {}, 0));
    }
    {   // after a restart the snapshot is there as before
        Store st;
        CHECK(st.open(dir, id, 1ull << 30, err) && st.stats().files == 1 && st.holds(ids, {}, 0));
    }
    remove_dir(dir);
}

namespace {
// A file whose write time is `age` ago, on the clock list_files gives.
void aged_file(const std::string& path, int64_t age_seconds) {
    std::FILE* f = basalt::platform::open_file_utf8(path, "wb");
    CHECK(f != nullptr);
    if (f) { std::fputc(1, f); std::fclose(f); }
    std::error_code ec;
    const std::string utf8 = path;
    std::filesystem::last_write_time(std::filesystem::path(std::u8string(utf8.begin(), utf8.end())),
                                     std::filesystem::file_time_type::clock::now() -
                                         std::chrono::seconds(age_seconds),
                                     ec);
    CHECK(!ec);
}
}  // namespace

// The directory lock is fail-closed: a second open while another holder owns .shared/lock reports failure and
// deletes nothing (a two-hour-old .tmp marker survives), and retrying on the same object after the holder lets
// go opens cleanly.  A lock path that cannot be opened at all (a directory in its place) fails promptly, not
// after a contention wait, and .shared itself must be creatable.  clear() under a held directory lock drops
// nothing.
void dir_lock_fail_closed(const std::string& dir, uint64_t id) {
    std::string err;
    // a permanent error: .shared/lock is a directory, so the lock cannot even be opened
    {
        CHECK(basalt::platform::make_dirs(dir + "/.shared/lock"));
        aged_file(dir + "/marker.tmp", 7200);
        Store st;
        const auto t0 = std::chrono::steady_clock::now();
        CHECK(!st.open(dir, id, 1ull << 30, err));
        const auto waited = std::chrono::duration_cast<std::chrono::milliseconds>(
                                std::chrono::steady_clock::now() - t0).count();
        CHECK(waited < 2000);   // a permanent error is prompt, not a contention timeout
        uint64_t sz = 0;
        CHECK(basalt::platform::file_size(dir + "/marker.tmp", sz));
        std::error_code ec;
        const std::string shared = dir + "/.shared";
        std::filesystem::remove_all(std::filesystem::path(std::u8string(shared.begin(), shared.end())), ec);
        CHECK(!ec);
        CHECK(st.open(dir, id, 1ull << 30, err));   // the same object retries cleanly
        CHECK(!basalt::platform::file_size(dir + "/marker.tmp", sz));   // and the stale marker is swept now
    }
    remove_dir(dir);
    // .shared that cannot be created: a file in its place
    {
        std::error_code ec;
        const std::string whole = dir;
        std::filesystem::remove_all(std::filesystem::path(std::u8string(whole.begin(), whole.end())), ec);
        CHECK(!ec);
        CHECK(basalt::platform::make_dirs(dir));
        std::FILE* f = basalt::platform::open_file_utf8(dir + "/.shared", "wb");
        CHECK(f != nullptr);
        if (f) std::fclose(f);
        Store st;
        CHECK(!st.open(dir, id, 1ull << 30, err));
        basalt::platform::remove_file(dir + "/.shared");
    }
    remove_dir(dir);
    // contention: an independent holder of .shared/lock
    {
        std::vector<int32_t> ids;
        const SavedConversation x = shaped(kShapes[0], ids);
        {
            Store a;
            CHECK(a.open(dir, id, 1ull << 30, err) && a.write(source(x), err));
        }
        aged_file(dir + "/marker.tmp", 7200);
        basalt::platform::FileLock holder;
        CHECK(basalt::platform::lock_file(dir + "/.shared/lock", holder));
        Store st;
        CHECK(!st.open(dir, id, 1ull << 30, err));   // bounded wait, then failure - not a success unlocked
        CHECK(!st.enabled());
        uint64_t sz = 0;
        CHECK(basalt::platform::file_size(dir + "/marker.tmp", sz));   // the marker survives
        basalt::platform::unlock_file(holder);
        CHECK(st.open(dir, id, 1ull << 30, err));   // retry on the same object
        CHECK(st.stats().files == 1 && !basalt::platform::file_size(dir + "/marker.tmp", sz));
        const std::vector<int32_t> p = prompt_at(ids, ids.size());
        const auto m = st.best(p.data(), p.size(), {}, 0);
        SavedConversation got;
        CHECK(m.tokens == (int64_t) ids.size() && st.load(m, got, err) && same_kv(got.kv, x.kv));
        // clear() under a held directory lock drops nothing; after release it drops the conversation
        CHECK(basalt::platform::lock_file(dir + "/.shared/lock", holder));
        CHECK(st.clear().conversations == 0 && st.stats().files == 1);
        basalt::platform::unlock_file(holder);
        CHECK(st.clear().conversations == 1 && st.stats().files == 0);
    }
    remove_dir(dir);
}
}  // namespace conversation_store_test
