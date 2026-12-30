// tests/core/conversation_store_write_cases.cpp - conversation_store_test cases for the writers: queued and streamed writes,
// failures, the budget and the same name written again.
#include "conversation_store_fixture.hpp"
#include "../../src/core/conversation_store_format.hpp"

#include <filesystem>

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
    CHECK(st.best(p.data(), p.size(), {}, 0).tokens == 0);
    CHECK(dir_files(dir) == others);   // this setting's files are gone, the other's are as they were
    {
        Store again;
        CHECK(again.open(dir, id, 1ull << 30, err));
        CHECK(again.stats().files == 0 && again.best(p.data(), p.size(), {}, 0).tokens == 0);
    }
    // an image still queued when clear() runs is never stored, or its file is removed when the writer ends
    CHECK(st.put(SavedConversation(a), 1ull << 30));
    CHECK(st.clear().conversations == 1);
    st.flush();
    CHECK(!st.holds(a.live.ids, a.live.imgs, a.adapter) && st.stats().files == 0);
    CHECK(dir_files(dir) == others);
    CHECK(st.write(source(a), err) && st.holds(a.live.ids, a.live.imgs, a.adapter));   // usable again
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
        CHECK(d.holds(img.live.ids, img.live.imgs, img.adapter) == !trimmed);
        const auto qf = dir_files(qdir), df = dir_files(ddir);
        CHECK(!qf.empty() && qf == df);
        const std::vector<int32_t> p = prompt_at(ids, ids.size());
        {   // after a restart, beside the queued write's files
            Store restarted, baseline;
            CHECK(restarted.open(ddir, id, 1ull << 30, err) && baseline.open(qdir, id, 1ull << 30, err));
            const auto m = restarted.best(p.data(), p.size(), {}, 0);
            const auto qm = baseline.best(p.data(), p.size(), {}, 0);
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
        check_kv_read(d, d.best(p.data(), p.size(), {}, 0));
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
        const auto match = d.best(prompt.data(), prompt.size(), {}, 0);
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
        const auto match = d.best(prompt.data(), prompt.size(), {}, 0);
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
        const auto updated = d.best(prompt.data(), prompt.size(), {}, 0);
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
        const auto m = st.best(p.data(), p.size(), {}, 0);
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
    // A queued replacement must still belong to the caller if preparing its index entry fails.
    auto retry = x;
    fail_new_of = ids.size() * sizeof(int32_t);
    bool failed = false;
    try {
        st.put(std::move(retry), 1ull << 30);
    } catch (const std::bad_alloc&) {
        failed = true;
    }
    fail_new_of = 0;
    CHECK(failed && st.queued_bytes() == 0 && retry.live.ids == ids);
    holds(st, y);
    if (failed && retry.live.ids == ids) {
        CHECK(st.put(std::move(retry), 1ull << 30));
        st.flush();
        holds(st, x);
    }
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
    const auto m = st.best(p.data(), p.size(), {}, 0);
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
    const auto m = st.best(p.data(), p.size(), {}, 0);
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
    const auto m = st.best(p.data(), p.size(), {}, 0);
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
        const auto m = st.best(p.data(), p.size(), {}, 0);
        CHECK(m.tokens == (int64_t) a_ids.size());
        if (touched) st.touch(m);
        CHECK(st.put(image(c_ids, {1000}), 1ull << 30));
        st.flush();
        CHECK(st.stats().files == 2 && st.holds(c_ids, {}, 0));
        CHECK(st.holds(a_ids, {}, 0) == touched && st.holds(b_ids, {}, 0) == !touched);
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
        CHECK(st.stats().files == 1 && st.stats().evicted == 0 && st.holds(small, {}, 0));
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
        CHECK(attempted && direct.holds(ids, {}, 0));
        CHECK(direct.stats().counted == dir_bytes(dir + "-active"));
        remove_dir(dir + "-active");
    }
    Store st;
    CHECK(st.open(dir, id, one + one / 2, err));
    const std::vector<int32_t> p = prompt_at(ids, ids.size());
    const auto m = st.best(p.data(), p.size(), {}, 0);
    SavedConversation whole, part;
    std::unique_ptr<ConversationKvRead> kv;
    CHECK(m.tokens == (int64_t) ids.size() && st.load(m, whole, err) && st.load(m, part, err, &kv) && kv);
    // The read holds x's files. Refuse y before writing anything, without losing x.
    CHECK(!st.may_take(source(y).bytes()));
    CHECK(!st.write(source(y), err));
    CHECK(st.stats().files == 1 && st.stats().evicted == 0 && st.holds(ids, {}, 0));
    CHECK(st.stats().counted <= st.stats().budget);
    std::vector<ConversationKv> got;
    CHECK(kv && read_kv(*kv, part.kv, got, err) && same_kv(got, whole.kv));   // the read goes on, undestroyed
    kv.reset();
    CHECK(dir_bytes(dir) == one);   // the original conversation is still indexed
    CHECK(!st.holds(other, {}, 0));
    CHECK(st.write(source(y), err) && st.holds(other, {}, 0));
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
        const auto m = probe.best(p.data(), p.size(), {}, 0);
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
    const auto m = st.best(p.data(), p.size(), {}, 0);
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
    CHECK(st.stats().files == 1 && st.holds(y.live.ids, y.live.imgs, y.adapter));
    remove_dir(dir);
}

// Refusal at the projected budget boundary, then release after an LRU trim: while a's write is queued, a second
// image is refused (nothing is evictable).  Once a is on disk and jobless, the same image is over the projected
// boundary but room is made by evicting a (LRU), and it is queued and written.
void refusal_releases_after_lru_trim(const std::string& dir, uint64_t id) {
    std::string err;
    std::vector<int32_t> ids, other(13001);
    for (size_t i = 0; i < other.size(); ++i) other[i] = (int32_t) (i * 5 + 2);
    const SavedConversation a = shaped({13001, {1000}, 0}, ids);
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
    const auto before = st.stats();
    const auto manifests = files_of(dir, 0), blocks = files_of(dir, 'b'), states = files_of(dir, 's');
    auto retry = b;
    bool failed = false;
    {
        auto held = ConversationStoreFixture::hold_writer(st);
        fail_new_of = other.size() * sizeof(int32_t);
        try {
            st.put(std::move(retry), 1ull << 30);
        } catch (const std::bad_alloc&) {
            failed = true;
        }
        CHECK(failed && fail_new_of == 0 && st.queued_bytes() == 0);
        fail_new_of = 0;
        CHECK(retry.live.ids == other && same_state(retry.live, b.live) && same_kv(retry.kv, b.kv));
        CHECK(st.stats().evicted == before.evicted && st.stats().counted == before.counted);
        CHECK(files_of(dir, 0) == manifests && files_of(dir, 'b') == blocks && files_of(dir, 's') == states);
        CHECK(st.holds(ids, {}, 0) && !st.holds(other, {}, 0));
        const auto old_prompt = prompt_at(ids, ids.size());
        const auto old_match = st.best(old_prompt.data(), old_prompt.size(), {}, 0);
        SavedConversation old;
        CHECK(st.load(old_match, old, err) && old.live.ids == ids && same_state(old.live, a.live) && same_kv(old.kv, a.kv));
    }
    CHECK(st.put(std::move(retry), 1ull << 30));
    CHECK(st.stats().evicted == before.evicted + 1);
    st.flush();
    const auto new_prompt = prompt_at(other, other.size());
    const auto new_match = st.best(new_prompt.data(), new_prompt.size(), {}, 0);
    SavedConversation landed;
    CHECK(st.stats().files == 1 && st.queued_bytes() == 0 && !st.holds(ids, {}, 0));
    CHECK(st.load(new_match, landed, err) && landed.live.ids == other && same_state(landed.live, b.live) && same_kv(landed.kv, b.kv));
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
        const auto m = st.best(p.data(), p.size(), {}, 0);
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
        if (again) check_kv_read(st, st.best(p.data(), p.size(), {}, 0));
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
        const auto m = st.best(p.data(), p.size(), {}, 0);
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
        const auto m = st.best(p.data(), p.size(), {}, 0);
        SavedConversation got;
        CHECK(m.tokens == (int64_t) ids.size() && st.load(m, got, err) && same_kv(got.kv, x.kv));
        remove_dir(dir);
    }
}

static SavedConversation extend_from(const SavedConversation& base, const std::vector<int32_t>& ids2,
                                     const std::vector<size_t>& checks) {
    SavedConversation next = image(ids2, checks);
    for (size_t i = 0; i < next.kv.size(); ++i) {
        ConversationKv& k = next.kv[i];
        const ConversationKv& old = base.kv[i];
        k.held_from = old.held_from;
        ConversationBuffer* to[5] = {&k.k, &k.v, &k.k_scale, &k.v_scale, &k.pooled};
        const ConversationBuffer* from[5] = {&old.k, &old.v, &old.k_scale, &old.v_scale, &old.pooled};
        for (int b = 0; b < 5; ++b) {
            std::vector<uint8_t> tmp(from[b]->size());
            from[b]->read(tmp.data(), 0, tmp.size());
            to[b]->visit(0, tmp.size(), [&](uint8_t* q, size_t c, size_t at) {
                std::memcpy(q, tmp.data() + at, c);
                return true;
            });
        }
    }
    return next;
}

// Streamed disk re-park with known_blocks skips reading and hashing unchanged prefix blocks while producing
// bit-identical .bcs files on disk.
void known_prefix_blocks_skip_reads(const std::string& dir, uint64_t id) {
    const auto wrap_prefix_counter = [](ConversationSource& s, int64_t prefix_cells, int64_t ib, uint64_t& prefix_reads,
                                        uint64_t& total_reads) {
        for (auto& layer : s.kv) {
            for (int k = 0; k < 5; ++k) {
                const uint64_t unit = k < 4 ? (layer.cells > 0 ? layer.parts[(size_t) k].size / (uint64_t) layer.cells : 0)
                                            : (layer.pooled_rows > 0 ? layer.parts[4].size / (uint64_t) layer.pooled_rows : 0);
                const uint64_t cutoff = unit * (uint64_t) (k < 4 ? prefix_cells : prefix_cells / ib);
                if (!layer.parts[(size_t) k].read) continue;
                layer.parts[(size_t) k].read = [read = layer.parts[(size_t) k].read, cutoff, &prefix_reads,
                                                &total_reads](uint64_t o, uint8_t* d, uint64_t n) {
                    ++total_reads;
                    if (o < cutoff) ++prefix_reads;
                    return read(o, d, n);
                };
            }
        }
    };
    std::string err;
    const int64_t ib = basalt::kernels::qsa_real_shapes().idx_block;
    std::vector<int32_t> ids1(14000);
    for (size_t i = 0; i < ids1.size(); ++i) ids1[i] = (int32_t) (i * 17 + 5);
    const SavedConversation turn1 = image(ids1, {1000});
    std::vector<int32_t> ids2 = ids1;
    ids2.resize(19000);
    for (size_t i = ids1.size(); i < ids2.size(); ++i) ids2[i] = (int32_t) (i * 19 + 9);
    SavedConversation turn2 = extend_from(turn1, ids2, {1000, 14000});
    copy_state_bytes(turn2.checkpoints[0], turn1.checkpoints[0]);
    copy_state_bytes(turn2.checkpoints[1], turn1.live);
    const std::string dir_fast = dir + "-fast", dir_ref = dir + "-ref";
    Store fast, ref;
    CHECK(fast.open(dir_fast, id, 1ull << 30, err) && ref.open(dir_ref, id, 1ull << 30, err));
    ConversationStore::DiskBlocks wb1;
    CHECK(fast.write(source(turn1), err, {}, &wb1));
    CHECK(wb1.keys.size() == 3 && wb1.stored_tokens == 14000);
    CHECK(ref.write(source(turn1), err));
    // Also verify load() returns the exact same block keys.
    const std::vector<int32_t> p1 = prompt_at(ids1, ids1.size());
    const auto m1 = fast.best(p1.data(), p1.size(), {}, 0);
    SavedConversation loaded1;
    ConversationStore::DiskBlocks lb1;
    CHECK(fast.load(m1, loaded1, err, nullptr, &lb1) && lb1.keys == wb1.keys && lb1.stored_tokens == 14000);
    const uint64_t written_before = fast.stats().written_bytes;
    ConversationSource src2 = source(turn2);
    src2.known_blocks = wb1.keys;
    uint64_t prefix_reads = 0, total_reads = 0;
    wrap_prefix_counter(src2, 3 * ConversationStore::kBlockCells, ib, prefix_reads, total_reads);
    ConversationStore::DiskBlocks wb2;
    CHECK(fast.write(src2, err, {}, &wb2));
    CHECK(prefix_reads == 0 && total_reads > 0);
    CHECK(wb2.keys.size() == 4 && wb2.stored_tokens == 19000);
    CHECK(std::equal(wb1.keys.begin(), wb1.keys.end(), wb2.keys.begin()));
    CHECK(ref.write(source(turn2), err));
    CHECK(fast.stats().written_bytes - written_before == ref.stats().written_bytes - written_before);
    CHECK(dir_files(dir_fast) == dir_files(dir_ref));
    const std::vector<int32_t> p2 = prompt_at(ids2, ids2.size());
    const auto m2 = fast.best(p2.data(), p2.size(), {}, 0);
    SavedConversation got2;
    CHECK(m2.tokens == 19000 && fast.load(m2, got2, err) && same_kv(got2.kv, turn2.kv));
    check_kv_read(fast, m2);
    remove_dir(dir_fast);
    remove_dir(dir_ref);
}

// A missing or deleted known prefix block falls back cleanly to reading and rewriting only that block.
void known_prefix_blocks_missing_file_fallback(const std::string& dir, uint64_t id) {
    std::string err;
    const int64_t ib = basalt::kernels::qsa_real_shapes().idx_block;
    std::vector<int32_t> ids1(14000);
    for (size_t i = 0; i < ids1.size(); ++i) ids1[i] = (int32_t) (i * 23 + 7);
    const SavedConversation turn1 = image(ids1, {1000});
    std::vector<int32_t> ids2 = ids1;
    ids2.resize(18500);
    for (size_t i = ids1.size(); i < ids2.size(); ++i) ids2[i] = (int32_t) (i * 29 + 3);
    SavedConversation turn2 = extend_from(turn1, ids2, {1000});
    Store st;
    CHECK(st.open(dir, id, 1ull << 30, err));
    ConversationStore::DiskBlocks wb1;
    CHECK(st.write(source(turn1), err, {}, &wb1) && wb1.keys.size() == 3);
    // Delete block 1 on disk to force a fail-closed fallback on block 1 while blocks 0 and 2 still skip reads.
    const std::string blk1 = conversation_store_format::part_name(id, 'b', wb1.keys[1]);
    CHECK(basalt::platform::remove_file(dir + "/" + blk1));
    ConversationSource src2 = source(turn2);
    src2.known_blocks = wb1.keys;
    uint64_t b0_reads = 0, b1_reads = 0, b2_reads = 0;
    for (auto& layer : src2.kv) {
        for (int k = 0; k < 5; ++k) {
            const uint64_t unit = k < 4 ? (layer.cells > 0 ? layer.parts[(size_t) k].size / (uint64_t) layer.cells : 0)
                                        : (layer.pooled_rows > 0 ? layer.parts[4].size / (uint64_t) layer.pooled_rows : 0);
            const uint64_t span = unit * (uint64_t) (k < 4 ? ConversationStore::kBlockCells : ConversationStore::kBlockCells / ib);
            if (!layer.parts[(size_t) k].read || span == 0) continue;
            layer.parts[(size_t) k].read = [read = layer.parts[(size_t) k].read, span, &b0_reads, &b1_reads,
                                            &b2_reads](uint64_t o, uint8_t* d, uint64_t n) {
                if (o < span) ++b0_reads;
                else if (o < 2 * span) ++b1_reads;
                else if (o < 3 * span) ++b2_reads;
                return read(o, d, n);
            };
        }
    }
    ConversationStore::DiskBlocks wb2;
    CHECK(st.write(src2, err, {}, &wb2) && wb2.keys.size() == 4);
    CHECK(b0_reads == 0 && b1_reads > 0 && b2_reads == 0);
    CHECK(wb2.keys[0] == wb1.keys[0] && wb2.keys[1] == wb1.keys[1] && wb2.keys[2] == wb1.keys[2]);
    const std::vector<int32_t> p2 = prompt_at(ids2, ids2.size());
    const auto m2 = st.best(p2.data(), p2.size(), {}, 0);
    SavedConversation got2;
    CHECK(m2.tokens == 18500 && st.load(m2, got2, err) && same_kv(got2.kv, turn2.kv));
    remove_dir(dir);
}

// Clamped known_blocks (after a mid-block rewind) and stored_end() trimming publish exact surviving blocks.
void known_prefix_blocks_clamped_and_trimmed(const std::string& dir, uint64_t id) {
    std::string err;
    const int64_t ib = basalt::kernels::qsa_real_shapes().idx_block;
    std::vector<int32_t> ids(14000);
    for (size_t i = 0; i < ids.size(); ++i) ids[i] = (int32_t) (i * 31 + 11);
    const SavedConversation turn1 = image(ids, {1000, 9000});
    Store st;
    CHECK(st.open(dir, id, 1ull << 30, err));
    ConversationStore::DiskBlocks wb1;
    CHECK(st.write(source(turn1), err, {}, &wb1) && wb1.keys.size() == 3);
    // Mutate tokens and K/V from token 9000 onward (inside block 2) and clamp known_blocks to 9000 / 4096 == 2.
    std::vector<int32_t> ids_fork = ids;
    for (size_t i = 9000; i < ids_fork.size(); ++i) ids_fork[i] ^= 0x12345;
    SavedConversation fork = image(ids_fork, {1000, 9000});
    for (size_t i = 0; i < fork.kv.size(); ++i) {
        ConversationBuffer* to[5] = {&fork.kv[i].k, &fork.kv[i].v, &fork.kv[i].k_scale, &fork.kv[i].v_scale, &fork.kv[i].pooled};
        const ConversationBuffer* from[5] = {&turn1.kv[i].k, &turn1.kv[i].v, &turn1.kv[i].k_scale, &turn1.kv[i].v_scale, &turn1.kv[i].pooled};
        for (int b = 0; b < 5; ++b) {
            const uint64_t unit = b < 4 ? from[b]->size() / (uint64_t) turn1.kv[i].cells
                                        : (turn1.kv[i].pooled_rows > 0 ? from[4]->size() / (uint64_t) turn1.kv[i].pooled_rows : 0);
            const uint64_t keep = unit * (uint64_t) (b < 4 ? 2 * ConversationStore::kBlockCells
                                                           : (2 * ConversationStore::kBlockCells) / ib);
            std::vector<uint8_t> tmp((size_t) keep);
            from[b]->read(tmp.data(), 0, tmp.size());
            to[b]->visit(0, tmp.size(), [&](uint8_t* q, size_t c, size_t at) { std::memcpy(q, tmp.data() + at, c); return true; });
        }
    }
    ConversationSource src_fork = source(fork);
    src_fork.known_blocks.assign(wb1.keys.begin(), wb1.keys.begin() + 2);
    uint64_t kept_reads = 0, dirty_reads = 0;
    for (auto& layer : src_fork.kv) {
        for (int k = 0; k < 5; ++k) {
            const uint64_t unit = k < 4 ? (layer.cells > 0 ? layer.parts[(size_t) k].size / (uint64_t) layer.cells : 0)
                                        : (layer.pooled_rows > 0 ? layer.parts[4].size / (uint64_t) layer.pooled_rows : 0);
            const uint64_t cutoff = unit * (uint64_t) (k < 4 ? 2 * ConversationStore::kBlockCells
                                                             : (2 * ConversationStore::kBlockCells) / ib);
            if (!layer.parts[(size_t) k].read || cutoff == 0) continue;
            layer.parts[(size_t) k].read = [read = layer.parts[(size_t) k].read, cutoff, &kept_reads,
                                            &dirty_reads](uint64_t o, uint8_t* d, uint64_t n) {
                if (o < cutoff) ++kept_reads;
                else ++dirty_reads;
                return read(o, d, n);
            };
        }
    }
    ConversationStore::DiskBlocks wb_fork;
    CHECK(st.write(src_fork, err, {}, &wb_fork) && wb_fork.keys.size() == 3);
    CHECK(kept_reads == 0 && dirty_reads > 0);
    CHECK(wb_fork.keys[0] == wb1.keys[0] && wb_fork.keys[1] == wb1.keys[1] && wb_fork.keys[2] != wb1.keys[2]);
    const std::vector<int32_t> pf = prompt_at(ids_fork, ids_fork.size());
    SavedConversation got_fork;
    CHECK(st.load(st.best(pf.data(), pf.size(), {}, 0), got_fork, err) && same_kv(got_fork.kv, fork.kv));
    // stored_end() trimming: 13000 tokens with deepest checkpoint at 12000 publishes 2 blocks (12000/4096), not 3.
    std::vector<int32_t> ids_trim(ids.begin(), ids.begin() + 13000);
    SavedConversation trimmed = image(ids_trim, {1000, 12000});
    ConversationSource src_trim = source(trimmed);
    src_trim.known_blocks = wb1.keys;   // 3 keys passed, trimmed to 2 by stored_end()
    ConversationStore::DiskBlocks wb_trim;
    CHECK(st.write(src_trim, err, {}, &wb_trim));
    CHECK(wb_trim.stored_tokens == 12000 && wb_trim.keys.size() == 2);
    remove_dir(dir);
}

#include "conversation_store_hash_cases.inc"
}  // namespace conversation_store_test
