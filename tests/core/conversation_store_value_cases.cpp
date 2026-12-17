// tests/core/conversation_store_value_cases.cpp - the disk tier's value policy (--conversation-cache-eviction
// value): the budget's victim is the parked conversation expected to save the least prefill per MiB kept, and the
// reuse count behind that score persists in the conversation file's header - across a restart and a supersede.
// With the setter off (the default), the same setups follow the least-recently-used victim unchanged.
#include "conversation_store_fixture.hpp"

namespace conversation_store_test {

// The value policy picks the disk tier's victim: three conversations, a budget fitting two.  A restored once (its
// reuse count up) and B touched last: value leaves B, the lower score, while A survives; with the setter off the
// same setup follows the LRU victim - A, the least recently used by the clock - instead, the default unchanged.
void value_eviction_picks_by_value(const std::string& dir, uint64_t id) {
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
    for (const bool value : {false, true}) {
        Store st;
        st.set_value_eviction(value);
        CHECK(st.open(dir, id, three - 1, err));
        CHECK(st.put(image(a_ids, {1000}), 1ull << 30));
        st.flush();
        CHECK(st.put(image(b_ids, {1000}), 1ull << 30));
        st.flush();
        // A restored once: its reuse count rises, and with it its value score; B touched last, so the clock
        // still has A as the least recently used
        const std::vector<int32_t> pa = prompt_at(a_ids, a_ids.size());
        const auto ma = st.best(pa.data(), pa.size(), {}, true);
        CHECK(ma.tokens == (int64_t) a_ids.size());
        SavedConversation got;
        CHECK(st.load(ma, got, err));
        const std::vector<int32_t> pb = prompt_at(b_ids, b_ids.size());
        const auto mb = st.best(pb.data(), pb.size(), {}, true);
        CHECK(mb.tokens == (int64_t) b_ids.size());
        st.touch(mb);
        CHECK(st.put(image(c_ids, {1000}), 1ull << 30));
        st.flush();
        const auto s = st.stats();
        CHECK(s.files == 2 && s.evicted == 1);
        if (value) {
            // the lowest score leaves: B (reuse 0), while A (reuse 1) survives
            CHECK(st.holds(a_ids, {}, true) && !st.holds(b_ids, {}, true) && st.holds(c_ids, {}, true));
        } else {
            // the default: the least recently used leaves - A, behind B's touch
            CHECK(!st.holds(a_ids, {}, true) && st.holds(b_ids, {}, true) && st.holds(c_ids, {}, true));
        }
        remove_dir(dir);
    }
}

// The reuse count persists in the conversation file's header and survives a supersede: A restored once and replaced
// a turn on carries its count into the new file's header; a restart reads it back, and the value policy then keeps
// the carried conversation over the untouched one.  B is touched after the restart so a lost count is visible: a
// tie would leave B by the used-time tie-break (the least recently used by then), so the carried one surviving
// below proves the count came back from the file and was not reset or counted twice.
void reuse_persists_and_supersedes(const std::string& dir, uint64_t id) {
    std::string err;
    const auto ids_of = [](size_t n, int salt) {
        std::vector<int32_t> v(n);
        for (size_t i = 0; i < v.size(); ++i) v[i] = (int32_t) (i * 29 + (size_t) salt);
        return v;
    };
    std::vector<int32_t> a_ids = ids_of(9001, 1), b_ids = ids_of(9001, 2), c_ids = ids_of(9001, 3);
    const SavedConversation c_img = image(c_ids, {1000});
    const uint64_t c_bytes = c_img.bytes();
    uint64_t two = 0;   // the carried conversation and B, as the budget counts them
    {
        Store st;
        CHECK(st.open(dir, id, 1ull << 30, err));
        CHECK(st.put(image(a_ids, {1000}), 1ull << 30));
        CHECK(st.put(image(b_ids, {1000}), 1ull << 30));
        st.flush();
        const std::vector<int32_t> pa = prompt_at(a_ids, a_ids.size());
        const auto ma = st.best(pa.data(), pa.size(), {}, true);
        CHECK(ma.tokens == (int64_t) a_ids.size());
        SavedConversation got;
        CHECK(st.load(ma, got, err));   // A's reuse count: 0 -> 1
        // the next turn supersedes A: the carry-over is the max of the superseded counts, so the new file's
        // header takes A's count over (no reset, no double count - the superseded set is one lineage)
        CHECK(st.put(image(a_ids, {1000}), 1ull << 30));
        st.flush();
        two = st.stats().bytes;
    }
    {
        // a restart: the index comes from the files, and the carried count with them
        Store st;
        st.set_value_eviction(true);
        // room for the two that are there, and for C only once one of them has left
        CHECK(st.open(dir, id, two + c_bytes / 2, err));
        const std::vector<int32_t> pb = prompt_at(b_ids, b_ids.size());
        const auto mb = st.best(pb.data(), pb.size(), {}, true);
        CHECK(mb.tokens == (int64_t) b_ids.size());
        st.touch(mb);
        CHECK(st.put(SavedConversation(c_img), 1ull << 30));
        st.flush();
        const auto s = st.stats();
        CHECK(s.files == 2 && s.evicted == 1);
        CHECK(st.holds(a_ids, {}, true) && !st.holds(b_ids, {}, true) && st.holds(c_ids, {}, true));
    }
    remove_dir(dir);
}

// The carry-over survives a trim that evicts the conversation's own previous copy: A restored once (reuse 1) and
// queued again under a budget of one and a half images, so the trim makes room by evicting A's previous copy - the
// count has to be read before it goes, or the new file's header takes 0.  B arrives under a larger budget; a restart
// to two and a half images, B touched, then C: A carries its count (reuse 1 against B's and C's 0) and outscores
// them however the clock falls, so B leaves - a count lost in the trim would leave A behind instead.
void reuse_survives_budget_trim(const std::string& dir, uint64_t id) {
    std::string err;
    const auto ids_of = [](size_t n, int salt) {
        std::vector<int32_t> v(n);
        for (size_t i = 0; i < v.size(); ++i) v[i] = (int32_t) (i * 29 + (size_t) salt);
        return v;
    };
    const std::vector<int32_t> a_ids = ids_of(9001, 1), b_ids = ids_of(9001, 2), c_ids = ids_of(9001, 3);
    uint64_t one = 0, two = 0;   // one image, then two, as the budget counts them
    {
        Store sizes;
        CHECK(sizes.open(dir + "-sizes", id, 1ull << 40, err));
        CHECK(sizes.put(image(a_ids, {1000}), 1ull << 30));
        sizes.flush();
        one = sizes.stats().bytes;
        CHECK(sizes.put(image(b_ids, {1000}), 1ull << 30));
        sizes.flush();
        two = sizes.stats().bytes;
    }
    remove_dir(dir + "-sizes");
    {
        // a budget of one and a half images: queueing A again trims A's own previous copy out first
        Store st;
        st.set_value_eviction(true);
        CHECK(st.open(dir, id, one + one / 2, err));
        CHECK(st.put(image(a_ids, {1000}), 1ull << 30));
        st.flush();
        // A restored once: its reuse count rises, 0 -> 1
        const std::vector<int32_t> pa = prompt_at(a_ids, a_ids.size());
        const auto ma = st.best(pa.data(), pa.size(), {}, true);
        CHECK(ma.tokens == (int64_t) a_ids.size());
        SavedConversation got;
        CHECK(st.load(ma, got, err));
        CHECK(st.stats().restored == 1);
        // the same A again: the trim evicts the previous copy to make room, and the count above has to reach the
        // new file's header - read before the trim, not after
        CHECK(st.put(image(a_ids, {1000}), 1ull << 30));
        st.flush();
        const auto s = st.stats();
        CHECK(s.files == 1 && s.evicted == 1);   // the previous copy went out of the budget; the new one is in
    }
    {
        // a restart with room for the two: A's carried count comes back from its file's header, B beside it
        Store st;
        st.set_value_eviction(true);
        CHECK(st.open(dir, id, two + one / 2, err));
        CHECK(st.put(image(b_ids, {1000}), 1ull << 30));
        st.flush();
    }
    {
        // a restart to two and a half images: B touched, C arrives - one conversation must leave
        Store st;
        st.set_value_eviction(true);
        CHECK(st.open(dir, id, two + one / 2, err));
        const std::vector<int32_t> pb = prompt_at(b_ids, b_ids.size());
        const auto mb = st.best(pb.data(), pb.size(), {}, true);
        CHECK(mb.tokens == (int64_t) b_ids.size());
        st.touch(mb);
        CHECK(st.put(image(c_ids, {1000}), 1ull << 30));
        st.flush();
        const auto s = st.stats();
        CHECK(s.files == 2 && s.evicted == 1);
        // A survives on its carried count - the higher score leaves the untouched B behind it
        CHECK(st.holds(a_ids, {}, true) && !st.holds(b_ids, {}, true) && st.holds(c_ids, {}, true));
    }
    remove_dir(dir);
}

}  // namespace conversation_store_test
