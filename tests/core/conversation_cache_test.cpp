#include "basalt/core/conversation_cache.hpp"

#include <algorithm>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <vector>

using namespace basalt::core;

namespace {
int checks = 0;
void check(bool value, const char* description) {
    ++checks;
    if (!value) { std::fprintf(stderr, "FAIL: %s\n", description); std::exit(1); }
}
SavedConversation image(std::initializer_list<int32_t> ids, bool cvec = true) {
    SavedConversation s;
    s.live.ids = ids;
    s.live.state_a.resize(64, 7);
    s.cvec = cvec;
    return s;
}
}

int main() {
    {
        ConversationBuffer bytes;
        const size_t first = ConversationBuffer::segment_bytes + 17;
        const size_t peak = bytes.allocation_peak(first);
        bytes.resize(first, 7);
        check(bytes.bytes() <= peak, "segmented payload and directory fit admitted bytes");
        uint8_t* original = nullptr;
        bytes.visit(0, 1, [&](uint8_t* p, size_t, size_t) { original = p; return true; });
        const size_t grown_peak = bytes.allocation_peak(first + 99);
        bytes.resize(first + 99, 9);
        bytes.visit(0, 1, [&](uint8_t* p, size_t, size_t) {
            check(p == original, "appending preserves existing payload addresses"); return true;
        });
        check(bytes.bytes() <= grown_peak, "growth including transient directory fits admission");
        std::vector<uint8_t> tail(116);
        check(bytes.read(tail.data(), ConversationBuffer::segment_bytes, tail.size()), "read spans segment boundaries");
        check(std::all_of(tail.begin(), tail.begin()+17, [](auto v){return v==7;}) &&
              std::all_of(tail.begin()+17, tail.end(), [](auto v){return v==9;}), "growth preserves prefix and initializes only suffix");
        auto copy = bytes;
        bytes.resize(ConversationBuffer::segment_bytes + 10);
        bytes.resize(first, 7); bytes.resize(first + 99, 9);
        check(bytes == copy, "equality ignores differing segmentation after rewind and regrowth");
        check(!bytes.read(tail.data(), bytes.size()-1, 2), "range check rejects a truncated payload");
        check(bytes.allocation_peak(SIZE_MAX) == SIZE_MAX, "allocation estimate rejects overflow");
    }
    {
        ConversationBuffer bytes;
        for (size_t n=1;n<=4096;++n) {
            const size_t peak = bytes.allocation_peak(n*17);
            bytes.resize(n*17,7);
            check(bytes.bytes() <= peak,"small append stays within the predicted allocation peak");
        }
        size_t segments = 0;
        bytes.visit(0,bytes.size(),[&](const uint8_t*,size_t,size_t){++segments;return true;});
        check(segments <= 4,"thousands of small turns do not create thousands of restore transfers");
    }
    {
        ConversationKv layer;
        layer.k.resize(400);
        std::vector<ConversationKv> layers;
        layers.push_back(std::move(layer));
        const size_t retained = layers.capacity()*sizeof(ConversationKv) + layers[0].bytes();
        const size_t parked = image({1,2,3}).bytes();
        ConversationCache cache(retained + parked, 4);
        check(cache.put(image({1,2,3})), "park before retaining active storage");
        cache.retain(std::move(layers), 16);
        check(cache.bytes() == retained + parked && cache.size() == 1, "active retained storage consumes bytes but no parked slot");
        cache.limit_reuse(9); cache.limit_reuse(12);
        auto reuse = cache.take_reuse();
        check(reuse.unchanged_tokens == 9, "a later continuation cannot undo a rewind's dirty boundary");
        check(cache.bytes() == parked, "taking retained buffers releases their budget accounting");
        cache.retain(std::move(reuse.kv), 16);
        check(!cache.can_fit(parked),"retained storage is counted when checking a capture without eviction");
        check(cache.retained_bytes() == retained && cache.size() == 1 && cache.evictions() == 0,
              "optional reuse admission does not evict or release anything");
        check(!cache.can_fit(SIZE_MAX) && !cache.can_fit(1,SIZE_MAX),"non-mutating reservation rejects overflow");
        check(cache.make_room(parked), "reservation can discard optional active buffers");
        check(cache.retained_bytes() == 0 && cache.size() == 1 && cache.evictions() == 0,
              "pressure drops retained storage before evicting parked conversations");
    }
    {   // clear gives back everything the cache holds
        auto one_layer = [] { ConversationKv layer; layer.k.resize(64); std::vector<ConversationKv> v; v.push_back(std::move(layer)); return v; };
        ConversationCache cache(1 << 20, 4);
        check(cache.put(image({1, 2, 3})) && cache.put(image({9, 8, 7})), "park two");
        cache.retain(one_layer(), 16);
        const size_t held = cache.bytes();
        check(cache.clear() == held, "clear reports the bytes it held");
        check(cache.size() == 0 && cache.bytes() == 0 && cache.retained_bytes() == 0, "clear leaves nothing parked or retained");
        check(cache.best(std::vector<int64_t>{1, 2, 3, 4}, {}, true).tokens == 0, "a cleared conversation no longer matches");
        check(cache.put(image({1, 2, 3})) && cache.size() == 1, "the cache parks again after a clear");
        check(cache.take_spilled().empty(), "without spilling, a clear hands nothing to the tier below");
    }
    {   // with spilling on, a clear hands the parked conversations to the tier below
        ConversationCache cache(1 << 20, 4);
        cache.set_spill(true);
        check(cache.put(image({1, 2, 3})) && cache.put(image({9, 8, 7})), "park two (spilling on)");
        cache.clear();
        check(cache.size() == 0 && cache.bytes() == 0, "the cleared cache holds nothing");
        const auto spilled = cache.take_spilled();
        check(spilled.size() == 2 && spilled[0].live.ids == std::vector<int32_t>{1, 2, 3} &&
                  spilled[1].live.ids == std::vector<int32_t>{9, 8, 7},
              "both wait for the tier below, oldest first");
    }
    {   // retained K/V belongs to the session it was restored into
        int s0 = 0, s1 = 0;
        auto one_layer = [] { ConversationKv layer; layer.k.resize(64); std::vector<ConversationKv> v; v.push_back(std::move(layer)); return v; };
        ConversationCache cache(1 << 20, 4);
        cache.retain(one_layer(), 16, {}, &s0);
        check(cache.take_reuse(&s1).kv.empty(), "buffers restored into one session are not handed to another's capture");
        cache.retain(one_layer(), 16, {}, &s0);
        check(cache.take_reuse(&s0).unchanged_tokens == 16, "the owning session still gets its buffers");
        cache.retain(one_layer(), 16, {}, &s1);
        cache.limit_reuse(0);
        check(cache.take_reuse(&s1).kv.empty(), "a session overwritten from a slot keeps no retained buffers");
        cache.retain(one_layer(), 16, {}, &s0);
        cache.drop_reuse_unless(&s1);
        check(cache.retained_bytes() == 0, "a request on another session drops the retained buffers");
    }
    const std::vector<int64_t> a = {1, 2, 3, 4}, b = {9, 8, 7, 6};
    {
        ConversationCache cache(1024, 2);
        check(cache.put(image({1, 2, 3})), "park A");
        check(cache.put(image({9, 8, 7})), "park B");
        auto match = cache.best(a, {}, true);
        check(match.tokens == 3 && match.live, "A/B/A: recover A");
        auto restored = cache.take(match.index);
        check(restored.live.ids == std::vector<int32_t>({1, 2, 3}), "taking selected A preserves identity");
        check(cache.size() == 1 && cache.best(b, {}, true).tokens == 3, "B remains parked");
        check(cache.bytes() == image({9,8,7}).bytes(), "byte accounting after take");
        check(cache.put(std::move(restored)), "park returned A as newest");
        check(cache.put(image({5, 6})), "evict oldest by slot limit");
        check(cache.best(b, {}, true).tokens == 0 && cache.best(a, {}, true).tokens == 3, "B evicted before A");
        check(cache.evictions() == 1, "eviction counter");
    }
    {
        auto s = image({1, 2, 3});
        ConversationCheckpoint cp;
        cp.ids = {1, 2};
        s.checkpoints.push_back(cp);
        ConversationCache cache(4096, 4);
        cache.put(std::move(s));
        auto match = cache.best(std::vector<int64_t>{1, 2, 9, 4}, {}, true);
        check(match.tokens == 2 && !match.live, "edited suffix falls back to parked checkpoint");
        check(cache.best(a, {}, true).tokens == 3, "live prefix beats shorter checkpoint");
        check(cache.best(a, {}, false).tokens == 0, "steering mode is isolated");
        check(cache.best(std::vector<int64_t>{1, 2}, {}, true).tokens == 0, "equal-length checkpoint cannot consume last token");
        check(cache.best(std::vector<int64_t>{1}, {}, true).tokens == 0, "short prompt cannot match");
        check(cache.best(std::vector<int64_t>{}, {}, true).tokens == 0, "empty prompt cannot match");
        cache.put(image({1, 2, 3}));
        check(cache.best(a, {}, true).index == 1, "ties prefer most recently parked");
    }
    {
        auto s = image({1, 2, 3});
        s.live.imgs = {{1, 123}};
        ConversationCache cache(1024, 3);
        cache.put(std::move(s));
        check(cache.best(a, {{1,123}}, true).tokens == 3, "same image can resume");
        check(cache.best(a, {{1,124}}, true).tokens == 0, "different image pixels invalidate same pad tokens");
        check(cache.best(a, {}, true).tokens == 0, "missing image invalidates prefix");
        check(cache.best(a, {{1,123},{2,45}}, true).tokens == 0, "additional image in cached prefix invalidates");
        check(cache.best(a, {{1,123},{3,45}}, true).tokens == 3, "image after cached prefix does not invalidate");
    }
    {
        const size_t one = image({1,2,3}).bytes();
        ConversationCache cache(one*2, 8);
        cache.put(image({1,2,3})); cache.put(image({9,8,7}));
        check(cache.bytes() == one*2, "budget holds two exact-sized images");
        auto held = cache.take(cache.best(a, {}, true).index);
        check(cache.make_room(one, held.bytes()), "count in-flight image when reserving outgoing snapshot");
        check(cache.size() == 0, "in-flight reservation evicts otherwise fitting B");
        check(cache.put(image({5,6,7}), held.bytes()), "insert with in-flight accounting");
        check(cache.bytes()+held.bytes() <= one*2, "exchange obeys byte budget");
        check(!cache.make_room(one+1, one), "oversized exchange rejected");
        check(cache.size() == 1, "oversized snapshot does not evict useful entries");
        auto huge = image({1}); huge.live.state_a.resize(one*3);
        check(!cache.put(std::move(huge)), "oversized image rejected");
        check(cache.size() == 1, "oversized put leaves cache unchanged");
        check(!cache.make_room(0, one*2+1), "held larger than budget cannot underflow");
    }
    {
        // MAIN -> SUB (9 turns) -> MAIN with 4 slots.  Every SUB turn parks the previous turn's live state
        // (its reply as generated, which the next request re-rendered) with a chain that holds that turn's
        // boundary checkpoint; the copy a turn back adds only that stale tail and is dropped, so MAIN survives.
        auto cp = [](std::vector<int32_t> ids) { ConversationCheckpoint c; c.ids = std::move(ids); return c; };
        auto with = [](std::vector<int32_t> prefix, std::initializer_list<int32_t> more) {
            prefix.insert(prefix.end(), more); return prefix;
        };
        const std::vector<int32_t> root = {1, 2, 3, 4};
        SavedConversation main = image({});
        main.live.ids = with(with(root, {10, 11, 12}), {13, 14});
        main.checkpoints = {cp(root), cp(with(root, {10, 11, 12}))};
        const size_t big = 1 << 20;
        ConversationCache cache(big, 4);
        check(cache.put(std::move(main)), "park MAIN");
        std::vector<int32_t> history = with(root, {20});         // SUB's conversation so far, re-rendered
        std::vector<ConversationCheckpoint> chain = {cp(root)};
        for (int turn = 1; turn <= 9; ++turn) {
            chain.push_back(cp(history));                        // the turn boundary the next request resumes from
            SavedConversation sub = image({});
            sub.live.ids = with(history, {900, (int32_t) turn});   // + the reply with its thinking (stale tail)
            sub.checkpoints = chain;
            check(cache.put(std::move(sub)), "park SUB turn");
            check(cache.size() <= 2, "one parked copy of SUB at a time");
            history = with(history, {30, (int32_t) turn});       // the reply as the next request renders it
        }
        check(cache.evictions() == 0 && cache.superseded() == 8, "8 superseded copies dropped, nothing evicted");
        const auto m = cache.best(with(with(root, {10, 11, 12}), {13, 14, 15}), {}, true);
        check(m.tokens == 9 && m.live, "MAIN still restores in full");
        const auto s = cache.best(with(history, {40}), {}, true);
        check(s.tokens == (int64_t) history.size() - 2, "SUB resumes from its last turn boundary");
    }
    {
        // what is NOT superseded: another conversation sharing only the root, an entry without checkpoints, the
        // other steering mode, a branch whose deepest checkpoint the new chain does not hold
        auto cp = [](std::vector<int32_t> ids) { ConversationCheckpoint c; c.ids = std::move(ids); return c; };
        ConversationCache cache(1 << 20, 8);
        SavedConversation other = image({1, 2, 3, 4, 50, 51, 52});
        other.checkpoints = {cp({1, 2, 3, 4}), cp({1, 2, 3, 4, 50, 51})};
        cache.put(std::move(other));
        cache.put(image({1, 2, 3, 4, 7, 7}));                    // no checkpoints
        SavedConversation steered = image({1, 2, 3, 4, 60, 61}, false);
        steered.checkpoints = {cp({1, 2, 3, 4, 60})};
        cache.put(std::move(steered));
        SavedConversation branch = image({1, 2, 3, 4, 60, 70, 71});
        branch.checkpoints = {cp({1, 2, 3, 4}), cp({1, 2, 3, 4, 60, 70})};
        cache.put(std::move(branch));
        SavedConversation incoming = image({1, 2, 3, 4, 60, 80, 81});
        incoming.checkpoints = {cp({1, 2, 3, 4}), cp({1, 2, 3, 4, 60})};
        check(cache.put(std::move(incoming)), "park a conversation sharing roots with all of them");
        check(cache.size() == 5 && cache.superseded() == 0, "none of them is superseded");
        SavedConversation same_state = image({1, 2, 3, 4, 60, 70});   // live equal to the branch's deepest point
        same_state.checkpoints = {cp({1, 2, 3, 4})};
        check(cache.put(std::move(same_state)) && cache.superseded() == 1 && cache.size() == 5,
              "the live state equal to an entry's deepest checkpoint supersedes it");
        SavedConversation huge = image({1, 2, 3, 4, 60, 80});
        huge.checkpoints = {cp({1, 2, 3, 4}), cp({1, 2, 3, 4, 60})};
        huge.live.state_a.resize(2 << 20);
        check(!cache.put(std::move(huge)) && cache.size() == 5 && cache.superseded() == 1,
              "an oversized put drops nothing");
    }
    {
        ConversationCache disabled(0,4), no_slots(1024,0);
        check(!disabled.enabled() && !no_slots.enabled(), "both disable switches");
        check(!disabled.put(image({1,2,3})) && !no_slots.put(image({1,2,3})), "disabled cache stores nothing");
        check(disabled.best(a,{},true).tokens == 0, "disabled cache has no matches");
    }
    {   // an idle slot's conversation: outside the byte budget, at most `keep` of them, the longest parked leaving
        ConversationCache off(0, 4);
        off.put_slot(image({1, 2, 3}), 2, -1);
        check(off.size() == 1 && off.slot_size() == 1 && off.best(a, {}, true).tokens == 3,
              "a cache without a budget keeps an idle slot's conversation");
        off.put_slot(image({9, 8, 7}), 2, -1);
        off.put_slot(image({5, 6, 7}), 2, -1);
        check(off.slot_size() == 2 && off.best(a, {}, true).tokens == 0 && off.best(b, {}, true).tokens == 3,
              "past `keep` the longest parked one leaves");
        auto taken = off.take(off.best(b, {}, true).index);
        check(taken.from_slot && off.slot_size() == 1 && off.slot_bytes() == off.bytes(),
              "taking one gives its bytes back");
        check(!off.put(std::move(taken)) && off.size() == 1, "a cache without a budget still parks nothing else");
        check(off.clear() > 0 && off.slot_size() == 0 && off.slot_bytes() == 0 && off.size() == 0,
              "a clear drops the idle slots' conversations too");
    }
    {   // beside a budget: the idle slots' conversations neither count against it nor leave for it
        const size_t one = image({1, 2, 3}).bytes();
        ConversationCache cache(one, 1);
        cache.put_slot(image({9, 8, 7}), 4, -1);
        check(cache.put(image({1, 2, 3})), "a budgeted park fits beside an idle slot's conversation");
        check(cache.put(image({5, 6})) && cache.size() == 2 && cache.slot_size() == 1 &&
                  cache.best(b, {}, true).tokens == 3 && cache.best(a, {}, true).tokens == 0,
              "the budget's evictions leave the idle slot's conversation");
        cache.set_spill(true);
        cache.put_slot(image({4, 4, 4}), 1, -1);
        const auto spilled = cache.take_spilled();
        check(spilled.size() == 1 && spilled[0].live.ids == std::vector<int32_t>({9, 8, 7}) &&
                  cache.slot_size() == 1 && cache.size() == 2,
              "an idle slot's conversation past `keep` goes to the tier below");
        SavedConversation turn = image({4, 4, 4, 5, 5});
        ConversationCheckpoint cp;
        cp.ids = {4, 4, 4};
        turn.checkpoints.push_back(cp);
        SavedConversation older = image({4, 4, 4, 1});
        older.checkpoints.push_back(cp);
        cache.put_slot(std::move(older), 4, -1);
        cache.put_slot(std::move(turn), 4, -1);
        check(cache.superseded() == 1 && cache.slot_size() == 2, "a later turn of the same conversation supersedes its copy");
    }
    {   // slot-pin on: the idle slots' conversations count against the byte budget too, and a byte-pressure
        // park evicts the longest parked conversation ACROSS the kinds
        const size_t one = image({1, 2, 3}).bytes();
        ConversationCache cache(one * 3, 8);   // the byte cap holds three; the count cap never bites here
        cache.set_slot_pin(true);
        cache.put_slot(image({9, 8, 7}), 4, -1);   // parked longest: first out
        cache.put(image({1, 2, 3}));
        cache.put(image({5, 6, 7}));
        check(cache.size() == 3 && cache.slot_size() == 1 && cache.bytes() == one * 3,
              "pin on: the idle slot's conversation sits inside the byte budget beside the budgeted parks");
        check(cache.put(image({7, 7, 7})), "pin on: a byte-pressure park evicts across the kinds");
        check(cache.size() == 3 && cache.slot_size() == 0 && cache.slot_bytes() == 0 && cache.bytes() == one * 3 &&
                  cache.evictions() == 1,
              "pin on: the evicted one was the idle entry, its counters given back");
        check(cache.best(b, {}, true).tokens == 0 && cache.best(a, {}, true).tokens == 3 &&
                  cache.best(std::vector<int64_t>{5, 6, 7, 8}, {}, true).tokens == 3,
              "pin on: oldest first across kinds - the longest parked left, the budgeted ones stayed");
    }
    {   // slot-pin on: the count cap counts both kinds
        const size_t one = image({1, 2, 3}).bytes();
        ConversationCache cache(one * 8, 2);   // the count cap bites first
        cache.set_slot_pin(true);
        cache.put_slot(image({9, 8, 7}), 4, -1);   // an idle entry takes one of the two counted places
        check(cache.put(image({1, 2, 3})), "pin on: the second place holds an idle and a budgeted entry");
        check(cache.size() == 2 && cache.slot_size() == 1, "pin on: the idle entry counts against the cap");
        check(cache.put(image({5, 6, 7})), "pin on: the count cap evicts the oldest of either kind");
        check(cache.size() == 2 && cache.slot_size() == 0 && cache.best(b, {}, true).tokens == 0 &&
                  cache.best(a, {}, true).tokens == 3,
              "pin on: the idle entry left first for a budgeted one");
    }
    {   // slot-pin on: put_slot's per-caller count is superseded by the two real caps
        const size_t one = image({1, 2, 3}).bytes();
        ConversationCache cache(one * 3, 8);
        cache.set_slot_pin(true);
        cache.put(image({1, 2, 3}));
        cache.put_slot(image({9, 8, 7}), 1, -1);   // keep=1: the old cap would already evict the first idle entry
        cache.put_slot(image({5, 6, 7}), 1, -1);
        check(cache.size() == 3 && cache.slot_size() == 2 && cache.bytes() == one * 3 && cache.evictions() == 0,
              "pin on: `keep` no longer evicts while both caps hold");
        cache.put_slot(image({4, 4, 4}), 1, -1);   // over the byte cap: the longest parked leaves, a budgeted one
        check(cache.size() == 3 && cache.slot_size() == 3 && cache.bytes() == one * 3 && cache.evictions() == 1 &&
                  cache.best(a, {}, true).tokens == 0 && cache.best(b, {}, true).tokens == 3,
              "pin on: the byte cap evicts the oldest parked of either kind, not by the caller's count");
    }
    {   // pin off, set by name: the f63e3e21 split stays reachable - byte pressure leaves the idle kind alone
        const size_t one = image({1, 2, 3}).bytes();
        ConversationCache cache(one * 2, 8);
        cache.set_slot_pin(false);
        cache.put_slot(image({9, 8, 7}), 4, -1);
        check(cache.put(image({1, 2, 3})) && cache.put(image({5, 6, 7})),
              "pin off: the budgeted parks fit beside the budget-exempt idle entry");
        check(cache.put(image({7, 7, 7})) && cache.size() == 3 && cache.slot_size() == 1 &&
                  cache.bytes() == one * 3 && cache.best(b, {}, true).tokens == 3 &&
                  cache.best(a, {}, true).tokens == 0,
              "pin off: the byte pressure evicts the oldest BUDGETED one and passes around the idle entry");
    }
    {   // pin on: an idle park counts the retained K/V too, and drops it as make_room's first relief
        const size_t one = image({1, 2, 3}).bytes();
        auto kv = [](size_t n) { std::vector<ConversationKv> v(1); v[0].k.resize(n, 1); return v; };
        ConversationCache cache(one * 6, 8);   // fits parked+retained, not parked+retained+another park
        cache.set_slot_pin(true);
        cache.put(image({1, 2, 3}));
        cache.retain(kv(one), one);   // optional buffers near the cap: an idle park must count them
        check(cache.retained_bytes() > 0 && cache.bytes() < one * 6, "pin on: retained buffers fit under the cap");
        cache.put_slot(image({9, 8, 7}), 4, -1);
        check(cache.retained_bytes() == 0 && cache.slot_size() == 1 && cache.size() == 2 &&
                  cache.bytes() <= one * 6,
              "pin on: an idle park counts the retained buffers and drops them as its first relief");
    }
    {   // pin on: an idle image over the whole budget is refused like put()'s - nothing leaves to make room for it
        const size_t one = image({1, 2, 3}).bytes();
        ConversationCache cache(one * 3, 8);
        cache.set_slot_pin(true);
        cache.put(image({1, 2, 3}));
        const size_t before = cache.evictions();
        auto huge = image({5, 6, 7});
        huge.live.state_a.resize(one * 3);        // over the whole budget on its own
        check(!cache.put_slot(std::move(huge), 1, -1), "pin on: the oversized idle park answers put()'s refusal");
        check(cache.size() == 1 && cache.slot_size() == 0 && cache.evictions() == before &&
                  cache.best(a, {}, true).tokens == 3 &&
                  cache.best(std::vector<int64_t>{5, 6, 7, 8}, {}, true).tokens == 0,
              "pin on: the oversized idle park is refused and the cache stays put");
        check(cache.put_slot(image({9, 8, 7}), 1, -1) && cache.slot_size() == 1,
              "pin on: an idle park that fits answers true");
    }
    {   // pin on: with the retained K/V in place and the count cap biting, the eviction loop stays a count
        // matter alone: the bytes fit, so no K/V is dropped to make room the count did not ask for
        const size_t one = image({1, 2, 3}).bytes();
        auto kv = [](size_t n) { std::vector<ConversationKv> v(1); v[0].k.resize(n, 1); return v; };
        ConversationCache cache(one * 16, 2);   // the count cap bites first; the bytes always fit
        cache.set_slot_pin(true);
        cache.put(image({1, 2, 3}));
        cache.retain(kv(8), 8);
        check(cache.retained_bytes() > 0, "pin on: the retained K/V fits beside the parked entry");
        cache.put_slot(image({9, 8, 7}), 4, -1);
        check(cache.size() == 2 && cache.evictions() == 0 && cache.retained_bytes() > 0,
              "pin on: an idle park that fits keeps the retained K/V");
        cache.put_slot(image({5, 6, 7}), 4, -1);    // the count cap: the oldest leaves, of either kind
        check(cache.size() == 2 && cache.slot_size() == 2 && cache.evictions() == 1 &&
                  cache.retained_bytes() > 0 && cache.best(a, {}, true).tokens == 0,
              "pin on: the count cap evicts alone while the bytes fit - the retained K/V stays");
    }
    {   // pin on: when the park forced the retained K/V out above the loop, the loop's byte charge is the
        // parked bytes plus the incoming image alone - it evicts the oldest until they fit, exactly as many
        // as that takes, and never opens the dropped K/V's door again
        const size_t one = image({1, 2, 3}).bytes();
        auto kv = [](size_t n) { std::vector<ConversationKv> v(1); v[0].k.resize(n, 1); return v; };
        ConversationCache cache(one * 8, 8);    // the byte cap bites here, the count cap never
        cache.set_slot_pin(true);
        cache.put(image({1, 2, 3}));
        cache.put(image({9, 8, 7}));
        cache.retain(kv(one), one);
        check(cache.retained_bytes() > 0 && cache.bytes() <= one * 8,
              "pin on: parked and retained together still fit");
        auto park = image({4, 4, 4});
        park.live.state_a.resize(480);          // 492 in all: over the cap with both parked, under it with one evicted
        cache.put_slot(std::move(park), 4, -1);
        check(cache.retained_bytes() == 0 && cache.size() == 2 && cache.slot_size() == 1 &&
                  cache.evictions() == 1 && cache.best(a, {}, true).tokens == 0 &&
                  cache.best(b, {}, true).tokens == 3 && cache.bytes() <= one * 8,
              "pin on: the byte charge evicted exactly the oldest - the K/V was dropped once, above the loop");
    }
    {   // toggled off on a live cache holding charged bytes: the f63e3e21 split returns, no rebuild needed
        const size_t one = image({1, 2, 3}).bytes();
        ConversationCache cache(one * 3, 8);
        cache.set_slot_pin(true);
        cache.put_slot(image({9, 8, 7}), 4, -1);
        cache.put(image({1, 2, 3}));
        check(cache.bytes() == one * 2 && cache.slot_size() == 1, "toggle: both kinds charged while the pin is on");
        cache.set_slot_pin(false);
        check(cache.put(image({5, 6, 7})) && cache.put(image({7, 7, 7})), "toggle off: budgeted parks keep coming");
        check(cache.size() == 4 && cache.slot_size() == 1 && cache.bytes() == one * 4 &&
                  cache.best(b, {}, true).tokens == 3,
              "toggle off: the idle entry left the budget again and pressure spared it while the total passed the cap");
        cache.put_slot(image({4, 4, 4}), 1, -1);   // the caller's count caps the idle kind again
        check(cache.slot_size() == 1 && cache.size() == 4 && cache.best(b, {}, true).tokens == 0,
              "toggle off: keep is back in force and the oldest idle entry leaves");
    }
    {   // pin on: take() and clear() give the shared counters back, spill catches the cross-kind evictions,
        // and a count cap below the batch width (slots < parallel) bites on every park
        const size_t one = image({1, 2, 3}).bytes();
        ConversationCache cache(one * 4, 2);
        cache.set_slot_pin(true);
        cache.set_spill(true);
        cache.put_slot(image({9, 8, 7}), 4, -1);
        cache.put(image({1, 2, 3}));
        const auto taken_ids = cache.best(a, {}, true).index;
        auto taken = cache.take(taken_ids);   // the budgeted one leaves shared accounting
        check(cache.size() == 1 && cache.bytes() == one && !taken.from_slot && cache.slot_size() == 1,
              "pin on: take gives a budgeted entry back across kinds");
        cache.put(std::move(taken));
        check(cache.put(image({5, 6, 7})), "pin on: the count cap below the batch width bites on every park");
        const auto spilled = cache.take_spilled();
        check(spilled.size() == 1 && spilled[0].live.ids == std::vector<int32_t>({9, 8, 7}) &&
                  cache.slot_size() == 0 && cache.size() == 2 && cache.slot_bytes() == 0,
              "pin on: the evicted idle kind waits in the tier below, counters given back");
        const size_t held = cache.bytes();
        check(cache.clear() == held && cache.size() == 0 && cache.bytes() == 0 &&
                  cache.slot_size() == 0 && cache.slot_bytes() == 0,
              "pin on: clear gives every kind's counters back");
        check(cache.take_spilled().size() == 2, "pin on: the cleared conversations join the tier below");
    }
    {   // pin on: a parked slot copy is ONE per slot - the slot's next turn replaces its copy (the freshest wins),
        // and a session's own turns cannot crowd another session's parked copy out of the tier
        // a parked conversation matches a prompt that goes past it (conversation_prefix), so every read below asks
        // with the conversation plus one token of what would come after it
        const std::vector<int32_t> p1 = {1, 2, 0}, p2 = {1, 2, 3, 0}, p3 = {1, 2, 3, 4, 0};
        const std::vector<int32_t> po = {9, 8, 7, 0}, pt = {5, 6, 7, 0};
        ConversationCache cache(image({1, 2, 3, 4}).bytes() * 8, 3);   // the byte cap holds eight: only the count cap can bite
        cache.set_slot_pin(true);
        cache.put_slot(image({1, 2}), 4, 0);
        cache.put_slot(image({1, 2, 3}), 4, 0);
        check(cache.slot_size() == 1 && cache.size() == 1 && cache.best(p2, {}, true).tokens == 3 &&
                  cache.best(p1, {}, true).tokens == 0,
              "pin on: slot 0's next park REPLACES its copy - the newest contents are there, the older ones gone");
        cache.put_slot(image({9, 8, 7}), 4, 1);
        cache.put_slot(image({1, 2, 3, 4}), 4, 0);   // slot 0's turn after that: still its one copy, and the newest one
        check(cache.slot_size() == 2 && cache.best(p3, {}, true).tokens == 4 && cache.best(p2, {}, true).tokens == 0 &&
                  cache.best(po, {}, true).tokens == 3,
              "pin on: every turn of a parked slot keeps that slot's single copy");
        cache.put_slot(image({5, 6, 7}), 4, 2);   // a third session arrives at the count cap
        check(cache.slot_size() == 3 && cache.evictions() == 0 && cache.best(pt, {}, true).tokens == 3 &&
                  cache.best(po, {}, true).tokens == 3 && cache.best(p3, {}, true).tokens == 4,
              "pin on: the cap counts DISTINCT slots, so the parked turns never relieved anything");
    }
    {   // pin on, a FULL tier: the slot's own copy leaves before the caps are counted, so the re-park relieves
        // nobody - and nothing of it reaches the tier below, which a relieved copy would have spilled
        const size_t one = image({1, 2, 3}).bytes();
        ConversationCache cache(one * 8, 2);
        cache.set_slot_pin(true);
        cache.set_spill(true);
        cache.put_slot(image({9, 8, 7}), 4, 0);
        cache.put_slot(image({5, 6, 7}), 4, 1);
        const size_t evicted = cache.evictions();
        cache.put_slot(image({9, 8, 7, 4}), 4, 0);   // full by count: its own copy pays, no other slot's
        check(cache.evictions() == evicted && cache.slot_size() == 2 && cache.take_spilled().empty() &&
                  cache.best(std::vector<int32_t>({9, 8, 7, 4, 0}), {}, true).tokens == 4 &&
                  cache.best(std::vector<int32_t>({5, 6, 7, 0}), {}, true).tokens == 3,
              "pin on: a same-slot re-park at a full tier evicts nothing - the replace runs before the caps");
    }
    {   // the negative control, pin off: the slot identity is inert, the caller's `keep` still caps the parked
        // kind, and one slot's turns still park as several entries - the upstream behaviour, unchanged
        const std::vector<int32_t> p2 = {1, 2, 3, 0}, pt = {5, 6, 7, 0};
        ConversationCache off(0, 4);
        off.put_slot(image({1, 2}), 4, 0);
        off.put_slot(image({1, 2, 3}), 4, 0);
        check(off.slot_size() == 2 && off.size() == 2, "pin off: a slot's turns still park as two entries");
        off.put_slot(image({5, 6, 7}), 2, 1);   // keep=2: the oldest of the three leaves, identity asked for nothing
        check(off.slot_size() == 2 && off.best(p2, {}, true).tokens == 3 && off.best(pt, {}, true).tokens == 3,
              "pin off: the caller's keep rule is unchanged");
    }
    {   // pin ON for a park that names no slot (the solo conversation's path): the identity is not asked for, so the
        // copies of one conversation still pile up - the tier above is all that decides their count
        const std::vector<int32_t> p2 = {1, 2, 3, 0};
        ConversationCache cache(image({1, 2, 3, 4}).bytes() * 8, 3);
        cache.set_slot_pin(true);
        cache.put_slot(image({1, 2}), 4, -1);
        cache.put_slot(image({1, 2, 3}), 4, -1);
        check(cache.slot_size() == 2 && cache.size() == 2 && cache.best(p2, {}, true).tokens == 3,
              "pin on, no slot named: both copies stay, the identity replaces nothing");
    }
    {
        // layer-split parking: checkpoints moved apart into stage parts and put back, no running state copied
        auto running = [](std::initializer_list<int32_t> ids, uint8_t salt, size_t parts) {
            ConversationCheckpoint c;
            c.ids = ids;
            c.state_a.assign(256, salt);
            c.state_c.assign(32, uint8_t(salt + 1));
            c.used = salt;
            for (size_t k = 0; k < parts; ++k) {
                ConversationCheckpoint p;
                p.state_a.assign(128, uint8_t(salt + 10 + k));
                c.stage_parts.push_back(std::move(p));
            }
            return c;
        };
        std::vector<ConversationCheckpoint> checks;
        checks.push_back(running({1, 2}, 3, 2));
        checks.push_back(running({1, 2, 3}, 5, 1));       // an incomplete set: kept aside, put back in place
        checks.push_back(running({1, 2, 3, 4}, 7, 2));
        const auto original = checks;
        const uint8_t* gdn0 = checks[0].state_a.data();
        const uint8_t* part1 = checks[2].stage_parts[1].state_a.data();
        auto split = conversation_checkpoints_split(std::move(checks), 2);
        check(checks.empty() && split.stage0.size() == 2 && split.rest.size() == 1 && split.parts.size() == 2 &&
              split.parts[0].size() == 2 && split.parts[1].size() == 2, "split: complete checkpoints apart, the other aside");
        check(split.stage0[0].stage_parts.empty() && split.parts[1][1].ids == original[2].ids &&
              split.parts[1][1].used == original[2].used && split.parts[0][0].state_a == original[0].stage_parts[0].state_a,
              "split: every stage part carries its checkpoint's ids and LRU stamp");
        check(split.stage0[0].state_a.data() == gdn0 && split.parts[1][1].state_a.data() == part1,
              "split moves the running state (same buffers, no copy)");
        std::vector<ConversationCheckpoint> back;
        check(conversation_checkpoints_merge(std::move(split), back) && back.size() == 3, "merge puts them back");
        bool same = true;
        for (size_t j = 0; j < back.size(); ++j) {
            same = same && back[j].ids == original[j].ids && back[j].state_a == original[j].state_a &&
                   back[j].state_c == original[j].state_c && back[j].used == original[j].used &&
                   back[j].stage_parts.size() == original[j].stage_parts.size();
            for (size_t k = 0; same && k < back[j].stage_parts.size(); ++k)
                same = back[j].stage_parts[k].state_a == original[j].stage_parts[k].state_a;
        }
        check(same, "merge(split(x)) == x, in the original order");
        check(back[0].state_a.data() == gdn0 && back[2].stage_parts[1].state_a.data() == part1, "merge moves them back too");

        auto torn = conversation_checkpoints_split(std::vector<ConversationCheckpoint>(original), 2);
        torn.parts[1].pop_back();
        check(!conversation_checkpoints_merge(std::move(torn), back) && back.empty(), "a stage short of a part is refused");
        auto mixed = conversation_checkpoints_split(std::vector<ConversationCheckpoint>(original), 2);
        mixed.parts[0][0].ids = {9, 9};
        check(!conversation_checkpoints_merge(std::move(mixed), back) && back.empty(), "a part of another checkpoint is refused");
        // a restored image: stage 0's checkpoints and each stage's, with no record of an incomplete one
        ConversationCheckpointSplit restored;
        restored.stage0.push_back(running({4, 5}, 11, 0));
        restored.parts.resize(2);
        for (auto& p : restored.parts) { auto c = running({4, 5}, 12, 0); p.push_back(std::move(c)); }
        check(conversation_checkpoints_merge(std::move(restored), back) && back.size() == 1 &&
              back[0].stage_parts.size() == 2, "a restored image's parts are all whole");
        auto none = conversation_checkpoints_split({}, 3);
        check(conversation_checkpoints_merge(std::move(none), back) && back.empty(), "no checkpoints: nothing to do");
    }
    {
        // the later stages' retained K/V, kept with the first stage's and limited together
        auto kv = [](size_t n) {
            std::vector<ConversationKv> v(2);
            for (auto& l : v) l.k.resize(n, 1);
            return v;
        };
        ConversationCache cache(1 << 20, 4);
        std::vector<std::vector<ConversationKv>> stage_kv;
        stage_kv.push_back(kv(1000));
        stage_kv.push_back(kv(2000));
        cache.retain(kv(500), 40, std::move(stage_kv));
        check(cache.retained_bytes() >= 2 * (500 + 1000 + 2000), "retained bytes count every stage");
        cache.limit_reuse(30);
        auto r = cache.take_reuse();
        check(r.kv.size() == 2 && r.stages.size() == 2 && r.unchanged_tokens == 30 &&
              r.stages[0].unchanged_tokens == 30 && r.stages[1].unchanged_tokens == 30 &&
              r.stages[1].captured_tokens == 40, "every stage's reuse is limited to the first rewrite");
        check(cache.retained_bytes() == 0, "taken once");
        std::vector<std::vector<ConversationKv>> big;
        big.push_back(kv(1 << 20));
        cache.retain(kv(500), 40, std::move(big));
        check(cache.retained_bytes() == 0, "a stage's K/V over the budget drops the whole reuse");
        std::vector<std::vector<ConversationKv>> one;
        one.push_back(kv(100));
        cache.retain(kv(500), 40, std::move(one));
        cache.limit_reuse(0);
        check(cache.retained_bytes() == 0, "a rewrite from the start drops every stage's reuse");
        cache.retain(kv(500), 40);
        r = cache.take_reuse();
        check(r.kv.size() == 2 && r.stages.empty(), "no layer split: no stage reuse, as before");
    }
    {
        // a large checkpoint buffer returns to the pool and comes back at the same size, with its contents intact
        const size_t big = (size_t(3) << 20) + 5;
        const uint8_t* first = nullptr;
        {
            CheckpointBytes a;
            a.resize(big);
            first = a.data();
            a[0] = 9;
            a[big - 1] = 4;
        }
        CheckpointBytes b;
        b.resize(big);
        check(b.data() == first, "a freed large checkpoint buffer is handed out again");
        {
            CheckpointBytes c;
            c.resize(big);
        }
        check(CheckpointBytes::allocator_type::release_pooled() >= big, "the kept blocks are freed");
        check(CheckpointBytes::allocator_type::release_pooled() == 0, "none is kept after that");
        check(b[0] == 9 && b[big - 1] == 4, "a reused buffer is not zeroed");
        CheckpointBytes small(100, 3), copy = small;
        check(copy.size() == 100 && copy[99] == 3, "small buffers still copy and fill");
    }
    {
        // reserved blocks are handed out, come back, and stay through a release
        const size_t big = (size_t(2) << 20) + 7;
        (void) CheckpointBytes::allocator_type::release_pooled();
        check(CheckpointBytes::allocator_type::reserve(big, 6), "six blocks reserved");
        std::vector<CheckpointBytes> held(6);
        for (auto& h : held) h.resize(big);
        check(held[0].data() != held[5].data() && held[5][big - 1] == 0, "each takes a reserved block, written once");
        held.clear();
        check(CheckpointBytes::allocator_type::release_pooled() == 0, "a release keeps the reserved blocks");
        CheckpointBytes again;
        again.resize(big);
        check(again.size() == big, "a reserved block is taken again");
    }
    {
        // reserved blocks are page-locked through the HostPin given; one it refuses is used as ordinary memory; a locked
        // block is handed out before an ordinary one of its size, and every lock is released when its block is freed
        static std::vector<void*> locked;
        static int pins = 0, unpins = 0;
        const HostPin pin{[](void* p, size_t) { ++pins; if (pins % 2 == 0) return false; locked.push_back(p); return true; },
                          [](void* p) { ++unpins; locked.erase(std::find(locked.begin(), locked.end(), p)); }};
        const size_t big = (size_t(3) << 20) + 11;
        (void) CheckpointBytes::allocator_type::release_pooled();
        const size_t before = CheckpointBytes::allocator_type::locked_bytes();
        check(CheckpointBytes::allocator_type::reserve(big, 4, &pin), "four pinned blocks reserved");
        check(pins == 4 && locked.size() == 2, "the driver took two of the four");
        check(CheckpointBytes::allocator_type::locked_bytes() == before + 2 * big, "the locked bytes are counted");
        CheckpointBytes a, b;
        a.resize(big);
        b.resize(big);
        check(std::find(locked.begin(), locked.end(), (void*) a.data()) != locked.end() &&
              std::find(locked.begin(), locked.end(), (void*) b.data()) != locked.end(), "locked blocks are handed out first");
        check((reinterpret_cast<uintptr_t>(a.data()) & 4095) == 0, "a large block starts on a page");
        CheckpointBytes none;
        none.resize(big);
        a[0] = 5;
        std::vector<CheckpointBytes> extra(8);
        for (auto& e : extra) e.resize(big);   // past the reserved ones: ordinary blocks, never locked
        check(pins == 4, "blocks beyond the reserved ones are not locked");
        extra.clear();
        none = CheckpointBytes();
        a = CheckpointBytes();
        b = CheckpointBytes();
        (void) CheckpointBytes::allocator_type::release_pooled();
        check(unpins == 0, "reserved locked blocks stay locked through a release");
        check(CheckpointBytes::allocator_type::locked_bytes() == before + 2 * big, "and stay counted");
    }
    {
        // The bulk (memcmp) key compare against the element-wise reference: every divergence index, a full match, and
        // the lengths around a page boundary.  A key is int32; a prompt may be either width, and the prefix has to
        // answer the same for both.
        auto fill = [](size_t n, int32_t seed) {
            std::vector<int32_t> v(n);
            for (size_t i = 0; i < n; ++i) v[i] = (int32_t) ((i * 7 + (size_t) seed) % 97) - 3;
            return v;
        };
        check(conversation_ids_equal(nullptr, 0, (const int32_t*) nullptr), "an empty slice is equal");
        for (size_t len : {size_t(0), size_t(1), size_t(2), size_t(3), size_t(7), size_t(127), size_t(128),
                           size_t(129), size_t(1024), size_t(4097)}) {
            const std::vector<int32_t> key = fill(len, 1);
            for (size_t at = 0; at <= len; ++at) {          // `at == len`: the prompt starts with the whole key
                std::vector<int32_t> prompt = fill(len + 3, 1);
                if (at < len) prompt[at] = (int32_t) (prompt[at] + 1);   // differs exactly at `at`
                const bool want = conversation_ids_equal_linear(key.data(), len, prompt.data());
                check(conversation_ids_equal(key.data(), len, prompt.data()) == want,
                      "bulk token equality matches the element-wise reference");
                ConversationCheckpoint c;
                c.ids = key;
                const std::vector<int64_t> wide(prompt.begin(), prompt.end());
                check(conversation_prefix(c, prompt, {}) == conversation_prefix(c, wide, {}),
                      "an int32 prompt and an int64 one give the same prefix");
            }
            // the empty-slice boundary: no key, and a key as long as the prompt (the last token is never reused)
            ConversationCheckpoint c;
            c.ids = key;
            check(conversation_prefix(c, std::vector<int32_t>{}, {}) == 0, "an empty prompt matches nothing");
            std::vector<int32_t> exact = fill(len, 1);
            check(conversation_prefix(c, exact, {}) == 0, "a prompt as long as the key cannot consume its last token");
        }
    }
    {
        // put_slot with keep == 0 must not insert into entries_ (evicts existing slots; spills incoming if spilling).
        ConversationCache cache(1 << 20, 4);
        cache.put_slot(image({1, 2, 3}), 2, -1);
        cache.put_slot(image({4, 5, 6}), 2, -1);
        check(cache.size() == 2 && cache.bytes() > 0, "put_slot(keep=2) stores two slot entries");
        cache.put_slot(image({7, 8, 9}), 0, -1);
        check(cache.size() == 0 && cache.bytes() == 0 && cache.take_spilled().empty(),
              "put_slot(keep=0) without spill drops existing slots and does not retain incoming");

        cache.set_spill(true);
        cache.put_slot(image({10, 11, 12}), 2, -1);
        check(cache.size() == 1, "put_slot(keep=2) stores one slot entry with spill enabled");
        cache.put_slot(image({13, 14, 15}), 0, -1);
        auto spilled = cache.take_spilled();
        check(cache.size() == 0 && cache.bytes() == 0 && spilled.size() == 2 &&
              spilled[0].live.ids == std::vector<int32_t>{10, 11, 12} &&
              spilled[1].live.ids == std::vector<int32_t>{13, 14, 15},
              "put_slot(keep=0) with spill evicts existing slots and spills incoming image");
    }
    {
        // With spilling ON, an evicted park only moves into the in-memory spill queue:
        // unless the shed hands it to the tier below, the RAM the caller is short of never
        // comes back and the loop can empty the park tier while freeing nothing (#1131).
        const size_t one = 1u << 20;
        ConversationCache cache(one * 8, 4);
        cache.set_spill(true);
        auto padded = [](std::initializer_list<int32_t> ids) {
            SavedConversation s;
            s.live.ids = ids;
            s.live.state_a.resize(one, 3);
            s.cvec = true;
            return s;
        };
        check(cache.put(padded({1, 2, 3})), "spill-shed: park A");
        check(cache.put(padded({4, 5, 6})), "spill-shed: park B");
        check(cache.put(padded({7, 8, 9})), "spill-shed: park C");
        size_t calls = 0, drains = 0, handed = 0;
        const size_t shed = cache.evict_until_fits(
            [&] { ++calls; return calls >= 3; },
            [&] {
                ++drains;
                for (const auto& sc : cache.take_spilled()) {
                    ++handed;
                    check(!sc.live.ids.empty(), "spill-shed: a handed park still names its conversation");
                }
            });
        check(shed == 2, "spill-shed: two oldest parks shed before the caller passes");
        check(drains == 2, "spill-shed: the tier below is asked once per shed park");
        check(handed == 2, "spill-shed: both shed parks reached the tier below");
        check(cache.take_spilled().empty(), "spill-shed: nothing stays queued in RAM");
        check(cache.size() == 1, "spill-shed: the newest park survives the shed");
    }
    {
        // RAM-pressure shedding: the container has budget room, the caller's
        // physical check does not pass until two parks are gone.
        const size_t one = 1u << 20;
        ConversationCache cache(one * 8, 4);
        auto padded = [](std::initializer_list<int32_t> ids) {
            SavedConversation s;
            s.live.ids = ids;
            s.live.state_a.resize(one, 3);
            s.cvec = true;
            return s;
        };
        check(cache.put(padded({1, 2, 3})), "RAM-shed: park A");
        check(cache.put(padded({4, 5, 6})), "RAM-shed: park B");
        check(cache.put(padded({7, 8, 9})), "RAM-shed: park C");
        cache.put_slot(padded({10, 11}), 4, -1);        // an idle slot's park
        const size_t slot_pinned = cache.slot_size();
        size_t calls = 0;
        const size_t shed = cache.evict_until_fits([&] { ++calls; return calls >= 3; });
        check(shed == 2, "RAM-shed: two oldest parks shed before the caller passes");
        check(cache.evictions() == 2, "RAM-shed: the sheds count as evictions");
        check(cache.slot_size() == slot_pinned, "RAM-shed: idle-slot parks are never shed here");
        check(cache.size() == 2, "RAM-shed: newest park and the slot survive");
    }
    std::printf("conversation_cache_test: %d checks passed\n", checks);
}

