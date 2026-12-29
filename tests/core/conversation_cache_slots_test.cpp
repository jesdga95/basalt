// tests/core/conversation_cache_slots_test.cpp - conversation_cache_test cases from the idle slots on: slot conversations, the
// tiers, the host-memory lock and the park ceiling.
#include "conversation_cache_fixture.hpp"

namespace conversation_cache_test {
void conversation_cache_slot_cases(const std::vector<int64_t>& a, const std::vector<int64_t>& b) {
    {
        auto saved = kv_image({1, 2, 3, 4}, 4096);
        ConversationCheckpoint checkpoint;
        checkpoint.ids = {1, 2, 3};
        checkpoint.state_a.assign(32, 7);
        saved.checkpoints.push_back(checkpoint);
        const size_t budget = saved.bytes();
        ConversationCache cache(budget, 1);
        cache.set_lock(&kFakeLock, budget);
        check(cache.put(std::move(saved)), "a reusable image fits the exact budget");
        const std::vector<int32_t> prompt{1, 2, 3, 9};
        for (int receiver = 0; receiver < 6; ++receiver) {
            const auto match = cache.best(prompt, {}, 0);
            check(match.tokens == 3 && !match.live && !cache.shares_start_only(match),
                  "each receiver reaches the deepest checkpoint");
            check(cache.keep_after_restore(match, 6) && !cache.keep_after_restore(match, 1),
                  "parallel restoration keeps an image that a sole receiver consumes");
            cache.note_hit(match.index);
            auto loan = cache.take(match.index);
            check(cache.bytes() == 0 && cache.slot_bytes() == 0 && cache.evictable_bytes() == 0,
                  "an outstanding loan leaves no duplicate budget accounting");
            check(!cache.make_room(1, loan.bytes()), "a loan at the budget leaves no room for another allocation");
            check(!cache.put(image({9, 8}), loan.bytes()), "another park cannot hide the loan's bytes");
            check(cache.put_back(std::move(loan), 6) && cache.bytes() == budget && cache.size() == 1,
                  "returning a successful, refused or cancelled loan counts its bytes once");
            check(cache.retained_bytes() == 0 && cache.evictions() == 0,
                  "a loan never transfers its payload into active segment reuse");
        }
        auto live = cache.best(std::vector<int32_t>{1, 2, 3, 4, 5}, {}, 0);
        check(live.live && cache.keep_after_restore(live, 6), "parallel receivers keep a live-image match too");
        auto returned = cache.take(live.index);
        check(returned.hits == 6, "all borrowed restores contribute to the value policy");
        check(cache.locked_bytes() == 0, "the final take releases the returned image's lock");
        check(!cache.keep_after_restore({}, 6) && !cache.keep_after_restore({99, 3, true}, 6),
              "absent matches cannot borrow an image");
    }
    {
        auto saved = kv_image({1, 2, 3, 4}, 256);
        saved.checkpoints.push_back(saved.live);
        const size_t budget = saved.bytes();
        ConversationCache cache(budget, 2);
        cache.put_slot(std::move(saved), 6);
        for (int receiver = 0; receiver < 6; ++receiver) {
            const auto match = cache.best(std::vector<int32_t>{1, 2, 3, 4, 5}, {}, 0);
            check(cache.keep_after_restore(match, 6), "idle-slot images are reusable across parallel receivers");
            auto loan = cache.take(match.index);
            check(loan.from_slot && cache.slot_size() == 0 && cache.slot_bytes() == 0,
                  "taking a slot loan decrements both slot counters");
            check(cache.put_back(std::move(loan), 6), "the slot image is returned");
            check(cache.size() == 1 && cache.slot_size() == 1 && cache.slot_bytes() == budget &&
                  cache.bytes() == budget && cache.evictable_bytes() == budget,
                  "returning a slot loan restores both counters exactly");
        }
        auto newer = image({1, 2, 3, 4, 8});
        ConversationCheckpoint checkpoint;
        checkpoint.ids = {1, 2, 3, 4};
        newer.checkpoints.push_back(checkpoint);
        check(cache.put(std::move(newer)) && cache.superseded() == 1 && cache.size() == 1 &&
              cache.slot_size() == 0 && cache.slot_bytes() == 0,
              "a later turn supersedes a returned slot image without stale duplicates");
        check(cache.evictable_bytes() == cache.bytes() && cache.bytes() <= budget,
              "supersession moves no slot bytes into uncounted budgeted storage");
    }
    for (const bool slot : {false, true}) {
        ConversationCache cache(1 << 20, 8);
        auto old = image({1, 2, 3, 4});
        old.checkpoints.push_back(old.live);
        if (slot) cache.put_slot(std::move(old), 6);
        else check(cache.put(std::move(old)), "the older turn parks");
        auto loan = cache.take(0);
        auto newer = image({1, 2, 3, 4, 5});
        newer.checkpoints = {loan.live, newer.live};
        check(cache.put(std::move(newer)), "the outgoing state parks while its predecessor is borrowed");
        const size_t bytes = cache.bytes();
        check(cache.put_back(std::move(loan), 6) && cache.size() == 1 && cache.bytes() == bytes &&
              cache.slot_size() == 0 && cache.superseded() == 1,
              "returning a borrowed predecessor never resurrects a superseded turn");
    }
    {
        ConversationCache cache(1 << 20, 4);
        auto loan = image({1, 2, 3, 4, 5, 6, 7, 8});
        ConversationCheckpoint root;
        root.ids = {1, 2, 3};
        loan.checkpoints.push_back(root);
        check(cache.put(std::move(loan)), "a live match with an earlier root parks");
        loan = cache.take(0);
        auto outgoing = image({1, 2, 3, 99, 98, 97});
        outgoing.checkpoints.push_back(root);
        check(cache.put(std::move(outgoing)), "a displaced branch sharing only the root parks during restore");
        check(cache.put_back(std::move(loan), 6), "the deeper live image returns");
        check(cache.best(std::vector<int32_t>{1, 2, 3, 4, 5, 6, 7, 8, 9}, {}, 0).tokens == 8,
              "a common root does not let an older divergent tail supersede a borrowed live prefix");
        check(cache.size() == 2 && cache.best(std::vector<int32_t>{1, 2, 3, 99, 98, 97, 96}, {}, 0).tokens == 6,
              "returning an old loan also preserves the newly displaced divergent branch");
    }
    {
        ConversationCache cache(0, 1);
        auto saved = image({1, 2, 3, 4});
        ConversationCheckpoint root, turn;
        root.ids = {1};
        turn.ids = {1, 2, 3};
        saved.checkpoints = {root, turn};
        cache.put_slot(std::move(saved), 1);
        check(!cache.keep_after_restore(cache.best(std::vector<int32_t>{1, 2, 3, 9}, {}, 0), 1),
              "a sole untiered receiver still consumes its deepest match");
        check(cache.keep_after_restore(cache.best(std::vector<int32_t>{1, 9}, {}, 0), 1),
              "a sole untiered receiver still borrows only a shared root");
        check(cache.drop_untiered_park() && cache.size() == 0 && cache.slot_bytes() == 0,
              "untiered replacement releases the sole reusable park as before");
    }
    {   // an idle slot's conversation: outside the byte budget, at most `keep` of them, the longest parked leaving
        ConversationCache off(0, 4);
        off.put_slot(image({1, 2, 3}), 2);
        check(off.size() == 1 && off.slot_size() == 1 && off.best(a, {}, 0).tokens == 3,
              "a cache without a budget keeps an idle slot's conversation");
        off.put_slot(image({9, 8, 7}), 2);
        off.put_slot(image({5, 6, 7}), 2);
        check(off.slot_size() == 2 && off.best(a, {}, 0).tokens == 0 && off.best(b, {}, 0).tokens == 3,
              "past `keep` the longest parked one leaves");
        auto taken = off.take(off.best(b, {}, 0).index);
        check(taken.from_slot && off.slot_size() == 1 && off.slot_bytes() == off.bytes(),
              "taking one gives its bytes back");
        check(!off.put(std::move(taken)) && off.size() == 1, "a cache without a budget still parks nothing else");
        check(off.clear() > 0 && off.slot_size() == 0 && off.slot_bytes() == 0 && off.size() == 0,
              "a clear drops the idle slots' conversations too");
    }
    {   // the bytes the cache destroys come back to its caller (#2568): what reached the allocator, not what a
        // take handed to a session or a spill handed to the tier below.
        auto kv = [](size_t n) {
            std::vector<ConversationKv> v(2);
            for (auto& l : v) l.k.resize(n, 1);
            return v;
        };
        ConversationCache off(0, 4);
        const size_t one = image({1, 2, 3}).bytes();
        off.put_slot(image({1, 2, 3}), 1);
        check(off.take_freed() == 0, "a park that destroys nothing frees nothing");
        off.put_slot(image({9, 8, 7}), 1);   // past keep=1: the first park dies
        check(off.take_freed() == one, "an evicted park's bytes reach the release caller");
        const size_t short4 = image({4, 4, 4, 1}).bytes();
        off.put_slot(image({4, 4, 4, 1}), 1);   // the {9,8,7} park dies with it
        check(off.take_freed() == one, "the second keep-overflow eviction counts too");
        off.put_slot(image({4, 4, 4, 1, 5}), 1);   // the same conversation's longer copy supersedes the shorter
        check(off.take_freed() == short4, "a superseded copy's bytes reach the release caller");
        const auto m = off.best(std::vector<int64_t>{4, 4, 4, 1, 5}, {}, 0);
        auto back = off.take(m.index);
        check(off.take_freed() == 0, "a take hands the bytes to the session and frees nothing");
        ConversationCache with(1 << 20, 4);   // retaining is a budgeted-cache thing
        const int marker = 0, other = 0;
        with.retain(kv(152), 16, {}, &marker);
        const size_t retained = with.retained_bytes();
        check(retained > 0 && with.take_freed() == 0, "retaining counts no free");
        with.drop_reuse_unless(&other);   // another owner arrives: the retained buffers die
        check(with.take_freed() == retained, "a shed retained set counts its bytes");
        off.put_slot(image({1, 2, 3}), 1);
        check(off.drop_untiered_park() && off.take_freed() == one, "untiered eviction counts its destroyed image");
        off.put_slot(image({1, 2, 3}), 1);
        off.clear();
        check(off.take_freed() == one, "clear counts destroyed images");
        off.set_spill(true);
        off.put_slot(image({1, 2, 3}), 1);
        off.clear();
        check(off.take_freed() == 0 && off.take_spilled().size() == 1, "clear moving a park to disk frees nothing");
    }
    {   // one slot, no budget: a side request displaces the conversation, the next turn takes it back, the side one waits
        ConversationCache off(0, 4);
        const std::vector<int32_t> next{1, 2, 3, 4, 5};
        off.put_slot(image({1, 2, 3}), 1);   // the side request {9, 8} arrives: the conversation leaves the session
        const auto m = off.best(next, {}, 0);
        check(m.tokens == 3 && m.live, "the next turn finds the displaced conversation");
        auto back = off.take(m.index);
        off.put_slot(image({9, 8}), 1);   // the side request's own state leaves as the conversation comes back
        check(back.live.ids == std::vector<int32_t>({1, 2, 3}) && off.slot_size() == 1 &&
              off.best(std::vector<int32_t>{9, 8, 7}, {}, 0).tokens == 2, "one image at a time, the newest kept");
        off.put_slot(std::move(back), 1);
        check(off.slot_size() == 1 && off.best(next, {}, 0).tokens == 3 &&
              off.best(std::vector<int32_t>{9, 8, 7}, {}, 0).tokens == 0, "a second park replaces the first");
        const size_t evictions = off.evictions();
        check(off.drop_untiered_park() && off.size() == 0 && off.slot_size() == 0 && off.bytes() == 0 &&
              off.slot_bytes() == 0 && off.evictions() == evictions + 1, "release the previous park before a new capture");
        check(!off.drop_untiered_park() && off.evictions() == evictions + 1, "no previous park to drop twice");
    }
    {   // beside a budget: the idle slots' conversations count against it like every other park. Over the budget the
        // oldest leaves first across both kinds; within it they are kept past the budgeted parks.
        const size_t one = image({1, 2, 3}).bytes();
        ConversationCache cache(one * 2, 4);
        cache.set_spill(true);
        cache.put_slot(image({9, 8, 7}), 4);
        check(cache.put(image({1, 2, 3})) && cache.size() == 2 && cache.slot_size() == 1 &&
                  cache.bytes() <= one * 2 && cache.best(a, {}, 0).tokens == 3 &&
                  cache.best(b, {}, 0).tokens == 3,
              "a budgeted park fits beside an idle slot's conversation within the budget");
        check(cache.put(image({5, 6})) && cache.size() == 2 && cache.slot_size() == 1 &&
                  cache.bytes() <= one * 2 && cache.best(b, {}, 0).tokens == 3 &&
                  cache.best(a, {}, 0).tokens == 0 && cache.best(std::vector<int64_t>{5, 6, 7}, {}, 0).tokens == 2,
              "over the budget the oldest budgeted park leaves first, the idle slot's kept");
        check(cache.evictions() == 1 && cache.dropped() == 0,
              "spilling hands the evicted park to the tier below: an eviction, not a loss");
        cache.put_slot(image({7, 7, 7}), 1);
        check(cache.slot_size() == 2 && cache.bytes() <= one * 2 && cache.evictions() == 2,
              "a slot park over the budget sheds the oldest budgeted park, the slot's kept");
    }
    {   // each destroyed park names what ran short; a spilled one names nothing
        using Drop = ConversationDrop;
        const size_t one = image({1, 2, 3}).bytes();
        std::vector<std::pair<int32_t, Drop>> gone;
        const auto note = [&](const SavedConversation& e, Drop cause) { gone.emplace_back(e.live.ids.at(0), cause); };
        ConversationCache count(one * 8, 2);
        count.on_drop(note);
        for (int32_t id = 1; id <= 3; ++id) check(count.put(image({id, 2, 3})), "a park within the budget is kept");
        check(gone == std::vector<std::pair<int32_t, Drop>>{{1, Drop::Count}} && count.dropped() == 1,
              "the oldest park leaves for the count");
        gone.clear();
        for (int32_t id = 4; id <= 7; ++id) count.put_slot(image({id, 2, 3}), 3);
        check(gone == std::vector<std::pair<int32_t, Drop>>{{4, Drop::Count}}, "an idle slot's park leaves for the slots' count");
        gone.clear();
        bool fits = false;
        check(count.evict_until_fits([&] { return std::exchange(fits, true); }) == 1 &&
                  gone == std::vector<std::pair<int32_t, Drop>>{{2, Drop::HostRam}}, "a shed names the host's RAM");
        gone.clear();
        ConversationCache bytes(one * 2, 8);
        bytes.on_drop(note);
        for (int32_t id = 1; id <= 3; ++id) check(bytes.put(image({id, 2, 3})), "a park the budget can hold is kept");
        bytes.put_slot(image({4, 2, 3}), 8);
        check(gone == std::vector<std::pair<int32_t, Drop>>{{1, Drop::Budget}, {2, Drop::Budget}},
              "the oldest parks leave for the budget");
        gone.clear();
        bytes.set_spill(true);
        check(bytes.put(image({5, 2, 3})) && gone.empty() && bytes.take_spilled().size() == 1,
              "a park handed to the tier below is not dropped");
        ConversationCache off(0, 0);
        off.on_drop(note);
        off.put_slot(image({6, 2, 3}), 1);
        check(off.drop_untiered_park() && gone == std::vector<std::pair<int32_t, Drop>>{{6, Drop::Replaced}},
              "the one park kept with no tier leaves for its replacement");
    }
    {   // a later turn of the same conversation supersedes its earlier copy (drop_superseded), within a budget that
        // holds both checkpointed images: the supersede rule is exercised without tripping the oversized-image rule.
        const size_t one = image({1, 2, 3}).bytes();
        ConversationCache cache(one * 8, 4);
        cache.set_spill(true);
        SavedConversation turn = image({4, 4, 4, 5, 5});
        ConversationCheckpoint cp;
        cp.ids = {4, 4, 4};
        turn.checkpoints.push_back(cp);
        SavedConversation older = image({4, 4, 4, 1});
        older.checkpoints.push_back(cp);
        check(older.bytes() <= one * 8 && turn.bytes() <= one * 8, "the checkpointed images fit the budget");
        cache.put_slot(std::move(older), 4);
        cache.put_slot(std::move(turn), 4);
        check(cache.superseded() == 1 && cache.slot_size() == 1, "a later turn of the same conversation supersedes its copy");
    }
    {   // A single image larger than the whole budget, in an empty cache,
        // must not be inserted over the budget. With spilling on it is routed to the tier below (kept, not lost);
        // with spilling off it is refused outright. Both leave bytes() at or under the budget.
        const size_t budget = image({1, 2, 3}).bytes();
        auto oversized = [&](size_t pad) {
            SavedConversation s;
            s.live.ids = {1, 2, 3};
            s.live.state_a.resize(pad, 3);
            s.adapter = 0;
            return s;
        };
        check(oversized(budget + 528).bytes() > budget, "the image is larger than the whole budget");
        {   // spilling ON: routed to the tier below, never inserted over the budget, identity AND payload kept (no data loss)
            ConversationCache cache(budget, 4);
            cache.set_spill(true);
            SavedConversation big_img = oversized(budget + 528);
            ConversationCheckpoint cp;
            cp.ids = {1, 2};
            big_img.checkpoints.push_back(cp);
            cache.put_slot(std::move(big_img), 4);
            check(cache.bytes() <= budget && cache.size() == 0 && cache.slot_size() == 0,
                  "an oversized single image is not inserted over the budget (spill on)");
            auto spilled = cache.take_spilled();
            check(spilled.size() == 1 && spilled[0].from_slot && spilled[0].live.ids == std::vector<int32_t>({1, 2, 3}) &&
                  spilled[0].checkpoints.size() == 1 && spilled[0].checkpoints[0].ids == std::vector<int32_t>({1, 2}),
                  "the oversized image is routed to the tier below, its conversation identity and checkpoints kept (spill on)");
        }
        {   // spilling OFF: refused outright, never inserted over the budget, never silently lost from a full cache
            ConversationCache cache(budget, 4);
            cache.put_slot(oversized(budget + 528), 4);
            check(cache.bytes() <= budget && cache.size() == 0 && cache.slot_size() == 0,
                  "an oversized single image is refused, not inserted over the budget (spill off)");
            check(cache.take_spilled().empty(), "with no tier below nothing is spilled");
        }
        // the budgeted put() path refuses it too (make_room's refusal), consistently
        {
            ConversationCache cache(budget, 4);
            check(!cache.put(oversized(budget + 528)) && cache.bytes() <= budget && cache.size() == 0,
                  "put() refuses an oversized single image, staying under the budget");
        }
        {   // Reject before eviction; an unrelated useful park remains available.
            ConversationCache cache(budget, 4);
            cache.set_spill(true);
            cache.put_slot(image({9, 8, 7}), 1);
            check(!cache.can_fit_slot(oversized(budget + 528).bytes()), "an oversized slot capture cannot fit");
            cache.put_slot(oversized(budget + 528), 1);
            check(cache.size() == 1 && cache.evictions() == 0 && cache.best(b, {}, 0).tokens == 3 &&
                      cache.take_spilled().size() == 1,
                  "an oversized incoming slot spills without evicting the unrelated resident image");
        }
        {   // Ready and in-flight prefault allocations already consume this global budget.
            ConversationCache cache(budget, 4);
            auto reserved = cache.prefault_counter();
            reserved->store(budget);
            check(!cache.can_fit_slot(budget) && cache.can_fit_slot(budget, budget),
                  "a slot capture may only credit prefault bytes that it will consume");
            cache.put_slot(image({1, 2, 3}), 1);
            check(cache.size() == 0 && cache.bytes() + cache.prefault_bytes() <= budget,
                  "idle parks also leave room for reserved prefault buffers");
        }
    }
    {   // Admission (can_fit/retain) counts accounted_bytes() = bytes_ + retained
        // K/V, but eviction ran on bytes_ alone, so a slot whose retained K/V was accounted at admission was not
        // counted when evicting. Eviction now speaks the same currency: the retained buffers are dropped (never
        // spilled) to make room, so bytes() stays at or under the budget.
        auto kv = [](size_t n) {
            std::vector<ConversationKv> v(2);
            for (auto& l : v) l.k.resize(n, 1);
            return v;
        };
        ConversationCache probe(1 << 20, 4);
        probe.retain(kv(152), 16);
        const size_t retained = probe.retained_bytes();
        check(retained > 0, "the probe retained some K/V");
        // the reviewers' exact case: a budget that holds the retained K/V (304 B) and nothing more, then a fitting
        // 76 B slot image. Eviction on bytes_ alone admits it without counting the retained K/V, so bytes() reaches
        // retained + 76 (380 > 304). Eviction on accounted_bytes() drops the retained buffers to make room, keeping
        // bytes() at or under the budget.
        ConversationCache cache(retained, 4);
        cache.set_spill(true);
        cache.retain(kv(152), 16);
        check(cache.retained_bytes() == retained && cache.bytes() == retained,
              "retained K/V admitted, filling the budget");
        cache.put_slot(image({1, 2, 3}), 4);   // a fitting slot image on top of the retained K/V
        check(cache.bytes() <= retained,
              "a fitting slot image over a full retained-K/V budget does not push bytes() over it (admit==evict currency)");
        check(cache.retained_bytes() == 0, "the retained K/V is dropped to make room, never spilled");
        check(cache.slot_size() == 1 && cache.best(std::vector<int32_t>{1, 2, 3, 99}, {}, 0).tokens == 3,
              "the slot image stays for a fast resume");
    }
    {   // the core of the patch: slot parks count toward the global budget. Over it, the oldest leaves to the tier
        // below across both kinds; slot ownership and fast resume survive for what stays.
        const size_t one = 1u << 20;
        auto padded = [](std::initializer_list<int32_t> ids) {
            SavedConversation s;
            s.live.ids = ids;
            s.live.state_a.resize(one, 3);
            s.adapter = 0;
            return s;
        };
        ConversationCache cache(one * 3, 4);
        cache.set_spill(true);
        cache.put_slot(padded({1, 2, 3}), 4);
        cache.put_slot(padded({4, 5, 6}), 4);
        check(cache.slot_size() == 2 && cache.bytes() <= one * 3, "two slot parks stay within the budget");
        cache.put_slot(padded({7, 8, 9}), 4);   // the third would fill it past its edge: the oldest leaves
        auto spilled = cache.take_spilled();
        check(spilled.size() == 1 && spilled[0].from_slot &&
              spilled[0].live.ids == std::vector<int32_t>({1, 2, 3}),
              "the oldest slot park leaves to the tier below, keeping its slot identity");
        check(cache.slot_size() == 2 && cache.bytes() <= one * 3, "the cache is back under the budget");
        check(cache.put(padded({10, 11, 12})) && cache.bytes() <= one * 3,
              "a budgeted park over the budget sheds more, staying under it");
        check(cache.best(std::vector<int32_t>{10, 11, 12, 13}, {}, 0).tokens == 3,
              "the new park stays for a fast resume");
    }
    {   // serial multi-session workflow (e.g. max-running=1, keep=1) with a configured cache budget keeps up to slots_
        // distinct parked conversations within budget_ instead of capping at keep=1: the budget is global, so the
        // fourth park makes room for itself across both kinds
        const size_t one = image({1, 2, 3}).bytes();
        ConversationCache cache(one * 3, 4);
        cache.put_slot(image({1, 2, 3}), 1);
        cache.put_slot(image({4, 5, 6}), 1);
        cache.put_slot(image({7, 8, 9}), 1);
        check(cache.slot_size() == 3, "put_slot(keep=1) with budget keeps 3 distinct conversations within budget");
        cache.put_slot(image({10, 11, 12}), 1);
        check(cache.slot_size() == 3 && cache.bytes() <= one * 3 &&
                  cache.best(std::vector<int32_t>{1, 2, 3, 99}, {}, 0).tokens == 0 &&
                  cache.best(std::vector<int32_t>{7, 8, 9, 99}, {}, 0).tokens == 3,
              "put_slot(keep=1) evicts the oldest park when the global budget is over");
    }
    {   // the longest parked conversation a caller accepts leaves, an idle slot's or a budgeted one alike
        ConversationCache cache(1 << 20, 4);
        cache.set_spill(true);
        cache.put_slot(image({9, 8, 7}), 4);
        check(cache.put(image({1, 2, 3})) && cache.put(image({5, 6})), "park two beside an idle slot's conversation");
        cache.put_slot(image({4, 4, 4, 4}), 4);
        const auto any = [](const SavedConversation&) { return true; };
        const auto longer = [](const SavedConversation& c) { return c.live.ids.size() >= 3; };
        check(!cache.take_oldest([](const SavedConversation&) { return false; }) && cache.size() == 4,
              "nothing leaves when no conversation is accepted");
        auto first = cache.take_oldest(any);
        check(first && first->from_slot && first->live.ids == std::vector<int32_t>({9, 8, 7}) && cache.slot_size() == 1,
              "the longest parked one leaves first, with its bookkeeping");
        auto second = cache.take_oldest(longer);
        check(second && !second->from_slot && second->live.ids == std::vector<int32_t>({1, 2, 3}), "then the next");
        auto third = cache.take_oldest(longer);
        check(third && third->live.ids == std::vector<int32_t>({4, 4, 4, 4}) && cache.slot_size() == 0 &&
                  cache.slot_bytes() == 0, "one that is not accepted is passed over");
        check(!cache.take_oldest(longer) && cache.size() == 1 && cache.bytes() == image({5, 6}).bytes() &&
                  cache.best(std::vector<int64_t>{5, 6, 7}, {}, 0).tokens == 2, "and stays parked");
        check(cache.evictions() == 0 && cache.take_spilled().empty(), "taking is no eviction and spills nothing");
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
        (void) CheckpointBytes::allocator_type::release_pooled();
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
        // unaligned reserved block smaller than the page-rounded take must be handed out whole instead of underflowing
        const size_t res_bytes = (size_t(7) << 20) + 2000;
        const size_t req_bytes = (size_t(7) << 20) + 1000;
        (void) CheckpointBytes::allocator_type::release_pooled();
        check(CheckpointBytes::allocator_type::reserve(res_bytes, 1), "one unaligned block reserved");
        const uint8_t* p1 = nullptr;
        {
            CheckpointBytes first;
            first.resize(req_bytes);
            p1 = first.data();
            first[0] = 1;
            first[req_bytes - 1] = 2;
            check(CheckpointBytes::allocator_type::release_pooled() == 0,
                  "no bogus unreserved split piece remains while whole block is held");
        }
        CheckpointBytes whole;
        whole.resize(res_bytes);
        check(whole.data() == p1, "the whole unaligned reserved block returns intact for reuse");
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
        cache.put_slot(image({1, 2, 3}), 2);
        cache.put_slot(image({4, 5, 6}), 2);
        check(cache.size() == 2 && cache.bytes() > 0, "put_slot(keep=2) stores two slot entries");
        cache.put_slot(image({7, 8, 9}), 0);
        check(cache.size() == 0 && cache.bytes() == 0 && cache.take_spilled().empty(),
              "put_slot(keep=0) without spill drops existing slots and does not retain incoming");

        cache.set_spill(true);
        cache.put_slot(image({10, 11, 12}), 2);
        check(cache.size() == 1, "put_slot(keep=2) stores one slot entry with spill enabled");
        cache.put_slot(image({13, 14, 15}), 0);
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
            s.adapter = 0;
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
            s.adapter = 0;
            return s;
        };
        check(cache.put(padded({1, 2, 3})), "RAM-shed: park A");
        check(cache.put(padded({4, 5, 6})), "RAM-shed: park B");
        check(cache.put(padded({7, 8, 9})), "RAM-shed: park C");
        cache.put_slot(padded({10, 11}), 4);            // an idle slot's park
        const size_t slot_pinned = cache.slot_size();
        ConversationKv layer;
        layer.k.resize(64);
        std::vector<ConversationKv> retained;
        retained.push_back(std::move(layer));
        cache.retain(std::move(retained), 16);
        const size_t reclaimable = cache.evictable_bytes();
        check(cache.retained_bytes() > 0 && cache.slot_bytes() > 0 &&
              reclaimable == cache.bytes() - cache.retained_bytes() &&
              reclaimable > cache.bytes() - cache.slot_bytes() - cache.retained_bytes(),
              "RAM-shed: reclaimable bytes count every parked conversation, idle slots' included, and exclude the retained K/V");
        size_t calls = 0;
        const size_t shed = cache.evict_until_fits([&] { ++calls; return calls >= 3; });
        check(shed == 2, "RAM-shed: two oldest parks shed before the caller passes");
        check(cache.evictions() == 2, "RAM-shed: the sheds count as evictions");
        check(cache.slot_size() == slot_pinned, "RAM-shed: an idle slot's park stays while a budgeted one can go");
        check(cache.size() == 2, "RAM-shed: newest park and the slot survive");
        check(cache.evictable_bytes() < reclaimable, "RAM-shed: evicted parks no longer contribute to reclaimable bytes");
    }
    {
        // A tier that holds only idle slots' parks (every park of a shared KV pool is one): the caller's RAM check
        // passes once the longest-parked one is gone, so it goes and the newer one stays.  Budgeted parks go first.
        const size_t one = 1u << 20;
        auto padded = [](std::initializer_list<int32_t> ids) {
            SavedConversation s;
            s.live.ids = ids;
            s.live.state_a.resize(one, 3);
            s.adapter = 0;
            return s;
        };
        ConversationCache cache(one * 8, 4);
        cache.put_slot(padded({1, 2, 3}), 64);          // a finished conversation whose client never comes back
        cache.put_slot(padded({4, 5, 6}), 64);
        size_t calls = 0;
        size_t shed = cache.evict_until_fits([&] { return ++calls >= 2; });
        check(shed == 1, "slot-shed: the longest-parked slot conversation leaves for a park RAM is short for");
        check(cache.slot_size() == 1 && cache.best(std::vector<int32_t>{4, 5, 6, 7}, {}, 0).tokens == 3,
              "slot-shed: the newer slot park stays");
        check(cache.evictions() == 1, "slot-shed: the shed counts as an eviction");

        check(cache.put(padded({7, 8, 9})), "slot-shed: a budgeted park beside it");
        calls = 0;
        shed = cache.evict_until_fits([&] { return ++calls >= 2; });
        check(shed == 1 && cache.slot_size() == 1 && cache.size() == 1, "slot-shed: a budgeted park goes before a slot's");
    }
    {
        // Value eviction: among the budgeted parks the one expected to save the least prefill per MiB of RAM kept
        // leaves first. The dense one (13 tokens in ~1 MiB) stays, the sparse one (3 tokens in ~30 MiB) leaves.
        const size_t one = 1u << 20;
        ConversationCache cache(40 * one, 8, true);
        auto made = [](std::initializer_list<int32_t> ids, size_t state_bytes) {
            SavedConversation s;
            s.live.ids = ids;
            s.live.state_a.resize(state_bytes, 7);
            s.adapter = 0;
            return s;
        };
        check(cache.put(made({1, 2, 3}, 30 * one)), "value: park the sparse one");
        check(cache.put(made({4, 5, 6, 7, 8, 9, 10, 11, 12, 13, 14, 15, 16}, one)), "value: park the dense one");
        check(cache.make_room(15 * one), "value: room made");
        check(cache.evictions() == 1 && cache.size() == 1, "value: exactly one park left");
        check(cache.best(std::vector<int32_t>{4, 5, 6, 7, 8, 9, 10, 11, 12, 13, 14, 15, 16, 99}, {}, 0).tokens == 13,
              "value: the dense park survived");
        check(cache.best(std::vector<int32_t>{1, 2, 3}, {}, 0).tokens == 0, "value: the sparse park left");
    }
    {
        // Two parks of equal density: the score tie keeps the deque's front, so the older one leaves.
        const size_t one = 1u << 20;
        ConversationCache cache(40 * one, 8, true);
        auto made = [](std::initializer_list<int32_t> ids, size_t state_bytes) {
            SavedConversation s;
            s.live.ids = ids;
            s.live.state_a.resize(state_bytes, 7);
            s.adapter = 0;
            return s;
        };
        check(cache.put(made({1, 2, 3}, 10 * one)), "tie: park the older");
        check(cache.put(made({4, 5, 6}, 10 * one)), "tie: park the newer");
        check(cache.make_room(29 * one), "tie: room made");   // one park's worth of room: only the tie-break evicts
        check(cache.size() == 1 && cache.best(std::vector<int32_t>{4, 5, 6, 7}, {}, 0).tokens == 3,
              "tie: the older one left");
    }
    for (int hits = 0; hits <= 2; ++hits) {
        // Equal token counts. A costs about 2.5 times as much RAM as B, so only the second hit puts A ahead.
        ConversationCache cache(1u << 20, 2, true);
        auto a = image({1, 2, 3}), b = image({4, 5, 6});
        a.live.state_a.resize(5 * 1024);
        b.live.state_a.resize(2 * 1024);
        check(cache.put(std::move(a)), "hits: park A");
        check(cache.put(std::move(b)), "hits: park B");
        for (int i = 0; i < hits; ++i) cache.note_hit(0);
        cache.note_hit(99);
        check(cache.make_room(0), "hits: make room for a third park");
        check(cache.evictions() == 1 && cache.size() == 1, "hits: exactly one park left");
        check(cache.best(std::vector<int32_t>{1, 2, 3, 7}, {}, 0).tokens == (hits == 2 ? 3 : 0),
              "hits: A survives only after two hits");
        check(cache.best(std::vector<int32_t>{4, 5, 6, 7}, {}, 0).tokens == (hits == 2 ? 0 : 3),
              "hits: B survives until A has two hits");
    }
    for (uint64_t high_hits : {0xffffffffULL, 1ULL << 32}) {
        // RAM-only value eviction must keep a 64-bit hit count above a cold entry across the 32-bit boundary.
        ConversationCache cache(1u << 20, 2, true);
        auto hot = image({1, 2, 3}), cold = image({4, 5, 6});
        hot.hits = high_hits;
        hot.live.state_a.resize(5 * 1024);
        cold.live.state_a.resize(2 * 1024);
        check(cache.put(std::move(hot)), "high hits: park hot");
        check(cache.put(std::move(cold)), "high hits: park cold");
        check(cache.make_room(0), "high hits: make room");
        check(cache.best(std::vector<int32_t>{1, 2, 3, 7}, {}, 0).tokens == 3, "high hits: hot survives");
        check(cache.best(std::vector<int32_t>{4, 5, 6, 7}, {}, 0).tokens == 0, "high hits: cold evicted");
    }
    {
        // The value policy picks among slot parks too: once max(keep, slots) is reached, the least valuable park
        // leaves instead of the oldest, so a dense conversation parked long ago outlives a sparse one parked since.
        const size_t one = 1u << 20;
        ConversationCache cache(40 * one, 2, true);
        auto made = [](std::initializer_list<int32_t> ids, size_t state_bytes) {
            SavedConversation s;
            s.live.ids = ids;
            s.live.state_a.resize(state_bytes, 7);
            s.adapter = 0;
            return s;
        };
        cache.put_slot(made({1, 2, 3, 4, 5, 6, 7, 8, 9, 10, 11, 12, 13, 14, 15, 16}, one), 1);
        cache.put_slot(made({17, 18, 19}, 10 * one), 1);
        check(cache.size() == 2, "slot value: both parked");
        cache.put_slot(made({20, 21}, one), 1);
        check(cache.evictions() == 1, "slot value: exactly one shed");
        check(cache.best(std::vector<int32_t>{17, 18, 19, 20}, {}, 0).tokens == 0, "slot value: the sparse slot left");
        std::vector<int32_t> dense{1, 2, 3, 4, 5, 6, 7, 8, 9, 10, 11, 12, 13, 14, 15, 16, 99};
        check(cache.best(dense, {}, 0).tokens == 16, "slot value: the dense old slot survived");
    }
    {   // a parked image's K/V is held against the OS paging it out, to the cap the serving layer set
        g_locked = g_unlocked = 0;
        const size_t kv = 64 << 10, both = 2 * kv;   // the image's two K/V buffers
        ConversationCache cache(1 << 20, 4);
        check(cache.put(kv_image({1, 2}, kv)) && cache.locked_bytes() == 0,
              "without a range lock nothing is page-locked");
        cache.set_lock(&kFakeLock, both);
        check(cache.put(kv_image({3, 4}, kv)), "park an image with K/V");
        check(cache.locked_bytes() == both && g_locked == both, "a parked image's K/V is page-locked");
        check(cache.put(kv_image({5, 6}, kv)), "park a second image");
        check(cache.locked_bytes() == both && g_locked == both,
              "the cap leaves a second image pageable instead of refusing to park it, and stops the asking");
        SavedConversation pageable = cache.take(2);      // the image parked after the cap was reached
        check(cache.locked_bytes() == both && g_unlocked == 0 && pageable.kv[0].k.size() == kv,
              "an image that was never locked is restored whole and without an unlock");
        SavedConversation unlocked = cache.take(0);      // the one parked before there was a lock at all
        check(cache.locked_bytes() == both && g_unlocked == 0 && unlocked.kv[0].v.size() == kv,
              "a pre-lock image leaves without an unlock too");
        SavedConversation locked = cache.take(0);        // what is left is the locked one
        check(cache.locked_bytes() == 0 && g_unlocked == both && locked.kv[0].k.size() == kv,
              "restoring the locked image hands its lock back and keeps its bytes");
        cache.set_lock(&kHalfLock, 1 << 20);
        check(cache.put(kv_image({7, 8}, kv)), "park with a lock that gives half");
        check(cache.locked_bytes() == both / 2, "a lock the OS gives only half of counts as that half");
        g_unlocked = 0;
        cache.clear();
        check(cache.locked_bytes() == 0 && g_unlocked == both / 2,
              "clearing the tier hands back every lock it held");
    }
    {   // what the cap and the OS leave unlocked counts itself instead of vanishing
        g_locked = g_unlocked = 0;
        const size_t kv = 64 << 10, both = 2 * kv;
        ConversationCache capped(1 << 20, 4);
        capped.set_lock(&kFakeLock, kv);                  // the cap holds one buffer's worth
        check(capped.put(kv_image({1, 2}, kv)), "park an image under a tight cap");
        check(capped.locked_bytes() == kv && capped.lock_skipped_bytes() == kv,
              "the cap's leftover counts as skipped, not lost");
        ConversationCache halved(1 << 20, 4);
        halved.set_lock(&kHalfLock, both);                // the OS takes half of each range
        check(halved.put(kv_image({3, 4}, kv)), "park an image the OS only half-locks");
        check(halved.locked_bytes() == kv && halved.lock_skipped_bytes() == kv,
              "a partial lock's remainder counts as skipped too");
    }
    {   // a park reports the lock IT got, not the tier's total moved by the eviction the same park made
        g_locked = g_unlocked = 0;
        const size_t kv = 64 << 10, both = 2 * kv;
        ConversationCache tight(both + both / 2 - 1, 4);   // room for one park, not for that park and a smaller one
        tight.set_lock(&kFakeLock, 1 << 20);               // the cap never bites: the older lock goes back by eviction
        check(tight.put_slot(kv_image({1, 2}, kv), 1).locked == both, "the first park locks all of its own K/V");
        const auto small = tight.put_slot(kv_image({3}, kv / 2), 1);   // it evicts the locked one on its way in
        check(small.locked == both / 2 && small.skipped == 0,
              "the park that handed back a bigger lock still reports only what it locked itself");
        check(tight.locked_bytes() == both / 2 && tight.lock_skipped_bytes() == 0,
              "the tier keeps the smaller image's lock after the eviction: its total moved the other way");
    }
    {   // the ceiling is read for every park: what the machine spares at one instant is not what it spares later
        g_locked = g_unlocked = 0;
        const size_t kv = 64 << 10, both = 2 * kv;
        size_t cap = both;                                  // what the machine will spare for the tier
        ConversationCache cache(1 << 20, 4);
        cache.set_lock(&kFakeLock, [&cap] { return cap; });
        check(cache.put(kv_image({1, 2}, kv)) && cache.locked_bytes() == both,
              "the first park locks to the ceiling as read then");
        cap = 0;                                            // the machine stops sparing anything
        check(cache.put(kv_image({3, 4}, kv)) && cache.locked_bytes() == both,
              "a park while nothing is to spare is parked pageable, not refused");
        cap = 2 * both;                                     // ... and gives it back
        check(cache.put(kv_image({5, 6}, kv)) && cache.locked_bytes() == 2 * both,
              "a raised ceiling locks the next park too, not the stale reading the first park saw");
        g_unlocked = 0;
        cache.clear();
        check(cache.locked_bytes() == 0 && g_unlocked == 2 * both,
              "clearing the tier hands back what both locked images hold");
    }
    {   // a refused lock (0 bytes locked) stops asking for the remaining chunks of that park
        static int zero_calls = 0;
        static const HostRangeLock kZeroLock = {
            [](const void*, size_t) -> size_t { ++zero_calls; return 0; },
            fake_unlock,
        };
        zero_calls = 0;
        ConversationCache cache(1 << 20, 4);
        cache.set_lock(&kZeroLock, 1 << 20);
        check(cache.put(kv_image({1, 2}, 64 << 10)) && cache.locked_bytes() == 0,
              "a refused lock still parks the image pageable");
        check(zero_calls == 1, "a refused lock stops asking after the first 0-byte refusal");
        check(cache.lock_skipped_bytes() == (128 << 10),
              "a refused lock still accounts for the remaining ranges skipped in that park");
        const auto lf = cache.put_slot(kv_image({3, 4}, 64 << 10), 1);
        check(lf.locked == 0 && lf.skipped == (128 << 10) && cache.lock_skipped_bytes() == (256 << 10),
              "put_slot reports every skipped byte after a 0-byte lock refusal");
    }
    {   // untiered prefault credits recyclable 16 MiB segments already held by the sole parked slot
        constexpr size_t seg = ConversationBuffer::segment_bytes;
        ConversationCache off(0, 4);
        check(off.recyclable_slot_segments() == 0 && off.untiered_prefault_target(3) == 3,
              "empty untiered cache prefaults the full segment count");
        SavedConversation parked = image({1, 2, 3});
        ConversationKv layer;
        layer.k.resize_for_overwrite(2 * seg + (64 << 10));   // 2 full segments + 1 tail segment
        layer.v.resize_for_overwrite(64 << 10);               // tail only
        parked.kv.push_back(std::move(layer));
        parked.recycle_segments = true;
        off.put_slot(std::move(parked), 1);
        check(off.recyclable_slot_segments() == 2,
              "recyclable_slot_segments counts only full 16 MiB segments in the sole untiered slot");
        check(off.untiered_prefault_target(1) == 0 && off.untiered_prefault_target(2) == 0,
              "no extra segments prefaulted when the parked slot already covers the replacement");
        check(off.untiered_prefault_target(3) == 1,
              "only the delta above the parked slot's recyclable segments is prefaulted");

        // Prefaulting only the delta (1 segment) + drop_untiered_park(3 * seg) yields all 3 segments in the pool.
        ConversationPrefault prefault(0);
        prefault.grow_to(off.untiered_prefault_target(3));
        while (prefault.fill_one([](size_t) { return true; })) {}
        prefault.close(&off.segment_pool());
        check(off.segment_pool().bytes() == seg, "pool holds only the 1 delta segment before replacement");
        check(off.drop_untiered_park(3 * seg), "drop_untiered_park releases the parked slot");
        check(off.segment_pool().bytes() == 3 * seg,
              "drop_untiered_park tops up the delta pool with the 2 recycled segments");
        check(off.recyclable_slot_segments() == 0 && off.untiered_prefault_target(3) == 3,
              "after dropping the parked slot, no recyclable slot segments remain");

        // Non-recyclable, tiered, or spilling caches report 0 recyclable slot segments.
        SavedConversation non_recyclable = image({4, 5});
        ConversationKv nr_layer;
        nr_layer.k.resize_for_overwrite(seg);
        non_recyclable.kv.push_back(std::move(nr_layer));
        non_recyclable.recycle_segments = false;
        off.put_slot(std::move(non_recyclable), 1);
        check(off.recyclable_slot_segments() == 0, "non-recyclable slot reports 0 recyclable segments");

        ConversationCache tiered(64 << 20, 4);
        SavedConversation tiered_slot = image({6, 7});
        ConversationKv t_layer;
        t_layer.k.resize_for_overwrite(seg);
        tiered_slot.kv.push_back(std::move(t_layer));
        tiered_slot.recycle_segments = true;
        tiered.put_slot(std::move(tiered_slot), 1);
        check(tiered.recyclable_slot_segments() == 0, "tiered cache reports 0 untiered recyclable segments");

        ConversationCache spilling(0, 4);
        spilling.set_spill(true);
        SavedConversation spill_slot = image({8, 9});
        ConversationKv s_layer;
        s_layer.k.resize_for_overwrite(seg);
        spill_slot.kv.push_back(std::move(s_layer));
        spill_slot.recycle_segments = true;
        spilling.put_slot(std::move(spill_slot), 1);
        check(spilling.recyclable_slot_segments() == 0, "spilling cache reports 0 untiered recyclable segments");
    }
}
}  // namespace conversation_cache_test
