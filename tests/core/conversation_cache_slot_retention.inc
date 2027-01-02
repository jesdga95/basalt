static void slot_retention_cases(const std::vector<int64_t>& a, const std::vector<int64_t>& b) {
    for (const bool by_value : {false, true}) {   // an image is away and comes back: what was parked since stays, for it and for another park
        const size_t one = kv_image({1, 2, 3}, 4096).bytes();
        ConversationCache lent(4 * one, 8, by_value);
        lent.put_slot(kv_image({1, 2, 3}, 4096), 8);
        lent.put_slot(kv_image({9, 8, 7}, 4096), 8);
        lent.note_hit(lent.best(b, {}, 0).index);   // worth more than what is parked next
        const uint64_t since = after_the_parks();
        auto away = lent.take(lent.best(a, {}, 0).index);
        check(lent.put(kv_image({19, 1, 1}, 4096)), "a budgeted park before the room is held");
        lent.reserve_return(since, away.bytes(), true);
        check(lent.evictable_bytes() == one && lent.prefault_room() == one, "only the older park can leave, and one place is free");
        lent.put_slot(kv_image({20, 1, 1}, 4096), 8);
        check(lent.size() == 3 && lent.best(b, {}, 0).tokens == 3, "a park beside the image fits a free place");
        lent.put_slot(kv_image({21, 1, 1}, 4096), 8);
        check(lent.size() == 3 && lent.best(b, {}, 0).tokens == 0, "the next one takes the older park's place, not a newer one's");
        check(!lent.can_fit_slot(1) && lent.evictable_bytes() == 0, "a further one has no place");
        lent.end_return();
        check(lent.put_back(std::move(away), 8) && lent.size() == 4 && lent.bytes() == 4 * one, "the image returns and evicts nothing");
        check(lent.can_fit_slot(1), "the reservation ended");
    }
    {   // a budgeted park that finds no other room ends the protection: the budget holds, and by count no slot's park leaves for it
        const size_t one = kv_image({1, 2, 3}, 4096).bytes();
        ConversationCache full(3 * one, 8);
        full.reserve_return(after_the_parks(), one, true);
        full.put_slot(kv_image({20, 1, 1}, 4096), 8);
        full.put_slot(kv_image({21, 1, 1}, 4096), 8);
        check(full.size() == 2 && full.put(kv_image({9, 8, 7}, 10240)) && full.bytes() <= 3 * one, "the budget holds");
        ConversationCache counted(1 << 20, 1);
        for (int32_t i = 0; i < 5; ++i) counted.put_slot(image({30 + i, 1, 1}), 8);
        counted.reserve_return(after_the_parks(), one, true);
        check(counted.put(image({1, 2, 3})) && counted.put(image({9, 8, 7})), "two budgeted parks, with one kept");
        check(counted.slot_size() == 5 && counted.size() == 6 && counted.best(b, {}, 0).tokens == 3, "the newer one took its place");
    }
    for (const bool place : {true, false}) {   // the same by count: a slot's image has its place held, another needs none
        ConversationCache lent(1 << 20, 2);
        lent.put_slot(image({1, 2, 3}), 2);
        lent.put_slot(image({9, 8, 7}), 2);
        const uint64_t since = after_the_parks();
        auto away = lent.take(lent.best(a, {}, 0).index);
        away.from_slot = place;
        lent.reserve_return(since, away.bytes(), place);
        lent.put_slot(image({20, 1, 1}), 2);
        lent.end_return();
        check(lent.best(b, {}, 0).tokens == (place ? 0 : 3), "the older park leaves only for a slot's image");
        check(lent.put_back(std::move(away), 2) && lent.best(a, {}, 0).tokens == 3 && lent.size() == (place ? 2 : 3), "the image returns");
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
        with.limit_reuse(0, &other);      // another owner does not disturb marker's retained buffers
        check(with.take_freed() == 0 && with.retained_bytes() == retained, "another owner keeps marker's retained set");
        with.limit_reuse(0, &marker);     // marker's own reset drops its retained buffers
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
    {   // an image lent to a session: its park takes the K/V over, as far as the session has not rewritten it
        const std::vector<int32_t> next{1, 2, 3, 4, 5};
        const int s0 = 0, s1 = 0;
        auto parked = [] {
            auto saved = kv_image({1, 2, 3, 4}, 4096);
            saved.checkpoints.push_back(saved.live);
            return saved;
        };
        const std::vector<ConversationCheckpoint> chain = parked().checkpoints;
        const size_t whole = parked().bytes();
        auto borrow = [&](ConversationCache& cache, const void* owner) {
            auto loan = cache.take(cache.best(std::vector<int32_t>{1, 2, 3, 4, 5}, {}, 0).index);
            cache.lend(loan, owner);
            check(cache.put_back(std::move(loan), 2), "the lent image goes back to the cache");
        };
        ConversationCache cache(1 << 20, 4);
        check(cache.put(parked()), "park a conversation");
        borrow(cache, &s0);
        borrow(cache, &s1);
        check(cache.best(next, {}, 0).live && cache.retained_bytes() == 0, "a lent image still serves other requests");
        // A third session has its own retained image while the first two borrow the same park.
        const int other_owner = 0;
        cache.retain(std::move(parked().kv), 4, {}, &other_owner);
        const size_t other_bytes = cache.retained_bytes();
        cache.limit_reuse(3, &s0);
        cache.limit_reuse(4, &s0);
        cache.take_freed();
        check(cache.reclaim_loan(&s0, next, {}, chain, 0), "the superseding park takes the lent image over");
        const auto* kept = cache.peek_reuse(&s0);
        check(kept && kept->captured_tokens == 4 && kept->unchanged_tokens == 3 && cache.size() == 0 &&
                  cache.superseded() == 1, "its K/V is retained up to the session's first rewrite");
        const auto* other_kept = cache.peek_reuse(&other_owner);
        check(other_kept && other_kept->unchanged_tokens == 4, "reclaiming a loan leaves another owner's prefix intact");
        check(cache.bytes() == cache.retained_bytes() && cache.take_freed() + cache.retained_bytes() == whole + other_bytes,
              "every byte of the image is either retained or freed, and counted once");
        uint8_t cell = 0;
        check(kept->kv[0].k.read(&cell, 0, 1) && cell == 3, "the retained cells are the image's");
        check(!cache.reclaim_loan(&s0, next, {}, chain, 0), "a loan is taken over once");
        check(!cache.reclaim_loan(&s1, next, {}, chain, 0), "the other session finds the image gone and captures its own");

        for (int mode = 0; mode < 7; ++mode) {
            ConversationCache other(1 << 20, 4);
            check(other.put(parked()), "park a conversation");
            borrow(other, &s0);
            if (mode == 0) other.limit_reuse(0, &s0);           // the session's cells were overwritten
            if (mode == 1) other.limit_reuse(0, &s1);           // another session's were
            if (mode == 2) { other.clear(); check(other.put(parked()), "the same conversation, captured again"); }
            if (mode == 5) borrow(other, &s1);                  // another session went on from the image too
            if (mode == 6) other.limit_reuse(3, &s0);           // the session left the image before its end
            const bool taken = other.reclaim_loan(mode == 3 ? &s1 : &s0, next, {},
                                                  mode >= 4 ? std::vector<ConversationCheckpoint>{} : chain, 0);
            check(taken == (mode == 1), "only the borrower superseding a parked image may take its cells");
            check(taken || (other.size() == 1 && other.retained_bytes() == 0), "otherwise the image stays parked");
        }
    }
}
