#include "conversation_cache_fixture.hpp"

using namespace conversation_cache_test;

int run_conversation_cache_test() {
    {
        constexpr size_t block = ConversationBuffer::segment_bytes, tail = 8192;
        std::vector<size_t> plan;
        ConversationBuffer::append_prefault_sizes(plan, 0);
        check(plan.empty(), "empty capture needs no segments");
        ConversationBuffer::append_prefault_sizes(plan, block + tail);
        check(plan == std::vector<size_t>{block, tail}, "one cell range plans a full segment and an exact tail");
        ConversationBuffer::append_prefault_sizes(plan, 2 * block);
        check(plan == std::vector<size_t>{block, tail, block, block}, "distinct ranges keep their own segment boundaries");

        ConversationPrefault partial(std::vector<size_t>{block, tail});
        check(partial.fill_one([](size_t) { return true; }), "worker completes one segment");
        ConversationSegmentPool pool;
        partial.close(&pool);
        ConversationBuffer cells;
        cells.resize_for_overwrite(block + tail, &pool);
        check(pool.bytes() == 0 && cells.size() == block + tail, "capture takes the ready block and allocates the missing tail");
        cells.visit(0, cells.size(), [](uint8_t* p, size_t n, size_t at) {
            std::memset(p, at ? 2 : 1, n);
            return true;
        });
        uint8_t pair[2]{};
        check(cells.read(pair, block - 1, 2) && pair[0] == 1 && pair[1] == 2, "partial prefault keeps the cell range contiguous");
    }
    {
        constexpr size_t tail = 8192, cap = 4 * tail;
        ConversationCache cache(cap, 4);
        auto reservation = cache.prefault_counter();
        ConversationPrefault old(std::vector<size_t>{tail, tail, tail, tail}, reservation);
        while (old.fill_one([](size_t) { return true; })) {}
        old.close(&cache.segment_pool());
        check(cache.prefault_bytes() == cap, "old ready tails fill the shared cap before a larger plan");
        auto missing = cache.segment_pool().retain_for({cap});
        check(missing == std::vector<size_t>{cap} && cache.prefault_bytes() == 0,
              "growth releases unmatched small tails before calculating the replacement budget");
        ConversationPrefault grown(missing, reservation);
        check(cache.prefault_bytes() == cap && grown.fill_one([](size_t) { return true; }),
              "a cap-full old reserve cannot starve the larger replacement allocation");
        grown.close(&cache.segment_pool());
        check(cache.segment_pool().reusable_bytes({cap}) == cap && cache.prefault_bytes() == cap,
              "replacement publishes full ready credit within the shared cap");
    }
    {
        constexpr size_t tail = 8192;
        ConversationCache cache(2 * tail, 4);
        auto reservation = cache.prefault_counter();
        auto cancelled = std::make_shared<ConversationPrefault>(std::vector<size_t>{tail}, reservation);
        cancelled->close();
        ConversationPrefault ready(std::vector<size_t>{tail}, reservation);
        check(ready.fill_one([](size_t) { return true; }), "room test prepares a ready allocation");
        ready.close(&cache.segment_pool());
        const size_t credit = cache.segment_pool().reusable_bytes({tail});
        check(!cache.make_room(2 * tail), "incoming capture without ready credit counts all warm reservations");
        check(!cache.make_room(2 * tail, 0, credit),
              "ready credit cannot hide a cancelled producer's outstanding reservation");
        cancelled.reset();
        check(cache.prefault_bytes() == tail && cache.make_room(2 * tail, 0, credit),
              "releasing the cancelled producer admits a capture with its actual reusable ready credit");
        cache.segment_pool().clear(false);
        check(cache.prefault_bytes() == 0, "room test clears ready accounting after capture preparation");
    }
    {
        constexpr size_t tail = 256 * 1024, slack = 65536;
        ConversationCache cache(8 * tail, 4);
        auto reservation = cache.prefault_counter();
        ConversationPrefault first(std::vector<size_t>{tail + slack, 16384}, reservation);
        while (first.fill_one([](size_t) { return true; })) {}
        first.close(&cache.segment_pool());
        auto missing = cache.segment_pool().retain_for({tail + 4096, 16384, 131072});
        check(missing == std::vector<size_t>{131072} && cache.segment_pool().bytes() == tail + slack + 16384,
              "growth retains the compatible ready tail and plans only the missing allocation");
        ConversationPrefault second(missing, reservation);
        check(second.fill_one([](size_t) { return true; }), "growth prepares the missing tail");
        second.close(&cache.segment_pool());
        check(cache.segment_pool().bytes() == tail + slack + 16384 + 131072 &&
              cache.segment_pool().reusable_bytes({tail + 4096, 16384, 131072}) == tail + 4096 + 16384 + 131072,
              "supplemental close keeps both carried and newly completed allocations");
        for (int park = 0; park < 3; ++park) {
            ConversationBuffer a, b, c;
            a.resize_for_overwrite(tail + 4096, &cache.segment_pool());
            b.resize_for_overwrite(16384, &cache.segment_pool());
            c.resize_for_overwrite(131072, &cache.segment_pool());
            check(cache.segment_pool().bytes() == 0, "repeated park consumes its complete ready reserve");
            auto refill = cache.segment_pool().retain_for({tail + 4096, 16384, 131072});
            ConversationPrefault next(refill, reservation);
            while (next.fill_one([](size_t) { return true; })) {}
            next.close(&cache.segment_pool());
            check(cache.segment_pool().reusable_bytes(refill) == tail + 4096 + 16384 + 131072,
                  "the same-size next park replenishes ready credit after consumption");
        }
        cache.segment_pool().clear(false);
        check(cache.prefault_bytes() == 0, "repeated ready transfers and replenishments release all reservations");
    }
    {
        // Force cancellation while the worker is in admission, before it can touch
        // memory. The old shared job must remain charged through a replacement.
        constexpr size_t tail = 8192, cap = 4 * tail;
        ConversationCache cache(cap, 4);
        auto reservation = cache.prefault_counter();
        auto old = std::make_shared<ConversationPrefault>(std::vector<size_t>{tail, tail}, reservation);
        std::atomic<bool> entered{false}, resume{false}, published{true};
        std::thread producer([job = old, &entered, &resume, &published] {
            published.store(job->fill_one([&](size_t) {
                entered.store(true);
                entered.notify_one();
                resume.wait(false);
                return true;
            }));
        });
        entered.wait(false);
        old->close(&cache.segment_pool());
        old.reset();
        check(cache.prefault_bytes() == 2 * tail, "cancelled worker retains its entire outstanding reservation");
        {
            ConversationPrefault replacement(std::vector<size_t>{cap - cache.prefault_bytes()}, reservation);
            check(cache.prefault_bytes() == cap && replacement.fill_one([](size_t) { return true; }),
                  "concurrent replacement uses only the cap left by the cancelled worker");
            replacement.close(&cache.segment_pool());
            check(cache.prefault_bytes() == cap, "replacement ready transfer preserves the shared cap");
        }
        resume.store(true);
        resume.notify_one();
        producer.join();
        check(!published.load() && cache.prefault_bytes() == 2 * tail,
              "cancelled worker cannot publish into the replacement and releases its own reservation");
        cache.segment_pool().clear(false);
        check(cache.prefault_bytes() == 0, "concurrent cancellation leaves no outstanding RAM accounting");
    }
    {
        constexpr size_t tail = 8192;
        ConversationCache cache(4 * tail, 4);
        auto reservation = cache.prefault_counter();
        {
            ConversationPrefault ahead(std::vector<size_t>{tail, tail}, reservation);
            check(cache.prefault_room() == 2 * tail && cache.prefault_bytes() == 2 * tail,
                  "an immutable plan reserves its ready and in-flight capacity before allocation");
            check(ahead.fill_one([](size_t) { return true; }), "reserved plan publishes one small buffer");
            check(ahead.close(&cache.segment_pool()) == tail && cache.prefault_bytes() == 2 * tail,
                  "close transfers ready ownership to the pool without losing the outstanding reservation");
            cache.segment_pool().clear(false);
            check(cache.prefault_bytes() == tail,
                  "clearing the pool preserves a cancelled producer's outstanding reservation");
            {
                ConversationPrefault replacement(std::vector<size_t>{3 * tail}, reservation);
                check(cache.prefault_bytes() == 4 * tail && cache.prefault_room() == 0,
                      "a larger replacement can reserve the remaining budget before the old producer exits");
                check(replacement.fill_one([](size_t) { return true; }),
                      "the replacement starts while a cancelled producer still owns its reservation");
            }
            check(cache.prefault_bytes() == tail,
                  "a replacement releases only its own reservation");
        }
        check(cache.prefault_bytes() == 0 && cache.prefault_room() == 4 * tail,
              "destroying the cancelled producer releases its independent reservation token");
    }
    {
        constexpr size_t tail = 256 * 1024, slack = 65536;
        ConversationPrefault ahead(std::vector<size_t>{tail + slack, 8192});
        size_t charged = 0;
        const auto admit = [&](size_t n) { charged += n; return true; };
        check(ahead.fill_one(admit) && ahead.fill_one(admit) && !ahead.fill_one(admit),
              "variable prefault fills the immutable plan once");
        check(charged == tail + slack + 8192 && ahead.filled_bytes() == charged,
              "variable prefault admits and reports actual capacities");
        ConversationSegmentPool pool;
        check(ahead.close(&pool) == charged && pool.bytes() == charged,
              "prefault transfers small completed buffers under the byte limit");
        check(pool.reusable_bytes({tail + 4096, 4096}) == tail + 8192,
              "warm credit follows actual size matching after a page extension");
        ConversationBuffer extended;
        extended.resize_for_overwrite(tail + 4096, &pool);
        check(pool.bytes() == 8192 && extended.bytes() >= tail + slack,
              "a slightly larger capture borrows a warmed tail with charged slack");
        ConversationBuffer small;
        small.resize_for_overwrite(4096, &pool);
        check(pool.bytes() == 0, "a smaller snapshot field borrows a bounded larger capacity");
        check(ahead.close(&pool) == 0, "closed variable plans cannot republish their buffers");

        ConversationPrefault pressured(std::vector<size_t>{tail});
        check(!pressured.fill_one([](size_t) { return false; }) && pressured.close(&pool) == 0,
              "a refused variable allocation leaves no reusable or resident bytes");
        ConversationCache cache(2 * tail, 4);
        check(cache.prefault_room() == 2 * tail, "warm reserve starts within the RAM tier budget");
        SavedConversation saved = image({1, 2});
        const size_t bytes = saved.bytes();
        check(cache.put(std::move(saved)) && cache.prefault_room() == 2 * tail - bytes,
              "parked images reduce the room offered to an immutable warm plan");
    }
    {
        constexpr size_t segment = ConversationBuffer::segment_bytes;
        ConversationSegmentPool pool;
        ConversationBuffer recycled;
        recycled.resize_for_overwrite(segment);
        pool.recycle(recycled, segment);

        ConversationPrefault ahead(1);
        ahead.grow_to(3);
        size_t headroom = segment;
        const auto admit = [&](size_t need) {
            if (need > headroom) return false;
            headroom -= need;
            return true;
        };
        check(ahead.fill_one(admit) && !ahead.fill_one(admit), "prefault stops at RAM headroom");
        headroom = 2 * segment;
        check(ahead.fill_one(admit) && ahead.full() && !ahead.fill_one(admit),
              "prefault counts recycled segments and stops at the target");
        check(ahead.close(&pool) == 2 * segment && pool.bytes() == 3 * segment,
              "closing transfers only finished segments to the park");
        check(!ahead.fill_one(admit) && ahead.close(&pool) == 0, "a closed job cannot refill");

        ConversationPrefault pressured(0);
        pressured.grow_to(1);
        check(pressured.fill_one(admit) && pressured.close() == segment, "shedding drops published segments");
        check(pressured.close(&pool) == 0 && !pressured.fill_one(admit), "shed segments cannot reach a later park");

        ConversationPrefault cancelled(0);
        cancelled.grow_to(1);
        check(!cancelled.fill_one([&](size_t) { cancelled.close(); return true; }) && cancelled.close(&pool) == 0,
              "cancellation after admission prevents publication");
    }
    {
        constexpr size_t segment = ConversationBuffer::segment_bytes;
        ConversationSegmentPool pool;
        ConversationBuffer old;
        old.resize_for_overwrite(2 * segment + 17);
        const uint8_t* address = nullptr;
        old.visit(0, 1, [&](uint8_t* p, size_t, size_t) { *p = 11; address = p; return true; });
        pool.recycle(old, segment + 17);
        check(old.empty() && pool.bytes() == segment, "pool returns only one full segment within the byte limit");

        ConversationBuffer tail;
        tail.resize_for_overwrite(17, &pool);
        check(pool.bytes() == segment, "a fresh tail does not borrow a full segment");
        ConversationBuffer fresh;
        const size_t admitted = fresh.allocation_peak(segment + 17);
        fresh.resize_for_overwrite(segment + 17, &pool);
        fresh.visit(0, 1, [&](uint8_t* p, size_t, size_t) {
            check(p == address, "take transfers the same allocation");
            *p = 29;
            return true;
        });
        check(pool.bytes() == 0 && fresh.bytes() <= admitted, "take drains the pool without inflating the capture");
        uint8_t first = 0;
        check(fresh.read(&first, 0, 1) && first == 29, "fresh writes replace old image bytes");

        pool.recycle(fresh, 2 * segment);
        check(pool.bytes() == segment, "return keeps the full chunk but not the tail");
        old.resize_for_overwrite(2 * segment);
        pool.recycle(old, 3 * segment);
        pool.trim(1);
        check(pool.bytes() == segment, "trim leaves only the segments the next capture can use");
        pool.clear();
        check(pool.bytes() == 0, "shedding empties the pool");
    }
    {
        constexpr size_t segment = ConversationBuffer::segment_bytes;
        auto recyclable = [&](int32_t id) {
            auto parked = image({id});
            parked.recycle_segments = true;
            parked.kv.emplace_back().k.resize_for_overwrite(segment);
            return parked;
        };
        ConversationCache cache(0, 1);
        auto first = recyclable(1);
        first.kv[0].v.resize(17, 1);   // a tail that cannot be recycled
        const size_t first_bytes = first.bytes();
        cache.put_slot(std::move(first), 1);
        cache.put_slot(recyclable(2), 1, segment);
        check(cache.segment_pool().bytes() == segment && cache.size() == 1,
              "ordinary replacement recycles the discarded image without occupying a cache slot");
        check(cache.take_freed() == first_bytes - segment,
              "the un-recycled tail and metadata count as freed, the full recycled segment does not");
        auto incoming = cache.take(0);
        check(incoming.kv[0].k.size() == segment, "take leaves incoming bytes intact until restore ends");
        cache.recycle_slot(std::move(incoming), segment);
        check(cache.segment_pool().bytes() == segment && incoming.kv[0].k.empty(),
              "consuming a restore replaces, rather than grows, the pool");
        cache.put_slot(recyclable(3), 1);
        const size_t evictions = cache.evictions();
        const size_t dropped = cache.dropped();
        check(cache.drop_untiered_park(2 * segment) && cache.size() == 0 && cache.evictions() == evictions + 1 &&
              cache.dropped() == dropped + 1 &&
              cache.segment_pool().bytes() == 2 * segment, "the old park supplements the existing pool for its replacement");
        ConversationBuffer replacement;
        replacement.resize_for_overwrite(2 * segment, &cache.segment_pool());
        check(cache.segment_pool().bytes() == 0, "the next capture uses both warm segments");
        cache.segment_pool().recycle(replacement, segment);
        cache.put_slot(recyclable(3), 1);
        cache.evict_until_fits([&] { return cache.size() == 0; });
        check(cache.segment_pool().bytes() == 0, "pressure eviction does not restock the pool");
        auto superseded = recyclable(4);
        superseded.checkpoints.push_back(superseded.live);
        cache.put_slot(std::move(superseded), 1);
        cache.put_slot(recyclable(4), 1, segment);
        check(cache.segment_pool().bytes() == segment && cache.superseded() == 1,
              "supersession also recycles the discarded image");
        cache.clear();
        check(cache.segment_pool().bytes() == 0, "cache clear releases pooled segments");
    }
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
    {   // where the system gives huge pages on request, a segment of a huge page or more starts on a huge page boundary
        ConversationBuffer big;
        big.resize(ConversationBuffer::segment_bytes + (3u << 20), 5);
        size_t seen = 0;
        big.visit(0, big.size(), [&](uint8_t* p, size_t n, size_t) {
            check(n < (2u << 20) || !basalt::platform::hugepages_on_request() || reinterpret_cast<uintptr_t>(p) % (2u << 20) == 0,
                  "a large segment starts on a huge page boundary");
            ++seen;
            return true;
        });
        check(seen == 2, "the payload is two segments");
        auto copy = big;
        check(copy == big, "a copy of huge page aligned segments holds the same bytes");
        ConversationBuffer small;
        small.resize(4096, 3);
        std::vector<uint8_t> got(4096);
        check(small.read(got.data(), 0, got.size()) && std::all_of(got.begin(), got.end(), [](uint8_t v) { return v == 3; }),
              "a segment under a huge page holds its bytes");
    }
    {   // A loaded media-sized exact tail grows without duplicating its capacity.
        ConversationBuffer bytes;
        const size_t first = 8 * 1024 * 1024 + 17;
        bytes.resize(first, 7);
        const uint8_t* original = nullptr;
        bytes.visit(0, 1, [&](const uint8_t* p, size_t, size_t) { original = p; return true; });
        for (const size_t n : {first + 4096, first + 8192, first + 300000}) {
            const size_t peak = bytes.allocation_peak(n, true);
            bytes.resize_for_overwrite(n, nullptr, true);
            check(bytes.bytes() <= peak, "compact retained growth fits its allocation estimate");
            check(bytes.bytes() <= n + 256 * 1024 + 1024,
                  "compact retained growth bounds spare capacity for a media-sized tail");
            bytes.visit(0, 1, [&](const uint8_t* p, size_t, size_t) {
                check(p == original && *p == 7, "compact growth preserves the retained prefix in place"); return true;
            });
        }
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
        check(cache.best(std::vector<int64_t>{1, 2, 3, 4}, {}, 0).tokens == 0, "a cleared conversation no longer matches");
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
        check(cache.peek_reuse(&s1) == nullptr, "another session cannot estimate with retained buffers");
        const auto* peek = cache.peek_reuse(&s0);
        check(peek != nullptr && peek->unchanged_tokens == 16 && peek->kv.size() == 1,
              "the owner can inspect retained buffers without consuming them");
        check(cache.peek_reuse(&s0) == peek, "repeated budget estimates preserve retained buffers");
        check(cache.take_reuse(&s0).unchanged_tokens == 16, "the owning session still gets its buffers");
        check(cache.peek_reuse(&s0) == nullptr, "a consumed reuse image is no longer available for estimates");
        cache.retain(one_layer(), 16, {}, &s1);
        cache.limit_reuse(0, &s1);
        check(cache.take_reuse(&s1).kv.empty(), "a session overwritten from a slot keeps no retained buffers");
        // multi-slot coexistence: distinct owners retain, clamp, and take independently
        cache.retain(one_layer(), 16, {}, &s0);
        cache.retain(one_layer(), 24, {}, &s1);
        const size_t one_ret = cache.retained_bytes() / 2;
        check(cache.peek_reuse(&s0) != nullptr && cache.peek_reuse(&s0)->unchanged_tokens == 16 &&
              cache.peek_reuse(&s1) != nullptr && cache.peek_reuse(&s1)->unchanged_tokens == 24,
              "two sessions retain independent K/V buffers without evicting each other");
        int s2 = 0;
        check(cache.take_reuse(&s2).kv.empty() && cache.retained_bytes() == 2 * one_ret,
              "take_reuse for another owner leaves existing sessions' retained buffers intact");
        (void) cache.take_freed();
        cache.limit_reuse(0, &s1);
        check(cache.take_freed() == one_ret && cache.peek_reuse(&s1) == nullptr &&
              cache.peek_reuse(&s0) != nullptr && cache.peek_reuse(&s0)->unchanged_tokens == 16,
              "limiting one owner drops only its retained buffers and reports its freed bytes");
        check(cache.take_reuse(&s0).unchanged_tokens == 16 && cache.retained_bytes() == 0,
              "the surviving owner still takes its retained buffers");
        // retain-on-retain LRU eviction and fail-closed oversized retain
        auto sized_layer = [](size_t n) { ConversationKv l; l.k.resize(n); std::vector<ConversationKv> v; v.push_back(std::move(l)); return v; };
        const size_t parked = image({1, 2, 3}).bytes();
        const size_t rsz = ConversationKvReuse{sized_layer(256), 16, 16, {}}.bytes();
        ConversationCache tight(parked + rsz + rsz / 2, 4);
        check(tight.put(image({1, 2, 3})), "park before tight multi-slot retain");
        tight.retain(sized_layer(256), 16, {}, &s0);
        check(tight.peek_reuse(&s0) != nullptr && tight.size() == 1, "first slot fits alongside park");
        tight.retain(sized_layer(256), 24, {}, &s1);
        check(tight.peek_reuse(&s0) == nullptr && tight.peek_reuse(&s1) != nullptr && tight.size() == 1 &&
              tight.evictions() == 0,
              "second slot evicts oldest retained buffer instead of parked conversation");
        tight.retain(sized_layer(1024), 32, {}, &s2);
        check(tight.peek_reuse(&s2) == nullptr && tight.peek_reuse(&s1) != nullptr,
              "oversized retain fails closed without dropping another session's retained buffers");
        // partial make_room drops oldest retained first, keeping newer retained intact
        ConversationCache two_ret(parked + 2 * rsz, 4);
        check(two_ret.put(image({1, 2, 3})), "park before two-retained make_room");
        two_ret.retain(sized_layer(256), 16, {}, &s0);
        two_ret.retain(sized_layer(256), 24, {}, &s1);
        check(two_ret.make_room(rsz) && two_ret.peek_reuse(&s0) == nullptr &&
              two_ret.peek_reuse(&s1) != nullptr && two_ret.size() == 1 && two_ret.evictions() == 0,
              "make_room drops only as many oldest retained sets as needed");
        two_ret.drop_retained();
        check(two_ret.retained_bytes() == 0 && two_ret.take_freed() > 0, "drop_retained frees every remaining set");
    }
    const std::vector<int64_t> a = {1, 2, 3, 4}, b = {9, 8, 7, 6};
    {
        ConversationCache cache(1024, 2);
        check(cache.put(image({1, 2, 3})), "park A");
        check(cache.put(image({9, 8, 7})), "park B");
        auto match = cache.best(a, {}, 0);
        check(match.tokens == 3 && match.live, "A/B/A: recover A");
        auto restored = cache.take(match.index);
        check(restored.live.ids == std::vector<int32_t>({1, 2, 3}), "taking selected A preserves identity");
        check(cache.size() == 1 && cache.best(b, {}, 0).tokens == 3, "B remains parked");
        check(cache.bytes() == image({9,8,7}).bytes(), "byte accounting after take");
        check(cache.put(std::move(restored)), "park returned A as newest");
        check(cache.put(image({5, 6})), "evict oldest by slot limit");
        check(cache.best(b, {}, 0).tokens == 0 && cache.best(a, {}, 0).tokens == 3, "B evicted before A");
        check(cache.evictions() == 1, "eviction counter");
        check(cache.dropped() == 1, "with no tier below, the evicted park is a loss");
    }
    {
        auto s = image({1, 2, 3});
        ConversationCheckpoint cp;
        cp.ids = {1, 2};
        s.checkpoints.push_back(cp);
        ConversationCache cache(4096, 4);
        cache.put(std::move(s));
        auto match = cache.best(std::vector<int64_t>{1, 2, 9, 4}, {}, 0);
        check(match.tokens == 2 && !match.live, "edited suffix falls back to parked checkpoint");
        check(cache.best(a, {}, 0).tokens == 3, "live prefix beats shorter checkpoint");
        check(cache.best(a, {}, 1).tokens == 0, "another adapter's prompt does not match");
        check(cache.best(std::vector<int64_t>{1, 2}, {}, 0).tokens == 0, "equal-length checkpoint cannot consume last token");
        check(cache.best(std::vector<int64_t>{1}, {}, 0).tokens == 0, "short prompt cannot match");
        check(cache.best(std::vector<int64_t>{}, {}, 0).tokens == 0, "empty prompt cannot match");
        cache.put(image({1, 2, 3}));
        check(cache.best(a, {}, 0).index == 1, "ties prefer most recently parked");
    }
    {
        auto s = image({1, 2, 3});
        s.live.imgs = {{1, 123}};
        ConversationCache cache(1024, 3);
        cache.put(std::move(s));
        check(cache.best(a, {{1,123}}, 0).tokens == 3, "same image can resume");
        check(cache.best(a, {{1,124}}, 0).tokens == 0, "different image pixels invalidate same pad tokens");
        check(cache.best(a, {}, 0).tokens == 0, "missing image invalidates prefix");
        check(cache.best(a, {{1,123},{2,45}}, 0).tokens == 0, "additional image in cached prefix invalidates");
        check(cache.best(a, {{1,123},{3,45}}, 0).tokens == 3, "image after cached prefix does not invalidate");
    }
    {
        // Two equally sized image spans have identical pad ids, but distinct position/content keys.
        auto s = image({1, 2, 2, 3, 2, 2, 4, 5});
        s.live.imgs = {{1, 123}, {4, 456}};
        ConversationCheckpoint before, after;
        before.ids = {1, 2, 2, 3};
        before.imgs = {{1, 123}};
        before.state_a.resize(64, 11);
        after.ids = {1, 2, 2, 3, 2, 2};
        after.imgs = s.live.imgs;
        after.state_a.resize(64, 22);
        s.checkpoints = {before, after};
        ConversationCache cache(4096, 4);
        check(cache.put(std::move(s)), "park a multi-image conversation with both media boundaries");
        const std::vector<int32_t> prompt = {1, 2, 2, 3, 2, 2, 8, 9};
        check(cache.best(prompt, {{1, 123}, {4, 789}}, 0).tokens == 4,
              "changing only the final image restores before it without accepting its old pad tokens");
        check(cache.best(prompt, {{1, 123}, {4, 456}}, 0).tokens == 6,
              "editing the question with unchanged images still restores after the final image");
        check(cache.best(prompt, {{1, 456}, {4, 123}}, 0).tokens == 0,
              "swapping equally sized images never reuses their previous positions");
        check(cache.best(prompt, {{1, 789}, {4, 456}}, 0).tokens == 0,
              "changing an earlier image invalidates the media prefix");
        const auto m = cache.best(prompt, {{1, 123}, {4, 789}}, 0);
        auto restored = cache.take(m.index);
        check(restored.checkpoints[0].state_a[0] == 11 && restored.checkpoints[1].state_a[0] == 22,
              "each media boundary retains its own running state for rollback");
    }
    {
        const size_t one = image({1,2,3}).bytes();
        ConversationCache cache(one*2, 8);
        cache.put(image({1,2,3})); cache.put(image({9,8,7}));
        check(cache.bytes() == one*2, "budget holds two exact-sized images");
        auto held = cache.take(cache.best(a, {}, 0).index);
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
        // The park's admission verdict is whether the RAM tier could hold the image at all: a momentary
        // shortage and a never-can-fit read the same to the park route, eviction being the tier's job.
        const size_t one = image({1,2,3}).bytes();
        ConversationCache off(0, 4);
        check(!off.holds(one), "a tier of no budget holds nothing");
        ConversationCache half(one, 4);
        check(half.holds(one), "an image of the whole budget fits the tier");
        check(!half.holds(one+1), "an image over the budget cannot be held");
        check(!half.holds(one, one/2), "an in-flight image takes the tier's room");
        check(!half.holds(0, one*2), "held over the budget admits nothing");
        ConversationCache full(one*2, 4);
        check(full.put(image({1,2,3})), "half the tier filled");
        check(full.holds(one), "room one eviction away is still room");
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
        const auto m = cache.best(with(with(root, {10, 11, 12}), {13, 14, 15}), {}, 0);
        check(m.tokens == 9 && m.live, "MAIN still restores in full");
        const auto s = cache.best(with(history, {40}), {}, 0);
        check(s.tokens == (int64_t) history.size() - 2, "SUB resumes from its last turn boundary");
    }
    {
        // what is NOT superseded: another conversation sharing only the root, an entry without checkpoints, the
        // another adapter, a branch whose deepest checkpoint the new chain does not hold
        auto cp = [](std::vector<int32_t> ids) { ConversationCheckpoint c; c.ids = std::move(ids); return c; };
        ConversationCache cache(1 << 20, 8);
        SavedConversation other = image({1, 2, 3, 4, 50, 51, 52});
        other.checkpoints = {cp({1, 2, 3, 4}), cp({1, 2, 3, 4, 50, 51})};
        cache.put(std::move(other));
        cache.put(image({1, 2, 3, 4, 7, 7}));                    // no checkpoints
        SavedConversation adapted = image({1, 2, 3, 4, 60, 61}, 1);
        adapted.checkpoints = {cp({1, 2, 3, 4, 60})};
        cache.put(std::move(adapted));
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
        // two conversations that share a system prompt and then differ: a request of one reaches the other's parked
        // image only through the root checkpoint, and that image stays parked for its own next turn
        auto cp = [](std::vector<int32_t> ids) { ConversationCheckpoint c; c.ids = std::move(ids); return c; };
        const std::vector<int32_t> root = {1, 2, 3, 4};
        ConversationCache cache(1 << 20, 4);
        SavedConversation a = image({1, 2, 3, 4, 10, 11, 12, 13});
        a.checkpoints = {cp(root), cp({1, 2, 3, 4, 10, 11})};       // the root, then A's last turn boundary
        cache.put_slot(std::move(a), 4);
        const std::vector<int32_t> b_prompt = {1, 2, 3, 4, 20, 21, 22};
        const std::vector<int32_t> a_next = {1, 2, 3, 4, 10, 11, 30, 31};
        const auto mb = cache.best(b_prompt, {}, 0);
        check(mb.tokens == 4 && !mb.live && cache.shares_start_only(mb), "B shares only A's system prompt");
        const auto ma = cache.best(a_next, {}, 0);
        check(ma.tokens == 6 && !cache.shares_start_only(ma), "A's next turn continues A from its last turn boundary");
        const auto ml = cache.best(std::vector<int32_t>{1, 2, 3, 4, 10, 11, 12, 13, 14}, {}, 0);
        check(ml.live && !cache.shares_start_only(ml), "a prompt past A's live tokens continues A");
        check(!cache.shares_start_only({}) && !cache.shares_start_only({9, 4, false}), "no match shares nothing");
        // B's request borrows the image for the root's state and gives it back: A restores as before
        SavedConversation lent = cache.take(mb.index);
        cache.put_slot(std::move(lent), 4);
        check(cache.size() == 1 && cache.slot_size() == 1 && cache.best(a_next, {}, 0).tokens == 6,
              "A is still parked after B's request and resumes from its turn boundary");
        // an image with the root alone has nothing deeper to keep it for
        ConversationCache lone(1 << 20, 4);
        SavedConversation r = image({1, 2, 3, 4, 40});
        r.checkpoints = {cp(root)};
        lone.put_slot(std::move(r), 4);
        check(!lone.shares_start_only(lone.best(b_prompt, {}, 0)), "a root-only image is taken as before");
    }
    {
        const std::vector<int32_t> live = {1, 2, 3};
        const std::vector<ConversationImageKey> images = {{1, 42}};
        ConversationCheckpoint root;
        root.source = ConversationCheckpoint::kRoot;
        root.ids = {1, 2};
        root.imgs = images;
        const std::vector<ConversationCheckpoint> chain = {root};
        check(!conversation_keeps_latest_turn(chain, (int64_t) root.ids.size()),
              "a root-only resume must still park the outgoing conversation");
        ConversationCheckpoint turn;
        turn.ids = live;
        check(!conversation_keeps_latest_turn({root, turn}, (int64_t) root.ids.size()),
              "sharing the root does not keep the latest turn");
        check(conversation_keeps_latest_turn({root, turn}, (int64_t) turn.ids.size()),
              "continuing the latest turn skips a park");
        check(!conversation_keeps_latest_turn({}, 0), "without a kept turn the outgoing conversation can be displaced");
        ConversationCache cache(1 << 20, 4);
        SavedConversation exact = image({1, 2, 3});
        exact.live.imgs = images;
        exact.checkpoints = chain;
        check(cache.put(std::move(exact)), "park an image with a root checkpoint");
        check(cache.covers_park(live, images, chain, 0) == size_t{0}, "the index of an unchanged live state and chain");
        check(!cache.covers_park({1, 2, 3, 4}, images, chain, 0), "a grown live state needs a capture");
        check(!cache.covers_park({1, 2, 9}, images, chain, 0), "a shared root is not the live state");
        check(!cache.covers_park(live, {{1, 43}}, chain, 0), "different image content needs a capture");
        check(!cache.covers_park(live, images, chain, 1), "another adapter needs a capture");
        ConversationCheckpoint earlier;
        earlier.ids = {1};
        check(!cache.covers_park(live, images, {root, earlier}, 0), "a missing checkpoint still needs a capture");
        const auto match = cache.best(std::vector<int32_t>{1, 2, 3, 8}, images, 0);
        check(match.tokens == 3 && match.live && cache.size() == 1 && cache.superseded() == 0,
              "the lookup leaves the original image available for restore");
        (void) cache.take(match.index);
        check(!cache.covers_park(live, images, chain, 0), "an image already taken from RAM cannot cover a park");

        SavedConversation longer = image({1, 2, 3, 4, 5});
        longer.live.imgs = images;
        longer.checkpoints = chain;
        check(cache.put(std::move(longer)), "park a longer image without the live checkpoint");
        check(!cache.covers_park(live, images, chain, 0), "a raw prefix of the longer image cannot restore its state");
        longer = cache.take(0);
        ConversationCheckpoint boundary;
        boundary.ids = live;
        boundary.imgs = images;
        longer.checkpoints.push_back(std::move(boundary));
        check(cache.put(std::move(longer)), "park a longer image with the live checkpoint");
        check(cache.covers_park(live, images, chain, 0) == size_t{0}, "the longer image restores the exact live boundary");
        const auto shorter = cache.best(std::vector<int32_t>{1, 2, 3, 8}, images, 0);
        check(shorter.tokens == 3 && !shorter.live, "a turn that branches at the live boundary finds the checkpoint");

        ConversationCache slots(1 << 20, 4);
        exact = image({1, 2, 3});
        exact.live.imgs = images;
        exact.checkpoints = chain;
        slots.put_slot(std::move(exact), 4);
        check(!slots.covers_park(live, images, chain, 0), "an idle slot image cannot cover a budgeted park");
    }
    {
        ConversationCheckpoint older_turn, latest_turn;
        older_turn.ids = {1, 2};
        latest_turn.ids = {1, 2, 3};
        SavedConversation covering = image({1, 2, 3, 4});
        covering.checkpoints = {older_turn, latest_turn};
        SavedConversation superseded = image({1, 2, 8});
        superseded.checkpoints = {older_turn};
        const std::vector<int32_t> other_prompt = {5, 6, 7, 8};
        const std::vector<int32_t> next_prompt = {1, 2, 3, 4, 9};
        ConversationCache skipped(1 << 20, 3), captured(1 << 20, 3);
        for (auto* cache : {&skipped, &captured}) {
            check(cache->put(SavedConversation(covering)), "park the covering image first");
            check(cache->put(image({5, 6, 7})), "park an unrelated image next");
            check(cache->put(SavedConversation(superseded)), "park a shorter copy that does not cover the live state");
        }
        const auto cover = skipped.covers_park(covering.live.ids, {}, covering.checkpoints, 0);
        check(cover == size_t{0}, "coverage finds the older exact image");
        skipped.note_hit(*cover);
        const uint64_t before = conversation_monotonic_ns();
        uint64_t refresh_start = conversation_monotonic_ns();
        while (refresh_start == before) refresh_start = conversation_monotonic_ns();
        check(skipped.refresh_park(*cover, covering.live.ids, {}, covering.checkpoints, 0) == 1,
              "a skipped capture drops other superseded copies");
        const uint64_t refresh_end = conversation_monotonic_ns();
        check(captured.put(SavedConversation(covering)), "recapturing the same conversation");
        for (auto* cache : {&skipped, &captured}) {
            check(cache->size() == 2 && cache->best(next_prompt, {}, 0).index == 1,
                  "both paths leave the retained conversation at the back");
            check(cache->put(image({9, 9, 9})) && cache->make_room(0),
                  "make budgeted room after filling the last slot");
            check(cache->best(other_prompt, {}, 0).tokens == 0 && cache->best(next_prompt, {}, 0).tokens == 4,
                  "both paths evict the unrelated older park, not the covering one");
        }
        const auto fresh = skipped.take(skipped.best(next_prompt, {}, 0).index);
        check(fresh.parked_at >= refresh_start && fresh.parked_at <= refresh_end &&
              fresh.last_hit == fresh.parked_at && fresh.hits == 1, "a skipped capture refreshes both stamps and keeps hits");
    }
    {
        ConversationCheckpoint root, shared, side, main;
        root.source = ConversationCheckpoint::kRoot;
        root.ids = {1, 2};
        shared.ids = {1, 2, 3, 4};
        shared.imgs = {{2, 42}};
        side.ids = {1, 2, 3, 4, 9};
        main.ids = {1, 2, 3, 4, 8};
        side.imgs = main.imgs = shared.imgs;
        const std::vector<ConversationCheckpoint> outgoing{root, shared, side}, incoming{root, shared, main};
        const std::vector<int32_t> returning{1, 2, 3, 4, 8, 7};
        check(untiered_shares_turn(outgoing, incoming, returning, shared.imgs, 5),
              "an exact shared turn before the restored boundary skips the side branch's park");
        check(!untiered_shares_turn({root, side}, incoming, returning, shared.imgs, 5),
              "sharing only the root still parks the displaced conversation");
        check(!untiered_shares_turn(outgoing, incoming, returning, shared.imgs, 2),
              "a restore cutting back to the root does not keep the shared turn");
        check(!untiered_shares_turn(outgoing, incoming, {1, 2, 3, 5, 8, 7}, shared.imgs, 5),
              "equal-length tokens on a different path do not skip parking");
        check(!untiered_shares_turn(outgoing, incoming, returning, {{2, 43}}, 5),
              "different pictures do not skip parking");
    }
    {
        ConversationCache disabled(0,4), no_slots(1024,0);
        check(!disabled.enabled() && !no_slots.enabled(), "both disable switches");
        check(!disabled.put(image({1,2,3})) && !no_slots.put(image({1,2,3})), "disabled cache stores nothing");
        check(disabled.best(a,{}, 0).tokens == 0, "disabled cache has no matches");
    }
    conversation_cache_slot_cases(a, b);
    std::printf("conversation_cache_test: %d checks passed\n", checks);
    return 0;
}

