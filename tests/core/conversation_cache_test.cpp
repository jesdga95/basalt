#include "basalt/core/conversation_cache.hpp"
#include "basalt/core/conversation_prefault.hpp"

#include <algorithm>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <vector>
#include <thread>
#include <atomic>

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
size_t g_locked = 0, g_unlocked = 0;
size_t fake_lock(const void*, size_t bytes) { g_locked += bytes; return bytes; }
void fake_unlock(const void*, size_t bytes) { g_unlocked += bytes; g_locked -= std::min(g_locked, bytes); }
size_t half_lock(const void*, size_t bytes) { const size_t got = bytes / 2; g_locked += got; return got; }
const HostRangeLock kFakeLock = {fake_lock, fake_unlock};
const HostRangeLock kHalfLock = {half_lock, fake_unlock};
/// An image whose K/V is `kv_bytes` per buffer, in two buffers: the bytes a restore copies back.
SavedConversation kv_image(std::initializer_list<int32_t> ids, size_t kv_bytes) {
    SavedConversation s = image(ids);
    ConversationKv layer;
    layer.k.resize(kv_bytes, 3);
    layer.v.resize(kv_bytes, 5);
    s.kv.push_back(std::move(layer));
    return s;
}
}

int run_conversation_cache_test() {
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
        cache.put_slot(recyclable(1), 1);
        cache.put_slot(recyclable(2), 1, segment);
        check(cache.segment_pool().bytes() == segment && cache.size() == 1,
              "ordinary replacement recycles the discarded image without occupying a cache slot");
        auto incoming = cache.take(0);
        check(incoming.kv[0].k.size() == segment, "take leaves incoming bytes intact until restore ends");
        cache.recycle_slot(std::move(incoming), segment);
        check(cache.segment_pool().bytes() == segment && incoming.kv[0].k.empty(),
              "consuming a restore replaces, rather than grows, the pool");
        cache.put_slot(recyclable(3), 1);
        const size_t evictions = cache.evictions();
        check(cache.drop_untiered_park(2 * segment) && cache.size() == 0 && cache.evictions() == evictions + 1 &&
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
        check(cache.peek_reuse(&s1) == nullptr, "another session cannot estimate with retained buffers");
        const auto* peek = cache.peek_reuse(&s0);
        check(peek != nullptr && peek->unchanged_tokens == 16 && peek->kv.size() == 1,
              "the owner can inspect retained buffers without consuming them");
        check(cache.peek_reuse(&s0) == peek, "repeated budget estimates preserve retained buffers");
        check(cache.take_reuse(&s0).unchanged_tokens == 16, "the owning session still gets its buffers");
        check(cache.peek_reuse(&s0) == nullptr, "a consumed reuse image is no longer available for estimates");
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
        check(cache.best(prompt, {{1, 123}, {4, 789}}, true).tokens == 4,
              "changing only the final image restores before it without accepting its old pad tokens");
        check(cache.best(prompt, {{1, 123}, {4, 456}}, true).tokens == 6,
              "editing the question with unchanged images still restores after the final image");
        check(cache.best(prompt, {{1, 456}, {4, 123}}, true).tokens == 0,
              "swapping equally sized images never reuses their previous positions");
        check(cache.best(prompt, {{1, 789}, {4, 456}}, true).tokens == 0,
              "changing an earlier image invalidates the media prefix");
        const auto m = cache.best(prompt, {{1, 123}, {4, 789}}, true);
        auto restored = cache.take(m.index);
        check(restored.checkpoints[0].state_a[0] == 11 && restored.checkpoints[1].state_a[0] == 22,
              "each media boundary retains its own running state for rollback");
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
        const auto mb = cache.best(b_prompt, {}, true);
        check(mb.tokens == 4 && !mb.live && cache.shares_start_only(mb), "B shares only A's system prompt");
        const auto ma = cache.best(a_next, {}, true);
        check(ma.tokens == 6 && !cache.shares_start_only(ma), "A's next turn continues A from its last turn boundary");
        const auto ml = cache.best(std::vector<int32_t>{1, 2, 3, 4, 10, 11, 12, 13, 14}, {}, true);
        check(ml.live && !cache.shares_start_only(ml), "a prompt past A's live tokens continues A");
        check(!cache.shares_start_only({}) && !cache.shares_start_only({9, 4, false}), "no match shares nothing");
        // B's request borrows the image for the root's state and gives it back: A restores as before
        SavedConversation lent = cache.take(mb.index);
        cache.put_slot(std::move(lent), 4);
        check(cache.size() == 1 && cache.slot_size() == 1 && cache.best(a_next, {}, true).tokens == 6,
              "A is still parked after B's request and resumes from its turn boundary");
        // an image with the root alone has nothing deeper to keep it for
        ConversationCache lone(1 << 20, 4);
        SavedConversation r = image({1, 2, 3, 4, 40});
        r.checkpoints = {cp(root)};
        lone.put_slot(std::move(r), 4);
        check(!lone.shares_start_only(lone.best(b_prompt, {}, true)), "a root-only image is taken as before");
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
        check(cache.covers_park(live, images, chain, true) == size_t{0}, "the index of an unchanged live state and chain");
        check(!cache.covers_park({1, 2, 3, 4}, images, chain, true), "a grown live state needs a capture");
        check(!cache.covers_park({1, 2, 9}, images, chain, true), "a shared root is not the live state");
        check(!cache.covers_park(live, {{1, 43}}, chain, true), "different image content needs a capture");
        check(!cache.covers_park(live, images, chain, false), "different steering needs a capture");
        ConversationCheckpoint earlier;
        earlier.ids = {1};
        check(!cache.covers_park(live, images, {root, earlier}, true), "a missing checkpoint still needs a capture");
        const auto match = cache.best(std::vector<int32_t>{1, 2, 3, 8}, images, true);
        check(match.tokens == 3 && match.live && cache.size() == 1 && cache.superseded() == 0,
              "the lookup leaves the original image available for restore");
        (void) cache.take(match.index);
        check(!cache.covers_park(live, images, chain, true), "an image already taken from RAM cannot cover a park");

        SavedConversation longer = image({1, 2, 3, 4, 5});
        longer.live.imgs = images;
        longer.checkpoints = chain;
        check(cache.put(std::move(longer)), "park a longer image without the live checkpoint");
        check(!cache.covers_park(live, images, chain, true), "a raw prefix of the longer image cannot restore its state");
        longer = cache.take(0);
        ConversationCheckpoint boundary;
        boundary.ids = live;
        boundary.imgs = images;
        longer.checkpoints.push_back(std::move(boundary));
        check(cache.put(std::move(longer)), "park a longer image with the live checkpoint");
        check(cache.covers_park(live, images, chain, true) == size_t{0}, "the longer image restores the exact live boundary");
        const auto shorter = cache.best(std::vector<int32_t>{1, 2, 3, 8}, images, true);
        check(shorter.tokens == 3 && !shorter.live, "a turn that branches at the live boundary finds the checkpoint");

        ConversationCache slots(1 << 20, 4);
        exact = image({1, 2, 3});
        exact.live.imgs = images;
        exact.checkpoints = chain;
        slots.put_slot(std::move(exact), 4);
        check(!slots.covers_park(live, images, chain, true), "an idle slot image cannot cover a budgeted park");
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
        const auto cover = skipped.covers_park(covering.live.ids, {}, covering.checkpoints, true);
        check(cover == size_t{0}, "coverage finds the older exact image");
        skipped.note_hit(*cover);
        const uint64_t before = conversation_monotonic_ns();
        uint64_t refresh_start = conversation_monotonic_ns();
        while (refresh_start == before) refresh_start = conversation_monotonic_ns();
        check(skipped.refresh_park(*cover, covering.live.ids, {}, covering.checkpoints, true) == 1,
              "a skipped capture drops other superseded copies");
        const uint64_t refresh_end = conversation_monotonic_ns();
        check(captured.put(SavedConversation(covering)), "recapturing the same conversation");
        for (auto* cache : {&skipped, &captured}) {
            check(cache->size() == 2 && cache->best(next_prompt, {}, true).index == 1,
                  "both paths leave the retained conversation at the back");
            check(cache->put(image({9, 9, 9})) && cache->make_room(0),
                  "make budgeted room after filling the last slot");
            check(cache->best(other_prompt, {}, true).tokens == 0 && cache->best(next_prompt, {}, true).tokens == 4,
                  "both paths evict the unrelated older park, not the covering one");
        }
        const auto fresh = skipped.take(skipped.best(next_prompt, {}, true).index);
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
        check(disabled.best(a,{},true).tokens == 0, "disabled cache has no matches");
    }
    {   // an idle slot's conversation: outside the byte budget, at most `keep` of them, the longest parked leaving
        ConversationCache off(0, 4);
        off.put_slot(image({1, 2, 3}), 2);
        check(off.size() == 1 && off.slot_size() == 1 && off.best(a, {}, true).tokens == 3,
              "a cache without a budget keeps an idle slot's conversation");
        off.put_slot(image({9, 8, 7}), 2);
        off.put_slot(image({5, 6, 7}), 2);
        check(off.slot_size() == 2 && off.best(a, {}, true).tokens == 0 && off.best(b, {}, true).tokens == 3,
              "past `keep` the longest parked one leaves");
        auto taken = off.take(off.best(b, {}, true).index);
        check(taken.from_slot && off.slot_size() == 1 && off.slot_bytes() == off.bytes(),
              "taking one gives its bytes back");
        check(!off.put(std::move(taken)) && off.size() == 1, "a cache without a budget still parks nothing else");
        check(off.clear() > 0 && off.slot_size() == 0 && off.slot_bytes() == 0 && off.size() == 0,
              "a clear drops the idle slots' conversations too");
    }
    {   // one slot, no budget: a side request displaces the conversation, the next turn takes it back, the side one waits
        ConversationCache off(0, 4);
        const std::vector<int32_t> next{1, 2, 3, 4, 5};
        off.put_slot(image({1, 2, 3}), 1);   // the side request {9, 8} arrives: the conversation leaves the session
        const auto m = off.best(next, {}, true);
        check(m.tokens == 3 && m.live, "the next turn finds the displaced conversation");
        auto back = off.take(m.index);
        off.put_slot(image({9, 8}), 1);   // the side request's own state leaves as the conversation comes back
        check(back.live.ids == std::vector<int32_t>({1, 2, 3}) && off.slot_size() == 1 &&
              off.best(std::vector<int32_t>{9, 8, 7}, {}, true).tokens == 2, "one image at a time, the newest kept");
        off.put_slot(std::move(back), 1);
        check(off.slot_size() == 1 && off.best(next, {}, true).tokens == 3 &&
              off.best(std::vector<int32_t>{9, 8, 7}, {}, true).tokens == 0, "a second park replaces the first");
        const size_t evictions = off.evictions();
        check(off.drop_untiered_park() && off.size() == 0 && off.slot_size() == 0 && off.bytes() == 0 &&
              off.slot_bytes() == 0 && off.evictions() == evictions + 1, "release the previous park before a new capture");
        check(!off.drop_untiered_park() && off.evictions() == evictions + 1, "no previous park to drop twice");
    }
    {   // beside a budget: the idle slots' conversations neither count against it nor leave for it
        const size_t one = image({1, 2, 3}).bytes();
        ConversationCache cache(one, 1);
        cache.put_slot(image({9, 8, 7}), 4);
        check(cache.put(image({1, 2, 3})), "a budgeted park fits beside an idle slot's conversation");
        check(cache.put(image({5, 6})) && cache.size() == 2 && cache.slot_size() == 1 &&
                  cache.best(b, {}, true).tokens == 3 && cache.best(a, {}, true).tokens == 0,
              "the budget's evictions leave the idle slot's conversation");
        cache.set_spill(true);
        cache.put_slot(image({4, 4, 4}), 1);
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
        cache.put_slot(std::move(older), 4);
        cache.put_slot(std::move(turn), 4);
        check(cache.superseded() == 1 && cache.slot_size() == 2, "a later turn of the same conversation supersedes its copy");
    }
    {   // serial multi-session workflow (e.g. max-running=1, keep=1) with a configured cache budget keeps up to slots_
        // distinct parked conversations within budget_ instead of capping at keep=1
        const size_t one = image({1, 2, 3}).bytes();
        ConversationCache cache(one * 3, 4);
        cache.put_slot(image({1, 2, 3}), 1);
        cache.put_slot(image({4, 5, 6}), 1);
        cache.put_slot(image({7, 8, 9}), 1);
        check(cache.slot_size() == 3, "put_slot(keep=1) with budget keeps 3 distinct conversations within budget");
        cache.put_slot(image({10, 11, 12}), 1);
        check(cache.slot_size() == 3 && cache.best(std::vector<int32_t>{1, 2, 3, 99}, {}, true).tokens == 0 &&
                  cache.best(std::vector<int32_t>{4, 5, 6, 99}, {}, true).tokens == 3,
              "put_slot(keep=1) evicts oldest when slot_bytes exceeds budget");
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
                  cache.best(std::vector<int64_t>{5, 6, 7}, {}, true).tokens == 2, "and stays parked");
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
        cache.put_slot(padded({10, 11}), 4);            // an idle slot's park
        const size_t slot_pinned = cache.slot_size();
        size_t calls = 0;
        const size_t shed = cache.evict_until_fits([&] { ++calls; return calls >= 3; });
        check(shed == 2, "RAM-shed: two oldest parks shed before the caller passes");
        check(cache.evictions() == 2, "RAM-shed: the sheds count as evictions");
        check(cache.slot_size() == slot_pinned, "RAM-shed: an idle slot's park stays while a budgeted one can go");
        check(cache.size() == 2, "RAM-shed: newest park and the slot survive");
    }
    {
        // --conversation-cache-total-mib: every parked image counts, the idle slots' too.  They leave in the eviction
        // policy's order, whichever kind they are, and the arriving image stays, also when it alone is over the cap.
        const size_t one = 1u << 20;
        auto sized = [&](std::initializer_list<int32_t> ids, size_t mib) {
            SavedConversation s;
            s.live.ids = ids;
            s.live.state_a.resize(one * mib, 3);
            s.cvec = true;
            return s;
        };
        {
            ConversationCache cache(one * 8, 4);                 // no cap: one image per batch slot stays
            for (int32_t i = 0; i < 4; ++i) cache.put_slot(sized({i * 3 + 1, i * 3 + 2}, 1), 4);
            check(cache.size() == 4 && cache.evictions() == 0, "total cap off: four slot images stay");
        }
        ConversationCache cache(one * 8, 4);
        cache.total_cap(one * 2 + one / 2);
        cache.put_slot(sized({1, 2}, 1), 4);
        cache.put_slot(sized({4, 5}, 1), 4);
        check(cache.size() == 2 && cache.evictions() == 0, "total cap: two images fit under it");
        cache.put_slot(sized({7, 8}, 1), 4);
        check(cache.size() == 2 && cache.slot_size() == 2 && cache.evictions() == 1,
              "total cap: the oldest slot image leaves for the third");
        check(cache.best(std::vector<int64_t>{1, 2, 3}, {}, true).tokens == 0, "total cap: the one that left was the oldest");
        check(cache.best(std::vector<int64_t>{7, 8, 9}, {}, true).tokens == 2, "total cap: the arriving image is kept");
        cache.put_slot(sized({10, 11}, 4), 4);
        check(cache.size() == 1 && cache.bytes() > cache.total_cap(),
              "total cap: an arriving image over the cap stays alone");
        check(cache.put(sized({13, 14}, 1)), "total cap: a budgeted park is admitted");
        check(cache.size() == 1 && cache.slot_size() == 0, "total cap: the older slot image leaves for a budgeted park");
        cache.put_slot(sized({16, 17}, 1), 4);
        cache.put_slot(sized({19, 20}, 1), 4);
        check(cache.size() == 2 && cache.slot_size() == 2, "total cap: the oldest of either kind leaves, here the budgeted one");
        check(cache.total_sheds() == 5 && cache.evictions() == 5, "total cap: what left for it is counted");
        {
            // an image held through an exchange counts toward the cap, as it does toward the budget
            ConversationCache held(one * 8, 4);
            held.total_cap(one * 2 + one / 2);
            held.put_slot(sized({1, 2}, 1), 4);
            check(held.put(sized({4, 5}, 1), one) && held.size() == 1 && held.total_sheds() == 1,
                  "total cap: a held image counts, so the older park leaves");
        }
        {
            // the value policy's order holds across both kinds: the sparse image leaves, though it is the newer one
            ConversationCache value(one * 8, 4, true);
            value.total_cap(one * 3 + one / 2);
            check(value.put(sized({1, 2, 3, 4, 5, 6, 7, 8, 9, 10, 11, 12}, 1)), "total cap, value: a dense budgeted park");
            value.put_slot(sized({21, 22}, 2), 4);
            value.put_slot(sized({31, 32, 33, 34, 35, 36}, 1), 4);
            check(value.size() == 2 && value.total_sheds() == 1, "total cap, value: one leaves for the third");
            check(value.best(std::vector<int64_t>{21, 22, 23}, {}, true).tokens == 0,
                  "total cap, value: the least prefill saved per MiB left");
            check(value.best(std::vector<int64_t>{1, 2, 3, 4, 5, 6, 7, 8, 9, 10, 11, 12, 13}, {}, true).tokens == 12,
                  "total cap, value: the older, denser park stays");
        }
    }
    {
        // A tier that holds only idle slots' parks (every park of a shared KV pool is one): the caller's RAM check
        // passes once the longest-parked one is gone, so it goes and the newer one stays.  Budgeted parks go first.
        const size_t one = 1u << 20;
        auto padded = [](std::initializer_list<int32_t> ids) {
            SavedConversation s;
            s.live.ids = ids;
            s.live.state_a.resize(one, 3);
            s.cvec = true;
            return s;
        };
        ConversationCache cache(one * 8, 4);
        cache.put_slot(padded({1, 2, 3}), 64);          // a finished conversation whose client never comes back
        cache.put_slot(padded({4, 5, 6}), 64);
        size_t calls = 0;
        size_t shed = cache.evict_until_fits([&] { return ++calls >= 2; });
        check(shed == 1, "slot-shed: the longest-parked slot conversation leaves for a park RAM is short for");
        check(cache.slot_size() == 1 && cache.best(std::vector<int32_t>{4, 5, 6, 7}, {}, true).tokens == 3,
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
            s.cvec = true;
            return s;
        };
        check(cache.put(made({1, 2, 3}, 30 * one)), "value: park the sparse one");
        check(cache.put(made({4, 5, 6, 7, 8, 9, 10, 11, 12, 13, 14, 15, 16}, one)), "value: park the dense one");
        check(cache.make_room(15 * one), "value: room made");
        check(cache.evictions() == 1 && cache.size() == 1, "value: exactly one park left");
        check(cache.best(std::vector<int32_t>{4, 5, 6, 7, 8, 9, 10, 11, 12, 13, 14, 15, 16, 99}, {}, true).tokens == 13,
              "value: the dense park survived");
        check(cache.best(std::vector<int32_t>{1, 2, 3}, {}, true).tokens == 0, "value: the sparse park left");
    }
    {
        // Two parks of equal density: the score tie keeps the deque's front, so the older one leaves.
        const size_t one = 1u << 20;
        ConversationCache cache(40 * one, 8, true);
        auto made = [](std::initializer_list<int32_t> ids, size_t state_bytes) {
            SavedConversation s;
            s.live.ids = ids;
            s.live.state_a.resize(state_bytes, 7);
            s.cvec = true;
            return s;
        };
        check(cache.put(made({1, 2, 3}, 10 * one)), "tie: park the older");
        check(cache.put(made({4, 5, 6}, 10 * one)), "tie: park the newer");
        check(cache.make_room(29 * one), "tie: room made");   // one park's worth of room: only the tie-break evicts
        check(cache.size() == 1 && cache.best(std::vector<int32_t>{4, 5, 6, 7}, {}, true).tokens == 3,
              "tie: the older one left");
    }
    {
        // Hits lift an entry above a denser but never-reused one: 100 tokens in ~20 MiB taken twice outweighs
        // 3 tokens in ~5 MiB never taken. An out-of-range note_hit is ignored.
        const size_t one = 1u << 20;
        ConversationCache cache(60 * one, 8, true);
        SavedConversation a; a.live.ids.assign(100, 1); a.live.state_a.resize(20 * one, 7); a.cvec = true;
        SavedConversation b; b.live.ids = std::vector<int32_t>{4, 5, 6}; b.live.state_a.resize(5 * one, 7); b.cvec = true;
        check(cache.put(std::move(a)), "hits: park the repeated one");
        check(cache.put(std::move(b)), "hits: park the dense one");
        cache.note_hit(0);
        cache.note_hit(0);
        cache.note_hit(99);
        check(cache.make_room(38 * one), "hits: room made");
        check(cache.evictions() == 1 && cache.size() == 1, "hits: exactly one park left");
        std::vector<int32_t> repeated(101, 1); repeated[100] = 2;
        check(cache.best(repeated, {}, true).tokens == 100, "hits: the repeated park survived");
        check(cache.best(std::vector<int32_t>{4, 5, 6, 7}, {}, true).tokens == 0, "hits: the dense one left");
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
            s.cvec = true;
            return s;
        };
        cache.put_slot(made({1, 2, 3, 4, 5, 6, 7, 8, 9, 10, 11, 12, 13, 14, 15, 16}, one), 1);
        cache.put_slot(made({17, 18, 19}, 10 * one), 1);
        check(cache.size() == 2, "slot value: both parked");
        cache.put_slot(made({20, 21}, one), 1);
        check(cache.evictions() == 1, "slot value: exactly one shed");
        check(cache.best(std::vector<int32_t>{17, 18, 19, 20}, {}, true).tokens == 0, "slot value: the sparse slot left");
        std::vector<int32_t> dense{1, 2, 3, 4, 5, 6, 7, 8, 9, 10, 11, 12, 13, 14, 15, 16, 99};
        check(cache.best(dense, {}, true).tokens == 16, "slot value: the dense old slot survived");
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
    std::printf("conversation_cache_test: %d checks passed\n", checks);
    return 0;
}

