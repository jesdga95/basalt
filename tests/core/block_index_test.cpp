// tests/core/block_index_test.cpp - the RAM block index behind --kv-block-index-mib (CPU only, no device).
//
// Keys differentiate on the tokens, on the adapter and on the pictures below the extent, and not on the ones
// above it; an entry is born and dies with the record that registered it; two records over one prefix share one entry
// and one state by refcount; the epoch refuses a state that was dropped and re-created, while a conversation growing
// invalidates nothing earlier; the byte budget evicts the least recently used record (or the oldest key of the only
// record left) and the count cap bounds the records, with the least recently used going first; the age rule drops an
// idle one; a shared entry follows a record that is left; and best()'s cost does not grow with the number of records.
#include "basalt/core/block_index.hpp"
#include "basalt/core/conversation_hash.hpp"

#include <cstdio>
#include <memory>
#include <string>
#include <vector>

namespace {

int fails = 0;
void check(bool ok, const char* what) {
    if (!ok) {
        std::printf("FAIL %s\n", what);
        ++fails;
    }
}

// A stride in cells, as --prompt-cache-every sets it (its own default is 0, the index off).
constexpr int64_t kStride = 16384;

std::shared_ptr<basalt::core::CheckpointBytes> make_state(size_t n) {
    return std::make_shared<basalt::core::CheckpointBytes>(n, uint8_t(0));
}

std::vector<int32_t> prompt_of(size_t n) {
    std::vector<int32_t> ids(n);
    for (size_t i = 0; i < n; ++i) ids[i] = int32_t(i * 37 - 11);
    return ids;
}

}  // namespace

int main() {
    using namespace basalt::core;
    using basalt::core::conversation_store_format::key_of;
    std::string err;

    {   // open: the off path, and any positive stride opens
        BlockIndex idx;
        check(!idx.open(0, kStride, 4, err), "a zero budget leaves the index closed");
        check(!idx.enabled(), "and it is not enabled");
        check(!idx.open(1024, kStride, 0, err), "prompt cache off leaves it closed too");
        check(!idx.open(1024, 0, 4, err), "a zero stride leaves it closed");
        check(!idx.open(1024, -kStride, 4, err), "a negative stride leaves it closed");
        check(idx.open(1024, kStride / 8, 4, err) && idx.stride() == kStride / 8,
              "a stride that is not a multiple of the store's block opens too");
        check(idx.open(1024, kStride, 4, err), "a budget, a stride and a prompt cache open it");
        check(idx.enabled() && idx.stride() == kStride && idx.budget() == 1024ULL << 20, "and it reports them");
    }

    {   // keys differentiate on the tokens, on the adapter, and on the pictures below the extent only
        const std::vector<int32_t> a = prompt_of(20000);
        std::vector<int32_t> b = a;
        b[19999] += 1;
        check(key_of(a.data(), 16384, {}, 0) == key_of(b.data(), 16384, {}, 0),
              "a token past the extent does not change its key");
        b[100] += 1;
        check(key_of(a.data(), 16384, {}, 0) != key_of(b.data(), 16384, {}, 0),
              "a token inside the extent changes the key");
        check(key_of(a.data(), 16384, {}, 0) != key_of(a.data(), 16384, {}, 77),
              "the adapter changes the key");
        const std::vector<ConversationImageKey> below{{100, 7}};
        const std::vector<ConversationImageKey> above{{19000, 7}};
        check(key_of(a.data(), 16384, below, 0) != key_of(a.data(), 16384, {}, 0),
              "a picture below the extent changes its key");
        check(key_of(a.data(), 16384, above, 0) == key_of(a.data(), 16384, {}, 0),
              "a picture at or above it does not");
        // The vector form carries no extent: it names the whole conversation.
        check(key_of(a, {}, 0) == key_of(a.data(), a.size(), {}, 0), "the vector and pointer forms agree");
    }

    {   // born and die together, and the refcount across two records
        BlockIndex idx;
        check(idx.open(64, kStride, 4, err), "open");
        const std::vector<int32_t> ids = prompt_of(40000);
        const std::vector<ConversationImageKey> no_imgs;
        const uint64_t k0 = key_of(ids.data(), 16384, no_imgs, 0);
        const uint64_t k1 = key_of(ids.data(), 32768, no_imgs, 0);
        const uint32_t ra = idx.record_for(0, 0);
        const uint32_t rb = idx.record_for(1, 0);
        check(ra != 0 && rb != 0 && ra != rb, "one record per slot");
        check(idx.record_for(0, 0) == ra && idx.record_for(1, 0) == rb, "and the same slot gives the same record");
        check(idx.record_for(0, 77) != ra, "another adapter is another record");
        check(idx.put(ra, k0, 16384, 0, 0, make_state(1000)) == ra, "the first boundary registers");
        check(idx.put(ra, k1, 32768, 0, 0, make_state(1000)) == ra, "and the second");
        check(idx.entries() == 2 && idx.bytes() == 2000, "both entries are held and counted");
        // a second conversation over the same prefix shares the entry
        check(idx.put(rb, k0, 16384, 1, 0, make_state(1000)) == rb, "the second record registers the same key");
        check(idx.entries() == 2 && idx.bytes() == 2000, "one entry and one state for two records");
        check(idx.best(ids.data(), 20000, no_imgs, 0).slot == 1, "the entry names the slot that registered it last");
        idx.drop(rb);
        check(idx.entries() == 2 && idx.bytes() == 2000, "one of two owners leaving keeps the entry");
        check(idx.best(ids.data(), 20000, no_imgs, 0).slot == 0, "and re-seats it on the record that is left");
        idx.drop(ra);
        check(idx.entries() == 0 && idx.bytes() == 0, "the last owner takes the entries with it");
        // record_for(0, 77) made a third record above, with no keys of its own
        check(idx.records() == 1, "and that record stands on its own");
    }

    {   // re-registering a key the record holds duplicates nothing; a join needs no state; an empty state is refused
        BlockIndex idx;
        check(idx.open(64, kStride, 4, err), "open");
        const std::vector<int32_t> ids = prompt_of(20000);
        const std::vector<ConversationImageKey> no_imgs;
        const uint64_t k0 = key_of(ids.data(), 16384, no_imgs, 0);
        const uint32_t ra = idx.record_for(0, 0), rb = idx.record_for(1, 0);
        check(idx.put(ra, k0, 16384, 0, 0, std::make_shared<CheckpointBytes>()) == 0,
              "an empty state is refused");
        check(idx.put(ra, k0, 16384, 0, 0, nullptr) == 0, "a join of a key nobody holds is refused");
        check(idx.put(ra, k0, 16384, 0, 0, make_state(1000)) == ra, "a state registers");
        check(idx.put(rb, k0, 16384, 1, 0, nullptr) == rb, "and a second record joins it without a state");
        check(idx.entries() == 1 && idx.bytes() == 1000 && idx.records() == 2, "one entry, two records");
        check(idx.put(ra, k0, 16384, 0, 0, make_state(1000)) == ra, "re-registering by its own record only touches it");
        idx.drop(rb);
        check(idx.entries() == 1 && idx.bytes() == 1000, "the joiner leaving keeps the entry");
        idx.drop(ra);
        check(idx.entries() == 0 && idx.bytes() == 0, "and the owner leaving takes it");
        check(idx.drop_slot(0) == false && idx.records() == 0, "dropping an empty slot drops nothing");
    }

    {   // the epoch: a drop and a re-create is refused, and a grown conversation invalidates nothing earlier
        BlockIndex idx;
        check(idx.open(64, kStride, 4, err), "open");
        const std::vector<int32_t> ids = prompt_of(60000);
        const std::vector<ConversationImageKey> no_imgs;
        const uint64_t k0 = key_of(ids.data(), 16384, no_imgs, 0);
        const uint64_t k1 = key_of(ids.data(), 32768, no_imgs, 0);
        const uint32_t r = idx.record_for(0, 0);
        check(idx.put(r, k0, 16384, 0, 0, make_state(1000)) == r, "the first boundary");
        // read the epoch back through a match, which is what the mount carries
        const BlockMatch m0 = idx.best(ids.data(), 20000, no_imgs, 0);
        check(m0.tokens == 16384 && m0.key == k0 && m0.epoch != 0, "a match carries the key and the epoch");
        check(idx.holds(k0, m0.epoch), "the entry holds that epoch");
        idx.drop(r);
        check(!idx.holds(k0, m0.epoch), "a dropped entry is not held");
        check(idx.put(r, k0, 16384, 0, 0, make_state(1000)) == 0, "the record is gone with its entries");
        const uint32_t r2 = idx.record_for(0, 0);
        check(idx.put(r2, k0, 16384, 0, 0, make_state(1000)) == r2, "a new record registers the same key again");
        const BlockMatch m1 = idx.best(ids.data(), 20000, no_imgs, 0);
        check(m1.epoch != m0.epoch && idx.holds(k0, m1.epoch) && !idx.holds(k0, m0.epoch),
              "a dropped and re-created entry has a new epoch, and only the new one is held");
        // a conversation growing to the next boundary leaves the earlier one's epoch alone
        check(idx.put(r2, k1, 32768, 0, 0, make_state(1000)) == r2, "the conversation grows");
        const BlockMatch again = idx.best(ids.data(), 20000, no_imgs, 0);
        check(again.epoch == m1.epoch && idx.holds(k0, m1.epoch), "growing invalidates nothing earlier");
    }

    {   // the byte budget evicts the least recently used record, or the only record's oldest key
        // The budget is in MiB, so the states have to be MiB-sized to meet it: a 1 MiB budget holds one of them.
        BlockIndex idx;
        check(idx.open(1, kStride, 4, err), "a one-MiB budget");
        const std::vector<int32_t> ids = prompt_of(60000);
        const std::vector<ConversationImageKey> no_imgs;
        const uint32_t r = idx.record_for(0, 0);
        const uint64_t k0 = key_of(ids.data(), 16384, no_imgs, 0), k1 = key_of(ids.data(), 32768, no_imgs, 0);
        check(idx.put(r, k0, 16384, 0, 0, make_state(1 << 20)) == r, "one fits exactly");
        check(idx.put(r, k1, 32768, 0, 0, make_state(1 << 20)) == r, "a second evicts the oldest key of the one record");
        check(idx.entries() == 1 && idx.bytes() == (uint64_t) (1 << 20) && idx.stats().dropped == 1,
              "the budget stays met and the eviction is counted");
        check(idx.best(ids.data(), 40000, no_imgs, 0).tokens == 32768 && !idx.holds_key(k0),
              "the deeper boundary is the one kept");
        check(idx.put(r, k0, 16384, 0, 0, make_state(2 << 20)) == 0,
              "a state larger than the whole budget is refused");
        check(idx.stats().refused == 1 && idx.bytes() == (uint64_t) (1 << 20), "and changes nothing");
        // two records: the least recently used goes, and its entry with it
        BlockIndex two;
        check(two.open(1, kStride, 4, err), "a one-MiB budget again");
        const uint32_t ra = two.record_for(0, 0), rb = two.record_for(1, 0);
        check(two.put(ra, k0, 16384, 0, 0, make_state(1 << 20)) == ra, "the first record's state fits");
        check(two.put(rb, k1, 32768, 1, 0, make_state(1 << 20)) == rb, "the second's evicts the first record");
        check(two.records() == 1 && two.entries() == 1 && !two.holds_key(k0) && two.holds_key(k1),
              "the least recently used record went with its state");
        // a hit makes the record the most recently used: the next eviction takes the other record, not the matched one
        BlockIndex hot;
        check(hot.open(2, kStride, 4, err), "a two-MiB budget once more");
        const uint32_t h0 = hot.record_for(0, 0), h1 = hot.record_for(1, 0), h2 = hot.record_for(2, 0);
        const uint64_t k2 = key_of(ids.data(), 49152, no_imgs, 0);
        check(hot.put(h0, k0, 16384, 0, 0, make_state(800 << 10)) == h0, "record 0 stores");
        check(hot.put(h1, k1, 32768, 1, 0, make_state(800 << 10)) == h1, "record 1 stores as much beside it");
        hot.touch(h1);   // record 1 is the newer record until best() matches record 0
        check(hot.best(ids.data(), 20000, no_imgs, 0).tokens == 16384, "record 0 is matched");
        check(hot.put(h2, k2, 49152, 2, 0, make_state(800 << 10)) == h2, "a third record needs the room");
        check(hot.holds_key(k0) && !hot.holds_key(k1) && hot.holds_key(k2),
              "the record matched last was kept; the least recently used record went");
        // the count cap: three records over one key, cap two, then drop_slot takes the slot's record
        BlockIndex big;
        check(big.open(1 << 30, kStride, 4, err), "open with room");
        const uint32_t a = big.record_for(0, 0), b = big.record_for(1, 0), c = big.record_for(2, 0);
        const uint64_t k = key_of(ids.data(), 16384, no_imgs, 0);
        big.put(a, k, 16384, 0, 0, make_state(10));
        big.put(b, k, 16384, 1, 0, make_state(10));
        big.put(c, k, 16384, 2, 0, make_state(10));
        check(big.records() == 3 && big.entries() == 1, "three records share one entry");
        big.touch(a);
        big.touch(b);
        big.touch(c);
        const size_t gone = big.trim(2);
        check(gone == 1 && big.records() == 2, "the count cap drops one record");
        check(big.entries() == 1, "and the shared entry survives because a third owner remains");
        check(big.drop_slot(2) && big.drop_slot(1) && !big.drop_slot(1),
              "drop_slot drops the slot's record once");
        check(big.entries() == 0 && big.bytes() == 0, "and the last owner takes the entry with it");
    }

    {   // the age rule: idle past the deadline goes, and a zero deadline never does
        BlockIndex idx;
        check(idx.open(1 << 30, kStride, 4, err), "open");
        const std::vector<int32_t> ids = prompt_of(20000);
        const std::vector<ConversationImageKey> no_imgs;
        const uint32_t r = idx.record_for(0, 0);
        idx.put(r, key_of(ids.data(), 16384, no_imgs, 0), 16384, 0, 0, make_state(10));
        const auto now = std::chrono::steady_clock::now();
        check(!idx.trim_idle(now + std::chrono::seconds(1700), 1800), "just short of the deadline stays");
        check(idx.trim_idle(now + std::chrono::seconds(1900), 1800), "past it goes");
        check(idx.records() == 0 && idx.bytes() == 0, "and its state goes with it");
        const uint32_t r2 = idx.record_for(0, 0);
        idx.put(r2, key_of(ids.data(), 16384, no_imgs, 0), 16384, 0, 0, make_state(10));
        check(!idx.trim_idle(now + std::chrono::hours(24), 0), "a zero deadline never drops");
        check(idx.records() == 1, "and the record stays");
    }

    {   // best()'s cost does not grow with the number of records, and the match stops below the last token
        BlockIndex idx;
        check(idx.open(1 << 30, kStride, 4, err), "open");
        const std::vector<int32_t> ids = prompt_of(100000);
        const std::vector<ConversationImageKey> no_imgs;
        const uint32_t r = idx.record_for(0, 0);
        idx.put(r, key_of(ids.data(), 16384, no_imgs, 0), 16384, 0, 0, make_state(10));
        idx.put(r, key_of(ids.data(), 32768, no_imgs, 0), 32768, 0, 0, make_state(10));
        const BlockMatch m = idx.best(ids.data(), 50000, no_imgs, 0);
        check(m.tokens == 32768 && m.slot == 0, "the longest boundary below the last token wins");
        const BlockMatch at_edge = idx.best(ids.data(), 16384, no_imgs, 0);
        check(at_edge.tokens == 0, "a boundary at the last token is not a match");
        for (int i = 0; i < 17; ++i) idx.record_for(3 + i, 0);
        check(idx.records() == 18, "eighteen records");
        const BlockMatch more = idx.best(ids.data(), 50000, no_imgs, 0);
        check(more.tokens == m.tokens && more.epoch == m.epoch, "the answer does not depend on how many records there are");
        check(idx.stats().entries == 2, "and the entries are unchanged");
    }

    {   // a closed index answers nothing and takes nothing
        BlockIndex idx;
        const std::vector<int32_t> ids = prompt_of(20000);
        const std::vector<ConversationImageKey> no_imgs;
        check(!idx.enabled(), "closed");
        check(idx.best(ids.data(), 20000, no_imgs, 0).tokens == 0, "a closed index matches nothing");
        check(idx.record_for(0, 0) == 0, "a closed index registers no record");
        check(idx.put(1, 5, 16384, 0, 0, make_state(10)) == 0, "and holds no state");
        check(idx.trim(20) == 0 && !idx.trim_idle(std::chrono::steady_clock::now(), 1800), "and trims nothing");
        check(idx.entries() == 0 && idx.bytes() == 0 && idx.records() == 0, "it holds nothing at all");
    }

    if (fails == 0) std::printf("block_index_test: ok\n");
    return fails == 0 ? 0 : 1;
}
