// core::KvReservoir with a counting page source (CPU only): the floor is created at hold and kept, take and give move pages
// between the free list and the users, growth above the floor creates pages that give releases again, the floor never
// shrinks, a reservoir holding nothing is inactive, one opened before its floor counts the pages already out toward it;
// and the --kv-pool value parse (kv_floor.hpp).
#include "basalt/core/kv_floor.hpp"
#include "basalt/core/kv_reservoir.hpp"

#include <cstdio>
#include <set>
#include <vector>

namespace {
int fails = 0;
void check(bool ok, const char* what) {
    if (!ok) {
        std::printf("FAIL %s\n", what);
        ++fails;
    }
}

struct Fake {
    unsigned long long next = 1;
    int alive = 0, created = 0, released = 0;
    int limit = 1 << 30;   // pages the "card" can give
    std::set<unsigned long long> live;
    basalt::core::PageSource source() {
        basalt::core::PageSource s;
        s.create = [this](uint64_t, bool* oom) -> unsigned long long {
            if (oom) *oom = false;
            if (alive >= limit) {
                if (oom) *oom = true;
                return 0;
            }
            ++alive, ++created;
            live.insert(next);
            return next++;
        };
        s.release = [this](unsigned long long h) {
            check(live.erase(h) == 1, "a page is released once");
            --alive, ++released;
        };
        return s;
    }
};
}  // namespace

int main() {
    using basalt::core::KvReservoir;
    constexpr uint64_t G = 2 << 20;
    std::string err;
    {   // not set: nothing held, nothing created
        Fake f;
        KvReservoir r;
        check(!r.active() && r.floor_pages() == 0 && r.free_pages() == 0 && f.created == 0, "an unset reservoir holds nothing");
    }
    {   // the floor is created at hold, rounded up to whole pages
        Fake f;
        KvReservoir r;
        check(r.hold(5 * G - 1, G, f.source(), err), "hold");
        check(r.active() && r.floor_pages() == 5 && r.free_pages() == 5 && r.owned_pages() == 5 && f.alive == 5, "the floor's pages are created");
        check(r.floor_bytes() == 5 * G, "the floor in bytes");
        check(!r.hold(G, G, f.source(), err), "a floor is held once");
        // take and give inside the floor: no page is created or released
        std::vector<unsigned long long> got;
        for (int i = 0; i < 5; ++i) got.push_back(r.take());
        check(f.created == 5 && r.free_pages() == 0 && r.owned_pages() == 5, "the floor's pages are reused first");
        for (const unsigned long long h : got) r.give(h);
        check(f.released == 0 && r.free_pages() == 5 && f.alive == 5, "pages given back to a floor that is not whole stay held");
        // growth above the floor creates, shrinking releases down to the floor and never below it
        got.clear();
        for (int i = 0; i < 8; ++i) got.push_back(r.take());
        check(f.created == 8 && r.owned_pages() == 8 && r.free_pages() == 0, "above the floor pages are created on demand");
        for (int i = 0; i < 8; ++i) r.give(got[(size_t) i]);
        check(f.released == 3 && f.alive == 5 && r.owned_pages() == 5 && r.free_pages() == 5, "shrinking releases down to the floor, not below");
        // a card without room above the floor refuses with out_of_memory and the floor stays
        f.limit = 5;
        bool oom = false;
        got.clear();
        for (int i = 0; i < 5; ++i) got.push_back(r.take());
        check(r.take(&oom) == 0 && oom, "no room above the floor is refused as out of memory");
        check(r.owned_pages() == 5, "a refused take counts nothing");
        for (const unsigned long long h : got) r.give(h);
        check(f.alive == 5, "the floor survives a refusal");
    }
    {   // floor_covers: a grow inside the free floor pages needs no new device memory; a floor fully out does not cover
        Fake f;
        KvReservoir r;
        check(!r.floor_covers(0), "an inactive reservoir covers nothing");
        check(r.hold(5 * G, G, f.source(), err), "hold for floor_covers");
        check(r.floor_covers(0) && r.floor_covers(5 * G) && !r.floor_covers(5 * G + 1), "the whole free floor covers");
        std::vector<unsigned long long> got;
        for (int i = 0; i < 5; ++i) got.push_back(r.take());
        check(!r.floor_covers(G), "a floor fully out covers no grow, owned == floor notwithstanding");
        for (int i = 0; i < 2; ++i) r.give(got[(size_t) i]);
        check(r.floor_covers(2 * G) && !r.floor_covers(2 * G + 1), "two returned pages cover a two-page grow");
        for (size_t i = 2; i < got.size(); ++i) r.give(got[i]);
    }
    {   // a floor the card cannot give is not held half
        Fake f;
        f.limit = 3;
        KvReservoir r;
        check(!r.hold(5 * G, G, f.source(), err) && !err.empty(), "a floor past the card is refused");
        check(!r.active() && f.alive == 0, "nothing stays held after a refusal");
    }
    {   // opened before the floor: pages are created and released on demand, and the reservoir is the page source
        Fake f;
        KvReservoir r;
        check(r.open(G, f.source()) && r.active() && r.granule() == G && r.floor_pages() == 0, "an opened reservoir is active without a floor");
        check(!r.open(G, f.source()), "a reservoir opens once");
        std::vector<unsigned long long> got;
        for (int i = 0; i < 3; ++i) got.push_back(r.take());
        check(f.created == 3 && r.owned_pages() == 3 && r.free_pages() == 0 && r.owned_bytes() == 3 * G, "without a floor a take creates");
        r.give(got.back());
        got.pop_back();
        check(f.released == 1 && r.owned_pages() == 2 && r.free_pages() == 0, "without a floor a give releases");
        // the floor then counts the pages out: only what it lacks is created
        check(!r.hold(5 * G, 2 * G, f.source(), err), "the floor's granule is the open one");
        check(r.hold(5 * G, G, f.source(), err), "hold after open");
        check(f.created == 6 && r.owned_pages() == 5 && r.free_pages() == 3 && r.floor_pages() == 5 && r.free_bytes() == 3 * G,
              "the pages already out count toward the floor");
        for (const unsigned long long h : got) r.give(h);
        check(f.released == 1 && r.free_pages() == 5 && f.alive == 5, "they stay held once given back");
    }
    {   // more pages out than the floor: nothing is created, and the gives release down to it
        Fake f;
        KvReservoir r;
        r.open(G, f.source());
        std::vector<unsigned long long> got;
        for (int i = 0; i < 8; ++i) got.push_back(r.take());
        check(r.hold(5 * G, G, f.source(), err) && f.created == 8 && r.free_pages() == 0 && r.floor_pages() == 5, "a floor below the pages out creates none");
        for (const unsigned long long h : got) r.give(h);
        check(f.released == 3 && f.alive == 5 && r.free_pages() == 5, "the gives release down to the floor");
    }
    {   // a floor the card cannot give after open: the pages out stay their users', no floor is held
        Fake f;
        f.limit = 4;
        KvReservoir r;
        r.open(G, f.source());
        const unsigned long long a = r.take(), b = r.take();
        check(!r.hold(6 * G, G, f.source(), err) && !err.empty(), "a floor past the card is refused after open too");
        check(r.active() && r.floor_pages() == 0 && r.owned_pages() == 2 && r.free_pages() == 0 && f.alive == 2, "the refusal keeps only the pages out");
        check(r.hold(4 * G, G, f.source(), err) && r.free_pages() == 2, "a floor that fits is held after it");
        r.give(a);
        r.give(b);
        check(f.alive == 4 && r.free_pages() == 4, "and keeps its pages");
    }
    {   // the destructor releases the free pages
        Fake f;
        {
            KvReservoir r;
            r.hold(4 * G, G, f.source(), err);
            (void) r.take();
        }
        check(f.alive == 1, "only the pages in use outlive the reservoir (their users give them back)");
    }
    {   // the flag value
        int64_t v = 7;
        std::string e;
        using namespace basalt::core;
        check(parse_kv_floor("on", v, e) && v == 0, "on");
        check(parse_kv_floor("full", v, e) && v == kKvFloorFull, "full");
        check(parse_kv_floor("300000", v, e) && v == 300000, "a plain count");
        check(parse_kv_floor("300k", v, e) && v == 300000, "k is x1000");
        check(parse_kv_floor("1M", v, e) && v == 1000000, "M is x1000000");
        check(!parse_kv_floor("0", v, e) && !parse_kv_floor("", v, e) && !parse_kv_floor("-5", v, e) &&
                  !parse_kv_floor("12x", v, e) && !parse_kv_floor("k", v, e) && !parse_kv_floor("fulll", v, e) &&
                  !parse_kv_floor("off", v, e),
              "anything else is refused");
        check(e == "on, full, auto or a count of tokens (300000, 300k, 1M: k is x1000, M is x1000000)", "the refusal names the values");
    }
    if (fails == 0) std::printf("kv_reservoir_test: ok\n");
    return fails == 0 ? 0 : 1;
}
