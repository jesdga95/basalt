// The KV figure of each card on the INFO cards= line (card_kv.hpp, CPU only): every KV byte the card holds, its sessions'
// mapped pages and the pages a KV floor's reservoir (core::KvReservoir) holds that none maps, no page counted twice; the
// sessions' figure alone without a floor; each card's own on a split; unknown when a session does not say.
#include "card_kv.hpp"

#include "basalt/core/kv_reservoir.hpp"

#include <cstdint>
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

struct Kv {
    int device = 0;
    uint64_t bytes = 0;
};

basalt::core::PageSource fake_source() {
    auto next = std::make_shared<unsigned long long>(1);
    basalt::core::PageSource s;
    s.create = [next](uint64_t, bool* oom) -> unsigned long long {
        if (oom) *oom = false;
        return (*next)++;
    };
    s.release = [](unsigned long long) {};
    return s;
}
}  // namespace

int main() {
    using basalt::program::serve::card_kv_bytes;
    constexpr uint64_t G = 2 << 20;
    std::string err;
    {   // a floor of 10 pages on card 0, sessions mapping some of them and then more than the floor
        basalt::core::KvReservoir r;
        check(r.hold(10 * G, G, fake_source(), err), "hold");
        const auto held = [&](uint64_t mapped_pages) {
            const std::vector<Kv> unmapped = r.free_bytes() > 0 ? std::vector<Kv>{{0, r.free_bytes()}} : std::vector<Kv>{};
            return card_kv_bytes<Kv>({0, 1}, {{{0, mapped_pages * G}}}, unmapped);
        };
        check(held(0) == std::vector<int64_t>({(int64_t) (10 * G), 0}), "an idle floor is all the card's KV");
        std::vector<unsigned long long> got;
        for (int i = 0; i < 3; ++i) got.push_back(r.take());
        check(held(3) == std::vector<int64_t>({(int64_t) (10 * G), 0}), "pages a session maps are counted once");
        for (int i = 0; i < 9; ++i) got.push_back(r.take());
        check(held(12) == std::vector<int64_t>({(int64_t) (12 * G), 0}), "above the floor the card holds what is mapped");
        for (int i = 0; i < 7; ++i) {
            r.give(got.back());
            got.pop_back();
        }
        check(held(5) == std::vector<int64_t>({(int64_t) (10 * G), 0}), "the floor is whole again once the sessions shrink");
        for (const unsigned long long h : got) r.give(h);
    }
    {   // without a floor the figure is the sessions' (an opened reservoir keeps no free page)
        basalt::core::KvReservoir r;
        check(r.open(G, fake_source()), "open");
        const unsigned long long a = r.take(), b = r.take();
        r.give(b);
        check(r.free_bytes() == 0, "no page is held without a floor");
        check(card_kv_bytes<Kv>({0}, {{{0, 5 * G}}, {{0, 2 * G}}}, {}) == std::vector<int64_t>({(int64_t) (7 * G)}),
              "the sessions' pages summed");
        r.give(a);
    }
    // a split: each card its own sessions' pages and its own floor's, a device not on the line ignored
    check(card_kv_bytes<Kv>({3, 5}, {{{3, 4 * G}, {5, 2 * G}}, {{3, G}, {5, G}}}, {{3, 6 * G}, {5, 9 * G}, {7, G}}) ==
              std::vector<int64_t>({(int64_t) (11 * G), (int64_t) (12 * G)}),
          "each card its own pages");
    // a session that does not say leaves the first card unknown
    check(card_kv_bytes<Kv>({0, 1}, {{{0, G}}, {}}, {})[0] == -1, "unknown without every session's figure");
    if (fails == 0) std::printf("card_kv_test: ok\n");
    return fails == 0 ? 0 : 1;
}
