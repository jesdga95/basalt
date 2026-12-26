// tests/core/tier_homes_test.cpp - where plan_homes puts the main card's homes, RAM and the file.
#include "basalt/core/tier_policy.hpp"

#include <cstdint>
#include <cstdio>

using namespace basalt::core::policy;

static int g_fail = 0;
#define CHECK(c)                                                          \
    do {                                                                  \
        if (!(c)) {                                                       \
            std::fprintf(stderr, "FAIL %s:%d: %s\n", __FILE__, __LINE__, #c); \
            ++g_fail;                                                     \
        }                                                                 \
    } while (0)

int main() {
    // homes: a RAM shortfall puts homes on the main card, with or without a second card; RAM that takes the rest leaves
    // the main card all copies
    {
        Homes h = plan_homes(384, 34, 0, 305, -1);
        CHECK(h.main == 34 && h.peer == 0 && h.ram == 305 && h.file == 45);
        h = plan_homes(384, 34, 0, 384, -1);
        CHECK(h.main == 0 && h.peer == 0 && h.ram == 384 && h.file == 0);
        h = plan_homes(384, 34, 46, 320, -1);
        CHECK(h.main == 34 && h.peer == 46 && h.ram == 304 && h.file == 0);
        h = plan_homes(384, 34, 46, 420, -1);
        CHECK(h.main == 0 && h.peer == 46 && h.ram == 338 && h.file == 0);
        h = plan_homes(384, 34, 46, 220, -1);
        CHECK(h.main == 34 && h.peer == 46 && h.ram == 220 && h.file == 84);
        h = plan_homes(384, 34, 500, 10, -1);
        CHECK(h.main == 0 && h.peer == 384 && h.ram == 0 && h.file == 0);
        // a shortfall of n places puts n experts in the file, never more
        for (int n : {1, 2, 13}) {
            h = plan_homes(384, 34, 46, 304 - n, -1);
            CHECK(h.main == 34 && h.ram == 304 - n && h.file == n);
            h = plan_homes(384, 34, 0, 350 - n, -1);
            CHECK(h.main == 34 && h.file == n);
        }
        for (int mp : {0, 10, 80})
            for (int pp : {0, 7, 46})
                for (int rp : {0, 100, 384}) {
                    h = plan_homes(384, mp, pp, rp, -1);
                    CHECK(h.main + h.peer + h.ram + h.file == 384);
                    CHECK(h.main >= 0 && h.peer >= 0 && h.ram >= 0 && h.file >= 0);
                    // every rank has one place and the places hold what the plan says
                    int n[4] = {0, 0, 0, 0};
                    for (int r = 0; r < 384; ++r) ++n[(int) place_of_rank(h, 59, r)];
                    CHECK(n[(int) Place::Main] == h.main && n[(int) Place::Peer] == h.peer &&
                          n[(int) Place::Ram] == h.ram && n[(int) Place::File] == h.file);
                }
        // one card: the main card's homes head the order, then RAM and the file; RAM that takes all is the head when the
        // main card holds copies; two cards: the copies' head stays in RAM ahead of the second card
        h = plan_homes(384, 34, 0, 305, -1);
        CHECK(place_of_rank(h, 59, 33) == Place::Main && place_of_rank(h, 59, 34) == Place::Ram && place_of_rank(h, 59, 338) == Place::Ram &&
              place_of_rank(h, 59, 339) == Place::File);
        h = plan_homes(384, 34, 0, 384, -1);
        CHECK(place_of_rank(h, 59, 0) == Place::Ram && place_of_rank(h, 59, 383) == Place::Ram);
        h = plan_homes(384, 34, 46, 420, -1);
        CHECK(place_of_rank(h, 59, 58) == Place::Ram && place_of_rank(h, 59, 59) == Place::Peer && place_of_rank(h, 59, 105) == Place::Ram);
        h = plan_homes(384, 34, 46, 320, -1);
        CHECK(place_of_rank(h, 59, 33) == Place::Main && place_of_rank(h, 59, 34) == Place::Peer && place_of_rank(h, 59, 80) == Place::Ram);
    }

    // the machine's capacity decides homes against copies-only: the same live free RAM, different results
    {
        Homes h = plan_homes(384, 22, 46, 338, 345);   // fits, but not twice over: homes, the live room fills the rest
        CHECK(h.main == 22 && h.ram == 316 && h.file == 0);
        h = plan_homes(384, 22, 46, 330, 345);         // the live room moves RAM and the file, never the placement
        CHECK(h.main == 22 && h.ram == 316 && h.file == 0);
        h = plan_homes(384, 22, 46, 310, 345);
        CHECK(h.main == 22 && h.ram == 310 && h.file == 6);
        h = plan_homes(384, 22, 46, 338, 360);         // room for the second card's rest and the homes again: copies only
        CHECK(h.main == 0 && h.ram == 338 && h.file == 0);
        h = plan_homes(384, 22, 46, 330, 1000);        // other programs hold RAM now: the homes keep every expert in RAM
        CHECK(h.main == 22 && h.ram == 316 && h.file == 0);
        h = plan_homes(384, 34, 0, 384, 400);          // one card
        CHECK(h.main == 34 && h.ram == 350 && h.file == 0);
        h = plan_homes(384, 34, 0, 384, 418);
        CHECK(h.main == 0 && h.ram == 384);
    }

    // 512 experts a layer on a desktop whose other programs hold RAM (#3456): the machine holds copies-only twice over (ram_cap 639 of the
    // 637 places it asks), while the other programs leave 401 of the 512 experts' places free now. Copies-only would put 111
    // experts per layer in the file; the 125 homes leave RAM holding all of them.
    {
        Homes h = plan_homes(512, 125, 0, 401, 639);
        CHECK(h.main == 125 && h.ram == 387 && h.file == 0);
        h = plan_homes(512, 138, 0, 374, 639);          // the same machine at the start of a boot with fewer homes' places free
        CHECK(h.main == 138 && h.ram == 374 && h.file == 0);
        h = plan_homes(512, 125, 0, 512, 639);          // every expert's place is free now: copies-only, as before
        CHECK(h.main == 0 && h.ram == 512 && h.file == 0);
        h = plan_homes(512, 125, 0, 511, 639);          // a place short: homes
        CHECK(h.main == 125 && h.file == 0);
        h = plan_homes(512, 125, 0, 512, 636);          // free now but the machine lacks the room twice over: homes
        CHECK(h.main == 125 && h.ram == 387 && h.file == 0);
        // homes still spill what RAM cannot take, and a given tier size (ram_cap -1) reads only the places free
        h = plan_homes(512, 125, 0, 300, 639);
        CHECK(h.main == 125 && h.ram == 300 && h.file == 87);
        h = plan_homes(512, 125, 0, 512, -1);
        CHECK(h.main == 0 && h.ram == 512 && h.file == 0);
        h = plan_homes(512, 125, 0, 400, -1);
        CHECK(h.main == 125 && h.ram == 387 && h.file == 0);
        // with a second card the rest is what the card leaves: the same rule on the places beyond it
        h = plan_homes(384, 22, 46, 338, 360);
        CHECK(h.main == 0 && h.ram == 338 && h.file == 0);
        h = plan_homes(384, 22, 46, 337, 360);
        CHECK(h.main == 22 && h.ram == 316 && h.file == 0);
    }

    if (g_fail) return 1;
    std::printf("tier_homes_test: ok\n");
    return 0;
}
