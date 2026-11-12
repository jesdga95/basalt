// tests/spec/draft_agree_test.cpp - how deep must a lookup proposal agree with the drafter to be consulted?
//
//  1. need = 1 is exactly the condition every release has had (`lookup[0] == drafter[0]`), checked against a
//     brute-force reference over every short case rather than a handful of examples;
//  2. need = 3 demands three shared leading tokens and rejects a proposal that shares two;
//  3. a proposal shorter than need is only asked to match its own length, so need never rejects one outright;
//  4. no proposal (k = 0) is never usable, whatever need is;
//  5. need = 0 turns the gate off: any proposal is consulted;
//  6. raising need never accepts something the lower need rejected (monotone: the gate only gets stricter).
#include "basalt/spec/draft_agree.hpp"

#include <cstdio>

using basalt::spec::draft_agree;
using basalt::spec::draft_agree_ok;

namespace {
int g_fail = 0;
void check(bool ok, const char* what) {
    std::printf("  %-66s %s\n", what, ok ? "ok" : "FAIL");
    if (!ok) ++g_fail;
}

// the condition as it stood before the flag: k > 0 && lookup[0] == drafter[0]
bool legacy(const int32_t* lk, const int32_t* dr, int k) { return k > 0 && lk[0] == dr[0]; }
}  // namespace

int main() {
    // 1 + 2 + 3 + 5: exhaustive over proposals of length 0..3, alphabet {7,8}, need 0..3
    int exhaustive = 0, mismatch = 0;
    for (int k = 0; k <= 3; ++k) {
        for (int mask = 0; mask < (1 << 3); ++mask) {         // the proposal's tokens
            for (int dmask = 0; dmask < (1 << 3); ++dmask) {  // the drafter's tokens
                int32_t lk[3], dr[3];
                for (int i = 0; i < 3; ++i) {
                    lk[i] = 7 + ((mask >> i) & 1);
                    dr[i] = 7 + ((dmask >> i) & 1);
                }
                // need = 1 must equal the legacy condition
                ++exhaustive;
                if (draft_agree_ok(lk, dr, k, 1) != legacy(lk, dr, k)) ++mismatch;
                // need = 0 must consult any proposal
                if (draft_agree_ok(lk, dr, k, 0) != (k > 0)) ++mismatch;
                // need = 3 must equal a hand-written prefix comparison
                int want = (k > 0);
                for (int i = 0; i < k && want; ++i) want = lk[i] == dr[i];
                if (draft_agree_ok(lk, dr, k, 3) != (bool)want) ++mismatch;
                // the agreed count never exceeds need, nor k
                const int a = draft_agree(lk, dr, k, 3);
                if (a > k || a > 3) ++mismatch;
            }
        }
    }
    char buf[96];
    std::snprintf(buf, sizeof buf, "exhaustive: need 0/1/3 match the reference over %d cases", exhaustive);
    check(mismatch == 0, buf);

    // 4: no proposal
    {
        const int32_t lk[2] = {7, 7}, dr[2] = {7, 7};
        check(!draft_agree_ok(lk, dr, 0, 1), "k = 0 is never usable at need 1");
        check(!draft_agree_ok(lk, dr, 0, 3), "k = 0 is never usable at need 3");
        check(draft_agree(lk, dr, 0, 3) == 0, "k = 0 agrees on nothing");
    }

    // 2: two shared of three is not three
    {
        const int32_t lk[4] = {7, 8, 9, 10}, dr[4] = {7, 8, 11, 12};
        check(draft_agree(lk, dr, 4, 3) == 2, "two shared tokens agree 2 at need 3");
        check(!draft_agree_ok(lk, dr, 4, 3), "a proposal agreeing 2 of 3 is not consulted at need 3");
        check(draft_agree_ok(lk, dr, 4, 2), "the same proposal is consulted at need 2");
        check(draft_agree_ok(lk, dr, 4, 1), "and at need 1");
    }

    // 3: a short proposal is only asked to match its own length
    {
        const int32_t lk[3] = {7, 8, 0}, dr[3] = {7, 8, 9};
        check(draft_agree_ok(lk, dr, 2, 3), "a 2-token proposal agreeing on both passes need 3");
        const int32_t lk2[3] = {7, 9, 0};
        check(!draft_agree_ok(lk2, dr, 2, 3), "a 2-token proposal disagreeing on the second does not");
        check(draft_agree_ok(lk2, dr, 1, 3), "a 1-token proposal agreeing on it passes need 3");
    }

    // 6: monotone - raising need never admits more
    {
        bool monotone = true;
        for (int k = 0; k <= 3; ++k) {
            for (int mask = 0; mask < 8; ++mask) {
                for (int dmask = 0; dmask < 8; ++dmask) {
                    int32_t lk[3], dr[3];
                    for (int i = 0; i < 3; ++i) {
                        lk[i] = 7 + ((mask >> i) & 1);
                        dr[i] = 7 + ((dmask >> i) & 1);
                    }
                    for (int need = 1; need < 3; ++need) {
                        if (draft_agree_ok(lk, dr, k, need + 1) && !draft_agree_ok(lk, dr, k, need)) monotone = false;
                    }
                }
            }
        }
        check(monotone, "raising need only ever rejects more");
    }

    std::printf(g_fail ? "FAIL\n" : "PASS\n");
    return g_fail ? 1 : 0;
}
