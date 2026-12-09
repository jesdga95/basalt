// src/models/qwen4exp/serve/fold_selftest.cpp - --exp gdn_fold_selftest: the GDN fold's lifecycle through the engine's and
// the verifier's own entry points (batch windows, keeps, settles, restores, zeros) on check mode's two sampled slots, the
// shadow as the reference for their states.  One line a case on stdout; nonzero when any case fails.
#include "qfn_session.hpp"

#include <cstdio>
#include <string>
#include <vector>

namespace basalt::models::qwen4exp::serve {

int QfnEngine::fold_selftest(const std::vector<QfnSession*>& ss) {
    if (!ver.fold_on() || ss.size() < 2 || basalt::core::exp_flag("gdn_fold", 0) < 2) {
        basalt::log::error("basalt batch", "the fold self-test needs --exp gdn_fold=2 and two or more slots");
        return 1;
    }
    QfnSession* const pair[2] = {ss.front(), ss.back()};   // check mode samples the first and the last slot
    const int ord[2] = {pair[0]->b_, pair[1]->b_}, rev[2] = {ord[1], ord[0]};
    int failed = 0;
    std::string e;
    const auto report = [&](const char* what, bool ok, const std::string& note) {
        std::printf("%-5s fold self-test: %s%s%s\n", ok ? "PASS" : "FAIL", what, note.empty() ? "" : " - ", note.c_str());
        std::fflush(stdout);
        failed += ok ? 0 : 1;
    };
    std::vector<int32_t> toks(16);
    for (size_t i = 0; i < toks.size(); ++i)
        toks[i] = o.tokens.empty() ? (int32_t) ((1000 + 7 * i) % (size_t) n_vocab) : o.tokens[i % o.tokens.size()];
    int64_t pos[2] = {0, 0};
    uint32_t gens[2] = {};
    const auto rebind = [&](int i) {
        pos[i] = 0;
        pair[i]->bind_gen();
        gens[i] = pair[i]->gen_;
    };
    // a window of `len` rows on both slots from their kept positions, and a keep of it
    const auto window = [&](int len) {
        basalt::model::DecodeRequest r[2];
        for (int i = 0; i < 2; ++i) {
            r[i].tokens = toks.data() + 8 * i;
            r[i].n_tokens = len;
            r[i].pos = pos[i];
        }
        e.clear();
        return slot_windows(pair, r, 2, e);
    };
    const auto keep = [&](uint64_t ticket, const int* slots, const uint32_t* g, const int* nk) {
        const basalt::core::Verifier::FoldKeep k{ticket, slots, g, 2};
        e.clear();
        return ver.commit_slots(nk, e, &k);
    };
    for (int i = 0; i < 2; ++i) {
        if (const basalt::model::Result r = slot_kv_back(ord[i], 64); !r.ok()) {
            basalt::log::error("basalt batch", "fold self-test: %s", r.message.c_str());
            return 1;
        }
        if (!zero_slot(ord[i], e)) {
            basalt::log::error("basalt batch", "fold self-test: %s", e.c_str());
            return 1;
        }
        rebind(i);
    }
    const int k32[2] = {3, 2};
    bool ok = window(3) && keep(win_ticket, ord, gens, k32);
    report("a window kept", ok, e);
    if (ok) { pos[0] += 3; pos[1] += 2; }

    ok = window(3);
    const uint64_t t2 = win_ticket;
    ver.fold_fail_next_stage();
    const bool restaged = window(3);
    const bool late = keep(t2, ord, gens, k32);
    report("a failed restage on the same slots refuses the older window's keep", ok && !restaged && !late, late ? "kept" : e);
    uint64_t c0[4], c1[4];
    ver.fold_counts(c0);
    ok = gdn_current(ord[0], "selftest", false, e) && gdn_current(ord[1], "selftest", false, e);
    ver.fold_counts(c1);
    report("both states intact after it (settled, against the shadow)", ok && c1[2] > c0[2] && c1[3] == c0[3], e);

    ok = window(3);
    const uint64_t t3 = win_ticket;
    const uint32_t stale[2] = {gens[0] + 1, gens[1]}, gens_rev[2] = {gens[1], gens[0]};
    const int k23[2] = {2, 3};
    report("a keep from a stale view is refused", ok && !keep(t3, ord, stale, k32), e);
    report("a keep with the slots reordered is refused", !keep(t3, rev, gens_rev, k23), e);
    const bool kept = keep(t3, ord, gens, k32);
    report("the window's own keep", kept, e);
    if (kept) { pos[0] += 3; pos[1] += 2; }
    report("a second keep of one window is refused", !keep(t3, ord, gens, k32), e);

    ok = window(3);
    const uint64_t t4 = win_ticket;
    bool z = zero_slot(ord[1], e);
    report("a keep after one of its slots was zeroed is refused", ok && z && !keep(t4, ord, gens, k32), e);
    rebind(1);

    // a restore whose copy failed (begun, never completed): a save is refused until a restore completes or a zero
    const bool b1 = ver.fold_restore_begin(ord[0], e);
    std::string se;
    const bool save = gdn_current(ord[0], "save", false, se);
    const bool b2 = ver.fold_restore_begin(ord[0], e);
    const bool done = ver.fold_restored(ord[0], e);
    report("a partial restore refuses a save until a restore completes", b1 && !save && b2 && done, save ? "saved" : e);
    pair[0]->bind_gen();
    gens[0] = pair[0]->gen_;
    const bool b3 = ver.fold_restore_begin(ord[1], e);
    z = zero_slot(ord[1], e);
    rebind(1);
    report("a zero clears a partial restore", b3 && z && gdn_current(ord[1], "save", false, e), e);

    ok = true;
    for (int w = 0; w < 6 && ok; ++w) {
        const int nk[2] = {1 + w % 4, 4 - w % 4};
        ok = window(4) && keep(win_ticket, ord, gens, nk);
        if (ok) { pos[0] += nk[0]; pos[1] += nk[1]; }
    }
    ok = ok && gdn_current(ord[0], "selftest", false, e) && gdn_current(ord[1], "selftest", false, e);
    uint64_t c[4];
    ver.fold_counts(c);
    const std::string counts = std::to_string(c[0]) + " window comparisons (" + std::to_string(c[1]) + " words differ), " +
                               std::to_string(c[2]) + " boundary comparisons (" + std::to_string(c[3]) + " words differ)";
    report("check mode compared and found no difference", ok && c[0] > 0 && c[2] > 0 && c[1] == 0 && c[3] == 0,
           ok ? counts : e + "; " + counts);
    std::printf("fold self-test: %d failed\n", failed);
    return failed > 0 ? 1 : 0;
}

}  // namespace basalt::models::qwen4exp::serve
