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
    // each sampled slot's check counts; settled(): both slots settled, and each slot's boundary was compared since
    // `before` and found equal to its shadow's
    using Counts = uint64_t[2][4];
    const auto counts = [&](Counts& c) { return ver.fold_counts(ord[0], c[0], e) && ver.fold_counts(ord[1], c[1], e); };
    const auto settled = [&](const Counts& before, std::string& note) {
        Counts after{};
        if (!gdn_current(ord[0], "selftest", false, e) || !gdn_current(ord[1], "selftest", false, e) || !counts(after)) {
            note = e;
            return false;
        }
        bool ok = true;
        note.clear();
        for (int i = 0; i < 2; ++i) {
            ok = ok && after[i][2] > before[i][2] && after[i][3] == before[i][3];
            note += std::string(i ? ", " : "") + "slot " + std::to_string(ord[i]) + " " + std::to_string(after[i][2] - before[i][2]) +
                    " boundary comparisons (" + std::to_string(after[i][3] - before[i][3]) + " words differ)";
        }
        return ok;
    };
    Counts c0{};
    std::string note;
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
    // a refusal case passes only when its preconditions held (`pre`), it was refused, and for the reason it tests
    const auto refusal = [&](const char* what, bool pre, bool refused, const std::string& got, const std::string& want) {
        const bool why = got.find(want) != std::string::npos;
        report(what, pre && refused && why,
               !pre ? "its setup failed: " + got : !refused ? std::string("not refused") : why ? got : "refused for another reason: " + got);
    };
    const int k32[2] = {3, 2};
    bool ok = window(3) && keep(win_ticket, ord, gens, k32);
    report("a window kept", ok, e);
    if (ok) { pos[0] += 3; pos[1] += 2; }

    // both slots hold pending rows; a staging that fails leaves them pending, and a settle puts them in
    const int p0[2] = {ver.fold_pending(ord[0]), ver.fold_pending(ord[1])};
    const std::string pend0 = "pending rows " + std::to_string(p0[0]) + " and " + std::to_string(p0[1]);
    ok = ok && p0[0] > 0 && p0[1] > 0 && counts(c0);
    ver.fold_fail_next_stage();
    const bool restaged0 = window(3);
    const std::string why0 = e;
    const bool held = ver.fold_pending(ord[0]) == p0[0] && ver.fold_pending(ord[1]) == p0[1];
    ok = ok && held && settled(c0, note) && ver.fold_pending(ord[0]) == 0 && ver.fold_pending(ord[1]) == 0;
    refusal("a failed restage keeps both slots' pending rows (settled, against each shadow)", ok, !restaged0,
            ok ? why0 + "; " + pend0 + "; " + note : pend0 + (held ? "" : ", not held") + "; " + note, "the staging failed (planted)");

    // window A confirmed; its restage on the same slots fails: A is no longer keepable, all else about the keep is right
    ok = window(3) && keep(win_ticket, ord, gens, k32);
    if (ok) { pos[0] += 3; pos[1] += 2; }
    ok = ok && window(3);
    const uint64_t t2 = win_ticket;
    ver.fold_fail_next_stage();
    const bool restaged = window(3);
    ok = ok && !restaged && e.find("the staging failed (planted)") != std::string::npos;
    refusal("a failed restage on the same slots refuses the older window's keep", ok, !keep(t2, ord, gens, k32),
            restaged ? std::string("restaged") : e, "the window to keep is not the last confirmed one");
    ok = counts(c0) && settled(c0, note);
    report("both states intact after it (settled, against each shadow)", ok, note);

    // one live window, each keep wrong in one way only
    ok = window(3);
    const uint64_t t3 = win_ticket;
    const uint32_t stale[2] = {gens[0] + 1, gens[1]}, gens_rev[2] = {gens[1], gens[0]};
    const int k23[2] = {2, 3};
    refusal("a keep from a stale view is refused", ok, !keep(t3, ord, stale, k32), e, "changed hands since its window");
    refusal("a keep with the slots reordered is refused", ok, !keep(t3, rev, gens_rev, k23), e,
            "the kept slots are not the window's, in its order");
    const bool kept = keep(t3, ord, gens, k32);
    report("the window's own keep", kept, e);
    if (kept) { pos[0] += 3; pos[1] += 2; }
    refusal("a second keep of one window is refused", kept, !keep(t3, ord, gens, k32), e, "a second commit of one window");

    // a zero kills the window that named its slot, even for a keep that names the slot's new generation
    ok = window(3);
    const uint64_t t4 = win_ticket;
    std::string ze;
    ok = ok && zero_slot(ord[1], ze);
    const uint32_t now[2] = {gens[0], ver.fold_gen(ord[1])};
    refusal("a zero kills the window that named its slot", ok && now[1] != gens[1], !keep(t4, ord, now, k32), ok ? e : ze,
            "the window to keep is not the last confirmed one");
    // a session that missed the zero, on a new window of the zeroed slot: its old generation is refused
    pos[1] = 0;
    ok = window(3);
    refusal("a keep by a session that missed its slot's zero is refused", ok, !keep(win_ticket, ord, gens, k32), e,
            "slot " + std::to_string(ord[1]) + " changed hands since its window");
    rebind(1);

    // a restore begun and never completed, as a failed copy leaves it (no copy runs: the verifier marks the begin), refuses
    // a save until a restore completes; this tests the books and the save path, not a device copy's failure
    std::string be, se;
    const bool b1 = ver.fold_restore_begin(ord[0], be);
    refusal("a restore left begun refuses a save", b1, !gdn_current(ord[0], "save", false, se), b1 ? se : be, "GDN state is restoring");
    be.clear();
    se.clear();
    ok = ver.fold_restore_begin(ord[0], be) && ver.fold_restored(ord[0], be);
    report("a retried restore completes, and a save follows", ok && gdn_current(ord[0], "save", false, se), ok ? se : be);
    pair[0]->bind_gen();
    gens[0] = pair[0]->gen_;
    // a partial restore, then a zero instead of a retry
    be.clear();
    se.clear();
    const bool b3 = ver.fold_restore_begin(ord[1], be);
    refusal("a restore left begun on the other slot refuses a save", b3, !gdn_current(ord[1], "save", false, se), b3 ? se : be,
            "GDN state is restoring");
    ze.clear();
    se.clear();
    const bool z = zero_slot(ord[1], ze);
    rebind(1);
    report("a zero clears a restore left begun, and a save follows", z && gdn_current(ord[1], "save", false, se), z ? se : ze);

    // the window's pool failed after the verifier confirmed it: its keep is refused, its slots held until a zero
    ok = window(3);
    const uint64_t t5 = win_ticket;
    ver.fold_revoke_window();
    refusal("a revoked window's keep is refused", ok, !keep(t5, ord, gens, k32), e, "the window to keep is not the last confirmed one");
    std::string re;
    refusal("a revoked window's slot is not exposed", ok, !gdn_current(ord[0], "selftest", false, re), re, "GDN state is indeterminate");
    re.clear();
    refusal("a revoked window's other slot is not exposed", ok, !gdn_current(ord[1], "selftest", false, re), re,
            "GDN state is indeterminate");
    ze.clear();
    se.clear();
    ok = zero_slot(ord[0], ze) && zero_slot(ord[1], ze);
    rebind(0);
    rebind(1);
    report("zeros recover a revoked window's slots", ok && gdn_current(ord[0], "save", false, se) && gdn_current(ord[1], "save", false, se),
           ok ? se : ze);

    ok = true;
    for (int w = 0; w < 6 && ok; ++w) {
        const int nk[2] = {1 + w % 4, 4 - w % 4};
        ok = window(4) && keep(win_ticket, ord, gens, nk);
        if (ok) { pos[0] += nk[0]; pos[1] += nk[1]; }
    }
    ok = ok && gdn_current(ord[0], "selftest", false, e) && gdn_current(ord[1], "selftest", false, e);
    Counts c{};
    std::string per = e;   // the failing step, unless both counts are read
    if (ok && counts(c)) {
        per.clear();
        for (int i = 0; i < 2; ++i) {
            ok = ok && c[i][0] > 0 && c[i][2] > 0 && c[i][1] == 0 && c[i][3] == 0;
            per += std::string(i ? "; " : "") + "slot " + std::to_string(ord[i]) + ": " + std::to_string(c[i][0]) +
                   " window comparisons (" + std::to_string(c[i][1]) + " words differ), " + std::to_string(c[i][2]) +
                   " boundary comparisons (" + std::to_string(c[i][3]) + " words differ)";
        }
    } else {
        ok = false;
        per = e;
    }
    report("check mode compared each slot and found no difference", ok && !ver.fold_check_failed(), per);
    std::printf("fold self-test: %d failed\n", failed);
    return failed > 0 ? 1 : 0;
}

}  // namespace basalt::models::qwen4exp::serve
