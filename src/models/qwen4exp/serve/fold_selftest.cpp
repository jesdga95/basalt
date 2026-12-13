// src/models/qwen4exp/serve/fold_selftest.cpp - --exp gdn_fold_selftest: the GDN fold's lifecycle through the engine's and
// the verifier's own entry points (batch windows, keeps, settles, restores, zeros) on check mode's two sampled slots, the
// shadow as the reference for their states.  One line a case on stdout; nonzero when any case fails.
#include "session.hpp"

#include <cstdio>
#include <string>
#include <vector>

namespace basalt::models::qwen4exp::serve {

int Engine::fold_selftest(const std::vector<Session*>& ss) {
    if (!ver.fold_on() || ss.size() < 2 || basalt::core::exp_flag("gdn_fold", 0) < 2) {
        basalt::log::error("basalt batch", "the fold self-test needs --exp gdn_fold=2 and two or more slots");
        return 1;
    }
    Session* const pair[2] = {ss.front(), ss.back()};   // check mode samples the first and the last slot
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
    bool ok = window(3) && keep(chain(0).ticket, ord, gens, k32);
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
    ok = window(3) && keep(chain(0).ticket, ord, gens, k32);
    if (ok) { pos[0] += 3; pos[1] += 2; }
    ok = ok && window(3);
    const uint64_t t2 = chain(0).ticket;
    ver.fold_fail_next_stage();
    const bool restaged = window(3);
    ok = ok && !restaged && e.find("the staging failed (planted)") != std::string::npos;
    bool r = !keep(t2, ord, gens, k32);   // (each refusal runs before its message is read)
    refusal("a failed restage on the same slots refuses the older window's keep", ok, r, restaged ? std::string("restaged") : e,
            "the window to keep is not the last confirmed one");
    ok = counts(c0) && settled(c0, note);
    report("both states intact after it (settled, against each shadow)", ok, note);

    // one live window, each keep wrong in one way only
    ok = window(3);
    const uint64_t t3 = chain(0).ticket;
    const uint32_t stale[2] = {gens[0] + 1, gens[1]}, gens_rev[2] = {gens[1], gens[0]};
    const int k23[2] = {2, 3};
    r = !keep(t3, ord, stale, k32);
    refusal("a keep from a stale view is refused", ok, r, e, "changed hands since its window");
    r = !keep(t3, rev, gens_rev, k23);
    refusal("a keep with the slots reordered is refused", ok, r, e, "the kept slots are not the window's, in its order");
    const bool kept = keep(t3, ord, gens, k32);
    report("the window's own keep", kept, e);
    if (kept) { pos[0] += 3; pos[1] += 2; }
    r = !keep(t3, ord, gens, k32);
    refusal("a second keep of one window is refused", kept, r, e, "a second commit of one window");

    // a zero kills the window that named its slot, even for a keep that names the slot's new generation
    ok = window(3);
    const uint64_t t4 = chain(0).ticket;
    std::string ze;
    ok = ok && zero_slot(ord[1], ze);
    const uint32_t now[2] = {gens[0], ver.fold_gen(ord[1])};
    r = !keep(t4, ord, now, k32);
    refusal("a zero kills the window that named its slot", ok && now[1] != gens[1], r, ok ? e : ze,
            "the window to keep is not the last confirmed one");
    // a session that missed the zero, on a new window of the zeroed slot: its old generation is refused
    pos[1] = 0;
    ok = window(3);
    r = !keep(chain(0).ticket, ord, gens, k32);
    refusal("a keep by a session that missed its slot's zero is refused", ok, r, e,
            "slot " + std::to_string(ord[1]) + " changed hands since its window");
    rebind(1);

    // a restore begun and never completed, as a failed copy leaves it (no copy runs: the verifier marks the begin), refuses
    // a save until a restore completes; this tests the books and the save path, not a device copy's failure
    std::string be, se;
    const bool b1 = ver.fold_restore_begin(ord[0], be);
    r = !gdn_current(ord[0], "save", false, se);
    refusal("a restore left begun refuses a save", b1, r, b1 ? se : be, "GDN state is restoring");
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
    r = !gdn_current(ord[1], "save", false, se);
    refusal("a restore left begun on the other slot refuses a save", b3, r, b3 ? se : be, "GDN state is restoring");
    ze.clear();
    se.clear();
    const bool z = zero_slot(ord[1], ze);
    rebind(1);
    report("a zero clears a restore left begun, and a save follows", z && gdn_current(ord[1], "save", false, se), z ? se : ze);

    // the window's pool failed after the verifier confirmed it: its keep is refused, its slots held until a zero
    ok = window(3);
    const uint64_t t5 = chain(0).ticket;
    ver.fold_revoke_window();
    r = !keep(t5, ord, gens, k32);
    refusal("a revoked window's keep is refused", ok, r, e, "the window to keep is not the last confirmed one");
    std::string re;
    r = !gdn_current(ord[0], "selftest", false, re);
    refusal("a revoked window's slot is not exposed", ok, r, re, "GDN state is indeterminate");
    re.clear();
    r = !gdn_current(ord[1], "selftest", false, re);
    refusal("a revoked window's other slot is not exposed", ok, r, re, "GDN state is indeterminate");
    ze.clear();
    se.clear();
    ok = zero_slot(ord[0], ze) && zero_slot(ord[1], ze);
    rebind(0);
    rebind(1);
    report("zeros recover a revoked window's slots", ok && gdn_current(ord[0], "save", false, se) && gdn_current(ord[1], "save", false, se),
           ok ? se : ze);

    // a slot that kept rows waits while the other slot runs; its pending rows must then settle to its shadow's state.
    // The other slot runs (1) windows alone, (2) a prompt read from position 0 (a zero and the prompt path), (3) solo
    // windows; then (4) the kept slot's conversation leaves
    const auto pend_both = [&] {
        if (!window(3) || !keep(chain(0).ticket, ord, gens, k32)) return false;
        pos[0] += 3;
        pos[1] += 2;
        return ver.fold_pending(ord[1]) > 0;
    };
    // the settle compared with the shadow; and which of the live state, the shadow and P changed since `kept` (hashes
    // taken right after the keep: the slot idle, none of them may change before its settle)
    const auto settle_one = [&](int i, const uint64_t kept[3], std::string& n) {
        uint64_t b4[4] = {}, af[4] = {}, now[3] = {};
        if (!ver.fold_digest(ord[i], now, e) || !ver.fold_counts(ord[i], b4, e) || !gdn_current(ord[i], "selftest", false, e) ||
            !ver.fold_counts(ord[i], af, e)) {
            n = e;
            return false;
        }
        const char* part[3] = {"live", "shadow", "P"};
        std::string moved;
        for (int j = 0; j < 3; ++j)
            if (now[j] != kept[j]) moved += std::string(moved.empty() ? "" : ", ") + part[j];
        n = std::to_string(af[2] - b4[2]) + " boundary comparisons (" + std::to_string(af[3] - b4[3]) + " words differ); changed " +
            "since the keep: " + (moved.empty() ? "none" : moved);
        return af[2] > b4[2] && af[3] == b4[3] && moved.empty();
    };
    uint64_t kept1[3] = {};
    ok = pend_both() && ver.fold_digest(ord[1], kept1, e);
    for (int w = 0; w < 3 && ok; ++w) {
        basalt::model::DecodeRequest r1;
        r1.tokens = toks.data();
        r1.n_tokens = 3;
        r1.pos = pos[0];
        e.clear();
        const int nk1[1] = {2};
        ok = slot_windows(pair, &r1, 1, e);
        const basalt::core::Verifier::FoldKeep k1{chain(0).ticket, ord, gens, 1};
        ok = ok && ver.commit_slots(nk1, e, &k1);
        if (ok) pos[0] += 2;
    }
    ok = ok && settle_one(1, kept1, note);
    report("a kept slot settles to its shadow after the other slot's windows alone", ok, ok ? note : e + "; " + note);
    ok = pend_both() && ver.fold_digest(ord[1], kept1, e);
    basalt::model::PrefillRequest pr;
    pr.tokens = toks.data();
    pr.n_tokens = 8;
    pr.pos = 0;
    pr.total_tokens = 8;
    const basalt::model::Result rr = ok ? pair[0]->prefill_chunk(pr) : basalt::model::Result{basalt::model::Status::Error, e};
    pair[0]->end_prompt();
    pos[0] = 8;
    gens[0] = pair[0]->gen_;
    ok = ok && rr.ok() && settle_one(1, kept1, note);
    report("a kept slot settles to its shadow after a prompt read into the other slot", ok, rr.ok() ? note : rr.message);

    // (3) the other slot runs solo windows (its own graphs on a view of its state); the kept slot's live state, shadow and
    // P hashed after each step, the first step that moved one named
    std::string moved_at;
    const auto watch = [&](const std::string& step) {
        uint64_t now[3] = {};
        if (!ver.fold_digest(ord[1], now, e)) return false;
        const char* part[3] = {"live", "shadow", "P"};
        for (int j = 0; j < 3 && moved_at.empty(); ++j)
            if (now[j] != kept1[j]) moved_at = std::string(part[j]) + " moved at " + step;
        return true;
    };
    ok = pend_both() && ver.fold_digest(ord[1], kept1, e);
    for (int w = 0; w < 3 && ok; ++w) {
        basalt::model::DecodeRequest r0;
        r0.tokens = toks.data();
        r0.n_tokens = 3;
        r0.pos = pos[0];
        const basalt::model::Result wr = pair[0]->decode_window(r0);
        if (!wr.ok()) e = wr.message;
        else if (!pair[0]->solo_now()) e = "slot " + std::to_string(ord[0]) + "'s window did not run solo";
        ok = wr.ok() && pair[0]->solo_now() && watch("solo window " + std::to_string(w));
        basalt::model::ModelSession* s0 = pair[0];
        const int kk[1] = {2};
        const basalt::model::Result kr = ok ? pair[0]->decode_kept(&s0, kk, 1) : basalt::model::Result{};
        if (!kr.ok()) e = kr.message;
        ok = ok && kr.ok() && watch("solo keep " + std::to_string(w));
        if (ok) pos[0] += 2;
    }
    std::string le;
    solo_leave(le);
    ok = ok && watch("leaving solo") && settle_one(1, kept1, note) && moved_at.empty();
    if (!moved_at.empty()) note += "; " + moved_at;
    report("a kept slot settles to its shadow after the other slot's solo windows", ok, ok ? note : e + "; " + note);

    // (4) the kept slot's own conversation leaves (its request ends, its cells and state go back): its outgoing state is
    // compared with its shadow, its pending rows go with it, nothing settles it, and a zero takes the slot back
    Counts rb{}, ra{};
    ok = pend_both() && counts(rb);
    pair[1]->kv_trim(0);
    ok = ok && counts(ra) && ver.fold_pending(ord[1]) == 0;
    std::string why;
    const bool refused = !gdn_current(ord[1], "selftest", false, why);
    note = std::to_string(ra[1][2] - rb[1][2]) + " boundary comparisons (" + std::to_string(ra[1][3] - rb[1][3]) +
           " words differ); a settle after it: " + (refused ? why : std::string("not refused"));
    ok = ok && ra[1][2] == rb[1][2] + 1 && ra[1][3] == rb[1][3] && refused && why.find("released") != std::string::npos &&
         !ver.fold_check_failed();
    const basalt::model::Result back4 = slot_kv_back(ord[1], 64);
    if (!back4.ok()) {
        ok = false;
        note += "; " + back4.message;
    } else if (!zero_slot(ord[1], e)) {
        ok = false;
        note += "; " + e;
    }
    rebind(1);
    report("a kept slot's conversation leaves: its outgoing state matches its shadow and its rows go with it", ok, ok ? note : e + "; " + note);
    if (!back4.ok()) {   // no later case can run on a slot without state
        std::printf("fold self-test: %d failed (stopped: slot %d has no state)\n", failed, ord[1]);
        return 1;
    }

    // (5) the slot runs solo windows, its conversation leaves, its cells come back: a window past position 0 is refused
    // (the solo binding went with the release), and a zero takes the slot back
    ok = true;
    for (int w = 0; w < 2 && ok; ++w) {
        basalt::model::DecodeRequest r1;
        r1.tokens = toks.data() + 8;
        r1.n_tokens = 3;
        r1.pos = pos[1];
        const basalt::model::Result wr = pair[1]->decode_window(r1);
        if (!wr.ok()) e = wr.message;
        else if (!pair[1]->solo_now()) e = "slot " + std::to_string(ord[1]) + "'s window did not run solo";
        ok = wr.ok() && pair[1]->solo_now();
        basalt::model::ModelSession* s1 = pair[1];
        const int kk[1] = {2};
        const basalt::model::Result kr = ok ? pair[1]->decode_kept(&s1, kk, 1) : basalt::model::Result{};
        if (!kr.ok()) e = kr.message;
        ok = ok && kr.ok();
        if (ok) pos[1] += 2;
    }
    pair[1]->kv_trim(0);
    const basalt::model::Result back = slot_kv_back(ord[1], 64);
    if (ok && !back.ok()) {
        ok = false;
        e = back.message;
    }
    std::string got;
    if (ok) {
        basalt::model::DecodeRequest r1;
        r1.tokens = toks.data() + 8;
        r1.n_tokens = 3;
        r1.pos = pos[1];
        const basalt::model::Result wr = pair[1]->decode_window(r1);
        got = wr.ok() ? std::string("accepted") : wr.message;
        ok = !wr.ok() && got.find("released") != std::string::npos;
    }
    le.clear();
    solo_leave(le);
    if (!back.ok()) {   // the slot has no state to zero, and no later case can run on it
        report("a solo slot's conversation leaves: a window past position 0 after its cells return is refused", false,
               "the cells did not come back: " + back.message);
        std::printf("fold self-test: %d failed (stopped: slot %d has no state)\n", failed, ord[1]);
        return 1;
    }
    if (!zero_slot(ord[1], e)) ok = false;
    rebind(1);
    report("a solo slot's conversation leaves: a window past position 0 after its cells return is refused", ok,
           got.empty() ? e : got);

    // (6) the fold goes off for an image and comes back: parked, the windows run unfolded and a zero takes a slot
    // back; resumed, the generations go on and the windows and keeps run folded again
    ok = pend_both();
    ok = ok && commit_settle(e) && ver.fold_suspend(e) && !ver.fold_on() && ver.fold_parked();
    if (ok) ok = window(4) && ver.commit_slots(k23, e);
    if (ok) { pos[0] += 2; pos[1] += 3; }
    ze.clear();
    ok = ok && zero_slot(ord[0], ze);
    rebind(0);
    if (ok) ok = window(3) && ver.commit_slots(k32, e);
    if (ok) { pos[0] += 3; pos[1] += 2; }
    ok = ok && commit_settle(e) && ver.wait_commit(e) && ver.fold_resume(e) && ver.fold_on();
    for (int w = 0; w < 3 && ok; ++w) {
        ok = window(4) && keep(chain(0).ticket, ord, gens, k23);
        if (ok) { pos[0] += 2; pos[1] += 3; }
    }
    ok = ok && gdn_current(ord[0], "selftest", false, e) && gdn_current(ord[1], "selftest", false, e);
    report("the fold goes off for an image and comes back", ok && !ver.fold_check_failed(), e);

    ok = true;
    for (int w = 0; w < 6 && ok; ++w) {
        const int nk[2] = {1 + w % 4, 4 - w % 4};
        ok = window(4) && keep(chain(0).ticket, ord, gens, nk);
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
