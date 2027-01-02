// tests/models/glm5next/forward_test_extra.inc - trailing test blocks of forward_test.cpp.


    // A drafted window is checked one row at a time, so every row owes a pick. A causal model answers row i of a window
    // exactly as it answers the same prefix one token at a time, and that is the only assertion which can tell the rows
    // were read in order: an off-by-one row or a wrong logit stride still answers with a plausible token.
    {
        const std::vector<int32_t> toks = {0, 1, 2};
        std::vector<int32_t> rows(toks.size(), -1);
        int32_t last_pick = -1;
        basalt::model::LoadRequest lr;
        lr.paths = {path};
        basalt::models::glm5next::GlmModel wm;
        basalt::core::LoadPlan wplan;
        std::vector<std::unique_ptr<basalt::model::ModelSession>> wss;
        std::string werr;
        const bool wgood = wm.plan(lr, wplan, wss).ok() && basalt::core::Loader{}.run(wplan, werr) &&
                           wm.attach(lr, wss).ok() && !wss.empty();
        check(wgood, "the pack opens again for the row picks");
        if (wgood) {
            basalt::model::DecodeRequest dr;
            dr.tokens = toks.data();
            dr.n_tokens = (int) toks.size();
            dr.pos = 0;
            dr.row_tokens = rows.data();
            dr.next_token = &last_pick;
            check(wss[0]->decode_window(dr).ok(), "a decode window answers with a pick for each of its rows");
            check(rows.back() == last_pick, "a window's last row's pick is also its next token");
            std::vector<float> lp(rows.size() * basalt::kernels::kLogprobStride), row((size_t) vocab);
            bool same = wss[0]->row_logprobs(0, (int) rows.size(), rows.data(), 2, lp.data()).ok();
            for (size_t t = 0; same && t < rows.size(); ++t)
                same = wss[0]->copy_logits((int) t, row.data()).ok() &&
                       std::fabs(lp[t * basalt::kernels::kLogprobStride] - host_lp(row, rows[t])) < 1e-3;
            check(same, "every row of a window gives its pick's log probability");
            // from a later row, and the likeliest id beside it: a greedy window's pick
            int32_t first_id = -1;
            same = rows.size() > 1 &&
                   wss[0]->row_logprobs(1, (int) rows.size() - 1, rows.data() + 1, 1, lp.data()).ok() &&
                   wss[0]->copy_logits(1, row.data()).ok() && std::fabs(lp[0] - host_lp(row, rows[1])) < 1e-3;
            std::memcpy(&first_id, &lp[2], sizeof(first_id));
            check(same && first_id == rows[1], "a read from a later row gives that row's values");

            std::vector<int32_t> steps;
            basalt::models::glm5next::GlmModel sm;
            basalt::core::LoadPlan splan;
            std::vector<std::unique_ptr<basalt::model::ModelSession>> sss;
            std::string serr;
            const bool sgood = sm.plan(lr, splan, sss).ok() && basalt::core::Loader{}.run(splan, serr) &&
                               sm.attach(lr, sss).ok() && !sss.empty();
            check(sgood, "the pack opens again for the same prefixes one at a time");
            if (sgood) {
                for (size_t t = 0; t < toks.size(); ++t) {
                    basalt::model::DecodeRequest sr;
                    sr.tokens = &toks[t];
                    sr.n_tokens = 1;
                    sr.pos = (int64_t) t;
                    int32_t one = -1;
                    sr.next_token = &one;
                    if (!sss[0]->decode_window(sr).ok()) break;
                    steps.push_back(one);
                }
                check(steps.size() == toks.size(), "each prefix ran on its own");
                for (size_t t = 0; t < steps.size() && t < rows.size(); ++t)
                    check(steps[t] == rows[t],
                          ("row " + std::to_string(t) + " of the window picks what the same prefix picks alone")
                              .c_str());
            }
        }
    }

    // --- PromptMoe end-to-end (T > kExpertRows): exercises overlapped router ids D2H, zero-copy VRAM experts,
    //     mixed VRAM + RAM staging (diag_tier_vram), and both staged and ring paths (with multi-chunk ring reuse).
    {
        const std::vector<int32_t> ptoks = {0, 1, 2, 0, 2, 1, 1, 0, 2, 2, 1, 0, 0, 2, 1, 2};
        // EXL3 uses grouped products for every chunk. Native packs must still exercise the MMQ ring.
        const auto& layers = model.pack().experts;
        const bool grouped = std::any_of(layers.begin(), layers.end(), [](const auto& layer) {
            return layer.blob_bytes && basalt::models::glm5next::is_exl3_type(layer.gu_type);
        });
        auto run_prompt = [&](int diag_vram, bool use_ring, std::vector<float>& out, std::vector<float>& out2,
                              bool& saw_ring, bool& closed_ring) {
            basalt::models::glm5next::GlmModel pm;
            basalt::core::LoadPlan pplan;
            std::vector<std::unique_ptr<basalt::model::ModelSession>> pss;
            basalt::model::LoadRequest lr;
            lr.paths = {path};
            if (diag_vram > 0) lr.diag_tier_vram = diag_vram;
            std::string perr;
            if (!pm.plan(lr, pplan, pss).ok() || !basalt::core::Loader{}.run(pplan, perr) ||
                !pm.attach(lr, pss).ok() || pss.empty())
                return false;
            auto* ps = static_cast<basalt::models::glm5next::GlmSession*>(pss[0].get());
            basalt::model::PrefillRequest pre;
            pre.tokens = ptoks.data();
            pre.n_tokens = (int) ptoks.size();
            pre.pos = 0;
            pre.total_tokens = use_ring ? 1024 : 0;
            if (!ps->prefill_chunk(pre).ok()) return false;
            auto* pf = ps->forward(perr);
            if (!pf || (pf->prompt_moe() == nullptr) != grouped) return false;
            saw_ring = !grouped && pf->prompt_moe()->ring_on();
            out.assign((size_t) vocab, 0.f);
            if (!pf->copy_logits(out.data(), perr)) return false;
            if (use_ring) {
                basalt::model::PrefillRequest pre2 = pre;
                pre2.pos = (int64_t) ptoks.size();
                if (!ps->prefill_chunk(pre2).ok()) return false;
                out2.assign((size_t) vocab, 0.f);
                if (!pf->copy_logits(out2.data(), perr)) return false;
                ps->end_prompt();
                closed_ring = grouped || !pf->prompt_moe()->ring_on();
            } else {
                closed_ring = true;
            }
            return true;
        };

        std::vector<float> st_vram, st_mix, rg_vram, rg_mix, rg_vram2, rg_mix2, unused;
        bool sr1 = false, sr2 = false, sr3 = false, sr4 = false;
        bool cr1 = false, cr2 = false, cr3 = false, cr4 = false;
        check(run_prompt(0, false, st_vram, unused, sr1, cr1), "PromptMoe staged all-VRAM runs (T=16)");
        check(run_prompt(8, false, st_mix, unused, sr2, cr2), "PromptMoe staged mixed VRAM/RAM runs (T=16)");
        check(run_prompt(0, true, rg_vram, rg_vram2, sr3, cr3), "PromptMoe ring all-VRAM runs (2x16)");
        check(run_prompt(8, true, rg_mix, rg_mix2, sr4, cr4), "PromptMoe ring mixed VRAM/RAM runs (2x16)");
        check(!sr1 && !sr2 && cr1 && cr2, "short prompt stays on staged path");
        if (grouped)
            check(!sr3 && !sr4, "EXL3 prefill stays on grouped products across chunks");
        else
            check(sr3 && sr4 && cr3 && cr4, "long prompt opens ring for chunks and end_prompt closes it");
        if (st_vram.size() == (size_t) vocab && st_mix.size() == (size_t) vocab &&
            rg_vram.size() == (size_t) vocab && rg_mix.size() == (size_t) vocab) {
            // MMQ stages RAM weights on the GPU. Grouped prefill also uses CPU dots, whose sums round differently.
            auto agree = [&](const std::vector<float>& a, const std::vector<float>& b, bool exact) {
                if (a.size() != (size_t) vocab || b.size() != a.size() || !all_finite(a) || !all_finite(b)) return false;
                if (exact) return std::memcmp(a.data(), b.data(), a.size() * sizeof(float)) == 0;
                double sd = 0.0, sq = 0.0;
                for (size_t i = 0; i < a.size(); ++i) {
                    const double d = (double) a[i] - (double) b[i];
                    sd += d * d;
                    sq += (double) a[i] * (double) a[i];
                }
                const double relative = std::sqrt(sd / std::max(sq, 1e-30));
                std::printf("  grouped prefill: relative L2 %.8g, top tokens %d and %d\n", relative, argmax(a), argmax(b));
                return relative < 1e-5 && argmax(a) == argmax(b);
            };
            check(agree(st_vram, st_mix, !grouped), "short prompt agrees across placements");
            check(agree(rg_vram, rg_mix, !grouped), "long prompt agrees across placements");
            check(agree(rg_vram2, rg_mix2, !grouped), "second chunk agrees across placements");
            check(agree(st_vram, rg_vram, false), "short and long prompt paths agree on T=16 logits");
        }
    }

    // The public start currently owns one slot; a second same-model session exercises the copy contract directly.
    {
        std::string ce;
        auto copy = basalt::models::glm5next::make_session_impl(model, sess->caches().dims(), sess->context(), 1, ce);
        check(copy != nullptr, "a second session of the loaded model allocates");
        const int count = (int) std::min<uint64_t>(17, sess->context() / 2);
        std::vector<int32_t> tokens((size_t) count);
        for (int i = 0; i < count; ++i) tokens[(size_t) i] = i % vocab;
        basalt::model::PrefillRequest p;
        p.tokens = tokens.data();
        p.n_tokens = p.total_tokens = count;
        bool ready = copy && count >= 2 && sess->prefill_chunk(p).ok();
        sess->end_prompt();
        p.n_tokens = p.total_tokens = std::min(3, count);
        ready = ready && copy->prefill_chunk(p).ok();
        if (copy) copy->end_prompt();
        check(ready, "copy source and occupied destination prefill");
        if (ready) {
            basalt::core::RunningState state;
            ready = sess->running_state(count, true, state).ok();
            std::vector<uint8_t> bytes(state.bytes());
            if (!state.head.empty()) std::memcpy(bytes.data(), state.head.data(), state.head.size());
            ready = ready && basalt::core::running_copy_out(state, bytes.data(), ce);
            check(ready, "the source checkpoint saves before copying");
            check(!copy->can_copy_cells_from(*copy, count) && !copy->can_copy_cells_from(*sess, -1) &&
                  !copy->can_copy_cells_from(*sess, count + 1) &&
                  !copy->can_copy_cells_from(*sess, (int64_t) sess->context() + 1), "invalid copy owners and extents are refused");
            std::vector<basalt::core::ConversationKv> beyond;
            check(!sess->save_cells(beyond, count + 1).ok(), "RAM snapshots cannot read mapped but uncomputed cells");
            ready = ready && copy->can_copy_cells_from(*sess, count) && copy->copy_cells_from(*sess, count).ok();
            basalt::core::RunningState to;
            ready = ready && copy->running_state(count, false, to).ok() && to.bytes() == bytes.size() &&
                    basalt::core::running_copy_in(to, bytes.data(), ce) && copy->running_restored(count, bytes.data()).ok();
            check(ready, "positional and running state copy into an occupied session");
            if (ready) {
                std::vector<basalt::core::ConversationKv> a, b;
                check(sess->save_cells(a, count).ok() && copy->save_cells(b, count).ok() && basalt::test::same_cells(a, b),
                      "target and drafter latents and pooled keys copy bit for bit");
                basalt::core::RunningState after;
                bool same_state = copy->running_state(count, true, after).ok();
                std::vector<uint8_t> copied(after.bytes());
                if (!after.head.empty()) std::memcpy(copied.data(), after.head.data(), after.head.size());
                same_state = same_state && basalt::core::running_copy_out(after, copied.data(), ce);
                check(same_state && copied == bytes, "copied recurrent and pending-pool checkpoint bytes are identical");
                check(basalt::test::same_drafts(*sess, *copy, 0, count, ce),
                      "the copied predecessor hidden supports an immediate identical draft");
                const auto restore_at = [&](basalt::model::ModelSession& target) {
                    basalt::core::RunningState restored;
                    return target.running_state(count, false, restored).ok() && restored.bytes() == bytes.size() &&
                           basalt::core::running_copy_in(restored, bytes.data(), ce) &&
                           target.running_restored(count, bytes.data()).ok();
                };
                std::vector<uint8_t> bad = bytes;
                bad[0] = 0;
                check(!copy->running_restored(count, bad.data()).ok(), "an invalid drafter checkpoint is refused");
                check(copy->restore_cells(a, count).ok() && restore_at(*copy) &&
                      basalt::test::same_drafts(*sess, *copy, 0, count, ce),
                      "RAM cells and the saved predecessor restore the immediate draft exactly");
                int32_t anchor = 0, picked[2]{};
                basalt::model::ModelSession* both[] = {sess, copy.get()};
                for (int i = 0; i < 2; ++i) {
                    basalt::model::DecodeRequest d;
                    d.tokens = &anchor;
                    d.n_tokens = 1;
                    d.pos = count;
                    d.next_token = picked + i;
                    check(both[i]->decode_window(d).ok(), "the copied prefix runs its first verifier row");
                    const int kept = 1;
                    check(both[i]->decode_kept(both + i, &kept, 1).ok(), "the verifier row commits");
                }
                check(picked[0] == picked[1], "copied prefix picks the same first token");
                check(basalt::test::same_drafts(*sess, *copy, picked[0], count + 1, ce),
                      "the copied persistent drafter latents produce identical drafts and confidence bits");
                double max_delta = 0;
                check(basalt::model::same_continuation(*sess, *copy, picked[0], count + 1, 8, vocab, ce, true, &max_delta) && max_delta == 0,
                      "copied continuation tokens, logits and full log-softmax probabilities are identical");
                check(copy->can_copy_cells_from(*sess, count) && copy->copy_cells_from(*sess, count).ok() &&
                      restore_at(*sess) && restore_at(*copy) && basalt::test::same_drafts(*sess, *copy, 0, count, ce),
                      "an earlier checkpoint recovers its own predecessor after both sessions advanced");
                check(basalt::model::same_continuation(*sess, *copy, 0, count, 8, vocab, ce, true, &max_delta) && max_delta == 0,
                      "the earlier copied checkpoint continues with identical tokens, logits and probabilities");
            }
        }
        if (!ce.empty()) std::printf("  session copy: %s\n", ce.c_str());
    }
