// src/program/serve/request_restore.cpp - request restore operations.
#include "err_line.hpp"
#include "prefix_anchor.hpp"
#include "prompt_parts.hpp"
#include "request.hpp"

namespace basalt::program::serve {

// ---- where this request starts reading: the live session, or a checkpoint, whose tokens and pictures are
// exactly the start of this prompt - at most n - 1 of them, the last token is always the first window
bool Request::starts_with(std::span<const int32_t> pre, const std::vector<ImgKey>& pre_imgs) {
    const int64_t L = (int64_t) pre.size();
    if (L < 1 || L > n - 1) return false;
    if (!basalt::core::conversation_ids_equal(pre.data(), pre.size(), ids32.data())) return false;
    return runtime_.imgs_below(runtime_.req_imgs, L) == pre_imgs;
}

// Either the held ids are the prompt's first, or they spell the same bytes in other pieces.  The pictures among them are
// then the prompt's first, and the prompt's next one starts after them.
HeldMeet Request::meets(std::span<const int32_t> held, const std::vector<ImgKey>& held_imgs, int64_t& shared) const {
    const std::vector<ImgKey>& imgs = runtime_.req_imgs;
    const HeldMeet m = meet_held(ids32.data(), n, held.data(), (int64_t) held.size(), true,
                                 [this](int32_t id) { return runtime_.token_bytes(id); }, &shared);
    if (!leads_pictures(held_imgs, imgs)) return {};
    if (held_imgs.size() < imgs.size() && m.resume > imgs[held_imgs.size()].start) return {};
    if ((geni || !imgs.empty()) && !respell_keeps_pads(ids32.data(), held.data(), m, !held_imgs.empty(),
                                                       runtime_.o.image_pad_id, runtime_.o.video_pad_id))
        return {};
    // A continuation must keep the reply tokens already drawn, even when the prompt changes length.
    if (m.respelled() && req_reply > 0 && req_reply <= n && m.resume > req_reply) return {};
    return m;
}

// ---- a reply the model wrote in other pieces than the tokenizer cuts it into: the client sends it back unchanged,
// the prompt is tokenized canonically, and the ids stop matching inside the reply. Where a conversation this request
// can continue (the live one or one of its checkpoints, an idle slot's, or one parked in the RAM cache or on disk)
// holds ids that spell exactly the bytes of the prompt's next tokens, ending on a prompt token boundary, the held ids
// stand for those tokens: the request continues them instead of reading the reply again from a checkpoint (and
// leaving a copy of the conversation behind in another slot).  A parked conversation and a fork need it most: the
// cache tiers and the checkpoints match a prompt by ids, so unrespelled they are reached only through a checkpoint
// before the first respelled reply - often just the root.
// Pictures inside the respelled span take the places they have in the held conversation; the ones after it move with the text.
void Request::respell_prompt() {
    if (ppl != nullptr || !runtime_.text_tokenizer_note.empty()) return;
    int64_t first_image = -1;
    if (!runtime_.req_imgs.empty()) {
        first_image = runtime_.req_imgs.front().start;
        for (const ImgKey& img : runtime_.req_imgs) {
            if (img.start < 0 || img.start >= n) return;
            first_image = std::min(first_image, img.start);
        }
    }
    if (geni && first_media_pad(ids32.data(), first_image >= 0 ? first_image : n,
                                runtime_.o.image_pad_id, runtime_.o.video_pad_id) >= 0)
        return;
    std::span<const int32_t> best;
    const std::vector<ImgKey>* best_imgs = nullptr;
    HeldMeet meet;
    const bool has_reply_boundary = req_reply > 0 && req_reply <= n;
    std::string from;
    const int64_t ctx = runtime_.admit_slot >= 0 ? runtime_.slot_context(runtime_.admit_slot) : runtime_.o.max_context;
    long long& want = runtime_.admit_slot >= 0 ? runtime_.admit_max_new : max_new;
    int64_t best_cap = 0;
    int64_t longest_shared = -1;
    HeldMeet left;            // the longest spelling the cells alone left
    std::string left_from;
    // Deferred batch-slot admission has not fixed a cell limit yet; admit_room() backs the grown length after respell.
    const int64_t backed = room_admitted_ ? runtime_.admit_backed : ctx;
    const auto offer = [&](std::span<const int32_t> held, const std::vector<ImgKey>& imgs, const auto& name) {
        if ((int64_t) held.size() <= meet.held) return false;
        int64_t shared;
        const HeldMeet m = meets(held, imgs, shared);
        longest_shared = std::max(longest_shared, shared);
        const RespellRefusal refusal = respell_refusal(m, meet, n, want, ctx, req_clip, backed);
        if (refusal == RespellRefusal::PastCells && m.held > left.held) {
            left = m;
            left_from = name();
        }
        if (refusal != RespellRefusal::Eligible) return false;
        respell_offer(m, n, want, ctx, req_clip, backed, meet, best_cap);   // Eligible past the check above: commits meet and best_cap
        best = held;
        best_imgs = &imgs;
        from = name();
        return true;
    };
    const auto slot_name = [](int slot) {
        return [slot] { return slot < 0 ? std::string("the live conversation") : "slot " + std::to_string(slot); };
    };
    if (runtime_.live_ok && runtime_.adapter_cached == want_adapter)
        offer(runtime_.live, runtime_.live_imgs, slot_name(own_slot));
    // the live chain's checkpoints: a prompt that leaves the conversation at an earlier turn (a client's fork that
    // shares its history up to there) meets one of them, not the live end
    if (runtime_.adapter_cached == want_adapter)
        for (const ConvCheckpoint& c : runtime_.checks)
            offer(c.ids, c.imgs, [&] { return "a checkpoint of " + slot_name(own_slot)(); });
    if (!in_slot && runtime_.slots_share_cells())
        for (int b = 0; b < (int) runtime_.bs.size(); ++b) {
            const BSlot& sl = runtime_.bs[(size_t) b];
            if (b != own_slot && !sl.active && sl.cached && sl.adapter == want_adapter) offer(sl.ids, sl.imgs, slot_name(b));
        }
    // the parked tiers: the RAM cache's entries stay put until the restore below takes one; a stored conversation's
    // ids live under the disk store's lock, so the one that meets the prompt is copied out
    runtime_.conversations->each_live(want_adapter, [&](const std::vector<int32_t>& held, const std::vector<ImgKey>& imgs) {
        offer(held, imgs, [] { return std::string("a conversation parked in RAM"); });
    });
    std::vector<int32_t> stored;
    std::vector<ImgKey> stored_imgs;
    const auto offer_disk = [&](std::span<const int32_t> held, const std::vector<ImgKey>& imgs) {
        if (offer(held, imgs, [] { return std::string("a conversation on disk"); })) {
            stored.assign(held.begin(), held.end());
            stored_imgs = imgs;
            best = stored;
            best_imgs = &stored_imgs;
        }
    };
    if (runtime_.disk.enabled()) runtime_.disk.each_live(want_adapter, offer_disk);
    runtime_.conversations->each_checkpoint(want_adapter, [&](const std::vector<int32_t>& held, const std::vector<ImgKey>& imgs) {
        offer(held, imgs, [] { return std::string("a checkpoint parked in RAM"); });
    });
    if (runtime_.disk.enabled()) runtime_.disk.each_checkpoint(want_adapter, offer_disk);
    if (left.held > meet.held)
        basalt::log::info("basalt serve",
                          "a held spelling of %s was left: the respell grows the prompt to %lld tokens, "
                          "past the %lld the admission backed",
                          left_from.c_str(), (long long) respell_grown(left, n), (long long) backed);
    if (first_token_timing) {
        const char* outcome = !best.empty() ? (meet.exact ? "exact" : "same bytes") :
                              longest_shared < 0 ? "no candidate" : "no eligible continuation";
        basalt::log::info("basalt serve", "prompt continuation: %s, longest shared ID prefix %lld, "
                          "eligible held tokens %lld", outcome, (long long) std::max<int64_t>(0, longest_shared),
                          (long long) meet.held);
    }
    if (best.empty() || !meet.respelled()) return;
    const int64_t grown = respell_grown(meet, n);
    const int64_t delta = grown - n;
    want = best_cap;
    const auto checked = best.first(std::min(best.size(), (size_t) n));
    const int64_t at = std::mismatch(checked.begin(), checked.end(), ids32.begin()).first - checked.begin();
    splice_held(best.data(), meet, ids32.data(), n, ids);
    ids32 = std::vector<int32_t>(ids.begin(), ids.end());
    runtime_.cur = ids;
    if (has_reply_boundary) req_reply += delta;
    std::copy(best_imgs->begin(), best_imgs->end(), runtime_.req_imgs.begin());
    for (size_t i = best_imgs->size(); i < runtime_.req_imgs.size(); ++i) runtime_.req_imgs[i].start += delta;
    place_media();
    basalt::log::info("basalt serve", "prompt kept the ids of %s from token %lld on: the same bytes in other pieces "
                      "(%+lld tokens)", from.c_str(), (long long) at, (long long) delta);
    n = grown;
}

int64_t Request::find_picture_gone() const {
    int64_t at = -1;
    if (runtime_.req_imgs.empty()) return at;
    const auto look = [&](const std::vector<int32_t>& held, const std::vector<ImgKey>& imgs) {
        at = std::max(at, picture_left_out(ids32, runtime_.req_imgs, held, imgs, runtime_.o.turn_token));
    };
    look(runtime_.live, runtime_.live_imgs);
    look(solo_book.live, solo_book.live_imgs);
    for (const BSlot& slot : runtime_.bs)
        if (slot.cached || slot.active) look(slot.ids, slot.imgs);
    runtime_.conversations->each_live(want_adapter, look);
    return at;
}

Flow Request::load_disk(const basalt::core::ConversationStore::Match& m, uint64_t, bool in_files,
                        basalt::core::SavedConversation& out, std::string& error, bool& ok) {
    ok = runtime_.disk.load(m, out, error, in_files ? &incoming_kv : nullptr);
    return Flow::proceed;
}

Flow Request::restore() {
    mark_first_phase(FirstTokenTiming::Other);
    runtime_.ckd_finish();   // a save that a request left behind (an error, a cancel) lands before anything moves
    runtime_.cur = ids;
    // The conversation cache's keys are int32: one narrow view per request, so a parked entry or a checkpoint
    // is matched by one bulk compare over the slice instead of a per-token scan.
    ids32 = std::vector<int32_t>(ids.begin(), ids.end());
    r0 = Clock::now();
    want_adapter = adapter_wanted();
    if (!restore_begin()) {
        emit_err("%s", runtime_.err.c_str());
        return Flow::error;
    }
    mark_first_phase(FirstTokenTiming::Wait);
    // A request for a slot other than 0 reads its prompt in that slot: the request path works on a view of the
    // solo session that carries the slot's state, with the slot's own conversation bookkeeping swapped in
    // for the request (the solo one is put back after it)
    slot_b = runtime_.solo_slot >= 0 ? runtime_.solo_slot : runtime_.admit_slot;
    in_slot = runtime_.slot0_solo() && slot_b > 0;
    solo_req = in_slot && runtime_.solo_slot > 0;   // decoded here, solo-style, on the slot's own state
    batch_first = in_slot && !solo_req;
    runtime_.stats.start(slot_b);   // the slot's figures (BDONE's expert counts, the console's XSLOT) are this request's from here
    runtime_.stats_tick(true);
    runtime_.gaps.request_begin(slot_b < 0 ? 0 : slot_b);   // and so is the gap warning tally of its decode gaps
    select_view();

    solo_moved = false;   // the solo session gave its cells to this request (hold_slot): it holds nothing after
    own_partial = false;
    own_partial_from0 = false;   // the slot holds a read that gave way (BYIELD)
    own_partial_chunk = 0;
    std::vector<int32_t> partial_prompt;
    std::vector<ImgKey> partial_imgs;
    const auto take_partial = [&](BSlot& slot) {
        if (geni && slot.partial && !slot.partial_prompt.empty()) {
            partial_prompt = std::move(slot.partial_prompt);
            partial_imgs = std::move(slot.partial_imgs);
        } else {
            own_partial = slot.partial && (slot.partial_prompt.empty() ||
                                           (slot.partial_prompt == ids32 && slot.partial_imgs == runtime_.req_imgs));
        }
        own_partial_from0 = slot.partial_from0;
        own_partial_chunk = slot.partial_chunk;
    };
    if (in_slot) {
        slot_draft_out();
        solo_book = {std::move(runtime_.live), std::move(runtime_.live_imgs), runtime_.live_ok, runtime_.adapter_cached, std::move(runtime_.checks)};
        runtime_.solo_out = &solo_book;   // idle while this request works in its slot
        slot_swapped = true;
        BSlot& sb = runtime_.bs[(size_t) slot_b];
        runtime_.live.clear();
        runtime_.live_imgs.clear();
        runtime_.checks.clear();
        runtime_.live_ok = false;
        runtime_.adapter_cached = sb.adapter;
        if (sb.cached) {
            runtime_.live = sb.ids;
            runtime_.live_imgs = sb.imgs;
            runtime_.live_ok = runtime_.o.prompt_cache > 0;
            runtime_.checks = std::move(sb.checks);
            if (!slot_draft_in(slot_b)) runtime_.live_ok = false;
            take_partial(sb);
        }
        sb.cached = false;
        sb.end_partial();
        sb.checks.clear();
        if (const Flow flow = slot_bind(); flow != Flow::proceed) return flow;
        slot_bound = true;
    }
    if (!in_slot) runtime_.solo_draft_back(true);   // when a request in another slot ended before it gave them back
    runtime_.solo_busy = !in_slot;
    // slot 0 is the solo session: what an idle slot 0 holds is the live conversation, in place
    if (runtime_.slot0_solo() && !in_slot && !runtime_.bs.empty() && runtime_.bs[0].cached && !runtime_.bs[0].active) {
        BSlot& s0 = runtime_.bs[0];
        take_partial(s0);
        runtime_.live = std::move(s0.ids);
        runtime_.live_imgs = std::move(s0.imgs);
        runtime_.live_ok = runtime_.o.prompt_cache > 0;
        runtime_.adapter_cached = s0.adapter;
        merge_slot_checkpoints(s0.checks, runtime_.checks,
                               [](const int32_t* a, size_t n_ids, const int32_t* b) {
                                   return basalt::core::conversation_ids_equal(a, n_ids, b);
                               });
        s0.cached = false;
        s0.end_partial();
        if (!slot_draft_in(0)) runtime_.live_ok = false;   // the draft K/V with it
    }
    resume = 0;
    from_live = false;
    // the slot this request reads into: its own conversation is `live` already
    own_slot = in_slot ? slot_b : runtime_.slot0_solo() ? 0 : -1;
    // every source checks its own adapter: a parked conversation may hold the wanted one when the live
    // conversation does not
    if (runtime_.o.prompt_cache > 0) {
        respell_prompt();
        picture_gone = find_picture_gone();
    }
    // Compare against the post-respell prompt and media positions so a yielded read before the first image resumes.
    if (!partial_prompt.empty()) own_partial = partial_prompt == ids32 && partial_imgs == runtime_.req_imgs;
    resumed_partial = false;
    resumed_from0 = false;   // a prompt read parked in a slot (BYIELD) that had started at token 0
    resumed_chunk = 0;    // its chunk, if it was read beside decoding slots: its first part's plan
    // A decoding slot's checkpoints are sources too: the K/V before a checkpoint never changes, so requests that
    // share a start (a system prompt, a conversation that goes on in another slot) read it once, whichever slot holds it.
    // Slots with sessions of their own copy only a checkpoint.
    const auto eligible = [&](int slot, const std::vector<int32_t>& ids, const std::vector<ImgKey>& imgs) {
        return starts_with(ids, imgs) && runtime_.slot_copy_possible(slot, (int64_t) ids.size());
    };
    const auto match_slots = [&] {
        // the slots: an idle slot that holds the start of this prompt (the conversation it served last) is a
        // source too - its sessions are copied back below, so only the new part is read
        SlotStart<ConvCheckpoint> from;
        if (runtime_.o.prompt_cache > 0 && runtime_.slots_copy_checkpoints()) {
            from = slot_start(runtime_.bs, own_slot, want_adapter, resume, runtime_.slots_share_cells() && !in_slot, eligible);
            // The solo session's chain is slot 0's conversation, a source for requests in another slot.
            if (in_slot && runtime_.slot0_solo() && solo_book.adapter == want_adapter)
                from = chain_or_slot(from, 0, solo_book.checks, resume, eligible);
        }
        // Do not replace a better local or tiered match. Retain the original checkpoint and root on the new branch.
        slot_source = from.slot;
        slot_tokens = from.tokens;
        slot_ck = from.at;
        slot_chain = from.chain;
    };
    const auto select_sources = [&] {
        resume = 0;
        from_live = false;
        if (runtime_.o.prompt_cache > 0 && want_adapter == runtime_.adapter_cached) {
            // a read given up part-way serves its own request again, not every prompt that starts with it
            if (runtime_.live_ok && starts_with(runtime_.live, runtime_.live_imgs) &&
                runtime_.slot_session(std::max(own_slot, 0)).can_resume((int64_t) runtime_.live.size(), n - 1)) {
                resume = (int64_t) runtime_.live.size();
                from_live = true;
            }
            for (const ConvCheckpoint& c : runtime_.checks)
                if ((int64_t) c.ids.size() > resume && starts_with(c.ids, c.imgs)) {
                    resume = (int64_t) c.ids.size();
                    from_live = false;
                }
        }
        match_slots();
        parked = runtime_.conversations->best(ids32, runtime_.req_imgs, want_adapter);
        in_tokens = parked.tokens;   // where the incoming image continues: the RAM tier's match or the disk's
        in_live = parked.live;
        // the disk tier, when it holds a longer start than every other source: read back cut at its match, after the
        // RAM guard's wait below (the read takes RAM)
        on_disk = runtime_.disk.enabled() ? runtime_.disk.best(ids32.data(), ids32.size(), runtime_.req_imgs, want_adapter)
                           : basalt::core::ConversationStore::Match{};
        from_disk = on_disk.tokens > std::max({resume, slot_tokens, parked.tokens});
    };
    select_sources();
    const bool will_copy_slot = slot_source >= 0 && !from_disk && parked.tokens <= std::max(resume, slot_tokens);
    if (!room_admitted_ && !will_copy_slot) {
        admit_reused_ = std::max({resume, slot_tokens, parked.tokens, on_disk.tokens});
        if (const Flow flow = admit_room(); flow != Flow::proceed) return flow;
        room_admitted_ = true;
        // Admission can park or preempt another slot into the RAM/disk cache, invalidating
        // prior ConversationCache indices, disk matches, and live slot sources.
        select_sources();
    }
    // Parking the outgoing chat can evict the only other text document. Remember just the
    // length of a possible split before it moves. Only ordinary checkpoint lookup can reuse K/V.
    parked_document = -1;
    const bool documents = n > 256 && runtime_.o.prompt_cache_root <= 256 && document_cache_enabled();
    if (documents && std::max(resume, parked.tokens) + 256 < n) {
        const int64_t floor = std::max<int64_t>(256, n - 160);
        runtime_.conversations->each_live(want_adapter, [&](const std::vector<int32_t>& held, const auto& pictures) {
            if (!pictures.empty()) return;
            if ((int64_t) held.size() <= floor || held[(size_t) floor - 1] != ids32[(size_t) floor - 1]) return;
            const int64_t limit = std::min<int64_t>(n, held.size());
            const int64_t same = std::mismatch(held.begin(), held.begin() + limit, ids32.begin()).first - held.begin();
            if (same >= floor && same < limit) parked_document = std::max(parked_document, same);
        });
    }

    incoming_lent = false;
    incoming_since = basalt::core::conversation_monotonic_ns();
    if (!from_disk && parked.tokens > std::max(resume, slot_tokens)) {
        incoming_lent = runtime_.conversations->keep_after_restore(parked, runtime_.bs.size());
        runtime_.conversations->note_hit(parked.index);
        incoming.emplace(runtime_.conversations->take(parked.index));
    }
    // RAM below the guard's floor (another program's peak): shed (after the conversation this request
    // continues is taken out of the cache), then let it come back before the request starts; a STOP ends the
    // wait, and the request then ends as cancelled.  A request that only continues the live conversation by a
    // few tokens (the server's wrap-up after a thinking budget) is part of a reply already streaming: no wait.
    // RAM that stayed low through a whole wait sits there (the machine's steady state): the requests after it start
    // at once, until the guard reads RAM back above its floor.
    mark_first_phase(FirstTokenTiming::Match);
    basalt::platform::RamLevel ram_at_start = basalt::platform::ram_guard_level();
    if (ram_at_start == basalt::platform::RamLevel::Ok) runtime_.ram_low_steady = false;
    if (!runtime_.batch_on() && (ram_at_start != basalt::platform::RamLevel::Ok || basalt::platform::ram_guard_commit_low())) {
        if (from_disk) runtime_.disk.touch(on_disk);   // shedding can spill other conversations to disk
        runtime_.shed_if_low();
        ram_at_start = basalt::platform::ram_guard_level();
        if (ram_at_start == basalt::platform::RamLevel::Ok) runtime_.ram_low_steady = false;
    }
    if (!runtime_.batch_on() && ram_at_start != basalt::platform::RamLevel::Ok) {
        if (runtime_.ram_low_steady) {
            uint64_t avail = 0, floor = 0;
            bool commit = false;
            (void) basalt::platform::ram_guard_level(&avail, &floor, nullptr, nullptr, &commit);
            basalt::log::info("basalt serve", "%s, as through the last wait: the request starts without waiting",
                              basalt::platform::ram_low_text(avail, floor, commit).c_str());
        } else if (!basalt::platform::ram_continues_live(from_live && !incoming && !from_disk && slot_source < 0,
                                                          n - resume)) {
            uint64_t avail = 0, floor = 0;
            bool commit = false;
            (void) basalt::platform::ram_guard_level(&avail, &floor, nullptr, nullptr, &commit);
            basalt::log::info("basalt serve", "%s: the request waits up to %llu s",
                              basalt::platform::ram_low_text(avail, floor, commit).c_str(),
                              (unsigned long long) (basalt::platform::kRamAdmitWaitMs / 1000));
            basalt::core::progress_at("RAM wait");
            const auto w0 = Clock::now();
            auto waited = [&] {
                return (uint64_t) std::chrono::duration_cast<std::chrono::milliseconds>(Clock::now() - w0).count();
            };
            while (!runtime_.stop_req.load() && !runtime_.stdin_lost.load() &&
                   basalt::platform::ram_admit_waits(basalt::platform::ram_guard_level(), waited())) {
                std::this_thread::sleep_for(std::chrono::milliseconds(100));
                basalt::core::progress_beat();
            }
            // a STOP during the wait ends the request here, before anything moves for it: the conversation it
            // would continue goes back to the cache, the live one stays as it is (a batch slot's request ends
            // in its prompt read, which hands the slot back)
            if ((runtime_.stop_req.load() || runtime_.stdin_lost.load()) && !in_slot && runtime_.admit_slot < 0) {
                if (incoming_lent) return_incoming();
                else if (incoming && incoming->from_slot) runtime_.conversations->put_slot(std::move(*incoming), runtime_.park_slots());
                else if (incoming) (void) runtime_.conversations->put(std::move(*incoming));
                runtime_.store_spilled();
                drop_incoming();
                runtime_.release_park_heap();
                basalt::log::info("basalt serve", "RAM wait: the request was stopped after %.1f s",
                                  waited() / 1000.0);
                basalt::log::info("basalt serve", "prompt %lld tokens = 0 reused + 0 of %lld read in 0 ms "
                                  "(0.0 tok/s), net read in 0 ms (0.0 tok/s), 0 generated in 0 ms (0.0 tok/s), "
                                  "drafts accepted 0 of 0, %zu checkpoints (cancelled)",
                                  (long long) n, (long long) n, runtime_.checks.size());
                std::printf("DONE 0 %lld 0.0 0.0 cancel 0 0 0 0 0 0 0 0.0 0 0 0 0.0\n", (long long) n);
                std::fflush(stdout);
                return Flow::next;
            }
            const basalt::platform::RamLevel level =
                basalt::platform::ram_guard_level(&avail, &floor, nullptr, nullptr, &commit);
            if (level == basalt::platform::RamLevel::Ok)
                basalt::log::info("basalt serve", "RAM back after %.1f s (%llu MiB free): the request starts",
                                  waited() / 1000.0, (unsigned long long) (avail >> 20));
            else if (!runtime_.stop_req.load() && !runtime_.stdin_lost.load()) {
                runtime_.ram_low_steady = true;
                basalt::log::warn("basalt serve", "%s, still after %.1f s: the request starts, and the next ones start "
                                  "without waiting while it stays low",
                                  basalt::platform::ram_low_text(avail, floor, commit).c_str(), waited() / 1000.0);
            }
            basalt::core::progress_at("request");
        }
    }
    mark_first_phase(FirstTokenTiming::Ram);
    const auto read_disk = [&]() -> Flow {
        // The read is part of the restore: the `CONV restored_ms` figure, and the server's restore seconds, start here
        // rather than after the file has been read, or a restore from disk looks as quick as one from RAM.
        restore_t0 = Clock::now();
        uint64_t need = runtime_.disk.load_bytes(on_disk);
        // the image is held only until its cells are on the card: the RAM guard's floor, as for a park to disk. The same
        // floor admits the read that leaves the K/V in its files, which holds less still.
        const basalt::core::ConversationFloor floor = runtime_.guard_park_floor();
        const auto t0 = Clock::now();
        basalt::core::SavedConversation image;
        std::string de;
        basalt::core::Admission why;
        bool admitted = runtime_.capture_admit_reclaiming(need, floor, "a disk read", &why);
        if (!admitted && why.check != basalt::core::AdmitCheck::NoTelemetry && runtime_.conversations &&
            (runtime_.conversations->retained_bytes() > 0 || runtime_.conversations->prefault_bytes() > 0)) {
            runtime_.conversations->limit_reuse(0);
            runtime_.shed_park_pool();
            admitted = runtime_.capture_admit_reclaiming(need, floor, "a disk read", &why);
        }
        const bool in_files = disk_kv_in_files(admitted);
        const int64_t wanted = on_disk.tokens;
        if (in_files) {   // only the running states come to RAM
            need = runtime_.disk.load_bytes(on_disk, false);
            runtime_.disk.touch(on_disk);   // the writes that make room for it evict it last
            admitted = runtime_.admit_streamed(need, floor, &why);
            // what left RAM for it went into the disk tier's index: the match is looked up again
            on_disk = runtime_.disk.best(ids32.data(), ids32.size(), runtime_.req_imgs, want_adapter);
            admitted = admitted && on_disk.tokens == wanted;
        }
        bool loaded = false;
        if (admitted)
            if (const Flow flow = load_disk(on_disk, need, in_files, image, de, loaded); flow != Flow::proceed) return flow;
        if (!admitted) {
            basalt::log::warn("basalt serve", "conversation cache: %lld tokens on disk not read: %s", (long long) wanted,
                              why ? "the match left the disk tier while RAM was made for it"
                                  : basalt::core::conversation_refusal(why).c_str());
        } else if (!loaded) {
            incoming_kv.reset();
            basalt::log::warn("basalt serve", "conversation cache: reading from disk failed (%s); the file is "
                              "dropped", de.c_str());
        } else {
            const double ms = std::chrono::duration<double, std::milli>(Clock::now() - t0).count();
            if (incoming_kv) {
                uint64_t kv_bytes = 0;
                for (size_t i = 0; i < incoming_kv->layers(); ++i)
                    for (int b = 0; b < 5; ++b) kv_bytes += incoming_kv->bytes(i, b);
                basalt::log::info("basalt serve", "conversation cache: read %lld tokens from disk in %.1f ms "
                                  "(%.2f GB of running state; %.2f GB of K/V go from the files into the session at "
                                  "the restore)", (long long) on_disk.tokens, ms, (double) image.bytes() / 1e9,
                                  (double) kv_bytes / 1e9);
            } else {
                basalt::log::info("basalt serve", "conversation cache: read %lld tokens from disk in %.1f ms "
                                  "(%.2f GB of state)", (long long) on_disk.tokens, ms, (double) image.bytes() / 1e9);
            }
            incoming.emplace(std::move(image));
            in_tokens = on_disk.tokens;
            in_live = true;
        }
        if (!incoming) {   // not read: the RAM tier's match, when the shed left one
            const auto again = runtime_.conversations->best(ids32, runtime_.req_imgs, want_adapter);
            if (again.tokens > std::max(resume, slot_tokens)) {
                incoming_lent = runtime_.conversations->keep_after_restore(again, runtime_.bs.size());
                runtime_.conversations->note_hit(again.index);
                incoming.emplace(runtime_.conversations->take(again.index));
                in_tokens = again.tokens;
                in_live = again.live;
            }
        }
        return Flow::proceed;
    };
    if (from_disk)
        if (const Flow flow = read_disk(); flow != Flow::proceed) return flow;
    mark_first_phase(FirstTokenTiming::Disk);
    if (incoming) slot_source = -1;
    // a read that gave way in this slot, the same request again: on with it as if it had not stopped
    if (own_partial && from_live && !incoming && slot_source < 0) {
        resumed_partial = true;
        resumed_from0 = own_partial_from0;
        resumed_chunk = own_partial_chunk;
    }
    // Reject the entire image before parking/overwriting the outgoing
    // state. Invalid entries can safely fall back to its existing prefix.
    validate_incoming();
    mark_first_phase(FirstTokenTiming::Other);
    // Preserve the outgoing branch before any checkpoint rewind, reset,
    // or incoming restore overwrites the positional state it requires.
    if (const Flow flow = make_room(); flow != Flow::proceed) return flow;
    const bool untiered = runtime_.bs.size() == 1 && !runtime_.conversations->enabled() && !runtime_.disk.enabled();
    const bool skip_untiered = untiered && incoming && runtime_.live_ok && incoming->adapter == runtime_.adapter_cached &&
        basalt::core::untiered_shares_turn(runtime_.checks, incoming->checkpoints, ids32, runtime_.req_imgs, in_tokens);
    // Three or four documents can cycle through one live and one parked slot
    // without ever hitting. Defer eviction only on a clean miss with the same system prefix.
    bool keep_document = false;
    // Two short branches of the same large system document are already resident.
    // Keep one parked across a bounded run of independent questions. Normal
    // prefix matching and mount still decide every token of reuse.
    if (untiered && !incoming && !from_live && !resumed_partial && !resumed_from0 && slot_source < 0 &&
        documents && runtime_.live_ok && runtime_.adapter_cached == want_adapter && runtime_.o.prompt_cache >= 6 &&
        runtime_.o.reply_role_token < 0 && resume >= 65536 && resume <= 262144 && n > resume && n - resume <= 1024 &&
        parked.tokens == resume && !parked.live && ram_at_start == basalt::platform::RamLevel::Ok && !runtime_.halted() &&
        runtime_.o.turn_token >= 0 && ids32[(size_t) resume] == runtime_.o.turn_token &&
        root_boundary(ids, n - 1, runtime_.o.turn_token, -1, 256, runtime_.o.system_role_token) == resume) {
        const auto branch = [&](const auto& seq) {
            return (int64_t) seq.size() > resume && (int64_t) seq.size() <= resume + 1280 &&
                   seq[(size_t) resume] == runtime_.o.turn_token &&
                   std::equal(ids32.begin(), ids32.begin() + resume, seq.begin());
        };
        if (branch(runtime_.live)) {
            // Once all three histories have only one user turn past the same
            // system prompt, refresh every eighth question. Multi-turn traffic
            // retains the shorter rotation so older replies can be recovered.
            const auto solo = [&](const auto& seq) {
                return std::find(seq.begin() + resume + 1, seq.end(), runtime_.o.turn_token) == seq.end();
            };
            const bool single = solo(ids32) && solo(runtime_.live);
            keep_document = runtime_.conversations->defer_untiered_park(single ? 7 : 2, [&](const auto& img) {
                return img.adapter == want_adapter && img.live.imgs.empty() && branch(img.live.ids) &&
                       (img.park_deferrals < 2 || solo(img.live.ids));
            });
        }
    }
    if (!keep_document && untiered && !incoming && !from_live && !resumed_partial && !resumed_from0 && slot_source < 0 &&
        documents && runtime_.live_ok && runtime_.adapter_cached == want_adapter && runtime_.o.prompt_cache >= 4 &&
        runtime_.o.reply_role_token < 0 && (resume == 0 || resume >= 256) && parked.tokens == resume && !parked.live &&
        ram_at_start == basalt::platform::RamLevel::Ok && !runtime_.halted() &&
        document_question(ids32, n - 1, runtime_.o.turn_token,
                          [this](int32_t id) { return runtime_.token_bytes(id); }, resume, false) > 0) {
        // document_question found a unique first turn marker. For short systems the
        // document split is itself the root, and no system checkpoint is available.
        const auto first = std::find(ids32.begin(), ids32.end(), runtime_.o.turn_token) - ids32.begin();
        const auto distinct = [&](const auto& a, const auto& b) {
            return !std::equal(a.begin() + first, a.begin() + first + 256, b.begin() + first);
        };
        const auto document = [&](const auto& seq, const auto& checks) {
            if ((!resume && first >= 256) || (int64_t) seq.size() < first + 384 || seq.size() > 8448 ||
                checks.size() != (resume ? 3u : 2u) || seq[(size_t) first] != runtime_.o.turn_token ||
                !std::equal(ids32.begin(), ids32.begin() + first, seq.begin()) || !distinct(seq, ids32)) return false;
            int64_t root = 0, middle = 0, anchor = 0;
            for (const auto& c : checks) {
                if (c.source == ConvCheckpoint::kRoot) root = (int64_t) c.ids.size();
                if (c.source == ConvCheckpoint::kTurnEnd) (c.anchor ? anchor : middle) = (int64_t) c.ids.size();
            }
            if (!resume) {
                if (middle || !root) return false;
                middle = root;
            } else if (root != resume) return false;
            if (middle < first + 384 || anchor < middle + 4 || anchor > middle + 64 ||
                anchor >= (int64_t) seq.size() || (int64_t) seq.size() > anchor + 256) return false;
            const auto last = runtime_.token_bytes(seq[(size_t) middle - 1]);
            return !last.empty() && last.back() == '\n';
        };
        if (document(runtime_.live, runtime_.checks))
            keep_document = runtime_.conversations->defer_untiered_park(2, [&](const auto& img) {
                return img.adapter == want_adapter && img.live.imgs.empty() && document(img.live.ids, img.checkpoints) &&
                       distinct(img.live.ids, runtime_.live);
            });
    }
    if (!keep_document && !skip_untiered && (!from_live || incoming || slot_source >= 0) &&
        !runtime_.park_current(incoming ? incoming->charge() : basalt::core::ConversationCharge{},
                               incoming || slot_source >= 0 ? 0 : resume)) {
        emit_err("%s", runtime_.err.c_str());
        return Flow::error;
    }
    mark_first_phase(FirstTokenTiming::Park);
    if (slot_source >= 0) {
        // Windows beside an outgoing disk write may replace or evict the selected checkpoint.
        runtime_.ckd_finish();
        match_slots();
    }
    while (slot_source >= 0) {
        const auto t0 = Clock::now();
        bool held = true;
        if (slot_ck != nullptr) {   // a window beside the park may have moved or dropped its chain's checkpoints
            const std::vector<ConvCheckpoint>& chain = slot_chain != nullptr ? *slot_chain : runtime_.bs[(size_t) slot_source].checks;
            const auto ck = std::find_if(chain.begin(), chain.end(), [&](const ConvCheckpoint& c) {
                return (int64_t) c.ids.size() == slot_tokens && starts_with(c.ids, c.imgs);
            });
            held = ck != chain.end();
            slot_ck = held ? &*ck : nullptr;
            if (!held) runtime_.err = "its checkpoint is gone";
        }
        const BSlot& source = runtime_.bs[(size_t) slot_source];
        const bool copied_tail = held && slot_ck && slot_chain == &source.checks && !geni && ppl == nullptr && runtime_.req_imgs.empty() &&
                      idle_tail(source, slot_source, slot_tokens, ids32, runtime_.idle_copy_limit(), eligible);
        if (!held || !runtime_.copy_from_slot(slot_source, copied_tail ? nullptr : slot_ck, runtime_.err)) {
            // the main session may be half written: read this prompt from the start, unless the room below lets it be copied
            const std::string why = std::move(runtime_.err);
            const int failed = slot_source;
            runtime_.err.clear();
            runtime_.slot_held = SlotHeld{};
            runtime_.live.clear();
            runtime_.live_imgs.clear();
            runtime_.live_ok = false;
            runtime_.checks.clear();
            resume = 0;
            from_live = false;
            // The copy came before the admission, which may find it room: idle conversations leave VRAM (the source too, and
            // is then read back from RAM or disk), or the request waits. One more try then, from wherever the start is held now.
            const bool was_admitted = room_admitted_;
            if (!was_admitted) {
                runtime_.slot_session(slot_b).kv_trim(0);
                runtime_.park_keep = -1;
                admit_reused_ = slot_tokens;
                if (const Flow flow = admit_room(); flow != Flow::proceed) return flow;
                room_admitted_ = true;
                select_sources();
                if (from_disk) {
                    if (const Flow flow = read_disk(); flow != Flow::proceed) return flow;
                } else if (parked.tokens > std::max(resume, slot_tokens)) {
                    incoming_lent = runtime_.conversations->keep_after_restore(parked, runtime_.bs.size());
                    runtime_.conversations->note_hit(parked.index);
                    incoming.emplace(runtime_.conversations->take(parked.index));
                }
                if (incoming) {
                    slot_source = -1;
                    validate_incoming();
                }
                if (incoming || slot_source >= 0) {
                    basalt::log::info("basalt batch", "copying slot %d failed (%s); room was made, trying again", failed, why.c_str());
                    continue;
                }
            }
            basalt::log::warn("basalt batch", "restoring slot %d failed (%s); reading the prompt", failed, why.c_str());
            // After a copy that failed once admitted, re-verify the KV backing (and fail closed if it left an arena unusable).
            room_admitted_ = !was_admitted;
        } else {
            runtime_.checks.clear();   // the main session's checkpoints were of the conversation it held before
            runtime_.adapter_cached = want_adapter;   // ... and so was its adapter: the source was read with this one
            // its cells now hold the slot's conversation, not the retained buffers'
            runtime_.conversations->limit_reuse(0, &runtime_.slot_session(std::max(slot_b, 0)));
            // a read that gave way, the same request again (into its own slot): on with it - its segments and
            // checkpoints as if it had not stopped
            if (slot_ck == nullptr && runtime_.bs[(size_t) slot_source].partial && runtime_.admit_slot == slot_source) {
                resumed_from0 = runtime_.bs[(size_t) slot_source].partial_from0;
                resumed_chunk = runtime_.bs[(size_t) slot_source].partial_chunk;
                runtime_.checks = share_chain(runtime_.bs[(size_t) slot_source].checks);
                runtime_.bs[(size_t) slot_source].end_partial();
            }
            // the slot's root comes along (slot_root_checkpoint), ahead of the point the resume starts at; a read
            // that gave way, above, brought the slot's whole chain already.  When resuming the slot's full live
            // conversation (`slot_ck == nullptr`), also bring its retained turn checkpoints so the previous turn end
            // is not wiped by `sl = BSlot{}` before `select_slot_checkpoints` runs at admission finish.
            if (runtime_.checks.empty()) {
                const BSlot& src = runtime_.bs[(size_t) slot_source];
                const std::vector<ConvCheckpoint>& chain = slot_chain != nullptr ? *slot_chain : src.checks;
                const auto& ref_ids = slot_ck != nullptr ? slot_ck->ids : src.ids;
                const auto& ref_imgs = slot_ck != nullptr ? slot_ck->imgs : src.imgs;
                const size_t root = slot_root_checkpoint(
                    chain, slot_ck, ref_ids, ref_imgs,
                    [this](const std::vector<ImgKey>& m, int64_t l) { return runtime_.imgs_below(m, l); },
                    [](const int32_t* a, size_t n_ids, const int32_t* b) {
                        return basalt::core::conversation_ids_equal(a, n_ids, b);
                    });
                if (root < chain.size()) {
                    runtime_.checks.push_back(chain[root]);
                    runtime_.checks.back().used = ++runtime_.check_clock;
                }
                if (slot_ck == nullptr) {
                    std::vector<size_t> extra;
                    for (size_t i = 0; i < chain.size(); ++i) {
                        if (i == root) continue;
                        const ConvCheckpoint& c = chain[i];
                        if (c.ids.empty() || c.ids.size() >= ref_ids.size()) continue;
                        if (!basalt::core::conversation_ids_equal(c.ids.data(), c.ids.size(), ref_ids.data())) continue;
                        if (c.imgs != runtime_.imgs_below(ref_imgs, (int64_t) c.ids.size())) continue;
                        extra.push_back(i);
                    }
                    std::stable_sort(extra.begin(), extra.end(),
                                     [&](size_t a, size_t b) { return chain[a].ids.size() < chain[b].ids.size(); });
                    for (const size_t i : extra) {
                        runtime_.checks.push_back(chain[i]);
                        runtime_.checks.back().used = ++runtime_.check_clock;
                    }
                }
            }
            if (slot_ck != nullptr) {
                runtime_.live = slot_ck->ids;
                runtime_.checks.push_back(*slot_ck);   // the main session's chain has it now
                runtime_.checks.back().used = ++runtime_.check_clock;
            } else {
                runtime_.live = runtime_.bs[(size_t) slot_source].ids;
            }
            if (copied_tail) {
                runtime_.live = source.ids;
                slot_tokens = (int64_t) source.ids.size();
            }
            runtime_.live_imgs = slot_ck != nullptr ? slot_ck->imgs : runtime_.bs[(size_t) slot_source].imgs;
            resume = slot_tokens;
            from_live = true;
            basalt::log::info("basalt batch", "slot %d gave back %lld tokens of this conversation (%s) in "
                         "%.1f ms", slot_source, (long long) slot_tokens,
                         slot_ck != nullptr && !copied_tail ? "its turn checkpoint" : "all it holds",
                         std::chrono::duration<double, std::milli>(Clock::now() - t0).count());
        }
        break;
    }
    runtime_.park_keep = -1;
    if (!room_admitted_) {
        admit_reused_ = resume;
        if (const Flow flow = admit_room(); flow != Flow::proceed) {
            if (slot_source >= 0) {
                runtime_.slot_session(slot_b).kv_trim(0);
                runtime_.live.clear();
                runtime_.live_imgs.clear();
                runtime_.live_ok = false;
                runtime_.checks.clear();
                resume = 0;
                from_live = false;
            }
            return flow;
        }
        room_admitted_ = true;
    }
    // already set when a disk tier was read: that read is part of what the restore's time covers
    if (restore_t0.time_since_epoch().count() == 0) restore_t0 = Clock::now();
    if (incoming) {
        if (const Flow flow = restore_image(); flow != Flow::proceed) return flow;
    }
    if (incoming && incoming_lent) {
        // another conversation that shares this prompt's start: the request shares the checkpoints up to
        // where it leaves (of the strides the one it resumes at), and the conversation goes back to the cache if it has room
        runtime_.live = incoming->live.ids;
        runtime_.live_imgs = incoming->live.imgs;
        runtime_.checks.clear();
        for (const ConvCheckpoint& c : incoming->checkpoints)
            if (is_stride(c) ? (int64_t) c.ids.size() == in_tokens : (int64_t) c.ids.size() <= in_tokens) runtime_.checks.push_back(c);
        runtime_.adapter_cached = incoming->adapter;
        resume = in_tokens;
        from_live = in_live;
        lend_image();
        return_incoming();
    } else if (incoming) {
        runtime_.live = std::move(incoming->live.ids);
        runtime_.live_imgs = std::move(incoming->live.imgs);
        adopt_checkpoints();
        runtime_.adapter_cached = incoming->adapter;
        resume = in_tokens;
        from_live = in_live;
        retain_image();
        if (incoming->recycle_segments)
            runtime_.conversations->recycle_slot(std::move(*incoming),
                runtime_.park_recycle_limit(runtime_.park_prefault_segments((int64_t) runtime_.live.size())));
    }
    if (incoming) {
        drop_incoming();   // its running state and checkpoints are in the session now
        const double restore_ms = std::chrono::duration<double, std::milli>(Clock::now() - restore_t0).count();
        basalt::log::info("basalt serve", "conversation cache: restored %lld tokens (%s) in %.1f ms; parked=%zu bytes=%zu",
                     (long long) resume, from_live ? "live" : "checkpoint", restore_ms,
                     runtime_.conversations->size(), runtime_.conversations->bytes());
        runtime_.report_conversations((long long) resume, restore_ms);
    }
    runtime_.release_park_heap();
    runtime_.ckd_finish();
    if (want_adapter != runtime_.adapter_cached) {
        runtime_.live_ok = false;
        runtime_.checks.clear();
        runtime_.adapter_cached = want_adapter;
    }
    set_adapter(want_adapter);
    // this request rewrites every cell from `resume` on, so a checkpoint past it (or not on this prompt's
    // path) no longer has its cells; the ones kept are prefixes of both the old tokens and the new
    runtime_.checks.erase(std::remove_if(runtime_.checks.begin(), runtime_.checks.end(), [&](const ConvCheckpoint& c) {
                     return (int64_t) c.ids.size() > resume || !starts_with(c.ids, c.imgs);
                 }), runtime_.checks.end());
    runtime_.live_ok = false;   // until this request has finished, the session is in between
    if (resume > 0 && !from_live) {
        ConvCheckpoint* c = nullptr;
        for (ConvCheckpoint& k : runtime_.checks) if ((int64_t) k.ids.size() == resume) c = &k;
        if (c != nullptr) c->used = ++runtime_.check_clock;   // mounting through it is the use LRU counts
        if (c == nullptr || !checkpoint_mount(*c)) {
            // Nothing mounts at the resume point: no checkpoint was taken at that extent - which is what a match that
            // leaves the conversation it matched part-way (a shared-start one, or a client that rewrote its own
            // history) resumes at - or the pool recycled the checkpoint and its bytes are gone.  The request then
            // reads its prompt from the start: a cache miss costs a re-read, and treating it as an engine error took
            // the process down with every other conversation on the box.  request_finish.cpp drops a prefix the same
            // way when a stopped prompt's checkpoint will not mount.
            basalt::log::warn("basalt serve", "conversation cache: no running state to mount at %lld tokens (%s); "
                              "reading the prompt from the start", (long long) resume,
                              c == nullptr ? "no checkpoint at that extent" : runtime_.err.c_str());
            runtime_.err.clear();
            runtime_.live.clear();
            runtime_.live_imgs.clear();
            runtime_.live_ok = false;
            runtime_.checks.clear();
            resume = 0;
            from_live = false;
            // Re-verify admitted KV backing (and fail closed if a failed mount trimmed or poisoned an arena).
            admit_reused_ = 0;
            if (const Flow flow = admit_room(); flow != Flow::proceed) return flow;
        }
    }
    if (resume == 0) {
        if (!session_reset()) return Flow::error;
        runtime_.checks.clear();
    }
    runtime_.trim_check_pool(/*strides_only=*/true);   // the copies a slot or a parked conversation gave count too
    draft_begin();
    mark_first_phase(FirstTokenTiming::Restore);
    // a request that continues the conversation it found exactly (tool calls: the client sends every reply back as it
    // came, reasoning and all) leaves the anchor where the run began; any other starts a run at its own turn end
    turn_anchor = !from_live || resume == 0 || (slot_source >= 0 && slot_ck != nullptr);
    read_from = resume;
    drop_stale_reuse();   // another session may have overwritten the cells since
    runtime_.conversations->limit_reuse(read_from, &runtime_.slot_session(std::max(slot_b, 0)));
    runtime_.pp_total = n;
    runtime_.pp_from = read_from;
    runtime_.pp_reached = read_from;
    runtime_.pp_t0 = r0;
    prompt_parts_reset();
    // the cells past this request's room hold nothing it reads (the outgoing conversation is parked by now):
    // a longer one before it gives them back to the expert cache
    mark_first_phase(FirstTokenTiming::Other);
    if (!release_room()) {
        emit_err("%s", runtime_.err.c_str());
        return Flow::error;
    }
    mark_first_phase(FirstTokenTiming::Kv);
    const long long eff_cap = runtime_.admit_slot >= 0 ? runtime_.admit_max_new : (long long) max_new;
    read_t0 = Clock::now();   // the net prompt read runs from here: the RESUME says the read starts
    std::printf("RESUME %lld %lld %lld\n", (long long) resume, (long long) n, eff_cap);   // reused, effective prompt, effective cap
    basalt::core::progress_at("reading the prompt, from token", read_from);
    std::fflush(stdout);

    return Flow::proceed;
}

}  // namespace basalt::program::serve
