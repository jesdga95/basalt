// src/program/serve/session_park.cpp - the session server's idle conversations: which leave VRAM, and their way to the
// disk tier.
#include "park_checkpoints.hpp"
#include "park_due.hpp"
#include "session_runtime.hpp"

namespace basalt::program::serve {

size_t SessionRuntime::spill_to_disk(bool at_exit, size_t limit) {
    ckd_finish();   // a turn checkpoint's state may still be on its way to the host
    size_t written = 0;
    if (at_exit)
        while (conversations->size() > 0) {
            basalt::core::SavedConversation s = conversations->take(conversations->size() - 1);
            if (!s.cache_salt.empty() || s.swa_sparse || !s.stage_images.empty()) continue;
            if (disk_has(s.live.ids, s.live.imgs, s.checkpoints, s.adapter)) continue;
            disk.flush();   // each alone in the writer's queue, so none is lost to the ones ahead of it
            const uint64_t cap = disk_queue_cap();
            if (s.bytes() > cap && park_mode_route() != ParkModeRoute::Image) {
                // The session has released its cells. Read the park's buffers directly without queueing the image.
                std::string se;
                if (disk.write(basalt::core::conversation_image_source(s), se)) ++written;
                else basalt::log::warn("basalt serve", "conversation cache: not written to disk (%s)", se.c_str());
            } else if (disk.put(std::move(s), cap)) ++written;
        }
    const auto floor = basalt::core::ConversationFloor::combine(
        basalt::core::ConversationFloor::exact((uint64_t) o.conversation_cache_min_free_mib << 20), disk_floor);
    const auto spill = [&](const std::vector<int32_t>& ids, const std::vector<ImgKey>& imgs, const std::vector<ConvCheckpoint>& cks, uint64_t adapter) {
        if (at_exit) disk.flush();   // one image in RAM at a time
        const int64_t positions = (int64_t) ids.size();
        const uint64_t base = session().running_bytes() + session().cells_bytes(positions) +
                              ids.size() * sizeof(int32_t) + imgs.size() * sizeof(ImgKey);
        const auto chain = park_checkpoint_bytes(cks);
        const uint64_t snapshot = base + chain.image, allocation = base + chain.allocation;
        const uint64_t cap = disk_queue_cap();
        const auto write_from_session = [&](bool* refused_out) {
            const auto t0 = Clock::now();
            std::string se;
            bool refused_before = false;
            const bool stored = write_streamed(ids, imgs, cks, adapter, guard_park_floor(),
                                               "disk write", se, true, nullptr, &refused_before);
            if (refused_out != nullptr) *refused_out = refused_before;
            if (stored) {
                // between requests the caller goes on while one was written: only what it will not find to write again
                if (at_exit || disk_has(ids, imgs, cks, adapter)) ++written;
                if (!at_exit)
                    basalt::log::info("basalt serve", "conversation cache: %zu tokens to disk between requests "
                                      "(written from the session in %.0f ms)", ids.size(),
                                      std::chrono::duration<double, std::milli>(Clock::now() - t0).count());
            }
            return stored;
        };
        // Over the writer's queue cap, short on RAM, or --conversation-cache-park-mode stream: written from the
        // session, with no image of it in RAM; the writer's queue holds none of it, so its cap does not apply
        // (write_streamed asks the disk tier whether it takes it)
        const bool stream_tried = chosen_park_route(session().streams_cells(), snapshot > cap,
                                                    capture_admit(allocation, floor)) ==
                                  basalt::program::serve::ParkRoute::Stream;
        if (stream_tried) {
            bool refused_before = false;
            const bool stored = write_from_session(&refused_before);
            if (stored || !basalt::program::serve::park_asks_other_route(stored, refused_before)) return;
            // refused before it began: the image route below is the one the routes of auto would have offered
        }
        if (!disk.fits(snapshot, cap)) return;   // no copy the writer drops
        if (!disk.takes(snapshot, cap)) return;   // nor one its queue refuses now (the next idle spell asks again)
        if (!admit_parking(allocation, floor, "disk write", ids.size(), snapshot)) return;
        basalt::core::SavedConversation image;
        std::string se;
        if (!capture(image, ids, imgs, cks, adapter, se)) {
            basalt::log::warn("basalt serve", "conversation cache: not written to disk (%s)", se.c_str());
            return;
        }
        if (basalt::program::serve::spill_streams_after_capture(
                park_mode_route(), session().streams_cells(), stream_tried, image.bytes(), cap)) {
            image = {};
            write_from_session(nullptr);
            return;
        }
        if (disk.put(std::move(image), cap)) ++written;
    };
    const int active = active_;
    const bool slot0_cached = o.batch > 0 && !bs.empty() && bs[0].cached;
    if (live_ok && !live.empty() && !slot0_cached && cache_salt.empty() && !swa_sparse &&
        !disk_has(live, live_imgs, checks, adapter_cached)) {
        set_active(0);
        spill(live, live_imgs, checks, adapter_cached);
    }
    for (int b = 0; b < (int) bs.size() && written < limit; ++b) {
        BSlot& sl = bs[(size_t) b];
        if (!sl.cached || sl.active || sl.partial || !sl.cache_salt.empty() || sl.swa_sparse ||
            disk_has(sl.ids, sl.imgs, sl.checks, sl.adapter)) continue;
        set_active(b);
        spill(sl.ids, sl.imgs, sl.checks, sl.adapter);
    }
    set_active(active);
    if (at_exit) disk.flush();
    // the disk tier's figures leave the engine on report_conversations()'s line and nowhere else: a conversation
    // this wrote from the session is otherwise counted in the store and absent from every figure outside it.
    if (written > 0) report_conversations();
    return written;
}

// Idle sessions holding elastic KV past their start base, oldest-idle first (batch slot >= 0, or -1 for solo).
std::vector<std::pair<double, int>> SessionRuntime::idle_slots(int exclude_session, bool any) const {
    std::vector<std::pair<double, int>> idle;
    const double now = busy_now();
    auto holds = [&](int idx, double since) {
        return idx != exclude_session && (any || now - since >= kParkAfterBusy) &&
               sessions_[(size_t) idx]->kv_above_base();
    };
    const bool solo = solo_out != nullptr ? solo_out->live_ok && !solo_out->live.empty()
                                          : !solo_busy && live_ok && !live.empty();
    for (int b = 0; b < (int) bs.size(); ++b) {
        const BSlot& sl = bs[(size_t) b];
        if (b == 0 && slot0_solo() && !sl.cached && (solo || solo_busy)) continue;
        if (!sl.active && !sl.partial && b != park_keep && holds(b, sl.idle_busy))
            idle.emplace_back(sl.idle_busy, b);
    }
    if (solo && !(slot0_solo() && !bs.empty() && (bs[0].cached || bs[0].active || park_keep == 0)) &&
        holds(0, solo_idle_busy))
        idle.emplace_back(solo_idle_busy, -1);
    std::sort(idle.begin(), idle.end());
    return idle;
}

// The earliest conversation that could be parked but is not ripe yet: the `kParkAfterBusy` grace still running on
// the least-idle candidate.  0 when something is ripe and `park_idle_engine` would not take it (the tiers refused
// it, or its KV is no more than its base), which is no reason to keep the idle wait open.
double SessionRuntime::next_park_due() const {
    return park_due_after(idle_slots(-1, /*any=*/true), busy_now(), kParkAfterBusy);
}
// Move an idle elastic-KV session's conversation out of VRAM (to RAM, or disk if already stored) and trim its KV to base.
bool SessionRuntime::park_idle_slot(int b) {
    ckd_finish();
    const int idx = b >= 0 ? b : 0;
    const int prev_active = active_;
    struct RestoreActive {
        SessionRuntime* rt;
        int prev;
        ~RestoreActive() { rt->set_active(prev); }
    } guard{this, prev_active};
    set_active(idx);

    std::vector<int32_t>& ids = b >= 0 ? bs[(size_t) b].ids : solo_out != nullptr ? solo_out->live : live;
    std::vector<ImgKey>& imgs = b >= 0 ? bs[(size_t) b].imgs : solo_out != nullptr ? solo_out->live_imgs : live_imgs;
    std::vector<ConvCheckpoint>& cks = b >= 0 ? bs[(size_t) b].checks : solo_out != nullptr ? solo_out->checks : checks;
    const uint64_t adapter = b >= 0 ? bs[(size_t) b].adapter : solo_out != nullptr ? solo_out->adapter : adapter_cached;
    const std::string salt = b >= 0 ? bs[(size_t) b].cache_salt : solo_out != nullptr ? solo_out->cache_salt : cache_salt;
    const bool sparse = b >= 0 ? bs[(size_t) b].swa_sparse : solo_out != nullptr ? solo_out->swa_sparse : swa_sparse;
    const std::string who = b >= 0 ? "slot " + std::to_string(b) : std::string("the solo session");
    const auto t0 = Clock::now();

    const bool has_conv = b >= 0 ? (bs[(size_t) b].cached && !ids.empty()) : !ids.empty();
    const int64_t positions = has_conv ? (int64_t) ids.size() : 0;
    const size_t cell_est = has_conv ? (session().running_bytes() + session().cells_bytes(positions) +
                            ids.size() * sizeof(int32_t) + imgs.size() * sizeof(ImgKey)) : 0;
    const auto floor = basalt::core::ConversationFloor::combine(
        untiered_park_floor(), disk.enabled() ? disk_floor : basalt::core::ConversationFloor{});
    const bool keep = has_conv && !sparse && (o.conversation_cache_min_tokens <= 0 || positions >= o.conversation_cache_min_tokens);
    const bool disk_can_stream = disk.enabled() && salt.empty() && !sparse && positions >= disk_min_floor() && session().streams_cells();
    const bool stream_park = basalt::program::serve::idle_slot_prefers_stream(park_mode_route(), disk_can_stream, integrated_gpu);
    const bool merge_solo = b == 0 && slot0_solo() && solo_adapter() == adapter && solo_cache_salt() == salt && !solo_swa_sparse();
    basalt::core::Admission ram_why;
    size_t bytes = 0;
    enum class RamPark { Refused, Stored, Abort };
    auto park_to_ram = [&]() -> RamPark {
        if (!keep || !conversations->enabled()) return RamPark::Refused;
        size_t wc = park_warm_credit(positions, active_slot());
        size_t ram_est = cell_est;
        const size_t overhead = session().running_bytes() + ids.size() * sizeof(int32_t) + imgs.size() * sizeof(ImgKey);
        if (conversations->peek_reuse(&session())) {
            shed_park_pool();
            wc = 0;
            const size_t cell_peak = session().cells_capture_bytes(positions, conversations->peek_reuse(&session()));
            if (cell_peak == SIZE_MAX || cell_peak > SIZE_MAX - overhead) conversations->limit_reuse(0, &session());
            else ram_est = overhead + cell_peak;
        }
        bool fits = slot_park_fits(ram_est, cks, merge_solo, wc) &&
                    capture_admit(park_capture_need(ram_est, wc), floor);
        if (!fits) {
            shed_park_pool();
            auto try_shed = [&](size_t est_bytes) {
                ram_why = {};
                if (!slot_park_fits(est_bytes, cks, merge_solo)) return false;
                const size_t need = park_capture_need(est_bytes);
                // Keep reusable prefixes when even reclaiming every parked entry cannot admit the capture.
                basalt::core::Admission drop_why;
                if (!capture_admit(need, floor, &drop_why) &&
                    drop_why.may_admit_after_reclaim(conversations->reclaimable_bytes()) &&
                    conversations->drop_superseded(ids, imgs, cks, adapter, 0, false, salt))
                    release_park_heap();
                return capture_admit_shedding(need, floor, &ram_why);
            };
            fits = try_shed(ram_est);
            if (!fits && conversations->peek_reuse(&session()) && ram_est > cell_est) {
                conversations->limit_reuse(0, &session());
                release_park_heap();
                fits = try_shed(cell_est);
            }
        }
        if (!fits) return RamPark::Refused;
        try {
            basalt::core::SavedConversation image;
            const std::vector<ConvCheckpoint> none;
            std::string se;
            const bool use_retained = conversations->peek_reuse(&session()) != nullptr;
            if (!capture(image, ids, imgs, none, adapter, se, nullptr, use_retained)) {
                basalt::log::warn("basalt serve", "%s's idle conversation stays in VRAM (%s)", who.c_str(), se.c_str());
                return RamPark::Abort;
            }
            const auto post = basalt::core::conversation_memory_reading(floor);
            if (!post || !basalt::core::conversation_memory_admit(post->available, 0, post->floor)) {
                const uint64_t shown_floor = post ? post->floor : floor.host;
                basalt::log::info("basalt serve", "%s's idle conversation stays in VRAM: RAM below the %llu MiB floor "
                                  "after its capture", who.c_str(), (unsigned long long) (shown_floor >> 20));
                return RamPark::Abort;
            }
            if (!slot_park_fits(image.bytes(), cks, merge_solo)) return RamPark::Refused;
            image.checkpoints = std::move(cks);
            if (merge_solo) {
                merge_prefix_checkpoints(
                    solo_checks(), image.checkpoints, ids, imgs,
                    [this](const std::vector<ImgKey>& m, int64_t l) { return imgs_below(m, l); },
                    [](const int32_t* a, size_t n_ids, const int32_t* d) {
                        return basalt::core::conversation_ids_equal(a, n_ids, d);
                    });
            }
            image.cache_salt = salt;
            image.swa_sparse = sparse;
            bytes = image.bytes();
            conversations->put_slot(std::move(image), park_slots());
            for (auto& sc : conversations->take_spilled())
                if (sc.cache_salt.empty() && !sc.swa_sparse && !disk_has(sc.live.ids, sc.live.imgs, sc.checkpoints, sc.adapter))
                    disk.put(std::move(sc), disk_queue_cap());
            // the park's evictions and sheds freed host memory the allocator holds; hand it to the OS once
            // for the round, so an idle engine's RSS follows the parked set down without waiting for the
            // RAM guard's shed to notice (#2568)
            release_park_heap();
            return RamPark::Stored;
        } catch (const std::bad_alloc&) {
            basalt::log::warn("basalt serve", "%s's idle conversation stays in VRAM: allocation failed", who.c_str());
            return RamPark::Abort;
        }
    };
    bool to_ram = false;
    if (!stream_park) {
        const RamPark r = park_to_ram();
        if (r == RamPark::Abort) return false;
        to_ram = r == RamPark::Stored;
    }
    const double noted = b >= 0 ? bs[(size_t) b].park_noted : solo_park_noted;
    const double since = b >= 0 ? bs[(size_t) b].idle_busy : solo_idle_busy;
    bool on_disk = keep && !to_ram && disk.enabled() && salt.empty() && positions >= disk_min_floor() &&
                   disk_has(ids, imgs, cks, adapter);
    // RAM does not admit its image: the disk tier takes it from the session
    bool written = false;
    // Why the disk tier was never asked for it. Said with the RAM figure: without it a conversation that stayed
    // because its model copies its cells, or one under the tier's token floor, reads as a shortage of RAM.
    std::string why_disk;
    if (keep && !to_ram && !on_disk) {
        if (!disk.enabled()) why_disk = "there is no disk tier";
        else if (positions < disk_min_floor()) why_disk = "its conversation is below the disk tier's token floor";
        else if (!session().streams_cells())
            why_disk = "this model copies its cells rather than writing them a piece at a time";
    }
    bool disk_later = false;
    if (keep && !to_ram && !on_disk && disk_can_stream) {
        std::string se;
        bool refused_before = false;
        basalt::core::Admission stream_why;
        written = write_streamed(ids, imgs, cks, adapter, guard_park_floor(), "disk write", se,
                                 noted != since, nullptr, &refused_before, &stream_why);
        on_disk = written;
        if (!written && park_refusal_retryable(true, stream_why.check)) disk_later = true;
        if (!written && why_disk.empty()) why_disk = se.empty() ? "the disk tier would not take it" : se;
        if (basalt::program::serve::idle_slot_asks_ram_after_stream(stream_park, written, refused_before)) {
            // refused before it began: the RAM tier is asked for the image it would have held had the park not been
            // routed through the session, which is the park auto would have made
            const RamPark r = park_to_ram();
            if (r == RamPark::Abort) return false;
            to_ram = r == RamPark::Stored;
        }
    }
    if (!to_ram && !on_disk && keep) {
        const ParkRefusal kind =
            disk_later || park_refusal_retryable(true, ram_why.check) ? ParkRefusal::HostRam : ParkRefusal::Permanent;
        if (note_park_refusal(b, since, kind)) {
            const uint64_t shown_floor = ram_why.floor > 0 ? ram_why.floor : floor.host;
            if (why_disk.empty())
                basalt::log::info("basalt serve", "%s's idle conversation stays in VRAM: %zu MiB do not fit in RAM above "
                                  "the %llu MiB floor", who.c_str(), cell_est >> 20, (unsigned long long) (shown_floor >> 20));
            else
                basalt::log::info("basalt serve", "%s's idle conversation stays in VRAM: %zu MiB do not fit in RAM above "
                                  "the %llu MiB floor, and the disk tier does not keep it: %s", who.c_str(),
                                  cell_est >> 20, (unsigned long long) (shown_floor >> 20), why_disk.c_str());
        }
        return false;
    }

    clear_park_refusal(b);

    if (b >= 0) {
        bs[(size_t) b].cached = false;
        bs[(size_t) b].cache_salt.clear();
        bs[(size_t) b].swa_sparse = false;
    } else if (solo_out != nullptr) {
        solo_out->live_ok = false;
        solo_out->cache_salt.clear();
        solo_out->swa_sparse = false;
    } else {
        live_ok = false;
        cache_salt.clear();
        swa_sparse = false;
    }
    ids.clear();
    imgs.clear();
    cks.clear();
    if (b == 0 && slot0_solo()) clear_solo_book();
    if (sparse) session().clear_mongrel_kv_state();

    if (conversations) conversations->limit_reuse(0, &session());
    limit_disk_prefix(idx, 0);
    const int64_t freed = session().trim_kv(0);
    char where[96];
    if (!has_conv) std::snprintf(where, sizeof where, "uncached");
    else if (to_ram) std::snprintf(where, sizeof where, "to RAM (%.0f MiB, %llu MiB of the tier page-locked)",
                                   (double) bytes / 1048576.0, (unsigned long long) (conversations->locked_bytes() >> 20));
    else if (written) std::snprintf(where, sizeof where, "to disk from the session");
    else if (on_disk) std::snprintf(where, sizeof where, "without a new disk save");
    else std::snprintf(where, sizeof where, "dropped, below the %d token minimum", o.conversation_cache_min_tokens);
    basalt::log::info("basalt serve", "%s's idle conversation, %lld tokens, %s in %.0f ms: %lld KV cells back",
                      who.c_str(), (long long) positions, where,
                      std::chrono::duration<double, std::milli>(Clock::now() - t0).count(), (long long) freed);
    if (to_ram || written) report_conversations();   // the tier's figures leave the engine only on this line
    return freed > 0;
}

void SessionRuntime::park_idle_for(int exclude_session, int64_t kv_need) {
    if (kv_need <= 0) return;
    while (true) {
        const int64_t ceil = sessions_[(size_t) exclude_session]->kv_ceiling();
        if (ceil < 0 || kv_need <= ceil) break;
        // no grace here: this runs only once the ceiling is already short of what the request needs, so an idle conversation
        // goes rather than the request being refused; the cells it frees cannot come from anywhere else
        const auto cand = idle_slots(exclude_session, /*any=*/true);
        bool parked = false;
        for (const auto& it : cand) {
            if (park_idle_slot(it.second)) {
                kv_ceiling_note();
                parked = true;
                break;
            }
        }
        if (!parked) break;
    }
}

bool SessionRuntime::park_idle_engine(std::string&) {
    const auto cand = idle_slots(-1, /*any=*/false);
    if (cand.empty()) return false;
    const auto slots_now = [&]() -> int64_t {
        const auto cards = sessions_[0]->experts_by_card();
        return cards.empty() ? -1 : cards[0].slots;
    };
    const int64_t before = slots_now();
    for (const auto& it : cand) {
        if (park_idle_slot(it.second)) {
            const int64_t after = slots_now();
            if (before >= 0 && after >= 0)
                basalt::log::info("basalt serve", "idle: the expert cache %lld -> %lld slots",
                                  (long long) before, (long long) after);
            kv_ceiling_note();
            return true;
        }
    }
    return false;
}

void SessionRuntime::kv_ceiling_note() {
    const int64_t n = sessions_[0]->kv_ceiling();
    if (n < 0 || n == kv_ceiling_sent_) return;
    kv_ceiling_sent_ = n;
    std::printf("INFO elastic_kv_ceiling=%lld\n", (long long) n);
    std::fflush(stdout);
}

LookupCounts SessionRuntime::lookup_counts() {
    const basalt::model::ModelSession::ExpertCounts c = sessions_[0]->expert_counts();
    return {c.hits, c.lookups, c.offloaded, c.files, c.peer};
}

}  // namespace basalt::program::serve
