// src/program/serve/session_pool.cpp - the session server over a KV pool: a conversation's cells leaving VRAM and coming
// back, the yields, and the memory replies.
#include "idle_yield_policy.hpp"
#include "basalt/core/diag_names.hpp"
#include "session_runtime.hpp"

namespace basalt::program::serve {

/// A checkpoint's or a parked conversation's running state back into the session.
basalt::model::Result SessionRuntime::restore_running_from(const basalt::core::CheckpointBytes& from, int64_t pos) {
    basalt::core::RunningState rs;
    if (const basalt::model::Result r = session().running_restore_begin(pos); !r.ok()) return r;
    if (const basalt::model::Result r = session().running_state(pos, false, rs); !r.ok()) return r;
    if (from.size() != rs.bytes()) return {basalt::model::Status::Error, "a checkpoint's running state has the wrong size"};
    std::string e;
    const uint8_t* at = from.data() + rs.head.size();
    if (!rs.regions.empty() && !ckd.restore({{at, rs.regions}}, (cudaStream_t) rs.stream, e))
        return {basalt::model::Status::Error, e};
    if (!rs.peer_regions.empty()) {
        const basalt::core::OnDevice on(rs.peer_device);
        if (!ckd_peer.restore({{at + rs.regions_bytes(), rs.peer_regions}}, (cudaStream_t) rs.peer_stream, e))
            return {basalt::model::Status::Error, e};
    }
    size_t skip = rs.head.size() + rs.regions_bytes() + basalt::core::RunningState::sum(rs.peer_regions);
    int fi = 0;
    for (const basalt::core::RunningState::LaterCard& later : rs.further) {
        if (later.regions.empty()) continue;
        if (fi >= kFurtherCkpt) return {basalt::model::Status::Error, "a layer split runs on at most 8 cards"};
        const basalt::core::OnDevice on(later.device);
        const std::vector<basalt::core::RestoreSegment> later_seg{{from.data() + skip, later.regions}};
        if (!ckd_further[fi].restore(later_seg, (cudaStream_t) later.stream, e))
            return {basalt::model::Status::Error, e};
        skip += basalt::core::RunningState::sum(later.regions);
        ++fi;
    }
    return session().running_restored(pos, from.data());
}

/// The pool every chain's checkpoints share (page-locked host blocks, their pages written: what --checkpoint-pool-mib
/// fits and the RAM left for the load) and the device buffer a save is snapshotted into, held before the models' RAM
/// and VRAM tiers are sized so they plan beside them.  False when the device or the asked pool fails the load.
bool SessionRuntime::reserve_checkpoints() {
    if (o.prompt_cache <= 0) return true;
    const size_t bytes = session().running_bytes();
    check_bytes = bytes;
    if (bytes == 0) return true;
    const size_t asked = basalt::program::conv_cache::pool_checkpoints((uint64_t) o.checkpoint_pool_mib << 20, bytes,
                                                                       o.prompt_cache, o.batch);
    check_pool = asked;
    if (asked == 0) {
        basalt::log::error("basalt serve", "--checkpoint-pool-mib %lld fits fewer than two checkpoints of this model "
                           "(%zu MiB each): raise it, or turn checkpoints off with --prompt-cache 0",
                           (long long) o.checkpoint_pool_mib, (bytes + (1u << 20) - 1) >> 20);
        return false;
    }
    // The blocks a model's load reserved before its RAM tiers read the free memory (the solo chain's, so a RAM copy
    // plans beside them) are the pool's first; the rest take what the load left: the host RAM that exists, less what
    // a request and a deferred save still need after it.
    const size_t held = basalt::core::CheckpointBytes::allocator_type::reserved_states(bytes);
    bool known = false;
    const uint64_t reserve_ram = basalt::platform::ram_reserve();
    basalt::platform::HostMemory hm;
    const bool have_hm = basalt::platform::host_available_memory(hm);
    const bool pin_pool = !basalt::platform::kBoundHostRegistration;
    const uint64_t budget = have_hm ? basalt::platform::ram_usable(hm, reserve_ram, pin_pool)
                                    : basalt::platform::ram_budget(&known);
    if (have_hm) known = true;
    const uint64_t eff_reserve = have_hm ? basalt::platform::effective_ram_reserve(hm, reserve_ram, pin_pool) : reserve_ram;
    const uint64_t free_ram = have_hm ? (pin_pool ? hm.pinnable : hm.available) : (known ? budget + reserve_ram : 0);
    basalt::core::RunningState rs;
    const bool have_rs = session().running_state(0, false, rs).ok();
    std::vector<size_t> card_bytes;
    card_bytes.push_back(bytes);
    if (have_rs && !rs.peer_regions.empty()) card_bytes.push_back(basalt::core::RunningState::sum(rs.peer_regions));
    if (have_rs) {
        int fi = 0;
        for (const basalt::core::RunningState::LaterCard& later : rs.further) {
            if (later.regions.empty()) continue;
            if (fi >= kFurtherCkpt) break;
            card_bytes.push_back(basalt::core::RunningState::sum(later.regions));
            ++fi;
        }
    }
    const uint64_t headroom =
        basalt::platform::kRamHardFloor + basalt::core::CheckpointDeferral::aggregate_bounce_bytes(card_bytes, pin_pool);
    size_t pool = asked;
    if (known) {
        const uint64_t allowed = budget > headroom ? budget - headroom : 0;
        const uint64_t fit = held + allowed / bytes;   // one block stays for the save in flight
        pool = fit > 1 ? (size_t) std::min<uint64_t>(asked, fit - 1) : 0;
    }
    size_t pool_bytes = 0;
    const char* pool_kind = "pageable";
    if (pool < 2) {
        basalt::log::warn("basalt serve", "checkpoint pool off: %llu MiB of host RAM free, %.1f MiB per "
                           "checkpoint, %llu MiB kept by --ram-reserve-mib, --checkpoint-pool-mib %lld fits "
                           "fewer than two with the load's headroom%s",
                           (unsigned long long) (free_ram >> 20), (double) bytes / 1048576.0,
                           (unsigned long long) (eff_reserve >> 20), (long long) o.checkpoint_pool_mib,
                           hm.commit_short() ? basalt::platform::commit_headroom_note().c_str() : "");
        check_pool = 0;
        check_bytes = 0;
    } else if (pool + 1 > held &&
               !basalt::core::CheckpointBytes::allocator_type::reserve(bytes, pool + 1 - held, &basalt::core::kCheckpointPin)) {
        basalt::log::warn("basalt serve", "checkpoint blocks not reserved: out of host memory");
    } else {
        check_pool = pool;
        pool_bytes = bytes * (pool + 1);
        const size_t reserved_b = basalt::core::CheckpointBytes::allocator_type::reserved_bytes();
        const size_t locked_b = basalt::core::CheckpointBytes::allocator_type::locked_bytes();
        pool_kind = locked_b == 0 ? "pageable"
                  : (reserved_b > 0 && locked_b >= reserved_b) ? "page-locked"
                                                               : "partially page-locked";
        basalt::log::info("basalt serve", "checkpoint pool: %zu checkpoints of %.1f MiB and one for a save, %.0f MiB %s",
                          check_pool, (double) bytes / 1048576.0, (double) pool_bytes / 1048576.0, pool_kind);
        if (basalt::program::conv_cache::pool_only_fits_roots(check_pool, o.batch))
            basalt::log::warn("basalt serve", "%zu checkpoints for %lld slots (limited by %s): one root checkpoint "
                              "per slot can fill the pool and force later turns to reread context",
                              check_pool, (long long) o.batch, check_pool < asked ? "host RAM" : "--checkpoint-pool-mib");
    }
    const size_t final_reserved = basalt::core::CheckpointBytes::allocator_type::reserved_bytes();
    const size_t final_locked = basalt::core::CheckpointBytes::allocator_type::locked_bytes();
    const bool pool_has_pageable = !pin_pool || (final_reserved > 0 && final_locked < final_reserved);
    size_t bounce_budget = std::numeric_limits<size_t>::max();
    if (pool_has_pageable) {
        basalt::platform::HostMemory post_hm;
        if (basalt::platform::host_available_memory(post_hm)) {
            const uint64_t pin_usable = basalt::platform::ram_usable(post_hm, reserve_ram, true);
            const uint64_t avail_after_floor =
                pin_usable > basalt::platform::kRamHardFloor ? pin_usable - basalt::platform::kRamHardFloor : 0;
            bounce_budget = (size_t) std::min<uint64_t>(avail_after_floor, std::numeric_limits<size_t>::max());
        } else if (known) {
            const uint64_t added = check_pool > 0 && check_pool + 1 > held ? (check_pool + 1 - held) * bytes : 0;
            const uint64_t floor_plus = added + basalt::platform::kRamHardFloor;
            const uint64_t rem = budget > floor_plus ? budget - floor_plus : 0;
            bounce_budget = (size_t) std::min<uint64_t>(rem, std::numeric_limits<size_t>::max());
        }
    }
    const std::vector<size_t> bounce_caps =
        basalt::core::CheckpointDeferral::plan_bounce_caps(card_bytes, !pool_has_pageable, bounce_budget);
    size_t cap_idx = 0;
    if (std::string e; !ckd.reserve(bytes, e, bounce_caps[cap_idx++]))
        basalt::log::warn("basalt serve", "deferred checkpoint copy off: %s", e.c_str());
    if (have_rs && !rs.peer_regions.empty()) {
        const basalt::core::OnDevice on(rs.peer_device);
        ckd_peer_dev = rs.peer_device;
        const size_t peer_cap = cap_idx < bounce_caps.size() ? bounce_caps[cap_idx++] : basalt::core::CheckpointDeferral::kBounceBytes;
        if (std::string e; !ckd_peer.reserve(basalt::core::RunningState::sum(rs.peer_regions), e, peer_cap))
            basalt::log::warn("basalt serve", "deferred checkpoint copy off on the second card: %s", e.c_str());
    }
    int fi = 0;
    if (have_rs) {
        for (const basalt::core::RunningState::LaterCard& later : rs.further) {
            if (later.regions.empty()) continue;
            if (fi >= kFurtherCkpt) break;
            const basalt::core::OnDevice on(later.device);
            ckd_further_dev[fi] = later.device;
            const size_t later_cap = cap_idx < bounce_caps.size() ? bounce_caps[cap_idx++] : basalt::core::CheckpointDeferral::kBounceBytes;
            if (std::string e; !ckd_further[fi].reserve(basalt::core::RunningState::sum(later.regions), e, later_cap))
                basalt::log::warn("basalt serve", "deferred checkpoint copy off on CUDA%d: %s", later.device, e.c_str());
            ++fi;
        }
    }
    ckd_further_n = fi;
    // A reserve failure above is handled by its own path; this stops the load only for a fault still pending on the device.
    if (const cudaError_t e = cudaDeviceSynchronize(); e != cudaSuccess) {
        basalt::log::error("basalt serve", "startup: the GPU reported %s after the checkpoint pool "
                           "(%llu MiB %s, %llu MiB of host RAM free)",
                           cudaGetErrorString(e), (unsigned long long) (pool_bytes >> 20), pool_kind,
                           (unsigned long long) (free_ram >> 20));
        return false;
    }
    return true;
}

// ---- the KV pool (model/adapter.hpp kv_back): a session backs its cells from one pool as its conversation grows, so
// every slot reaches the whole context while the pool has room. When it is short, idle conversations leave VRAM, the
// longest idle first: a cached batch slot's, or the solo session's (-1) while no request works in slot 0. None leaves
// in a window beside a write from a session (write_beside): its park would wait for that write, and the window's
// slot waits for room instead, as one does for a slot's end.
std::vector<std::pair<double, int>> SessionRuntime::pool_idle(int keep, bool solo) const {
    std::vector<std::pair<double, int>> idle;
    if (disk.writing_here()) return idle;
    for (int b = 0; b < (int) bs.size(); ++b) {
        const BSlot& sl = bs[(size_t) b];
        if (b != keep && sl.cached && !sl.active && !sl.partial) idle.emplace_back(sl.idle_busy, b);
    }
    if (solo && keep != 0 && !solo_busy && solo_out == nullptr && live_ok && !live.empty() &&
        (bs.empty() || (!bs[0].cached && !bs[0].active)))
        idle.emplace_back(solo_idle_busy, -1);
    std::sort(idle.begin(), idle.end());
    return idle;
}

uint64_t SessionRuntime::idle_kv_bytes(int slot) const {
    const int idx = slot >= 0 ? slot : 0;
    if (idx < 0 || (size_t) idx >= sessions_.size()) return 0;
    uint64_t total = 0;
    for (const basalt::model::ModelSession::CardKv& ck : sessions_[(size_t) idx]->kv_by_card()) total += ck.bytes;
    if (total > 0) return total;
    const size_t n_tok = slot >= 0 ? bs[(size_t) slot].ids.size() : live.size();
    const size_t cell_b = sessions_[(size_t) idx]->cells_bytes((int64_t) n_tok);
    return cell_b > 0 ? (uint64_t) cell_b : (uint64_t) n_tok;
}

/// Idle conversation `b` (a batch slot, -1: the solo session's) out of VRAM and its cells back to the pool: into the RAM
/// tier within its budget when enabled and RAM admits its capture (ConversationCache::put_slot), else kept only where the disk tier
/// holds it, else dropped (a running request needs the room more than an idle one). A yield (`yield`: room a request
/// can run without - the experts', a read's buffers of its own) drops nothing: a conversation neither tier keeps stays
/// in VRAM, as park_idle_slot keeps it, noted for its idle spell (park_refused). True when the conversation left VRAM.
/// Written from the session outside a window, the batch slots decode beside the write (write_beside); `failed`, when
/// given, is set when one of those windows failed (the conversation has left VRAM then, too).
bool SessionRuntime::pool_park(int b, bool yield, bool* failed, int requester, bool skip_ram) {
    ckd_finish();   // a turn checkpoint's state may still be on its way to the host
    const auto t0 = Clock::now();
    std::vector<int32_t>& ids = b >= 0 ? bs[(size_t) b].ids : live;
    std::vector<ImgKey>& imgs = b >= 0 ? bs[(size_t) b].imgs : live_imgs;
    std::vector<ConvCheckpoint>& cks = b >= 0 ? bs[(size_t) b].checks : checks;
    const uint64_t adapter = b >= 0 ? bs[(size_t) b].adapter : adapter_cached;
    const std::string who = b >= 0 ? "slot " + std::to_string(b) : std::string("the solo session");
    const int active = active_;
    set_active(b >= 0 ? b : 0);
    const int64_t tokens = (int64_t) ids.size();
    const size_t est = session().running_bytes() + session().cells_bytes(tokens) + ids.size() * sizeof(int32_t) +
                       imgs.size() * sizeof(ImgKey);
    const auto floor = basalt::core::ConversationFloor::combine(
        untiered_park_floor(), disk.enabled() ? disk_floor : basalt::core::ConversationFloor{});
    const bool keep = o.conversation_cache_min_tokens <= 0 || tokens >= o.conversation_cache_min_tokens;
    if (!keep) ++park_figures.not_stored;   // below the token minimum: never stored, and until now silent
    const bool disk_wants = keep && disk.enabled() && tokens >= disk_min_floor();
    const bool can_stream = disk_wants && session().streams_cells();
    const bool stream_first = basalt::program::serve::idle_slot_prefers_stream(park_mode_route(), can_stream, integrated_gpu);
    const auto guard = guard_park_floor();
    bool written = false, beside_failed = false, refused_before = false, disk_later = false;
    auto stream = [&] {
        std::string se;
        basalt::core::Admission stream_why;
        written = write_streamed(ids, imgs, cks, adapter, guard, "disk write", se, true,
                                 in_window_ ? nullptr : &beside_failed, &refused_before, &stream_why);
        if (!written && park_refusal_retryable(true, stream_why.check)) disk_later = true;
    };
    bool stored = stream_first && disk_has(ids, imgs, cks, adapter);
    if (stream_first && !stored) stream();
    const bool try_ram = keep && !skip_ram && !stored && (!stream_first ||
        basalt::program::serve::idle_slot_asks_ram_after_stream(stream_first, written, refused_before));
    size_t warm_credit = park_warm_credit(tokens, active_slot());
    size_t ram_est = est;
    const size_t overhead = session().running_bytes() + ids.size() * sizeof(int32_t) + imgs.size() * sizeof(ImgKey);
    if (try_ram && conversations && conversations->peek_reuse(&session())) {
        // Restored buffers save D2H copies. Do not credit warm segments they will not consume.
        shed_park_pool();
        warm_credit = 0;
        const size_t cell_peak = session().cells_capture_bytes(tokens, conversations->peek_reuse(&session()));
        if (cell_peak == SIZE_MAX || cell_peak > SIZE_MAX - overhead) conversations->limit_reuse(0, &session());
        else ram_est = overhead + cell_peak;
    }
    const bool merge_solo = b == 0 && slot0_solo() && solo_adapter() == adapter;
    // Only the final attempt explains a refusal. A tier miss short-circuits host admission.
    std::optional<size_t> tier_charge;
    basalt::core::Admission ram_why;
    bool to_ram = try_ram && slot_park_fits(ram_est, cks, merge_solo, warm_credit) &&
        capture_admit(park_capture_need(ram_est, warm_credit), floor);
    if (try_ram && !to_ram) {
        shed_park_pool();
        if (conversations->retained_bytes() > 0) {
            conversations->drop_retained();
            release_park_heap();
        }
        to_ram = slot_park_fits(est, cks, merge_solo, 0, &tier_charge) &&
                 capture_admit_shedding(park_capture_need(est), floor, &ram_why);
    }
    bool capture_failed = false;
    size_t bytes = 0;
    if (to_ram) {
        basalt::core::SavedConversation image;
        std::string e;
        const bool use_retained = conversations && conversations->peek_reuse(&session()) != nullptr;
        capture_failed = !capture(image, ids, imgs, {}, adapter, e, nullptr, use_retained);
        if (!capture_failed && slot_park_fits(image.bytes(), cks, merge_solo, 0, &tier_charge)) {
            image.checkpoints = std::move(cks);
            if (merge_solo) {
                merge_prefix_checkpoints(
                    solo_checks(), image.checkpoints, ids, imgs,
                    [this](const std::vector<ImgKey>& m, int64_t l) { return imgs_below(m, l); },
                    [](const int32_t* a, size_t n_ids, const int32_t* d) {
                        return basalt::core::conversation_ids_equal(a, n_ids, d);
                    });
            }
            bytes = image.bytes();
            const auto lock = conversations->put_slot(std::move(image), park_slots());
            if (lock.skipped)
                basalt::log::warn("basalt serve", "KV pool: %s's parked conversation page-locked %llu MiB of the %llu MiB asked; %llu MiB skipped (the lock cap or the OS refused it)",
                                  who.c_str(), (unsigned long long) (lock.locked >> 20),
                                  (unsigned long long) ((lock.locked + lock.skipped) >> 20),
                                  (unsigned long long) (lock.skipped >> 20));
            for (auto& sc : conversations->take_spilled())
                if (!disk_has(sc.live.ids, sc.live.imgs, sc.checkpoints, sc.adapter)) disk.put(std::move(sc), disk_queue_cap());
            release_park_heap();
        } else {
            if (!e.empty()) basalt::log::warn("basalt serve", "KV pool: %s's idle conversation could not be captured (%s)", who.c_str(), e.c_str());
            to_ram = false;
        }
    }
    // RAM short and not on disk yet: written straight to the disk tier. A session that streams its cells writes it from
    // the session; any other captures its image, held only until the writer has it. Either needs only the RAM guard's
    // floor, not the RAM tier's.
    bool to_disk = false;
    if (!stream_first && !to_ram && keep && disk.enabled()) stored = disk_has(ids, imgs, cks, adapter);
    if (!to_ram && !stored && disk_wants) {
        if (!stream_first && can_stream) stream();
        // a model that copies its cells gets the image, and so does a stream refused before it began: the route of
        // the single way Basalt had before --conversation-cache-park-mode
        if (!written && (!can_stream || basalt::program::serve::park_asks_other_route(written, refused_before)) &&
            disk.fits(est, disk_queue_cap())) {
            basalt::core::Admission disk_why;
            if (!disk.takes(est, disk_queue_cap())) {
                disk_later = true;
            } else if (!capture_admit(est, guard, &disk_why)) {
                if (park_refusal_retryable(true, disk_why.check)) disk_later = true;
            } else {
                basalt::core::SavedConversation image;
                std::string e;
                if (capture(image, ids, imgs, {}, adapter, e)) {
                    image.checkpoints = cks;
                    to_disk = disk.put(std::move(image), disk_queue_cap());
                } else {
                    basalt::log::warn("basalt serve", "KV pool: %s's idle conversation could not be captured (%s)", who.c_str(), e.c_str());
                }
            }
        }
    }
    if (failed) *failed = beside_failed;
    const bool on_disk = stored || written || to_disk;
    if (yield && keep && !to_ram && !on_disk && !idle_expired(b)) {
        set_active(active);
        const double since = b >= 0 ? bs[(size_t) b].idle_busy : solo_idle_busy;
        const ParkRefusal kind =
            disk_later || park_refusal_retryable(try_ram, ram_why.check) ? ParkRefusal::HostRam : ParkRefusal::Permanent;
        if (note_park_refusal(b, since, kind)) {
            std::string reason;
            if (!try_ram) reason = "RAM not attempted";
            else if (!ram_why) {
                reason = "host admission refused: " + basalt::core::conversation_refusal(ram_why);
                if (tier_charge) reason += "; RAM tier charge " + std::to_string(*tier_charge) + " bytes including checkpoints";
            } else if (capture_failed) reason = "RAM capture failed";
            else if (!tier_charge) reason = "checkpoint metadata allocation failed";
            else reason = "RAM tier budget refused " + std::to_string(*tier_charge) + " bytes including checkpoints";
            basalt::log::info("basalt serve", "KV pool: %s's idle conversation of %lld tokens stays in VRAM: %s; "
                              "not saved to disk; %s", who.c_str(), (long long) tokens, reason.c_str(),
                              sessions_[0]->kv_pool_line().c_str());
        }
        return false;
    }
    if (conversations) conversations->limit_reuse(0, &session());
    limit_disk_prefix(active_slot(), 0);
    session().kv_trim(0);
    set_active(active);
    clear_park_refusal(b);
    if (b >= 0) bs[(size_t) b].cached = false;
    else live_ok = false;
    ids.clear();
    imgs.clear();
    cks.clear();
    if (b == 0 && slot0_solo()) clear_solo_book();
    char where[96];
    // The tier's locked total after this park: what the OS cannot take back while the conversation stays parked.
    if (to_ram) std::snprintf(where, sizeof where, "to RAM (%.0f MiB, %llu MiB of the tier page-locked)",
                              (double) bytes / 1048576.0, (unsigned long long) (conversations->locked_bytes() >> 20));
    else if (written) std::snprintf(where, sizeof where, "to disk from the session");
    else if (to_disk) std::snprintf(where, sizeof where, "queued for disk");
    else if (stored) std::snprintf(where, sizeof where, "without a new disk save");
    else std::snprintf(where, sizeof where, "%s", keep ? "dropped (no RAM or disk park)" : "dropped (below the token minimum)");
    const double ms = std::chrono::duration<double, std::milli>(Clock::now() - t0).count();
    // A write can run windows beside it. Only charge the requester if its decode still spans this park.
    if (requester >= 0 && (size_t) requester < bs.size()) {
        BSlot& sl = bs[(size_t) requester];
        if (sl.active && sl.decode_timing && sl.t0 <= t0) {
            sl.decode_timing->kv_park_ms += ms;
            ++sl.decode_timing->kv_parks;
        }
    }
    basalt::log::info("basalt serve", "KV pool: %s's idle conversation of %lld tokens left VRAM %s in %.0f ms; %s", who.c_str(),
                      (long long) tokens, where, ms,
                      sessions_[0]->kv_pool_line().c_str());
    if (to_ram || written || to_disk) report_conversations();
    return true;
}

/// The slots other than b that hold a read that gave way (BYIELD) give the pool back the cells past the part they read:
/// an admission backs its whole prompt, and the read's own backs the rest again when it goes on. True when cells left.
bool SessionRuntime::pool_trim_partials(int b) {
    bool left = false;
    for (int i = 0; i < (int) bs.size(); ++i) {
        const BSlot& sl = bs[(size_t) i];
        if (i == b || !sl.partial || sl.active) continue;
        basalt::model::ModelSession& s = *sessions_[(size_t) i];
        const std::string held = s.kv_pool_line();
        if (conversations) conversations->limit_reuse((int64_t) sl.ids.size(), &s);
        limit_disk_prefix(i, (int64_t) sl.ids.size());
        s.kv_trim((int64_t) sl.ids.size());
        const std::string now = s.kv_pool_line();
        if (now == held) continue;
        basalt::log::info("basalt serve", "KV pool: slot %d keeps the %zu of %zu tokens its waiting read has read (%s)", i,
                          sl.ids.size(), sl.partial_prompt.size(), now.c_str());
        left = true;
    }
    return left;
}

/// The reads that gave way in the slots other than b become those slots' idle conversations, which the pool may move out
/// (pool_idle); each request goes on from its part wherever that is by then. True when there was one.
bool SessionRuntime::release_partials(int b) {
    bool any = false;
    for (int i = 0; i < (int) bs.size(); ++i) {
        BSlot& sl = bs[(size_t) i];
        if (i == b || !sl.partial || sl.active) continue;
        sl.end_partial();
        any = true;
    }
    return any;
}

/// Slot `b`'s session backs `positions` positions; while the experts want room back (pool_yield) or the pool is short,
/// idle conversations (other than b's, the solo one only with `solo`) leave VRAM, a short pool taking first the cells a
/// read that gave way has not reached (pool_trim_partials). Refused when none is left to go; an error when a window
/// beside one's write failed (pool_park). `force_yield`: a preempted slot resumes (it needs the cells, not the experts'
/// room): if the pool already backs it no idle conversation moves; otherwise eligible idle conversations leave one at a
/// time, stopping as soon as the back fits, before the short path offers every idle conversation.
basalt::model::Result SessionRuntime::pool_back(int b, int64_t positions, bool solo, bool force_yield, int64_t prompt_tokens,
                                                bool decode_window) {
    basalt::model::ModelSession& s = *sessions_[(size_t) b];
    bool failed = false;
    basalt::model::Result r;
    if (force_yield) {
        r = s.kv_back(positions);
        if (r.status != basalt::model::Status::Refused) return r;
        if (!r.host_pressure) {
            const double now = busy_now();
            int parked = 0;
            for (const auto& it : pool_idle(b, solo)) {
                if (now - it.first < kParkAfterBusy && !idle_expired(it.second)) continue;
                if (park_refused(it.second) && !idle_expired(it.second)) continue;
                bool beside_failed = false;
                if (pool_park(it.second, true, &beside_failed, b)) ++parked;
                failed = beside_failed;
                if (failed) return {basalt::model::Status::Error, kBesideFailed};
                r = s.kv_back(positions);
                if (r.status != basalt::model::Status::Refused || r.host_pressure) {
                    if (r.host_pressure) break;
                    if (r.ok() && parked > 0) s.kv_room_take();
                    if (parked > 0)
                        basalt::log::info("basalt serve", "KV pool: %d idle conversation%s left VRAM for a resume (%s)", parked,
                                          parked == 1 ? "" : "s", s.kv_pool_line().c_str());
                    return r;
                }
            }
            if (parked > 0)
                basalt::log::info("basalt serve", "KV pool: %d idle conversation%s left VRAM for a resume (%s)", parked,
                                  parked == 1 ? "" : "s", s.kv_pool_line().c_str());
            if (parked > 0 && r.host_pressure && conversations &&
                (conversations->retained_bytes() > 0 || conversations->prefault_bytes() > 0)) {
                conversations->drop_retained();
                shed_park_pool();
                release_park_heap();
                r = s.kv_back(positions);
                if (r.status != basalt::model::Status::Refused) {
                    if (r.ok()) s.kv_room_take();
                    return r;
                }
            }
        }
    } else {
        const bool yielded = pool_yield(b, positions, solo, failed, prompt_tokens, decode_window);
        if (failed) return {basalt::model::Status::Error, kBesideFailed};
        r = s.kv_back(positions);
        if (r.ok() && yielded) s.kv_room_take();
        if (r.status != basalt::model::Status::Refused) return r;
        if (r.host_pressure && conversations &&
            (conversations->retained_bytes() > 0 || conversations->prefault_bytes() > 0)) {
            conversations->drop_retained();
            shed_park_pool();
            release_park_heap();
            r = s.kv_back(positions);
            if (r.status != basalt::model::Status::Refused) {
                if (r.ok() && yielded) s.kv_room_take();
                return r;
            }
        }
    }
    auto retry_host_pressure = [&] {
        if (!r.host_pressure || !conversations ||
            (conversations->retained_bytes() == 0 && conversations->prefault_bytes() == 0))
            return false;
        conversations->drop_retained();
        shed_park_pool();
        release_park_heap();
        r = s.kv_back(positions);
        return true;
    };
    if (retry_host_pressure() && r.status != basalt::model::Status::Refused) return r;
    if (pool_trim_partials(b)) {
        r = s.kv_back(positions);
        if (r.status == basalt::model::Status::Refused) retry_host_pressure();
        if (r.status != basalt::model::Status::Refused) {
            if (r.ok()) s.kv_room_take();
            return r;
        }
    }
    bool noted = false;
    for (const auto& idle : pool_idle(b, solo)) {
        if (!noted) {
            basalt::log::info("basalt serve", "KV pool short: slot %d needs %lld positions; idle conversations leave VRAM (%s)", b,
                              (long long) positions, s.kv_pool_line().c_str());
            ++park_figures.yield_short;
        }
        noted = true;
        bool beside_failed = false;
        pool_park(idle.second, false, &beside_failed, b, r.host_pressure);
        if (beside_failed) return {basalt::model::Status::Error, kBesideFailed};
        r = s.kv_back(positions);
        if (r.status == basalt::model::Status::Refused) retry_host_pressure();
        if (r.status != basalt::model::Status::Refused) {
            if (r.ok()) s.kv_room_take();
            return r;
        }
    }
    return r;
}

/// The room of a batch admission's prompt and first window in slot `b`. Refused while running slots wait for room or none
/// is left to take, but not before it asked preempt_for: one starved slot must not park every longer admission in BWAIT.
/// With no slot running, whose end would give room back, the reads that gave way (to this very request, it may be) leave
/// VRAM like idle conversations: waiting for one could have two of them wait for each other.
basalt::model::Result SessionRuntime::pool_admit(int b, int64_t positions, int64_t prompt_tokens) {
    basalt::model::Result r{basalt::model::Status::Refused, "running slots wait for room"};
    if (pool_waiting() == 0) r = pool_back(b, positions, b != 0, false, prompt_tokens);
    if (r.status == basalt::model::Status::Refused && !r.host_pressure) r = preempt_for(b, positions, r);
    if (r.status == basalt::model::Status::Refused && !batch_running() && release_partials(b))
        r = pool_back(b, positions, b != 0, false, prompt_tokens);
    return r;
}

/// Before slot `b` backs `positions` positions: while the model's experts want room back (kv_room_wanted), ripe idle
/// conversations other than b's leave VRAM, the longest idle first, so that cached KV never holds the card that the
/// experts give up to running conversations. When `prompt_tokens` > 0 (a prompt admission) and keeping unripe idle
/// conversations resident would degrade the prompt (prompt_preempt_wanted), the largest unripe idle conversations
/// also leave VRAM losslessly ahead of the read. Each leaves to RAM or the disk tier: one neither keeps stays
/// (pool_park's yield), noted for its idle spell (park_refused). True when one left: the experts then take the room
/// the back leaves. `failed`: a window beside a write failed (pool_park), and no other conversation leaves.
bool SessionRuntime::pool_yield_will_park(int b, int64_t positions, bool solo, int64_t prompt_tokens, bool decode_window) {
    const auto raw = pool_idle(b, solo);
    if (raw.empty()) return false;
    const double now = busy_now();
    const double yield_now = decode_window ? decode_busy_s : now;
    std::vector<IdleYieldCandidate> candidates;
    candidates.reserve(raw.size());
    for (const auto& it : raw) {
        if (park_keep >= 0 && std::max(it.second, 0) == park_keep) continue;
        const double idle_at = decode_window
            ? (it.second >= 0 ? bs[(size_t) it.second].idle_decode_busy : solo_idle_decode_busy)
            : it.first;
        candidates.push_back({it.second, idle_at, idle_kv_bytes(it.second), idle_expired(it.second),
                              park_refused(it.second), park_drop_due(it.second, now)});
    }
    const IdleYieldPlan plan = plan_idle_yield(candidates, yield_now, kParkAfterBusy);
    if (plan.ripe.empty() && plan.drop.empty() && (prompt_tokens <= 0 || plan.preempt.empty())) return false;
    if (!plan.ripe.empty() || !plan.drop.empty()) return sessions_[(size_t) b]->kv_room_wanted(positions) > 0;
    return true;
}

bool SessionRuntime::pool_yield(int b, int64_t positions, bool solo, bool& failed, int64_t prompt_tokens,
                                bool decode_window) {
    // An idle conversation keeps its KV until the work beside it has run kParkAfterBusy seconds (state.hpp), unless
    // keeping it would degrade a cold prompt read (prompt_preempt_wanted): short warm turns stay untouched, while a
    // heavy cold prompt reclaims idle KV before starting instead of shrinking the chunk or stalling mid-decode.
    // Decode windows measure the grace against decode_busy_s rather than busy_now(), so a long prefill does not
    // immediately stall the following decode with a synchronous park and cache regrow.
    const auto raw = pool_idle(b, solo);
    if (raw.empty()) return false;
    const double now = busy_now();
    const double yield_now = decode_window ? decode_busy_s : now;
    std::vector<IdleYieldCandidate> candidates;
    candidates.reserve(raw.size());
    for (const auto& it : raw) {
        if (park_keep >= 0 && std::max(it.second, 0) == park_keep) continue;   // (the solo session, -1, is slot 0's)
        const double idle_at = decode_window
            ? (it.second >= 0 ? bs[(size_t) it.second].idle_decode_busy : solo_idle_decode_busy)
            : it.first;
        candidates.push_back({it.second, idle_at, idle_kv_bytes(it.second), idle_expired(it.second),
                              park_refused(it.second), park_drop_due(it.second, now)});
    }
    const IdleYieldPlan plan = plan_idle_yield(candidates, yield_now, kParkAfterBusy);
    if (plan.ripe.empty() && plan.drop.empty() && (prompt_tokens <= 0 || plan.preempt.empty())) return false;
    basalt::model::ModelSession& s = *sessions_[(size_t) b];
    int parked_ripe = 0;
    for (const int slot : plan.ripe) {
        if (s.kv_room_wanted(positions) == 0) break;
        bool beside_failed = false;
        if (pool_park(slot, true, &beside_failed, b)) ++parked_ripe;
        failed = beside_failed;
        if (failed) break;
    }
    int dropped_pressure = 0;
    if (!failed && !plan.drop.empty()) {
        for (const int slot : plan.drop) {
            if (s.kv_room_wanted(positions) == 0) break;
            bool beside_failed = false;
            if (pool_park(slot, false, &beside_failed, b)) ++dropped_pressure;
            failed = beside_failed;
            if (failed) break;
        }
    }
    int parked_preempt = 0;
    if (!failed && prompt_tokens > 0 && !plan.preempt.empty()) {
        std::vector<const basalt::model::ModelSession*> rem;
        rem.reserve(plan.preempt.size());
        for (size_t i = 0; i < plan.preempt.size(); ++i) {
            rem.clear();
            for (size_t j = i; j < plan.preempt.size(); ++j)
                rem.push_back(sessions_[(size_t) (plan.preempt[j] >= 0 ? plan.preempt[j] : 0)].get());
            if (s.prompt_preempt_wanted(positions, prompt_tokens, rem.data(), (int) rem.size()) == 0) break;
            bool beside_failed = false;
            if (pool_park(plan.preempt[i], true, &beside_failed, b)) ++parked_preempt;
            failed = beside_failed;
            if (failed) break;
        }
    }
    if (parked_ripe > 0)
        basalt::log::info("basalt serve", "KV pool: %d idle conversations left VRAM for the experts (%s)", parked_ripe,
                          s.kv_pool_line().c_str());
    if (dropped_pressure > 0)
        basalt::log::info("basalt serve",
                          "KV pool: %d idle conversation%s left VRAM under sustained expert-cache pressure (%s)",
                          dropped_pressure, dropped_pressure == 1 ? "" : "s", s.kv_pool_line().c_str());
    if (parked_preempt > 0)
        basalt::log::info("basalt serve", "KV pool: %d idle conversation%s left VRAM before a prompt of %lld tokens (%s)",
                          parked_preempt, parked_preempt == 1 ? "" : "s", (long long) prompt_tokens,
                          s.kv_pool_line().c_str());
    return parked_ripe + dropped_pressure + parked_preempt > 0;
}

/// Before slot `b` reads `tokens` prompt tokens: while the read lacks room for buffers of its own (prompt_room_wanted),
/// ripe idle conversations other than b's leave VRAM, the longest idle first. When keeping unripe idle conversations
/// would shrink the chunk or fall back to decode windows (prompt_preempt_wanted), the largest unripe idle conversations
/// leave VRAM ahead of the read and experts reclaim the freed room. As in pool_yield, one neither RAM nor the disk
/// tier keeps stays (pool_park's yield). False when a window beside one's write failed (pool_park).
bool SessionRuntime::pool_yield_read(int b, int64_t tokens) {
    const auto raw = pool_idle(b, b != 0);
    if (raw.empty()) return true;
    std::vector<IdleYieldCandidate> candidates;
    candidates.reserve(raw.size());
    for (const auto& it : raw) {
        if (park_keep >= 0 && std::max(it.second, 0) == park_keep) continue;   // (the solo session, -1, is slot 0's)
        candidates.push_back({it.second, it.first, idle_kv_bytes(it.second), idle_expired(it.second), park_refused(it.second)});
    }
    const IdleYieldPlan plan = plan_idle_yield(candidates, busy_now(), kParkAfterBusy);
    if (plan.ripe.empty() && plan.preempt.empty()) return true;
    basalt::model::ModelSession& s = *sessions_[(size_t) b];
    int parked = 0;
    bool ok = true;
    if (!plan.ripe.empty() && s.prompt_room_wanted(tokens) > 0) {
        for (const int slot : plan.ripe) {
            bool beside_failed = false;
            const bool left = pool_park(slot, true, &beside_failed);
            ok = !beside_failed;
            if (left) ++parked;
            if (!ok || (left && s.prompt_room_wanted(tokens) == 0)) break;
        }
    }
    int preempted = 0;
    if (ok && tokens > 0 && !plan.preempt.empty()) {
        std::vector<const basalt::model::ModelSession*> rem;
        rem.reserve(plan.preempt.size());
        for (size_t i = 0; i < plan.preempt.size(); ++i) {
            rem.clear();
            for (size_t j = i; j < plan.preempt.size(); ++j)
                rem.push_back(sessions_[(size_t) (plan.preempt[j] >= 0 ? plan.preempt[j] : 0)].get());
            if (s.prompt_preempt_wanted(0, tokens, rem.data(), (int) rem.size()) == 0) break;
            bool beside_failed = false;
            const bool left = pool_park(plan.preempt[i], true, &beside_failed);
            ok = !beside_failed;
            if (left) ++preempted;
            if (!ok) break;
        }
    }
    if (ok && preempted > 0) s.kv_room_take();
    if (parked + preempted > 0)
        basalt::log::info("basalt serve", "KV pool: %d idle conversations left VRAM for a read of %lld tokens (%s)",
                          parked + preempted, (long long) tokens, s.kv_pool_line().c_str());
    return ok;
}

/// Idle conversations without a turn for --conversation-idle-seconds leave VRAM: to a tier that takes them, else
/// dropped (pool_park). pool_idle offers every model's, where idle_slots needs a session that reports kv_above_base.
/// True when one left.
bool SessionRuntime::expire_idle_conversations() {
    if (o.conversation_idle_seconds <= 0) return false;
    int left = 0;
    for (const auto& it : pool_idle(-1, true)) {
        const int b = it.second;
        if (!idle_expired(b)) continue;
        basalt::log::info("basalt serve", "KV pool: %s's idle conversation had no turn for %.0f s",
                          b >= 0 ? ("slot " + std::to_string(b)).c_str() : "the solo session", idle_wall_s(b));
        bool failed = false;
        if (pool_park(b, false, &failed)) ++left;
        if (failed) break;
    }
    if (left > 0) {
        if (!sessions_.empty()) sessions_[0]->kv_room_take();
        kv_ceiling_note();
    }
    return left > 0;
}

/// The active slots waiting for KV pool room: either preempted (swapped out) or not backed in the last round
/// (none: a new batch request may take free room).
int SessionRuntime::pool_waiting() const {
    int n = 0;
    for (size_t b = 0; b < bs.size(); ++b) {
        const bool not_ready = b < pool_ready_.size() && !pool_ready_[b];
        n += bs[b].active && (bs[b].swapped || not_ready);
    }
    return n;
}

/// Whether any batch slot runs a request (one that may yet give its room back).
bool SessionRuntime::batch_running() const {
    for (const BSlot& sl : bs)
        if (sl.active) return true;
    return false;
}

/// --draft-log FILE, opened once.
FILE* SessionRuntime::draft_log() {
    static FILE* const f = basalt::platform::open_file_utf8(basalt::core::diagnostic_names().draft_log, "a");
    return f;
}

// one reply line per command: the model's own when it writes one, else the short line
bool SessionRuntime::model_reply(long long reserve, int64_t slots, std::string* reply) {
    std::string own = session().take_vram_line();
    if (own.empty()) return memory_reply(reserve, slots, reply);
    if (reply != nullptr) *reply = own;
    else std::fputs(own.c_str(), stdout);
    return true;
}

bool SessionRuntime::memory_reply(long long reserve, int64_t slots, std::string* reply) {
    size_t free_b = 0, total_b = 0;
    basalt::core::gpu_mem_info(&free_b, &total_b);
    char line[160];
    char held[48] = "";   // a session with no cache names no slots
    if (slots >= 0) std::snprintf(held, sizeof held, " expert_slots=%lld", (long long) slots);
    std::snprintf(line, sizeof line, "VRAM reserve_mib=%lld%s vram_free_mib=%lld\n", reserve, held,
                  (long long) (free_b >> 20));
    if (reply != nullptr) *reply = line;
    else std::fputs(line, stdout);
    return true;
}

}  // namespace basalt::program::serve
