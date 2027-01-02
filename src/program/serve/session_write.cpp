// src/program/serve/session_write.cpp - the session server's writes of a conversation: its capture, the streamed write
// and the one beside the slots' windows, parking, the slots' copies and the checkpoints.
#include "card_kv.hpp"
#include "park_checkpoints.hpp"
#include "park_mount.hpp"
#include "session_runtime.hpp"

#include <cstdint>
#include <vector>

namespace basalt::program::serve {

std::vector<SessionRuntime::CardFacts> SessionRuntime::card_facts() {
    std::vector<CardFacts> out;
    std::vector<int> devices;
    for (const basalt::model::ModelSession::CardExperts& c : sessions_[0]->experts_by_card()) {
        out.push_back({c.device, c.slots, 0.0, c.bytes, 0});
        devices.push_back(c.device);
    }
    // every KV byte a card holds: its sessions' pages and a KV floor's that none maps
    std::vector<std::vector<basalt::model::ModelSession::CardKv>> mapped;
    for (const auto& s : sessions_) mapped.push_back(s->kv_by_card());
    const std::vector<int64_t> kv = card_kv_bytes(devices, mapped, sessions_[0]->kv_unmapped_by_card());
    for (size_t i = 0; i < out.size(); ++i) out[i].kv_bytes = kv[i];
    return out;
}

/// The session's conversation as an image: its running state and its positional state by layer.
bool SessionRuntime::capture(basalt::core::SavedConversation& image, const std::vector<int32_t>& ids, const std::vector<ImgKey>& imgs,
             const std::vector<ConvCheckpoint>& cks, uint64_t adapter, std::string& e,
             basalt::core::ConversationSegmentPool* pool, bool reuse_restored) {
    const int64_t positions = (int64_t) ids.size();
    const bool retained = reuse_restored && conversations->peek_reuse(&session()) != nullptr;
    // A retained capture admits its growth peak; warm credit only funds fresh captures.
    const bool warm = o.conversation_cache_prefault_mib > 0 && pool == nullptr && !retained;
    if (warm) {
        finish_park_prefault(true);
        pool = &conversations->segment_pool();
    }
    struct ClearWarm {
        basalt::core::ConversationSegmentPool* pool;
        ~ClearWarm() { if (pool) pool->clear(false); }
    } clear_warm{warm ? pool : nullptr};
    const size_t warm_before = warm ? pool->bytes() : 0;
    image.live.ids = ids;
    image.live.imgs = imgs;
    state_refused = false;
    basalt::model::Result r = save_running_now(image.live.state_a, positions);
    if (!r.ok()) state_refused = true;   // a model that keeps no running state, or none at this position
    if (r.ok()) {
        // Only callers admitting the retained buffers' allocation peak may reuse them.
        auto reuse = conversations->take_reuse(&session());
        if (!reuse_restored) reuse = {};
        size_t reused = 0;
        r = pool ? session().save_park_cells(image.kv, positions, pool)
                 : reuse_restored ? session().save_reusing_cells(image.kv, positions, reuse, &reused)
                                  : session().save_cells(image.kv, positions);
        if (r.ok() && reused) {
            size_t payload = 0;
            for (const auto& layer : image.kv)
                payload += layer.k.size() + layer.v.size() + layer.k_scale.size() + layer.v_scale.size() + layer.pooled.size();
            basalt::log::info("basalt serve", "park KV: retained_bytes=%zu copied_bytes=%zu unchanged_tokens=%lld",
                              reused, payload - reused, (long long) reuse.unchanged_tokens);
        }
    }
    if (!r.ok() && r.status == basalt::model::Status::NotImplemented) state_refused = true;
    if (!r.ok()) { e = r.message; return false; }
    if (warm) {
        const size_t reused = warm_before - pool->bytes();
        basalt::log::info("basalt serve", "park KV: reused %zu KiB warm allocations", reused >> 10);
    }
    image.checkpoints = cks;
    image.adapter = adapter;
    return true;
}

// The tier must hold the whole image, but host RAM only pays for growth beyond the buffers already here.
// Shedding may drop retained K/V between attempts, so check this session's credit again on each retry.
size_t SessionRuntime::park_capture_need(size_t peak, size_t warm_credit) {
    const auto* reuse = conversations->peek_reuse(&session());
    const size_t credit = reuse ? reuse->bytes() : warm_credit;
    return peak - std::min(peak, credit) + park_prefault_inflight_bytes();
}

bool SessionRuntime::slot_park_fits(size_t bytes, std::vector<ConvCheckpoint>& cks, bool merge_solo, size_t warm_credit,
                                    std::optional<size_t>* tier_charge) {
    if (tier_charge) tier_charge->reset();
    if (!conversations->enabled()) return true;
    // Charge the checkpoints before moving them out of a still-live conversation. The solo prefix merge can
    // retain at most all its checkpoints; reserve their metadata so capture cannot exceed this bound on append.
    if (merge_solo) {
        try {
            cks.reserve(cks.size() + solo_checks().size());
        } catch (const std::bad_alloc&) {
            return false;
        }
    }
    bytes += cks.capacity() * sizeof(ConvCheckpoint);
    for (const auto& c : cks) bytes += c.bytes();
    if (merge_solo)
        for (const auto& c : solo_checks()) bytes += c.bytes();
    if (tier_charge) *tier_charge = bytes;
    return conversations->can_fit_slot(bytes, warm_credit);
}

/// The session's conversation written to the disk tier from where it is, a write buffer at a time: its running state
/// copied out, its cells read from the session's buffers (ModelSession::cells_source), no image of it in RAM.  The
/// request waits for the write, whose progress is its heartbeat.  With `failed` the batch slots decode beside it
/// (write_beside) when they can; `failed` then tells a failed window, which ends the request.  True when the disk
/// tier holds it afterwards.
bool SessionRuntime::write_from_session(const std::vector<int32_t>& ids, const std::vector<ImgKey>& imgs,
                        const std::vector<ConvCheckpoint>& cks, uint64_t adapter, std::string& e, bool* failed) {
    const int64_t positions = (int64_t) ids.size();
    basalt::core::SavedConversation head;   // the running state: the tokens and checkpoints are read where they are
    head.adapter = adapter;
    try {
        if (const basalt::model::Result r = save_running_now(head.live.state_a, positions); !r.ok()) {
            e = r.message;
            return false;
        }
        basalt::core::ConversationSource src = basalt::core::conversation_image_source(head);
        src.ids = &ids;
        src.imgs = &imgs;
        for (const ConvCheckpoint& c : cks) src.checkpoints.push_back(&c);
        if (const basalt::model::Result r = session().cells_source(src.kv, positions); !r.ok()) {
            e = r.message;
            return false;
        }
        src.known_blocks = known_disk_blocks(active_, disk.identity(), adapter, src.geometry, src.layer_lo, src.layer_hi,
                                             ids, imgs, positions);
        basalt::core::ConversationStore::DiskBlocks written;
        bool ok = false;
        if (failed != nullptr && writes_beside(src)) ok = write_beside(src, e, *failed, &written);
        // no window runs in this write, so nothing trims the checkpoints `src` points at: checks_read is write_beside's
        else ok = disk.write(src, e, [] { basalt::core::progress_beat(); }, &written);
        if (ok && !written.keys.empty())
            set_disk_prefix(active_, disk.identity(), adapter, src.geometry, src.layer_lo, src.layer_hi,
                            ids, imgs, written, session().disk_immutable_cells(positions));
        return ok;
    } catch (const std::bad_alloc&) {
        e = "allocation failed";
        return false;
    }
}

/// Whether the batch slots can decode beside a write of the active session's `src`: some run, none of them is that
/// session, and no layer of it reads a buffer their windows write.
bool SessionRuntime::writes_beside(const basalt::core::ConversationSource& src) const {
    if (!batch_running() || ((size_t) active_ < bs.size() && bs[(size_t) active_].active)) return false;
    for (const basalt::core::ConversationKvSource& k : src.kv)
        if (k.shared) {
            basalt::log::info("basalt serve", "conversation cache: the slots wait for a write from the session "
                              "(a layer of it is read where their windows write)");
            return false;
        }
    return true;
}

void SessionRuntime::limit_disk_prefix(int slot, int64_t first_dirty) {
    if (slot < 0 || (size_t) slot >= disk_prefix_.size()) return;
    DiskPrefixTrack& t = disk_prefix_[(size_t) slot];
    if (t.blocks.empty()) { t.unchanged_tokens = 0; return; }
    t.unchanged_tokens = std::min(t.unchanged_tokens, first_dirty);
    constexpr int64_t kBlock = basalt::core::ConversationStore::kBlockCells;
    const size_t keep = t.unchanged_tokens > 0 ? std::min<size_t>(t.blocks.size(), (size_t) (t.unchanged_tokens / kBlock)) : 0;
    if (keep == 0) {
        t = {};
    } else if (keep < t.blocks.size()) {
        t.blocks.resize(keep);
        const int64_t keep_ids = (int64_t) keep * kBlock;
        t.ids.resize((size_t) keep_ids);
        // known_disk_blocks compares only images below the retained prefix. Trimming must not allocate.
    }
}

void SessionRuntime::clear_disk_prefixes() {
    for (DiskPrefixTrack& t : disk_prefix_) t = {};
}

void SessionRuntime::set_disk_prefix(int slot, uint64_t store_id, uint64_t adapter, const std::array<int64_t, 18>& geometry,
                                     int64_t layer_lo, int64_t layer_hi, const std::vector<int32_t>& ids,
                                     const std::vector<ImgKey>& imgs, const basalt::core::ConversationStore::DiskBlocks& db,
                                     int64_t immutable_tokens) {
    if (slot < 0 || (size_t) slot >= disk_prefix_.size()) return;
    constexpr int64_t kBlock = basalt::core::ConversationStore::kBlockCells;
    const int64_t safe = std::min<int64_t>({immutable_tokens, (int64_t) ids.size(), db.stored_tokens});
    const size_t n_blocks = safe > 0 ? std::min<size_t>(db.keys.size(), (size_t) (safe / kBlock)) : 0;
    DiskPrefixTrack& t = disk_prefix_[(size_t) slot];
    if (n_blocks == 0) { t = {}; return; }
    try {
        const int64_t n_ids = (int64_t) n_blocks * kBlock;
        DiskPrefixTrack fresh;
        fresh.store_id = store_id;
        fresh.adapter = adapter;
        fresh.geometry = geometry;
        fresh.layer_lo = layer_lo;
        fresh.layer_hi = layer_hi;
        fresh.ids.assign(ids.begin(), ids.begin() + (std::ptrdiff_t) n_ids);
        fresh.imgs = imgs_below(imgs, n_ids);
        fresh.blocks.assign(db.keys.begin(), db.keys.begin() + (std::ptrdiff_t) n_blocks);
        fresh.unchanged_tokens = safe;
        t = std::move(fresh);
    } catch (const std::bad_alloc&) {
        t = {};
    }
}

std::vector<uint64_t> SessionRuntime::known_disk_blocks(int slot, uint64_t store_id, uint64_t adapter,
                                                        const std::array<int64_t, 18>& geometry, int64_t layer_lo,
                                                        int64_t layer_hi, const std::vector<int32_t>& ids,
                                                        const std::vector<ImgKey>& imgs, int64_t positions) {
    if (slot < 0 || (size_t) slot >= disk_prefix_.size()) return {};
    const DiskPrefixTrack& t = disk_prefix_[(size_t) slot];
    if (t.blocks.empty() || t.store_id != store_id || t.adapter != adapter || t.geometry != geometry ||
        t.layer_lo != layer_lo || t.layer_hi != layer_hi)
        return {};
    constexpr int64_t kBlock = basalt::core::ConversationStore::kBlockCells;
    const int64_t safe = std::min<int64_t>({t.unchanged_tokens, session().disk_immutable_cells(positions),
                                            positions, (int64_t) ids.size()});
    const size_t n_blocks = safe > 0 ? std::min<size_t>(t.blocks.size(), (size_t) (safe / kBlock)) : 0;
    if (n_blocks == 0) return {};
    const int64_t prefix_len = (int64_t) n_blocks * kBlock;
    if (t.ids.size() < (size_t) prefix_len ||
        !basalt::core::conversation_ids_equal(t.ids.data(), (size_t) prefix_len, ids.data()) ||
        imgs_below(imgs, prefix_len) != imgs_below(t.imgs, prefix_len))
        return {};
    return std::vector<uint64_t>(t.blocks.begin(), t.blocks.begin() + (std::ptrdiff_t) n_blocks);
}

/// disk.write of `src` with the batch slots' windows between its pieces, as between a prompt's chunks
/// (prompt_decode_windows, after each kBesideWriteGap of writing), and while it waits for the writer thread as often
/// as the store calls back: a write of gigabytes holds them back a piece at a time instead of for its whole length.
/// The windows run the other sessions and leave this one's buffers alone; no idle conversation leaves VRAM in them
/// (pool_idle), whose park would wait for this write.  `failed`: a window failed, which ends the write.
bool SessionRuntime::write_beside(basalt::core::ConversationSource& src, std::string& e, bool& failed,
                                  basalt::core::ConversationStore::DiskBlocks* blocks_out) {
    failed = false;
    auto seg = Clock::now();
    int64_t windows = 0;
    double window_ms = 0;
    const auto tick = [&] {
        basalt::core::progress_beat();
        if (failed || Clock::now() - seg < kBesideWriteGap) return;
        const auto t0 = Clock::now();
        try {   // (the store takes an allocation failure for its own write's: one in a window ends the request)
            failed = !prompt_decode_windows(seg, [&] { return read_window_ready(); }, [&] {
                ++windows;
                return next_batch_window();
            });
        } catch (const std::bad_alloc&) {
            failed = true;
        }
        window_ms += std::chrono::duration<double, std::milli>(Clock::now() - t0).count();
        seg = Clock::now();
    };
    const auto stop = [&failed](basalt::core::ConversationBytes& b) {   // a window that failed ends the write
        if (b.read)
            b.read = [r = std::move(b.read), &failed](uint64_t o, uint8_t* d, uint64_t n) { return !failed && r(o, d, n); };
        if (b.view)
            b.view = [v = std::move(b.view), &failed](uint64_t o, uint64_t n) -> const uint8_t* {
                return failed ? nullptr : v(o, n);
            };
    };
    for (auto& b : src.live) stop(b);
    for (auto& k : src.kv)
        for (auto& b : k.parts) stop(b);
    checks_read = true;   // `src` points at the checkpoints: a turn end a window saves waits with its trim
    const uint64_t bytes = src.bytes();
    const bool ok = disk.write(src, e, tick, blocks_out);
    checks_read = false;
    trim_check_pool();   // `src` is not read past this
    if (windows > 0)
        basalt::log::info("basalt batch", "%lld windows (%.0f ms) beside a disk-tier write of %.2f GB", (long long) windows,
                          window_ms, (double) bytes / 1e9);
    if (failed) e = kBesideFailed;
    return ok && !failed;
}

/// write_from_session after what decides before anything makes room for it: a write the disk tier refuses at once
/// is not begun, and RAM for it is made as for any step of the disk tier (admit_streamed).  `what` names the step
/// in the log; `say`: whether a refusal or a failure is said (an idle conversation is asked again and again).
/// Refused without a word while a write from a session is going on (a window beside it asks): the disk tier takes
/// one at a time, and making room would wait for that one. Image mode leaves the queued route available.
/// `failed` as write_from_session's.
bool SessionRuntime::write_streamed(const std::vector<int32_t>& ids, const std::vector<ImgKey>& imgs,
                    const std::vector<ConvCheckpoint>& cks, uint64_t adapter, basalt::core::ConversationFloor floor,
                    const char* what, std::string& e,
                    bool say, bool* failed, bool* refused_before, basalt::core::Admission* admit_why) {
    if (refused_before) *refused_before = false;
    if (admit_why) *admit_why = {};
    if (park_mode_route() == ParkModeRoute::Image) {
        e = "image mode requires a queued snapshot";
        if (refused_before) *refused_before = true;
        return false;
    }
    if (disk.writing_here()) {
        e = "a write from a session is going on";
        if (refused_before) *refused_before = true;
        return false;
    }
    const size_t least = least_written((int64_t) ids.size());
    if (!disk.may_take(least)) {
        if (say)
            basalt::log::info("basalt serve", "conversation cache: %zu tokens not written to disk (%zu MiB do not fit "
                              "the disk tier)", ids.size(), least >> 20);
        if (refused_before) *refused_before = true;
        return false;
    }
    // the write's buffers and the running state, which is copied out first
    const uint64_t need = basalt::core::ConversationStore::write_bytes(ids.size()) + session().running_bytes();
    basalt::core::Admission why;
    if (!admit_streamed(need, floor, &why)) {
        if (admit_why) *admit_why = why;
        if (say) refuse_parking(why, what, ids.size(), need);
        if (refused_before) *refused_before = true;
        return false;
    }
    parking_admitted();
    if (!write_from_session(ids, imgs, cks, adapter, e, failed)) {
        if (say && !(failed && *failed)) basalt::log::warn("basalt serve", "conversation cache: not written to disk (%s)", e.c_str());
        return false;
    }
    return true;
}

// The outgoing conversation leaves the session for the RAM tier, or the disk tier when there is no RAM tier or
// no room in it.  One written from the session has the batch slots decode beside it (write_beside).
bool SessionRuntime::park_current(size_t held, int64_t kept) {
    ckd_finish();   // a turn checkpoint's state may still be on its way to the host
    if (!live_ok || live.empty()) return true;
    if (o.conversation_cache_min_tokens > 0 && (int64_t) live.size() < o.conversation_cache_min_tokens) return true;
    if (basalt::core::conversation_keeps_latest_turn(checks, kept)) return true;
    const bool ram_on = conversations->enabled();
    if (!ram_on && !disk.enabled()) return park_untiered();
    const auto t0 = ram_on ? Clock::now() : Clock::time_point{};
    if (ram_on) {
        const auto cover = conversations->covers_park(live, live_imgs, checks, adapter_cached);
        if (!cover) (void) conversations->reclaim_loan(&session(), live, live_imgs, checks, adapter_cached);
        const size_t dropped = cover
            ? conversations->refresh_park(*cover, live, live_imgs, checks, adapter_cached)
            : conversations->drop_superseded(live, live_imgs, checks, adapter_cached);
        if (dropped)
            basalt::log::info("basalt serve", "conversation cache: dropped %zu superseded cop%s of this "
                              "conversation; parked=%zu", dropped, dropped == 1 ? "y" : "ies", conversations->size());
        release_park_heap();
        if (cover) {
            if (dropped) report_conversations();
            return true;
        }
    }
    const bool disk_wants = disk.enabled() && !disk_has(live, live_imgs, checks, adapter_cached);
    bool to_disk = !ram_on;
    if (to_disk && !disk_wants) return true;
    const int64_t positions = (int64_t) live.size();
    size_t warm_credit = park_warm_credit(positions, active_slot());
    if (conversations->peek_reuse(&session())) {
        // Clamp retained prefix to the saved extent (a stopped read may rewind behind the restored end).
        conversations->limit_reuse(positions, &session());
        if (conversations->peek_reuse(&session())) {
            // Restored buffers save D2H copies. Do not credit warm segments they will not consume.
            shed_park_pool();
            warm_credit = 0;
        }
    }
    const size_t fresh_cells = session().cells_capture_bytes(positions, nullptr);
    size_t cell_peak = session().cells_capture_bytes(positions, conversations->peek_reuse(&session()));
    if (cell_peak == SIZE_MAX) {
        conversations->limit_reuse(0, &session());
        cell_peak = fresh_cells;
    }
    const size_t base = session().running_bytes() + cell_peak +
                        live.size() * sizeof(int32_t) + live_imgs.size() * sizeof(ImgKey);
    StridesAside<ConvCheckpoint> aside(checks);   // back in the chain when the park is over, whatever it keeps
    const auto chain = park_checkpoint_bytes(checks);
    size_t estimate = base + chain.image;
    size_t allocation = base + chain.allocation;
    const auto floor = basalt::core::ConversationFloor::combine(
        basalt::core::ConversationFloor::exact((uint64_t) o.conversation_cache_min_free_mib << 20),
        disk.enabled() ? disk_floor : basalt::core::ConversationFloor{});
    // Optional retained buffers (whether kept from a solo restore or reclaimed from a multi-slot loan) must not make
    // a park fail admission or trigger extra evictions when a fresh copy fits. The retained buffer is already resident
    // in RAM, so only the additional growth above it consumes new host RAM.
    if (const auto* reuse = conversations->peek_reuse(&session())) {
        const size_t new_ram = allocation - std::min(allocation, reuse->bytes());
        if ((ram_on && !conversations->keeps_reuse(estimate, held, warm_credit)) || !capture_admit(new_ram, floor)) {
            conversations->limit_reuse(0, &session());
            release_park_heap();
            const size_t extra = cell_peak > fresh_cells ? cell_peak - fresh_cells : 0;
            cell_peak = fresh_cells;
            estimate -= extra;
            allocation -= extra;
        }
    }
    const auto reuse_credit = [&]() -> size_t {
        const auto* reuse = conversations->peek_reuse(&session());
        return reuse ? reuse->bytes() : 0;
    };
    // the strides go along only to the RAM tier, and only where it has room for them beside what it and the request hold:
    // not where --conversation-cache-park-mode stream writes the park from the session
    const auto more = park_checkpoint_bytes(aside.strides);
    if (more.image && ram_on && !(disk_wants && park_prefers_stream()) &&
        park_strides_fit(*conversations, estimate, more.image, held, !disk.enabled() && !warm_credit) &&
        capture_admit(allocation + more.allocation - std::min(allocation, reuse_credit()), floor)) {
        estimate += more.image;
        allocation += more.allocation;
        aside.put_back();
    }
    size_t warm_extra = o.conversation_cache_prefault_mib > 0
        ? conversations->prefault_bytes() - warm_credit : 0;
    // Discard the optional reserve before it could displace a useful park.
    if (warm_extra && estimate > conversations->prefault_room() + warm_credit) {
        shed_park_pool();
        warm_credit = 0;
    }
    // what the disk tier needs held in RAM is only until the writer has it, so it asks the RAM guard's floor, not the
    // RAM tier's
    const basalt::core::ConversationFloor guard = guard_park_floor();
    // What decides here is whether the RAM tier could hold this image at all, not whether it is empty: an image
    // larger than the tier's budget has no RAM home to make room for, so a whole-image copy of it would only sit in
    // the writer's queue until it is written.
    const bool tier_refuses = !conversations->holds(estimate, held, warm_credit);
    // the writer's queue would drop a whole image larger than --conversation-cache-disk-queue-mib, and a write from
    // the session never pays that cap: only a park already bound for the disk tier (no RAM tier to hold it) trades
    // its whole image for a stream.  A park the RAM tier would hold keeps that hit whatever the queue cap is.
    const bool queue_refuses = to_disk && estimate > disk_queue_cap();
    enum class StreamParkResult { Stored, RefusedBefore, Failed, RequestFailed };
    auto stream_park = [&](std::string& se) {
        bool failed = false, refused_before = false;
        const bool stored = write_streamed(live, live_imgs, checks, adapter_cached, guard, "parking", se, true, &failed,
                                           &refused_before);
        if (failed) {   // as a failed window beside a prompt read: the request ends
            err = se;
            return StreamParkResult::RequestFailed;
        }
        if (stored) return StreamParkResult::Stored;
        return refused_before ? StreamParkResult::RefusedBefore : StreamParkResult::Failed;
    };
    auto report_stream_park = [&](StreamParkResult result, Clock::time_point from) {
        basalt::log::info("basalt serve", "conversation cache: %s %zu tokens in %.1f ms; parked=%zu bytes=%zu "
                          "evictions=%zu (RAM tier), %s", result == StreamParkResult::Stored ? "parked" : "skipped",
                          live.size(), std::chrono::duration<double, std::milli>(Clock::now() - from).count(),
                          conversations->size(), conversations->bytes(), conversations->evictions(),
                          result == StreamParkResult::Stored ? "written from the session to disk" : "no disk park kept");
        report_conversations();
    };
    bool stream_tried = false;
    bool stream_refused_before = false;   // a pre-capture stream refused before it began: nothing was written
    // RAM does not admit the whole image: what the disk tier takes is written from the session instead, before the
    // RAM tier makes room for an image that will not come
    if (disk_wants && chosen_park_route(session().streams_cells(), tier_refuses || queue_refuses,
                                        capture_admit(allocation - std::min(allocation, reuse_credit()), floor)) ==
                      basalt::program::serve::ParkRoute::Stream) {
        stream_tried = true;
        const auto t0 = Clock::now();
        std::string se;
        const auto result = stream_park(se);
        if (result == StreamParkResult::RequestFailed) return false;
        if (result != StreamParkResult::RefusedBefore) {
            report_stream_park(result, t0);
            return true;
        }
        stream_refused_before = true;   // the post-capture stream may still be asked once the image exists
        // Refused before it began - a write from a session already going on, the disk tier's own byte check, or RAM
        // for the write's buffers - so nothing was written and no admission was spent: the routes below are the ones
        // the whole image would have been offered, which is why a park the stream could not make is not a park lost.
        basalt::log::info("basalt serve", "conversation cache: %zu tokens not written from the session (%s); the park "
                          "is offered to the RAM tier and the writer's queue instead", live.size(),
                          se.empty() ? "the disk tier or RAM would not take the write" : se.c_str());
    }
    const bool ram_room = !to_disk && conversations->make_room(estimate, held, warm_credit);
    release_park_heap();
    if (!to_disk && !ram_room && disk_wants) to_disk = true;
    size_t disk_estimate = estimate + (o.conversation_cache_prefault_mib > 0
        ? conversations->segment_pool().bytes() - warm_credit : 0);
    if (to_disk && disk_estimate > estimate &&
        (!disk.fits(disk_estimate, disk_queue_cap()) || !disk.takes(disk_estimate, disk_queue_cap()))) {
        // Optional unused warm buffers must not prevent a useful disk capture.
        shed_park_pool();
        warm_credit = 0;
        disk_estimate = estimate;
    }
    // no copy off the card that the writer drops: the check it fails is named, with the backlog behind it, because a
    // park that reaches neither tier is gone and the one line that says so is worth its bytes
    if (to_disk && !disk.fits(disk_estimate, disk_queue_cap())) {
        basalt::log::warn("basalt serve", "conversation cache: the outgoing conversation of %zu tokens (%llu MiB) is "
                          "not written to disk: %s; %llu MiB wait for the writer, whose queue holds %lld MiB, and "
                          "%.1f GiB are free in %s", live.size(), (unsigned long long) (disk_estimate >> 20),
                          basalt::core::ConversationStore::room_text(disk.put_room(disk_estimate, disk_queue_cap())),
                          (unsigned long long) (disk.queued_bytes() >> 20),
                          (long long) o.conversation_cache_disk_queue_mib,
                          (double) disk.volume_free() / 1073741824.0, o.conversation_cache_dir.c_str());
        return true;
    }
    if (to_disk && !disk.takes(disk_estimate, disk_queue_cap())) {
        basalt::log::warn("basalt serve", "conversation cache: the outgoing conversation of %zu tokens (%llu MiB) is "
                          "not written to disk: %llu MiB still wait for the writer, whose queue holds %lld MiB "
                          "(--conversation-cache-disk-queue-mib)", live.size(), (unsigned long long) (estimate >> 20),
                          (unsigned long long) (disk.queued_bytes() >> 20),
                          (long long) o.conversation_cache_disk_queue_mib);
        return true;
    }
    if (!to_disk && !ram_room) return true;
    // Try the RAM tier after dropping its optional reserve, then the disk tier's guard floor.
    if (!capture_admit(park_capture_need(allocation, warm_credit), to_disk ? guard : floor)) {
        shed_park_pool();
        warm_credit = 0;
    }
    const size_t need = park_capture_need(allocation, warm_credit);
    // RAM short for the RAM tier: the disk tier takes it, its image held only until the writer has it (pool_park)
    if (!to_disk && disk_wants && !capture_admit(need, floor) && disk.fits(estimate, disk_queue_cap()) &&
        disk.takes(estimate, disk_queue_cap()) && capture_admit(need, guard))
        to_disk = true;
    // The outgoing conversation arrives at a full RAM tier: shed the parked conversations that fit least before
    // refusing it. Without this the physical-RAM gate closes on every new park while every old one keeps its
    // space, and the request re-reads its whole prompt on the next turn (#1129, whose shed the shared park path
    // dropped). The disk tier, where it can take the image, was already preferred above.
    if (!admit_parking(need, to_disk ? guard : floor, "parking", live.size(), estimate, /*shed=*/!to_disk)) return true;
    basalt::core::SavedConversation image;
    if (!capture(image, live, live_imgs, checks, adapter_cached, err, nullptr, true)) {
        if (!state_refused) return false;
        // not a failure of the request: the conversation is read again if it comes back
        note_state_refused("parking a conversation", err);
        err.clear();
        return true;
    }
    if (to_disk) {
        // SavedConversation::bytes() charges vector capacities; recheck the actual image before queuing it.
        bool queue_put = true;
        if (basalt::program::serve::spill_streams_after_capture(
                park_mode_route(), session().streams_cells(), stream_tried && !stream_refused_before,
                image.bytes(), disk_queue_cap())) {
            const auto t0 = Clock::now();
            std::string se;
            const auto result = stream_park(se);
            if (result == StreamParkResult::RequestFailed) return false;
            if (result == StreamParkResult::Stored) image = {};
            if (result != StreamParkResult::RefusedBefore) {
                report_stream_park(result, t0);
                return true;
            }
            // Refused before it began, and image.bytes() > queue_cap is the reason this branch runs:
            // disk.put would refuse the same image, so offering it to the queue keeps nothing.
            // Drop the capture and say so; the request itself is unaffected.
            queue_put = false;
            image = {};
            basalt::log::warn("basalt serve", "conversation cache: the post-capture stream of %zu tokens was refused "
                              "before it began (%s); the captured image is larger than the writer's queue cap, so "
                              "neither route keeps this park", live.size(),
                              se.empty() ? "the disk tier or RAM would not take the write" : se.c_str());
        }
        if (queue_put) (void) disk.put(std::move(image), disk_queue_cap());
    } else {
        const size_t bytes = image.bytes();
        if (conversations->put(std::move(image), held))
            basalt::log::info("basalt serve", "conversation cache: the outgoing conversation of %zu tokens went to RAM (%.0f MiB) in %.0f ms",
                              live.size(), (double) bytes / 1048576.0,
                              std::chrono::duration<double, std::milli>(Clock::now() - t0).count());
    }
    report_conversations();
    for (auto& s : conversations->take_spilled())
        if (!disk_has(s.live.ids, s.live.imgs, s.checkpoints, s.adapter)) disk.put(std::move(s), disk_queue_cap());
    release_park_heap();
    return true;
}

// With neither tier on, a one-slot server keeps the outgoing conversation in RAM as pool_park keeps an idle slot's:
// outside the RAM tier's budget, one at a time, while RAM stays above its floor. The turn after a request on another
// prefix then resumes from it instead of reading it again.
bool SessionRuntime::park_untiered() {
    if (bs.size() != 1) return true;
    const auto t0 = Clock::now();
    size_t full_segments = 0;
    const size_t cells = session().park_cells_bytes((int64_t) live.size(), full_segments);
    size_t est = session().running_bytes() + cells + live.size() * sizeof(int32_t) + live_imgs.size() * sizeof(ImgKey);
    StridesAside<ConvCheckpoint> aside(checks);
    est += park_checkpoint_bytes(checks).allocation;
    est += park_prefault_inflight_bytes();   // cancellation can leave a segment in flight
    const basalt::core::ConversationFloor floor = untiered_park_floor();
    auto& pool = conversations->segment_pool();
    const auto more = park_checkpoint_bytes(aside.strides);
    if (more.allocation && capture_admit(est + more.allocation, floor)) {
        est += more.allocation;
        aside.put_back();
    }
    constexpr size_t segment = basalt::core::ConversationBuffer::segment_bytes;
    const size_t target = std::min(full_segments, est / segment);
    pool.trim(target, /*reclaim_heap=*/false);
    const size_t before_pool = pool.bytes();
    const size_t before_slot = conversations->slot_bytes();
    const bool dropped = conversations->drop_untiered_park(target * segment);
    const size_t recycled = pool.bytes() - std::min(pool.bytes(), before_pool);
    if (dropped && (!pool.bytes() || before_slot - std::min(before_slot, recycled) >= segment)) {
        (void) conversations->take_freed();
        basalt::platform::release_free_heap();
    }
    if ((!pool.bytes() || !capture_admit(est - pool.bytes(), floor)) && !capture_admit_shedding(est, floor)) {
        basalt::platform::release_free_heap();
        if (dropped) report_conversations();
        else report_park_pool();
        return true;
    }
    const size_t warm_bytes = pool.bytes();
    basalt::core::SavedConversation image;
    bool captured = false;
    try {
        captured = capture(image, live, live_imgs, checks, adapter_cached, err, warm_bytes ? &pool : nullptr);
    } catch (const std::bad_alloc&) {
        captured = false;
        err = "out of memory";
    }
    const size_t reused = warm_bytes - pool.bytes();
    pool.clear(/*reclaim_heap=*/false);
    if (!captured) {
        image = {};
        basalt::platform::release_free_heap();
        note_state_refused("parking an untiered conversation", err);
        err.clear();
        if (dropped) report_conversations();
        else report_park_pool();
        return true;
    }
    image.recycle_segments = full_segments != 0;
    const size_t bytes = image.bytes();
    conversations->put_slot(std::move(image), park_slots());
    basalt::log::info("basalt serve", "conversation cache: the outgoing conversation of %zu tokens went to RAM (%.0f MiB) in %.0f ms",
                      live.size(), (double) bytes / 1048576.0, std::chrono::duration<double, std::milli>(Clock::now() - t0).count());
    if (reused) basalt::log::info("basalt serve", "park KV: reused %zu MiB", reused >> 20);
    report_conversations();
    return true;
}

// slot 0 is the solo session, the only way a request reaches this with its state elsewhere
bool SessionRuntime::copy_to_slot(int b, const std::vector<int32_t>&, std::string& e) {
    if (b == 0) return true;
    e = "this model's slots copy no cells";
    return false;
}

/// The running state at `to`, kept in the chain; the oldest goes first past --prompt-cache.
bool SessionRuntime::checkpoint_at(int64_t to, ConvCheckpoint::Source source, const std::vector<int64_t>& prompt) {
    // a session with no running state (running_bytes() == 0, adapter.hpp) has nothing to checkpoint;
    // skip it the way reserve_checkpoints() already does, instead of failing the request with the
    // adapter's "this model keeps no checkpoint"
    if (o.prompt_cache <= 0 || to < 1 || session().running_bytes() == 0) return true;
    ckd_finish();   // the save before this one lands first; one that failed has left the chain
    if (touch_check(to, source)) return true;
    const std::vector<int32_t> ids(prompt.begin(), prompt.begin() + to);
    ConvCheckpoint c;
    if (!capture_check(session(), to, source, ids.data(), imgs_below(req_imgs, to), c)) {
        if (!state_refused) return false;
        note_state_refused("a prompt-cache checkpoint", err);
        err.clear();
        return true;
    }
    keep_check(std::move(c));
    return true;
}

/// The running state as it is now, into `to`: when this returns it has landed.
basalt::model::Result SessionRuntime::save_running_now(basalt::core::CheckpointBytes& to, int64_t pos) {
    basalt::core::RunningState rs;
    if (const basalt::model::Result r = session().running_state(pos, true, rs); !r.ok()) return r;
    to.resize(rs.bytes());
    std::memcpy(to.edit(), rs.head.data(), rs.head.size());
    std::string e;
    if (!basalt::core::running_copy_out(rs, to.edit(), e)) return {basalt::model::Status::Error, e};
    return {};
}

bool SessionRuntime::running_state_fits(int64_t pos, size_t saved) {
    basalt::core::RunningState rs;
    const auto result = session().running_state(pos, false, rs);
    return parked_state_sized(saved, result.status, result.ok() ? rs.bytes() : 0);
}

bool SessionRuntime::restore_slot_checkpoint(int b, const ConvCheckpoint& c) {
    const int prev = active_;
    struct RestoreActive {
        SessionRuntime* rt;
        int prev;
        ~RestoreActive() { rt->set_active(prev); }
    } guard{this, prev};
    set_active(b);
    basalt::model::Result r = restore_running_from(c.state_a, (int64_t) c.ids.size());
    if (r.ok()) r = session().set_history(c.ids.data(), (int64_t) c.ids.size());
    if (!r.ok()) err = r.message;
    return r.ok();
}

}  // namespace basalt::program::serve
