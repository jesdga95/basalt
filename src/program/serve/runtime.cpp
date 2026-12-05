// src/program/serve/runtime.cpp - lifecycle of the persistent engine.
#include "state.hpp"

#include "basalt/core/on_device.hpp"
#include "basalt/core/trace_recorder.hpp"

namespace basalt::program::serve {

Runtime::~Runtime() {
    stop_split_pipeline();
    reader_stop_.store(true);
    if (reader_.joinable()) reader_.join();
    // a save still in flight lands before the chains it writes into are freed (members go in reverse order: `bs`
    // before the deferrals); solo_out is nulled, its request is gone; skipped when the GPU never confirmed its work
    if (!basalt::core::gpu_left_running().load()) {
        solo_out = nullptr;
        ckd_finish();
    }
    if (basalt::core::trace::Recorder::get().running()) basalt::core::trace::Recorder::get().stop();
}

void Runtime::start_guard() {
    basalt::platform::stop_memory_watchdog();
    guard_floor = basalt::platform::ram_reserve();
    if (guard_floor > 0) basalt::platform::start_ram_guard(guard_floor);
    disk_floor = guard_floor + (1ull << 30);
    // what a stop's error compares against, to tell the engine's own growth from other programs'
    ready_avail = basalt::platform::available_memory();
    ready_rss = (uint64_t) basalt::platform::process_memory().rss_mib << 20;
    shed_drop = 0;
}

void Runtime::shed_if_low() {
    if (basalt::platform::ram_guard_level() == basalt::platform::RamLevel::Ok) return;
    const uint64_t drop = basalt::platform::ram_guard_drops();
    if (drop == shed_drop) return;
    shed_drop = drop;
    if (conversations) {
        const size_t parked = conversations->size();
        const size_t freed = conversations->clear();
        size_t to_disk = 0;
        for (auto& sc : conversations->take_spilled())
            if (disk.enabled() && !disk_has(sc.live.ids, sc.live.imgs, sc.checkpoints, sc.cvec) &&
                disk.put(std::move(sc), kDiskQueueCap))
                ++to_disk;
        if (freed > 0)
            basalt::log::info("basalt serve", "RAM guard: %zu parked conversations (%zu MiB) leave RAM, %zu of them "
                              "to disk", parked, freed >> 20, to_disk);
    }
    if (const size_t pooled = basalt::core::CheckpointBytes::allocator_type::release_pooled(); pooled > 0)
        basalt::log::info("basalt serve", "RAM guard: freed %zu MiB of checkpoint blocks kept for reuse",
                          pooled >> 20);
    const uint64_t before = basalt::platform::available_memory();
    basalt::platform::release_free_heap();
    const uint64_t after = basalt::platform::available_memory();
    basalt::log::info("basalt serve", "RAM guard: free heap returned to the OS, %lld MiB free now (%+lld MiB)",
                      (long long) (after >> 20), ((long long) after - (long long) before) / (1ll << 20));
}

bool Runtime::admit_streamed(uint64_t need, uint64_t floor, basalt::core::Admission* verdict) {
    if (capture_admit(need, floor, verdict)) return true;
    if (!disk.enabled() || !conversations) return false;
    const auto t0 = Clock::now();
    const auto beat = [] { basalt::core::progress_beat(); };
    // what holds RAM beside the parked conversations: the K/V kept for the next park, the images on their way to disk
    (void) conversations->take_reuse();
    for (auto& sc : conversations->take_spilled())
        if (!disk_has(sc.live.ids, sc.live.imgs, sc.checkpoints, sc.cvec)) disk.put(std::move(sc), kDiskQueueCap);
    disk.flush(beat);
    const auto moved = basalt::core::conversation_cache_to_store(
        *conversations, disk, std::max<int64_t>(disk_min_tokens(), o.conversation_cache_min_tokens),
        [&](const basalt::core::SavedConversation& c) {
            return disk_has(c.live.ids, c.live.imgs, c.checkpoints, c.cvec);
        },
        [&] {   // with what was just given up back at the OS
            (void) basalt::core::CheckpointBytes::allocator_type::release_pooled();
            basalt::platform::release_free_heap();
            return capture_admit(need, floor, verdict);
        },
        beat);
    if (moved.left > 0)
        basalt::log::info("basalt serve", "conversation cache: %zu parked conversations (%zu MiB) leave RAM to admit "
                          "%llu MiB above the %llu MiB floor, %zu of them written to disk in %.0f ms", moved.left,
                          moved.bytes >> 20, (unsigned long long) (need >> 20), (unsigned long long) (floor >> 20),
                          moved.written, std::chrono::duration<double, std::milli>(Clock::now() - t0).count());
    return moved.admitted;
}

bool Runtime::ckd_inflight(const void* key) const {
    if (key == nullptr) return false;
    if (ckd.pending() == key || ckd_peer.pending() == key) return true;
    for (int i = 0; i < ckd_further_n; ++i) if (ckd_further[i].pending() == key) return true;
    return false;
}

void Runtime::ckd_finish() {
    // every card's key first: a failed part belongs to whichever checkpoint its bytes were saved into
    std::vector<const void*> keys;
    if (const void* dst = ckd.pending()) keys.push_back(dst);
    if (const void* dst = ckd_peer.pending()) keys.push_back(dst);
    for (int i = 0; i < ckd_further_n; ++i) if (const void* dst = ckd_further[i].pending()) keys.push_back(dst);
    std::string ce;
    bool ok = true;
    const bool any = !keys.empty();
    if (ckd.pending() != nullptr) ok = ckd.finish(ce);
    if (ckd_peer.pending()) {
        const basalt::core::OnDevice on(ckd_peer_dev);
        ok = ckd_peer.finish(ce) && ok;
    }
    for (int i = 0; i < ckd_further_n; ++i) if (ckd_further[i].pending()) {
        const basalt::core::OnDevice on(ckd_further_dev[i]);
        ok = ckd_further[i].finish(ce) && ok;
    }
    if (!any || ok) return;
    basalt::log::error("basalt serve", "%s", ce.c_str());
    // the failed checkpoint lives in one of the chains the pool trims: a turn checkpoint sits in its slot's
    std::vector<std::vector<ConvCheckpoint>*> chains{&checks};
    if (solo_out != nullptr) chains.push_back(&solo_out->checks);
    for (BSlot& s : bs) chains.push_back(&s.checks);
    for (std::vector<ConvCheckpoint>* ch : chains)
        ch->erase(std::remove_if(ch->begin(), ch->end(),
                                 [&](const ConvCheckpoint& k) {
                                     return std::find(keys.begin(), keys.end(), k.state_a.data()) != keys.end();
                                 }), ch->end());
}

bool Runtime::touch_check(int64_t to, ConvCheckpoint::Source source) {
    for (ConvCheckpoint& c : checks)
        if ((int64_t) c.ids.size() == to) {   // a turn end or the root outranks a stride that landed on it
            c.used = ++check_clock;
            if (source > c.source) c.source = source;
            return true;
        }
    return false;
}

void Runtime::keep_check(ConvCheckpoint&& c) {
    c.used = ++check_clock;
    checks.push_back(std::move(c));
    while ((int) checks.size() > o.prompt_cache) {
        std::vector<uint64_t> stamps;
        stamps.reserve(checks.size());
        for (const ConvCheckpoint& k : checks) stamps.push_back(k.used);
        const size_t victim = basalt::program::conv_cache::eviction_victim(stamps.data(), stamps.size(), o.prompt_cache);
        if (ckd_inflight(checks[victim].state_a.data())) {
            ckd_finish();   // a failed save drops its own checkpoint: look again
            continue;
        }
        checks.erase(checks.begin() + (std::ptrdiff_t) victim);
    }
    trim_check_pool();
}

bool Runtime::capture_check(basalt::model::ModelSession& s, int64_t to, ConvCheckpoint::Source source, const int32_t* ids,
                            std::vector<ImgKey> imgs, ConvCheckpoint& c) {
    c.source = source;
    c.ids.assign(ids, ids + to);
    c.imgs = std::move(imgs);
    basalt::core::RunningState rs;
    state_refused = false;
    if (const basalt::model::Result r = s.running_state(to, true, rs); !r.ok()) {
        err = r.message;
        state_refused = true;
        return false;
    }
    c.state_a.resize(rs.bytes());
    std::memcpy(c.state_a.data(), rs.head.data(), rs.head.size());
    // each card's part on its own device
    const std::vector<basalt::core::SaveSegment> seg{{c.state_a.data() + rs.head.size(), rs.regions}};
    // every caller drains the pending save first (ckd_finish), so nothing but this checkpoint's own part is in flight here
    if (!ckd.save(seg, (cudaStream_t) rs.stream, c.state_a.data(), err)) return false;
    // a later card's part can fail while an earlier one is still on its way into these bytes, and the caller destroys
    // `c` (it is in no chain yet, so ckd_finish must not run here): let every part keyed to them land first
    const void* key = c.state_a.data();
    const auto settle = [this, key](std::string& fe) {
        if (ckd.pending() == key) ckd.finish(fe);
        if (ckd_peer.pending() == key) {
            const basalt::core::OnDevice on(ckd_peer_dev);
            ckd_peer.finish(fe);
        }
        for (int i = 0; i < kFurtherCkpt; ++i) if (ckd_further[i].pending() == key) {
            const basalt::core::OnDevice on(ckd_further_dev[i]);
            ckd_further[i].finish(fe);
        }
    };
    if (!rs.peer_regions.empty()) {
        const basalt::core::OnDevice on(rs.peer_device);
        ckd_peer_dev = rs.peer_device;
        const std::vector<basalt::core::SaveSegment> ps{{c.state_a.data() + rs.head.size() + rs.regions_bytes(), rs.peer_regions}};
        if (!ckd_peer.save(ps, (cudaStream_t) rs.peer_stream, c.state_a.data(), err)) {
            std::string fe;
            settle(fe);
            return false;
        }
    }
    size_t skip = rs.head.size() + rs.regions_bytes() + basalt::core::RunningState::sum(rs.peer_regions);
    int fi = 0;
    for (const basalt::core::RunningState::LaterCard& later : rs.further) {
        if (later.regions.empty()) continue;
        if (fi >= kFurtherCkpt) {
            ckd_further_n = fi;
            err = "a layer split runs on at most 8 cards";
            std::string fe;
            settle(fe);
            return false;
        }
        const basalt::core::OnDevice on(later.device);
        ckd_further_dev[fi] = later.device;
        const std::vector<basalt::core::SaveSegment> later_seg{{c.state_a.data() + skip, later.regions}};
        if (!ckd_further[fi].save(later_seg, (cudaStream_t) later.stream, c.state_a.data(), err)) {
            std::string fe;
            settle(fe);
            return false;
        }
        skip += basalt::core::RunningState::sum(later.regions);
        ++fi;
    }
    for (int i = fi; i < ckd_further_n; ++i) if (ckd_further[i].pending()) {
        const basalt::core::OnDevice on(ckd_further_dev[i]);
        if (!ckd_further[i].finish(err)) {
            std::string fe;
            settle(fe);
            return false;
        }
    }
    ckd_further_n = fi;
    return true;
}

void Runtime::note_state_refused(const char* what, const std::string& why) {
    static std::vector<std::string> said;
    const std::string key = std::string(what) + ": " + why;
    for (const std::string& k : said)
        if (k == key) return;
    said.push_back(key);
    basalt::log::warn("basalt serve", "%s skipped: %s (the conversation is read again when it returns)", what, why.c_str());
}

bool Runtime::slot_turn_checkpoint(int b) {
    BSlot& sl = bs[(size_t) b];
    if (o.prompt_cache <= 0) return true;
    ckd_finish();   // the save before this one lands first
    ConvCheckpoint c;
    if (!capture_check(slot_session(b), sl.p, ConvCheckpoint::kTurnEnd, sl.ids.data(), sl.imgs, c)) {
        if (!state_refused) return false;
        note_state_refused("a turn checkpoint", err);
        err.clear();
        return true;
    }
    c.used = ++check_clock;
    // the slot's shortest checkpoint stays (a system prompt other requests may share); its longest gives way to this one
    if (sl.checks.size() > 1) {
        size_t longest = 0;
        for (size_t i = 1; i < sl.checks.size(); ++i)
            if (sl.checks[i].ids.size() > sl.checks[longest].ids.size()) longest = i;
        sl.checks.erase(sl.checks.begin() + (std::ptrdiff_t) longest);
    }
    sl.checks.push_back(std::move(c));
    trim_check_pool();
    return true;
}

namespace {
// A checkpoint's running-state bytes, every card's part.
uint64_t state_bytes(const ConvCheckpoint& c) {
    uint64_t n = c.state_a.size() + c.state_b.size() + c.state_c.size() + c.state_d.size() + c.state_e.size();
    for (const ConvCheckpoint& p : c.stage_parts) n += state_bytes(p);
    return n;
}
}  // namespace

void Runtime::trim_check_pool() {
    for (;;) {   // the pool every chain shares: the solo session's, the one a request in another slot set aside, every slot's
        std::vector<std::vector<ConvCheckpoint>*> chains{&checks};
        if (solo_out != nullptr) chains.push_back(&solo_out->checks);
        for (BSlot& s : bs) chains.push_back(&s.checks);
        std::vector<std::vector<uint64_t>> stamps(chains.size());
        size_t held = 0;
        uint64_t held_bytes = 0;
        for (size_t i = 0; i < chains.size(); ++i) {
            for (const ConvCheckpoint& k : *chains[i]) {
                stamps[i].push_back(k.used);
                held_bytes += state_bytes(k);
            }
            held += chains[i]->size();
        }
        const size_t most = basalt::program::conv_cache::pool_most(o.prompt_cache, o.batch);
        if (held <= most && (check_bytes == 0 || held_bytes <= check_pool * check_bytes)) return;
        const auto [chain, at] = basalt::program::conv_cache::pool_victim(stamps);
        std::vector<ConvCheckpoint>& ch = *chains[chain];
        if (ckd_inflight(ch[at].state_a.data())) {
            ckd_finish();   // a failed save drops its own checkpoint: look again
            continue;
        }
        ch.erase(ch.begin() + (std::ptrdiff_t) at);
    }
}

void Runtime::trace_error_dump() {
    auto& rec = basalt::core::trace::Recorder::get();
    if (!rec.running()) return;   // no recorder, or none left: a dump here would push the useful ones out
    if (!basalt::core::take_last_look()) return;   // this process's one look: an exit reached after this dump (an
                                                   // _Exit calling last_look) must not write a second one
    rec.stop();   // dump_now wants the recorder's thread stopped; its last drain is the rings' last
    std::string path, e;
    if (rec.dump_now("error", path, e)) basalt::log::warn("basalt trace", "error dump %s", path.c_str());
    else basalt::log::warn("basalt trace", "error dump failed: %s", e.c_str());
}

int Runtime::execute() {
    basalt::core::trace::bind_lane(0);   // this thread's events are lane 0's, the recorder's "command" lane
    if (const double s = basalt::core::diagnostics().trace_ring_s; s > 0) {
        std::string rerr;
        const std::string dir = basalt::core::diagnostics().trace_dir.empty() ? "basalt-traces"
                                                                              : basalt::core::diagnostics().trace_dir;
        if (!basalt::core::trace::Recorder::get().start(s, dir, rerr))
            basalt::log::warn("basalt serve", "--trace-ring ignored: %s", rerr.c_str());
    } else if (basalt::core::diagnostics().trace_gap_ms > 0) {
        basalt::log::warn("basalt serve", "--trace-gap-ms without --trace-ring: the gap trigger needs "
                          "--trace-ring and stays off");
    }
    // every abrupt exit (end_engine, a GPU-left-running _Exit, a CUDA fault) gets its one bounded last look at the
    // rings through core::last_look; with no recorder running the dump returns at once
    basalt::core::last_look_fn().store(&last_look_dump);
    if (const int code = init_before_input()) { trace_error_dump(); return code; }
    if (const int code = init_protocol()) { trace_error_dump(); return code; }
    if (const int code = announce()) { trace_error_dump(); return code; }
    if (const int code = init_after_input()) { trace_error_dump(); return code; }
    const int code = run_requests();
    if (code != 0) trace_error_dump();   // the ERR path that ends the engine; a clean exit (0) dumps nothing
    return code;
}

int Runtime::run_requests() {
    for (;;) {
        const Flow flow = dispatch();
        if (flow == Flow::error) {
            if (basalt::core::gpu_left_running().load()) {   // the teardown would wait for the stuck window forever
                basalt::log::error("basalt serve", "the GPU did not finish a released window: ending without the CUDA teardown");
                basalt::core::last_look("error");   // the recorder's last look before the process is gone
                std::fflush(stdout);
                std::_Exit(1);
            }
            return 1;
        }
        if (flow == Flow::quit) return shutdown();
    }
}

// Whether the disk tier needs no new copy of a conversation: it is short (below the disk's minimum, or below
// --conversation-cache-min-tokens when that is higher), or a stored prefix of it reaches within
// kDiskStaleTokens of the chain's deepest checkpoint (the point its next turn goes on from; a restore
// from that copy reads the rest again).  Each turn of a growing conversation is not written again in full.
bool Runtime::disk_has(const std::vector<int32_t>& ids, const std::vector<ImgKey>& imgs, const std::vector<ConvCheckpoint>& cks, bool cvec) {
    if ((int64_t) ids.size() < std::max<int64_t>(disk_min_tokens(), o.conversation_cache_min_tokens)) return true;
    int64_t deepest = 0;
    for (const ConvCheckpoint& c : cks) deepest = std::max<int64_t>(deepest, (int64_t) c.ids.size());
    if (deepest <= 0) deepest = (int64_t) ids.size();
    const auto m = disk.best(ids.data(), ids.size(), imgs, cvec);
    return m.tokens > 0 && m.tokens + kDiskStaleTokens >= deepest;
}

int Runtime::shutdown() {
    if (basalt::core::gpu_left_running().load()) {   // the teardown would wait for unconfirmed GPU work forever
        basalt::log::error("basalt serve", "the GPU did not confirm earlier work: ending without the CUDA teardown");
        basalt::core::last_look("error");   // the recorder's last look before the process is gone
        std::fflush(stdout);
        std::_Exit(1);
    }
    (void) drain_split_pipeline();
    stop_split_pipeline();
    // the conversations this process holds go to the disk tier before it ends
    if (disk.enabled()) {
        const auto t0 = Clock::now();
        const size_t written = spill_to_disk(true, SIZE_MAX);
        const auto st = disk.stats();
        basalt::log::info("basalt serve", "conversation cache: %zu conversations written to disk at exit in %.0f ms; "
                          "on disk %zu (%.2f GiB); since the start written %zu (%.2f GiB, %.2f GiB with the shared "
                          "files they reuse), read back %zu (%.2f GiB), evicted %zu, dropped %zu", written,
                          std::chrono::duration<double, std::milli>(Clock::now() - t0).count(), st.files,
                          (double) st.bytes / 1073741824.0, st.written, (double) st.written_bytes / 1073741824.0,
                          (double) st.whole_bytes / 1073741824.0, st.restored, (double) st.read_bytes / 1073741824.0,
                          st.evicted, st.dropped);
    }
    at_exit();
    return 0;
}

}  // namespace basalt::program::serve
