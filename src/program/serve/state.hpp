// src/program/serve/state.hpp - the server's state every model shares, and what a model answers.
#pragma once

#include "../cli/tokens.hpp"
#include "batch_plan.hpp"
#include "console_stats.hpp"
#include "decode_gaps.hpp"
#include "first_token_timing.hpp"
#include "idle_expiry.hpp"
#include "park_route.hpp"
#include "stay_awake_sync.hpp"
#include "basalt/core/block_index.hpp"
#include "basalt/core/checkpoint_transfer.hpp"
#include "basalt/core/conversation_cache.hpp"
#include "basalt/core/conversation_prefault.hpp"
#include "basalt/core/conversation_memory.hpp"
#include "basalt/core/conversation_store.hpp"
#include "basalt/core/device.hpp"
#include "basalt/core/diag.hpp"
#include "basalt/core/gpu_mem_info.hpp"
#include "basalt/core/logit_bias.hpp"
#include "basalt/core/model_file.hpp"
#include "basalt/core/progress.hpp"
#include "basalt/core/trace_recorder.hpp"
#include "basalt/kernels/sampler.hpp"
#include "basalt/log.hpp"
#include "basalt/model/adapter.hpp"
#include "basalt/platform/clock.hpp"
#include "basalt/platform/file.hpp"
#include "basalt/platform/memory.hpp"
#include "basalt/platform/process.hpp"
#include "basalt/platform/system.hpp"
#include "basalt/program/conv_cache.hpp"
#include "basalt/program/grammar/guard.hpp"
#include "basalt/program/script_guard.hpp"
#include "basalt/program/options.hpp"
#include "basalt/program/ppl_gate.hpp"
#include "basalt/program/tokenizer.hpp"
#include "basalt/spec/draft_policy.hpp"
#include "basalt/spec/suffix_drafter.hpp"

#include <cuda_runtime.h>

#include <algorithm>
#include <thread>
#include <atomic>
#include <cerrno>
#include <cmath>
#include <condition_variable>
#include <cstddef>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <deque>
#include <functional>
#include <iterator>
#include <map>
#include <memory>
#include <mutex>
#include <optional>
#include <string>
#include <string_view>
#include <thread>
#include <vector>

namespace basalt::program::serve {

namespace cli = basalt::program::cli;
using Clock = std::chrono::steady_clock;
using ImgKey = basalt::core::ConversationImageKey;
using ConvCheckpoint = basalt::core::ConversationCheckpoint;

uint64_t fnv1a(const void* data, size_t n, uint64_t h = 1469598103934665603ull);
std::string stage_text();
void stall_report(std::FILE* f, uint64_t layers_during);
/// The last look every abrupt exit runs through core::last_look (protocol.cpp): the recorder's bounded dump, `why`
/// naming it ("stall", "error").  Registered on the recorder; does nothing without one.
void last_look_dump(const char* why);

enum class Flow { proceed, next, quit, error };

enum class ParkRefusal : uint8_t { None = 0, Permanent = 1, HostRam = 2 };

inline bool park_refusal_retryable(bool try_ram, basalt::core::AdmitCheck check) {
    return try_ram && (check == basalt::core::AdmitCheck::BelowGuard || check == basalt::core::AdmitCheck::Short);
}

inline bool idle_park_refused_at(double idle_busy, double noted_busy, ParkRefusal refusal,
                                 Clock::time_point refused_wall, Clock::time_point now, double retry_after_s) {
    if (refusal == ParkRefusal::None || noted_busy != idle_busy) return false;
    if (refusal != ParkRefusal::HostRam) return true;
    if (refused_wall == Clock::time_point{} || retry_after_s <= 0.0) return false;
    return std::chrono::duration<double>(now - refused_wall).count() < retry_after_s;
}

/// Whether a permanently unparkable idle conversation has endured enough sustained busy work since its first
/// refusal in this idle spell to be dropped when the expert cache still wants VRAM back.
inline bool idle_park_drop_due_at(double idle_busy, double noted_busy, ParkRefusal refusal,
                                  double refused_busy, double now_busy, double drop_after_s) {
    if (refusal != ParkRefusal::Permanent || noted_busy != idle_busy) return false;
    if (refused_busy < 0.0 || drop_after_s <= 0.0) return false;
    return now_busy - refused_busy >= drop_after_s;
}

struct SlotWin;

// Below this much free VRAM a later allocation (a first-used window's buffers, the desktop, another program) can make
// a driver that pages GPU memory do so, and a graph spinning on a host flag then never finishes.  A driver that
// fails such an allocation instead needs room only for what is allocated after loading (lazily loaded kernels, graphs,
// a streaming state's residency map).
inline constexpr int kVramStallMib = 256;
inline constexpr int kVramFloorMib = 128;
inline int vram_floor_mib() { return basalt::platform::gpu_memory_pages() ? kVramStallMib : kVramFloorMib; }

// At namespace scope, not nested in Runtime::BSlot: a nested type's default member initialisers are not
// usable until the outermost class is complete, and is_constructible_v<DecodeTiming> — the constraint
// behind std::optional::emplace() — read before that returns false and keeps it.
struct DecodeTiming {
    basalt::core::DecodeHostTiming::AdaptStats adapt0;
    int64_t rows{}, first_tokens{};
    double verify_ms{}, launch_ms{}, host_ms{}, emit_ms{};
    double kv_park_ms{};
    int kv_parks{};
};

// The stay-awake sync's steps over the Runtime's own state (stay_awake_sync.hpp): the predicate's flag, the asleep
// flag and the guard itself.
struct StayAwakeSyncSteps {
    bool& enabled_flag;
    bool& asleep_flag;
    basalt::platform::StayAwake& guard;
    bool enabled() const { return enabled_flag; }
    bool asleep() const { return asleep_flag; }
    void write_asleep(bool next) { asleep_flag = next; }
    bool held() const { return static_cast<bool>(guard); }
    void release() { guard.release(); }
    bool acquire();
    void granted() { basalt::log::info("basalt serve", "keeping the system and display awake while serving"); }
    void refused() { basalt::log::warn("basalt serve", "stay-awake request refused: display sleep may stall serving"); }
};

// The server's state every model shares: its input, its requests' conversation chain, its slots.
class Runtime {
public:
    Runtime(basalt::program::CommonOptions& options, basalt::core::ModelFile& file, std::string& error, const int64_t& vocab,
            std::optional<basalt::program::grammar::PackVocab>& vocab_tables);
    // the stdin reader thread and split-pipeline worker use this object's state: they end before the object does
    virtual ~Runtime();
    int execute();
    Flow dispatch();
    int run_requests();
    int shutdown();
    int init_protocol();
    void note_free_vram();
    int announce();
    // ---- start and end
    virtual int init_before_input() = 0;
    virtual int init_after_input() = 0;
    virtual void after_input_start() {}
    virtual void print_info() = 0;   // the INFO line
    virtual void at_exit() {}
    /// The pack's tokenizer rule, set before the input starts.
    basalt::model::ModelAdapter::PreTokenizer pre_{};
    std::vector<basalt::model::ModelAdapter::PreTokenizer> pres_;   // the ones the pack's tokenizer.json may name
    static constexpr int kPenaltyWindowCap = 4096;
    // ---- what a model answers: one call per batch window at most, the rest per command or per request
    virtual bool next_batch_window() = 0;
    virtual bool vram_command(const std::string& cmd, std::string& e, bool for_sleep, std::string* reply = nullptr) = 0;
    /// SLEEP (`down`) or WAKE: the model gives its VRAM back, or takes it again. `reply` gets the VRAM line that
    /// answers the command; it is not written here, so the caller can send it as the last thing a SLEEP does.
    virtual void sleep_command(bool down, std::string& e, std::string& reply) = 0;
    virtual Flow run_request() = 0;
    virtual void solo_draft_back(bool) {}
    /// Whether a capture or a read of `need` bytes of RAM may go ahead: only while the RAM guard reads its level as ok,
    /// and with `floor` left free after it (the disk tier's floor sits above the guard's). `verdict` gets the check
    /// that decided and the host RAM available at that instant.
    bool capture_admit(uint64_t need, basalt::core::ConversationFloor floor, basalt::core::Admission* verdict = nullptr);
    /// capture_admit, and when RAM is short (not when it cannot be told) once more with the mapped experts view and the
    /// heap's free pages given back, which loses no conversation. `what` names the step in the log line that says it
    /// was enough ("parking", "a disk read").
    bool capture_admit_reclaiming(uint64_t need, basalt::core::ConversationFloor floor, const char* what,
                                  basalt::core::Admission* verdict = nullptr);
    /// capture_admit_reclaiming, and when RAM is still short the cached conversations are shed, each pass
    /// rechecking physical RAM and handing the evicted parks of a spilling cache to the disk tier, until it fits.
    /// `verdict` gets the check that decided, as capture_admit's.
    bool capture_admit_shedding(uint64_t need, basalt::core::ConversationFloor floor, basalt::core::Admission* verdict = nullptr);
    basalt::core::ConversationFloor untiered_park_floor() const;
    basalt::core::ConversationFloor guard_park_floor() const;
    size_t park_recycle_limit(std::optional<size_t> full_segments = std::nullopt);
    size_t park_prefault_segments(int64_t positions);
    void prefault_during_decode(int64_t positions, int slot = 0);
    void prefault_during_prefill(int64_t positions, int slot);
    size_t park_warm_credit(int64_t positions, int slot);
    void prefault_during_idle();
    // Signal the worker to stop before prompt reads and parks, without waiting for it.
    void finish_park_prefault(bool keep);
    bool shed_park_pool();
    void report_park_pool();
    size_t park_prefault_inflight_bytes() const;
    int next_idle_line(int ms);
    /// The refusal of a capture of `tokens` tokens (a snapshot of `snapshot_bytes`): counted, and said in the log once
    /// per episode, at warn level, while admission stays closed. `what` names the step ("parking", "disk write").
    void refuse_parking(const basalt::core::Admission& why, const char* what, size_t tokens, uint64_t snapshot_bytes);
    /// A capture was admitted: an episode of refusals ends, with one summary line.
    void parking_admitted();
    /// capture_admit, then refuse_parking or parking_admitted by its verdict. With `shed`, a refusal by physical RAM
    /// sheds parked conversations first, as capture_admit_shedding does, and refuses only if that frees too little.
    bool admit_parking(uint64_t need, basalt::core::ConversationFloor floor, const char* what, size_t tokens,
                       uint64_t snapshot_bytes, bool shed = false);
    virtual bool park_current(size_t held, int64_t kept) = 0;
    virtual bool copy_from_slot(int b, const ConvCheckpoint* at, std::string& e) = 0;
    /// The cells of slot `b` up to `pos`, with NO running state: the caller mounts one of its own afterwards (the block
    /// index's, which is not a chain checkpoint). False by default - a model without an indexed path.
    virtual bool copy_cells_to(int b, int64_t pos, std::string& e) { (void) b; (void) pos; (void) e; return false; }
    /// Waits for the checkpoint save still on its way to the host, if any; a save that failed drops its checkpoint.  Every
    /// reader of a checkpoint's bytes (a restore, a copy, a park) calls it first.
    void ckd_finish();
    /// Whether any card's save still in flight is keyed to these bytes (a checkpoint's `state_a`): they must not be freed.
    bool ckd_inflight(const void* key) const;
    /// Writes the `CONV` line with the RAM tier's figures (a restore adds the tokens it returned and its ms), for
    /// every model after it parks or restores a conversation.
    void report_conversations(long long restored = -1, double restored_ms = 0);
    /// The block index's figures on their own line: occupancy, records and boundaries, and the store, join, match,
    /// refusal and drop counters. Called whenever the index changes (a state stored, joined or dropped), not only on
    /// the conversation tiers' events - a server with both tiers off never reaches report_conversations().
    void report_block_index();
    /// Once per drop below the RAM guard's floor, between steps: the parked conversations leave RAM (to the disk tier
    /// when it is on and holds no copy of them yet, the others are dropped), the checkpoint blocks kept for reuse are
    /// freed and the heap's free pages return to the OS. The checkpoints stay: a request may already resume from one.
    void shed_if_low();
    /// `CACHE CLEAR`, between requests and windows: the parked conversations leave RAM and the disk tier's conversations
    /// are deleted, none written on the way. What a request holds (its slot, its checkpoints, a conversation it took from
    /// the cache) is not touched, and a conversation dropped here is read again by the turn that would have resumed it.
    /// Answers one `CACHE conversations=N ram_mib=M disk_conversations=K disk_mib=L` line and the `CONV` figures.
    void clear_conversation_cache();
    /// capture_admit for a step of the disk tier that takes no whole image (a write from a session, a read with the
    /// K/V left in its files).  When RAM refuses it while the RAM tier holds conversations, those leave for the disk
    /// tier until RAM admits it or none is left to go (conversation_cache_to_store), and the caller waits for the
    /// writer.  The disk tier's index may change.  `verdict` gets the last check, as capture_admit's.
    bool admit_streamed(uint64_t need, basalt::core::ConversationFloor floor, basalt::core::Admission* verdict = nullptr);
    /// From READY on the RAM guard watches MemAvailable against the reserve (--ram-reserve-mib); with 0 it never
    /// starts. The disk tier keeps a GiB above that floor either way.
    void start_guard();
    virtual int64_t slot_context(int slot) const = 0;
    virtual bool copy_to_slot(int b, const std::vector<int32_t>& ids, std::string& e) = 0;
    virtual bool slots_share_cells() const { return true; }   // one slot's positional state can be copied to another
    /// Another slot's checkpoint (a decoding slot's too) can be copied into the request's slot: copy_from_slot with `at`.
    virtual bool slots_copy_checkpoints() const { return slots_share_cells(); }
    virtual int64_t idle_copy_limit() const { return 0; }
    virtual bool slot_copy_possible(int, int64_t) { return true; }
    /// Whether some other slot can take slot `b`'s cells below `positions`.
    virtual bool checkpoint_copies(int, int64_t) const { return bs.size() > 1 && slots_copy_checkpoints(); }
    virtual bool slot0_solo() const = 0;   // slot 0 of the batch windows is the solo session
    virtual void enc_command(const std::string& cmd) = 0;
    virtual size_t spill_to_disk(bool at_exit, size_t limit) = 0;
    virtual bool park_idle_engine(std::string& e) = 0;
    /// Seconds until the next conversation becomes parkable - one still inside the `kParkAfterBusy` grace - or <0
    /// when none is waiting to ripen, 0 when one is ripe and the park ladder would not take it.  The idle wait stays
    /// open for a positive wait rather than blocking on the pipe, where nothing parks the conversation until some
    /// later command happens to arrive.
    virtual double next_park_due() const { return -1.0; }
    /// Idle conversations without a turn for --conversation-idle-seconds leave VRAM. True when one left.
    virtual bool expire_idle_conversations() { return false; }
    virtual void kv_ceiling_note() {}   // a model with an elastic KV sends its ceiling again when it moves
    // ---- the console's figures (console_stats.hpp), once the server sends STATS
    ConsoleStats stats{};
    /// The model's expert counts so far (none for a dense model).
    virtual LookupCounts lookup_counts() { return {}; }
    /// Whether a request in a slot may carry a logit bias (the model applies each slot's own to its windows).
    virtual bool slot_logit_bias() { return false; }
    /// ModelSession::adapter_id
    virtual uint64_t adapter_id(const std::string& name, bool& known) { known = name.empty(); return 0; }
    /// ModelSession::adapter_decode_only
    virtual bool adapter_decode_only(uint64_t id) const { (void) id; return false; }
    /// Mounts a checkpoint onto batch slot `b`'s session (for restoring a decode-only slot's neutral prompt snapshot).
    virtual bool restore_slot_checkpoint(int b, const ConvCheckpoint& c) { (void) b; (void) c; return false; }
    /// The expert map's sample: the 576 cells over all pairs, each one's home and its lookups since the last call. False for a model
    /// without routed experts. The first call starts the counting.
    virtual bool expert_map(int64_t& total, std::vector<uint8_t>& homes, std::vector<uint32_t>& routed);
    /// A dense model's weights as the map: `total` bytes of its layers in `kExpertMapCells` equal slices, each one's home
    /// (where most of its bytes live), the counts all 0 (core/expert_map.hpp). False for a model with experts.
    virtual bool weight_map(int64_t& total, std::vector<uint8_t>& homes, std::vector<uint32_t>& routed);
    /// Per card (CUDA ordinal): the experts it holds and the VRAM their slots take, the KV cache's VRAM (-1: not known), and
    /// the host-to-device bandwidth as the start measured it (0: not measured). Sent as
    /// `INFO cards=<bus id>/<expert slots>/<GB/s or ->/<expert MiB>/<KV MiB or ->;...` whenever it changes.
    struct CardFacts {
        int device = 0;
        int64_t expert_slots = 0;
        double h2d_gbps = 0;
        uint64_t expert_bytes = 0;
        int64_t kv_bytes = -1;
    };
    virtual std::vector<CardFacts> card_facts() { return {}; }
    virtual void stats_peer_slots() {}
    std::string cards_sent_{};
    /// A decode window of `slot` (see ConsoleStats::window); around a window or a batch round, its lookups.
    void stats_window(int slot, int offered, int accepted, int tokens);
    void stats_lookups_begin() { stats.lookups_begin(lookup_counts()); }
    void stats_lookups_end() { stats.lookups_end(lookup_counts()); }
    /// Writes the XSLOT and XMAP lines when due (`force`: now, as a request ends).
    void stats_tick(bool force = false);
    /// Writes the queued gap warning lines and, when due, the XGAP line (decode_gaps.hpp).
    void gaps_flush();
    /// The TRACE command's one reply line, from trace_state_ and the recorder's result (commands.cpp): answered
    /// between windows by gaps_flush, and waited for by the command itself.  It never waits while batch slots
    /// are active (their rounds run on this thread); dispatch's idle branch answers a TRACE left pending when a
    /// batch ended.  Command thread only.
    void trace_reply(bool wait);
    /// --trace-gap-ms: a judged window gap of REC.gap_ms or more requests a flight-recorder dump, at most once a
    /// minute (commands.cpp).  An excluded window (cold: expert loads) never dumps, the same ones on_window does
    /// not judge.  Safe from any thread that runs rounds.
    void trace_on_gap(const WindowRecord& rec);
    /// The engine leaves on an error, not a clean exit: the recorder's last dump, nothing on stdout (runtime.cpp).
    void trace_error_dump();
    // ---- decode gap warnings (decode_gaps.hpp), the command thread only
    GapWarnings gaps{};   ///< configured once here from diagnostics()
    Clock::time_point gap_start = Clock::now();
    double gap_idle_ms = 0, gap_between_ms = 0, decode_busy_s = 0;
    double gap_work_ms = 0;   ///< decode gaps: batch rounds' time in model decode calls (windows, decode_kept, drafts), a running total
    double gap_offload_ms = 0;   ///< decode gaps: batch rounds' cpu_offload from the window parts, a running total, the offload inside gap_work_ms
    double gap_emit_ms = 0;   ///< decode gaps: batch rounds' token line writes, a running total
    int64_t decode_tokens = 0;
    Clock::time_point round_end_{};   ///< end of the last batch round (zero: none yet)
    std::atomic<int> trace_state_{0};   ///< TRACE pending: 0 none, 1 dump requested, 2 refused (busy), 3 recorder
                                        ///< off (the reader thread sets it, trace_reply on the command thread clears it)
    std::atomic<uint64_t> trace_ticket_{0};     ///< the TRACE's dump ticket, 0 none (the reader thread sets it
                                                ///< before state 1, trace_reply clears it)
    std::atomic<uint64_t> trace_gap_ticket_{0}; ///< the gap trigger's dump ticket, 0 none (trace_on_gap sets it,
                                                ///< trace_reply on the command thread clears it)
    std::atomic<int64_t> trace_gap_ms_at_{INT64_MIN};   ///< the last gap dump's steady ms: the once-a-minute limit
                                                        ///< (compare_exchange by any thread that runs rounds)
    basalt::program::CommonOptions& o;
    basalt::core::ModelFile& model_file;
    std::string& err;
    const int64_t& n_vocab;
    std::optional<basalt::program::grammar::PackVocab>& grammar_vocab;
    std::shared_ptr<const basalt::program::ScriptVocab> script_vocab;
    // ---- the conversation cache (see ConvCheckpoint).  `live` is what the session holds right now: the tokens it
    // has consumed, so a request that starts with exactly them continues without any copy.  `checks` are the saved
    // points; every one of them is a prefix of `live` (the loop drops the rest), so they form a chain - the radix
    // cache's tree collapsed onto the one branch of history whose cells the session holds.  The chain's root is the
    // deepest point every request so far shared (the end of the system prompt, in practice); the retention policy
    // pins it and rotates the rest LRU (conv_cache.hpp), so a new chat that shares that prefix mounts through it
    // instead of reading it again.
    std::vector<int32_t> live{};
    std::vector<ImgKey> live_imgs{};
    std::vector<ImgKey> req_imgs{};
    bool live_ok{};
    std::vector<ConvCheckpoint> checks{};
    /// The checkpoint save in flight (see ckd_finish).  Declared after `checks`: its wait runs before their bytes are freed.
    basalt::core::CheckpointDeferral ckd{};
    /// A model split across two cards: the second card's part of that save, on its device.
    basalt::core::CheckpointDeferral ckd_peer{};
    int ckd_peer_dev = -1;
    /// Cards after the second: one spare each, so their part of a save does not wait on the copy. Six is the rest of an
    /// 8-card split.
    static constexpr int kFurtherCkpt = 6;
    basalt::core::CheckpointDeferral ckd_further[kFurtherCkpt]{};
    int ckd_further_dev[kFurtherCkpt] = {};
    int ckd_further_n = 0;
    /// A checkpoint of `to` tokens already in the chain is used again (and keeps the higher `source`): true.
    bool touch_check(int64_t to, ConvCheckpoint::Source source);
    /// Adds a checkpoint to the chain; the least recently used one goes first past --prompt-cache, and past the pool
    /// (check_pool) the least recently used one of every chain.
    void keep_check(ConvCheckpoint&& c);
    /// Session `s`'s running state at `to` (the conversation `ids[0..to)`, its pictures `imgs`) into `c`: snapshotted on
    /// the device now, it moves to the host while the work goes on (ckd).
    bool capture_check(basalt::model::ModelSession& s, int64_t to, ConvCheckpoint::Source source, const int32_t* ids,
                       std::vector<ImgKey> imgs, ConvCheckpoint& c);
    /// The session's running state was refused (a model that keeps no checkpoint, or none at that position) by the last
    /// capture_check or conversation capture: the caller goes on without that checkpoint or parked copy instead of
    /// failing the request, and the conversation is read again when it returns.
    bool state_refused = false;
    /// Says once per reason that a conversation goes on without its checkpoint or parked copy.
    void note_state_refused(const char* what, const std::string& why);
    /// Past the pool (check_pool x check_bytes, or more checkpoints than the chains hold), the least recently used
    /// checkpoint of every chain goes, the strides first.  `strides_only`: after a chain was copied, only those.
    void trim_check_pool(bool strides_only = false, uint64_t saved_turn = 0);
    /// The block index's byte budget and its count cap, after a capture put a state in it. Its age rule is not here:
    /// this is not called from a timer, so expire_idle_conversations runs that one (blocks.trim_idle).
    void trim_block_index();
    /// Windows run while a conversation's checkpoints are read where they lie (write_beside): no chain is trimmed.
    bool checks_read = false;
    /// RAM a disk-tier read on a worker is filling: capture_admit counts it as taken.
    uint64_t restore_reserved = 0;
    /// The checkpoints of the largest running state every chain holds together: the pool --checkpoint-pool-mib fits
    /// (conv_cache::pool_checkpoints), set by the runtime once it knows that state's bytes (check_bytes).  Shorter
    /// conversations' checkpoints take their own bytes: the chains hold up to check_pool x check_bytes, and at most
    /// conv_cache::pool_most checkpoints.
    size_t check_pool{};
    uint64_t check_bytes{};
    uint64_t check_clock{};
    uint64_t adapter_cached{};
    std::optional<basalt::core::ConversationCache> conversations;
    /// The RAM block index (--kv-block-index-mib): a conversation's token prefix to the running state held at an
    /// absolute block boundary of it. Closed unless the flag says so; see include/basalt/core/block_index.hpp.
    basalt::core::BlockIndex blocks;
    /// The block index's age deadline: --conversation-idle-seconds, 0 meaning never, exactly as it does for the VRAM
    /// park (state.hpp, idle_expired_at). The settled thirty minutes therefore comes from the deployment setting that
    /// flag, not from a fallback here that would mean one thing to the park and another to the index.
    int index_idle_seconds() const { return o.conversation_idle_seconds; }
    /// The epoch of the boundary the last "not taken" line reported (request_restore.cpp). The index reports its
    /// occupancy and its stores, but a request that matched and took nothing left no trace at all, so which condition
    /// stopped it could not be read out of a run. One line per stored state, not per request.
    uint64_t bound_index_reported_ = 0;
    // Only the serve thread handles the live model and the recycle pool. The worker publishes storage in its job.
    std::shared_ptr<basalt::core::ConversationPrefault> park_prefault_;
    std::atomic<std::shared_ptr<basalt::core::ConversationPrefault>> park_prefault_job_;
    std::thread park_prefault_worker_;
    std::atomic<uint64_t> park_prefault_wake_{0};
    std::atomic<bool> park_prefault_stop_{false}, park_prefault_disabled_{false};
    std::atomic<size_t> park_prefault_inflight_{0};
    int64_t park_prefault_pos_ = -1;
    size_t park_pool_reported_segments_ = 0;
    std::optional<uint64_t> park_shed_drop_;
    bool park_prefault_idle_ = false;
    bool park_pool_active() const;
    bool check_park_pool_ram();
    void set_park_prefault_target(int64_t positions, bool exact, int slot = 0);
    void wake_park_prefault();
    void run_park_prefault();
    void release_park_heap();
    /// What the RAM cache has pushed out goes to the disk tier. Until then no lookup finds it and no budget counts it.
    void store_spilled();
    basalt::core::RefusalEpisodes parking_refusals;
    // park refusals grouped by the check that decided them, plus the two paths that never asked admission:
    // refused= stays the total; these name which gate turned the capture away
    basalt::core::ParkFigures park_figures;
    // the disk tier under it (--conversation-cache-dir): what leaves the session or the RAM cache is written there,
    // and a prompt that starts with a stored conversation reads it back, after a restart too
    basalt::core::ConversationStore disk{};
    virtual int64_t disk_min_tokens() const = 0;
    // the disk tier's floor: --conversation-cache-disk-min-tokens when set, else the model's own
    int64_t disk_min_floor() const;
    static constexpr int64_t kDiskStaleTokens = 4096;   // a stored copy this close to the chain's end is kept
    // the RAM the images on their way to the disk hold at one time (conversation_queue_takes)
    uint64_t disk_queue_cap() const { return (uint64_t) o.conversation_cache_disk_queue_mib << 20; }
    using ParkMode = basalt::program::CommonOptions::ConversationParkMode;
    // --conversation-cache-park-mode: whether the disk tier takes parks even where RAM could hold one.
    bool park_prefers_stream() const { return o.conversation_cache_park_mode == ParkMode::Stream; }
    /// --conversation-cache-park-mode, in the terms park_route chooses between.
    basalt::program::serve::ParkModeRoute park_mode_route() const;
    /// which route this park asks for first: written from the session, or held as a whole image for the writer.
    /// `tier_refuses` is the RAM tier's verdict on a park of this size, `ram_admits` whether RAM admits its image.
    basalt::program::serve::ParkRoute chosen_park_route(bool can_stream, bool tier_refuses, bool ram_admits) const;
    /// what the boot line says the mode is.
    const char* park_mode_text() const;
    basalt::core::ConversationFloor disk_floor{};
    bool disk_has(const std::vector<int32_t>& ids, const std::vector<ImgKey>& imgs, const std::vector<ConvCheckpoint>& cks, uint64_t adapter);
    int64_t pp_total{};
    int64_t pp_from{};
    int64_t pp_next_check{};
    int64_t pp_part_ckpt{};
    int64_t pp_reached{};
    Clock::time_point pp_t0{};
    // why the last checkpoint_at failed - a failed device sync is the GPU itself, not the checkpoint, and the error
    // says so
    std::string ckpt_why{};
    // GENT: the request text arrives as bytes and the reader thread turns it into ids, from the pack's tokenizer tables
    basalt::program::Tokenizer text_tokenizer{};
    std::string text_tokenizer_note{};
    /// The raw bytes an ordinary token stands for; empty for special/control tokens or when the tokenizer is unavailable.
    std::string_view token_bytes(int32_t id) const;
    bool lookup_prompt_rows = false;
    bool lookup_full_series = false;
    int series_window(const basalt::spec::SuffixDrafter& index, size_t generated, int rows, int32_t* out,
                      const int32_t* drafts, int count, bool fields = false) const;
    // The next full series window may be shorter if the KV pages can hold fewer rows.
    bool series_continues(const basalt::model::ModelSession& session, const basalt::spec::SuffixDrafter& index,
                          size_t generated, int rows, int64_t pos, int64_t room, int32_t* out) const;
    std::mutex gent_mu{};
    std::map<uint64_t, std::vector<int32_t>> gent_ids{};   // tokenized prompts waiting for their request line, by sequence
    uint64_t gent_seq{};
    // ---- the slots: a prompt the server sends once (`PROMPT`: text the engine tokenizes, `PROMPTI`: ids) and then names by
    // handle (`#<handle>[+<id>,...]` where a GEN line has its ids), so a request that runs in several engine runs or
    // waits for a slot does not send or tokenize it again.  The input thread takes it in and answers `PROMPT <handle>
    // <n>` at once, even while a request runs; `PMATCH <handle> [adapter=<name>]` then says what each
    // idle slot of that adapter holds of it.  Guarded by gent_mu.
    struct HeldPrompt {
        std::vector<int32_t> ids;
        bool media = false;   ///< its pictures are placed by the request that reads it: a held conversation meets it only as an exact prefix
    };
    std::map<uint64_t, HeldPrompt> prompts{};
    /// Prompts held at once at most: past it the oldest goes (a request that never freed its prompt). Every slot's request
    /// holds one and may hold its continuation's beside it, and queued requests hold theirs.
    size_t prompts_cap() const { return 64 + 4 * bs.size(); }
    /// The tokens an idle slot's conversation holds for its next turn; null when it holds none (or is decoding).
    const std::vector<int32_t>* idle_ids(int b) const;
    struct SlotMeet {
        int64_t match = 0;   ///< the tokens of the prompt the slot's conversation continues (another conversation sharing a head: 0)
        int64_t held = 0;    ///< the tokens it holds
        bool turn = false;   ///< the prompt keeps the latest turn, even if the client omitted the reply's thinking
    };
    /// An adapter id no slot has: the GEN of an unknown name is refused, so no slot covers its prompt.
    static constexpr uint64_t kNoAdapter = UINT64_MAX;
    uint64_t match_adapter(const std::string& words);
    /// `want_adapter`: the request's (0: the base model). A slot of another one covers nothing; what it holds is still told.
    std::vector<SlotMeet> slot_meets(const std::vector<int32_t>& prompt, bool media, uint64_t want_adapter) const;
    /// Holds a prompt and returns its handle.
    uint64_t hold_prompt(HeldPrompt&& p);
    /// PROMPTI [img] <id,id,...>, from the input thread: held and answered.
    void take_prompt_ids(const std::string& line);
    /// PHEAD <handle> <other,...>: exact starts shared by immutable held prompts, answered by the input thread.
    void prompt_heads(const std::string& line);
    /// Long starts shared by held prompts, considered before the request reads past their boundaries.
    std::vector<int64_t> shared_prompt_cuts(const std::vector<int32_t>& ids);
    /// Whether concurrent prompts may add mid-prompt checkpoints at shared prefix boundaries.
    virtual bool slots_share_prefixes() const { return slots_copy_checkpoints(); }
    int64_t prefix_min() const;
    /// Free a held prompt handle on the input thread and queue its partial-slot owner handoff for the main loop.
    void prompt_free_input(const std::string& line);
    /// Apply queued partial-slot owner releases/handoffs on the main loop.
    void drain_partial_releases();
    /// LEFT <handle>, on the serving thread, also between two chunks of a read and beside one: `LEFT <handle> <n>`, the
    /// tokens of a held prompt that an idle slot or a conversation in RAM holds. The server orders its waiting prompts by it.
    void left_command(const std::string& line);
    void answer_left();   ///< the LEFT lines that wait behind a read
    /// PMATCH <handle> [adapter=<name>] and direct PFREE <handle> on the main loop.
    void prompt_command(const std::string& line);
    std::vector<std::pair<uint64_t, uint64_t>> freed_partial_owners_{};   ///< guarded by gent_mu: {freed_handle, replacement}
    std::atomic<bool> stop_req{};
    std::atomic<bool> stdin_lost{};
    std::thread reader_{};
    std::atomic<bool> reader_stop_{};
    std::mutex in_mu{};
    std::condition_variable in_cv{};
    // Generation numbers count only requests. Prompt reads can remove control lines out of order.
    static bool is_request_line(const std::string& line);
    void stop_request();
    void take_input(std::string& out);   // in_mu held
    uint64_t requests_taken = 0;
    bool request_active = false;
    std::deque<uint64_t> pending_stops;
    std::deque<std::string> in_lines{};
    bool in_eof{};
    std::mutex ram_stop_mu{};
    std::string ram_stop_reason{};
    uint64_t guard_floor{};
    uint64_t ready_avail{};
    uint64_t ready_cgroup_avail{};
    uint64_t ready_footprint{};
    uint64_t ready_file_cache{};
    uint64_t ready_rss{};
    uint64_t shed_drop{};
    std::string line{};
    // ---- the slots: the slots of the batch windows
    struct BSlot {
        bool active = false, stop = false;
        double resume_said = -1;       ///< the busy clock when a failed resume was last logged (once a second)
        int32_t x = 0;                 ///< the token the next window feeds (not yet in the slot's state)
        int64_t p = 0;                 ///< its position
        int64_t produced = 0, max_new = 0;
        int64_t drawn0 = 0;            ///< the reply's tokens before this run: its draws count on from them
        Clock::time_point t0;
        std::optional<DecodeTiming> decode_timing;
        std::optional<FirstTokenTiming> first_token_timing;   ///< a request's, when this slot writes its first token
        // the slot's own conversation cache: the tokens its sessions hold (the prompt, then every token a window
        // fed).  Kept when the request ends (`cached`), so the next turn of that conversation continues from it
        // instead of reading its history again (see `slot_source` in the request path).
        std::vector<int32_t> ids;
        bool cached = false;           ///< idle, and its sessions still hold `ids`
        // How far the block index (--kv-block-index-mib) has proved this slot's cells hold the conversation its
        // records name.  `ids` cannot say what the cells hold on two paths: while a prompt read is filling this slot
        // `ids` is still the conversation it served before (it is set when the request ends, request_finish.cpp), and
        // a parked conversation clears it (session_park.cpp, session_pool.cpp).  Both leave the cells in VRAM and the
        // index's states held, so the boundary is servable - this is what says so.  It is written by block_checkpoint
        // at each stride stop of a read filling the slot (stored or joined), by restore() when an indexed boundary was
        // copied into the slot from another, and when a parked image was restored into it (restored_ext); and it is
        // cleared by restore() for every other request that reads into the slot, when the slot is reset (`sl = BSlot{}`),
        // when drop_slot trims the cells, when a park releases them, and when a read that gave way is taken on
        // (`end_partial`), so it never outlives what it described. request_restore.cpp's `indexed_ok()` reads it.
        int64_t cells_verified = 0;
        // WHICH conversation the proof above belongs to: the key of its tokens over the WHOLE proved extent, i.e.
        // key_of(the cells' conversation, cells_verified).  An extent alone cannot name a conversation - the index keeps
        // one record per (slot, adapter) accumulating a key from every conversation that has ever read into the slot,
        // and a park no longer drops it, so an earlier conversation's boundary stays reachable after a later one has
        // overwritten the cells.  Without this, two conversations diverging through this slot let the later one's
        // extent certify the earlier one's boundary and mount the wrong K/V with nothing to show it.
        // request_restore.cpp's `indexed_ok()` re-hashes THIS prompt over the same extent and compares: agreement there
        // means these cells hold this prompt's prefix as far as they are proved, which is exactly what serving the
        // boundary needs.  A prompt shorter than the proved extent cannot be checked and is refused.
        // Same lifetime as `cells_verified`.
        uint64_t cells_owner_key = 0;
        double idle_busy = 0;          ///< the busy clock (busy_now) when it last became idle holding `ids`
        double idle_decode_busy = 0;   ///< decode_busy_s when it last became idle holding `ids`
        double park_noted = -1;        ///< the idle_busy whose stay in VRAM for want of RAM was logged
        ParkRefusal park_refusal = ParkRefusal::None;
        Clock::time_point park_refused_wall{};
        double park_refused_busy = -1.0; ///< busy clock when ParkRefusal::Permanent was first noted in this idle spell
        Clock::time_point idle_wall{}; ///< the wall clock when it last became idle (idle_expired)
        uint64_t adapter = 0;          ///< the adapter `ids` were read with (0 for decode-only: prompt & checkpoints stay neutral)
        uint64_t decode_adapter = 0;   ///< active decode adapter when decode_only is true (0 otherwise)
        bool decode_only = false;      ///< prompt/checkpoints stay on base; decode_adapter steers decode only
        std::optional<ConvCheckpoint> neutral_snap;   ///< neutral prompt snapshot at n - 1 restored when slot ends
        uint64_t active_adapter() const { return decode_only ? decode_adapter : adapter; }
        std::vector<ImgKey> imgs;      ///< the pictures in `ids`: a later request reuses them only with the same ones
        // the checkpoint its prompt read took at the last turn boundary (the history before the new turn's header): a
        // client's next turn renders the history again without this reply's thinking, so it matches the slot's
        // tokens only up to there - the slot's K/V up to it plus this state continue from it
        std::vector<ConvCheckpoint> checks;
        // a prompt read that gave way to a waiting request (BYIELD): `ids` is the part read so far, and the same
        // request continues from it (the read goes on with the same chunks; `from0`: it had started at token 0;
        // `chunk`: the chunk of a read beside decoding slots, whose rest is read beside them in it, else 0)
        bool partial = false, partial_from0 = false;
        int64_t partial_chunk = 0;
        // A resumable partition belongs to the exact prompt, including the image rows behind its pad tokens.
        std::vector<int32_t> partial_prompt;
        std::vector<ImgKey> partial_imgs;
        uint64_t partial_owner = 0;   ///< the held prompt of the request that goes on from it (0: none named)
        /// The read no longer waits for its request: `ids` stay as the slot's conversation.
        void end_partial();
        // the request's grammar (the batch windows' form of the solo loop's `gguard`): the window's kept picks are
        // scanned, the first refused one is resampled under the mask, and the segment ends there
        std::unique_ptr<basalt::program::grammar::Guard> guard;
        int64_t grammar_resamples = 0;
        basalt::program::ScriptGuard script_guard{};
        std::vector<float> bias;
        int lp_top = -1;   ///< the request's logprobs=K: a BP line ahead of the BT line for every kept pick (-1: off)
        // a chunk request in the slot (ppl=K): its scored stream, fed forced in the slot's windows
        std::unique_ptr<basalt::program::PplGate::Session> gate;
        int gate_t = 1;        ///< its verify window rows (ppl_t)
        bool gate_score = true;   ///< ppl_score=0: feed without scoring
        // the drafter's side of the slot: the drafts its session left for the slot's next window and their chances, its
        // prompt-lookup history and last proposal
        int32_t dr[basalt::spec::DraftPolicy::kMaxT] = {};
        float dprob[basalt::spec::DraftPolicy::kMaxT] = {};
        int n_dr = 0;
        int n_dr_neural = 0;
        std::unique_ptr<basalt::spec::SuffixDrafter> sfx;
        std::vector<int32_t> sbuf;   // a copy proposal can be wider than the neural drafts
        basalt::spec::WideCopy wide_copy;   // how wide the request's copies go while it samples or a grammar holds it
        int pen_n = 0;                 ///< the request's penalty window (penalty_last_n; 0: no penalties)
        int64_t windows = 0;   ///< the request's windows in this slot, for BDONE
        int64_t solo_windows = 0;   ///< consecutive windows with no other active slot
        int64_t drafts_accepted = 0, drafts_offered = 0;   ///< the request's draft tokens, for BDONE
        // the request's part before the slot, for the summary line its end prints (as a solo request's): the prompt clause,
        // the decode time, drafts and expert lookups of its first window
        std::string sum_prompt;
        double sum_ms = 0;
        int64_t sum_drafts_accepted = 0, sum_drafts_offered = 0, sum_hits = 0, sum_lookups = 0, sum_offloaded = 0;
        // a short prompt the slot reads in its windows (Request::defer_read): the prompt tokens after `x`, fed as forced
        // rows, and the position of the turn checkpoint in that read (-1: none)
        std::vector<int32_t> pend;
        int64_t pend_check = -1;
        bool pend_anchor = false;   ///< that turn checkpoint becomes the chain's anchor (ConversationCheckpoint::anchor)
        bool pend_limit = false;    ///< keep folded shared-prefix tail groups within round_rows(1)
        // the decode gap warnings (decode_gaps.hpp): the gap from this slot's previous emit.  Admission does
        // `sl = BSlot{}`, which resets these: the first window after admission is never judged
        bool gap_armed = false;
        Clock::time_point last_emit{};
        double idle0 = 0, between0 = 0;
        double work0 = 0, off0 = 0, emit0 = 0;   // gap_work_ms / gap_offload_ms / gap_emit_ms at the slot's previous emit
        // preempted: the KV pool ran short, so the slot's cells and running state went to RAM (`swap`, its `p` cells;
        // `swap_state`, the state's head then its regions) and its pool pages back. It resumes, oldest first, once the pool
        // backs it again.
        bool swapped = false;
        std::vector<basalt::core::ConversationKv> swap;
        std::vector<uint8_t> swap_state;
    };
    std::vector<BSlot> bs{};
    /// The idle conversations the RAM tier keeps at least: an engine without batch slots parks its solo session's.
    size_t park_slots() const { return std::max<size_t>(bs.size(), 1); }
    int last_round_rows = 0;   ///< the rows the last batch round ran (a prompt read beside takes the step budget's rest)
    bool lone_round = false;   ///< the round runs one slot: its window and drafts as the solo loop takes them
    // ---- the slots: the slots' rounds (batch_round.cpp), the same for every model
    /// The session slot `b` decodes in.
    virtual basalt::model::ModelSession& slot_session(int b) = 0;
    /// Slot `b`'s running state at its position, as its conversation's turn checkpoint (a prompt it read in its windows):
    /// the slot keeps it, its shortest one and its turn end before it, as an admission leaves them
    /// (select_slot_checkpoints).
    bool slot_turn_checkpoint(int b);
    /// False while active slot `b` sits out the next round (its model cannot run its window yet); it keeps its place.
    virtual bool slot_ready(int b) { (void) b; return true; }
    /// One window of every ready active slot: the windows share batch_rows() rows, each group runs as one batch
    /// (decode_batch) or a lone window (decode_window), then every slot takes its tokens and drafts its next window.
    bool batch_round();
    /// True while active slot `b` is currently executing card-1 stage 1 in the split-pipeline worker thread.
    bool pipeline_slot_inflight(int b) const;
    /// Completes any in-flight card-1 stage-1 microbatch (accept, kept, draft, emit) before control boundaries.
    bool drain_split_pipeline();
    /// Drains and joins the background split-pipeline worker thread (shutdown / teardown).
    void stop_split_pipeline();
    struct SplitPipe;
    struct SplitPipeDeleter {
        void operator()(SplitPipe* p) const;
    };
    std::unique_ptr<SplitPipe, SplitPipeDeleter> split_pipe_{};
    /// The batch windows' draft policy, which the runtime sets up, and each slot's sampling (slot_set_sampling).
    std::optional<basalt::spec::DraftPolicy> bpolicy{};
    int64_t gp_rounds_ = 0;
    GroupPolicy gpolicy{};   ///< how a round's windows are cut into groups, from the windows' measured cost
    SpecPolicy spolicy{};    ///< whether a round's slots draft, from the rounds' measured tokens a ms
    int64_t dc_rounds_ = 0;
    DraftCost dcost{};       ///< a round's draft rows priced from the windows' calibrated cost model
    std::vector<basalt::kernels::SamplerParams> slot_sampling{};
    /// Slot `b`'s copies count as sampled ones in the policy (SessionRequest::sampled_copies, for the batch windows).
    bool sampled_copies(int b) const;
    void slot_window_begin(int b, SlotWin& w, int limit);
    bool slot_window_finish(int b, SlotWin& w);
    bool slot_window_accept(int b, SlotWin& w);
    /// The window's tokens written to the client (a no-op for a slot reading its prompt, or once written): called ahead of the
    /// drafts' read so the write overlaps a drafter still running on the GPU; slot_window_end writes it otherwise.
    void slot_window_emit(int b, SlotWin& w);
    bool slot_window_end(int b, SlotWin& w);
    /// Active slot `b`'s request ends with finish `fin` (BDONE); the slot keeps its conversation for the next turn.
    void end_slot(int b, const char* fin);
    /// Idle slot `b` keeps no conversation: its bookkeeping goes and its cells go back to the KV pool.
    void drop_slot(int b);
    /// At a request's end (no request works in a slot): an idle slot that keeps no conversation backs no KV. Every slot that
    /// is not running, not cached and (slot 0, the solo session) holds neither a live conversation nor checkpoints is
    /// dropped. Only conversations leave VRAM when the pool is short (pool_back), so cells that nothing keeps would hold
    /// the pool for good, whichever way the request ended (finished, cancelled, refused, its restore failed).
    void release_unheld_slots();
    /// The decode expert cache hit rate line of a request's summary.
    static void log_expert_counts(int64_t hits, int64_t lookups, int64_t offloaded);
    static void log_grammar_counts(const basalt::program::grammar::Guard& g, int64_t resamples);
    // ---- idle conversations out of VRAM.  An idle conversation (a cached batch slot's, or the solo session's while
    // no request works there) keeps its KV in VRAM until the work beside it has run kParkAfterBusy seconds: the
    // expert-cache slots its cells hold have then cost that work about what moving it out and back costs, both
    // in proportion to its tokens.  From then on, the VRAM a session is short of comes from it before the expert
    // cache's slots, and an idle engine moves it out to regrow the cache.  It goes to the RAM tier outside its
    // budget when RAM admits it, else it stays only on the disk tier when that holds it, else in VRAM; its next
    // turn reads it back like any parked conversation.  Before a prompt is refused for want of VRAM, any idle
    // conversation goes.
    static constexpr double kParkAfterBusy = 15.0;
    static constexpr double kParkRetrySeconds = 15.0;
    // Busy seconds a permanently unparkable idle conversation stays protected in VRAM after its first refusal
    // before pool_yield may drop it while the expert cache remains short.
    static constexpr double kDropRefusedAfterBusy = 60.0;
    static constexpr int kExpireCheckMs = 30000;   // how often a quiet engine looks for expired conversations
    /// the solo session's conversation while a request works in another slot (that request's, moved out of `live`)
    struct SoloBook {
        std::vector<int32_t> live;
        std::vector<ImgKey> live_imgs;
        bool live_ok = false;
        uint64_t adapter = 0;
        std::vector<ConvCheckpoint> checks;
    };
    SoloBook* solo_out{};
    /// Clears the solo session's bookkeeping (or its stashed SoloBook while an in-slot request works on slot > 0).
    /// Must be called whenever slot 0's KV cells are trimmed to 0 / evicted so no stale checkpoints survive in `checks`.
    void clear_solo_book();
    std::vector<ConvCheckpoint>& solo_checks() { return solo_out != nullptr ? solo_out->checks : checks; }
    uint64_t solo_adapter() const { return solo_out != nullptr ? solo_out->adapter : adapter_cached; }
    bool solo_busy{};                    ///< a request reads or decodes in the solo session
    double solo_idle_busy{};             ///< the busy clock when the solo conversation last became idle
    double solo_idle_decode_busy{};      ///< decode_busy_s when the solo conversation last became idle
    double solo_park_noted = -1;         ///< as BSlot::park_noted
    ParkRefusal solo_park_refusal = ParkRefusal::None;
    Clock::time_point solo_park_refused_wall{};
    double solo_park_refused_busy = -1.0; ///< as BSlot::park_refused_busy
    Clock::time_point solo_idle_wall{};  ///< as BSlot::idle_wall
    /// Wall seconds idle conversation `b` (a batch slot, -1: the solo session's) has had no turn (idle_expiry.hpp).
    double idle_wall_s(int b) const { return idle_wall_seconds(b >= 0 ? bs[(size_t) b].idle_wall : solo_idle_wall, Clock::now()); }
    bool idle_expired(int b) const;
    /// RAM stayed below the guard's floor through a whole admission wait: low is where it sits, not another program's
    /// peak, so the next requests start without waiting until the guard reads it back above the floor
    bool ram_low_steady{};
    int park_keep = -1;                  ///< the slot whose conversation the request being admitted continues
    // the busy clock: seconds some request or batch slot ran (dispatch counts them)
    double busy_s{};
    Clock::time_point busy_from{};
    bool busy_on{};
    double busy_now() const;
    /// A SLEEP was answered and no WAKE or request has come since: the server may have the driver hold the process's
    /// GPU state in host memory (sleep_order.hpp), so the idle engine starts nothing that calls the GPU.
    bool asleep{};
    bool integrated_gpu{};
    bool stay_awake_enabled{};
    basalt::platform::StayAwake stay_awake{};
    void init_stay_awake();
    // the decisions live in stay_awake_sync.hpp over the steps above, so they can be tested without an engine
    void set_asleep(bool next);
    void sync_stay_awake();
    int admit_slot{};
    int solo_slot{};
    long long admit_max_new{};
    // The cells admit_room() backed for the request (n + cap): a respell may grow the prompt not past them, the
    // read writes K/V up to its length and backs nothing of its own.
    long long admit_backed{};
    // BGEN ... more=1: the server has another request waiting for admission, so the next round waits for its lines
    // (up to kAdmitHoldMs) instead of running between the two admissions
    bool admit_hold{};
    static constexpr int kAdmitHoldMs = 20;
    int64_t burst_held = 0;   ///< prompt rows read since the last batch window (prompt_burst_whole)
    // a slot's conversation held in RAM (`hold_slot`) while its KV cells back the request that continues it, when the
    // two do not fit side by side; copy_from_slot restores from it
    struct SlotHeld {
        int b = -1;
        std::vector<basalt::core::ConversationCheckpoint> ck;
        std::vector<std::vector<basalt::core::ConversationKv>> kv;
    };
    SlotHeld slot_held{};
    std::vector<ImgKey> imgs_below(const std::vector<ImgKey>& all, int64_t L);
    bool next_line(std::string& out);
    std::vector<int64_t> cur{};
    int next_line_within(std::string& out, int ms);
    bool halted();
    bool ram_stopped();
    bool batch_on();
    bool try_next_line(std::string& out);
};

}  // namespace basalt::program::serve
