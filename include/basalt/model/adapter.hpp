// include/basalt/model/adapter.hpp - the seam between the shared engine and one model.
//
// Shared code (core, kernels, tiers, cache, server) sees a model only through `ModelDesc` and this interface.
// Each model lives in src/models/<arch>/ and registers an adapter under its architecture name. Shared code
// never includes a model's headers, and models never include each other (tools/check_model_layering.sh).
#pragma once

#include "basalt/adapter/adapter.hpp"
#include "basalt/core/checkpoint_regions.hpp"
#include "basalt/core/window_clock.hpp"
#include "basalt/core/decode_host_timing.hpp"
#include "basalt/core/window_parts.hpp"
#include "basalt/kernels/cpu/pool.hpp"
#include "basalt/kernels/sampler.hpp"
#include "basalt/model/beside.hpp"
#include "basalt/model/kv_formats.hpp"
#include "basalt/model/multi_gpu.hpp"
#include "basalt/model/peer_hooks.hpp"
#include "basalt/model/prefill_yield.hpp"
#include "basalt/model/rope_flags.hpp"
#include "basalt/model/route_flags.hpp"
#include "basalt/program/gpu_select.hpp"
#include "basalt/program/grammar/reply_form.hpp"
#include "basalt/program/grammar/tool_form.hpp"
#include "basalt/spec/suffix_drafter.hpp"

#include <cstdint>
#include <functional>
#include <memory>
#include <optional>
#include <string>
#include <utility>
#include <vector>

namespace basalt {
class GgufFile;
}
namespace basalt::core {
struct ConversationKv;
struct ConversationPrefix;
struct ConversationKvReuse;
class ConversationSegmentPool;
struct ConversationKvSource;
class ConversationKvRead;
struct Json;
class LoadPlan;
class ModelFile;
}
namespace basalt::program {
struct CommonOptions;
}

namespace basalt::model {

/// Geometry of the model as shared code needs it. A model fills what it has; the rest stays zero.
struct ModelDesc {
    std::string arch;
    int64_t n_layers = 0;
    int64_t n_embd = 0;
    int64_t n_vocab = 0;
    int64_t n_expert = 0;        ///< routed experts per layer
    int64_t n_expert_used = 0;   ///< router top-k
    int64_t n_ff_exp = 0;        ///< routed expert hidden width
    int64_t n_expert_shared = 0;
    int64_t context_length = 0;  ///< the longest context the model supports (0: not stated)
    /// ggml type id of the gate/up/down blobs of one routed expert, per layer (empty: read from the tensors).
    std::vector<int32_t> expert_gate_up_type;
    std::vector<int32_t> expert_down_type;
};

/// A per-token side table read from storage (a per-layer embedding or an Engram table).
struct SideTableSpec {
    enum class Kind { Ple, Engram };
    Kind kind = Kind::Ple;
    std::string tensor;          ///< tensor name in the pack
    int64_t row_values = 0;
    int64_t rows = 0;
};

/// Tokenizer source: where the vocabulary lives and which chat template family the server uses.
struct TokenizerSpec {
    std::string vocab_key;       ///< metadata key holding the token list
    std::string chat_format;     ///< server-side chat format name
};

/// Outcome of a model operation.
/// Refused: the request cannot run (no room for its positions or its prompt's workspaces) and the session holds what it
/// held before it; the engine serves on: a batch admission beside running slots waits for room (BWAIT), any other request
/// ends with ERR. Error: the session cannot go on.
enum class Status { Ok, NotImplemented, Error, Refused };

struct Result {
    Status status = Status::Ok;
    std::string message;
    bool ok() const { return status == Status::Ok; }
};

struct LoadRequest {
    std::vector<std::string> paths;   ///< pack or GGUF shards
    std::string diag_dump;            ///< diagnostic: directory for per-layer tensor dumps (empty = off)
    int diag_tier_ram = -1;           ///< diagnostic: fixed RAM-tier experts per layer (-1 = sized from free memory)
    int diag_tier_vram = -1;          ///< diagnostic: fixed VRAM-tier experts per layer (-1 = sized from free memory)
    GpuCards gpus;                    ///< the cards, main first, their mode and shares (multi_gpu.hpp)
    int64_t max_context = 0;          ///< --max-context, or the default every model shares
    int sessions = 1;                 ///< sessions the model will be asked for (its slots)
    bool vision = false;              ///< --vision: requests may carry images (each slot keeps buffers for one)
    std::string expert_profile;       ///< the routing order of the experts (empty: the file's own order)
    std::string expert_profile_save;  ///< nonempty: learn from the serving session's decode lookups
    double expert_profile_save_min = 0;
    int expert_cache = 0;             ///< VRAM expert slots over all layers (0 or -1: from the free memory)
    uint64_t resident_budget = 0;     ///< bytes the RAM tier may take (0: from the free memory)
    int pool_workers = 0;             ///< CPU pool workers (0: the start-up pick, program::auto_pool_workers)
    kernels::cpu::PoolAffinity pool_affinity = kernels::cpu::PoolAffinity::All;
    bool pool_affinity_given = false;
    int peer_reserve_mib = 600;       ///< default reserve per peer
    bool peer_reserve_given = false;  // honour an explicit reserve even when it equals the default
    std::vector<int> peer_reserves_mib; ///< reserves in peer order
    bool prompt_skip = true;          ///< a prompt's far rows may stop at the layer a model says is the last they matter to
    int vram_reserve_mib = 0;         ///< VRAM the main card leaves free beyond what the model needs (0: none)
    bool vram_reserve_given = false;  ///< --vram-reserve-mib passed on the command line (honour even below a model's default floor)
    int spec = 0;                     ///< rows a decode window may hold (0 or 1: one)
    bool draft = false;               ///< run the drafter the pack carries, if any
    int drafter_device = -1;          ///< diagnostic: the CUDA device it runs on (-1: the main card)
    std::string profile_dir;          ///< the engine's data/profiles, where a model finds the files its name keys
    int draft_experts = 32;           ///< the drafter's routed experts each stage keeps (0: all)
    bool diag_tier_frozen = false;    ///< diagnostic: the VRAM tier keeps what it holds, no bus copy and no promotion
    std::vector<basalt::adapter::Named> adapters;   ///< --adapter, by name (none: nothing of them is allocated, launched or logged)
    bool kv_host_vmm = false;         ///< --kv-resident host|auto: back elastic KV cells with NVIDIA host NUMA VMM instead of VRAM
    bool kv_host_vmm_auto = false;    ///< --kv-resident auto: keep as many global KV layers in VRAM as fit, spill overflow to host VMM
    bool mmap_experts = false;        ///< --mmap-experts: keep VRAM homes pinned, back off-card experts via mmap
    std::string kv;                   ///< --kv: the KV storage as the model names it, checked by its flags (empty: default)
    std::string ple_io = "direct";    ///< --ple-io: n-gram table read mode ("direct" or "ram")
    int64_t ple_row_cache = 1048576;  ///< --ple-row-cache: fetched n-gram rows (0: off)
    RopeFlags rope;                   ///< the rope scaling flags, for a model that takes them (rope_flags.hpp)
    RouteFlags route;                 ///< the lossy routing flags, for a model that takes them (route_flags.hpp)
    int64_t kv_resident = 0;          ///< --kv-resident: K/V cells per attention layer kept in VRAM (0: all)
    int64_t kv_floor = 0;             ///< --kv-pool: the KV held from start as a floor, in tokens (core::kKvFloorFull: all of it); 0: none, the pool is elastic
    int diag_rows = 0;                ///< diagnostic: rows of one forward call of a prompt (0: the model's own chunk)
    bool diag_mtp_drafter = false;    ///< diagnostic: a dense pack's MTP layer drafts even where it also has a block drafter
    int64_t prompt_cache_every = 0;   ///< token interval for checkpoints inside a long prompt (0: off)
    bool reproducible = false;        ///< avoid placement decisions based on transfer completion times
};

struct DecodeRequest {
    const int32_t* tokens = nullptr;  ///< window of tokens, row 0 is the next position
    int n_tokens = 0;
    int64_t pos = 0;
    int32_t* next_token = nullptr;    ///< greedy token after the window's last row (optional)
    /// The pick after each row (optional, [n_tokens]). The window's rows then stay until a later call starts at an earlier
    /// position, which drops those past it.
    int32_t* row_tokens = nullptr;
    float* logits = nullptr;          ///< n_vocab logits after the window's last row (optional)
    const kernels::SamplerParams* sampling = nullptr;   ///< how next_token is drawn (null: greedy)
    const int32_t* history = nullptr; ///< per row, the last `history_len` tokens the pick follows (host), for the penalties
    int history_len = 0;
    /// Rows 1 .. n_tokens-1 are the drafts the session's own drafter left last (draft_end), in order. A sampled window may
    /// then keep each by the drafter's proposal (speculative sampling) instead of comparing it with its own draw.
    bool drawn_drafts = false;
    /// Optional: if non-null and the session verified a draft tree, written with the accepted draft count (0..n_tokens-1),
    /// and row_tokens[0..*tree_accepted] holds the accepted tokens followed by the bonus token.
    int* tree_accepted = nullptr;
    /// Upper bound on reply tokens left including this window, or zero if unknown. A scheduling hint only.
    int64_t output_remaining = 0;
    bool probe_first_draft = false;   ///< allow a sampled solo chain to stop after a weak first pick
    /// Unconstrained solo requests only. With tree_accepted, allow the session to sample a prefix of its own
    /// proposals. On success return the actual number of rows checked including the anchor, between 2 and n_tokens.
    int* proposal_rows = nullptr;
};

/// The merged tokens of an encoded picture or video group: `nx` across, `ny` down (0: placed as a sequence). `w` and `h`
/// are the encoder's canvas in pixels (0: not reported). A grid cell's pixel size depends on the encoder.
struct ImageGrid {
    int nx = 0, ny = 0;
    int w = 0, h = 0;
};

struct ImageEncoding {
    std::vector<float> rows;
    int n_rows = 0;
    ImageGrid grid{};
    int encoder_ms = -1;  ///< For concurrent pictures, measure each one's preparation and encoding without its peer's wait.
};

/// One encoded picture or video block embedded inside a mixed text + image PrefillRequest.
struct PrefillImageSpan {
    int64_t pos = 0;                      ///< absolute token position where this image's rows start
    const float* rows = nullptr;          ///< n_rows * n_embd host FP32 embedding rows
    int n_rows = 0;
    ImageGrid grid{};

    bool same_shape(const PrefillImageSpan& b) const {
        return n_rows == b.n_rows && grid.nx == b.grid.nx && grid.ny == b.grid.ny && grid.w == b.grid.w && grid.h == b.grid.h;
    }
};

/// One complete text span between pictures accepted by a grouped image prefill. Its tokens remain the canonical prompt
/// tokens; this only lets a model share the surrounding pictures' prompt pass without changing their order or positions.
struct PrefillTextSpan {
    int64_t pos = 0;
    const int32_t* tokens = nullptr;
    int n_tokens = 0;
    /// The next image delimits this complete span but belongs to the next checkpoint interval.
    bool stop_before_next_image = false;
};

/// Counts are relative to the current text or image span. Callbacks live only for that call.
struct PrefillCallbacks {
    std::function<void(int)> progress;   ///< called at the end of each chunk
    std::function<void(int)> live;       ///< an estimate from a driver thread inside a chunk
    std::function<bool()> stop;          ///< true ends the read at a chunk's end
};

/// An intermediate state on a solo text read. Positions are exclusive.
/// Three optional preceding states can be captured in order in the same read.
/// The model may leave the view empty. A complete view is valid only after the
/// full request succeeds and until the next operation on this session.
struct PrefillCheckpoint {
    int64_t pos;
    core::RunningState& view;
    PrefillCheckpoint* earlier = nullptr;   ///< optional preceding point, one level only
    PrefillCheckpoint* nearby = nullptr;    ///< optional point strictly between earlier and pos
    PrefillCheckpoint* interior = nullptr;  ///< optional position strictly before earlier
};

struct PrefillRequest : PrefillCallbacks {
    const int32_t* tokens = nullptr;
    int n_tokens = 0;
    int64_t pos = 0;
    /// Positions between these tokens and the read's stop, -1 unknown. Outside an explicit complete view, state is saved only there: a model
    /// may leave rows further back short of its last layers.
    int64_t rows_after = -1;
    int total_tokens = 0;                ///< what the whole prompt still has to read, this part included: sizes the workspaces
    bool more = false;                   ///< another part follows: the workspaces stay until end_prompt()
    PrefillYield* yield = nullptr;       ///< optional cooperative return, only when prefill_yieldable() is true
    int chunk_rows = 0;                  ///< the original chunk partition of a cooperatively resumed part
    bool beside = false;                 ///< other sessions' decode windows run while this reads (read_beside): the read may
                                         ///< leave them part of the card
    bool between = false;                ///< other sessions' decode windows run between this read's chunks (on the same thread)
    bool others = false;                 ///< other sessions are decoding: their windows go on after this read
    const int32_t* next_tokens = nullptr;///< optional: tokens of the next grid chunk right after tokens[0..n_tokens) for prefetch
    int next_n = 0;                      ///< count of tokens at next_tokens (0: none)
    const PrefillImageSpan* images = nullptr; ///< optional: sorted image blocks inside [pos, pos + n_tokens)
    int n_images = 0;                    ///< count of image blocks in `images`
    PrefillCheckpoint* captures = nullptr;
    bool adaptive_copies = false;        ///< a solo text prompt may continue pending decode transfers
    bool resumed_text = false;           ///< a plain solo suffix of a complete cached text prefix
    /// Optional, at a settled interior pass boundary. The absolute position and running state are valid for this
    /// call only. A model may skip it and must keep its normal partition of the read.
    std::function<bool(int64_t, const core::RunningState&, std::string&)> checkpoint;
};

/// Model-owned per-conversation state (recurrent state, KV, windows).
class ModelSession {
public:
    virtual ~ModelSession() = default;
    virtual Result decode_window(const DecodeRequest& r) = 0;
    virtual Result prefill_chunk(const PrefillRequest& r) = 0;
    /// Can this solo text read offer a checkpoint inside the staged pass?
    virtual bool prefill_checkpoint(int64_t, int64_t) const { return false; }
    /// The canonical prompt chunk: a batch admission reads its prompt in chunks that end at multiples of it (absolute
    /// positions) or at the read's end, each on a worker thread beside the other sessions' decode windows, so the model's
    /// prefill_chunk makes its card current itself and shares no scratch with decode windows; 0: reads stay exclusive.
    virtual int prefill_window_rows() const { return 0; }
    /// Chunk grid of a batch admission while no other slot is actively decoding (still bounded for BYIELD). Defaults to
    /// prefill_window_rows(); streaming-MoE models can return a wider chunk here so solo reads on slots >= 1 do not
    /// stream their RAM expert tier twice as often.
    virtual int prefill_alone_rows() const { return prefill_window_rows(); }
    /// The fewest rows a chunk of that grid holds; a shorter first or last one is read with its neighbor (a model whose
    /// prompt path computes a short chunk in another precision). 0: the first and last chunks are what the grid leaves.
    virtual int prefill_alone_min_rows() const { return 0; }
    /// The fewest rows a chunk of a longer read holds while other slots decode; with one, the cuts lie multiples of 256 rows
    /// from the read's start, off the grid. Under half of prefill_window_rows. 0: the first and last chunks are what the grid leaves.
    virtual int prefill_running_min_rows() const { return 0; }
    /// The fewest rows of such a chunk that read beside the windows; a shorter chunk is read on the serving thread between
    /// rounds (a model that reads it as decode windows on the windows' scratch).
    virtual int prefill_beside_rows() const { return 1; }
    /// The position the next chunks read from (what the slot holds past it is replaced) and whether the request brings
    /// pictures: told before the read is planned.
    virtual void prefill_from(int64_t pos, bool pictures) { (void) pos; (void) pictures; }
    /// Whether a chunk read beside the windows is paced by the step budget (model/beside.hpp). false: the rounds run as
    /// soon as they are ready and the chunk is never held, the card's stream priorities sharing it between them.
    virtual bool prefill_beside_paced() const { return true; }
    /// Called on the serving thread at every turn of a beside read's loop, between rounds: a model whose chunk posts work
    /// that must not run beside a window (state the windows also use) runs it here.
    virtual void beside_service() {}
    /// The prompt tokens such a read may take between two rounds of the running slots (beside.hpp). A model whose chunk holds the
    /// card long for its tokens returns fewer than the default, so that the slots do not wait for it.
    virtual int64_t beside_step_tokens() const { return kStepTokens; }
    /// The fewest rows of a read beside running slots that goes in chunks between their rounds; a shorter read is one
    /// part (it stalls the running slots about as long as a chunk and its windows would). 0: every read follows the grid.
    virtual int64_t prefill_between_min_rows() const { return 0; }
    /// The spacing of the checkpoints inside a long prompt part, at multiples of it; the read is cut there, so a model that
    /// streams its weights per chunk returns 0: none.
    virtual int64_t prompt_checkpoint_rows() const { return 0; }
    /// An optional checkpoint before changed media that does not alter this model's native prompt partition. `from` is
    /// the exact read-span start after existing server stops; `before` is the first media row. None by default.
    virtual std::optional<int64_t> fixed_prompt_prefix_cut(int64_t from, int64_t before) const {
        (void) from;
        (void) before;
        return std::nullopt;
    }
    /// Whether the server may insert mid-prompt checkpoints at boundaries shared by concurrent prompts. Models whose
    /// partial-residency prompt path changes expert dispatch or kernel precision on short tails return false.
    virtual bool shares_prompt_prefixes() const { return true; }
    /// A text read can return at a committed boundary, keeping the session's KV, running state and draft context.
    virtual bool prefill_yieldable() const { return false; }
    /// True when prefill_chunk accepts mixed text + PrefillImageSpan blocks in a single call.
    virtual bool prefill_mixed_images() const { return false; }
    /// True when the session may accept groups of complete pictures. Each kind of group may decline independently.
    virtual bool prefill_image_groups() const { return false; }
    /// Preferred token span when coalescing mixed text + image blocks (0: engine default).
    virtual int prefill_mixed_chunk_rows() const { return 0; }
    /// True when prefill_chunk takes pictures wherever they lie among its tokens, also part of one: the server then cuts,
    /// paces and resumes a read with pictures as it does a text's, and never calls prefill_embeddings.
    virtual bool prefill_pictures_as_text() const { return false; }
    /// The rows a decode_batch call holds in all; 0: this model's sessions do not batch their windows.
    virtual int batch_rows() const { return 0; }
    /// The rows one batch window may hold: what decode_batch accepts. A model whose packing cap (batch_rows) can move between
    /// a round's planning and its window returns the larger one here.
    virtual int batch_capacity() const { return batch_rows(); }
    /// The rows a round of `slots` running windows fills at most: a model whose rows cost more than drafts return when many
    /// slots run returns fewer (with one row a slot, no slot drafts). Past batch_rows() the round runs several windows of at
    /// most batch_rows() rows each.
    virtual int round_rows(int slots) const {
        (void) slots;
        return batch_rows();
    }
    /// The most rows at or below `rows` a window of this model runs from a graph captured ahead (at least the slots' one
    /// row each when `rows` holds them): the planner trims draft rows down to it, so a round never captures. `rows` itself:
    /// every row count is captured ahead, or captures on first use.
    virtual int window_rows_class(int rows) const { return rows; }
    /// False: the draft policies price a window's rows by a fixed model, not by the wall-clock time rounds took, so the window
    /// widths a request runs (and with them everything counted in windows) do not vary with timing. True: measured.
    virtual bool timed_windows() const { return true; }
    /// How many proposals to request after a verified window in solo timed decoding.
    virtual int next_drafts(int fallback, int /*rows*/, int /*accepted*/) const { return fallback; }
    /// True: the engine shapes this model's rounds by what they measured (serve's batch_plan.hpp). When routed_experts() is
    /// non-zero, DraftCost prices each draft row against a fitted single-window cost model (superseding group splitting and
    /// whole-round draft switching); otherwise GroupPolicy cuts rounds into groups and SpecPolicy toggles drafts per round.
    /// False keeps main's rounds: one group up to batch_rows(), the cheapest a row where one wide window reads the weights
    /// once, and drafts every round (a model whose windows' bits depend on its drafter having seen every window keeps false).
    virtual bool measured_rounds() const { return false; }
    /// A model whose batch rounds of `slots` running slots always draft and give every slot its whole draft window within
    /// round_rows(): no round without drafts, no per-slot or per-round draft share below what round_rows() holds.
    virtual bool full_draft_windows(int slots) const {
        (void) slots;
        return false;
    }
    /// The routed experts a layer has and a token picks (0, 0: a dense model), for the round's draft cost model.
    virtual std::pair<int, int> routed_experts() const { return {0, 0}; }
    /// The windows reqs[0..n) of the distinct sessions[0..n) (sessions of one model, this one among them) as one batch, the
    /// model's weights read once: each session ends as after its own decode_window(reqs[i]). The windows' rows total at most
    /// batch_rows().
    virtual Result decode_batch(ModelSession* const* sessions, const DecodeRequest* reqs, int n) {
        for (int i = 0; i < n; ++i)
            if (Result r = sessions[i]->decode_window(reqs[i]); !r.ok()) return r;
        return {};
    }
    /// True when this session's decode_batch can overlap two disjoint microbatches across a 2-card layer split:
    /// decode_batch_stage0 runs on card 0 (main thread) while decode_batch_stage1 of an earlier microbatch runs
    /// concurrently on card 1 (worker thread). Default false: standard serial decode_batch.
    virtual bool split_pipeline_capable() const { return false; }
    /// True when the drafter lives on card 1 (head card) rather than card 0,
    /// so draft_batch runs while card 1 is idle before launching the next microbatch's stage 1.
    virtual bool split_pipeline_draft_on_stage1() const { return false; }
    /// True when the batch check may run its overlapped pass on these sessions: decode_batch_stage0 of one call on the
    /// calling thread while decode_batch_stage1 of the call before it (other sessions) runs on a second thread.
    virtual bool split_pipeline_overlap_check() const { return false; }
    /// True when splitting `total_rows` across `n_slots` into two pipelined microbatches is faster than one serial window.
    virtual bool split_pipeline_worthwhile(int n_slots, int total_rows) const {
        (void) n_slots;
        (void) total_rows;
        return true;
    }
    /// Stage 0 of a 2-card split-pipelined batch (card 0: reserve, stage, layers [0, cut), hand-off out) over n >= 1
    /// distinct sessions of this model (this one first).
    virtual Result decode_batch_stage0(ModelSession* const* sessions, const DecodeRequest* reqs, int n) {
        (void) sessions; (void) reqs; (void) n;
        return {Status::NotImplemented, "split pipeline not supported"};
    }
    /// Stage 1 of a 2-card split-pipelined batch (card 1: hand-off in, layers [cut, L), head, take, draw, sync) for
    /// the group that just finished decode_batch_stage0. May run on a dedicated worker thread concurrently with
    /// decode_batch_stage0 or card-0 drafting of a disjoint microbatch.
    virtual Result decode_batch_stage1(ModelSession* const* sessions, const DecodeRequest* reqs, int n) {
        (void) sessions; (void) reqs; (void) n;
        return {Status::NotImplemented, "split pipeline not supported"};
    }
    /// Marks whether another microbatch's card-1 stage 1 is concurrently in flight, so card-0 drafting skips
    /// card-1 work that stage 1 owns.
    virtual void set_split_pipeline_overlap(bool) {}
    /// Before each batch round, with the `running` slots about to run (this one among them, the first): the model's upkeep
    /// between rounds (an expert tier that follows what the slots route); a failure ends the round.
    virtual Result round_begin(int running) {
        (void) running;
        return {};
    }
    /// After the batch rounds' last decode_batch over sessions[0..n) (this one first; a lone decode_window, n = 1) and before
    /// any of them drafts: the rows each window keeps (its accepted drafts and the pick after them, fewer where its request
    /// ended). A model that settles a window's state at once (a verifier that rolls the rejected rows back) does it here;
    /// the default leaves it to the next window's position.
    virtual Result decode_kept(ModelSession* const* sessions, const int* kept, int n) {
        (void) sessions; (void) kept; (void) n;
        return {};
    }
    /// Takes the memory the session will hold (expert tiers), so the first request does not wait for it.
    virtual Result prepare() { return {}; }
    /// Called once on the first session when a request finishes with no slot still decoding.
    virtual void between_requests() {}
    /// Once on clean serving shutdown, after any split work has drained.
    virtual void end_serving() {}
    /// The prompt is read: workspaces a part kept with `more` go back.
    virtual void end_prompt() {}
    /// Another admission's prompt read follows at once (until the next end_prompt): buffers the read holds may stay for it.
    virtual void admissions_follow(bool more) { (void) more; }
    /// A logit bias (device copy, n_vocab floats) for the next draws; null clears it.
    virtual Result set_logit_bias(const float* bias) { (void) bias; return {Status::NotImplemented, "this model takes no logit bias"}; }
    /// The id of the adapter a request names (`name` empty: names none), 0 the base model; `known` false: there is no such one.
    virtual uint64_t adapter_id(const std::string& name, bool& known) const { known = name.empty(); return 0; }
    /// Whether adapter `id` applies only during decode (prompts run neutrally on the base model and caches key to base).
    virtual bool adapter_decode_only(uint64_t id) const { (void) id; return false; }
    /// The session's tokens from here run with this adapter.
    virtual void set_adapter(uint64_t id) { (void) id; }
    /// Extra model-owned identity words for the disk conversation store (e.g. how the running state
    /// lies over the cards, so a conversation saved over other cards is never taken for one of this start's).
    /// Returns false when a configured external input cannot be identified and disk caching must stay off.
    virtual bool disk_identity_extra(std::string& out) const { (void) out; return true; }
    /// Whether a slot's request may carry a logit bias beside other slots' windows (each slot's own bias applies to its windows).
    virtual bool slot_logit_bias() const { return false; }
    /// Draws the token of row `row` of the last decoded window again under optional packed bitmask `allow_mask`
    /// (`(n_vocab + 31) / 32` words; bit 0 bans) and optional per-token `bias` (`n_vocab` floats, overriding the
    /// session's active logit bias for this draw; pass `nullptr` to keep it).
    virtual Result resample_row(int row, const uint32_t* allow_mask, const float* bias, int32_t& token) { (void) row; (void) allow_mask; (void) bias; (void) token; return {Status::NotImplemented, "this model cannot draw again"}; }
    /// The rows of a neural draft window, including the anchor. One when drafting is off.
    virtual int max_window() const { return 1; }
    /// Rows the session can verify from an exact history match. Neural draft storage still uses max_window().
    virtual int max_lookup_window() const { return max_window(); }
    /// Let only a series that fills the proposed window take priority over the ordinary lookup policy.
    virtual bool full_series_only() const { return false; }
    /// The count of consecutive solo windows resets on a shared round. Other totals span the request.
    struct SeriesHistory { int64_t windows, solo_windows, offered, accepted; };
    /// A lone slot may borrow otherwise idle rows for a complete series proposal. Zero keeps the usual lookup limit.
    virtual int solo_series_rows(const SeriesHistory&) const { return 0; }
    /// A solo slot may take drafts from the request that drew its first token in this session.
    virtual bool draft_on_admission() const { return false; }
    /// Whether a fully verified greedy series of this width can save the next neural draft pass.
    /// The caller also checks that the next proposal fills another window within the session's limits.
    virtual bool skip_draft_for_series(int rows) const { (void) rows; return false; }
    /// The rows a teacher-forced verify window (ppl= / score=) may hold, including all rows copy_logits() can read;
    /// defaults to max_window().
    virtual int max_verify_window() const { return max_window(); }
    /// True when the last decode_window ran uncaptured: its time is not what a window of its shape costs.
    virtual bool window_cold() const { return false; }
    /// The running totals behind a window's time (core/window_parts.hpp); false when the model keeps none.  The
    /// default reports the shared window clock (core/window_clock.hpp), so every model reports its window's parts.
    virtual bool window_parts(core::WindowParts& parts) const { core::window_clock::fill(parts); return true; }
    /// Host milliseconds the last decode_window spent capturing and instantiating CUDA graphs; its time less these is what
    /// a window of its shape costs once captured.
    virtual double window_capture_ms() const { return 0.0; }
    /// Totals for adaptive copies into the devices that run layers, evictions to RAM, and the copy worker.
    virtual core::DecodeHostTiming::AdaptStats decode_adapt_stats() const { return {}; }
    virtual int prompt_fold_window() const { return 1; }
    /// Accept a final, incomplete read as forced rows of the first reply window. A model that needs the
    /// prompt tokens for its drafter records them here, just as on the separate read.
    virtual bool fold_read_tail(const int32_t*, int) { return false; }
    /// With prompt folding on, how many rows before a fresh turn checkpoint already use the same verify windows.
    virtual int64_t prompt_fold_turn_limit() const { return 0; }
    /// The most rows a prompt read may run past a checkpoint position before the checkpoint is saved there: the model's
    /// running state stays valid at that position up to that far behind the read's end (0: no lag). The server reads the
    /// rows after a turn checkpoint in the same part and saves the checkpoint when the part ends.
    virtual int64_t checkpoint_lag_rows() const { return 0; }
    /// Whether a solo prompt may stop after a repeated document to save an ordinary checkpoint.
    virtual bool document_checkpoints() const { return false; }
    /// With prompt folding on, the rows of one slot's forced prompt window inside a batch window (0: max_window(), the rows a
    /// decode window holds). A model that reads its short prompts in windows of a set width returns it, so a folded prompt
    /// is cut where its solo read is.
    virtual int prompt_fold_rows() const { return 0; }
    /// With prompt folding on: true when a prompt folds only beside company: the server says another request waits to be
    /// admitted (BGEN more=1) or another slot still reads its prompt in the windows. A lone request or a one-at-a-time
    /// refill then reads its prompt as it does without folding.
    virtual bool prompt_fold_with_company() const { return false; }
    /// With prompt folding on: the most rows before a prompt's last token that fold (default: no limit). A model whose own
    /// read runs a longer prompt as chunks returns the rows its read runs as windows, so the fold takes only the prompts its
    /// solo read cuts the same way.
    virtual int64_t prompt_fold_read_limit() const { return INT64_MAX; }
    /// With prompt folding on: true when a slot's forced prompt rows ask for no head (their picks are never used).
    virtual bool prompt_fold_headless() const { return false; }
    /// Rows the first decode window of a request may hold when it reads a prompt's tail (the rows past a turn checkpoint).
    /// A session returning more than 1 reads `history` and draws by window row, also when only next_token is asked.
    virtual int first_window_rows() const { return 1; }
    /// The most rows a decode window starting at `pos` may hold, so that it ends at a position where the session changes
    /// state between windows (0: no limit). Only drafted windows are shortened; a row gives the same bits in any window.
    virtual int window_limit(int64_t pos) const { (void) pos; return 0; }
    /// For a drafter that sets its windows' length itself (a stop rule in its chain): the rows of the next window over its
    /// drafts `chance[0..n)` (one plus the drafts it keeps); the draft policy then only weighs a lookup proposal against
    /// them. 0: the policy picks the length from the drafts' stated chances.
    virtual int own_window(const float* chance, int n) const { (void) chance; (void) n; return 0; }
    /// Whether the engine may fill a window with host-supplied drafts (prompt-lookup via CommonOptions::suffix_draft,
    /// or grammar-forced continuations via Guard::refine_drafts) in place of or after the drafter's: any window's rows
    /// are verified the same way, so only speed changes. Sessions returning false receive grammar draft pruning only
    /// by design, never forced appends.
    virtual bool copy_drafts() const { return false; }
    virtual bool owns_side_table() const { return false; }
    /// The proposals a window's prompt lookup may carry to replace a drafter's launch.
    /// A model that owns a per-token side table has a drafter worth filling the
    /// whole window for, so its lookup asks for the window's own room; every other model keeps
    /// LONG_ORDER, which is what it asked for before.
    virtual int lookup_fill_cap() const { return owns_side_table() ? max_window() : spec::SuffixDrafter::LONG_ORDER; }
    /// Starts `n` drafts (at most max_window() - 1) after `anchor`, the token at position `pos`. The rows of the last window
    /// before `pos` were accepted.
    virtual Result draft_begin(int32_t anchor, int64_t pos, int n) { (void) anchor; (void) pos; (void) n; return {Status::NotImplemented, "this model has no drafter"}; }
    /// A hook the next draft_begin may run once its kernels are launched, before it waits for them (the engine's commit
    /// bookkeeping and the tokens' output then run in the drafter's shadow); null clears it. The engine runs the hook
    /// itself after draft_begin when the session did not.
    virtual void set_draft_launch_hook(const std::function<void()>* hook) { (void) hook; }
    /// draft_begin for `count` sessions of this model (peers[i] after anchors[i] at pos[i], n[i] drafts), in one pass where
    /// the model can; each session's draft_end then reads its own.  The default starts each in turn.
    virtual Result draft_batch(ModelSession* const* peers, const int32_t* anchors, const int64_t* pos, const int* n, int count) {
        for (int i = 0; i < count; ++i)
            if (Result r = peers[i]->draft_begin(anchors[i], pos[i], n[i]); !r.ok()) return r;
        return {};
    }
    /// Whether draft `j` (from 0) of `n` can be in the next window, from the chances of drafts 0..j (the later ones not
    /// known yet).
    using DraftNeed = std::function<bool(const float* chance, int j, int n)>;
    /// The drafts draft_begin started: `n` tokens and each one's estimated chance of acceptance, at most `max_n`. A
    /// session that makes its drafts in turn may stop before the first draft `need` rules out (when set): no window
    /// would verify it, so only its time is at stake.
    virtual Result draft_end(int32_t* ids, float* conf, int max_n, int& n, const DraftNeed& need) { (void) ids; (void) conf; (void) max_n; (void) n; (void) need; return {Status::NotImplemented, "this model has no drafter"}; }
    /// Rows row0..row0+n of the last decoded window: picks[t]'s log probability and the row's `top` likeliest tokens,
    /// kernels::kLogprobStride floats a row to the host `out` (basalt/kernels/logprobs.hpp).
    virtual Result row_logprobs(int row0, int n, const int32_t* picks, int top, float* out) { (void) row0; (void) n; (void) picks; (void) top; (void) out; return {Status::NotImplemented, "this model keeps no logits"}; }
    /// The logits of row `row` of the last decoded window (n_vocab floats).
    virtual Result copy_logits(int row, float* out) { (void) row; (void) out; return {Status::NotImplemented, "this model keeps no logits"}; }
    /// low: the VRAM the session can give back goes back to the driver; else it is taken again. The slots it holds now,
    /// left at -1 by a session with no cache to lend (it answers ok and SLEEP goes on to the driver). Without this the
    /// model cannot sleep.
    virtual Result set_low_memory(bool low, int64_t& expert_slots) { (void) low; (void) expert_slots; return {Status::NotImplemented, "this model cannot give VRAM back"}; }
    /// What the session leaves free on the main card from now on (`mib` < 0: the start's reserve), through prompts and
    /// images too; its VRAM use is resized to that now. The slots it holds now.
    virtual Result set_vram_reserve(int64_t mib, int64_t& expert_slots) { (void) mib; (void) expert_slots; return {Status::NotImplemented, "this model cannot give VRAM back"}; }
    /// The running state at position `pos`: what cannot be rewound. Positional state stays valid below it.  Its size, which
    /// a checkpoint's host buffer takes, and the device regions it lives in (packed in this order into the checkpoint's
    /// bytes, the same list whatever the position) with the stream the session works on: the shared engine copies them
    /// (basalt/core/checkpoint_transfer.hpp).  `save`: a checkpoint is about to be taken at `pos`; the session brings its
    /// state to `pos` first, or refuses.
    virtual size_t running_bytes() const { return 0; }
    virtual Result running_state(int64_t pos, bool save, core::RunningState& s) { (void) pos; (void) save; (void) s; return {Status::NotImplemented, "this model keeps no checkpoint"}; }
    /// The regions of running_state() hold a checkpoint's bytes again, `head` (its size as running_state gave it) the host
    /// part saved with them: the session's own record of them follows.
    virtual Result running_restored(int64_t pos, const uint8_t* head) { (void) pos; (void) head; return {}; }
    /// A restore is about to write the regions of running_state(pos, false): called before that call and before the first
    /// copy.  Sizing alone (running_state without this) writes nothing.  Until running_restored the state is the restore's.
    virtual Result running_restore_begin(int64_t pos) { (void) pos; return {}; }
    /// The positional state below `positions`, one entry per layer that holds any, in the store's K/V form: a layer's
    /// `page_size` is the positions behind one of its rows, `cells` its rows times that.  What a conversation parked
    /// out of VRAM takes along; a store cuts it at any position, so restore takes what a cut left.
    virtual size_t cells_bytes(int64_t positions) const { (void) positions; return 0; }
    virtual size_t cells_capture_bytes(int64_t positions, const core::ConversationKvReuse*) const {
        return cells_bytes(positions);
    }
    virtual Result save_cells(std::vector<core::ConversationKv>& kv, int64_t positions) { (void) kv; (void) positions; return {Status::NotImplemented, "this model keeps no cells"}; }
    /// An untiered park can fund its fresh capture with this many interchangeable full segments.
    virtual size_t park_cells_bytes(int64_t positions, size_t& full_segments) const {
        full_segments = 0;
        return cells_bytes(positions);
    }
    virtual std::vector<size_t> park_prefault_sizes(int64_t) const { return {}; }
    virtual Result save_park_cells(std::vector<core::ConversationKv>& kv, int64_t positions, core::ConversationSegmentPool*) {
        return save_cells(kv, positions);
    }
    /// For a single session with no disk spill. A funded segment pool
    /// permits lending resident bytes until the first overwrite. A new
    /// prefix made without a pool must own all its bytes on the host.
    virtual Result save_branch_cells(std::vector<core::ConversationKv>& kv, int64_t positions,
                                     core::ConversationSegmentPool* pool, int64_t, bool) {
        return save_park_cells(kv, positions, pool);
    }
    /// Keep a materialized RAM prefix alive from admission through a branch capture.
    /// Charge any unused tail as well. It remains allocated with the owner.
    virtual std::shared_ptr<core::ConversationPrefix> park_prefix(int64_t, int64_t, size_t& unused) const {
        unused = 0;
        return {};
    }
    /// Already accounted full segments that can pass directly between
    /// two consecutive images, over and above the optional warm reserve.
    virtual size_t replaceable_segments(int64_t) const { return 0; }
    virtual bool reuses_restored_cells() const { return false; }
    /// Reuse only buffers physically restored into this session, bounded by the first subsequent rewrite.
    virtual Result save_reusing_cells(std::vector<core::ConversationKv>& kv, int64_t positions,
                                     core::ConversationKvReuse&, size_t* reused_bytes) {
        if (reused_bytes) *reused_bytes = 0;
        return save_cells(kv, positions);
    }
    virtual Result restore_cells(const std::vector<core::ConversationKv>& kv, int64_t positions) { (void) kv; (void) positions; return {Status::NotImplemented, "this model keeps no cells"}; }
    /// The positional state below `positions` copied device to device from `from`, another session of this model whose
    /// cells below `positions` hold the conversation to continue; copies_cells() says whether the model does.
    virtual bool copies_cells() const { return false; }
    /// Check source eligibility without changing either session or issuing device work.
    virtual bool can_copy_cells_from(const ModelSession&, int64_t) const { return copies_cells(); }
    virtual Result copy_cells_from(ModelSession& from, int64_t positions) { (void) from; (void) positions; return {Status::NotImplemented, "this model copies no cells"}; }
    /// Copy an idle conversation's committed end, including its running state. Never used for a decoding source.
    virtual int64_t idle_copy_limit() const { return 0; }   ///< largest suffix the normal read takes through decode windows
    virtual Result copy_idle_end(ModelSession&, int64_t) { return {Status::NotImplemented, "this model copies only checkpoints"}; }
    /// Whether the session gives its cells where they are (cells_source) and takes them from a disk read that left them
    /// in its files (restore_cells_read): a conversation RAM does not admit whole then goes to and from the disk tier a
    /// buffer at a time.
    virtual bool streams_cells() const { return false; }
    /// What save_cells would copy, as readers of the session's own buffers (no copy now); the session stays as this
    /// leaves it while `kv` is read, on the thread of this call.  A layer whose readers reach a buffer other sessions
    /// write as they decode says so (ConversationKvSource::shared): the others' windows wait for such a read.
    virtual Result cells_source(std::vector<core::ConversationKvSource>& kv, int64_t positions) { (void) kv; (void) positions; return {Status::NotImplemented, "this model keeps no cells"}; }
    /// restore_cells from a disk read that left the cells in its files (`shapes`: the layers as restore_cells takes them,
    /// with empty buffers), each piece copied into the session as it arrives.
    virtual Result restore_cells_read(const std::vector<core::ConversationKv>& shapes, core::ConversationKvRead& kv, int64_t positions) { (void) shapes; (void) kv; (void) positions; return {Status::NotImplemented, "this model keeps no cells"}; }
    /// The tokens the session holds from now on, position by position (a restored conversation's).
    virtual Result set_history(const int32_t* tokens, int64_t n) { (void) tokens; (void) n; return {}; }
    /// Conversations shorter than this are cheaper to read again than to keep on disk.
    virtual int64_t disk_min_tokens() const { return 8192; }
    /// Positions per pooled indexer row in the conversation disk store (1 when the model has no pooled rows).
    virtual int64_t disk_row_cells() const { return 1; }
    /// The routed experts of decode so far: `lookups` the main card or the CPU served, `hits` the main card's share of
    /// those, `offloaded` what a bus copy or another card served, `files` those of `lookups`
    /// read from the file, `peer` the part of `offloaded` a second card held (the rest crossed a bus).
    struct ExpertCounts { int64_t hits = 0, lookups = 0, offloaded = 0, files = 0, peer = 0; };
    virtual ExpertCounts expert_counts() const { return {}; }
    /// The experts each GPU holds now (CUDA ordinal, slots, their VRAM bytes); empty without routed experts.
    struct CardExperts { int device = 0; int64_t slots = 0; uint64_t bytes = 0; };
    virtual std::vector<CardExperts> experts_by_card() const { return {}; }
    /// Share of routed experts currently off all GPUs (0 when every expert is on a card).
    virtual double off_card_expert_share() const { return 0.0; }
    /// The VRAM the session's KV cache maps now on each card it uses (CUDA ordinal, bytes); empty when the session does
    /// not say.
    struct CardKv { int device = 0; uint64_t bytes = 0; };
    virtual std::vector<CardKv> kv_by_card() const { return {}; }
    /// The KV pages each card holds that no session maps: a --kv-pool floor's free pages (core::KvReservoir::free_bytes).
    /// The model's whole count, the same from any of its sessions; empty without a floor.
    virtual std::vector<CardKv> kv_unmapped_by_card() const { return {}; }
    /// The server's expert map (core/expert_map.hpp): the 576 cells over `total` pairs (core/expert_map.hpp), each one's home (core::ExpertHome) and its
    /// decode lookups since the last call; the first call starts the counting. False without routed experts.
    virtual bool expert_map(int64_t& total, std::vector<uint8_t>& homes, std::vector<uint32_t>& routed) {
        (void) total; (void) homes; (void) routed;
        return false;
    }
    /// A dense model's weights as the server's map (core::weight_map_build): `total` bytes of its layers, kExpertMapCells
    /// cells each with its home (core::ExpertHome) and a count of 0. False for a model with routed experts.
    virtual bool weight_map(int64_t& total, std::vector<uint8_t>& homes, std::vector<uint32_t>& routed) {
        (void) total; (void) homes; (void) routed;
        return false;
    }
    /// Facts for the engine's INFO lines once the session is prepared: `key=value` words.
    virtual std::string info_words() const { return {}; }
    /// The shared KV pool (core/kv_pool.hpp): a session that backs its per-position cells from one pool as its conversation
    /// grows reaches the whole context while the pool has room. Backs the cells of `positions` positions: Refused, with
    /// nothing changed, when the pool is short. A session whose caches are its own, sized at start, has them already.
    virtual Result kv_back(int64_t positions) { (void) positions; return {}; }
    /// Gives the pool back the cells past `positions` (0: the conversation left the card).
    virtual void kv_trim(int64_t positions) { (void) positions; }
    /// The pool's figures for the log, empty without a pool: its bytes, what is free and what this session backs.
    virtual std::string kv_pool_line() const { return {}; }
    /// Whether this session could back `positions` positions from its shared KV pool once `freed` (another session of the
    /// same model) gave its backing back via kv_trim(0). 1: yes (a pool-budget shortage that freeing `freed` resolves);
    /// 0: no (still short even after freeing `freed`); -1: unknown or not pool-budget-limited.
    virtual int kv_fits_after(int64_t positions, const ModelSession& freed) {
        (void) positions;
        (void) freed;
        return -1;
    }
    /// The device bytes the model's experts want beyond what the cards have free once this session's cells back
    /// `positions` positions: experts (an expert tier's slots, expert copies) that gave their room to caches, or that the
    /// grow would send back; 0 when none. While it is above 0, idle conversations leave VRAM before the session backs
    /// them (kv_back): cached KV gives way to experts.
    virtual uint64_t kv_room_wanted(int64_t positions) { (void) positions; return 0; }
    /// The device bytes a prompt read of `tokens` tokens wants beyond what the cards have free for buffers of its own; 0
    /// when none. Without them the read borrows from the experts (and gives them back after it), so while it is above 0
    /// idle conversations leave VRAM before the read starts, as for kv_room_wanted.
    virtual uint64_t prompt_room_wanted(int64_t tokens) { (void) tokens; return 0; }
    /// The device bytes a cold prompt of `prompt_tokens` tokens (backing up to `positions` positions; 0 when called
    /// right before a read) needs to reclaim from unripe idle conversations (`idle[0..n_idle)`) before the prompt
    /// starts, to avoid shrinking the prompt chunk, collapsing the expert cache, or falling back to decode windows;
    /// 0 when the prompt runs cleanly beside them (preserving their idle grace).
    virtual uint64_t prompt_preempt_wanted(int64_t positions, int64_t prompt_tokens,
                                           const ModelSession* const* idle = nullptr, int n_idle = 0) {
        (void) positions;
        (void) prompt_tokens;
        (void) idle;
        (void) n_idle;
        return 0;
    }
    /// Between windows, once caches gave room back: the experts take what is free.
    virtual void kv_room_take() {}
    /// An elastic KV's ceiling (core/elastic_kv.hpp): the positions the session can back before the expert cache would go below
    /// the slots a prompt chunk needs; -1 without an elastic KV.
    virtual int64_t kv_ceiling() { return -1; }
    /// True when an elastic-KV session backs cells past its start base.
    virtual bool kv_above_base() const { return false; }
    /// Trim an elastic KV down to at least `keep` positions (0: down to its start base) and return freed VRAM to the expert
    /// tier. Returns the positions given back (0 without an elastic KV or when already at or below the target).
    virtual int64_t trim_kv(int64_t keep) { (void) keep; return 0; }
    /// The VRAM reply line of the last set_vram_reserve or set_low_memory when the model writes its own (with what it
    /// lent and could lend); empty: the shared server writes its short line.  Taken once.
    virtual std::string take_vram_line() { return {}; }
    /// An encoded picture: `n_rows` embedding rows of the model's width (the encoder's whole block), and its grid of
    /// merged tokens when the model places rows by it (else {0, 0}). Rows with no vision support leave the default.
    virtual Result encode_image(const uint8_t* data, size_t bytes, std::vector<float>& rows, int& n_rows, ImageGrid& grid) {
        (void) data; (void) bytes; (void) rows; (void) n_rows; (void) grid;
        return {Status::NotImplemented, "this model takes no images"};
    }
    /// Two independent pictures from one request. Implementations may encode them concurrently, but must leave `first`
    /// and `second` in request order. NotImplemented means neither picture was started and the caller may encode serially.
    virtual Result encode_image_pair(const uint8_t* first_data, size_t first_bytes, const uint8_t* second_data,
                                     size_t second_bytes, ImageEncoding& first, ImageEncoding& second) {
        (void) first_data; (void) first_bytes; (void) second_data; (void) second_bytes; (void) first; (void) second;
        return {Status::NotImplemented, "this model has no paired image encoder"};
    }
    /// Whether shared serving should read the next image before completing this one, to offer both to encode_image_pair.
    virtual bool pairs_images() const { return false; }
    /// Several pictures of one request, in order: `done(i, image)` takes each one as encode_image gives it, before a later
    /// one can fail (false: stop). Only called when batches_images() is true.
    virtual Result encode_images(const std::vector<std::vector<uint8_t>>& files,
                                 const std::function<bool(size_t, ImageEncoding&&)>& done) {
        (void) files; (void) done;
        return {Status::NotImplemented, "this model encodes one image at a time"};
    }
    /// Whether shared serving should read a request's pictures ahead and hand them to encode_images together.
    virtual bool batches_images() const { return false; }
    /// For a model whose encoder reads the shared preprocessor's patches (basalt/vision/preprocess.hpp and video.hpp):
    /// one picture's [n][768] or one two-frame video group's [n][1536] patch rows, in merge order, of a w x h canvas,
    /// to n / 4 embedding rows.  What lets the server send it video.
    virtual Result encode_patches(const std::vector<float>& patches, int w, int h, std::vector<float>& rows) {
        (void) patches; (void) w; (void) h; (void) rows;
        return {Status::NotImplemented, "this model reads no video"};
    }
    virtual bool reads_patches() const { return false; }
    /// For a model that reads video through its own processor instead (reads_video): the video file at `path` sampled
    /// at `fps` frames a second (0: the rate the model's processor names), at most `max_frames`, encoded a two-frame group at a time: `group(rows, n)` takes each
    /// group's `n` rows (false: stop, with the writer's error); `groups`, `grid` and `times` (each group's time in
    /// seconds, as the model's prompt writes it) describe what was given.
    virtual Result encode_video(const std::string& path, double fps, int max_frames,
                                const std::function<bool(const std::vector<float>& rows, int n)>& group, int& groups,
                                ImageGrid& grid, std::vector<double>& times) {
        (void) path; (void) fps; (void) max_frames; (void) group; (void) groups; (void) grid; (void) times;
        return {Status::NotImplemented, "this model reads no video"};
    }
    virtual bool reads_video() const { return false; }
    /// The sessions' positions to keep while encoding pictures, indexed by slot. The encoder may borrow spare KV
    /// backing; active sessions also keep room for their next window.
    struct ImageKvHold { int64_t positions = 0; bool active = false; };
    virtual void images_begin(const std::vector<ImageKvHold>& holds) { (void) holds; }
    /// A request's pictures are encoded: the encoder gives its memory back.
    virtual void images_done() {}
    /// Feeds `n_rows` embedding rows (from encode_image) at positions pos.. instead of token embeddings; `grid` as
    /// encode_image gave it.
    virtual Result prefill_embeddings(const float* rows, int n_rows, int64_t pos, ImageGrid grid,
                                      const PrefillCallbacks& = {}) {
        (void) rows; (void) n_rows; (void) pos; (void) grid;
        return {Status::NotImplemented, "this model takes no images"};
    }
    /// Adjacent complete pictures of one shape within a checkpoint interval. NotImplemented means no session state changed and the
    /// caller may feed the first picture through prefill_embeddings.
    virtual Result prefill_image_group(const PrefillImageSpan* images, int n_images, const PrefillCallbacks& = {}) {
        (void) images; (void) n_images;
        return {Status::NotImplemented, "this model does not group picture prefills"};
    }
    /// Two complete pictures with one complete text span between them. A stop before the second picture leaves its
    /// rows for the next read. As with adjacent images, a decline leaves the original serial calls to the caller.
    virtual Result prefill_image_text_pair(const PrefillImageSpan*, const PrefillTextSpan&, const PrefillCallbacks& = {}) {
        return {Status::NotImplemented, "this model does not group text between pictures"};
    }
};

/// A model and its sessions.  Its start runs in three steps (ModelAdapter::start): the model's plan, the one pass that
/// places every byte the plan queued (core::place_start), and the model's attach.
class LoadedModel {
public:
    virtual ~LoadedModel() = default;
    virtual const ModelDesc& desc() const = 0;
    /// The context the loaded model runs with, when it sizes that itself (0: the caller's --max-context stands).
    virtual int64_t context() const { return 0; }
    /// Everything the model will hold is decided and allocated, in the order its sizing depends on (its weights, then what
    /// is sized from the memory left: caches, tiers, prompt stages), and every byte it reads is queued in `reads`; no byte
    /// is placed.  The model makes its req.sessions sessions here, into `sessions`, when what it sizes from the memory left
    /// must see their state; else in attach().
    virtual Result plan(const LoadRequest& req, core::LoadPlan& reads, std::vector<std::unique_ptr<ModelSession>>& sessions) = 0;
    /// Once every queued byte has landed: the model connects what the reads filled (prompt stages, copies made from the
    /// weights, checks of what was placed) and makes its sessions if plan() did not; they are then ready to run.
    virtual Result attach(const LoadRequest& req, std::vector<std::unique_ptr<ModelSession>>& sessions) = 0;
    /// The model's gpu-mode peer (model/peer_hooks.hpp); null for a model that runs no peer.
    virtual PeerHooks* peer() const { return nullptr; }
    /// Card `card`'s part of a several-card run once loaded (0 = the main card), for the start line after the load
    /// (model/multi_gpu.hpp gpu_parts_line): the peer's report when the model has one; empty: nothing to say.
    virtual std::string gpu_report(int card) const { return peer() ? peer()->peer_report((size_t) card) : std::string(); }
};

/// A started model and its sessions.
struct Started {
    std::unique_ptr<LoadedModel> model;
    std::vector<std::unique_ptr<ModelSession>> sessions;
};

/// The texts of the model's own tokens in the pack's vocabulary (a name may hold one `*` for a suffix that differs between files): the defaults of --eos-ids, --turn-token, --image-pad-id,
/// and a video group's pad ("" for a model that reads no video).
struct TokenNames {
    std::vector<std::string> eos;
    std::string turn;
    std::string image_pad;
    std::string video_pad;
    /// The role word after `turn` that opens the model's own reply (empty: the turn token opens no reply).
    std::string reply_role;
    /// The role word after `turn` that opens a system turn (empty: none known): leading system turns are one system prompt.
    std::string system_role;
};

class FlagArgs;
struct FlagRow;     // flag_table.hpp
struct MemoryAsk;   // memory_plan.hpp
struct MemoryPlan;
struct FlagValue;

class ModelAdapter {
public:
    virtual ~ModelAdapter() = default;
    /// Architecture name: the pack `meta.arch` and the GGUF `general.architecture`.
    virtual const char* arch() const = 0;
    /// Refuses a file that is not this model; empty string when it is.
    virtual std::string validate(const GgufFile& meta) const = 0;
    /// Geometry from the file's metadata.
    virtual ModelDesc describe(const GgufFile& meta) const = 0;
    /// The model a start runs, before its plan; null for a model with its own start (run()).
    virtual std::unique_ptr<LoadedModel> make_model() const { return nullptr; }
    /// The start: the model's plan, the bytes it queued announced as the start's total and placed in one pass, its attach;
    /// then the load bar ends.
    Result start(const LoadRequest& req, Started& out) const;
    /// The file names under data/profiles the engine ships for the pack `key` ("<arch>-<layers>x<experts>") names; the
    /// start refuses when one is missing. Empty for a pack the engine ships no profile for.
    /// Optional override for the profile key derived from pack metadata (defaults to `base_key`).
    virtual std::string profile_key_override(const core::Json& /*meta*/, const std::string& base_key) const { return base_key; }
    virtual std::vector<std::string> shipped_profiles(const std::string& /*key*/) const { return {}; }
    virtual std::vector<SideTableSpec> side_tables(const ModelDesc&) const { return {}; }
    virtual TokenizerSpec tokenizer_spec() const = 0;
    /// A model with its own start and serving runs them here to the exit code; nullopt: the shared server runs start()'s sessions.
    virtual std::optional<int> run(program::CommonOptions& o, std::vector<program::GpuCard>& cards) const {
        (void) o; (void) cards;
        return std::nullopt;
    }
    /// The KV cache formats --kv takes, default first, experimental ones marked: the one list the model's flag check, the
    /// plan answer and the bench read. Empty for a model that takes no --kv.
    virtual KvFormats kv_formats() const { return {}; }
    /// Whether this model supports `--kv-resident host` (elastic host NUMA VMM KV backing).
    virtual bool kv_resident_host() const { return false; }
    virtual bool kv_resident_auto() const { return false; }
    /// The verify window a start with these flags runs (0: plain decode), once finish_flags() has run.
    virtual int planned_spec(const program::CommonOptions& o) const;
    /// The flags the quality gate starts this model with, space separated.
    virtual const char* quality_flags() const { return ""; }
    /// The widest window the gate scores on this model; 0 takes what the request asks.
    virtual int quality_window() const { return 1; }
    /// The most slots the model batches: each slot's window takes at least one row of a batch window. A start asking for
    /// more (--max-running) is refused; a model of one slot takes no slot flag.
    virtual int max_slots() const = 0;
    /// Whether a served start with these flags backs its slots from the model's KV pool (continuous.md): it then runs every
    /// request in a slot, --max-running of them (vLLM's max_num_seqs, 1 when unset). False: a start whose sessions hold
    /// their own cells (--kv-resident, a layer split), which serves one request at a time in its solo
    /// session unless --max-running asks for more slots.
    virtual bool pooled_slots(const program::CommonOptions& o) const {
        (void) o;
        return false;
    }
    /// Whether a start with these flags may read a prompt on a worker thread beside other slots' windows (its sessions'
    /// prefill_window_rows above 0 and prefill_beside_rows within it). Batched serving then loads every kernel at start
    /// (a lazy load on that thread can wait on a window kernel that waits on the load); a model that reads between
    /// windows or alone keeps lazy loading, so its start loads what one slot's start loads.
    virtual bool reads_beside(const program::CommonOptions& o) const {
        (void) o;
        return true;
    }
    /// Whether every cuBLAS handle the model makes runs on a workspace of its own: cublasSetWorkspace after the handle's
    /// last cublasSetStream, which resets a handle to the default pool. The start then shrinks the default pool each
    /// handle allocates at creation, which such a model never uses.
    virtual bool blas_own_workspaces() const { return false; }
    /// Requested CUDA stack bytes per thread; zero leaves the driver default alone.
    virtual size_t kernel_stack_limit_bytes() const { return 0; }
    /// What the model runs with several cards: the most cards each mode takes, 0 for a mode it does not run.
    virtual program::GpuModes gpu_modes() const = 0;
    virtual TokenNames token_names() const = 0;
    /// The pre-tokenizer's name in the pack's tokenizer.json and its rule. `ignore_merges`: a piece that is itself a
    /// vocabulary entry is that token, not merged from its bytes (Hugging Face BPE's ignore_merges; llama.cpp ties it to
    /// the pre-tokenizer too).
    struct PreTokenizer {
        const char* name = "";
        void (*split)(const char* text, size_t size, std::vector<size_t>& ends) = nullptr;
        bool ignore_merges = false;
        /// SentencePiece's BPE with byte fallback (program::Tokenizer::set_sentencepiece).
        bool sentencepiece = false;
    };
    virtual PreTokenizer pretokenizer() const = 0;
    /// Every pre-tokenizer the model's packs may name (the pack's tokenizer.json says which); the first one is `pretokenizer()`.
    virtual std::vector<PreTokenizer> pretokenizers() const { return {pretokenizer()}; }
    virtual program::grammar::ToolForm tool_form() const = 0;
    /// Pack-aware tool form (for models whose special tags carry a pack-specific suffix); defaults to tool_form().
    virtual program::grammar::ToolForm tool_form(const core::ModelFile& /*file*/) const { return tool_form(); }
    /// Where the model's reply holds its thinking, for the grammar guard (the default: a <think> block).
    virtual program::grammar::ReplyForm reply_form() const { return {}; }
    /// Pack-aware reply form; defaults to reply_form().
    virtual program::grammar::ReplyForm reply_form(const core::ModelFile& /*file*/) const { return reply_form(); }
    /// The options object of this model: the common flags and its own.
    virtual std::unique_ptr<program::CommonOptions> make_options() const;
    /// Stores a flag of this model's own (the flag table says which models take a flag; the program stores the ones the
    /// common options hold). `value` is what the table read for it; a Custom flag reads its own from `args`. False
    /// when the flag is not this model's to store. `code`: an exit code for a bad value.
    virtual bool apply_flag(const FlagRow& row, const FlagValue& value, FlagArgs& args, program::CommonOptions& o, int& code) const {
        (void) row; (void) value; (void) args; (void) o; (void) code;
        return false;
    }
    /// After the last flag: what the model's flags imply; an exit code when they conflict.
    virtual std::optional<int> finish_flags(program::CommonOptions& o) const { (void) o; return std::nullopt; }
    /// The dry run of the start `ask` describes (memory_plan.hpp): every byte it would place on each card and in host RAM,
    /// sized by the rules the start sizes by, from the pack's meta and index sections alone. A model without one sets
    /// `out.reason` (the default).
    virtual void plan_memory(const MemoryAsk& ask, MemoryPlan& out) const;
};

/// Registry of adapters by architecture name. Registration is explicit (`models::register_builtin_models()`
/// from the program's main), so linking order never decides what exists. `file_arch`: the name the adapter is found
/// by when it is not its own arch() - a pack converted from another tool's file keeps that file's architecture name;
/// the adapter still reports its own, which the flag table, the plans and the start key by.
void register_adapter(std::unique_ptr<ModelAdapter> a, const char* file_arch = nullptr);
/// Null when no adapter has that architecture.
const ModelAdapter* find_adapter(const std::string& arch);
std::vector<std::string> adapter_names();
/// Why no adapter serves `arch`: a Basalt model this build left out (what the build holds and the option that adds
/// it), or an architecture Basalt does not have.
std::string unavailable_architecture(const std::string& arch);
/// The adapter for a file's `general.architecture`, or null with `err` set.
const ModelAdapter* adapter_for(const GgufFile& meta, std::string& err);
/// Replaces the old architecture guard: empty when the file belongs to a registered model and validates.
std::string check_architecture(const GgufFile& meta);

}  // namespace basalt::model
