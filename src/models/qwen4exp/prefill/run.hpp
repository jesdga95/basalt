#pragma once

#include "state.hpp"
#include "layout.hpp"
#include "stream_copy.hpp"
#include "basalt/models/qwen4exp/prefill/prefill.hpp"
#include "basalt/models/qwen4exp/decode/mtp.hpp"
#include "basalt/core/progress.hpp"
#include "basalt/core/on_device.hpp"
#include "basalt/models/qwen4exp/decode/layout.hpp"
#include "basalt/models/qwen4exp/kernels/ngram.hpp"
#include "basalt/kernels/cpu/expert_layout.hpp"
#include "basalt/models/qwen4exp/geometry.hpp"
#include "basalt/models/qwen4exp/kernels/qsa.hpp"
#include "basalt/models/qwen4exp/decode/layer.hpp"
#include "basalt/models/qwen4exp/loop_hooks.hpp"
#include "basalt/core/peer_experts.hpp"
#include "basalt/models/qwen4exp/adapters.hpp"
#include <algorithm>
#include <atomic>
#include <initializer_list>
#include <string>
#include <thread>
#include <vector>
#include <future>

namespace basalt::prefill {
using namespace detail;

/// The two-pass QSA scorer's device counters (--exp qsa_two_pass_check=1), logged and zeroed at a prompt's end.
void log_two_pass_counts(cudaStream_t cs);

struct Prefill::Run {
    struct Chunk;
    Run(Prefill& owner, const int64_t* tokens, int64_t n, int64_t pos0, std::string& err)
        : owner(owner), tokens(tokens), n(n), pos0(pos0), err(err) {}
    bool execute();
    bool execute_grouped(bool& handled);
    bool finish();
    const uint8_t* remote_blob(int64_t l, int32_t e);
    int64_t chunk_len(int64_t at) { return std::min(at == 0 && head > 0 ? head : m.T, n - at); }
    bool ple_gather(int64_t c0, int buf, std::string& e);

    Prefill& owner;
    const int64_t* tokens;
    int64_t n, pos0;
    std::string& err;
    Impl& m = *owner.impl_;
    const core::OnDevice on_device{m.device};
    const core::ModelGeometry& g = *m.g;
    core::SessionState& ss = *m.ss;
    const Clock::time_point t_start = Clock::now();
    const int64_t LB = owner.stage_lb_, LE = owner.stage_le_;
    // the card the ring's other-card copies come from (--peer-exclusive's peer, or set_ring_remote's card)
    const int remote_device = m.ring_peer ? m.ring_peer->device() : m.remote_dev;
    basalt::kernels::QsaShapes s = basalt::kernels::qsa_real_shapes();
    const uint64_t gdn_floats = (uint64_t) g.ssm_state_size * g.ssm_v_heads * g.ssm_state_size +
                                (uint64_t) g.ssm_conv_channels * (g.ssm_d_conv - 1);
    int32_t prev[2] = {ss.ple_prev[0], ss.ple_prev[1]};
    // the first stage embeds the tokens; a later one reads the previous stage's rows (handed on, or in its own buffers)
    const bool rows_in_place = owner.rows_in_place_;
    const bool first_stage = owner.hand_in_ == nullptr && !rows_in_place;
    const bool single_chunk = first_stage ? n <= m.T : owner.single_chunk_;
    // the first chunk may be shorter (head_chunk_); the rest are m.T long
    const int64_t head = first_stage && n > m.T ? std::min(owner.head_chunk_, m.T) : 0;
    const cudaStream_t cs = (cudaStream_t) m.cs;
    const bool ple_on = ss.ple.ready() && LB <= 1 && 1 < LE;
    // the PLE block batched over the chunk: a BF16 or GGUF-native key (else token by token)
    const bool ple_batch = ple_on &&
                           (ss.ple.w.key_bf16 != nullptr || ss.ple.w.key_native_data != nullptr) &&
                           m.region_bytes / ((uint64_t) (3 * basalt::kernels::ple_hc_dim() + N + 4) * 4 + (uint64_t) N * 2 + 4096) >= 64;
    const int32_t prev0[2] = {prev[0], prev[1]};
    std::string ple_next_err;
    std::future<bool> ple_next;             // declared after everything it reads: an early return waits for it
    int ple_buf = 0;
};

struct Prefill::Run::Chunk {
    struct Experts;
    Chunk(Run& run, int64_t c0, int64_t lb, int64_t le)
        : run(run), c0(c0), T(run.chunk_len(c0)), p0(run.pos0 + c0), c_lb(lb), c_le(le) {}
    Chunk(Run& run, int64_t c0) : Chunk(run, c0, run.LB, run.LE) {}
    bool execute();
    bool inputs();
    /// `side`: the upload goes on the copy stream, after this stream's work so far (the last chunk's reads of the buffer), and
    /// the compute stream waits for it at the layer that first reads the rows (ple_wait): layer 0 runs beside it.
    bool ple_land(bool side = false);
    bool ple_layer(int64_t l);
    bool ple_rows();
    bool start_stream();
    bool publish_route(int64_t layer);
    bool layer(size_t step);
    bool loop_in();
    bool loop_keep(float* dst);   // R's FP32 rows into `dst` (the anchor or M)
    bool lora(int target, const float* x, int64_t ldx, float* y, int64_t ldy);   // false (err set) when it fails
    bool no_lora(int target);   // false (err set) when this step has a LoRA on the target
    const core::WeightRef* sliced_out = nullptr;
    bool defer_output(const core::WeightRef* wo);
    /// where a half's output product writes: under TP this rank's FP32 partial (tp_bo32), else the BF16 rows of bo
    void* out_rows() const { return m.tp_sync != nullptr ? (void*) m.tp_bo32 : (void*) m.bo; }
    i8::Epilogue out_epi() const { return m.tp_sync != nullptr ? i8::Epilogue::Store : i8::Epilogue::StoreBF16; }
    bool use_sparse_history(const core::QsaState& st, int64_t gdn_ahead, int stage_mode) const;
    bool stage_history(int64_t l);
    bool needs_final_rows() const { return owner.next_ != nullptr || (owner.on_chunk && owner.on_chunk_needs_rows); }
    bool skip_last_layer_tail(int64_t l) const;
    bool gdn(const core::LayerView& v);
    bool qsa(const core::LayerView& v, bool kv_only = false);
    bool moe(int64_t l, const core::LayerView& v);
    bool shared_expert(const core::LayerView& v, const core::WeightRef* wgi, const core::WeightRef* wsg,
                       const core::WeightRef* wsu, const core::WeightRef* wsd, bool gate_done);
    /// The run's adapter at layer l: `x` [T][in] (FP16) through its factors at each place onto the place's rows, BF16 or FP32.
    /// Nothing without an adapter or factors there.
    struct AdStep { basalt::models::qwen4exp::Proj at; void* y; int64_t ld; };
    void adapt(int64_t l, std::initializer_list<AdStep> places, const uint16_t* x, bool y_f32 = false);
    bool adapted(int64_t l, basalt::models::qwen4exp::Proj at) const;
    void adapt_streams(int64_t l);                   // the residual streams after layer l, in FP32
    void adapt_embedding(int64_t t, int64_t rows);   // the token rows emb [t, t + rows) of tok_dev, before they are broadcast
    /// What the adapter adds to the outputs of `n` experts whose rows [bounds[i], bounds[i + 1]) (device; null: one expert's, from row 0) the down product
    /// took from h, whose first row is h_start, and wrote to `down`; `rows`: about how many in all. down_scale[i]: a scale folded
    /// into h (device), null: none.
    void adapt_experts(int64_t l, const int32_t* experts, int n, int64_t rows, const int32_t* bounds, const void* h, basalt::adapter::Num h_num,
                       int64_t h_start, void* down, basalt::adapter::Num down_num, const float* const* down_scale = nullptr);
    int finish();
    bool finish_grouped_async();
    bool finish_grouped_step(uint16_t* rb_dst);
    const uint8_t* remote_blob(int64_t l, int32_t e) { return run.remote_blob(l, e); }
    bool copy_ahead(int64_t L);
    bool stage(int sl, const StreamEntry& en, size_t bytes, bool skip, std::string& error);
    bool wait_copy(int sl, cudaStream_t stream);
    bool wait_copy(int sl) { return wait_copy(sl, m.cs); }
    bool record_used(int sl, cudaStream_t stream);
    // the consumer's side: entry k's copy is on the copy stream (the thread issued it), then k is given back
    bool wait_issued(size_t k) { return copies.wait(k, err); }
    void give_back(size_t upto) {
        // flush the compute stream so release events reach the copy engine before the issuer reuses those slots
        (void) cudaStreamQuery(m.cs);
        a_consumed.store(upto, std::memory_order_release);
    }
    Run& run;
    decltype(Run::m)& m = run.m;
    decltype(Run::g)& g = run.g;
    decltype(Run::ss)& ss = run.ss;
    decltype(Run::t_start)& t_start = run.t_start;
    decltype(Run::LB)& LB = run.LB;
    decltype(Run::LE)& LE = run.LE;
    decltype(Run::remote_device)& remote_device = run.remote_device;
    decltype(Run::s)& s = run.s;
    decltype(Run::gdn_floats)& gdn_floats = run.gdn_floats;
    decltype(Run::prev)& prev = run.prev;
    decltype(Run::rows_in_place)& rows_in_place = run.rows_in_place;
    decltype(Run::first_stage)& first_stage = run.first_stage;
    decltype(Run::single_chunk)& single_chunk = run.single_chunk;
    decltype(Run::head)& head = run.head;
    decltype(Run::cs)& cs = run.cs;
    decltype(Run::ple_on)& ple_on = run.ple_on;
    decltype(Run::ple_batch)& ple_batch = run.ple_batch;
    decltype(Run::prev0)& prev0 = run.prev0;
    decltype(Run::ple_next_err)& ple_next_err = run.ple_next_err;
    decltype(Run::ple_next)& ple_next = run.ple_next;
    decltype(Run::ple_buf)& ple_buf = run.ple_buf;
    decltype(Run::tokens)& tokens = run.tokens;
    decltype(Run::n)& n = run.n;
    decltype(Run::pos0)& pos0 = run.pos0;
    decltype(Run::err)& err = run.err;
    decltype(Run::owner)& owner = run.owner;
    /// The run's adapter has factors for routed experts: this card computes all of the chunk's, on the paths that keep the
    /// down product's input.
    const bool expert_steps = owner.adapted_experts();
    int64_t c0;
    const int64_t T, p0;
    const int64_t c_lb, c_le;
    bool grouped = false;
    bool grouped_first = false;
    bool grouped_last = false;
    bool grouped_stage_live = false;
    bool grouped_rb_preloaded = false;
    uint16_t* grouped_rb_host = nullptr;
    const basalt::kernels::KvHostPools* grouped_stages = nullptr;
    int64_t grouped_qsa_base = 0;
    int64_t grouped_qsa_count = 0;
    bool ple_pending = ple_on;
    cudaEvent_t ple_wait = nullptr;          // the side upload's event the compute stream still has to wait for
    std::vector<core::LoopStep> steps;   // the chunk's layer visits (loop_hooks.hpp): each layer once without the looped adapter
    size_t step_i = 0;
    const core::LoopStep* cur = nullptr;
    enum class HistoryStage : uint8_t { Undecided, InlineFull, AsyncFull, Sparse };
    int64_t qsa_index = 0, gdn_index = 0;
    HistoryStage history_stage = HistoryStage::Undecided;
    // this chunk's stream - every non-resident expert of every layer, layer by layer in id order (entry
    // k lands in ring slot k % ring); a copy is issued once the entry `ring` before it is consumed (its slot's
    // `used` event recorded), so the copy stream never waits on an event that is not queued yet
    const basalt::kernels::cpu::ExpertLayout& lay0 = basalt::kernels::cpu::expert_layout();
    const bool stream_all = (m.tp_sync != nullptr || m.ring > STAGE) && T >= stream_all_min() && m.src != nullptr;
    // the peer takes a balanced share of a routed-only chunk up to its buffers' size (never under stream_all, TP, or adapted experts)
    PeerPrefill* const ppc = !stream_all && m.tp_sync == nullptr && m.pp && m.peer_share && !expert_steps && T <= m.pp->T_max ? m.pp.get() : nullptr;
    std::vector<StreamEntry> seq;
    std::vector<size_t> seq_start;
    size_t consumed = 0;
    struct StagerDone {
        Stager* st;
        ~StagerDone() { if (st) st->finish(); }
    } chunk_stager_done{nullptr};
    // the stream is issued by its own host thread, so the thread launching the layers' kernels never waits
    // behind a host copy of an unpinned blob (that wait would leave the GPU idle).  The same copies in the same order into the same slots, and a slot is refilled only once
    // the compute stream has recorded that it is done with it: the same results.
    CopyProgress copies;
    std::atomic<size_t> a_consumed{0};
    std::atomic<bool> a_stop{false};
    double iss_ms = 0;
    int64_t iss_streamed = 0, iss_dma = 0;
    struct RouteSnapshot {
        uint32_t* counts = nullptr;   // pinned host copy, one immutable row per layer
        cudaStream_t stream = nullptr;
        std::vector<cudaEvent_t> ready;
        std::atomic<int64_t> recorded{-1};
        ~RouteSnapshot() {
            if (recorded.load() >= 0) cudaStreamSynchronize(stream);
            for (cudaEvent_t event : ready) if (event) cudaEventDestroy(event);
            if (counts) cudaFreeHost(counts);
        }
    } route_snapshot;
    std::thread issuer;
    struct IssuerJoin {
        std::atomic<bool>* stop;
        std::thread* t;
        ~IssuerJoin() { if (t->joinable()) { stop->store(true); t->join(); } }
    } issuer_join{&a_stop, &issuer};
    const bool threaded_issue = stream_all && m.tp_sync == nullptr;
    bool peer_async = false;
    // the next layer's routing guess assumes layers run once
    const int ahead_n = !core::loop_runs(ss.loop, LB, LE) && !stream_all && m.tp_sync == nullptr && m.host_res != nullptr && m.cache != nullptr && m.src != nullptr &&
                                m.guess_cap >= T * K
                            ? (m.ring - STAGE) / 2 : 0;
    int64_t guess_for = -1;   // the layer whose routing this layer's half guessed
    bool normed = false;   // the previous half's write already normed R for this half (grs, xn16)
    bool mixed_ready = false;   // TP=2: the sliced all-reduce also ran this half's hc down product and up-mix
};

}  // namespace basalt::prefill
