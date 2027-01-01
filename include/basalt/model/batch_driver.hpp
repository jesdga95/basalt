// include/basalt/model/batch_driver.hpp - decode_batch for any model (docs/architecture/batching.md). A model's session derives
// BatchSession and writes the hooks below: its rows' inputs to the card, the forward of a window of segments, each session's
// logits back and its draws. The driver does the rest: the checks, the segments, each session's head rows, the graph of each
// composition (its first window direct, then captured behind it; the most recently used kept), the order of the streams
// and one sync for the whole batch. A model whose host steers its forward between launches (experts placed by the host
// between per-layer graphs) runs its forward directly every window and keeps its own graphs (batch_captured false); a
// session that cannot batch (batch_ready false) has the batch's windows run in turn.
#pragma once

#include "basalt/core/graph.hpp"
#include "basalt/core/window_clock.hpp"
#include "basalt/log.hpp"
#include "basalt/model/adapter.hpp"
#include "basalt/model/batch_window.hpp"
#include "basalt/model/beside.hpp"

#include <cuda_runtime.h>

#include <algorithm>
#include <atomic>
#include <cstdint>
#include <optional>
#include <string>
#include <vector>

namespace basalt::model {

class BatchSession;

/// Set while a prompt chunk reads beside the batch windows (on another thread): a window of a composition with no graph yet
/// runs as launched and is not captured, since building a graph waits for the work already on the card.
inline std::atomic<bool>& batch_capture_held() {
    static std::atomic<bool> held{false};
    return held;
}

/// A batch window in flight: its segments, its sessions (the leader, whose scratch and stream it runs on, first), their
/// requests and each one's head rows (the last `head[i]` rows of segment i take the head: every row for row_tokens, the
/// last for next_token or logits, none otherwise).
struct BatchView {
    const BatchWindow& w;
    BatchSession* const* ss;
    const DecodeRequest* reqs;
    const int* head;
    int n;
    cudaStream_t stream;
};

/// What every session of one model shares for its batch windows: the graphs by composition. A model keeps one beside its
/// shared forward scratch; sessions that return the same one batch together.
struct BatchShared {
    /// The graphs kept: kGraphsPerSlot a slot, up to kGraphs (what a start charges for them is graph_cap(slots) x a graph's bytes).
    static constexpr size_t kGraphs = 128;
    static constexpr size_t kGraphsPerSlot = 16;
    static constexpr size_t kSeen = 256;
    static constexpr size_t graph_cap(int slots) { return std::min<size_t>(kGraphs, kGraphsPerSlot * (size_t) (slots > 1 ? slots : 1)); }
    /// The start's slot count: every model sets it where it makes its sessions (before the first window).
    void set_slots(int slots) { graphs.set_cap(graph_cap(slots)); }
    GraphLru<core::CapturedGraph> graphs{kGraphs};
    /// `seen` values: a composition's windows so far ran direct once; or its graph found no device memory.
    static constexpr uint8_t kSeenOnce = 1, kGraphless = 2;
    GraphLru<uint8_t> seen{kSeen};
    bool graph_short_noted = false;
};

class BatchSession : public ModelSession {
public:
    Result decode_batch(ModelSession* const* peers, const DecodeRequest* reqs, int n) final;

    bool split_pipeline_capable() const override { return batch_stage0_capable() && !batch_captured() && batch_ready(); }

    Result decode_batch_stage0(ModelSession* const* peers, const DecodeRequest* reqs, int n) final;

    Result decode_batch_stage1(ModelSession* const* peers, const DecodeRequest* reqs, int n) final;

protected:
    // ---- the hooks a model writes (docs/architecture/batching.md, "Adding batching to a model")

    /// The error messages' prefix: the model's name.
    virtual const char* batch_name() const = 0;
    /// The positions a session holds.
    virtual int64_t batch_context() const = 0;
    /// The model's shared batch state (the same object for every session of one model).
    virtual BatchShared& batch_shared() = 0;
    /// The stream this session's work runs on; a batch runs on its leader's.
    virtual cudaStream_t batch_stream() const = 0;
    /// Room for the request's positions in this session's caches, and whatever the session queues on its own stream before
    /// a window (the last window's commit); every session's runs before the driver waits on any (false: the batch is
    /// refused).
    virtual bool batch_reserve(const DecodeRequest& r, std::string& err) = 0;
    /// On the leader: every row's token and position to the card, outside the graph (v.w.tokens, v.w.positions). `key`
    /// takes whatever else the forward's launches depend on (a launch bound); the driver adds the composition.
    virtual bool batch_stage(const BatchView& v, GraphLru<core::CapturedGraph>::Key& key, std::string& err) = 0;
    /// On the leader: every row through the layers on the shared scratch, each segment's stateful kernels reading and
    /// writing v.ss[i]'s state, then the head over at least each segment's head rows, and whatever per-segment state the
    /// window leaves (a drafter's context). Launches only while batch_captured(): a composition's first window runs it
    /// twice, as launched and then captured. False with `err`: the window failed (the driver drains the stream and reports
    /// it).
    virtual bool batch_forward(const BatchView& v, std::string& err) = 0;
    /// True: batch_forward only launches and the driver captures a graph per composition. False: the host steers the
    /// forward (it reads results between launches), so the driver runs it directly every window and the model keeps its
    /// own graphs of the stretches between.
    virtual bool batch_captured() const { return true; }
    /// False when batch_forward's launches depend only on the total row count (segment boundaries read from device memory).
    virtual bool batch_key_per_seg() const { return true; }
    /// False when batch_forward's launches do not bake any session pointers (every session address read from device memory).
    virtual bool batch_key_sessions() const { return true; }
    /// False while this session holds state its batch path does not cover: the batch's windows run in turn.
    virtual bool batch_ready() const { return true; }
    /// On session i, queued on v.stream: segment i's head rows into its own logits (what row_logprobs, copy_logits and
    /// resample_row read next), its r.logits, and its host bookkeeping (history).
    virtual void batch_take(const BatchView& v, int i) = 0;
    /// On session i, queued on v.stream: its draws of its head rows with its own sampler; the host array of the picks it
    /// returns is read after the batch's sync (null with `err`: the draw failed).
    virtual const int32_t* batch_draw(const BatchView& v, int i, std::string& err) = 0;
    /// On the leader, a host check before the window's takes: true when batch_draw_all draws every session's pick of this
    /// window in one call. The default is false: each session draws on its own right after its take.
    virtual bool batch_draw_together(const BatchView&) { return false; }
    /// On the leader, after every session's batch_take, queued on v.stream: every session's draw in one call. Sets picks[i]
    /// to the host array of session i's picks (read after the batch's sync); false with `err` set: the draw failed.
    virtual bool batch_draw_all(const BatchView&, const int32_t**, std::string&) { return false; }
    /// On the leader, once on every exit after a successful batch_stage: `synced` holds the status of the batch's stream
    /// sync after every take and draw, and is empty on an earlier exit. False: the window was stopped and nothing of it
    /// is taken.
    virtual bool batch_end(std::optional<cudaError_t> synced) { return synced == cudaSuccess; }

    // ---- lab: LAB_PAIR: a stage called with one session runs its lone window's half
    virtual bool lone_stages() const { return false; }
    virtual Result lone_stage0(const DecodeRequest&) { return {Status::NotImplemented, "no halves of a lone window"}; }
    virtual Result lone_stage1(const DecodeRequest&) { return {Status::NotImplemented, "no halves of a lone window"}; }

    // ---- optional 2-card split-pipeline hooks (host-steered split models)
    virtual bool batch_stage0_capable() const { return false; }
    virtual cudaStream_t batch_stream_stage0() const { return batch_stream(); }
    virtual cudaStream_t batch_stream_stage1() const { return batch_stream(); }
    virtual bool batch_reserve_stage0(const DecodeRequest& r, std::string& err) { return batch_reserve(r, err); }
    virtual bool batch_reserve_stage1(const DecodeRequest&, std::string&) { return true; }
    virtual bool batch_forward_stage0(const BatchView&, std::string&) { return false; }
    virtual bool batch_forward_stage1(const BatchView&, std::string&) { return false; }

private:
    struct SplitStageState {
        bool active = false;
        BatchWindow w;
        std::vector<BatchSession*> ss;
        std::vector<int> head;
    } split_stage_;
};

}  // namespace basalt::model
