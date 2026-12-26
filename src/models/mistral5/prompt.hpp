// src/models/mistral5/prompt.hpp - the Mistral 5 prompt path (one for every session; one read at a time): a read of more rows than a window runs in chunks of
// up to kMaxChunk rows (fewer for a shorter read: the buffers are sized to it), each one forward of the session's blocks
// over chunk-wide buffers (the DeltaProduct states kept as the rows go). The MXFP8 products run on the FP8 block-scaled
// tensor cores (prefill/moe_mxfp8.hpp), the BF16 ones on cuBLAS with the rows rounded to BF16, the routed experts' MXFP4
// codes widened to E4M3 against MXFP8 rows on the same tensor cores (W4A8), grouped by expert and read in place: the
// card's from the tier, the others copied from the RAM tier into the staging's rings in turn. The squared ReLU of the MLPs
// and the routed experts runs in the up product's epilogue, which writes the down product's MXFP8 rows. The path's
// buffers and the staging are borrowed from the tier's copies while prompts are read (ExpertTier::lend) and given back
// when the conversation decodes again (end).
#pragma once

#include "models/mistral5/model.hpp"

#include <cuda_runtime.h>

#include <algorithm>
#include <cstdint>
#include <memory>
#include <span>
#include <string>
#include <vector>

#include "basalt/prefill/moe_mxfp8.hpp"
#include "basalt/kernels/cpu/pool.hpp"

#include <future>

namespace basalt::kernels {
struct RouterArgs;
}

namespace basalt::models::mistral5 {

class Session;
struct Work;

/// A prompt can borrow the tail of the expert arena. Only the allocations outside it need freeing.
struct PromptBuffers {
    std::vector<void*> owned;
    uint8_t* base = nullptr;
    size_t left = 0;
    void* take(size_t bytes, bool& ok);
};

/// The device buffers of a run of routed-expert products over up to max_pairs (row, slot) pairs.
struct ExpertBufs {
    void* sort_scr = nullptr;
    int32_t *bounds = nullptr, *tok = nullptr, *dst = nullptr, *blk = nullptr;   // [n_expert + 1], [max_pairs] x 2, [n_expert + 1]
    void* xq_h = nullptr;   // MXFP8 planes of H [max_pairs][n_ff_exp]
    /// The MXFP8 hidden planes shared with the dense MLP and the mixer's projection.
    static size_t hidden_bytes(const Geometry& g, int rows);
};

/// The routed experts of `rows` rows' choices ids [rows][n_used] (a negative id: a pair another card computes, left out)
/// over the layer's blobs (device tables [n_expert] of the up and down matrices' addresses): the pairs sorted by expert,
/// the up product (W4A8) on the rows of xq_lat (MXFP8 planes of lat_rows latent rows, gathered by token) with the
/// squared ReLU into H's MXFP8 planes in its epilogue, the down product's FP32 rows to out [pair = row * n_used + slot]
/// [n_latent] (or, with `rw`, weighted scatter-add directly into out [rows][n_latent]). The buffers hold max_pairs pairs
/// (rows * n_used at least) and size the products' grids. [e0, e1) limits the call to those experts (e1 < 0: all). The call
/// with e0 = 0 sorts the pairs; the calls for the later experts read that sort from the buffers, so they follow it with the
/// same ids, rows and buffers. With `rebase` the caller has sorted, max_pairs is what the hidden rows hold, and they are
/// counted from expert e0's first pair (the range's pairs must not be more).
void expert_products(const Geometry& g, const ExpertBufs& b, const unsigned long long* up_blobs,
                     const unsigned long long* dn_blobs, const void* xq_lat, int64_t lat_rows, const int32_t* ids, int rows,
                     int64_t max_pairs, float* out, cudaStream_t st, bool colmajor_down = false, bool down_sectors = false,
                     const float* rw = nullptr, int e0 = 0, int e1 = -1, bool rebase = false);

class PromptPath {
public:
    static constexpr int kMaxChunk = 16384;
    static constexpr int kHomeChunk = 8192;   // the chunk held beside the tier and elastic KV (as DeepSeek/ERNIE hold 8192)
    static constexpr int kMinChunk = 512;

    explicit PromptPath(Mistral5Model& m);
    ~PromptPath();
    bool init(std::string& err);
    /// The device bytes it keeps for good (the rest is borrowed while prompts are read).
    static uint64_t bytes(const Geometry&, int64_t) { return 0; }
    /// The device bytes of the prompt path's work buffers for a chunk of `rows` rows, beside its margin.
    static uint64_t buffer_bytes(const Geometry& g, int64_t context, int rows);
    /// The free device bytes held for at least kHomeChunk rows' buffers and margin (wider chunks use extra room).
    static uint64_t reserve_bytes(const Geometry& g, int64_t context);

    /// Before a pass of up to `rows` rows of a read with `left` rows to go (these included): the tier lends the room, the
    /// buffers (for up to kMaxChunk rows a chunk) and the staging open and the experts' tables are written. Nothing when
    /// already begun with buffers that wide, or, in slices, with a plan made for at least `left` rows, and no windows ran since.
    /// On a memory shortage, restore the tier and set windows for the rest of this read.
    bool begin(cudaStream_t st, int rows, int left, bool& windows, std::string& err);
    /// The rows a chunk of the open buffers takes.
    int chunk_rows() const { return rows_; }
    /// A pass: up to pass_cap() chunks of chunk_rows() rows, each with its own streams and rows (use), run block by
    /// block, so every chunk of the pass reads each layer's staged experts and those off the card are copied in once a
    /// pass rather than once a chunk. 1 when no expert is off the card or there is no room beside the buffers.
    int pass_cap() const { return (int) chunks_.size(); }
    /// The experts in slices: a pass of several chunks then runs each MoE block in two halves around experts_pass (every
    /// chunk's choices and latents first), so that one copy of a slice serves every chunk.
    bool sliced() const { return sliced_; }
    /// The routed experts of MoE layer `l` for a sliced pass's `rows` rows, its chunks end to end (only the last one short),
    /// from the latents and choices route() left for each.
    void experts_pass(int l, int rows, cudaStream_t st);
    /// The most chunks of a read handed to the path at once, so at most that many rows (times kMaxChunk) to begin().
    int pass_limit() const;
    /// A short last piece of a read, of at most kTailRides rows, rides in the read's last pass as one more chunk with a stream
    /// of its own, sized to it (a chunk of the pass limit would be a whole sweep of the staging for a few rows). `rows` is that
    /// piece (0: none); set before begin() so that it lends the room, and before the read's passes are planned.
    static constexpr int kTailRides = 4096;
    void ride(int rows) { ride_ = std::min(rows, kTailRides); }
    int tail_ride() const { return ride_; }
    /// The chunks a pass takes: pass_cap() of the full width and, when begin() had room for it, the short one.
    int pass_slots() const { return pass_cap() + (tail_streams_ ? 1 : 0); }
    /// The most rows the short last chunk of a pass holds (0: there is no stream for it).
    int tail_stream_rows() const { return tail_streams_ ? tail_rows_ : 0; }
    /// The work's streams and rows to chunk `s` of the pass.
    void use(int s);
    /// Keep each layer's staging after its experts run: every chunk of a pass but its last.
    void hold(bool h) { hold_ = h; }
    // Routed-only staging: a read of at most kRoutedOnlyRows rows copies in only the experts off the card its rows route to,
    // once each layer's routing is known, instead of every expert off the card ahead of it.
    static constexpr int kRoutedOnlyRows = 2048;
    /// The CPU's share of a routed-only read, after experts() and before the rows are combined, into `out` (row r * k + slot).
    void cpu_merge(float* out, cudaStream_t st);
    /// While one lives, a routed-only read's CPU share runs on at most kReadWorkers workers: more slow the copies out of the
    /// same RAM by more than they gain.
    class ReadWorkers {
    public:
        explicit ReadWorkers(PromptPath& p);
        ~ReadWorkers();
        ReadWorkers(const ReadWorkers&) = delete;
        ReadWorkers& operator=(const ReadWorkers&) = delete;

    private:
        static constexpr int kReadWorkers = 4;
        PromptPath* p_ = nullptr;
        int before_ = 0;
    };
    /// The room back to the tier (its copies refilled); before a window decodes.
    bool end(cudaStream_t st, std::string& err);
    /// Restore borrowed expert storage and publish the tables after a prompt, image or KV allocation.
    bool restore_tier(cudaStream_t st, std::string& err);
    bool began() const { return began_; }
    /// Decode windows ran while the path was open: they can move the tier's copies the open tables point at, so begin() opens anew.
    void windows_ran() { aged_ = began_; }
    /// The device bytes the open buffers and staging hold (0 when not begun): room the prompt already took.
    uint64_t held_bytes() const;
    Work& work() { return *w_; }

    /// The chunk's tokens (null: picture rows) and positions pos0.. to the work's io.
    void stage(const int32_t* tokens, int rows, int64_t pos0, cudaStream_t st);
    /// Prepare the staging buffers for a pass.
    void start(cudaStream_t st);
    /// y [rows][m.rows] = x [rows][m.K] . m^T on the FP8 tensor cores. Null x uses input_planes().
    void mx8(const Mx8& m, const float* x, int rows, float* y, cudaStream_t st);
    /// A GDP read leaves both products' inputs in xa, each rounded from the same normed value.
    void gdp_input(const GdpWeights& g, const uint16_t* xa, int rows, float* proj, float* ab, int64_t ld, cudaStream_t st);
    /// A preceding kernel can write the next product's MXFP8 activation planes directly.
    void* input_planes() { return out_act_; }
    /// y [rows][down.rows] = relu2(x . up^T) . down^T (the squared ReLU with the model's soft clamp): H goes from the up
    /// product's epilogue to MXFP8 planes, never to FP32 rows.
    void mlp(const Mx8& up, const Mx8& down, int rows, float* y, cudaStream_t st);
    /// y [rows][ld_y] = x [rows][K] . w^T (w BF16 [n_out][K], K at most the model width) on the BF16 tensor cores.
    void bf16(const uint16_t* w, int64_t n_out, int64_t K, const float* x, int rows, float* y, int64_t ld_y, cudaStream_t st);
    /// The router and the latent projection of the rows' normed inputs `x` [rows][n_embd]: x rounded to BF16 once for
    /// both products (lat [rows][n_latent] = x . lat_down^T); the router's scores from x's BF16 split hi + lo (two
    /// products, near-FP32), then its choice (ids, rw) as kernels::router_select makes it.
    void route(const float* x, int rows, const uint16_t* router, const float* bias, const basalt::kernels::RouterArgs& ra,
               const uint16_t* lat_down, float* rlog, int32_t* ids, float* rw, float* lat, cudaStream_t st);
    /// Round the latent rows `lat` [rows][n_latent] to MXFP8 input planes and run MoE layer `l` for choices `ids` [rows][k] into
    /// `out` [rows * k][n_latent] (row r * k + slot); then each unit's ring is free for the unit that reuses it.
    void experts(int l, const float* lat, const int32_t* ids, int rows, float* out, cudaStream_t st);
    /// Pack paired-head SDSA indexer key and query panels into dead w_->go scratch (zero extra VRAM).
    bool prepare_idx_panels(const SdsaCache& c, int64_t pos_end, const float* qf, int rows, int heads,
                            uint32_t*& k_panels, float*& q_panels, cudaStream_t st);

private:
    void mx8_planes(const Mx8& m, const void* planes, int rows, float* y, cudaStream_t st);
    void gemm_xb(const uint16_t* w, int64_t n_out, int64_t K, const uint16_t* x, int rows, float* y, int64_t ld_y,
                 bool accumulate, cudaStream_t st);
    void plan_rows(int rows, cudaStream_t st);
    prefill::mxfp8::Product one(const Mx8& m, const void* act, int rows) const;
    void issue(int u, int rows);   // units_[u]'s copies into its ring
    size_t staging_bytes() const { return (size_t) stage_rings_ * (size_t) stage_n_ * m_.stage_slot() + 4096; }
    void iq_experts(int l, const float* lat, const int32_t* ids, int rows, float* out, cudaStream_t st);
    bool selective_ = false;   // native text layers, without peer homes
    bool mxfp4_card_ = false;  // one card, MXFP4 experts in every prompt layer
    uint8_t* file_buf_ = nullptr;   // pinned [2][stage_n_] for the settled tier's SSD reader
    int64_t used_ = 0, transfers_ = 0, file_count_ = 0;
    cudaError_t alloc_all(int n);   // for passes of n sliced chunks (1: any other)
    void free_all();
    uint64_t work_bytes(int R) const;

    Mistral5Model& m_;
    std::unique_ptr<Work> w_;
    cudaStream_t copy_ = nullptr;
    cudaEvent_t copied_[2] = {}, done_[2] = {}, staged_ = nullptr;
    int32_t* io_h_ = nullptr;           // pinned [2][kMaxChunk]
    PromptBuffers bufs_;
    bool began_ = false;
    bool aged_ = false;                 // windows_ran()
    int rows_ = 0;                      // the open buffers' rows
    int fit_ = kMaxChunk;               // the widest buffers the card had room for in this read
    int cap_ = kMaxChunk;               // the widest a fresh read tries: less after a sliced chunk's buffers did not allocate
    // the buffers of the products
    int32_t *bounds1_ = nullptr, *blk1_ = nullptr;   // {0, rows} and its GEMM blocks, for plan_rows_ rows
    int plan_rows_ = 0;
    // Conversion scratch before the routed output, before the mixer update and beside the scan output.
    uint16_t *route_act_ = nullptr, *act_ = nullptr, *out_act_ = nullptr;
    void* blas_ = nullptr;                           // cublasHandle_t
    void* blas_ws_ = nullptr;
    ExpertBufs eb_;
    // the experts: [n_moe][n_expert] up and down matrix addresses; the staging of the experts off the card
    const void** up_ptrs_ = nullptr;
    const void** dn_ptrs_ = nullptr;
    uint8_t* staging_ = nullptr;
    int stage_n_ = 0;       // the experts a ring holds
    int stage_rings_ = 2;   // 2 overlaps a unit's copies with the products before it; 1: --prompt-tight-staging, short of memory
    // With --prompt-tight-staging and no room for two layers' staging, a layer is staged and multiplied in slices of at most
    // slice_ experts off the card, one ring a slice. A layer's experts are then never all on the card, so the chunks of a pass
    // cannot run them in turn: every chunk chooses its experts first, then each slice serves all their rows (experts_pass).
    static constexpr int kSlice = 64, kMinSlice = 16;
    int slice_ = kSlice;   // halved where that saves a pass over the read, or for want of room
    bool sliced_ = false;
    struct Unit {
        int l, k0, k1;   // its layer and its experts [k0, k1) of ram_[l]
        int e0, e1;      // the experts it multiplies (those on the card among them)
    };
    std::vector<Unit> units_;       // in layer order; a whole layer each unless sliced_
    std::vector<int> first_unit_;   // [n_moe + 1]
    struct Staged {
        int k;                    // its slot in its unit's ring
        const uint8_t* host;      // null: homed on a second card (gpu-mode peer), copied in through bounce_
        uint64_t bytes;
        const uint8_t* peer = nullptr;
        int card = -1, bk = -1;   // its second card (ExpertTier::peers) and slot in the bounce
        bool ready = false;       // already staged for the next use of this layer
        bool batch = false;       // `host` is page-locked memory: copied in with the layer's others in one batched call
    };
    // A second card's homes have no RAM place: each crosses to page-locked memory on that card's own link, then to the
    // staging on the main card's, as the RAM tier's do (no peer access between the cards; cudaMemcpyPeer through the
    // host runs one leg after the other, slower). Pinned at init for two layers of the most homes a card holds.
    struct Bounce {
        std::vector<cudaStream_t> st;   // [card] on that card
        std::vector<cudaEvent_t> out;   // [card * 2 + layer parity] its copies out landed
        uint8_t* host = nullptr;        // [2][n] slots
        int n = 0;
    } bounce_;
    bool open_bounce(std::string& err);
    uint8_t* bounce_slot(int b, int j) const { return bounce_.host + ((size_t) b * bounce_.n + j) * m_.stage_slot(); }
    std::vector<std::vector<Staged>> ram_;           // [moe layer] the experts copied in, by staging slot
    // the pass: each chunk's streams [rows_][kStreams][E] and rows [2][rows_] (chunk 0's are the work's own). In a sliced pass
    // of several also what lives from a block's first half to its second: chunk s's part of one run of memory each for the
    // latents [rows_][n_latent], choices and weights [rows_][n_used] and the experts' rows (else null: the work's own).
    struct Chunk {
        float* streams = nullptr;
        int32_t* io = nullptr;
        float *lat = nullptr, *rw = nullptr, *ex_rows = nullptr;
        int32_t* ids = nullptr;
    };
    static constexpr int kMaxPass = 64;
    static constexpr int kPassChunks = 3;   // the chunks of a pass at most: a stop waits for the pass in hand
    static constexpr int kSlicedChunks = 48;   // and of a sliced pass, whose chunks are narrow
    std::vector<Chunk> chunks_;
    ExpertBufs pass_eb_;                // a sliced pass's sorted pairs, and its latents' MXFP8 planes
    void* pass_xq_ = nullptr;
    float* pass_rows_ = nullptr;        // its experts' rows, chunk after chunk
    int64_t hidden_ = 0;                // the pairs its hidden rows hold at a time
    std::vector<int32_t> bounds_h_;     // its sort's bounds, read back
    uint64_t pass_bytes_ = 0;           // what it takes beside chunk 0's own buffers
    int planned_ = 0;                   // the rows the open sliced plan counted its passes over
    int limit_ = kSlicedChunks;         // fewer chunks after a sliced pass's buffers did not allocate
    bool open_pass(int n);              // the other buffers of a sliced pass of n chunks
    float* tail_streams_ = nullptr;     // the short last chunk's streams [tail_rows_][kStreams][E] and its rows [2][rows_]
    int32_t* tail_io_ = nullptr;
    int tail_rows_ = 0;
    int ride_ = 0;                      // the rows of the read's short last piece (ride())
    bool hold_ = false, first_pending_ = false;
    // the copies in one direction, queued by issue() as one batched call (flush_copies)
    std::vector<void*> batch_dst_;
    std::vector<const void*> batch_src_;
    std::vector<size_t> batch_len_;
    bool batch_ok_[3] = {true, true, true};          // [0 out to the bounce, 1 in to the staging, 2 card to card] the runtime took a batched copy
    std::vector<char> direct_;                       // [second card] its experts go card to card: each card reaches the other
    void flush_copies(cudaMemcpyKind kind, cudaStream_t st);
    // routed-only staging: an expert off the card that at most kCpuRows of the layer's pairs route to is computed by the CPU
    // pool from its RAM copy; the card leaves those pairs out (negative ids) and cpu_merge() lays their rows in.
    static constexpr int kCpuRows = basalt::kernels::cpu::MAXT;
    bool routed_only_ = false;                    // in this read
    bool no_routed_ = false;                      // its buffers did not allocate: such reads stage every expert
    void routed_experts(int l, const float* lat, const int32_t* ids, int rows, float* out, cudaStream_t st);
    bool routed_buffers();
    bool routed_read(int rows) const;
    void routed_end();
    void cpu_wait();
    std::vector<std::vector<int32_t>> off_k_;     // [moe layer][expert] its index in ram_, -1 when on the card
    int32_t *ids_h_ = nullptr, *ids_d_ = nullptr; // [kRoutedOnlyRows * n_used] pinned: the choices; device: the card's share
    float *lat_h_ = nullptr, *cpu_out_ = nullptr; // pinned [kRoutedOnlyRows][n_latent]; [n_expert * kCpuRows][n_latent] the CPU's rows
    uint8_t* acts_ = nullptr;                     // [kRoutedOnlyRows][kNativeActBytes] the rows' CPU activations
    std::vector<int32_t> cnt_, job_of_, cpu_dst_;
    std::vector<char> quant_;
    std::vector<basalt::kernels::cpu::ExpertJobMulti> jobs_;
    std::future<void> cpu_fut_;
    bool cpu_pending_ = false;
    int cpu_n_ = 0;
    uint64_t ro_reads_ = 0, ro_copies_ = 0, ro_layers_ = 0, ro_cpu_pairs_ = 0, ro_cpu_experts_ = 0;
};

}  // namespace basalt::models::mistral5
