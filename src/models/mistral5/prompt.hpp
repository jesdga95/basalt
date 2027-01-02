// src/models/mistral5/prompt.hpp - the Mistral 5 prompt path (one for every session; one read at a time): a read of more rows than a window runs in chunks of
// up to kMaxChunk rows (fewer for a shorter read: the buffers are sized to it), each one forward of the session's blocks
// over chunk-wide buffers (the DeltaProduct states kept as the rows go). The MXFP8 products run on the FP8 block-scaled
// tensor cores (prefill/moe_mxfp8.hpp), the BF16 ones on cuBLAS with the rows rounded to BF16, the routed experts' MXFP4
// codes widened to E4M3 against MXFP8 rows on the same tensor cores (W4A8), grouped by expert and read in place: the
// card's from the tier, the others copied from the RAM tier, or read ahead from the pack file, into one or two staging
// buffers. The squared ReLU of the MLPs and the routed experts runs in the up product's epilogue, which writes the down
// product's MXFP8 rows. The path's buffers and the staging are borrowed from the tier's copies while prompts are read
// (ExpertTier::lend) and given back when the conversation decodes again (end).
#pragma once

#include "models/mistral5/model.hpp"

#include <cuda_runtime.h>

#include <algorithm>
#include <cstdint>
#include <future>
#include <memory>
#include <string>
#include <utility>
#include <vector>

#include "basalt/kernels/cpu/pool.hpp"
#include "basalt/platform/clock.hpp"
#include "basalt/prefill/moe_mxfp8.hpp"
#include "models/mistral5/prompt_file_ring.hpp"
#include "models/mistral5/routed_split.hpp"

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
/// (rows * n_used at least) and size the products' grids.
void expert_products(const Geometry& g, const ExpertBufs& b, const unsigned long long* up_blobs,
                     const unsigned long long* dn_blobs, const void* xq_lat, int64_t lat_rows, const int32_t* ids, int rows,
                     int64_t max_pairs, float* out, cudaStream_t st, bool colmajor_down = false, bool down_sectors = false,
                     const float* rw = nullptr);

class PromptPath {
public:
    static constexpr int kMaxChunk = 16384;
    static_assert(kMaxChunk == kRoutedRows, "a routed read's host room is sized for a whole chunk");
    static constexpr int kHomeChunk = 8192;   // the chunk held beside the tier and elastic KV (as DeepSeek/ERNIE hold 8192)
    static constexpr int kMinChunk = 512;
    static constexpr uint64_t kStageRoom = 32ull << 20;   // beside the staging's own bytes: its zeroed page and the allocation's granule
    static constexpr uint64_t kMargin = 256ull << 20;     // beside the path's own bytes: the products' launch scratch
    static constexpr uint64_t kLoanMargin = 64ull << 20;  // the same within a loan that stays mapped: the optional scan strip, no launch's

    explicit PromptPath(Mistral5Model& m);
    ~PromptPath();
    bool init(std::string& err);
    /// The device bytes the placement holds for it (the rest is borrowed while prompts are read; the routed reads'
    /// choices keep a few hundred KiB).
    static uint64_t bytes(const Geometry&, int64_t) { return 0; }
    /// The device bytes of the prompt path's work buffers for a chunk of `rows` rows, beside its margin.
    static uint64_t buffer_bytes(const Geometry& g, int64_t context, int rows);
    /// The free device bytes held for at least kHomeChunk rows' buffers and margin (wider chunks use extra room).
    static uint64_t reserve_bytes(const Geometry& g, int64_t context);

    /// Before a read of `rows` more rows: the tier lends the room, the buffers (for up to kMaxChunk of them) and the
    /// staging open and the experts' tables are written. Already begun with buffers that wide, it only picks between a routed read
    /// and a pass; after decode windows (windows_ran()) it opens again. A group of pictures asks for pass_chunks streams of that width.
    /// When full context does not fit in the host-KV stage loan, kv_end sizes a prompt-end fallback loan.
    /// On a memory shortage, restore the tier and set windows for the rest of this read.
    bool begin(cudaStream_t st, int rows, bool& windows, std::string& err, int pass_chunks = 0, int64_t kv_end = 0);
    /// The rows a chunk of the open buffers takes.
    int chunk_rows() const { return rows_; }
    /// A pass: up to pass_cap() chunks of chunk_rows() rows, each with its own streams and rows (use), run block by
    /// block, so every chunk of the pass reads each layer's staged experts and those off the card are copied in once a
    /// pass rather than once a chunk. 1 when no expert is off the card or there is no room beside the buffers.
    int pass_cap() const { return (int) pass_streams_.size(); }
    /// The most chunks of a read handed to the path at once, so at most that many rows (times kMaxChunk) to begin().
    int pass_limit() const { return kPassChunks; }
    /// A short last piece of a read, of at most kTailRides rows, rides in the read's last pass as one more chunk with a stream
    /// of its own, sized to it (a chunk of the pass limit would be a whole sweep of the staging for a few rows). `rows` is that
    /// piece (0: none); set before begin() so that it lends the room, and before the read's passes are planned.
    static constexpr int kTailRides = 4096;
    void ride(int rows) { ride_ = std::min(rows, kTailRides); }
    int tail_ride() const { return ride_; }
    /// The rows a read still brings, this call's and later ones': begin() opens buffers and a pass for those too, so that a first
    /// call of few chunks does not leave the read with a pass of as few. 0: only the rows begin() is given.
    void expect(int rows) { expect_ = rows; }
    /// The rows worth handing over in one call: a pass of full chunks, as many as the last read found room for. One chunk when every
    /// expert is on the card.
    int pass_rows() const;
    /// Decode windows ran while the path was open: they can move the tier's copies the open tables point at, so begin() opens anew.
    void windows_ran() { aged_ = began_; }
    /// The chunks a pass takes: pass_cap() of the full width and, when begin() had room for it, the short one.
    int pass_slots() const { return pass_cap() + (tail_streams_ ? 1 : 0); }
    /// The most rows the short last chunk of a pass holds (0: there is no stream for it).
    int tail_stream_rows() const { return tail_streams_ ? tail_rows_ : 0; }
    /// The work's streams and rows to chunk `s` of the pass.
    void use(int s);
    /// Keep each layer's staging after its experts run: every chunk of a pass but its last.
    void hold(bool h) { hold_ = h; }
    /// The room back to the tier (its copies refilled); before a window decodes.
    bool end(cudaStream_t st, std::string& err, bool defer_peer = false);
    /// Restore borrowed expert storage and publish the tables after a prompt, image or KV allocation.
    /// A nested loan restores only the arena mapped when that specific operation began.
    bool restore_tier(cudaStream_t st, std::string& err, int64_t boundary = -1, bool defer_peer = false);
    bool began() const { return began_; }
    /// True when the prompt chunk owns separate expert output and hidden-plane buffers beside the mixer's projection. A routed read
    /// has its choices and activations back on the host before its experts run, so none of them run beside the mixer.
    bool own_scan_bufs() const { return own_scan_bufs_ && inp_alias_ && !routed_; }
    /// The device bytes the open buffers and staging hold (0 when not begun): room the prompt already took.
    uint64_t held_bytes() const;
    /// Device-byte shortfall for opening prompt buffers and contiguous staging for `tokens` rows against
    /// `free_bytes` of available VRAM, after reserving `kv_grow_bytes` of new KV backing; 0 when the prompt fits.
    uint64_t room_shortfall(int64_t tokens, uint64_t free_bytes, uint64_t kv_grow_bytes = 0) const;
    Work& work() { return *w_; }

    /// The chunk's tokens (null: picture rows) and positions pos0.. to the work's io.
    void stage(const int32_t* tokens, int rows, int64_t pos0, cudaStream_t st);
    /// Prepare the staging buffers for a pass.
    void start(cudaStream_t st);
    /// y [rows][m.rows] = x [rows][m.K] . m^T on the FP8 tensor cores. Null x uses input_planes(); `planes`: where x is
    /// rounded to, in place of the path's own choice.
    void mx8(const Mx8& m, const float* x, int rows, float* y, cudaStream_t st, void* planes = nullptr);
    /// A GDP read leaves both products' inputs in xa, each rounded from the same normed value.
    void gdp_input(const GdpWeights& g, const uint16_t* xa, int rows, float* proj, float* ab, int64_t ld, cudaStream_t st);
    /// A preceding kernel can write the next product's MXFP8 activation planes directly.
    void* input_planes() { return out_act_; }
    void* hidden_planes() { return eb_.xq_h; }   ///< an MLP's or the experts' hidden rows; free before the up product
    /// y [rows][down.rows] = relu2(x . up^T) . down^T (the squared ReLU with the model's soft clamp): H goes from the up
    /// product's epilogue to MXFP8 planes, never to FP32 rows.
    void mlp(const Mx8& up, const Mx8& down, int rows, float* y, cudaStream_t st);
    /// y [rows][ld_y] = x [rows][K] . w^T (w BF16 [n_out][K], K at most the model width) on the BF16 tensor cores.
    void bf16(const uint16_t* w, int64_t n_out, int64_t K, const float* x, int rows, float* y, int64_t ld_y, cudaStream_t st);
    /// The router and the latent projection of the rows' normed inputs split into BF16 hi + lo planes (`x_hi`, `x_lo`
    /// [rows][n_embd], emitted directly by stream_step): lat [rows][n_latent] = x_hi . lat_down^T; the router's scores
    /// from x_hi + x_lo (two products, near-FP32), then its choice (ids, rw) as kernels::router_select makes it.
    void route(const uint16_t* x_hi, const uint16_t* x_lo, int rows, const uint16_t* router, const float* bias,
               const basalt::kernels::RouterArgs& ra, const uint16_t* lat_down, float* rlog, int32_t* ids, float* rw,
               float* lat, cudaStream_t st);
    /// Quantize the routed experts' latent rows `lat` [rows][n_latent] into route_act_ before the mixer reuses w.proj.
    void quantize_latent(const float* lat, int rows, cudaStream_t st);
    /// Round the latent rows `lat` [rows][n_latent] to MXFP8 input planes (skipped when `lat_ready` is true) and run MoE
    /// layer `l` for choices `ids` [rows][k] into `out` [rows * k][n_latent] (row r * k + slot); then the layer's staging
    /// is free for the next layer using that bank.
    void experts(int l, const float* lat, const int32_t* ids, int rows, float* out, cudaStream_t st, bool lat_ready = false);
    /// Whether a layer's experts take longer to arrive than its mixer runs, which reads the same input: a routed read's do. The mixer then goes
    /// first: experts() without an `out` only sends for them, and their products run in cpu_merge(). Their latent rows have to outlast the
    /// mixer (inp_alias_: in a buffer it does not use), and copies from memory that is not page-locked would hold the host.
    bool mixer_first(int l) const { return routed_ && staging_ && link_free(l) && inp_alias_; }
    /// The CPU's rows of a routed read into `out` (after experts(), before the rows are combined). Nothing otherwise.
    void cpu_merge(float* out, cudaStream_t st);
    // A routed read: at most a chunk of rows, every expert off the card in RAM, no second card. Copying in all of them costs the
    // same for any read, and most take a few rows of a short one. So each layer's choices come back to the host first: the
    // experts with the most rows are copied in, the CPU pool computes the others from their RAM copies as it does a window's,
    // split so that the link and the pool end together. The staging holds what one layer copies in and the tier keeps its
    // copies. A read goes this way when the measured link, pool and card say it takes less than copying all of them in
    // (routed_split.hpp), so a fast link keeps it to short reads or to none.
    /// Whether a read of `rows` rows pays as a routed one.
    bool routed_pays(int rows);
    /// Before a read: its pieces are judged by what is measured and off the card now.
    void judge_routed() { judged_rows_ = -1; }
    /// The start's last step, after every buffer it cannot do without: the routed reads' host room. It stays, as the experts in RAM do,
    /// until the model is unloaded. Where the system refuses it every read is a pass. False when the card no longer answers after it.
    bool start_routed(std::string& err);
    bool routed() const { return routed_; }
    /// A card that cannot hold two whole layers of experts beside a chunk's buffers stages each layer in groups of `group_`
    /// experts (by expert number): a group's pairs run while the next group is copied in, each writing its own rows of the
    /// output, so the sums are those of a whole layer. Every pass is one chunk then. 0: whole layers.
    /// A pass copies nearly all experts in for its one chunk, so a read of at most kGroupFrom rows goes the way it does without groups.
    int group() const { return group_; }
    static constexpr int kStageGroup = 64;
    static constexpr int kGroupFrom = 1024;
    /// Pack paired-head SDSA indexer key and query panels into dead w_->go scratch (zero extra VRAM).
    bool prepare_idx_panels(const SdsaCache& c, int64_t pos_end, const float* qf, int rows, int heads,
                            uint32_t*& k_panels, float*& q_panels, cudaStream_t st);
    void set_kv_pass(int64_t end_pos) {
        kv_pass_end_ = end_pos;
        kv_pass_layer_ = -1;
        kv_pass_staged_ = 0;
    }
    void set_kv_chunk(int64_t end_pos) { kv_chunk_end_ = end_pos; }
    int64_t kv_pass_end() const { return kv_pass_end_; }
    int64_t kv_chunk_end() const { return kv_chunk_end_; }

    /// Begin staging `[0, chunk_rows)` of a contiguous host-VMM KV layer asynchronously on `kv_copy_` after `st`
    /// finishes writing new rows; across chunks of one layer's pass, extends `[kv_pass_staged_, chunk_rows)` into a
    /// `pass_rows`-sized buffer. Returns null if VRAM cannot spare `pass_rows` above `free_floor()`.
    uint8_t* stage_kv_begin(int layer, const uint8_t* src, int64_t chunk_rows, int64_t pass_rows, size_t row_bytes,
                            cudaStream_t st);
    /// Wait on `st` for any copy launched by the matching `stage_kv_begin()` call before reading staged KV.
    void stage_kv_wait(cudaStream_t st);
    /// Scratch buffer for the chunk-16 tensor-core GDP prompt scan, or null when unavailable.
    void* gdp_tc_scratch() const { return gdp_tc_scr_; }
    size_t gdp_tc_bytes() const { return gdp_tc_bytes_; }
    void note_gdp_tc(bool used) { ++(used ? gdp_tc_calls_ : gdp_tc_fallbacks_); }

private:
    static constexpr uint64_t kBlasWorkspace = 32ull << 20;
    bool alloc_gdp_tc_buf(bool protect, uint64_t loan_pool, uint64_t margin, uint64_t& untouched, std::string& err);
    void log_gdp_tc_summary();
    void mx8_planes(const Mx8& m, const void* planes, int rows, float* y, cudaStream_t st);
    void gemm_xb(const uint16_t* w, int64_t n_out, int64_t K, const uint16_t* x, int rows, float* y, int64_t ld_y,
                 bool accumulate, cudaStream_t st);
    void plan_rows(int rows, cudaStream_t st);
    prefill::mxfp8::Product one(const Mx8& m, const void* act, int rows) const;
    bool issue(int l, int rows, cudaStream_t st, std::string& err);
    size_t staging_bytes() const { return banks_ * (size_t) stage_n_ * m_.stage_slot() + 4096; }
    cudaError_t alloc_all();
    bool alloc_scan_fork(bool protect, uint64_t loan_pool, uint64_t margin, uint64_t& untouched, std::string& err);
    void free_all();
    uint64_t work_bytes(int R) const;
    /// A chunk's own bytes a row in a pass beside chunk 0: its streams and its rows.
    static uint64_t pass_row_bytes(const Geometry& g) { return (uint64_t) kStreams * g.n_embd * 4 + 2 * 4; }
    uint64_t layout_savings(int rows) const;

    Mistral5Model& m_;
    std::unique_ptr<Work> w_;
    cudaStream_t copy_ = nullptr;
    cudaEvent_t copied_[2] = {}, done_[2] = {}, staged_ = nullptr;
    int32_t* io_h_ = nullptr;           // pinned [2][kMaxChunk]
    PromptBuffers bufs_;
    int banks_ = 2;
    int group_ = 0;                     // group(): experts a staging half holds, 0 for whole layers
    bool group_met_ = false;            // a read of this start was staged in groups
    int group_rows_ = kMaxChunk;        // the widest chunk whose buffers opened beside the groups
    // Copies from RAM the driver did not page-lock do not fill the link. In groups they go through two page-locked
    // halves the host's threads fill, one while the other is on the link. Opened once; null: copied from where they are.
    uint8_t* locked_h_ = nullptr;
    bool locked_asked_ = false;
    static constexpr int kShareChunk = 4096;   // choose_group(): the chunks of a pass that holds more rows than one in groups
    bool choose_group(int rows, int pass_chunks, int most, uint64_t& room, std::string& err);
    void open_locked();
    bool through_locked(int q, std::string& err);
    int32_t* group_ids_ = nullptr;      // [rows * n_used] the choices of the group in hand
    int groups() const { return group_ > 0 ? (m_.geo().n_expert + group_ - 1) / group_ : 1; }
    int64_t boundary_ = -1;   // mapped expert arena before a prompt inside an external loan
    bool began_ = false;
    int rows_ = 0;                      // the open buffers' rows
    int fit_ = kMaxChunk;               // the widest buffers the card had room for in this read
    // the buffers of the products
    int32_t *bounds1_ = nullptr, *blk1_ = nullptr;   // {0, rows} and its GEMM blocks, for plan_rows_ rows
    int plan_rows_ = 0;
    // Conversion scratch before the routed output, before the mixer update and beside the scan output.
    uint16_t *route_act_ = nullptr, *act_ = nullptr, *out_act_ = nullptr;
    void* blas_ = nullptr;                           // cublasHandle_t
    void* blas_ws_ = nullptr;
    ExpertBufs eb_;
    // the experts: [n_moe][n_expert] up and down matrix addresses; the staging of two layers' experts off the card
    const void** up_ptrs_ = nullptr;
    const void** dn_ptrs_ = nullptr;
    uint8_t* staging_ = nullptr;
    int stage_n_ = 0;
    cudaStream_t kv_copy_ = nullptr;
    cudaEvent_t kv_src_ready_ = nullptr, kv_copied_ = nullptr;
    uint8_t* kv_stage_ = nullptr;
    size_t kv_stage_cap_ = 0;
    bool kv_stage_loan_ = false;   // the tier owns this slice until end() gives back the loan
    int64_t kv_pass_end_ = 0, kv_chunk_end_ = 0, kv_pass_staged_ = 0;
    int kv_pass_layer_ = -1;
    bool kv_copy_pending_ = false;
    struct Staged {
        int k;
        const uint8_t* host;      // null: homed on a second card (gpu-mode peer), copied in through bounce_
        uint64_t bytes;
        const uint8_t* peer = nullptr;
        int card = -1, bk = -1;   // its second card (ExpertTier::peers) and slot in the bounce
        bool ready = false;       // already staged for the next use of this layer
        bool batch = false;       // `host` is page-locked memory: copied in with the layer's others in one batched call
        bool file = false;        // only the pack file holds it, `at` this offset (`host` is its mapping): read ahead through file_ring_
        uint64_t at = 0;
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
    // ---- the experts only the pack file holds (prompt_files.cpp); nothing of it is allocated without any
    struct FileCopies;
    void open_files();
    void close_files();
    void read_files(int l);
    bool copy_files(int l, cudaStream_t st, std::string& err);
    PromptFileRing file_ring_;
    void* file_pin_ = nullptr;                       // the ring's page-locked banks
    std::vector<cudaEvent_t> file_done_;             // [bank] its copies to the staging landed
    bool file_asked_ = false;                        // open_files() ran
    bool file_on_ = false;                           // the open staging has such experts and the ring to read them through
    // the pass: each chunk's streams [rows_][kStreams][E] and rows [2][rows_] (chunk 0's are the work's own)
    static constexpr int kMaxPass = 64;
    static constexpr int kPassChunks = 3;   // the chunks of a pass at most: a stop waits for the pass in hand
    std::vector<float*> pass_streams_;
    std::vector<int32_t*> pass_io_;
    float* tail_streams_ = nullptr;     // the short last chunk's streams [tail_rows_][kStreams][E] and its rows [2][rows_]
    int32_t* tail_io_ = nullptr;
    int tail_rows_ = 0;
    int ride_ = 0;                      // the rows of the read's short last piece (ride())
    int expect_ = 0;                    // the rows the read still brings (expect())
    int asked_ = 1;                     // the chunks the open pass was asked to hold; it holds pass_cap()
    bool rode_ = false;                 // whether the open pass was asked for the short last piece's stream too
    bool aged_ = false;                 // windows_ran()
    int room_rows_ = kPassChunks * kMaxChunk;   // pass_rows()
    uint64_t tier_epoch_ = 0;           // ExpertTier::backing_epoch() when up_ptrs_/dn_ptrs_/ram_ were built
    bool hold_ = false, first_pending_ = false;
    bool inp_alias_ = false, own_scan_bufs_ = false;
    // the copies in one direction, queued by issue() as one batched call (flush_copies)
    std::vector<void*> batch_dst_;
    std::vector<const void*> batch_src_;
    std::vector<size_t> batch_len_;
    bool batch_ok_[3] = {true, true, true};          // [0 out to the bounce, 1 in to the staging, 2 card to card] the runtime took a batched copy
    std::vector<char> direct_;                       // [second card] its experts go card to card: each card reaches the other
    std::vector<void*> peer_ping_;                   // 4-byte per-direct-peer device word keeping peer memory clocks awake
    std::chrono::steady_clock::time_point last_peer_ping_{};
    bool ping_direct_peers(std::string& err);
    void* gdp_tc_scr_ = nullptr;
    size_t gdp_tc_bytes_ = 0;
    uint64_t gdp_tc_calls_ = 0, gdp_tc_fallbacks_ = 0;
    void flush_copies(cudaMemcpyKind kind, cudaStream_t st);
    // ---- a routed read (routed_pays())
    /// Why no read of this start can be a routed one; null when one can.
    const char* routed_unfit() const;
    bool routed_fits() const { return routed_unfit() == nullptr; }
    void routed_measure();
    bool routed_pins_left(uint64_t& left) const;
    double held_copy_ms() const;
    bool routed_open();
    void routed_close();
    void routed_end();
    bool take_open(cudaStream_t st, int rows);
    bool write_tables(cudaStream_t st);
    void experts_routed(int l, const float* lat, const int32_t* ids, int rows, float* out, cudaStream_t st);
    void routed_products(int l, int rows, float* out, cudaStream_t st);
    int stage_of(int off) const;
    // From a layer's last copy until the next layer's choices are back the link has nothing to do. So the experts that layer most likely
    // needs come over meanwhile, as many as fit into that time: its rows that chose them find them on the card, the others are split as before.
    void plan_ahead(int rows);
    /// Whether nothing but a routed read's experts crosses the link before layer `l`, and that layer's without the host. K/V it holds would come
    /// behind the experts ahead: all copies in share one queue, and the wait would look like time in which the link was free.
    bool link_free(int l) const { return layer_locked_[(size_t) l] && !m_.kv_host_vmm(); }
    void copy_ahead(int l);
    uint8_t* routed_slot(int k) const { return staging_ + (size_t) k * m_.stage_slot(); }
    RoutedStage routed_stage_;
    int off_most_ = 0;                              // the most experts a layer has off the card while the path is open
    int ahead_layer_ = -1;                          // the layer that ahead_ is for: its experts by slot,
    std::vector<int32_t> ahead_, ahead_hit_;        // and the slots of those its rows chose
    cudaEvent_t ahead_ev_ = nullptr;                // the experts ahead have landed
    cudaEvent_t free_ev_[2] = {nullptr, nullptr};   // the link is free: a layer's own copies have landed, until the next choices are back
    cudaEvent_t products_ev_ = nullptr;             // the card has computed its experts' rows; from then on it waits for the pool's
    std::vector<RowTime> products_;                 // [layer] the time from its last copy until then,
    double products_ms_ = 0;                        // that of the last layer in the read,
    int products_layer_ = -1, products_rows_ = 0;   // and the layer that products_ev_ times
    cudaEvent_t behind_ev_ = nullptr;               // mixer_first(): the layer's experts and tables have landed,
    int behind_layer_ = -1, behind_rows_ = 0;       // whose products cpu_merge() still has to run
    uint64_t r_ahead_ = 0, r_ahead_hit_ = 0;
    struct PoolPair {
        int pair, expert;      // [row * n_used + choice]
        const uint8_t* blob;   // the expert in RAM
    };
    void pool_turn();
    void pool_pair(const PoolPair& p);
    std::vector<PoolPair> late_;                    // pairs past kRoutedPoolRows: cpu_merge() runs them in turns
    const basalt::kernels::cpu::NativeFmt* late_f_ = nullptr;
    std::vector<std::pair<uint8_t*, const uint8_t*>> held_;   // a layer's copies from memory that is not page-locked
    bool routed_ = false;
    int cpu_n_ = 0;                                 // pairs the pool computes for the layer in hand
    bool cpu_pending_ = false;
    std::future<double> cpu_fut_;                   // the pool's milliseconds
    std::vector<const uint8_t*> off_host_;          // [n_moe * n_expert] RAM copy of an expert off the card, else null
    std::vector<const void*> up_h_, dn_h_;          // the tables as begin() wrote them
    int32_t* ids_h_ = nullptr;                      // pinned [rows * n_used] the choices, then the card's share of them
    int32_t* dst_h_ = nullptr;                      // pinned [rows * n_used] the pair of each of the pool's rows
    float* lat_h_ = nullptr;                        // pinned [rows][n_latent]
    float* cpu_out_ = nullptr;                      // pinned [kRoutedPoolRows][n_latent]
    const void** tab_h_ = nullptr;                  // pinned [2][n_expert] a layer's tables with its staged experts
    int32_t* ids_d_ = nullptr;                      // [rows * n_used] the card's share
    uint8_t* acts_ = nullptr;                       // [rows][act_stride_]
    size_t act_stride_ = 0;
    std::vector<int32_t> cnt_, chosen_, job_of_, order_;
    std::vector<char> quant_;
    std::vector<basalt::kernels::cpu::ExpertJobMulti> jobs_;
    LinkTimes copy_ms_;                             // measured: the link's time an expert (-1: the probe failed), at the start and by each routed layer,
    cudaEvent_t link_ev_[2] = {nullptr, nullptr};   // around that layer's copies,
    int link_timed_ = 0;                            // so many of them,
    bool link_locked_ = true;                       // from page-locked memory or not,
    std::vector<uint8_t> layer_locked_;             // [layer] the driver page-locked it, as far as its experts are off the card,
    bool all_locked_ = true;                        // and all of them,
    double job_ms_ = 0, units_ = 0;                 // the pool's a full job (0 before its first batch; units_: those of its turn),
    double card_ms_ = 0, card_rows_ = 0;            // and the card's a layer until its choices are back, over as many rows
    double pass_ms_ = 0;                            // the least a row and layer took in a pass: the card's part is not longer
    cudaEvent_t pass_ev_[2] = {nullptr, nullptr};   // around a pass's layers,
    bool pass_timed_ = false;                       // whether the first is recorded,
    int pass_rows_ = 0, timed_rows_ = 0;            // its rows so far, and all of them once the second is
    double pass_copy_ms_ = 0;                       // the link's time an expert in a pass (copy_ms_ is a routed read's), from page-locked memory,
    cudaEvent_t pass_link_ev_[2] = {nullptr, nullptr};   // around the copies of one of its layers,
    int pass_link_timed_ = 0, pass_staged_ = 0;     // so many of them, and those of the last pass that was timed
    RoutedChoices choices_;
    int judged_rows_ = -1;                          // routed_pays()'s last answer
    bool judged_ = false;
    bool small_ = false;                            // the path was opened for a routed read: a pass opens it again
    uint64_t r_layers_ = 0, r_copies_ = 0, r_cpu_ = 0, r_off_ = 0;
};

}  // namespace basalt::models::mistral5
