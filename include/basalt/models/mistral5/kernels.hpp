// include/basalt/models/mistral5/kernels.hpp - the Mistral 5 kernels: the wide residual (three fp32 streams, each block
// reading a sigmoid-weighted sum of them and writing its update back with a retention), the gated DeltaProduct mixer
// (causal convolution, three Householder steps a token over an fp32 state, the gated group norm), the sparse MQA (cache
// rows, the FP8 indexer, its top-k, the attention over the chosen keys) and the glue between the products.
//
// Every activation is fp32 rows ([rows][width], row-major) and every pointer device memory unless a comment says
// otherwise. A row's result never depends on how many rows share its call or where it sits among them: the kernels that
// run a window's rows and a prompt chunk's rows are the same, and each row reduces in its own fixed order. `stream` may be
// null.
#pragma once

#include <cstddef>
#include <cstdint>

namespace basalt::kernels {
struct TpSync;
}

namespace basalt::models::mistral5 {

constexpr int kRows = 16;            ///< ordinary window and per-session batch stride
constexpr int kSoloRows = 2 * kRows; ///< a single session can use both record regions for one long window
static_assert(kSoloRows <= 32);      // host and device pick buffers
constexpr int kBatchCap = 128;       ///< rows of a batch window (every running slot's window side by side) at most
constexpr int kStreams = 3;          ///< residual streams
constexpr int kSdsaHeadDim = 256;    ///< the sparse attention's head width (keys and values)
constexpr int kSdsaMaxHeads = 16;    ///< its query heads
constexpr int kIdxDim = 128;         ///< the indexer's head width
constexpr int kIdxTopkMergeFan = 8;  ///< candidate lists merged per block before the row's final select
constexpr int kIdxMaxHeads = 8;      ///< its heads at most
constexpr int kGdpK = 128;           ///< the DeltaProduct's key width
constexpr int kGdpV = 64;            ///< its value width
constexpr int kGdpMaxN = 4;          ///< its Householder steps a token at most

// ---- the wide residual ------------------------------------------------------------------------------------------------

/// streams[r][s] = bf16 table[tokens[r]] widened, for every stream s (the table may be mapped host memory).
void embed_streams(const uint16_t* table, const int32_t* tokens, int rows, int width, float* streams, void* stream);
/// out[r] = bf16 table[tokens[r]] widened.
void embed_rows(const uint16_t* table, const int32_t* tokens, int rows, int width, float* out, void* stream);
/// streams[r][s] = x[r] for every stream s.
void replicate_streams(const float* x, int rows, int width, float* streams, void* stream);
/// A read of the streams through a norm: out[r] = rms(sum_s sigmoid(logit[s]) streams[r][s]) * norm, and with `out_q`
/// its q8_1 codes (the bits of basalt::kernels::native_quantize_q8_1 of out).
struct StreamRead {
    const float* logit = nullptr;
    const float* norm = nullptr;
    float* out = nullptr;
    void* out_q = nullptr;
    void* out_mx = nullptr;   ///< prompt read into MXFP8 planes in place of out and out_q
    uint16_t* out_bf16 = nullptr;   ///< round the normed float to BF16 (with out_mx for GDP, or out_bf16_lo for router split)
    uint16_t* out_bf16_lo = nullptr;   ///< with out_bf16 (no out_mx): also store bf16(y - f32(out_bf16))
};
/// A sublayer's write, then up to two reads: with `write`, streams[r][s] = streams[r][s] (1 - max_forget
/// sigmoid(-retain[s])) + 2 sigmoid(write[s]) (update[r] + update2[r]) (update2 may be null); then reads[0..n_reads)
/// of the streams as written. Rows of up to 4,096 values, a multiple of 32.
void stream_step(float* streams, const float* update, const float* update2, const float* write, const float* retain,
                 float max_forget, const StreamRead* reads, int n_reads, float eps, int rows, int width, void* stream);

/// Resolve the packed SDSA router before the first expert transfer so the transfer can overlap the dense prefix.
void prepare_sdsa_route();

/// A full-width prompt router and mixer. The first output holds high and
/// low BF16 planes, the second holds a BF16 plane followed by MXFP8 for
/// GDP and stays FP32 for sparse attention.
void stream_route(float* streams, const float* update, const float* update2, const float* write, const float* retain,
                  float max_forget, const StreamRead* reads, float eps, int rows, bool gdp, void* stream);
/// One 3072-wide prompt read with a feed-forward consumer. The destination
/// holds rows * (3072 + 96) MXFP8 bytes. The residual streams stay FP32.
void stream_feed(float* streams, const float* update, const float* update2, const float* write, const float* retain,
                 float max_forget, const float* logit, const float* norm, float eps, int rows, void* planes, void* stream);

// ---- glue -------------------------------------------------------------------------------------------------------------

/// y = relu(cap tanh(x / cap))^2 over n values (the squared ReLU of the dense MLP and the shared expert).
void relu2(const float* x, float* y, int64_t n, float cap, void* stream);
/// relu2 and the q8_1 codes of y in `yq` (the bits of basalt::kernels::native_quantize_q8_1 of y); n a multiple of 32.
/// `y` may be null to skip writing FP32 outputs when only `yq` is consumed.
void relu2_q8_1(const float* x, float* y, void* yq, int64_t n, float cap, void* stream);
/// out[r] = rms(sum_j w[r][j] e[r * k + j]) * norm (j in slot order): the routed experts' latent sum through its norm.
void latent_combine(const float* e, const float* w, int rows, int k, int width, const float* norm, float eps, float* out,
                    void* stream);
/// Split the prompt router input in one pass. The first n values are hi = bf16(x),
/// the next n are bf16(x - hi) for the correction product.
void bf16_split(const float* x, uint16_t* out, int64_t n, void* stream);
/// Masked weighted latent sum: out[r] = sum_{j: ids_peer[r * k + j] >= 0} w[r][j] * e[r * k + j].
void latent_peer_sum(const float* e, const float* w, const int32_t* ids_peer, int rows, int k, int width, float* out,
                     void* stream);
/// Split routed expert ids [n] by on_peer [n_expert] (0 = main, non-zero = peer): ids_main holds main ids (-1 for peer),
/// ids_peer holds peer ids (-1 for main).
void split_peer_ids(const int32_t* ids, const uint8_t* on_peer, int32_t* ids_main, int32_t* ids_peer, int n, void* stream);
/// y = a + b over n values.
void add(const float* a, const float* b, float* y, int64_t n, void* stream);
/// lo[i] = bf16(x[i] - hi[i]) in place over hi[i] = bf16(x[i]): x's BF16 split hi + lo (about 16 significant bits), for
/// products of FP32 rows on the BF16 tensor cores at near-FP32 precision.
void bf16_lo(const float* x, uint16_t* hi_lo, int64_t n, void* stream);
/// out[r] = [rms(e[r]) * we | rms(h[r]) * wh]: the MTP block's input before its projection (e, h of `width` values).
void mtp_concat(const float* e, const float* h, const float* we, const float* wh, float eps, int rows, int width,
                float* out, void* stream);

/// Fused stable on-card plan and latent quantization. 1-32 rows, 10 routes per row, 512 experts, width 768.

// ---- the experts off the card: a decode window's hand-off to the host through mapped memory

/// The hand-off's words (mapped host memory): `ring` is 1 | layer << 8 | rows << 16 once a layer's rows and choices are
/// out, `ticket` its sequence number; the host sets `done` to the ticket once the rows of the pairs off the card are in;
/// `abort` (non-zero) releases every wait.
struct MoeBell {
    alignas(64) uint32_t ring;
    uint32_t ticket;
    alignas(64) uint32_t done;
    uint32_t abort;
};
constexpr int kMoePairs = kSoloRows * 16;   ///< a session window's (row, slot) pairs at most (a batch window's: rows x 16)
constexpr int kPeerRowsBase = 64;            ///< rows of a window the card-to-card exchange always takes
constexpr int kPeerRows = 128;               ///< the most it takes, when the batch windows are that wide (a wider window uses the host)
constexpr int kPeerPairs = kPeerRows * 16;   ///< its (row, slot) pairs at most
// ---- the peer card's experts without the host: flags and rows go card to card
//
// A layer's choices and latent rows are stored into the peer card's memory by a kernel on this card, which then raises the
// peer's flag for the layer; the peer's chain for the window (queued ahead, a spin on that flag first) computes the
// experts it holds and stores their rows into this card's `rows` and raises this card's `done` flag; the merge waits for
// that flag. Both flags count the layer's windows (`sent` is this card's count), so neither side needs the other's epoch.
// Every wait gives up after kPeerWaitNs and sets `lost` (mapped host memory), which releases every other wait.
constexpr int kPeerFlagStride = 16;                   ///< u64 words between two layers' flags
constexpr unsigned long long kPeerWaitNs = 10000000000ull;
/// The wires of a layer's second card, when two second cards share the layer (PeerLink::has is then 1 or 2 a pair).
struct PeerSide {
    unsigned long long* go = nullptr;           ///< that card's flag for the layer
    int32_t* ids = nullptr;                     ///< that card's [kPeerPairs] choices
    float* lat = nullptr;                       ///< that card's [kPeerRows][width] latent rows
    const unsigned long long* done = nullptr;   ///< this card's flag, raised by that card to the send count
    const float* rows = nullptr;                ///< this card's [kPeerPairs][width], that card's rows by pair
};
/// One layer's wires as the main card's kernels see them.
struct PeerLink {
    unsigned long long* go = nullptr;           ///< the peer's flag for the layer
    int32_t* ids = nullptr;                     ///< the peer's [kPeerPairs] choices
    float* lat = nullptr;                       ///< the peer's [kPeerRows][width] latent rows
    unsigned long long* sent = nullptr;         ///< this card's count of the layer's sends
    unsigned* arrive = nullptr;                 ///< this card's block counter of the send
    const unsigned long long* done = nullptr;   ///< this card's flag, raised by the peer to the send count
    const float* rows = nullptr;                ///< this card's [kPeerPairs][width], the peer's rows by pair
    const uint8_t* has = nullptr;               ///< this card's [n_expert]: non-zero where a peer computes the expert (1: this link's card, 2: `second`)
    volatile int32_t* lost = nullptr;           ///< mapped: non-zero once a wait gave up
    PeerSide second;                            ///< a second card for the same layer (go null: none)
};
/// One layer's wires as the peer card's kernels see them.
struct PeerChain {
    const unsigned long long* go = nullptr;     ///< this card's flag for the layer
    unsigned long long* last = nullptr;         ///< the go value the last window took
    unsigned long long* done = nullptr;         ///< the main card's flag
    volatile int32_t* lost = nullptr;
    unsigned* arrive = nullptr;                 ///< this card's block counter of the return (zero between windows)
    int layer = 0;
    int live = 0;                               ///< 0: no waits and no stores (a warm-up launch loads the kernels)
};
/// Main card: stores ids [rows * k] and x [rows][width] into the peer and raises its flag for the layer.
void peer_send(const PeerLink& link, const int32_t* ids, const float* x, int rows, int k, int width, void* stream);
/// Main card: waits for the peer's flag of the layer's last send (the last layer's, once the window is done). With `warm`,
/// more blocks pull `warm_bytes` from it into L2 while the flag is awaited (the next weights to read).
void peer_wait(const PeerLink& link, void* stream, const void* warm = nullptr, size_t warm_bytes = 0);
/// Peer card: waits for the layer's next go and takes it.
void peer_take(const PeerChain& c, void* stream);
/// Peer card: the rows of the pairs this card computed, from `out` (the grouped kernels' rows by pair, `width` floats each)
/// to the same pairs' rows of `rows` on the main card, then the main card's flag. The pairs are the entries of moe_plan's
/// plan on this card (start[*n_groups] of them, entry i the pair dst[i]; `pairs` is the plan's rows * k): a warp an
/// entry stores its row, the other rows of `rows` stay as they were, and the last block to finish raises the flag.
void peer_return(const PeerChain& c, const float* out, float* rows, const int32_t* dst, const int32_t* start,
                 const int32_t* n_groups, int pairs, int width, void* stream);

/// `rows` at most kBatchCap, rows * k at most 16 * kBatchCap. When a pair's expert is off the card (tab[e] == 0): advances `seq` (device), publishes the choices to ids_m and the
/// experts' inputs x[r] of the rows with such a pair to x_m (width floats each, mapped), then the ticket and the ring.
/// `peer_only`: the ring asks for the second card's pairs alone (a drafter's layer, whose table marks only those).
/// With `peer_has` ([n_expert], non-zero: the peer card computes the expert, see PeerLink; not with `peer_only`) the pairs of
/// those experts are neither rung nor published (their ids_m entries are -1): the host only sees the pairs the CPU computes.
void moe_ring(const int32_t* ids, int rows, int k, const unsigned long long* tab, const float* x, int width, int layer,
              float* x_m, int32_t* ids_m, MoeBell* bell, uint32_t* seq, void* stream, bool peer_only = false,
              const uint8_t* peer_has = nullptr);
/// Up to three device byte ranges pulled into L2 while waiting for off-card experts.
struct WarmRanges {
    static constexpr int kMax = 3;
    const void* ptr[kMax] = {};
    size_t bytes[kMax] = {};
    int count = 0;

    void add(const void* p, size_t n, size_t& budget) {
        if (!p || !n || count >= kMax || !budget) return;
        const size_t take = (n < budget ? n : budget) & ~size_t(127);
        if (!take) return;
        ptr[count] = p;
        bytes[count] = take;
        ++count;
        budget -= take;
    }
};

/// Pair p off the card takes row p of `host_rows` (mapped) into row p of `out` once the bell's done matches `seq`; with
/// `link` (link.has non-null) a pair the peer card computes takes its row from link.rows instead (the peer's flag has been
/// waited for by peer_wait, which the caller launches first). With
/// `warm`, while some pair waits on the host, more blocks pull `warm_bytes` from `warm` into L2 (the next weights to read).
void moe_merge(const int32_t* ids, int rows, int k, const unsigned long long* tab, const float* host_rows, float* out,
               int width, MoeBell* bell, const uint32_t* seq, void* stream, const void* warm = nullptr,
               size_t warm_bytes = 0, const PeerLink& link = PeerLink{});
/// Single-card fused merge and latent_combine (k = 10, width = 768): waits on the bell only for rows with an off-card
/// pick, reads off-card slots directly from mapped `host_rows`, writes the normed weighted sum into `out`, and pulls
/// `warm` ranges into L2 while any row waits on the host.
void moe_merge_combine(const int32_t* ids, const float* weights, int rows, const unsigned long long* tab,
                       const float* host_rows, const float* card_rows, const float* norm, float eps, float* out,
                       MoeBell* bell, const uint32_t* seq, void* stream, const WarmRanges& warm = WarmRanges{},
                       int sm_count = 0);
/// Fused on-card expert plan (k=10, 512 experts, rows <= 32) and latent q8_1 quantization (width 768), bit-identical
/// to native_quantize_q8_1 followed by moe_plan. `tally` [512] as moe_plan's: each expert on the card adds its pairs.
void moe_plan_q8(const int32_t* ids, int rows, const unsigned long long* tab, const float* lat, void* q8,
                 unsigned long long* ptr, int32_t* start, int32_t* ng, int32_t* dst, int32_t* tok, void* stream,
                 uint32_t* tally = nullptr);

// ---- the gated DeltaProduct ---------------------------------------------------------------------------------------------

/// The shapes of one DeltaProduct layer.
struct GdpShape {
    static constexpr int kConvRows = 32;   ///< rows sharing one initial set of convolution inputs
    int tiles(int rows) const { return (rows + kConvRows - 1) / kConvRows; }
    int64_t history_floats(int rows) const { return (int64_t) tiles(rows) * (conv - 1) * conv_cols(); }
    int heads = 24, n = 3;    ///< heads, Householder steps a token
    int conv = 4;             ///< the causal convolution's taps
    int q_cols() const { return heads * kGdpK; }
    int k_cols() const { return heads * n * kGdpK; }
    int v_cols() const { return heads * n * kGdpV; }
    int conv_cols() const { return q_cols() + k_cols() + v_cols(); }
    int out_cols() const { return heads * kGdpV; }
    int rec_n() const { return 16; }   ///< floats of a head's prompt record of a row: its decay, betas and inner products (gdp_gram), at most 15
};
/// The causal depthwise convolution of the projection's first conv_cols() columns (row r at proj + r * ld) and SiLU,
/// into out [rows][conv_cols]: each channel over its last `conv` inputs, the ones before the call from `state`
/// ([conv - 1][conv_cols], oldest first, left as it is). w is [conv_cols][conv]. With `in_copy`, the rows' inputs are
/// also copied there ([rows][conv_cols]).
void gdp_conv(const float* proj, int64_t ld, const float* w, const float* state, int rows, const GdpShape& s, float* out,
              float* in_copy, void* stream);
/// The convolution states of `layers` layers (`in_stride` floats apart in `in`, conv_cols() rows of `ld` floats; the states
/// one after another) moved on by `rows` inputs.
void gdp_conv_commit(const float* in, int64_t ld, int64_t in_stride, float* state, int layers, int rows, const GdpShape& s,
                     void* stream);
/// The rows' scan inputs made ready in place: in `conv` (gdp_conv's output) each head's q and each step's k L2-normed (a
/// 1e-6 floor under the squared norm); in `ab` (rows `ld_ab` apart) the decay input of head h to its decay
/// exp(-exp(a_log[h]) softplus(ab[r][h] + dt_bias[h])) and the
/// step inputs ab[r][heads + h * n + j] to their betas sigmoid(.). Run once a row, before any scan of it.
void gdp_prep(float* conv, float* ab, int64_t ld_ab, const float* a_log, const float* dt_bias, int rows, const GdpShape& s,
              void* stream);
/// gdp_conv (with `in_copy`) and gdp_prep of the rows in one launch, the same bits.
/// On a window replay, a null ab omits the decay work whose output is already saved.
void gdp_conv_prep(const float* proj, int64_t ld, const float* w, const float* state, int rows, const GdpShape& s,
                   float* out, float* in_copy, float* ab, int64_t ld_ab, const float* a_log, const float* dt_bias,
                   void* stream);
/// Prepare a prompt in place in the first conv_cols() values of each projection, leaving its gate intact.
/// Advance the convolution state and use history_floats(rows) scratch floats. At least conv - 1 rows.
void gdp_conv_prompt(float* proj, int64_t ld, const float* w, float* state, int rows, const GdpShape& s,
                     float* history, float* ab, int64_t ld_ab, const float* a_log, const float* dt_bias, void* stream);
/// The recurrence over the call's rows in order from `state` (fp32 [heads][kGdpV][kGdpK]), the state after the last row
/// into `state_out` (it may be `state`): each row decays the state by its decay, then for each step j moves it toward v_j
/// along k_j by beta_j; the row's output is state . q / sqrt(kGdpK) into out [rows][heads][kGdpV] (null: none). conv and
/// ab as gdp_prep leaves them.
void gdp_scan(const float* conv, const float* ab, int64_t ld_ab, const float* state, float* state_out, int rows,
              const GdpShape& s, float* out, void* stream);
/// Replay the kept prefix of a window in place across the layers, each with kRows of conv and ab records.
void gdp_commit(const float* conv, const float* ab, float* state, int layers, int kept, const GdpShape& s, void* stream);
/// A prompt slice's records for gdp_scan_prompt: per row and head the decay, the betas, the inner products k_i . k_j (i < j,
/// pair order (0,1), (0,2) .. (n-2,n-1)) and k_j . q of the prepared rows in `conv` (`ld` apart), in 16 floats at
/// ab + r * ld_ab + heads * (1 + n) + h * rec_n (ld_ab at least heads * (1 + n + rec_n), a multiple of 4).
void gdp_gram(const float* conv, int64_t ld, float* ab, int64_t ld_ab, int rows, const GdpShape& s, void* stream);
/// Prepare the convolution and scan records together for an unscored prompt and commit its raw history.
void gdp_prepare_prompt(const float* proj, int64_t ld, const float* w, float* state, int rows, const GdpShape& s,
                        float* conv, float* ab, int64_t ld_ab, const float* a_log, const float* dt_bias, void* stream);
/// gdp_scan of a prompt slice from the inner products gdp_gram wrote: the same recurrence, each row's dots with the state
/// reduced together in one pass and the steps' coupling from the inner products, so a row costs one reduction chain rather
/// than one a step (the sums associate differently from gdp_scan's).
void gdp_scan_prompt(const float* conv, int64_t ld, const float* ab, int64_t ld_ab, const float* state, float* state_out, int rows,
                     const GdpShape& s, float* out, void* stream);
/// A batch window's segment: its rows (row0 .. row0 + rows of the window) and its session's DeltaProduct buffers (layer 0's;
/// GdpOff adds a layer's offset, the same for every session).
struct GdpSeg {
    float* conv_state = nullptr;         // the convolution histories (a one-row segment's advanced in place)
    float *rec_in = nullptr, *rec_conv = nullptr, *rec_ab = nullptr;   // the window's records
    const float* state = nullptr;        // the kept states
    float* state_win = nullptr;          // the window's final states
    int row0 = 0, rows = 0;
};
struct GdpOff {
    int64_t conv_state = 0, rec = 0, ab = 0, state = 0;
};
/// gdp_conv_prep of a batch window's `rows` rows (proj and ab_in the window's rows), each segment's on its session's
/// history into its records (the prepared decays and betas into rec_ab): each row the bits of its own window's. A segment of
/// one row also leaves its history as gdp_conv_commit of that row would (nothing to settle later). When `seg_of` is
/// non-null it maps each window row directly to its segment index.
void gdp_conv_prep_segs(const float* proj, int64_t ld, const float* w, int rows, const GdpShape& s, const float* ab_in,
                        int64_t ld_ab, const float* a_log, const float* dt_bias, const GdpSeg* segs, int nseg, const GdpOff& off,
                        void* stream, const uint8_t* seg_of = nullptr);
/// Copy `rows` contiguous rows of `width` floats from `src` to `dsts[r]`.
void copy_rows_to_ptrs(const float* src, float* const* dsts, int rows, int width, void* stream);
/// gdp_scan of each segment's records from its kept state into its window's state, its rows' outputs into out at row0.
void gdp_scan_segs(int64_t ld_ab, const GdpShape& s, float* out, const GdpSeg* segs, int nseg, const GdpOff& off, void* stream);
enum class GdpCodes { Q8_1, MXFP8 };
/// y[r][h] = rms(x[r][h] * silu(gate[r][h])) * w[h] per head of kGdpV values (the gated group norm, eps); gate rows `ld`
/// apart. Write y as q8_1 blocks or MXFP8 planes in `codes`, and optionally the unrounded floats in `y`.
void gdp_gate_norm(const float* x, const float* gate, int64_t ld, const float* w, float eps, int rows, const GdpShape& s,
                   float* y, void* codes, GdpCodes format, void* stream);

// ---- the sparse MQA ---------------------------------------------------------------------------------------------------

/// A cache row's format: the release's FP8 (E4M3 codes, a power-of-two scale per 128 values), int8 (an absmax/127 scale per
/// 128 values), or BF16 (the MTP block's).
enum class KvFmt : int { Fp8 = 0, Int8 = 1, Bf16 = 2 };
/// Bytes of one cached position: key then value, 256 values each, then 4 fp32 scales (key's two, value's two) unless BF16.
#ifdef __CUDACC__
__host__ __device__
#endif
constexpr size_t kv_row_bytes(KvFmt f) { return f == KvFmt::Bf16 ? 4 * (size_t) kSdsaHeadDim : 2 * (size_t) kSdsaHeadDim + 16; }
/// Bytes of one indexer key: 128 E4M3 codes and an fp32 power-of-two scale.
constexpr size_t kIdxRowBytes = kIdxDim + 4;

/// One SDSA layer's caches: rows by position.
struct SdsaCache {
    uint8_t* kv = nullptr;       ///< position p's row at kv + p * kv_stride()
    uint8_t* idx = nullptr;      ///< position p's indexer key at idx + p * idx_stride()
    KvFmt fmt = KvFmt::Fp8;
    /// The cell stride: a position's cells of every cache side by side in one range (core::PooledKv::add_cells), each
    /// cache's rows `cs` bytes apart; 0: each cache's rows packed on their own.
    int64_t cs = 0;
    /// Optional independent stride for `idx` when split from `kv` (e.g., hybrid idx-in-VRAM + kv-in-host-VMM); 0 uses `cs`.
    int64_t idx_cs = 0;
};
constexpr int64_t kv_stride(const SdsaCache& c) { return c.cs ? c.cs : (int64_t) kv_row_bytes(c.fmt); }
constexpr int64_t idx_stride(const SdsaCache& c) { return c.idx_cs ? c.idx_cs : (c.cs ? c.cs : (int64_t) kIdxRowBytes); }

/// The rows' keys and values (k, v: 256 values each at row r * ld) into their positions' cache rows.
void kv_store(const float* k, const float* v, int64_t ld, const int32_t* pos, int rows, const SdsaCache& c, void* stream);

/// The indexer's inputs of the rows: k = layernorm(kw[r][0..128)) (weights, biases, eps) to the positions' indexer rows;
/// q (rows of `heads` x kIdxDim, from the q product) rounded per (row, head) to E4M3 with a power-of-two scale into qf
/// [rows][heads][kIdxDim] (the codes' values), and the head weights qw[r][h] = kw[r][kIdxDim + h] * scale(r, h) *
/// head_scale. kw rows `ld_kw` apart.
/// Fragments pair the four heads of one to four rows. Use the same layout at preparation and scoring.
void idx_prepare(const float* q, const float* kw, int64_t ld_kw, const float* k_norm, const float* k_bias, float eps,
                 const int32_t* pos, int rows, int heads, float head_scale, const SdsaCache& c, float* qf, float* qw,
                 void* stream, bool fragments = false);
/// Gather the indexer keys and their scales without changing their representation.
void idx_gather(const SdsaCache& c, int count, uint8_t* dest, void* stream);
/// Store contiguous K/V pairs and prepare the indexer in a batch. Each row has its own cache bases and
/// uses the model's common format and strides. The tables are device inputs refreshed before each window.
void sdsa_store_batch(const float* kv, int64_t ld, const float* q, const float* kw, int64_t ld_kw,
                      const float* k_norm, const float* k_bias, float eps, const int32_t* pos, int rows, int heads,
                      float head_scale, const SdsaCache& layout, uint8_t* const* row_kv, uint8_t* const* row_idx,
                      float* qf, float* qw, void* stream);
/// Bytes of key panels for `count` cached indexer rows (128-key tiles, 4224 uint32_t words per tile).
constexpr size_t idx_panel_key_bytes(int count) {
    return count > 0 ? (size_t) ((count + 127) / 128) * 4224u * sizeof(uint32_t) : 0u;
}
/// Bytes of query panels for `rows` prompt rows (rows * 4 * 128 bytes; caller passes a multiple of 32 rows).
constexpr size_t idx_panel_query_bytes(int rows) {
    return rows > 0 ? (size_t) (rows / 32) * 8u * 4u * 32u * 16u : 0u;
}
/// Pack a contiguous chunk of four-head queries (`rows`, positive multiple of 32) and causal indexer keys (`0..count`)
/// into MMA-order panels. `keys` holds at least idx_panel_key_bytes(count) bytes and `queries` at least
/// idx_panel_query_bytes(rows) bytes; both must be 16-byte aligned.
void idx_panels(const SdsaCache& c, int count, const float* qf, int rows, uint32_t* keys, float* queries, void* stream);
/// Pack query panels for `rows` (positive multiple of 32) and causal keys [0, count) split at `k_split`
/// (positive multiple of 128) into separate `keys_lo` and `keys_hi` buffers (16-byte aligned).
void idx_panels_split(const SdsaCache& c, int k_split, int count, const float* qf, int rows, float* queries,
                      uint32_t* keys_lo, uint32_t* keys_hi, void* stream);
/// Score a 32-aligned subrange of prepared query panels (`rows`, positive multiple of 32) against key panels bounded
/// by `live` (which bounds pos[r] + 1). Writes scores [rows][ld] (even ld uses float2 stores; >32 MiB uses st.global.cs).
void idx_panel_scores(const float* queries, const float* qw, const int32_t* pos, int rows, int top_k,
                      const uint32_t* keys, int live, float* scores, int64_t ld, void* stream);
/// Score a 32-aligned subrange against one key-panel slice [k_offset, k_offset + k_count), writing columns [0, k_count).
/// `panel_k_offset` is the absolute key index at `keys[0]` (multiple of 128; 0 for a full panel buffer).
void idx_panel_scores_kchunk(const float* queries, const float* qw, const int32_t* pos, int rows, int top_k,
                             const uint32_t* keys, int k_offset, int k_count, float* scores, int64_t ld, void* stream,
                             int panel_k_offset = 0);
/// Row group width (multiple of 32, capped to max_pass) for K-chunked prompt indexer passes.
int idx_kchunk_rows(int max_pass, void* stream);
/// Select top_k candidates for K-chunk index `kc` from scores [rows][ld] holding keys [kc*k_chunk, (kc+1)*k_chunk).
void idx_topk_kchunk(const float* scores, int64_t ld, const int32_t* pos, int rows, int top_k, int k_chunk, int kc,
                     int chunks, void* scratch, void* stream);
/// Merge K-chunk candidate lists into sel [rows][top_k] in ascending position order (bit-identical to idx_topk).
void idx_topk_kchunk_merge(const int32_t* pos, int rows, int top_k, int k_chunk, int chunks, int32_t* sel,
                           void* scratch, void* stream);
/// Select 2,048 positions per four-head query in ascending order. The rows are consecutive and end at live - 1.
/// Screen 128 rows in the 512K and 1M buckets or 32 rows in 1M. Requires 32 * ld score floats, rows * 2048
/// selected positions and idx_topk_scratch_bytes(32, 2048, ld) bytes of scratch. False requests ordinary selection.
bool idx_panel_select(const float* queries, const float* qw, const int32_t* pos, const uint32_t* keys, int rows,
                      int live, float* scores, int ld, int32_t* sel, void* scratch, void* stream);
/// Exactly 32 prompt rows, four heads, score stride max_keys. Requires 16 KiB of separate query scratch.
void idx_scores_packed(const float* qf, const float* qw, const int32_t* pos, int top_k, const SdsaCache& c,
                       int64_t max_keys, float* scores, float* packed, void* stream);
/// Each row's scores over keys 0..pos[r]: sum_h qw[r][h] relu(qf[r][h] . key) * key scale, into scores [rows][ld].
/// Only rows whose pos[r] + 1 exceeds top_k are scored. `max_keys` bounds pos[r] + 1 (the grid).
/// Fragments pair the four heads of one to four rows. Use the same layout at preparation and scoring.
void idx_scores(const float* qf, const float* qw, const int32_t* pos, int rows, int heads, int top_k, const SdsaCache& c,
                int64_t max_keys, float* scores, int64_t ld, void* stream, bool fragments = false);
/// Each scored row's top_k keys (the larger score first; the lower position wins a tie) into sel [rows][top_k], in
/// position order; a row with at most top_k keys takes keys 0..pos[r]. `max_keys` bounds pos[r] + 1. A long row among few
/// is selected over several blocks, with the same result as one block.
void idx_topk(const float* scores, int64_t ld, const int32_t* pos, int rows, int top_k, int64_t max_keys, int32_t* sel,
              void* scratch, void* stream);
/// Bytes of scratch for idx_topk with at most `rows` rows and `max_keys` keys: the candidates, counts and
/// histograms of the long rows split over blocks.
size_t idx_topk_scratch_bytes(int rows, int top_k, int64_t max_keys);
/// Host descriptors in window order, covering consecutive rows. Each bucket bounds its own device positions.
struct IdxSeg {
    const SdsaCache* cache;
    int row0, rows;
    int64_t keys;
};
/// Score and select a window into sel [rows][top_k]. Scores hold score_cap floats (enough for any one segment);
/// scratch is sized by idx_topk_scratch_bytes for the whole window and context. Both are reused between tiles.
void idx_select_segs(const float* qf, const float* qw, const int32_t* pos, const IdxSeg* segs, int count, int heads,
                     int top_k, float* scores, int64_t score_cap, int32_t* sel, void* scratch, void* stream);
/// Verification: device segment ranges and per-row index caches, one common stride and key bucket. The staged
/// positions give each row's exact length. Scores hold at least one row of max_keys floats.
void idx_select_batch(const float* qf, const float* qw, const int32_t* pos, int rows, const GdpSeg* segs, int count,
                      const uint8_t* const* row_idx, int64_t stride, int heads, int top_k, int64_t max_keys,
                      float* scores, int64_t score_cap, int32_t* sel, void* scratch, void* stream);
/// Bytes of attention scratch for `rows` rows attending to at most top_k of at most `max_keys` keys.
size_t attn_scratch_bytes(int rows, int heads, int top_k, int64_t max_keys);
/// Each row's attention over its keys (sel's top_k when pos[r] + 1 > top_k, else 0..pos[r]): q [rows][heads][256] at
/// `ld_q` floats a row, scores q . k * scale, softmax in fp32, into out [rows][heads][256]. The keys go in fixed chunks,
/// each a block, merged in order by a second kernel. With `row_kv` (device [rows]) row r reads its keys and values at
/// row_kv[r] (c's format and stride), not at c.kv: the rows of several conversations in one launch, each as alone.
void sdsa_attend(const float* q, int64_t ld_q, const int32_t* pos, const int32_t* sel, int rows, int heads, int top_k,
                 float scale, const SdsaCache& c, int64_t max_keys, void* scratch, float* out, void* stream,
                 const uint8_t* const* row_kv = nullptr);
/// sdsa_attend writing its output directly as q8_1 blocks into out_q8 (bit-identical to native_quantize_q8_1 of out).
void sdsa_attend_q8_1(const float* q, int64_t ld_q, const int32_t* pos, const int32_t* sel, int rows, int heads, int top_k,
                      float scale, const SdsaCache& c, int64_t max_keys, void* scratch, void* out_q8, void* stream,
                      const uint8_t* const* row_kv = nullptr);
/// Row count for a full prompt pass within `limit`, leaving the last pass its remaining rows. When `decouple_scores`
/// is true (outer attend loop over pre-scored `w.sel`), snaps cleanly to a full GPU wave of `sdsa_attend_rows`.
int sdsa_pass_rows(int limit, void* stream, int heads = kSdsaMaxHeads, KvFmt fmt = KvFmt::Bf16,
                   bool decouple_scores = false);
/// The same attention for a prompt chunk's rows: a block per row over all its keys in one online softmax (the same tiles,
/// no chunk split), no scratch.
void sdsa_attend_rows(const float* q, int64_t ld_q, const int32_t* pos, const int32_t* sel, int rows, int heads, int top_k,
                      float scale, const SdsaCache& c, float* out, void* stream);

// ---- [vision] the image encoder's glue (its products run on cuBLAS). Rows are patches in raster order of the patch grid.

/// The planar picture [3][gy * patch][gx * patch] as patch rows [gy * gx][3 * patch * patch] (channel, row, column).
void v_patches(const float* planar, int gx, int gy, int patch, float* out, void* stream);
/// rms(x[r]) * w (eps) rounded to BF16: x [rows][n] fp32, out [rows][n] BF16 (as uint16_t).
void v_rms_bf16(const float* x, const float* w, int rows, int n, float eps, uint16_t* out, void* stream);
/// The fused q|k|v product [rows][3 * heads * hd] to BF16 q, k, v [rows][heads * hd], q and k rotated by the 2D rotary
/// table: a row at grid (y, x) of a grid `gx` wide turns pair i (values 2i, 2i + 1) of a head by y * f(2i) when
/// i < hd / 4, else by x * f(2(i - hd / 4) + 1), f(m) = theta^(-2m / hd).
void v_qkv_rope(const float* qkv, int rows, int gx, int heads, int hd, float theta, uint16_t* q, uint16_t* k, uint16_t* v,
                void* stream);
/// Softmax of each of `rows` rows of n fp32 scores to BF16 probabilities.
void v_softmax_bf16(const float* s, int64_t rows, int n, uint16_t* p, void* stream);
/// silu(gu[r][0..f)) * gu[r][f..2f) to BF16 [rows][f].
void v_swiglu(const float* gu, int rows, int f, uint16_t* out, void* stream);
/// The 2x2 merge's input: rows [gy * gx][w] (BF16) to [(gy / 2) * (gx / 2)][w * 4], a merged row holding each channel's
/// four patches (dy, dx) in order, as F.unfold lays them.
void v_unfold2(const uint16_t* x, int gx, int gy, int w, uint16_t* out, void* stream);
/// gelu (tanh form) of fp32 rows to BF16.
void v_gelu_bf16(const float* x, int64_t count, uint16_t* out, void* stream);

// ---- 2-GPU tensor parallelism (src/models/mistral5/kernels/tp_ops.cu, prefill_tp2_ops.cu, gdp_scan_tc.cu) -------------

/// Gather `n_rows` MXFP8 rows (`row_bytes` each) from vocab-sharded head halves `h0` ([0, r0)) and `h1` ([r0, V)) into
/// `dst[0..n_rows)`. Both pointers must be device-accessible from the stream's device (e.g. UVA P2P). `striped_128`:
/// the halves hold striped 128-row blocks (basalt::kernels::tp_head_stripe_rank / tp_head_stripe_local), r0 unused.
void gather_rows_tp2(const uint8_t* h0, const uint8_t* h1, int64_t r0, int64_t row_bytes, const int32_t* ids,
                     int64_t n_rows, uint8_t* dst, void* stream, bool striped_128 = false);

/// Masked weighted latent sum: out[r][c] = sum_{j=0..k-1 : ids[r*k+j] >= 0 && (!own_mask || own_mask[ids[r*k+j]] != 0)}
/// w[r*k+j] * e[(r*k+j)*width + c] in slot order. Skipped slots in `e` are never read.
void latent_masked_sum(const float* e, const float* w, const int32_t* ids, const uint8_t* own_mask, int rows, int k,
                       int width, float* out, void* stream);

/// Fused TP=2 MoE latent combine + deterministic 2-GPU FP32 all-reduce + RMSNorm, with optional fused Rank 0 CPU
/// doorbell wait and host-row merge (when `bell != nullptr`, any slot with `ring_tab[id] == 0` waits on `bell->done`
/// and reads `host_rows` via `.cv`, avoiding a separate `moe_merge` launch and intermediate copy). Graph-capture & PDL safe.
void tp_latent_merge_allreduce_norm(const float* e, const float* w, const int32_t* ids, const uint8_t* own_mask,
                                    int rows, int k, int width, const float* norm, float eps, float* out,
                                    const unsigned long long* ring_tab, const float* host_rows, MoeBell* bell,
                                    const uint32_t* seq, const basalt::kernels::TpSync& sync, void* stream);

/// Broadcasts `n` (1..128) device `int32_t` from Rank 0 (`val[0..n)`) to Rank 1 (`val[0..n)`) over `sync`'s 4-slot ring
/// in one exchange (a verify window's picks to Rank 1's MTP rows).
void tp_broadcast_i32(int32_t* val, const basalt::kernels::TpSync& sync, void* stream, int n = 1);

/// A verify window's accepted row by exact match: *a_out = the first row r < rows - 1 with pick[r] != tok[r + 1], else
/// rows - 1; out [width] = h's row *a_out ([rows][width]). One block; graph-capture & PDL safe.
void tp_accept_row(const int32_t* pick, const int32_t* tok, int rows, const float* h, int width, float* out,
                   int32_t* a_out, void* stream);

/// Fused TP=2 FP32 all-reduce (+ optional elementwise add of `update2`) + 3-stream residual update + RMSNorm reads
/// (+ optional fused Q8_1 quantization). Replaces `tp_allreduce_f32`/`tp_add_allreduce_f32` + `stream_step` in one
/// launch with zero intermediate `update` global round-trip and stream loads overlapped behind P2P flight time.
void tp_ar_stream_step(float* streams, const float* update, const float* update2, const float* write,
                       const float* retain, float max_forget, const StreamRead* reads, int n_reads, float eps, int rows,
                       int width, const basalt::kernels::TpSync& sync, void* stream);

/// Batched multi-layer DeltaProduct state settle scan: updates `state[l]` in place over `rows` recorded steps for all
/// `n_layers` GDP layers in one launch.
void gdp_scan_layers(const float* rec_conv, int64_t conv_layer_stride, const float* rec_ab, int64_t ab_layer_stride,
                     int64_t ld_ab, float* state, int64_t state_layer_stride, int n_layers, int rows,
                     const GdpShape& s, void* stream);

/// Fused elementwise add + deterministic 2-GPU FP32 all-reduce:
/// `out[i] = (a_r0[i] + b_r0[i]) + (a_r1[i] + b_r1[i])`, in-place safe (`out` may alias `a` or `b`). `n_elems % 4 == 0`.
void tp_add_allreduce_f32(const float* a, const float* b, float* out, int n_elems,
                          const basalt::kernels::TpSync& sync, void* stream);

/// Fused MTP step all-reduce: exchanges `sdsa_partial` [rows][width_e] and masked MoE latent partial [rows][width_l] in
/// one epoch (`width_e + width_l <= 4096`; rows > 1: a CTA per row, rows * (width_e + width_l) within the inbox),
/// writing `res_out = x_in + (sdsa_r0 + sdsa_r1)` and `lat_out = rms_norm(lat_r0 + lat_r1, lat_norm, eps)` per row, each
/// row's bits those of a 1-row call. Graph-capture & PDL safe.
void tp_mtp_sdsa_moe_ar(const float* x_in, const float* sdsa_partial, float* res_out, const float* ex_rows,
                        const float* rw, const int32_t* ids, const uint8_t* own_mask, int k, int width_e, int width_l,
                        const float* lat_norm, float eps, float* lat_out, const basalt::kernels::TpSync& sync,
                        void* stream, int rows = 1);

/// Fused MTP FFN all-reduce + residual add + RMSNorm + optional Q8_1 quantization:
/// `sum = res + ((a_r0 + b_r0) + (a_r1 + b_r1))`, `out = rms_norm(sum, norm, eps)`, and when `out_q != nullptr`,
/// `out_q = native_quantize_q8_1(out)`. Graph-capture & PDL safe. `width % 128 == 0`, `width <= 4096`.
void tp_mtp_ffn_ar_norm(const float* a, const float* b, const float* res, const float* norm, float eps, int rows,
                        int width, float* out, void* out_q, const basalt::kernels::TpSync& sync, void* stream);

/// Strided FP32->BF16 conversion for K-split prefill GEMMs: y[r * cols + c] = bf16(x[r * ldx + c]).
void f32_to_bf16_strided(const float* x, int64_t ldx, uint16_t* y, int rows, int64_t cols, void* stream);

/// Bulk BF16->FP32 conversion: y[i] = float(x[i]).
void bf16_to_f32_bulk(const uint16_t* x, float* y, int64_t n, void* stream);

/// RMSNorm over split BF16 halves `lo`/`hi` (`rows` x `width`), writing rank's `width/2` half directly as BF16.
void rms_norm_bf16_halves_kshard(const uint16_t* lo, const uint16_t* hi, const float* norm, int rows, int width,
                                 int rank, float eps, uint16_t* out_bf16, void* stream);

/// 2-GPU P2P reduction of sharded draft-head `MxScreenPartial` (16 bytes per rank) into identical `(out_id, out_prob)`
/// on both ranks over `sync`'s 4-slot ring. Graph-capture & PDL safe.
void tp_draft_screen_reduce(const void* local_partial, int32_t* out_id, float* out_prob,
                            const basalt::kernels::TpSync& sync, void* stream);

/// Device-side drawn-draft parameters for `tp_draft_screen_reduce_topk`, rewritten per drafter launch
/// (stream-ordered H2D before replay; graph-safe indirection).
struct TpDraftDrawParams {
    uint64_t seed = 0;
    float temperature = 1.0f;
    uint32_t pad = 0;
    uint64_t counter0 = 0;    ///< absolute token index chain step 0 produces (step j: counter0 + j)
    uint64_t launch_seq = 0;  ///< per-launch sequence: Philox counter = (launch_seq << 32) | token index
};

/// Drawn-draft variant over `MxScreenTopkPartial` (48 bytes per rank): same exchange and `(out_id, out_prob)`
/// (`out_prob` = top-1 confidence, as `tp_draft_screen_reduce`), then rank 0 tempers the merged candidates,
/// aggregates duplicate token ids, draws the draft (`kPhiloxDraft`), writes its `q_ids`/`q_p` row (4 slots,
/// −1/0 padding), and publishes the drawn id to rank 1 through a second two-sided epoch handshake before
/// either rank consumes it — both ranks write the same `out_id`. Graph-capture & PDL safe.
void tp_draft_screen_reduce_topk(const void* local_partial, int32_t* out_id, float* out_prob, int32_t* q_ids,
                                 float* q_p, const TpDraftDrawParams* params, int step,
                                 const basalt::kernels::TpSync& sync, void* stream);

/// SM-balanced TP=2 DeltaProduct prompt recurrence (bit-identical to `gdp_scan_prompt`, finer value-row blocking for
/// sharded head counts).
void gdp_scan_prompt_tp2(const float* conv, const float* ab, int64_t ld_ab, const float* state, float* state_out,
                         int rows, const GdpShape& s, float* out, void* stream);

/// Prefill stream_step reading split block-scaled INT8 halves (32-elem blocks: signed int8 codes [rows][W/2],
/// uint16_t BF16 scales [rows][W/64] passed as 16B-aligned uint8_t*).
void stream_step_fp8_halves(float* streams, const uint8_t* lo_codes, const uint8_t* lo_scales, const uint8_t* hi_codes,
                            const uint8_t* hi_scales, const float* write, const float* retain, float max_forget,
                            const StreamRead* reads, int n_reads, float eps, int rows, int width, void* stream);

/// RMSNorm over split block-scaled INT8 halves (`rows` x `width`), writing rank's `width/2` half directly as BF16.
void rms_norm_fp8_halves_kshard(const uint8_t* lo_codes, const uint8_t* lo_scales, const uint8_t* hi_codes,
                                const uint8_t* hi_scales, const float* norm, int rows, int width, int rank, float eps,
                                uint16_t* out_bf16, void* stream);

/// Fused gdp_conv_prep + gdp_gram for prompt slices (rows >= 1, conv == 4): computes causal depthwise conv + SiLU +
/// L2-norm for q/k, writes `out` (and optional `in_copy`), computes decay/betas and Gram inner products (k_i . k_j,
/// k_j . q) directly in registers/SMEM without re-reading `out` from HBM, and writes both `ab[0..heads*(1+n))` and
/// `ab[heads*(1+n) + h*16 .. +16)` identically to `gdp_conv_prep` followed by `gdp_gram`.
void gdp_conv_prep_gram_prompt(const float* proj, int64_t ld, const float* w, const float* state, int rows,
                               const GdpShape& s, float* out, float* in_copy, float* ab, int64_t ld_ab,
                               const float* a_log, const float* dt_bias, void* stream);

/// Fused gdp_gate_norm writing directly into MXFP8 activation planes `act` (E4M3 codes [rows][heads*kGdpV], then
/// UE8M0 per-32 scales at `((rows * heads * kGdpV + 15) & ~15)`), matching `gdp_gate_norm` followed by
/// `basalt::prefill::mxfp8::quantize_tokens` bit-for-bit.
void gdp_gate_norm_mxfp8(const float* x, const float* gate, int64_t ld, const float* w, float eps, int rows,
                         const GdpShape& s, void* act, void* stream);

/// Chunk-16 BF16 tensor-core WY DeltaProduct prompt scan: chunked WY reformulation of the N-step Householder
/// recurrence (~3e-3 relative state error vs FP64) using caller-owned device scratch (`scratch`, `scratch_bytes`) in
/// strips with zero internal allocations. Falls back to `gdp_scan_prompt_tp2` if `rows < 64`, `n != 3`, or `scratch`
/// is null / too small.
/// Scratch bytes for `gdp_scan_tc_prompt` holding `chunks` chunk-16 records across `s.heads`.
size_t gdp_scan_tc_prompt_strip_bytes(const GdpShape& s, int chunks);
/// True when `gdp_scan_tc_prompt` accepts the given strided FP32-`conv`, direct-`ab` (`gdp_gram` bypassed),
/// FP32-state call on the active device.
bool gdp_scan_tc_prompt_usable(const float* conv, int64_t ld, const float* ab, int64_t ld_ab, const float* state,
                               const float* state_out, int rows, const GdpShape& s, const float* out,
                               const void* scratch, size_t scratch_bytes);
/// Chunk-16 BF16 tensor-core WY DeltaProduct prompt scan reading strided FP32 `conv` and direct `ab` (no `gdp_gram`
/// needed). Returns true if launched, false (no launch) if `gdp_scan_tc_prompt_usable` fails.
bool gdp_scan_tc_prompt(const float* conv, int64_t ld, const float* ab, int64_t ld_ab, const float* state,
                        float* state_out, int rows, const GdpShape& s, float* out, void* stream, void* scratch,
                        size_t scratch_bytes);
void gdp_scan_tc_tp2(const float* conv, const float* ab, int64_t ld_ab, const float* state, float* state_out,
                     int rows, const GdpShape& s, float* out, void* stream, void* scratch = nullptr,
                     size_t scratch_bytes = 0);

}  // namespace basalt::models::mistral5
