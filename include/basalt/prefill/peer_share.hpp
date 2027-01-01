// include/basalt/prefill/peer_share.hpp - multi-GPU: a second card's share of a prompt chunk's routed experts.
//
// Once a layer the main card writes the layer's activations in the products' format into mapped host memory (one small
// kernel; the rest of its part is copies). The second card stages each group of experts (copies of their blobs from its
// own slots or from pinned host memory over its own link, or the caller's own staging), runs each launch's products and
// sends the result rows back, which the main card lays into one contiguous block of the caller's rows. Every call is
// asynchronous: the main card's own experts run while the second card works, and only `join` makes a main stream wait.
// Model-agnostic: the formats, the blobs, the staging and the step between the two products come from the caller.
#pragma once

#include <cstddef>
#include <algorithm>
#include <cstdint>
#include <functional>
#include <memory>
#include <string>
#include <vector>

namespace basalt::prefill {

class PeerShare {
public:
    static constexpr int kMaxBufs = 3;         ///< the most launch output buffer sets
    static constexpr int kMaxStageBufs = 32;   ///< the most expert staging buffers in flight

    struct Dims {
        int64_t n_embd = 0, n_ff = 0;   ///< a routed expert's [2 n_ff, n_embd] gate/up and [n_embd, n_ff] down
        size_t group_bytes = 0;        ///< a staged group's buffer
        size_t act_bytes = 0;          ///< a layer's activations in q8_1, for max_tokens tokens
        int max_tokens = 0;            ///< tokens of the longest chunk
        int64_t max_rows = 0;          ///< rows a layer may send: the chunk's tokens times the routed experts per token
        int n_expert = 0;              ///< experts per layer
        int launch_experts = 6;        ///< experts staged together, the most one launch covers
        int stage_experts = 0;         ///< RAM experts per staging buffer when zero-copy is used (0: launch_experts)
        int64_t launch_rows = 1024;    ///< rows of one launch; a group with more takes several
        int stage_bufs = 2;            ///< groups staged at once (1 to kMaxStageBufs)
        int bufs = kMaxBufs;           ///< launches in flight (2 or 3)
        bool fused_act = false;        ///< omit pre-allocated FP32 `h` buffer (allocate lazily only if `!Layer::act_quant`)
        bool reduce_primary = false;   ///< pre-allocate only `out[0]` on peer (allocate `out[1..]` lazily only when `!use_reduce`)
        int reduce_tokens = 0;         ///< pre-allocate [reduce_tokens, n_embd] FP32 reduction buffer in `open` (fixed; off with `reduce_primary`)
        size_t peer_reserve_bytes = 0; ///< peer VRAM kept free during dynamic staging and optional fallback growth
        size_t act_row_bytes = 0;      ///< non-zero: contiguous activation row bytes (replaces strided q8_1 rows)
        bool custom_products = false;  ///< true: omit MMQ scratch (`xq`/`gu`/`h`/`hq`) and allocate BF16/FP16 `h_scratch` for `Layer::custom_products`
    };
    /// Device bytes on each card, and pinned host bytes, `open` takes.
    static uint64_t main_bytes(const Dims& d);
    static uint64_t peer_bytes(const Dims& d);
    static uint64_t host_bytes(const Dims& d);

    PeerShare();
    ~PeerShare();
    PeerShare(const PeerShare&) = delete;
    PeerShare& operator=(const PeerShare&) = delete;

    bool open(int main_device, int peer_device, const Dims& d, std::string& err);
    const Dims& dims() const;

    /// One launch as the caller's steps see it (second card).
    struct Launch {
        const uint8_t* stage = nullptr;           ///< the group's staged buffer
        int q0 = 0, n = 0;                        ///< the launch's first expert in the group, and how many
        const int32_t* tok = nullptr;             ///< device: the token of each of the launch's rows
        const int32_t* bounds = nullptr;          ///< device: n + 1 row bounds, relative to the launch's first row
        int64_t rows = 0, max_rows = 0;           ///< its rows, and the most one expert has
        const void* act = nullptr;                ///< the layer's activations (second card)
        int n_tokens = 0;
        float* out = nullptr;                     ///< rows x n_embd results
        const void* const* w_ptrs = nullptr;      ///< zero-copy blob pointers for this launch's experts (second card)
        const int32_t* ident = nullptr;           ///< device iota [0..launch_rows-1]; `ident + n` holds `n`
        void* scratch = nullptr;                  ///< peer-side custom_products scratch ([launch_rows][n_ff] uint16_t)
    };
    /// One layer's formats and steps. The MMQ products read expert q of a launch's group at stage + q gu_stride (gate/up)
    /// and stage + down_off + q d_stride (down).  A layer whose up rows have their own type (`up_type` >= 0, not
    /// gu_type) runs a gate product and an up product, the up rows at `up_at` in each gate/up slot.
    struct Layer {
        int gu_type = -1, d_type = -1;
        int up_type = -1;
        size_t up_at = 0;
        size_t blob_bytes = 0, stride = 0;        ///< staging by copies: blob i of a group at stage + i stride
        size_t gu_stride = 0, down_off = 0, d_stride = 0;
        /// Zero-copy weight-tail copy: when non-zero, `point_group` copies 16 bytes from `blob + tail_off` into
        /// `stage + tail_at + 16 * q` so `act` can read per-expert scales without copying the weight matrices.
        /// Callers that also stage host blobs (`!on_peer`) into `stage` must place `tail_at` past the staged blobs.
        size_t tail_off = 0, tail_at = 0;
        /// Peer-resident blobs can be read in place via Product::w_ptrs without a device-to-device copy when `stage` is
        /// empty (with optional per-expert scale tails copied via `tail_off`/`tail_at`).
        bool zero_copy = false;
        /// Second card: a group's blobs into its staged buffer; empty: copies of blob_bytes each.
        std::function<void(const std::vector<std::pair<const uint8_t*, bool>>& blobs, uint8_t* stage, void* stream)> stage;
        /// The step between the MMQ products: gu [rows][2 n_ff] -> h [rows][n_ff].
        std::function<void(const float* gu, float* h, const Launch& l, void* stream)> act;
        /// Optional fused step between the MMQ products: gu [rows][2 n_ff] -> hq (q8_1 for d_type).
        /// When set, replaces `act` + `mmq::quantize`.
        std::function<void(const float* gu, void* hq, const Launch& l, void* stream)> act_quant;
        /// Optional main-card activation packer for contiguous `Dims::act_row_bytes`: x [rows][n_embd] -> dst.
        std::function<void(const float* x, int rows, void* dst, void* stream)> prep_act;
        /// Optional peer-card custom product launcher (replaces MMQ gate/up + act + down when set; returns false on error).
        std::function<bool(const Launch& l, void* stream)> custom_products;
    };
    /// An expert (or a piece of one) the second card computes: its blob on the second card, or in pinned portable host
    /// memory; its row i reads row tok[i] of x (it may have none). `group`: it starts a new group, and so a new launch.
    struct Expert {
        const uint8_t* blob = nullptr;
        bool on_peer = false;
        const int32_t* tok = nullptr;
        const int32_t* pair = nullptr;            ///< optional: index into Reduce::w_main for each of the expert's n rows
        int n = 0;
        bool group = false;
    };
    /// Optional peer-side FP32 weighted-sum reduction: when `acc_dst` and `w_main` are set, the second card has headroom
    /// for a temporary [n_tokens, n_embd] accumulator, and the layer sends more than `n_tokens` rows, `run` accumulates
    /// each expert's weighted rows on the second card and transfers only the reduced [n_tokens, n_embd] sum into `acc_dst`,
    /// setting `active = true`. Tokens within each Expert must be unique.
    struct Reduce {
        const float* w_main = nullptr;            ///< main card: routing weights indexed by Expert::pair
        int64_t w_count = 0;                      ///< floats in w_main (<= Dims::max_rows)
        float* acc_dst = nullptr;                 ///< main card: [n_tokens, n_embd] reduced sum destination
        bool active = false;                      ///< out: true when this run uses peer-side reduction
    };
    /// Whether the second card currently has free headroom for a temporary [n_tokens, n_embd] FP32 reduction buffer.
    bool can_reduce(int n_tokens) const;
    /// Maximum experts `prepare` can stage ahead across all staging buffers (`stage_bufs * stage_experts`).
    /// When `n_tokens > 0`, estimates the staging capacity available at that chunk size (including on-demand buffers).
    int stage_capacity(int n_tokens = 0) const;
    /// Frees any temporary peer-side reduction buffer so idle / decode paths retain full free VRAM.
    void release_reduce();
    /// Starts staging the first groups of the next `run`, whose experts (in that order) are known before its routing:
    /// their copies go on while the main card reads the layer's attention. `run` then takes the same experts, in order.
    void prepare(const Layer& L, const std::vector<Expert>& experts);
    /// Starts one layer: x [n_tokens][n_embd] (main card) is ready on `main_stream` (or on `input_ready_event` when
    /// provided, allowing overlap with subsequent work on `main_stream` that does not modify x, w_main, or dst); the
    /// experts' rows, in order, land in the consecutive rows of `dst` (main card, n_embd floats a row), or in
    /// `reduce->acc_dst` when peer reduction activates. False only on a bad argument.
    bool run(const Layer& L, const float* x, int n_tokens, const std::vector<Expert>& experts, float* dst, void* main_stream,
             std::string& err, Reduce* reduce = nullptr, void* input_ready_event = nullptr);
    /// `stream` (main card) waits for the rows of the last `run`. The host waits only until the second card's calls are
    /// issued (a thread of its own issues them). False when one of them failed.
    bool join(void* stream, std::string& err);
    /// Main-card event recorded when the last `run`'s return transfer into main-card memory completes (opaque cudaEvent_t).
    void* done_event() const;
    /// True when verified P2P transfers are active (bidirectional for custom_products, main-to-peer otherwise).
    bool p2p_active() const;

private:
    struct Impl;
    std::unique_ptr<Impl> m_;
};

/// Multiply-adds an SM retires per cycle in the MMQ expert products (measured on the architecture Basalt targets): with
/// a card's SM count and clock it prices that card's rows.
constexpr double kMmqMacsPerSmCycle = 128;

/// The split of one layer's experts between the cards that the bus and the products price lowest, counted from the
/// layer's routing: each card's time is the longer of its link's bytes and its products' rows, at the given rates. The
/// main card's link reads ahead across layers, so `lead` seconds of its bytes (the layer's work before its routing) are
/// already in when the routing is known; the second card's start then.
struct ShareRates {
    double link0 = 0, link1 = 0;   ///< host-to-device bytes per second of the main card's and the second card's links
    double rows0 = 0, rows1 = 0;   ///< (token, slot) rows per second each card's products run for this layer's formats
    double sm_hz0 = 0;             ///< the main card's SMs x clock, which prices its work before the routing
};
/// A card's usable link: the driver-reported rate when present, else the
/// measured host<->device copy rate. Cards the driver reports no link for
/// (integrated GPUs) must be resolved this way for every device, before
/// either direction of a pair is assigned: resolving only the peer leaves
/// the other direction at 0 whenever the integrated card is the main one,
/// and the planner rejects either zero link.
inline double resolve_link(double reported, double measured) {
    return reported > 0.0 ? reported : measured;
}
/// One layer's rates from two cards' links and clocks and the geometry: `link0`/`link1` and the main card's
/// `sm_hz0` pass through; each card's products run `sm_hz * kMmqMacsPerSmCycle / (3.0 * n_embd * n_ff)` rows (a row of a
/// layer's products is three matrices of `n_embd x n_ff` multiply-adds).
inline ShareRates share_rates(double link0, double sm_hz0, double link1, double sm_hz1, int64_t n_embd, int64_t n_ff,
                              double rows0_cal = 0.0, double rows1_cal = 0.0) {
    ShareRates r;
    r.link0 = link0;
    r.link1 = link1;
    r.sm_hz0 = sm_hz0;
    const double macs = 3.0 * (double) n_embd * (double) n_ff;
    // Calibrated (measured on the card) rows/sec win over the SM x clock
    // model when available; the model stays the fallback.
    r.rows0 = rows0_cal > 0.0 ? rows0_cal : sm_hz0 * kMmqMacsPerSmCycle / macs;
    r.rows1 = rows1_cal > 0.0 ? rows1_cal : sm_hz1 * kMmqMacsPerSmCycle / macs;
    return r;
}
/// The rates with the main card's products on a kernel that retires `macs` multiply-adds per SM-cycle in place of MMQ's.
inline ShareRates main_kernel_rates(ShareRates r, double macs) {
    r.rows0 *= macs / kMmqMacsPerSmCycle;
    return r;
}
/// `ram_rows[i]`: the rows of the i-th expert from pinned host memory that the second card may take, in the order it
/// takes them; `main_rows`, `main_bytes`: the rows and bus bytes the main card has anyway; `peer_rows`: the rows of the
/// second card's own experts. `blob`: an expert's bytes. `in_row`, `out_row`: bytes per input and return row.
/// `lead`: the main card's head start. `peer_blob`: bytes per expert charged to the second card. Negative means `blob`.
/// `act_bytes`: when non-negative, charges `min(act_bytes, p_rows * in_row)` on both links before the second card's
/// products and remaining transfers. Negative keeps per-row accounting.
/// `out_cap_bytes`: when non-negative, caps the return bytes. With activation accounting, any such cap puts the return
/// after staging and products by default.
/// `peer_lead`: seconds of the second card's link spent pre-staging experts before routing (capped by its staging ring).
/// `add_return`: with activation accounting, puts the return after staging and products only when the cap saves bytes.
/// Otherwise it adds the remaining staging and return times on the second card's link, and allows at least the main card's
/// receive time and the second card's product time.
struct SharePlan {
    int take = 0;               ///< the winning `k` (rows taken from the front of `ram_rows`)
    double best_seconds = 0;    ///< the minimum of the layer's time over all `k`
    double none_seconds = 0;    ///< the `k = N` corner's time (the only no-arena future)
};
inline SharePlan peer_plan(const ShareRates& r, const std::vector<int64_t>& ram_rows, int64_t main_rows, double main_bytes,
                           int64_t peer_rows, double blob, double in_row, double out_row, double lead = 0,
                           double peer_blob = -1.0, double act_bytes = -1.0, double out_cap_bytes = -1.0,
                           double peer_lead = 0.0, bool add_return = false) {
    // Non-positive rates: nothing is taken and no `t` is computed, so every field is 0 - including `none_seconds`,
    // which would be the `k = N` corner's time had the loop run.
    if (r.link0 <= 0 || r.link1 <= 0 || r.rows0 <= 0 || r.rows1 <= 0) return {0, 0, 0};
    int64_t all = 0;
    for (int64_t n : ram_rows) all += n;
    const size_t N = ram_rows.size();
    int best = 0;
    double best_t = 0;
    double none_t = 0;
    int64_t taken = 0;
    const double p_blob = peer_blob < 0.0 ? blob : peer_blob;
    const double p_lead = peer_lead > 0.0 ? peer_lead : 0.0;
    for (size_t k = 0; k <= N; ++k) {
        if (k > 0) taken += ram_rows[k - 1];
        const int64_t p_rows = peer_rows + taken, m_rows = main_rows + (all - taken);
        const double ret_bytes =
            out_cap_bytes >= 0.0 ? std::min(out_cap_bytes, (double) p_rows * out_row) : (double) p_rows * out_row;
        const double m_bytes = main_bytes + (double) (N - k) * blob + ret_bytes;
        double t_peer = 0.0;
        if (act_bytes >= 0.0) {
            if (p_rows > 0) {
                const double in_b = std::min(act_bytes, (double) p_rows * in_row);
                const double t_in = in_b / r.link0 + in_b / r.link1;
                const double p_link = std::max(0.0, (double) k * p_blob / r.link1 - p_lead);
                const bool reduced = out_cap_bytes >= 0.0 && (!add_return || (double) p_rows * out_row > out_cap_bytes);
                if (reduced) {
                    const double t_ret = ret_bytes / std::min(r.link0, r.link1);
                    t_peer = t_in + std::max(p_link, (double) p_rows / r.rows1) + t_ret;
                } else if (add_return) {
                    t_peer = t_in + std::max({(double) p_rows / r.rows1, p_link + ret_bytes / r.link1, ret_bytes / r.link0});
                } else {
                    const double p_bytes = std::max(p_link * r.link1, ret_bytes);
                    t_peer = t_in + std::max(p_bytes / r.link1, (double) p_rows / r.rows1);
                }
            }
        } else {
            const double p_bytes = std::max(0.0, (double) k * p_blob - p_lead * r.link1) + (double) p_rows * in_row + ret_bytes;
            t_peer = std::max(p_bytes / r.link1, (double) p_rows / r.rows1);
        }
        const double t = std::max(std::max(m_bytes / r.link0 - lead, (double) m_rows / r.rows0), t_peer);
        if (k == 0 || t < best_t) {
            best_t = t;
            best = (int) k;
        }
        if (k == N) none_t = t;
    }
    return {best, best_t, none_t};
}

/// The winning `k` of `peer_plan` - the second card's share of the layer's RAM experts, from the front.
inline int peer_take(const ShareRates& r, const std::vector<int64_t>& ram_rows, int64_t main_rows, double main_bytes,
                     int64_t peer_rows, double blob, double in_row, double out_row, double lead = 0, double peer_blob = -1.0,
                     double act_bytes = -1.0, double out_cap_bytes = -1.0, double peer_lead = 0.0,
                     bool add_return = false) {
    return peer_plan(r, ram_rows, main_rows, main_bytes, peer_rows, blob, in_row, out_row, lead, peer_blob, act_bytes,
                     out_cap_bytes, peer_lead, add_return)
        .take;
}

}  // namespace basalt::prefill
