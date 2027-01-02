// src/models/inkling2/prompt_internal.hpp - the prompt path of an Inkling 2 session. A read of more rows than a decode window runs in
// chunks of up to kPromptChunk rows (kWidePromptChunk for a long read with room for it), each one forward through the visits of
// walk.hpp over chunk-wide row buffers: the Q8_0 projections and the experts are MMQ products on the int8 tensor cores (the
// experts grouped by expert and read in place), the router's scores and the loop controllers' products run on the tf32 tensor
// cores, the attention flash style over the caches (kernels/attn_prompt.cu), the rest are the decode forward's kernels over all
// the rows. A chunk leaves the caches as the decode forward leaves them: a full visit's cells, a sliding-window visit's ring
// (the chunk's keys are staged, then its last positions moved in) and the convolution rings' last kConvRing positions.
#pragma once

#include "models/inkling2/prompt.hpp"

#include "basalt/core/progress.hpp"
#include "basalt/core/vmm.hpp"
#include "basalt/kernels/dense_ops.hpp"
#include "basalt/kernels/expert_plan.hpp"
#include "basalt/kernels/iq_kernels.hpp"
#include "basalt/kernels/router.hpp"
#include "basalt/kernels/row_norm.hpp"
#include "basalt/log.hpp"
#include "basalt/model/beside.hpp"
#include "basalt/models/inkling2/kernels.hpp"
#include "basalt/models/inkling2/prompt_kernels.hpp"
#include "basalt/prefill/moe_fp4.hpp"
#include "basalt/prefill/moe_mxfp8.hpp"
#include "basalt/prefill/q8_gemm.hpp"
#include "basalt/prefill/moe_mmq.hpp"
#include "models/inkling2/dspark.hpp"
#include "models/inkling2/peer_prefill_arena.hpp"
#include "models/inkling2/walk.hpp"
#include "models/inkling2/wide_chunk.hpp"

#include <cuda_runtime.h>

#include <algorithm>
#include <cmath>
#include <stdexcept>
#include <utility>

namespace basalt::models::inkling2 {

namespace prompt_detail {

namespace bk = basalt::kernels;
namespace mmq = basalt::prefill::mmq;
namespace fp4 = basalt::prefill::fp4;
namespace mxfp8 = basalt::prefill::mxfp8;
namespace q8 = basalt::prefill::q8;

constexpr int kTypeBF16 = 30;
constexpr int kTypeNvfp4 = 40;
constexpr int kTypeMxfp8 = 46;
constexpr int kOut = kHeads * kHeadDim;    // the attention output's width
constexpr uint64_t kMmqSpare = 32ull << 20;   // MMQ's stream-k fixup pool
constexpr int kRoutedRows = 1024;          // a chunk of at most this many rows stages only the RAM experts it routes to
constexpr size_t kBesideSteps = 4;         // a chunk read beside decode windows takes the step budget every this many visits

// One allocation carved into the chunk's buffers; with no base it only counts, so the sizing and the allocation agree.
struct Carve {
    uint8_t* base = nullptr;
    size_t at = 0;
    template <class T> T* take(size_t n) {
        at = (at + 255) & ~(size_t) 255;
        T* p = base ? reinterpret_cast<T*>(base + at) : nullptr;
        at += n * sizeof(T);
        return p;
    }
};

// The chunk-wide buffers. The arena holds the attention's buffers, then (over them, once they are spent) the experts':
// msg, mix, pair, hid and nrm keep their places into the MLP's input, the experts' rows start at the arena's base.
struct Bufs {
    float* role[kBufs] = {};
    float* resid = nullptr;
    float *msg = nullptr, *mix = nullptr, *hid = nullptr, *nrm = nullptr;
    float *yq = nullptr, *yk = nullptr, *yv = nullptr, *q = nullptr, *r = nullptr, *sink = nullptr, *attn = nullptr, *o = nullptr;
    void* xq = nullptr;          // the experts' q8_1 rows (their input, then H)
    void *a4h = nullptr, *a4x = nullptr;   // NVFP4 experts (inside xq): H's FP4 tiles, the input's FP4 token planes
    float *gsh = nullptr, *gsx = nullptr;  // their token scales
    int32_t *tile_off = nullptr, *blk_off = nullptr;
    float *gu = nullptr, *h = nullptr, *moe = nullptr;   // gu also holds the experts' outputs, h the sum
    void* xqd = nullptr;         // a dense product's q8_1 rows
    float* rlog = nullptr;
    float* rw = nullptr;
    int32_t *ids = nullptr, *bounds = nullptr, *tok = nullptr, *dst = nullptr, *exp = nullptr;
    void* sort_scr = nullptr;
    void *k_stage = nullptr, *v_stage = nullptr;
    float* tap = nullptr;        // DSpark prompt tap [4][chunk][E], carved inside the lane's arena (before ident)
    int32_t *pos = nullptr, *tokd = nullptr, *ident = nullptr, *dbounds = nullptr;
};

void carve(Carve& c, Bufs& b, const Geometry& g, int chunk, bool has_tap = false);

// One card's side of the prompt path: its chunk buffers, products and stream (the first card's: the reading session's).
struct Lane {
    int device = 0;
    int cc_major = 0;
    Bufs b;
    void* mem = nullptr;
    mmq::Context mmq;
    cudaStream_t stream = nullptr;
    cudaEvent_t hand = nullptr;   // behind the card's half of a crossing
    // a spill's card: the staging's copies run on `copy` while the visit before computes; `freed` follows the last spilled
    // visit's products over the staging, `staged` the next one's copies
    cudaStream_t copy = nullptr;
    cudaEvent_t freed = nullptr, staged = nullptr;
};

}  // namespace prompt_detail
using namespace prompt_detail;

class Prompt final : public PromptRunner {
public:
    Prompt(InklingModel& m, cudaStream_t s) : m_(m), g_(m.geo()) { lane_[0].stream = s; }
    // prompt.cpp
    ~Prompt() override;
    bool init(std::string& err);
    bool open_peer_lane();
    bool arena_take(const LayerWeights& w, int l, int pairs, int& take, std::vector<int32_t>& main_table, PeerTable& peer_table);

    // A long read's wider chunk: on the first card alone, with the card's copies to make room from.
    bool wide_possible() const {
        return m_.copies() && m_.cards() == 1 && m_.peer_device() < 0 && core::vmm::supported();
    }
    void carve_lane();

    // A read of more than kPromptChunk rows takes kWidePromptChunk-row chunks when the card's copies make room for the rest
    // of the arena (including the wider drafter tap inside wide_va_). Before the first chunk, after the prompt loan came back;
    // false leaves the read at kPromptChunk rows.
    struct WideOps {
        Prompt& p;
        bool short_ = false;   // the card had less free memory than counted
        Take take(uint64_t bytes) { return p.m_.take_room(bytes); }
        bool give(uint64_t bytes) { return p.m_.give_room(bytes); }
        WideStep map() {
            bool out_of_memory = false;
            p.wide_h_ = core::vmm::map(p.wide_va_ + p.narrow_bytes_, p.wide_bytes_ - p.narrow_bytes_, &out_of_memory);
            if (p.wide_h_) return WideStep::Done;
            cudaGetLastError();
            short_ = out_of_memory;
            return out_of_memory ? WideStep::Short : WideStep::Broken;
        }
        bool unmap() {
            if (!core::vmm::unmap(p.wide_va_ + p.narrow_bytes_, p.wide_bytes_ - p.narrow_bytes_, p.wide_h_)) return false;
            p.wide_h_ = 0;
            return true;
        }
        WideStep tap_on() { return WideStep::Done; }
        bool tap_off() { return true; }
    };
    WideOpen widen(int n);
    bool narrow(bool drained) noexcept;
    static void quiet_error(const char* what) noexcept;
    bool init_lane(std::string& err);
    model::Result read(const model::PrefillRequest& r, std::vector<int32_t>& hist, const std::vector<VisitCache>& caches,
                       DsparkHook& dspark, void* stream, const Prepare& prepare) override;
    model::Result read_rows(const float* rows, int n, int64_t pos, int32_t pad, std::vector<int32_t>& hist,
                            const std::vector<VisitCache>& caches, DsparkHook& dspark, void* stream,
                            const Prepare& prepare) override;

private:
    // The second lane: the layer split's card, or gpu-mode peer's, which runs its experts' pairs of every layer that has some.
    int lanes() const { return m_.cards() > 1 ? 2 : (peer_lane_open_ ? 2 : 1); }
    int lane_device(int i) const { return i == 0 ? m_.card_device(0) : m_.cards() > 1 ? m_.card_device(1) : m_.peer_device(); }
    bool lane_runs(int l) const { return m_.cards() > 1 ? m_.card_of(l) == cur_ : cur_ == 0 || m_.peer_n(l) > 0; }
    Lane& lane() { return lane_[cur_]; }
    Bufs& b() { return lane_[cur_].b; }
    cudaStream_t strm() const { return lane_[cur_].stream; }
    float* buf(Buf x) { return b().role[(int) x]; }
    void bind(const std::vector<VisitCache>& caches, DsparkHook& dspark, void* stream);
    void cross(int from, const Segment& sg, int rows);
    void tap_across(int t, const float* rows_dev, int rows);
    model::Result run(const int32_t* tokens, const float* emb, int n, int64_t pos, const model::PrefillRequest& r,
                      std::vector<int32_t>& hist, int32_t pad, const Prepare& prepare);
    bool drain() noexcept;
    bool ok(cudaError_t e);
    bool chunk(const int32_t* tokens, const float* emb, int rows, int64_t pos0, std::string& err);

    // x (rows of `cols` values) as MMQ's q8_1 rows for products of `type`
    void quant(const float* x, int cols, int rows, int type) { mmq::quantize(x, nullptr, b().xqd, type, cols, cols, rows, strm()); }
    void controller(const LayerWeights& w, int st, const float* dest, const float* msg, int rows, float* out);
    void messages(const Step& s, const LayerWeights& w, int rows);
    // prompt_layer.cpp
    bool layer(const Step& s, int rows, int64_t pos0);
    bool experts(const LayerWeights& w, int l, int rows);
    int peer_send(const LayerWeights& w, int l, int rows, const int32_t* plan_table, const PeerTable& peer_table);
    void peer_join(int n);
    bool local_experts(const LayerWeights& w, int n, int rows);
    bool stage_ahead(int si);
    // Before a spilled visit's first product over the staging: on the copy stream's chunk, it waits for the copies, so the
    // sort and the activations' rounding before it run under them.
    bool staged_ready(const LayerWeights& w) { return !ahead_ || !w.slot_map || ok(cudaStreamWaitEvent(strm(), lane().staged, 0)); }
    bool staging_read();
    std::string staging_failed();
    const uint8_t* routed(int pairs);

    // The NVFP4 experts on the FP4 block-scaled tensor cores, the weights read once a tile in place: each activation row
    // as two FP4 terms (its rounding and the rounding of the rest, E4M3 scales per 16 under one token scale, about 8 bits;
    // one FP4 term costs KLD 0.0025 -> 0.0041), both through each weight fragment on one fp32 chain. Gate/up from the token
    // planes into H as the softcapped SwiGLU, H rounded per expert tile, then down into the pairs' rows.
    bool fp4_shape() const { return g_.n_embd == 2304 && g_.n_ff_exp == 1152 && g_.n_expert <= 1024; }
    bool mxfp8_shape() const { return g_.n_embd % 128 == 0 && g_.n_ff_exp % 128 == 0 && g_.n_expert <= 1024; }
    bool experts_mxfp8(const LayerWeights& w, int n, int rows);
    bool experts_fp4(const LayerWeights& w, int n, int rows);

    InklingModel& m_;
    const Geometry& g_;
    int chunk_ = kPromptChunk;   // rows of one chunk forward
    bool beside_ = false;        // the read runs beside decode windows: paced, its staging from RAM
    // the first card's arena when a long read may widen its chunk: the range, its two backings, the wide read's tap
    uint8_t* wide_va_ = nullptr;
    uint64_t narrow_bytes_ = 0, wide_bytes_ = 0;
    unsigned long long narrow_h_ = 0, wide_h_ = 0;
    bool wide_short_ = false;
    bool drained_ = false;   // the last failed read's streams were run out (drain)
    bool recarve_ = false;   // a narrowed wide read deferred carving the narrow buffers until the next narrow read
    WideOps wide_ops_{*this};
    WideChunk<WideOps> wide_{wide_ops_};
    const std::vector<VisitCache>* vc_ = nullptr;   // the reading session's caches, drafter and stream
    DsparkHook* ds_ = nullptr;
    Walk walk_;
    std::vector<Segment> segs_;   // the walk's runs of visits on each card (walk.hpp split_walk)
    Lane lane_[2];                // each card's buffers, products and stream
    int cur_ = 0;                 // the card the launches go to
    float* px_nrm_ = nullptr, *px_rw_ = nullptr, *px_out_ = nullptr;   // gpu-mode peer: page-locked rows, weights and sums crossing
    int32_t* px_ids_ = nullptr, *px_cnt_ = nullptr, *row_ix_ = nullptr;   // and the rows sent: their count (page-locked), their rows
    bool peer_lane_open_ = false;      // the second lane (the gpu-mode peer's) is open: opened on the first non-zero take
    bool run_from_arena_ = false;       // the lane could not open: this read runs on the peer prefill arena
    bool peer_sm120_ = true;            // whether the gpu-mode peer card supports sm_120 FP4/MXFP8 prefill kernels
    std::string lane_open_why_;         // the lane's real failure reason, for the read's error line
    std::string fail_why_;            // the layer's honest failure reason, for the read's error line
    int32_t* arena_ids_ = nullptr;    // page-locked: an arena-filled layer's pairs' real expert ids, read back for the take
    int32_t* arena_main_dev_ = nullptr;   // main card: the take-aware main table, uploaded for an interior take
    int32_t* arena_peer_dev_ = nullptr;   // second card: the take-aware peer table, uploaded for an interior take
    float* hand_ = nullptr;       // the layer split: page-locked slots of a chunk's rows crossing between the cards
    int tap_slot0_ = 0;           // the first drafter tap's slot (fallback when peer is off)
    bool peer_ = false;           // verified peer access between card 0 and card 1
    bool same_dev_ = false;       // both cards of the split share one CUDA device
    cudaEvent_t done_[2] = {};
    cudaEvent_t pace_[2] = {};        // a paced chunk's last two slices
    cudaStream_t beside_stream_ = nullptr;   // lowest-priority stream for reads beside decode windows
    int32_t* routed_ids_ = nullptr;   // page-locked: a short chunk's pairs' expert ids, as the router chose them
    std::vector<uint8_t> routed_;     // [slot] whether a pair of the chunk routes to it
    std::vector<int> next_spill_;     // [step] the next step whose layer has RAM experts (-1: none)
    int first_spill_ = -1;            // the first such step
    int step_ = 0;                    // the step being queued
    bool ahead_ = false;              // this chunk stages on the copy stream (stage_ahead)
    bool next_long_ = false;          // the read's next chunk stages on the copy stream too
    bool prestaged_ = false;          // the chunk before staged this chunk's first spilled visit
    cudaError_t fail_ = cudaSuccess;  // the read's first failing call (ok)
};

}  // namespace basalt::models::inkling2
