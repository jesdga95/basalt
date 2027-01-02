// src/models/inkling2/prompt.cpp - the prompt path of an Inkling 2 session: setup, the card lanes, the chunk loop and the cross-card steps.
#include "basalt/core/card_link.hpp"
#include "models/inkling2/prompt_internal.hpp"
#include "basalt/core/cuda_error.hpp"

namespace basalt::models::inkling2 {

namespace prompt_detail {

void carve(Carve& c, Bufs& b, const Geometry& g, int chunk, bool has_tap) {
    const size_t E = (size_t) g.n_embd, R = (size_t) chunk, P = R * (size_t) g.n_used;
    for (float*& p : b.role) p = c.take<float>(R * E);
    b.resid = c.take<float>(R * E);
    // the attention's buffers
    const size_t arena = c.at;
    b.msg = c.take<float>(4 * R * E);
    b.mix = c.take<float>(3 * R * E);
    b.hid = c.take<float>(R * (size_t) g.gate_rank);
    b.nrm = c.take<float>(3 * R * E);
    b.yq = c.take<float>(R * kProjQ);
    b.yk = c.take<float>(R * kProjKV);
    b.yv = c.take<float>(R * kProjKV);
    b.q = c.take<float>(R * kOut);
    b.r = c.take<float>(R * kHeads * kRel);
    b.sink = c.take<float>(R * kHeads);
    b.attn = c.take<float>(R * kOut);
    b.o = c.take<float>(R * E);
    const size_t end_a = c.at;
    // the experts' buffers, from the arena's base: the MLP's input (mix, its controller, nrm) is read before any is written
    Carve x = c;
    x.at = arena;
    b.xq = x.take<uint8_t>(mmq::q8_bytes((int64_t) P, (int64_t) E));
    b.gu = x.take<float>(P * 2 * (size_t) g.n_ff_exp);
    b.h = x.take<float>(P * (size_t) g.n_ff_exp);
    b.moe = b.h;
    // the NVFP4 experts' FP4 planes take xq's place (an NVFP4 layer has no q8_1 rows)
    const size_t a4h = fp4::a4_bytes((int64_t) P, 2 * g.n_ff_exp, (int) g.n_expert), a4x = fp4::token_bytes((int64_t) R, 2 * (int64_t) E);
    if (a4h + 256 + a4x > mmq::q8_bytes((int64_t) P, (int64_t) E)) throw std::logic_error("inkling2 prompt: the FP4 planes outgrow xq");
    b.a4h = b.xq;
    b.a4x = b.xq ? (uint8_t*) b.xq + ((a4h + 255) & ~(size_t) 255) : nullptr;
    // the experts' input rows are rounded from nrm while it is read, so they end before it
    if (c.base && (uint8_t*) b.xq + mmq::q8_bytes((int64_t) P, (int64_t) E) > (uint8_t*) b.nrm)
        throw std::logic_error("inkling2 prompt: the experts' input rows overlap the MLP's normed rows");
    c.at = std::max(end_a, x.at);
    b.xqd = c.take<uint8_t>(std::max(mmq::q8_bytes((int64_t) R, std::max<int64_t>((int64_t) E, kOut)), q8::act_bytes((int64_t) R, std::max<int64_t>((int64_t) E, kOut))));
    b.rlog = c.take<float>(R * (size_t) g.n_expert);
    b.rw = c.take<float>(P);
    b.ids = c.take<int32_t>(P);
    b.bounds = c.take<int32_t>((size_t) g.n_expert + 1);
    b.tok = c.take<int32_t>(P);
    b.dst = c.take<int32_t>(P);
    b.exp = c.take<int32_t>(P);
    b.sort_scr = c.take<uint8_t>(bk::moe_sort_scratch((int) P, g.n_expert));
    const size_t row_bytes = (size_t) std::max(std::max(kv_cache_row_bytes(false, false), kv_cache_row_bytes(false, false, true)),
                                               std::max(kv_cache_row_bytes(true, false), kv_cache_row_bytes(false, true)));
    const size_t stage = (size_t) kKvHeads * R * row_bytes;   // staging must fit the widest cache format
    b.k_stage = c.take<uint8_t>(stage);
    b.v_stage = c.take<uint8_t>(stage);
    b.tap = has_tap ? c.take<float>(4 * R * E) : nullptr;
    b.pos = c.take<int32_t>(R);
    b.tokd = c.take<int32_t>(R);
    b.ident = c.take<int32_t>(P);
    b.dbounds = c.take<int32_t>(2);
    b.gsh = c.take<float>(fp4::scale_count((int64_t) P, (int) g.n_expert));
    b.gsx = c.take<float>(R);
    b.tile_off = c.take<int32_t>((size_t) g.n_expert + 1);
    b.blk_off = c.take<int32_t>((size_t) g.n_expert + 1);
}

}  // namespace prompt_detail

Prompt::~Prompt() {   // every read synced its streams before it returned
    // the copies decode keeps in the arena go back to RAM; an upload into it that may still run keeps the arena
    if (m_.has_spill() && m_.cards() == 1 && !m_.set_prompt_arena(nullptr, 0)) return;
    for (cudaEvent_t& e : done_)
        if (e) cudaEventDestroy(e);
    for (int i = 1; i >= 0; --i) {   // both lanes: a half-open lane (a failed open) is freed too
        Lane& k = lane_[i];
        cudaSetDevice(k.device);
        if (k.hand) cudaEventDestroy(k.hand);
        if (k.freed) cudaEventDestroy(k.freed);
        if (k.staged) cudaEventDestroy(k.staged);
        if (k.copy) cudaStreamDestroy(k.copy);
        if (i > 0 && k.stream) cudaStreamDestroy(k.stream);
        if (i == 0 && wide_va_) {
            if (wide_h_) core::vmm::unmap(wide_va_ + narrow_bytes_, wide_bytes_ - narrow_bytes_, wide_h_);
            if (narrow_h_) core::vmm::unmap(wide_va_, narrow_bytes_, narrow_h_);
            core::vmm::release_range(wide_va_, wide_bytes_);
        } else if (k.mem) {
            cudaFree(k.mem);
        }
    }
    cudaSetDevice(lane_[0].device);   // the main card's allocations
    for (cudaEvent_t& e : pace_)
        if (e) cudaEventDestroy(e);
    if (beside_stream_) cudaStreamDestroy(beside_stream_);
    if (hand_) cudaFreeHost(hand_);
    for (void* q : {(void*) px_nrm_, (void*) px_ids_, (void*) px_rw_, (void*) px_out_, (void*) px_cnt_})
        if (q) cudaFreeHost(q);
    if (row_ix_) cudaFree(row_ix_);
    if (routed_ids_) cudaFreeHost(routed_ids_);
    if (arena_ids_) cudaFreeHost(arena_ids_);
    if (arena_main_dev_) cudaFree(arena_main_dev_);
    cudaSetDevice(lane_[1].device);   // the second card's one
    if (arena_peer_dev_) cudaFree(arena_peer_dev_);
    cudaSetDevice(lane_[0].device);   // leave the main card current, as the lane loop does
}

bool Prompt::init(std::string& err) {
    if (!walk(g_, walk_, err)) return false;
    {   // the runs of visits on each card (walk.hpp)
        std::vector<int> card_of((size_t) g_.n_layers);
        for (int l = 0; l < g_.n_layers; ++l) card_of[(size_t) l] = m_.card_of(l);
        segs_ = split_walk(g_, walk_, card_of);
    }
    for (cudaEvent_t& e : done_)
        if (cudaEventCreateWithFlags(&e, cudaEventDisableTiming) != cudaSuccess) {
            err = "cannot create the prompt path's events";
            return false;
        }
    int peer_major = 0;
    if (m_.peer_device() >= 0 &&
        cudaDeviceGetAttribute(&peer_major, cudaDevAttrComputeCapabilityMajor, m_.peer_device()) == cudaSuccess) {
        peer_sm120_ = peer_major >= 12;
    }
    for (int i = lanes() - 1; i >= 0; --i) {   // the first card's last: it stays current
        cur_ = i;
        lane_[i].device = lane_device(i);
        cudaSetDevice(lane_[i].device);
        if (i > 0 && cudaStreamCreateWithFlags(&lane_[i].stream, cudaStreamNonBlocking) != cudaSuccess) {
            err = "cannot create the prompt path's second stream";
            return false;
        }
        if (cudaEventCreateWithFlags(&lane_[i].hand, cudaEventDisableTiming) != cudaSuccess) {
            err = "cannot create the prompt path's events";
            return false;
        }
        if (!init_lane(err)) return false;
    }
    int lo = 0, hi = 0;
    cudaDeviceGetStreamPriorityRange(&lo, &hi);
    if (cudaStreamCreateWithPriority(&beside_stream_, cudaStreamNonBlocking, lo) != cudaSuccess ||
        cudaEventCreateWithFlags(&pace_[0], cudaEventDisableTiming) != cudaSuccess ||
        cudaEventCreateWithFlags(&pace_[1], cudaEventDisableTiming) != cudaSuccess) {
        cudaGetLastError();
        err = "cannot create the prompt path's paced stream";
        return false;
    }
    {   // the peer prefill arena's pairs' real expert ids, read back for the per-chunk take (gpu-mode peer only).
        // Sized for kPromptChunk-row chunks: the wide chunk needs one card and no peer (wide_possible), so a
        // peer-mode read never takes it and its pairs never exceed kPromptChunk * n_used.
        bool any_arena = false;
        for (int l = 0; l < g_.n_layers; ++l) any_arena = any_arena || m_.layer_arena(l);
        if (any_arena && m_.peer_device() >= 0) {
            if (cudaHostAlloc((void**) &arena_ids_, (size_t) kPromptChunk * g_.n_used * 4, cudaHostAllocPortable) != cudaSuccess) {
                cudaGetLastError();
                err = "cannot pin the peer prefill arena's expert ids";
                return false;
            }
        }
    }
    if (m_.spill().any()) {
        if (cudaHostAlloc((void**) &routed_ids_, (size_t) kRoutedRows * g_.n_used * 4, cudaHostAllocPortable) != cudaSuccess) {
            cudaGetLastError();
            err = "cannot pin the prompt path's routed slots";
            return false;
        }
        routed_.assign((size_t) g_.n_expert, 0);
    }
    // the next spilled visit after each step (a spill runs on the first card only)
    next_spill_.assign(walk_.steps.size(), -1);
    for (int si = (int) walk_.steps.size() - 1; si >= 0; --si) {
        next_spill_[(size_t) si] = first_spill_;
        if (m_.layer(g_.visits[(size_t) walk_.steps[(size_t) si].visit].layer).slot_map) first_spill_ = si;
    }
    if (first_spill_ >= 0) {
        Lane& k = lane_[0];
        if (cudaStreamCreateWithPriority(&k.copy, cudaStreamNonBlocking, lo) != cudaSuccess ||
            cudaEventCreateWithFlags(&k.freed, cudaEventDisableTiming) != cudaSuccess ||
            cudaEventCreateWithFlags(&k.staged, cudaEventDisableTiming) != cudaSuccess) {
            cudaGetLastError();
            err = "cannot create the prompt staging's stream";
            return false;
        }
    }
    if (m_.cards() > 1) {   // direct peer copies when verified; otherwise page-locked slots
        const int d0 = m_.card_device(0), d1 = m_.card_device(1);
        same_dev_ = d0 == d1;
        peer_ = !same_dev_ && core::enable_peer_access_pair(d0, d1) && core::enable_peer_access_pair(d1, d0);
        if (!peer_ && !same_dev_) {
            size_t pulls = 0;
            for (const Segment& sg : segs_) pulls = std::max(pulls, sg.pull.size());
            tap_slot0_ = (int) pulls;
            const size_t bytes = (pulls + kDsTargets) * (size_t) chunk_ * g_.n_embd * 4;
            if (cudaHostAlloc((void**) &hand_, bytes, cudaHostAllocPortable) != cudaSuccess) {
                cudaGetLastError();
                err = "cannot pin " + std::to_string(bytes >> 20) + " MiB for the layer split's prompt hand-offs";
                return false;
            }
        }
    }
    return true;
}

// The second lane (the gpu-mode peer's card): its page-locked rows, the take-aware table buffers, and the card's stream,
// events and products. Opened once, at the first layer whose take is non-zero -- before that layer's routing is remapped -- and
// never before; on failure, one warning line -- a layer the peer prefill arena holds runs on the peer prefill arena below, a layer the arena does not
// cover cannot run, and fails the read. Never throws, never fails the load.
bool Prompt::open_peer_lane() {
    if (peer_lane_open_) return true;
    if (run_from_arena_) return false;   // already warned once
    // The second lane is pinned to its card before anything allocates on it: in the peer prefill arena configuration
    // (one card) init() never assigns lane 1, so its device would otherwise be the first card's.
    lane_[1].device = lane_device(1);
    // A failed attempt left its partial allocations live: free exactly the set the destructor walks for this lane,
    // under the device that owns each, and null them, so the retry neither overwrites them nor double-frees them.
    cudaSetDevice(lane_[0].device);
    for (void* q : {(void*) px_nrm_, (void*) px_ids_, (void*) px_rw_, (void*) px_cnt_, (void*) px_out_})
        if (q) cudaFreeHost(q);
    px_nrm_ = nullptr; px_ids_ = nullptr; px_rw_ = nullptr; px_cnt_ = nullptr; px_out_ = nullptr;
    if (row_ix_) { cudaFree(row_ix_); row_ix_ = nullptr; }
    if (arena_main_dev_) { cudaFree(arena_main_dev_); arena_main_dev_ = nullptr; }
    cudaSetDevice(lane_[1].device);
    if (arena_peer_dev_) { cudaFree(arena_peer_dev_); arena_peer_dev_ = nullptr; }
    if (lane_[1].stream) { cudaStreamDestroy(lane_[1].stream); lane_[1].stream = nullptr; }
    if (lane_[1].hand) { cudaEventDestroy(lane_[1].hand); lane_[1].hand = nullptr; }
    if (lane_[1].mem) { cudaFree(lane_[1].mem); lane_[1].mem = nullptr; }
    cudaSetDevice(lane_[0].device);
    const size_t R = (size_t) chunk_, E = (size_t) g_.n_embd, P = R * (size_t) g_.n_used;
    constexpr unsigned flags = cudaHostAllocPortable | cudaHostAllocMapped;   // the main card's kernels write the rows there
    if (cudaHostAlloc((void**) &px_nrm_, R * E * 4, flags) != cudaSuccess ||
        cudaHostAlloc((void**) &px_ids_, P * 4, flags) != cudaSuccess ||
        cudaHostAlloc((void**) &px_rw_, P * 4, flags) != cudaSuccess ||
        cudaHostAlloc((void**) &px_cnt_, 64, flags) != cudaSuccess ||
        cudaHostAlloc((void**) &px_out_, R * E * 4, cudaHostAllocPortable) != cudaSuccess ||
        cudaMalloc((void**) &row_ix_, R * 4) != cudaSuccess) {
        run_from_arena_ = true;
        const std::string e = cudaGetErrorString(cudaGetLastError());
        lane_open_why_ = "the second card's lane could not be opened" + (e.empty() ? "" : ": " + e);
        basalt::log::warn("basalt inkling2", "%s", lane_open_why_.c_str());
        return false;
    }
    if (cudaSetDevice(lane_[0].device) != cudaSuccess ||
        cudaMalloc((void**) &arena_main_dev_, (size_t) g_.n_expert * 4) != cudaSuccess ||
        cudaSetDevice(lane_[1].device) != cudaSuccess ||
        cudaMalloc((void**) &arena_peer_dev_, (size_t) g_.n_expert * 4) != cudaSuccess) {
        run_from_arena_ = true;
        const std::string e = cudaGetErrorString(cudaGetLastError());
        lane_open_why_ = "the second card's tables could not be opened" + (e.empty() ? "" : ": " + e);
        basalt::log::warn("basalt inkling2", "%s", lane_open_why_.c_str());
        cur_ = 0;
        cudaSetDevice(lane_[0].device);
        return false;
    }
    cur_ = 1;
    cudaSetDevice(lane_[1].device);
    if (cudaStreamCreateWithFlags(&lane_[1].stream, cudaStreamNonBlocking) != cudaSuccess ||
        cudaEventCreateWithFlags(&lane_[1].hand, cudaEventDisableTiming) != cudaSuccess) {
        run_from_arena_ = true;
        const std::string e = cudaGetErrorString(cudaGetLastError());
        lane_open_why_ = "the second card's stream could not be created" + (e.empty() ? "" : ": " + e);
        basalt::log::warn("basalt inkling2", "%s", lane_open_why_.c_str());
        cur_ = 0;
        cudaSetDevice(lane_[0].device);
        return false;
    }
    std::string err;
    if (!init_lane(err)) {
        run_from_arena_ = true;
        lane_open_why_ = "the second card's lane could not be opened" + (err.empty() ? "" : ": " + err);
        basalt::log::warn("basalt inkling2", "%s", lane_open_why_.c_str());
        cur_ = 0;
        cudaSetDevice(lane_[0].device);
        return false;
    }
    cur_ = 0;
    cudaSetDevice(lane_[0].device);
    peer_lane_open_ = true;
    return true;
}

// The peer prefill arena's take for one layer: the routing-free staging verdict is fixed at load; the take is not -- it is the
// price on this chunk's real routing rows. The main card runs the untaken run (from the peer prefill arena); the second card
// takes the rest. The take-aware tables come out of this function; the caller serves the full run with the
// load-time map instead. Returns false when the real rows could not be read back (the read fails cleanly). A layer
// the main card already copies in full takes nothing, whatever the price says.
bool Prompt::arena_take(const LayerWeights& w, int l, int pairs, int& take, std::vector<int32_t>& main_table, PeerTable& peer_table) {
    const int n_expert = g_.n_expert, k = g_.n_used;
    std::vector<uint8_t> peer_held_v((size_t) n_expert, 0);
    for (int e = 0; e < n_expert; ++e) peer_held_v[(size_t) e] = m_.peer_held(l, e) ? 1 : 0;
    const std::vector<int> run = peer_run_order(peer_held_v);
    const std::vector<int32_t>& slots = m_.spill().slot[(size_t) l];
    if (m_.all_copied(l)) {   // the main card already holds every expert of the layer in a copy: it runs the whole
        take = 0;             // window itself, and the readback below would only cost a sync to prove it
        main_table = main_slots(slots, run, 0);   // every slot kept: the take is zero, nothing is the peer's
        peer_table = PeerTable{};
        return true;
    }
    // The price needs this chunk's real routing, so the host waits for the router once here.
    if (cudaMemcpyAsync(arena_ids_, b().ids, (size_t) pairs * 4, cudaMemcpyDeviceToHost, strm()) != cudaSuccess ||
        cudaStreamSynchronize(strm()) != cudaSuccess) {
        fail_why_ = "the peer prefill arena's expert ids could not be read back: " + std::string(cudaGetErrorString(cudaGetLastError()));
        return false;
    }
    std::vector<int> expert_to_j((size_t) n_expert, -1);
    for (int j = 0; j < (int) run.size(); ++j) expert_to_j[(size_t) run[j]] = j;
    std::vector<int64_t> ram_rows(run.size(), 0);
    for (int i = 0; i < pairs; ++i) {
        const int32_t e = arena_ids_[i];
        if (e >= 0 && e < n_expert && expert_to_j[(size_t) e] >= 0) ram_rows[(size_t) expert_to_j[(size_t) e]] += 1;
    }
    const LayerArgs args = build_layer_args(ram_rows, pairs, m_.ram_n(l), w.expert_stride, g_.n_embd, k);
    take = layer_arena(args, m_.peer_rates()).take;
    main_table = main_slots(slots, run, take);
    peer_table = peer_slots(slots, run, take);
    return true;
}

// The current card's buffers carved over its arena at chunk_ rows, and their fixed contents.
void Prompt::carve_lane() {
    Carve c;
    c.base = static_cast<uint8_t*>(lane().mem);
    carve(c, b(), g_, chunk_, cur_ == 0 && m_.dspark() != nullptr);
    mmq::iota(b().ident, (int64_t) chunk_ * g_.n_used, strm());
    // the sorted entries past the ones a chunk fills (pairs another card computes are left out) read as row 0 of expert 0
    const size_t pair_bytes = (size_t) chunk_ * g_.n_used * 4;
    cudaMemsetAsync(b().tok, 0, pair_bytes, strm());
    cudaMemsetAsync(b().dst, 0, pair_bytes, strm());
    cudaMemsetAsync(b().exp, 0, pair_bytes, strm());
}

WideOpen Prompt::widen(int n) {
    if (!wide_va_ || n <= kPromptChunk || chunk_ != kPromptChunk || m_.loaned() > 0) return WideOpen::Narrow;
    const uint64_t extra = wide_bytes_ - narrow_bytes_;
    wide_ops_.short_ = false;
    const WideOpen w = wide_.open(extra, false);
    if (wide_.stuck()) {
        m_.wedge();
        basalt::log::error("basalt inkling2", "the wide prompt chunk's memory could not be released; restart the engine");
    }
    if (w == WideOpen::Narrow && wide_ops_.short_ && !std::exchange(wide_short_, true))
        basalt::log::warn("basalt inkling2", "a long prompt read found no memory for its wider chunk: %d rows at a time",
                          kPromptChunk);
    if (w != WideOpen::Wide) return w;
    chunk_ = kWidePromptChunk;
    carve_lane();
    return w;
}

// After a wide read: the narrow chunk's buffers again, the extra memory back to the copies. `drained`: the read's
// streams are confirmed idle (when not, nothing is released or touched). False when the copies did not all come back
// or the memory stays taken. Never throws.
bool Prompt::narrow(bool drained) noexcept {
    if (!wide_.wide()) return !wide_.stuck();
    const WideClose c = wide_.close(drained);
    if (c == WideClose::Stuck) {
        m_.wedge();
        quiet_error("the wide prompt chunk's memory could not be released; restart the engine");
        return false;
    }
    chunk_ = kPromptChunk;
    recarve_ = true;
    if (c == WideClose::RestoreFailed) {
        if (m_.wedged()) {
            quiet_error("the copies a long prompt read lent did not all come back");
            return false;
        }
        // Un-promoted copies stay in RAM and the elastic spill re-plans them; keep reading at the narrow chunk size.
        try {
            basalt::log::warn("basalt inkling2",
                              "the copies a long prompt read lent did not all come back; continuing narrow");
        } catch (...) {
        }
        return true;
    }
    return true;
}

void Prompt::quiet_error(const char* what) noexcept {
    try {
        basalt::log::error("basalt inkling2", "%s", what);
    } catch (...) {
    }
}

// The current card's chunk buffers and products.
bool Prompt::init_lane(std::string& err) {
    lane().cc_major = 0;
    (void) cudaDeviceGetAttribute(&lane().cc_major, cudaDevAttrComputeCapabilityMajor, lane().device);
    const bool has_tap = cur_ == 0 && m_.dspark() != nullptr;
    Carve c;
    carve(c, b(), g_, chunk_, has_tap);
    if (cur_ == 0 && wide_possible()) {
        // the arena in a range of the wide chunk's size, backed as far as the chunk of kPromptChunk rows needs; a long
        // read backs the rest while it runs
        Carve w;
        Bufs wb;
        carve(w, wb, g_, kWidePromptChunk, has_tap);
        const uint64_t gran = core::vmm::granularity();
        narrow_bytes_ = (c.at + gran - 1) / gran * gran;
        wide_bytes_ = (w.at + gran - 1) / gran * gran;
        if (!(wide_va_ = core::vmm::reserve(wide_bytes_)) || !(narrow_h_ = core::vmm::map(wide_va_, narrow_bytes_))) {
            cudaGetLastError();
            err = "out of device memory for the prompt path (" + std::to_string(c.at >> 20) + " MiB)";
            return false;
        }
        lane().mem = wide_va_;
    } else if (cudaMalloc(&lane().mem, c.at) != cudaSuccess) {
        cudaGetLastError();
        err = "out of device memory for the prompt path (" + std::to_string(c.at >> 20) + " MiB)";
        return false;
    }
    carve_lane();
    // the arena before `ident` (the one buffer set once) is scratch outside a prompt: decode may keep expert copies there
    // (InklingModel::set_prompt_arena); not under gpu-mode peer, which reads the zeros above
    if (cur_ == 0 && m_.has_spill() && m_.cards() == 1 && m_.peer_device() < 0)
        m_.set_prompt_arena(static_cast<uint8_t*>(lane().mem), (uint64_t) (reinterpret_cast<uint8_t*>(b().ident) - static_cast<uint8_t*>(lane().mem)));
    // the products' tiles
    const int E = g_.n_embd, F = g_.n_ff_exp;
    const auto ready = [&](int type, int64_t rows) {
        if (!mmq::fits(type, rows)) {
            err = "the prompt path's MMQ has no tile for type " + std::to_string(type) + " at " + std::to_string(rows) + " rows";
            return false;
        }
        mmq::load(type, rows);
        return true;
    };
    for (int l = 0; l < g_.n_layers; ++l) {
        const LayerWeights& w = m_.layer(l);
        if (!lane_runs(l)) continue;
        if (w.gu_type == kTypeMxfp8 && w.d_type == kTypeMxfp8 && mxfp8_shape()) continue;
        if (!ready(w.gu_type, 2 * (int64_t) F) || !ready(w.d_type, E)) {
            (void) cudaStreamSynchronize(strm());
            return false;
        }
    }
    if (cudaStreamSynchronize(strm()) != cudaSuccess) {
        err = "the prompt path's setup failed";
        return false;
    }
    return true;
}

model::Result Prompt::read(const model::PrefillRequest& r, std::vector<int32_t>& hist, const std::vector<VisitCache>& caches,
                   DsparkHook& dspark, void* stream, const Prepare& prepare) {
    bind(caches, dspark, r.beside ? (void*) beside_stream_ : stream);
    beside_ = r.beside;
    struct Alone {
        bool& b;
        ~Alone() { b = false; }
    } alone{beside_};
    return run(r.tokens, nullptr, r.n_tokens, r.pos, r, hist, 0, prepare);
}

model::Result Prompt::read_rows(const float* rows, int n, int64_t pos, int32_t pad, std::vector<int32_t>& hist,
                        const std::vector<VisitCache>& caches, DsparkHook& dspark, void* stream,
                        const Prepare& prepare) {
    bind(caches, dspark, stream);
    model::PrefillRequest r;
    r.n_tokens = n;
    r.pos = pos;
    return run(nullptr, rows, n, pos, r, hist, pad, prepare);
}

void Prompt::bind(const std::vector<VisitCache>& caches, DsparkHook& dspark, void* stream) {
    run_from_arena_ = false;   // the latch is per-read: a later read may retry the lane
    lane_open_why_.clear();
    vc_ = &caches;
    ds_ = &dspark;
    cur_ = 0;
    lane_[0].stream = (cudaStream_t) stream;
    if (m_.cards() > 1) {   // the second card after whatever the session queued (its windows' second-card work)
        cudaEventRecord(lane_[0].hand, lane_[0].stream);
        cudaSetDevice(lane_[1].device);
        cudaStreamWaitEvent(lane_[1].stream, lane_[0].hand, 0);
        cudaSetDevice(lane_[0].device);
    }
}

// The layer split: the chunk crosses from card `from` to segment `sg`'s card, which waits for it and takes the row
// buffers it reads that were last written on `from`, through the page-locked slots.
void Prompt::cross(int from, const Segment& sg, int rows) {
    Lane& a = lane_[from];
    Lane& k = lane_[sg.card];
    const size_t n = (size_t) rows * g_.n_embd;
    cudaSetDevice(a.device);
    if (peer_ || same_dev_) {
        for (Buf buf : sg.pull) {
            if (peer_)
                cudaMemcpyPeerAsync(k.b.role[(int) buf], k.device, a.b.role[(int) buf], a.device, n * 4, a.stream);
            else
                cudaMemcpyAsync(k.b.role[(int) buf], a.b.role[(int) buf], n * 4, cudaMemcpyDeviceToDevice, a.stream);
        }
        cudaEventRecord(a.hand, a.stream);
        cudaSetDevice(k.device);
        cudaStreamWaitEvent(k.stream, a.hand, 0);
        cur_ = sg.card;
        return;
    }
    const size_t slot = (size_t) chunk_ * g_.n_embd;
    for (size_t i = 0; i < sg.pull.size(); ++i)
        cudaMemcpyAsync(hand_ + i * slot, a.b.role[(int) sg.pull[i]], n * 4, cudaMemcpyDeviceToHost, a.stream);
    cudaEventRecord(a.hand, a.stream);
    cudaSetDevice(k.device);
    cudaStreamWaitEvent(k.stream, a.hand, 0);
    for (size_t i = 0; i < sg.pull.size(); ++i)
        cudaMemcpyAsync(k.b.role[(int) sg.pull[i]], hand_ + i * slot, n * 4, cudaMemcpyHostToDevice, k.stream);
    cur_ = sg.card;
}

// DSPARK HOOK: a second-card visit's input rows to the drafter's tap on the first card
void Prompt::tap_across(int t, const float* rows_dev, int rows) {
    Lane& a = lane_[1];
    const size_t n = (size_t) rows * g_.n_embd;
    if (peer_ || same_dev_) {
        if (peer_)
            cudaMemcpyPeerAsync(ds_->tap(t), lane_[0].device, rows_dev, a.device, n * 4, a.stream);
        else
            cudaMemcpyAsync(ds_->tap(t), rows_dev, n * 4, cudaMemcpyDeviceToDevice, a.stream);
        cudaEventRecord(a.hand, a.stream);
        cudaSetDevice(lane_[0].device);
        cudaStreamWaitEvent(lane_[0].stream, a.hand, 0);
        cudaSetDevice(a.device);
        return;
    }
    float* slot = hand_ + (size_t) (tap_slot0_ + t) * chunk_ * g_.n_embd;
    cudaMemcpyAsync(slot, rows_dev, n * 4, cudaMemcpyDeviceToHost, a.stream);
    cudaEventRecord(a.hand, a.stream);
    cudaSetDevice(lane_[0].device);
    cudaStreamWaitEvent(lane_[0].stream, a.hand, 0);
    cudaMemcpyAsync(ds_->tap(t), slot, n * 4, cudaMemcpyHostToDevice, lane_[0].stream);
    cudaSetDevice(a.device);
}

// `n` rows (tokens, or host embedding rows) in chunks of about equal size; one chunk stays queued ahead of the host,
// which reports a chunk once the card has run it. A read that ends any other way than its final wait (an error, an
// exception) runs out its streams first (drain), then a wide read gives its memory back (narrow).
model::Result Prompt::run(const int32_t* tokens, const float* emb, int n, int64_t pos, const model::PrefillRequest& r,
                  std::vector<int32_t>& hist, int32_t pad, const Prepare& prepare) {
    struct TapBind {   // restores the decode tap after streams drain and narrow() completes
        Prompt* p;
        float* orig = nullptr;
        int orig_rows = 0;
        ~TapBind() {
            if (orig) p->ds_->use_tap(orig, orig_rows);
        }
    } tap_bind{this};
    struct Narrow {   // a read that ends any other way: after the drain, and only what the drain confirmed
        Prompt* p;
        ~Narrow() { (void) p->narrow(p->drained_); }
    } narrow_after{this};
    struct Guard {
        Prompt* p;
        bool armed = true;
        ~Guard() {
            if (armed) p->drained_ = p->drain();
        }
    } guard{this};
    drained_ = false;
    std::string err;
    int reported = 0, k = 0;
    prestaged_ = false;
    const bool go = !(r.stop && r.stop());
    if (go && prepare && (!prepare() || m_.wedged() || m_.loaned() > 0))
        return {model::Status::Error, "inkling2: the prompt path's memory could not be taken back"};
    if (go) {
        const WideOpen w = widen(n);
        if (w == WideOpen::Failed)
            return {model::Status::Error, "inkling2: the copies a long prompt read borrowed from could not be put back"};
        if (w == WideOpen::Wide) recarve_ = false;
        else if (std::exchange(recarve_, false)) carve_lane();
    }
    if (go && ds_->on() && lane_[0].b.tap) {
        tap_bind.orig = ds_->tap_base();
        tap_bind.orig_rows = ds_->tap_rows();
        ds_->use_tap(lane_[0].b.tap, chunk_);
    }
    const int per = model::prefill_chunk_rows(n, chunk_, r.chunk_rows);
    int paused = 0;
    for (int t0 = 0; go && t0 < n; t0 += per, ++k) {
        if (k > 0 && r.stop && r.stop()) break;
        if (t0 > 0 && r.yield && r.yield->requested && r.yield->requested(t0, per)) {
            paused = t0;
            break;
        }
        const int rows = std::min(per, n - t0);
        next_long_ = t0 + per < n && std::min(per, n - t0 - per) > kRoutedRows;
        if (!chunk(tokens ? tokens + t0 : nullptr, emb ? emb + (size_t) t0 * g_.n_embd : nullptr, rows, pos + t0, err))
            return {model::Status::Error, "inkling2: " + err};
        ds_->note(pos + t0, rows);
        if (tokens) hist.insert(hist.end(), tokens + t0, tokens + t0 + rows);
        else hist.insert(hist.end(), (size_t) rows, pad);
        if (!ok(cudaEventRecord(done_[k % 2], strm())) || (k > 0 && !ok(cudaEventSynchronize(done_[(k - 1) % 2]))))
            return {model::Status::Error, std::string("inkling2: a prompt chunk's completion could not be waited for: ") +
                                              cudaGetErrorString(fail_)};
        if (k > 0 && r.progress) r.progress(reported);   // the chunk before this one has run
        reported = t0 + rows;
    }
    if (const cudaError_t e = cudaStreamSynchronize(strm()); e != cudaSuccess)
        return {model::Status::Error, core::cuda_error_message("inkling2", "the prompt failed", e)};
    // a stopped read may leave the next chunk's copies queued (staging_read)
    if (lane_[0].copy) {
        if (const cudaError_t e = cudaStreamSynchronize(lane_[0].copy); e != cudaSuccess)
            return {model::Status::Error, core::cuda_error_message("inkling2", "the prompt staging failed", e)};
    }
    if (!narrow(true)) return {model::Status::Error, "inkling2: a long prompt read's borrowed memory did not all come back"};
    guard.armed = false;
    if (r.progress && reported > 0) r.progress(reported);
    if (paused > 0) {
        r.yield->tokens = paused;
        r.yield->chunk_rows = per;
    }
    return {};
}

// A failed read: every stream it queued work on runs out before the staging, the chunk buffers or a card copy it reads
// can be used again. When one cannot, the engine ends without the CUDA teardown, which would wait for that work
// (core::gpu_left_running).
bool Prompt::drain() noexcept {
    bool out = true;
    for (int i = m_.cards() - 1; i >= 0; --i) {
        Lane& k = lane_[i];
        if (cudaSetDevice(k.device) != cudaSuccess) {
            out = false;
            continue;
        }
        if (k.copy && cudaStreamSynchronize(k.copy) != cudaSuccess) out = false;
        if (cudaStreamSynchronize(k.stream) != cudaSuccess) out = false;
    }
    cur_ = 0;
    if (cudaSetDevice(lane_[0].device) != cudaSuccess) out = false;
    cudaGetLastError();
    if (!out) {
        basalt::core::gpu_left_running().store(true);
        quiet_error("a failed prompt read's work could not be run out");
    }
    return out;
}

// The first failing call's status of the read (staging_failed), for its error.
bool Prompt::ok(cudaError_t e) {
    if (e != cudaSuccess && fail_ == cudaSuccess) fail_ = e;
    return e == cudaSuccess;
}

// One chunk of `rows` rows at pos0..: the embedding, the visits, the caches.
bool Prompt::chunk(const int32_t* tokens, const float* emb, int rows, int64_t pos0, std::string& err) {
    const int E = g_.n_embd;
    for (int i = m_.cards() - 1; i >= 0; --i) {   // each card its rows' positions, the first card's last: it starts
        cur_ = i;
        cudaSetDevice(lane().device);
        prompt_rows(b().pos, pos0, rows, b().dbounds, strm());
    }
    // a long chunk stages every RAM expert of a spilled layer: the copies need no routing, so they run ahead on the copy
    // stream, each layer's once the spilled visit before it has read the staging
    ahead_ = rows > kRoutedRows && first_spill_ >= 0;
    fail_ = cudaSuccess;
    const bool prestaged = prestaged_;
    prestaged_ = false;
    if (ahead_ && !prestaged && !stage_ahead(first_spill_)) {
        err = staging_failed();
        return false;
    }
    float* x0 = buf(Buf::X0);
    if (emb) {
        cudaMemcpyAsync(x0, emb, (size_t) rows * E * 4, cudaMemcpyHostToDevice, strm());
    } else {
        cudaMemcpyAsync(b().tokd, tokens, (size_t) rows * 4, cudaMemcpyHostToDevice, strm());
        bk::iq_embed_rows(kTypeBF16, m_.embedding(), (size_t) E * 2, b().tokd, rows, E, b().mix, strm());
        bk::rms_norm_rows(b().mix, m_.embed_norm(), rows, E, g_.rms_eps, x0, strm());
    }
    for (size_t gi = 0; gi < segs_.size(); ++gi) {   // one segment on one card; the layer split's crossings between
        const Segment& sg = segs_[gi];
        if (gi > 0) cross(segs_[gi - 1].card, sg, rows);
        for (size_t si = sg.s0; si < sg.s1; ++si) {
            const Step& s = walk_.steps[si];
            if (beside_ && si % kBesideSteps == 0) {   // a slice's share of the step budget (model/beside.hpp)
                const size_t i = si / kBesideSteps;
                if (i >= 2) cudaEventSynchronize(pace_[i % 2]);
                model::beside_take(model::beside_slice_cost(
                    rows, (int) std::min<int64_t>(kBesideSteps, (int64_t) walk_.steps.size() - (int64_t) si),
                    (int) walk_.steps.size(), pos0));
            }
            if (const int k = ds_->slot_of_visit(s.visit); k >= 0) {   // the drafter's features: the visit's input rows
                if (cur_ == 0) cudaMemcpyAsync(ds_->tap(k), buf(s.hid), (size_t) rows * E * 4, cudaMemcpyDeviceToDevice, strm());
                else tap_across(k, buf(s.hid), rows);
            }
            step_ = (int) si;
            if (!layer(s, rows, pos0)) {
                err = fail_why_.empty() ? staging_failed() : fail_why_;
                return false;
            }
            if (beside_ && (si % kBesideSteps == kBesideSteps - 1 || si + 1 == walk_.steps.size()))
                cudaEventRecord(pace_[(si / kBesideSteps) % 2], strm());
        }
    }
    if (ds_->on()) {   // and every row's final normed state, then the rows' context keys and values
        MixStates st;
        for (int i = 0; i < walk_.n_blocks; ++i) st.s[st.n++] = buf(walk_.blocks[i]);
        st.s[st.n++] = buf(walk_.final_hid);
        attnres_mix(st, m_.output_query(), 1, rows, 1e-6f, b().mix, (int64_t) rows * E, strm());
        bk::rms_norm_rows(b().mix, m_.output_norm(), rows, E, g_.rms_eps, ds_->tap(kDsTargets - 1), strm());
        DsparkHook::PromptScratch ps;
        ps.mix = b().mix;
        ps.kb = b().yk;
        ps.vb = b().yv;
        ps.xq = b().xqd;
        ps.pos3 = reinterpret_cast<int32_t*>(b().rlog);
        ps.bounds = b().dbounds;
        ps.ident = b().ident;
        ds_->commit_prompt(b().pos, rows, lane().mmq, ps, strm());
    }
    const cudaError_t e = cudaGetLastError();
    if (e != cudaSuccess) {
        err = std::string("CUDA: ") + cudaGetErrorString(e);
        return false;
    }
    return true;
}

// A loop controller over the chunk: out = blend(dest, msg) of stream `st` (out may be dest).
void Prompt::controller(const LayerWeights& w, int st, const float* dest, const float* msg, int rows, float* out) {
    const int rank = g_.gate_rank;
    ctrl_down_prompt(dest, msg, w.ctrl_down[st], rows, rank, b().hid, strm());
    ctrl_up_blend_prompt(dest, msg, b().hid, w.ctrl_gf[st], rows, rank, out, strm());
}

// All four streams' messages of the previous pass into b().msg[0..3] in one read of bank[0..1].
void Prompt::messages(const Step& s, const LayerWeights& w, int rows) {
    MixStates st;
    st.s[st.n++] = buf(s.bank[0]);
    st.s[st.n++] = buf(s.bank[1]);
    attnres_mix(st, w.msg_query, 4, rows, 1e-6f, b().msg, (int64_t) rows * g_.n_embd, strm());
}

std::unique_ptr<PromptRunner> make_prompt(InklingModel& m, void* stream, std::string& err) {
    auto p = std::make_unique<Prompt>(m, (cudaStream_t) stream);
    if (!p->init(err)) return nullptr;
    return p;
}

uint64_t prompt_bytes(const Geometry& g, bool drafter) {
    Carve c;
    Bufs b;
    carve(c, b, g, kPromptChunk, drafter);
    return (uint64_t) c.at + kMmqSpare;
}

}  // namespace basalt::models::inkling2
