// src/models/mistral5/prompt.cpp - the prompt path's buffers, its borrowing from the tier, its products and the staging
// of the experts off the card (prompt.hpp).
#include "models/mistral5/kv_stage_plan.hpp"
#include "models/mistral5/prompt.hpp"
#include "models/mistral5/idle_kv_recycle.hpp"

#include "basalt/core/deferred_restore.hpp"

#include "basalt/core/card_link.hpp"
#include "basalt/core/device_take.hpp"
#include "basalt/core/expert_tier.hpp"
#include "basalt/core/gpu_mem_info.hpp"
#include "basalt/core/memcpy_batch.hpp"
#include "basalt/core/on_device.hpp"
#include "basalt/core/progress.hpp"
#include "basalt/kernels/elementwise.hpp"
#include "basalt/kernels/expert_plan.hpp"
#include "basalt/kernels/iq_kernels.hpp"
#include "basalt/kernels/router.hpp"
#include "basalt/log.hpp"
#include "basalt/prefill/moe_mxfp8.hpp"
#include "basalt/prefill/mx8_dense.hpp"
#include "models/mistral5/experts.hpp"
#include "models/mistral5/pass_plan.hpp"
#include "models/mistral5/prompt_peer_ping.hpp"
#include "models/mistral5/queued_copy.hpp"
#include "models/mistral5/session_internal.hpp"

#include <cublas_v2.h>

#include <algorithm>

namespace basalt::models::mistral5 {
namespace bk = basalt::kernels;
namespace mx = basalt::prefill::mxfp8;

namespace {

// The prompt products run on one stream. A router's BF16 rows, the experts' latent planes and a
// dense product's input planes are never live together. Keep disjoint sizes for the tier budget.
size_t input_bytes(const Geometry& g, int64_t rows, bool share) {
    const int64_t wide = std::max<int64_t>((int64_t) g.n_head * g.head_dim, 2 * (int64_t) g.n_embd);
    const size_t dense = mx::act_bytes(rows, wide), latent = mx::act_bytes(rows, g.n_latent);
    const size_t bf = (size_t) rows * g.n_embd * sizeof(uint16_t);
    return share ? std::max({dense, latent, bf}) : dense + latent + bf;
}

std::vector<PeerPingTarget> peer_ping_targets(const core::ExpertTier& tier, const std::vector<char>& direct,
                                              const std::vector<cudaStream_t>& streams) {
    const auto& peers = tier.peers();
    const size_t n = std::min({peers.size(), direct.size(), streams.size()});
    std::vector<PeerPingTarget> out;
    out.reserve(n);
    for (size_t c = 0; c < n; ++c) out.push_back({peers[c]->device(), direct[c] != 0, (void*) streams[c]});
    return out;
}

struct CudaPeerPingOps {
    int ok_code = (int) cudaSuccess;
    int oom_code = (int) cudaErrorMemoryAllocation;
    int get_device(int* dev) const { return (int) cudaGetDevice(dev); }
    int set_device(int dev) const { return (int) cudaSetDevice(dev); }
    int malloc_word(void** ptr) const { return (int) cudaMalloc(ptr, 4); }
    int free_word(void* ptr) const { return (int) cudaFree(ptr); }
    int memset_word(void* ptr, void* st) const { return (int) cudaMemsetAsync(ptr, 1, 4, (cudaStream_t) st); }
    void clear_last_error() const { (void) cudaGetLastError(); }
};

}  // namespace

static_assert(PromptPath::kMaxChunk == kGridRows, "a grid chunk is one chunk of the prompt path");

PromptPath::PromptPath(Mistral5Model& m) : m_(m), w_(std::make_unique<Work>()) {}

PromptPath::~PromptPath() {
    free_all();
    close_files();
    routed_close();
    for (cudaEvent_t e : {copied_[0], copied_[1], done_[0], done_[1], staged_, pass_ev_[0], pass_ev_[1], link_ev_[0], link_ev_[1], kv_src_ready_, kv_copied_})
        if (e) cudaEventDestroy(e);
    if (io_h_) cudaFreeHost(io_h_);
    if (blas_) cublasDestroy((cublasHandle_t) blas_);
    if (copy_) cudaStreamDestroy(copy_);
    if (kv_copy_) cudaStreamDestroy(kv_copy_);
    const auto& peers = m_.tier()->peers();
    for (size_t c = 0; c < bounce_.st.size(); ++c) {
        int prev = 0;
        cudaGetDevice(&prev);
        cudaSetDevice(peers[c]->device());
        if (bounce_.st[c]) {
            cudaStreamSynchronize(bounce_.st[c]);
            if (c < peer_ping_.size() && peer_ping_[c]) {
                cudaFree(peer_ping_[c]);
                peer_ping_[c] = nullptr;
            }
            cudaStreamDestroy(bounce_.st[c]);
        }
        for (int b = 0; b < 2; ++b)
            if (bounce_.out[c * 2 + b]) cudaEventDestroy(bounce_.out[c * 2 + b]);
        cudaSetDevice(prev);
    }
    if (bounce_.host) cudaFreeHost(bounce_.host);
}

bool PromptPath::open_bounce(std::string& err) {
    core::ExpertTier* tier = m_.tier();
    if (!tier || tier->peers().empty() || tier->peer_homes() <= 0) return true;
    const auto& peers = tier->peers();
    bounce_.st.assign(peers.size(), nullptr);
    bounce_.out.assign(peers.size() * 2, nullptr);
    int prev = 0;
    cudaGetDevice(&prev);
    bool ok = true;
    for (size_t c = 0; c < peers.size() && ok; ++c) {
        cudaSetDevice(peers[c]->device());
        ok = cudaStreamCreateWithFlags(&bounce_.st[c], cudaStreamNonBlocking) == cudaSuccess &&
             cudaEventCreateWithFlags(&bounce_.out[c * 2], cudaEventDisableTiming) == cudaSuccess &&
             cudaEventCreateWithFlags(&bounce_.out[c * 2 + 1], cudaEventDisableTiming) == cudaSuccess;
    }
    cudaSetDevice(prev);
    // a second card whose memory the main card reaches with verified peer access, and the other way: its experts are
    // copied card to card in one hop in place of two through the bounce.
    direct_.assign(peers.size(), 0);
    for (size_t c = 0; c < peers.size(); ++c)
        direct_[c] = core::enable_peer_access_pair(m_.device(), peers[c]->device()) &&
                     core::enable_peer_access_pair(peers[c]->device(), m_.device()) &&
                     core::peer_copy_verified(peers[c]->device(), copy_);
    basalt::log::info("basalt mistral5", "the prompt's staging copies the experts of %d of %zu second cards card to card, the others through the host",
                      (int) std::count(direct_.begin(), direct_.end(), 1), peers.size());
    peer_ping_.clear();
    if (ok) {
        const PeerPingStatus ping_st =
            alloc_peer_ping_words(peer_ping_targets(*tier, direct_, bounce_.st), peer_ping_, CudaPeerPingOps{});
        if (!ping_st.ok) {
            err = ping_st.err;
            return false;
        }
    }
    const size_t bytes = (size_t) 2 * tier->peer_homes() * m_.stage_slot();
    if (!ok || cudaHostAlloc((void**) &bounce_.host, bytes, cudaHostAllocPortable) != cudaSuccess) {
        cudaGetLastError();
        bounce_.host = nullptr;
        err = "cannot pin the prompt's bounce of the second card's experts (" + std::to_string(bytes >> 20) + " MiB)";
        return false;
    }
    bounce_.n = tier->peer_homes();
    return true;
}

bool PromptPath::init(std::string& err) {
    if (cudaStreamCreateWithFlags(&copy_, cudaStreamNonBlocking) != cudaSuccess ||
        cudaStreamCreateWithFlags(&kv_copy_, cudaStreamNonBlocking) != cudaSuccess) {
        err = "cannot create the prompt's copy stream";
        return false;
    }
    for (cudaEvent_t* e : {&copied_[0], &copied_[1], &done_[0], &done_[1], &staged_, &kv_src_ready_, &kv_copied_})
        if (cudaEventCreateWithFlags(e, cudaEventDisableTiming) != cudaSuccess) {
            err = "cannot create the prompt's events";
            return false;
        }
    if (cudaHostAlloc((void**) &io_h_, (size_t) 2 * kMaxChunk * 4, cudaHostAllocDefault) != cudaSuccess) {
        io_h_ = nullptr;
        err = "cannot pin the prompt's staging";
        return false;
    }
    cublasHandle_t h = nullptr;
    if (cublasCreate(&h) != CUBLAS_STATUS_SUCCESS) {
        err = "cannot open cuBLAS for the prompt path";
        return false;
    }
    blas_ = h;
    cublasSetMathMode(h, CUBLAS_DEFAULT_MATH);
    selective_ = m_.tier() && !m_.tier()->peer() && none_mxfp4(m_.pack().experts, m_.geo().n_moe);
    routed_measure();
    return open_bounce(err);
}

// Placement budget before sharing buffers (the staging apart).
uint64_t PromptPath::buffer_bytes(const Geometry& g, int64_t context, int rows) {
    const int64_t R = rows, P = R * g.n_used;
    uint64_t sum = prompt_work_bytes(g, rows, context, false);
    sum += input_bytes(g, R, false);
    // Keep placement stable by budgeting the optional expert IDs even when the prompt omits them.
    sum += 16 + bk::moe_sort_scratch((int) P, g.n_expert) + 2 * (uint64_t) (g.n_expert + 1) * 4 + 3 * (uint64_t) P * 4 + 6 * 256;
    sum += 2 * (uint64_t) g.n_moe * g.n_expert * sizeof(void*);
    sum += kBlasWorkspace;
    return sum + 32 * kMiB;   // the allocations' granules
}

uint64_t PromptPath::reserve_bytes(const Geometry& g, int64_t context) {
    return buffer_bytes(g, context, kHomeChunk) + kMargin;
}

uint64_t PromptPath::work_bytes(int rows) const { return buffer_bytes(m_.geo(), m_.context(), rows); }

uint64_t PromptPath::layout_savings(int rows) const {
    const Geometry& g = m_.geo();
    const uint64_t budget = prompt_work_bytes(g, rows, m_.context(), false) + input_bytes(g, rows, false);
    const uint64_t used = prompt_work_bytes(g, rows, m_.context(), true) + input_bytes(g, rows, true);
    return budget > used ? budget - used : 0;
}

void* PromptBuffers::take(size_t bytes, bool& ok) {
    if (!ok) return nullptr;
    const size_t n = (std::max<size_t>(bytes, 16) + 255) & ~size_t(255);
    if (n > left) return core::device_take(owned, bytes, ok);
    // Carve from the end. The untouched prefix holds the shallowest displaced experts.
    left -= n;
    return base + left;
}

cudaError_t PromptPath::alloc_all(int n) {
    const Geometry& g = m_.geo();
    const int64_t R = rows_, P = R * g.n_used;
    // When both fit in the loan, put work at the deep end. The first layers have many
    // copies there and we can read them before work starts. On a smaller loan take staging first.
    const size_t bytes = staging_bytes();   // includes a zeroed page past the last blob
    const bool peer_direct = std::any_of(direct_.begin(), direct_.end(), [](char d) { return d != 0; });
    bool ok = true;
    // Peer-to-peer DMA requires cudaMalloc memory: ExpertTier's segmented VMM arena grants access only to the main card.
    // Keep staging out of the loan when direct peer copies are active, falling back to the loan if free VRAM is tight.
    const auto take_staging = [&] {
        if (!peer_direct) return (uint8_t*) bufs_.take(bytes, ok);
        if (!ok) return (uint8_t*) nullptr;
        size_t free_b = 0, total_b = 0;
        const uint64_t floor_b = m_.tier() ? m_.tier()->free_floor() : 0;
        if (core::gpu_mem_info(&free_b, &total_b) == cudaSuccess && free_b >= floor_b && free_b - floor_b >= bytes) {
            bool own_ok = true;
            void* p = core::device_take(bufs_.owned, bytes, own_ok);
            if (own_ok) return (uint8_t*) p;
        }
        const cudaError_t last = cudaPeekAtLastError();
        if (last != cudaSuccess && last != cudaErrorMemoryAllocation) {
            ok = false;
            return (uint8_t*) nullptr;
        }
        if (last == cudaErrorMemoryAllocation) (void) cudaGetLastError();
        return (uint8_t*) bufs_.take(bytes, ok);
    };
    // A sliced pass's expert rows are one large block beside the staging: the larger of the two first, as blocks_need counts.
    const size_t run = n > 1 ? (size_t) n * P * g.n_latent * sizeof(float) : 0;
    const bool deep = run == 0 && stage_n_ > 0 && !peer_direct && bufs_.left >= bytes + prompt_work_bytes(g, rows_, m_.context(), true);
    if (run > bytes) pass_out_ = (float*) bufs_.take(run, ok);
    if (stage_n_ > 0 && !deep) staging_ = take_staging();
    if (run > 0 && run <= bytes) pass_out_ = (float*) bufs_.take(run, ok);
    slices_bytes_ += run;
    if (ok) ok = work_layout(*w_, g, rows_, m_.context(), bufs_);
    if (ok && deep) staging_ = take_staging();
    const auto a = [&](size_t b) { return bufs_.take(b, ok); };
    // Keep the tier budget. Products run in order, so the router can borrow the routed
    // output. Once the experts have been combined, the latent, indexer and key products
    // can use the update if the normalized latent lives separately in xr. The products
    // writing the update use xa beyond the scan output (attention has finished reading xa).
    const int64_t width = std::max<int64_t>(g.n_embd, (int64_t) g.n_head * g.head_dim);
    const size_t half = (size_t) R * g.n_embd * sizeof(uint16_t);
    own_scan_bufs_ = false;
    inp_alias_ = ok && w_->latn == w_->xr && 2 * g.gdp.out_cols() <= g.n_embd && mx::act_bytes(R, width) <= half &&
                 input_bytes(g, R, true) <= 2 * half;
    if (inp_alias_) {
        route_act_ = reinterpret_cast<uint16_t*>(w_->routed);
        act_ = reinterpret_cast<uint16_t*>(w_->upd);
        out_act_ = reinterpret_cast<uint16_t*>(w_->xa) + R * g.n_embd;
    } else {
        route_act_ = act_ = out_act_ = (uint16_t*) a(input_bytes(g, R, true));
    }
    bounds1_ = (int32_t*) a(8);
    blk1_ = (int32_t*) a(8);
    eb_.sort_scr = a(bk::moe_sort_scratch((int) P, g.n_expert));
    eb_.bounds = (int32_t*) a((size_t) (g.n_expert + 1) * 4);
    eb_.tok = (int32_t*) a((size_t) P * 4), eb_.dst = (int32_t*) a((size_t) P * 4);
    eb_.xq_h = w_->proj;
    eb_.blk = (int32_t*) a((size_t) (g.n_expert + 1) * 4);
    up_ptrs_ = (const void**) a((size_t) g.n_moe * g.n_expert * sizeof(void*));
    dn_ptrs_ = (const void**) a((size_t) g.n_moe * g.n_expert * sizeof(void*));
    blas_ws_ = a(kBlasWorkspace);
    if (!ok) {
        const cudaError_t status = cudaGetLastError();
        return status == cudaSuccess ? cudaErrorUnknown : status;
    }
    plan_rows_ = 0;
    return staging_ ? cudaMemsetAsync(staging_, 0, bytes, copy_) : cudaSuccess;
}

void PromptPath::free_all() {
    // No transfer may outlive the scratch it uses, including the initial clear on an error path.
    if (copy_) cudaStreamSynchronize(copy_);
    if (kv_copy_) cudaStreamSynchronize(kv_copy_);
    file_ring_.begin_pass();   // drops what an unfinished pass had read ahead
    file_on_ = false;
    for (void* p : bufs_.owned) cudaFree(p);
    bufs_.owned.clear();
    batch_dst_.clear(), batch_src_.clear(), batch_len_.clear();   // what an error left unsent
    bufs_.base = nullptr;
    bufs_.left = 0;
    staging_ = nullptr;
    stage_n_ = 0;
    if (kv_stage_) {
        if (!kv_stage_loan_) cudaFree(kv_stage_);
        kv_stage_loan_ = false;
        kv_stage_ = nullptr;
    }
    kv_stage_cap_ = 0;
    kv_pass_end_ = 0;
    kv_chunk_end_ = 0;
    kv_pass_staged_ = 0;
    kv_pass_layer_ = -1;
    kv_copy_pending_ = false;
    *w_ = Work{};
    eb_ = ExpertBufs{};
    chunks_.clear();
    pass_eb_ = ExpertBufs{};
    pass_xq_ = nullptr, pass_out_ = nullptr, slices_bytes_ = 0;
    tail_streams_ = nullptr, tail_io_ = nullptr, tail_rows_ = 0;   // (the buffers are in bufs_)
    log_gdp_tc_summary(); gdp_tc_scr_ = nullptr, gdp_tc_bytes_ = 0;
    hold_ = false;
    inp_alias_ = false;
    own_scan_bufs_ = false;
}

int PromptPath::pass_rows() const { return m_.experts()->all_on_card() ? kMaxChunk : room_rows_; }

void PromptPath::use(int s) {
    const bool tail = s >= pass_cap();   // the short last chunk's
    w_->streams = tail ? tail_streams_ : chunks_[(size_t) s].streams;
    w_->io = tail ? tail_io_ : chunks_[(size_t) s].io;
    if (tail || !chunks_[(size_t) s].lat) return;
    const Chunk& c = chunks_[(size_t) s];
    w_->lat = c.lat, w_->rw = c.rw, w_->ex_rows = c.ex_rows, w_->ids = c.ids;
}

bool PromptPath::ping_direct_peers(std::string& err) {
    core::ExpertTier* tier = m_.tier();
    if (!tier || peer_ping_.empty() || direct_.empty() || bounce_.st.empty()) return true;
    const PeerPingStatus st =
        ping_peer_words(peer_ping_targets(*tier, direct_, bounce_.st), peer_ping_, CudaPeerPingOps{});
    if (!st.ok) {
        err = st.err;
        return false;
    }
    return true;
}

bool PromptPath::begin(cudaStream_t st, int rows, bool& windows, std::string& err, int pass_chunks, int left) {
    if (!ping_direct_peers(err)) return false;
    last_peer_ping_ = std::chrono::steady_clock::now();
    rows = std::max(rows, expect_);
    // the buffers' rows: the read's, in steps of kMinChunk, at most kMaxChunk
    if (!began_) fit_ = cap_;   // a fresh read tries the widest buffers again
    // A sliced plan counts its passes over the read it was made for: a longer one is planned again, at any width.
    const bool longer = began_ && sliced_ && std::max(rows, left) > planned_;
    if (longer) fit_ = kMaxChunk;
    const int want = std::min(fit_, (std::max(rows, 1) + kMinChunk - 1) / kMinChunk * kMinChunk);
    const int total_rows = pass_chunks > 1 ? pass_chunks * want : rows;
    if (began_ && !longer && !aged_ && rows_ >= want && (pass_chunks <= 1 || pass_cap() >= pass_chunks) &&
        tier_epoch_ == m_.tier()->backing_epoch() && take_open(st, total_rows)) return true;
    if (began_ && !end(st, err)) return false;
    rows_ = want;
    const Geometry& g = m_.geo();
    core::ExpertTier* tier = m_.tier();
    const int NE = g.n_expert, NL = g.n_moe;
    const uint64_t slot = m_.stage_slot();
    if (cudaStreamSynchronize(st) != cudaSuccess || !m_.experts()->prompt_begin(st, err, /*drain_restore=*/false) ||
        cudaStreamSynchronize(st) != cudaSuccess) {
        if (err.empty()) err = "the session stream failed";
        return false;
    }
    tier->settle(/*drain_restore=*/false);
    bool shrunk = false;
    bool ext_lent = false;
    struct ExtLoanGuard {
        PromptPath* self = nullptr;
        core::ExpertTier* tier = nullptr;
        cudaStream_t st = nullptr;
        std::string* err = nullptr;
        bool active = false;
        ~ExtLoanGuard() noexcept {
            if (active && tier && tier->ext_lent_bytes() > 0) {
                try {
                    const cudaError_t se = st ? cudaStreamSynchronize(st) : cudaSuccess;
                    const cudaError_t ce = self->copy_ ? cudaStreamSynchronize(self->copy_) : cudaSuccess;
                    self->free_all();
                    std::string rerr;
                    if (se != cudaSuccess || ce != cudaSuccess) {
                        rerr = std::string("stream sync failed during ext loan unwind: ") +
                               cudaGetErrorString(se != cudaSuccess ? se : ce);
                    } else if (!tier->reclaim(rerr, true) && rerr.empty()) {
                        rerr = "failed to reclaim ext loan";
                    }
                    if (!rerr.empty() && err) {
                        if (err->empty()) *err = rerr;
                        else *err += " (" + rerr + ")";
                    }
                } catch (...) {}
            }
        }
    } ext_guard{this, tier, st, &err, false};
    const auto fallback = [&] {
        ext_guard.active = false;
        free_all();
        limit_ = kSlicedChunks, cap_ = kMaxChunk;
        if (!restore_tier(st, err, boundary_)) return false;
        basalt::log::warn("basalt mistral5", "no room for prompt buffers and staging, reading in decode windows");
        windows = true;
        room_rows_ = kMaxChunk;
        return true;
    };
    const auto most_off = [&] {
        int most = 0;
        for (int l = 0; l < NL; ++l) {
            int n = 0;
            for (int e = 0; e < NE; ++e) n += tier->locate(l, e).dev == nullptr;
            most = std::max(most, n);
        }
        return most;
    };
    // During an external loan the other program can already be using the reserve. Stage one layer at a time
    // and pay for the whole prompt from the remaining copies, counting only segments closed for this prompt.
    boundary_ = m_.vram_loan() ? tier->mapped_base() : -1;
    banks_ = boundary_ >= 0 ? 1 : 2;
    const auto savings = [&] { return layout_savings(rows_); };
    sliced_ = false;
    slice_ = kSlice;
    // Slices are what a card short of memory reads in, and their width sets the passes over the experts: they count the
    // buffers as laid out. Otherwise the full budget is kept, as at the start's placement.
    const auto own_bytes = [&] { return work_bytes(rows_) + kMargin - (sliced_ ? savings() : 0); };
    const auto saved = [&] { return sliced_ ? 0 : savings(); };   // what the layout leaves of `own`
    uint64_t own = own_bytes();
    // An external loan unmaps whole segments. Only the ordinary scratch loan can retain displaced copies.
    int staged_layers = boundary_ >= 0 || selective_ ? 0 : (tier->peers().empty() ? 4 : 2);
    const bool direct_staging = boundary_ < 0 && std::any_of(direct_.begin(), direct_.end(), [](char d) { return d != 0; });
    int most = most_off();
    off_host_.assign((size_t) NL * NE, nullptr);
    routed_ = most > 0 && rows <= rows_ && routed_pays(rows);
    // the full-width chunks beside the first one of a pass (a pass copies each layer's experts in once for all of them) and the
    // stream of the short last piece when the read has one to ride (ride()): that piece is not one of the pass limit's chunks.
    // The piece's stream is sized in steps of kMinChunk like every other buffer, so a kernel that reads the padding of its last
    // tile stays inside it.
    const bool shared = boundary_ < 0 && most > 0 && !selective_;
    int tail_rows = shared && !routed_ && ride_ > 0 ? (ride_ + kMinChunk - 1) / kMinChunk * kMinChunk : 0;
    rode_ = ride_ > 0;
    const auto whole = [&] {   // the chunks of the read that are not its riding piece, at the buffers' present width
        const int rem = total_rows % rows_;
        return std::max(1, (total_rows + rows_ - 1) / rows_ - (tail_rows > 0 && rem > 0 && rem <= ride_ ? 1 : 0));
    };
    const int chunks = shared ? std::min(pass_limit(), (total_rows + rows_ - 1) / rows_) : 1;
    const uint64_t extra_per_row = (chunks - 1) * pass_row_bytes(g);
    uint64_t extra = shared ? ((uint64_t) (std::min(pass_limit(), whole()) - 1) * rows_ + (uint64_t) tail_rows) * pass_row_bytes(g) : 0;
    for (int round = 0;; ++round) {
        size_t free_b = 0, total_b = 0;
        if (core::gpu_mem_info(&free_b, &total_b) != cudaSuccess) {
            err = "cannot query free memory for the prompt path";
            return false;
        }
        const uint64_t lent_b = tier->lent_bytes();
        free_b += lent_b;
        const uint64_t avail = boundary_ >= 0 ? (uint64_t) (boundary_ - tier->mapped_base())
                                              : free_b > tier->free_floor() ? free_b - tier->free_floor() : 0;
        // above the tier's floor, with one block (the loan or the free memory beside it) as large as the staging
        const uint64_t staging = banks_ * (uint64_t) stage_of(most) * slot;
        const uint64_t sav = saved();
        // For eligible ext_-loan tiers, preserve the multi-chunk pass count that freeing ext_ would admit, and skip
        // both lend_ext and shrink while even freeing all of ext_ cannot satisfy the current (own, extra, rows_).
        bool skip_shrink = false;
        uint64_t full_short_b = 0;
        uint64_t loan_extra = extra;
        const bool can_lend = tier_can_lend_for_prompt(tier->frozen());
        const bool ext_eligible = can_lend && boundary_ < 0 && !ext_lent && !shrunk && !tier->partial_lend() && tier->can_lend_ext();
        if (ext_eligible) {
            const uint64_t full_free = free_b + (uint64_t) std::max<int64_t>(0, tier->mapped_ext());
            const uint64_t avail_full = full_free > tier->free_floor() ? full_free - tier->free_floor() : 0;
            const int most_full = tier->most_off_without_ext(NL);
            const uint64_t staging_full = banks_ * (uint64_t) stage_of(most_full) * slot;
            if (avail_full < own + extra + staging_full) {
                skip_shrink = true;
                full_short_b = own + extra + staging_full - avail_full;
            } else {
                const uint64_t stream_b = (uint64_t) rows_ * pass_row_bytes(g);
                const uint64_t tail_b = (uint64_t) tail_rows * pass_row_bytes(g);
                int target_pass = 1;
                if (most_full > 0 && !routed_ && !sliced_ && !selective_ && rows > rows_) {
                    const uint64_t held_full = tier->free_floor() + (own > sav ? own - sav : 0) + staging_full + tail_b;
                    target_pass = room_chunks(full_free, held_full, stream_b, whole(), kMaxPass);
                }
                const uint64_t pass_need = (uint64_t) (target_pass - 1) * stream_b + tail_b;
                loan_extra = std::max(extra, pass_need > sav ? pass_need - sav : 0);
            }
        }
        const uint64_t need = prompt_need(own, sav, loan_extra, staging, most > 0 ? staging + kStageRoom : 0, avail,
                                          lent_b, tier->free_floor(), direct_staging);
        if (avail >= need) break;
        if (boundary_ < 0 && m_.reclaim_idle_kv(nullptr, 0, idle_kv_prompt_need_vram(need, lent_b), tier->free_floor(), false)) {
            round = -1;
            continue;
        }
        // without partial_lend (homes on the card, or non-VMM copies), borrow only the needed tail of ext_ as
        // temporary scratch first; fall back to shrinking all ext_ slots if even the full ext_ tail is not enough.
        if (ext_eligible && !skip_shrink) {
            if (tier->lend_ext(own + loan_extra, NL, slot, routed_ ? kRoutedStage : sliced_ ? slice_ : selective_ ? iq::kGroup : 0)) {
                ext_lent = true;
                ext_guard.active = true;
                extra = loan_extra;
                most = most_off();
                round = -1;
                continue;
            }
            if (tier->tier_failed()) {
                err = "could not borrow the expert copies for the prompt";
                return false;
            }
        }
        if (can_lend && !shrunk && !skip_shrink && !tier->partial_lend()) {
            shrunk = true;
            if (ext_lent) {
                std::string re;
                if (!tier->reclaim(re, false)) {
                    err = re;
                    return false;
                }
                ext_lent = false;
                ext_guard.active = false;
            }
            tier->shrink();
            tier->settle(/*drain_restore=*/false);
            most = most_off();
            round = -1;
            continue;
        }
        // lending takes the deepest slots first, so the staging grows only once the layers with the fewest copies give
        // some up: each round asks for what the experts off the card need by then
        const uint64_t short_b = skip_shrink ? full_short_b : (need - avail);
        // The launch margin stays outside the buffers. Keep displaced copies there too,
        // subject to the untouched range after the actual allocations.
        const bool lent = can_lend && round < 8 && tier->partial_lend() &&
                          (boundary_ >= 0 ? tier->lend_bytes(short_b) : tier->lend(need, true, sav + kMargin, staged_layers));
        if (tier->tier_failed()) {
            err = "could not move the expert copies for the prompt";
            return false;
        }
        if (can_lend && !lent && !shrunk && !skip_shrink && boundary_ < 0 && tier->partial_lend() && tier->mapped_ext() > 0) {
            shrunk = true;
            tier->shrink();
            tier->settle();
            most = most_off();
            round = -1;
            continue;
        }
        if (!lent && tail_rows > 0) {   // the riding piece's stream goes first, and the chunks' streams are asked for as a read without
            tail_rows = 0;              // a rider asks: its first pass is the first of the passes the chunks spread over evenly
            const int total = (total_rows + rows_ - 1) / rows_, passes = (total + pass_limit() - 1) / pass_limit();
            extra = most > 0 ? (uint64_t) (std::min(pass_limit(), (total + passes - 1) / passes) - 1) * rows_ * pass_row_bytes(g) : 0;
            round = -1;
            continue;
        }
        if (!lent && routed_) {   // no room even for this: the read takes the way of a longer one
            routed_ = false, round = -1;
            continue;
        }
        if (!lent && extra > 0) {   // the extra chunks' streams are only worth the room the card can give for them: one chunk fewer
            extra -= std::min<uint64_t>(extra, rows_ * pass_row_bytes(g));
            round = -1;
            continue;
        }
        if (!lent && rows_ > kMinChunk) {
            // sliced, each pass reads every expert again: the widest that fits, a step at a time
            rows_ = fit_ = std::max(kMinChunk, sliced_ ? rows_ - kMinChunk : rows_ / 2);
            if (!sliced_)
                basalt::log::info("basalt mistral5", "prompt path: chunks of %d rows (the card is %llu MiB short for wider)", rows_,
                                  (unsigned long long) (short_b >> 20));
            own = own_bytes();
            // Retry the shared expert pass at the new width. Its extra streams shrank too.
            extra = sliced_ ? 0 : rows_ * extra_per_row;
            round = -1;
            continue;
        }
        if (!lent && !sliced_ && tier->most_off_without_ext(NL) > kSlice && can_slice()) {   // a layer in slices: the staging no longer grows with the experts
            sliced_ = true, staged_layers = 0;   // (the riding piece's stream is given up by here: a sliced pass has none)
            rows_ = want, fit_ = kMaxChunk;   // the widest sliced chunk is still to be found
            own = own_bytes(), extra = 0;
            round = -1;
            continue;
        }
        if (!lent && sliced_ && slice_ > kMinSlice) {   // narrower slices: smaller banks
            slice_ /= 2;
            rows_ = want, fit_ = kMaxChunk;
            own = own_bytes();
            round = -1;
            continue;
        }
        if (!lent) {
            basalt::log::warn("basalt mistral5", "prompt path: %llu MiB short after %d lends (%d experts a layer off the card)",
                              (unsigned long long) (short_b >> 20), round, most);
            return fallback();
        }
        tier->settle(/*drain_restore=*/false);
        most = most_off();
    }
    // The chunks keep the single-chunk row boundaries (each takes the rows one chunk after the other would), so a pass of
    // several reads the same numbers. Their streams were lent room above where the tier could give it; else the room left.
    int pass = 1;
    asked_ = 1;
    const int read = std::max(total_rows, left);
    if (sliced_) {
        if (!plan_slices(read, pass, err)) return false;
        planned_ = read;
        most = most_off();
        asked_ = (read + rows_ - 1) / rows_;
    }
    if (boundary_ < 0 && !sliced_ && most > 0 && total_rows > rows_) asked_ = whole();
    if (boundary_ < 0 && !sliced_ && !selective_ && most > 0 && total_rows > rows_) {
        size_t free_b = 0, total_b = 0;
        if (core::gpu_mem_info(&free_b, &total_b) != cudaSuccess) {
            err = "cannot query free memory for prompt passes";
            return false;
        }
        // The buffers take their products' shared layout, savings() less than own (the full budget the start's placement keeps):
        // the other chunks' streams fit beside what the buffers take.
        const uint64_t held = tier->free_floor() + own - savings() + banks_ * (uint64_t) most * slot + (uint64_t) tail_rows * pass_row_bytes(g);
        free_b += tier->lent_bytes();
        pass = room_chunks(free_b, held, (uint64_t) rows_ * pass_row_bytes(g), whole(), kMaxPass);
    }
    if (!m_.experts()->prompt_begin(st, err, /*drain_restore=*/false) || cudaStreamSynchronize(st) != cudaSuccess) return false;
    bufs_.base = tier->lent_data();
    // If sharing saves the entire loan (and, with direct peer staging, outside VRAM holds staging, work, and pass
    // streams above the floor), the allocations fit outside it. Protect even its last slot.
    const uint64_t loan = tier->lent_bytes();
    const uint64_t sav = saved();   // (slices spent the savings on their width)
    stage_n_ = stage_of(most);
    small_ = routed_;   // neither its staging nor its tables hold what a pass needs
    uint64_t free_out_b = 0, need_outside = 1;
    if (direct_staging && loan > 0 && loan <= sav) {
        size_t free_out = 0, total_out = 0;
        const uint64_t pass_est = ((uint64_t) (pass - 1) * rows_ + (uint64_t) tail_rows) * pass_row_bytes(g);
        need_outside = tier->free_floor() + (stage_n_ > 0 ? staging_bytes() : 0) + (own > sav ? own - sav : 0) + pass_est;
        if (core::gpu_mem_info(&free_out, &total_out) == cudaSuccess) free_out_b = free_out;
        else (void) cudaGetLastError();
    }
    const bool protect = !tier->ext_lent_bytes() && protect_loan(loan, sav, free_out_b, need_outside, direct_staging);
    bufs_.left = protect ? 0 : loan;
    // The room for the slices' buffers was there but in pieces: fewer chunks, then a narrower one. The staging's clear may
    // have written over lent copies, so the loan ends first.
    const auto narrower = [&] {
        free_all();
        ext_guard.active = false;   // restore_tier ends its loan
        if (pass > 1) limit_ = pass / 2;
        else cap_ = std::max(kMinChunk, rows_ * 3 / 4 / kMinChunk * kMinChunk);
        const bool ok = restore_tier(st, err, boundary_) && begin(st, rows, windows, err, pass_chunks, left);
        limit_ = kSlicedChunks, cap_ = kMaxChunk;   // (after an error too)
        return ok;
    };
    const cudaError_t status = alloc_all(sliced_ ? pass : 1);
    if (status != cudaSuccess) {
        cudaGetLastError();
        if (status == cudaErrorMemoryAllocation) return sliced_ && (pass > 1 || rows_ > kMinChunk) ? narrower() : fallback();
        free_all();
        err = std::string("cannot prepare the prompt buffers: ") + cudaGetErrorString(status);
        return false;
    }
    chunks_.assign(1, {w_->streams, w_->io});
    if (sliced_ && pass > 1) {
        if (!open_pass(pass)) {
            const cudaError_t e = cudaGetLastError();
            if (e == cudaErrorMemoryAllocation) return narrower();
            free_all();
            err = std::string("cannot allocate the prompt pass: ") + cudaGetErrorString(e);
            return false;
        }
        use(0);
    }
    for (int s = 1; !sliced_ && s < pass; ++s) {
        bool ok = true;
        float* sb = (float*) bufs_.take((size_t) rows_ * kStreams * g.n_embd * 4, ok);
        int32_t* io = ok ? (int32_t*) bufs_.take((size_t) 2 * rows_ * 4, ok) : nullptr;
        if (!ok) {   // fewer chunks a pass: those that fit
            if (cudaGetLastError() == cudaErrorMemoryAllocation) break;
            free_all();
            err = "cannot allocate the prompt pass";
            return false;
        }
        chunks_.push_back({sb, io});
    }
    if (tail_rows > 0) {   // the short last chunk's streams, sized to it; none when the card has no room for them
        bool ok = true;
        float* sb = (float*) bufs_.take((size_t) tail_rows * kStreams * g.n_embd * 4, ok);
        int32_t* io = ok ? (int32_t*) bufs_.take((size_t) 2 * rows_ * 4, ok) : nullptr;
        if (ok) {
            tail_streams_ = sb, tail_io_ = io, tail_rows_ = tail_rows;
        } else if (cudaGetLastError() != cudaErrorMemoryAllocation) {
            free_all();
            err = "cannot allocate the prompt pass";
            return false;
        }
    }
    if (pass_slots() > 1) {
        const std::string tail = tail_streams_ ? ", and a short last one of up to " + std::to_string(tail_rows_) + " rows" : "";
        basalt::log::info("basalt mistral5", "prompt path: passes of %d chunks of %d rows%s (the experts off the card copied in once a "
                          "pass)", pass_cap(), rows_, tail.c_str());
    }
    // A direct host KV read can stall an entire pass. Give one layer priority over the optional
    // scan buffers, before lent_copy assigns the remaining prefix to displaced experts.
    if (m_.kv_host_vmm() && !protect && boundary_ < 0 && bufs_.base && bufs_.left && m_.context() > 0) {
        size_t free_b = 0, total_b = 0;
        const cudaError_t mem = core::gpu_mem_info(&free_b, &total_b);
        if (mem != cudaSuccess && mem != cudaErrorMemoryAllocation) {
            free_all();
            err = std::string("cannot query free memory for host KV staging: ") + cudaGetErrorString(mem);
            return false;
        }
        if (mem != cudaSuccess) (void) cudaGetLastError();
        const uint64_t keep = tier->free_floor() + kKvStageMargin;
        const uint64_t spare = mem == cudaSuccess && free_b > keep ? free_b - keep : 0;
        const uint64_t bytes = kv_stage_loan_bytes((uint64_t) m_.context(), kv_row_bytes(m_.kv_fmt()), bufs_.left, spare);
        if (bytes) {
            bufs_.left -= bytes;
            kv_stage_ = bufs_.base + bufs_.left;
            kv_stage_cap_ = bytes;
            kv_stage_loan_ = true;
        }
    }
    uint64_t untouched = 0;
    if (!alloc_scan_fork(protect, protect ? loan : bufs_.left, kMargin, untouched, err)) return false;
    if (!alloc_gdp_tc_buf(protect, untouched, kMargin, untouched, err)) return false;
    int reused = 0, ready = 0, files = 0;
    ram_.assign((size_t) NL, {});
    std::vector<const void*> up((size_t) NL * NE), dn((size_t) NL * NE);
    stage_units_.clear();
    first_unit_.assign((size_t) NL + 1, 0);
    for (int l = 0; l < NL; ++l) {
        int k = 0, nb = 0, tail = stage_n_;
        first_unit_[(size_t) l] = (int) stage_units_.size();
        stage_units_.push_back({l, 0, 0, 0, NE});
        const int occupied = l < banks_ ? 0 : (int) ram_[(size_t) l - banks_].size();
        for (int e = 0; e < NE; ++e) {
            const core::ExpertTier::Source src = tier->locate(l, e);
            const uint8_t* dev = src.dev;
            if (!dev) {
                dev = tier->lent_copy(l, e, untouched);
                if (dev) ++reused;
            }
            if (!dev && !selective_) {
                off_host_[(size_t) l * NE + e] = tier->host_blob(l, e);
                // no pair reads a routed read's entry before the layer that stages it writes it
                if (routed_ && off_host_[(size_t) l * NE + e]) dev = staging_;
            }
            if (!dev && !selective_) {
                if (sliced_ && k == stage_n_) {   // the slice's bank is full: the next slice starts at this expert
                    stage_units_.back().k1 = (int) ram_[(size_t) l].size(), stage_units_.back().e1 = e;
                    stage_units_.push_back({l, stage_units_.back().k1, 0, e, NE});
                    k = 0;
                }
                const size_t bank = (stage_units_.size() - 1) % (size_t) banks_;
                Staged x{0, tier->host_blob(l, e), m_.pack().experts[(size_t) l].blob_bytes};
                x.batch = x.host && tier->pinned_blob(l, e) != nullptr;
                if (x.host && !src.peer && !tier->ram_blob(l, e)) {
                    x.file = true, x.at = m_.pack().experts_range.offset + m_.pack().experts[(size_t) l].offset + (uint64_t) e * x.bytes;
                    ++files;
                }
                if (!x.host) {   // a second card's home
                    if (!src.peer || nb >= bounce_.n) {
                        free_all();
                        err = "expert " + std::to_string(e) + " of layer " + std::to_string(l) + " has no place to copy from";
                        return false;
                    }
                    x.peer = src.peer, x.card = tier->home_card(l, e), x.bk = nb++;
                }
                // Layers 0 and 1 start at the front of each staging half. Store displaced
                // copies for layers 2 and 3 at the back, clear of the first layer in that half.
                const uint8_t* save = nullptr;
                if (l < staged_layers && x.host && tail > occupied) {
                    const uint8_t* src_ptr = tier->lent_copy(l, e, loan);
                    const uintptr_t src_addr = (uintptr_t) src_ptr, begin = (uintptr_t) staging_;
                    // The initial clear has already consumed any slot overlapping staging.
                    if (src_ptr && (src_addr + x.bytes <= begin || src_addr >= begin + staging_bytes())) save = src_ptr;
                }
                x.k = save && l >= banks_ ? --tail : k++;
                uint8_t* to = staging_ + (bank * stage_n_ + x.k) * slot;
                dev = to;
                if (save) {
                    if (cudaMemcpyAsync(to, save, x.bytes, cudaMemcpyDeviceToDevice, copy_) != cudaSuccess) {
                        free_all();
                        err = "cannot stage a displaced expert";
                        return false;
                    }
                    x.ready = true;
                    ++ready;
                }
                ram_[(size_t) l].push_back(x);
            }
            up[(size_t) l * NE + e] = dev;
            if (dev) dn[(size_t) l * NE + e] = dev + m_.pack().experts[(size_t) l].layout.down_off;
        }
        stage_units_.back().k1 = (int) ram_[(size_t) l].size();
    }
    first_unit_[(size_t) NL] = (int) stage_units_.size();
    if (ready) {
        basalt::log::info("basalt mistral5", "prompt path: %d first-pass experts staged on the card", ready);
        if (cudaStreamSynchronize(copy_) != cudaSuccess) {
            free_all();
            err = "cannot finish staging displaced experts";
            return false;
        }
    }
    if (reused)
        basalt::log::info("basalt mistral5", "prompt path: reading %d experts from the unused %llu MiB of the loan", reused,
                          (unsigned long long) (untouched >> 20));
    if (selective_ && stage_n_ > 0 && tier->reads_open()) open_chosen();
    if (files && !sliced_) open_files();   // (its reads go by whole layers: slices copy from the mapped file)
    file_on_ = files > 0 && !sliced_ && file_ring_.is_open();
    up_h_ = std::move(up), dn_h_ = std::move(dn);
    if (!write_tables(st) || (routed_ && cudaStreamSynchronize(copy_) != cudaSuccess)) {   // (a routed read fills on `st` what `copy_` clears)
        free_all();
        err = "cannot write the prompt's expert tables";
        return false;
    }
    if (sliced_)
        basalt::log::info("basalt mistral5", "prompt path: chunks of %d rows, each layer's experts in slices of %d", rows_, slice_);
    limit_ = kSlicedChunks;
    fit_ = std::min(fit_, cap_), cap_ = kMaxChunk;   // (a retry's width holds for this read)
    ext_guard.active = false;
    tier_epoch_ = tier->backing_epoch();
    began_ = true;
    // what a pass held for want of room, until a pass holds as many chunks again as were asked for
    room_rows_ = room_after(room_rows_, pass_cap() * rows_, asked_ * rows_, kMaxChunk, pass_limit() * kMaxChunk);
    return true;
}

bool PromptPath::end(cudaStream_t st, std::string& err, bool defer_peer) {
    if (!began_) {
        const bool has_def = m_.tier() && m_.tier()->has_deferred_restore();
        return core::drain_deferred_on_end(began_, defer_peer, has_def,
                                           [&] { return restore_tier(st, err, /*boundary=*/-1, /*defer_peer=*/false); });
    }
    began_ = aged_ = false;
    tier_epoch_ = 0;
    routed_end();
    if (chosen_n_)
        basalt::log::info("basalt mistral5", "prompt experts: %lld chosen, %lld copied in, %lld of them from the file", (long long) chosen_n_,
                          (long long) chosen_copied_, (long long) chosen_file_);
    chosen_n_ = chosen_copied_ = chosen_file_ = 0;
    const cudaError_t se = cudaStreamSynchronize(st);
    const cudaError_t ce = copy_ ? cudaStreamSynchronize(copy_) : cudaSuccess;
    free_all();
    if (se != cudaSuccess || ce != cudaSuccess) {
        err = std::string("prompt stream sync failed before tier restore: ") +
              cudaGetErrorString(se != cudaSuccess ? se : ce);
        return false;
    }
    return restore_tier(st, err, boundary_, defer_peer);
}

uint64_t PromptPath::held_bytes() const {
    if (!began_) return 0;
    return work_bytes(rows_) + slices_bytes_ + (staging_ ? staging_bytes() : 0);
}

bool PromptPath::restore_tier(cudaStream_t st, std::string& err, int64_t boundary, bool defer_peer) {
    if (!m_.experts()->release_copies(st, err)) return false;
    core::ExpertTier* tier = m_.tier();
    if (boundary >= 0) {
        if (!tier->reclaim_to(boundary, err)) return false;
        defer_peer = false;
    } else {
        // Only a capacity shortfall can leave the copies lent. Decode windows can still read the experts from RAM.
        bool no_room = false;
        if (!tier->reclaim(err, true, &no_room, defer_peer)) {
            if (!no_room) return false;
            basalt::log::warn("basalt mistral5", "the caches kept part of the expert copies: %s", err.c_str());
            err.clear();
        }
        if (!m_.vram_loan() && !tier->grow(/*live_fit=*/true)) {
            err = "cannot restore the expert tier copies after the prompt";
            return false;
        }
    }
    if (!m_.experts()->prompt_begin(st, err, /*drain_restore=*/!defer_peer)) return false;
    if (cudaStreamSynchronize(st) == cudaSuccess) return true;
    err = "cannot restore the expert tables after the prompt";
    return false;
}

void PromptPath::stage(const int32_t* tokens, int rows, int64_t pos0, cudaStream_t st) {
    cudaEventSynchronize(staged_);
    for (int i = 0; i < rows; ++i) {
        io_h_[i] = tokens ? tokens[i] : 0;
        io_h_[kMaxChunk + i] = (int32_t) (pos0 + i);
    }
    Work& w = *w_;
    cudaMemcpyAsync(w.io, io_h_, (size_t) rows * 4, cudaMemcpyHostToDevice, st);
    cudaMemcpyAsync(w.io + w.R, io_h_ + kMaxChunk, (size_t) rows * 4, cudaMemcpyHostToDevice, st);
    cudaEventRecord(staged_, st);
}

bool PromptPath::issue(int u, int rows, cudaStream_t st, std::string& err) {
    const Unit& unit = stage_units_[(size_t) u];
    const int l = unit.l, b = u % banks_;
    const std::span<Staged> staged = std::span(ram_[(size_t) l]).subspan((size_t) unit.k0, (size_t) (unit.k1 - unit.k0));
    if (u == 0 && !peer_ping_.empty()) {
        const auto now = std::chrono::steady_clock::now();
        if (now - last_peer_ping_ >= std::chrono::milliseconds(1500)) {
            if (!ping_direct_peers(err)) return false;
            last_peer_ping_ = now;
        }
    }
    const uint64_t slot = m_.stage_slot();
    cudaStreamWaitEvent(copy_, done_[b], 0);
    // a layer's second-card homes are on one card, or on each of them with split homes; where a card reaches the main card its homes
    // go card to card (below)
    const size_t n_cards = m_.tier()->peers().size();
    std::vector<char> on_card(n_cards, 0);
    for (const Staged& x : staged)
        if (!x.host) on_card[(size_t) x.card] = 1;
    const auto direct_of = [&](size_t card) { return !direct_.empty() && direct_[card]; };
    // otherwise a second card's homes go out to the bounce first, on its own link, once the copies in of this half before have landed
    for (size_t card = 0; card < n_cards; ++card) {
        if (!on_card[card] || direct_of(card)) continue;
        const core::OnDevice there(m_.tier()->peers()[card]->device());   // back on the main card also when a copy is refused
        cudaStreamWaitEvent(bounce_.st[card], copied_[b], 0);
        for (const Staged& x : staged) {
            if (x.host || x.card != (int) card) continue;
            batch_dst_.push_back(bounce_slot(b, x.bk));
            batch_src_.push_back(x.peer);
            batch_len_.push_back(x.bytes);
        }
        flush_copies(cudaMemcpyDeviceToHost, bounce_.st[card]);
        cudaEventRecord(bounce_.out[card * 2 + b], bounce_.st[card]);
    }
    const auto queue = [&](int half, const Staged& x) {
        batch_dst_.push_back(staging_ + ((size_t) half * stage_n_ + x.k) * slot);
        batch_src_.push_back(x.host);
        batch_len_.push_back(x.bytes);
    };
    if (file_on_) read_files(l);   // they land while the RAM tier's go over the link
    for (Staged& x : staged) {
        if (!x.host) continue;
        if (x.ready) {
            x.ready = false;
        } else if (x.batch) {
            queue(b, x);
        } else if (!x.file || !file_on_) {
            uint8_t* to = staging_ + ((size_t) b * stage_n_ + x.k) * slot;
            if (const cudaError_t e = cudaMemcpyAsync(to, x.host, x.bytes, cudaMemcpyHostToDevice, copy_);
                e != cudaSuccess) {
                (void) cudaGetLastError();
                batch_dst_.clear();
                batch_src_.clear();
                batch_len_.clear();
                // A bounced peer's outgoing copies are not yet ordered behind the main device's copy stream.
                const auto join = [](cudaStream_t stream) {
                    if (cudaStreamSynchronize(stream) == cudaSuccess) return true;
                    (void) cudaGetLastError();
                    return cudaDeviceSynchronize() == cudaSuccess;
                };
                const core::OnDevice on_main(m_.device());
                bool drained = on_main.ok() && join(copy_);
                for (size_t card = 0; drained && card < n_cards; ++card) {
                    if (!on_card[card] || direct_of(card)) continue;
                    const core::OnDevice there(m_.tier()->peers()[card]->device());
                    drained = there.ok() && join(bounce_.st[card]);
                }
                if (!drained) {
                    // Cleanup cannot release staging or lender homes while a copy may still use them.
                    platform::arm_hard_exit_deadline(1, core::kEndEngineDeadlineMs);
                    try {
                        basalt::log::error("basalt mistral5", "cannot drain prompt transfers after a pageable expert copy failed: %s",
                                           core::cuda_error_text(e).c_str());
                        core::end_engine(1);
                    } catch (...) {
                        platform::hard_exit(1);
                    }
                }
                require_queued(e, "pageable expert weights");
            }
        }
    }
    // Both halves are free at the start of a pass. On wide chunks the dense blocks can
    // cover a full layer of transfers. Fill a short first batch from the second layer.
    if (banks_ == 2 && l == 0 && !sliced_ && rows >= kHomeChunk && ram_.size() > 1 && m_.tier()->peers().empty()) {
        cudaStreamWaitEvent(copy_, done_[1], 0);
        for (Staged& x : ram_[1]) {
            if (batch_dst_.size() >= (size_t) stage_n_) break;
            if (x.ready || !x.batch) continue;
            queue(1, x);
            x.ready = true;
        }
    }
    flush_copies(cudaMemcpyHostToDevice, copy_);   // before the wait below: they run while the second card's leg out is on its link
    for (size_t card = 0; card < n_cards; ++card) {
        if (!on_card[card]) continue;
        if (direct_of(card)) {   // one hop: the second card's memory into the staging, on the main card's copy stream
            for (const Staged& x : staged) {
                if (x.host || x.card != (int) card) continue;
                batch_dst_.push_back(staging_ + ((size_t) b * stage_n_ + x.k) * slot);
                batch_src_.push_back(x.peer);
                batch_len_.push_back(x.bytes);
            }
            flush_copies(cudaMemcpyDeviceToDevice, copy_);
        } else {
            cudaStreamWaitEvent(copy_, bounce_.out[card * 2 + b], 0);
            for (const Staged& x : staged) {
                if (x.host || x.card != (int) card) continue;
                batch_dst_.push_back(staging_ + ((size_t) b * stage_n_ + x.k) * slot);
                batch_src_.push_back(bounce_slot(b, x.bk));
                batch_len_.push_back(x.bytes);
            }
            flush_copies(cudaMemcpyHostToDevice, copy_);
        }
    }
    if (file_on_ && !copy_files(l, st, err)) return false;
    cudaEventRecord(copied_[b], copy_);
    return true;
}

void PromptPath::start(cudaStream_t st) {
    first_pending_ = staging_ && m_.geo().n_moe > 0 && !routed_ && !selective_;
    pass_rows_ = 0;
    if (!first_pending_) return;
    cudaEventRecord(done_[0], st);   // the previous pass has finished reading both buffers
    cudaEventRecord(done_[1], st);
    timed_rows_ = 0;
    pass_timed_ = pass_ev_[1] && cudaEventRecord(pass_ev_[0], st) == cudaSuccess;
}

// The one-matrix plan of a chunk's `rows` rows (bounds {0, rows} and its GEMM blocks), written when the rows change.
void PromptPath::plan_rows(int rows, cudaStream_t st) {
    if (rows == plan_rows_) return;
    const int32_t b[2] = {0, rows};
    cudaMemcpyAsync(bounds1_, b, 8, cudaMemcpyHostToDevice, st);   // pageable: copied before the call returns
    mx::plan_blocks(bounds1_, 1, blk1_, st);
    plan_rows_ = rows;
}

}  // namespace basalt::models::mistral5
