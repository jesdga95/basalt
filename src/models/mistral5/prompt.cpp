// src/models/mistral5/prompt.cpp - the prompt path's buffers, its borrowing from the tier, its products and the staging
// of the experts off the card (prompt.hpp).
#include "models/mistral5/prompt.hpp"

#include "basalt/core/card_link.hpp"
#include "basalt/core/device_take.hpp"
#include "basalt/core/expert_tier.hpp"
#include "basalt/core/gpu_mem_info.hpp"
#include "basalt/core/memcpy_batch.hpp"
#include "basalt/kernels/elementwise.hpp"
#include "basalt/kernels/expert_plan.hpp"
#include "basalt/kernels/iq_kernels.hpp"
#include "basalt/kernels/native_mmvq.hpp"
#include "basalt/kernels/router.hpp"
#include "basalt/ggml/ggml.h"
#include "basalt/log.hpp"
#include "basalt/prefill/moe_mmq.hpp"
#include "basalt/prefill/moe_mxfp8.hpp"
#include "basalt/prefill/mx8_dense.hpp"
#include "models/mistral5/experts.hpp"
#include "models/mistral5/pass_plan.hpp"
#include "models/mistral5/session_internal.hpp"

#include <cublas_v2.h>

#include <algorithm>

namespace basalt::models::mistral5 {
namespace bk = basalt::kernels;
namespace mx = basalt::prefill::mxfp8;
namespace mmq = basalt::prefill::mmq;

namespace {

constexpr uint64_t kBlasWorkspace = 32ull << 20;

constexpr int kTypeMxfp4 = 39;

// The MMQ prompt path takes a non-MXFP4 layer when llama.cpp's MMQ has a tile for both matrices on every card and reads
// nothing past either matrix (the expert blobs sit back to back in the card's arena and in the staging).
bool mq_layer_ok(const ExpertLayer& el, const Geometry& g) {
    if (!mmq::built() || !mmq::supported(el.gu_type) || !mmq::supported(el.d_type)) return false;
    if (g.n_latent % ggml_blck_size((ggml_type) el.gu_type) != 0 ||
        g.n_ff_exp % ggml_blck_size((ggml_type) el.d_type) != 0 || g.n_ff_exp % 4 != 0)
        return false;
    if (mmq::read_past_bytes(el.gu_type, g.n_latent) != 0 || mmq::read_past_bytes(el.d_type, g.n_ff_exp) != 0) return false;
    return mmq::fits(el.gu_type, g.n_ff_exp) && mmq::fits(el.d_type, g.n_latent);
}
constexpr uint64_t kMiB = 1ull << 20;
constexpr uint64_t kStageRoom = 32 * kMiB;   // beside the staging's own bytes: its zeroed page and the allocation's granule
constexpr uint64_t kMargin = 256 * kMiB;   // beside the path's own bytes: the products' launch scratch

// A chunk's own bytes in a pass beside chunk 0: its streams and its rows.
uint64_t pass_row_bytes(const Geometry& g) { return (uint64_t) kStreams * g.n_embd * 4 + 2 * 4; }

// The prompt products run on one stream. A router's BF16 rows, the experts' latent planes and a
// dense product's input planes are never live together. Keep disjoint sizes for the tier budget.
size_t input_bytes(const Geometry& g, int64_t rows, bool share) {
    const int64_t wide = std::max<int64_t>((int64_t) g.n_head * g.head_dim, 2 * (int64_t) g.n_embd);
    const size_t dense = mx::act_bytes(rows, wide), latent = mx::act_bytes(rows, g.n_latent);
    const size_t bf = (size_t) rows * g.n_embd * sizeof(uint16_t);
    return share ? std::max({dense, latent, bf}) : dense + latent + bf;
}

}  // namespace

static_assert(PromptPath::kMaxChunk == kGridRows, "a grid chunk is one chunk of the prompt path");

PromptPath::PromptPath(Mistral5Model& m) : m_(m), w_(std::make_unique<Work>()) {}

PromptPath::~PromptPath() {
    free_all();
    for (cudaEvent_t e : {copied_[0], copied_[1], done_[0], done_[1], staged_, mq_bounds_ev_[0], mq_bounds_ev_[1],
                          mq_bounds_ev_[2], mq_bounds_ev_[3]})
        if (e) cudaEventDestroy(e);
    if (io_h_) cudaFreeHost(io_h_);
    if (blas_) cublasDestroy((cublasHandle_t) blas_);
    if (copy_) cudaStreamDestroy(copy_);
    const auto& peers = m_.tier()->peers();
    for (size_t c = 0; c < bounce_.st.size(); ++c) {
        int prev = 0;
        cudaGetDevice(&prev);
        cudaSetDevice(peers[c]->device());
        if (bounce_.st[c]) {
            cudaStreamSynchronize(bounce_.st[c]);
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
    if (cudaStreamCreateWithFlags(&copy_, cudaStreamNonBlocking) != cudaSuccess) {
        err = "cannot create the prompt's copy stream";
        return false;
    }
    for (cudaEvent_t* e : {&copied_[0], &copied_[1], &done_[0], &done_[1], &staged_, &mq_bounds_ev_[0], &mq_bounds_ev_[1],
                           &mq_bounds_ev_[2], &mq_bounds_ev_[3]})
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
    // Ready the MMQ tiles the prompt's non-MXFP4 expert layers multiply against before the copies queue on the card.
    if (m_.geo().iq_experts) {
        const Geometry& g = m_.geo();
        std::vector<std::pair<int, int64_t>> tiles;
        for (int l = 0; l < g.n_moe; ++l) {
            const ExpertLayer& el = m_.pack().experts[(size_t) l];
            if (el.gu_type == kTypeMxfp4 && el.d_type == kTypeMxfp4) continue;
            if (!mq_layer_ok(el, g)) continue;
            for (const auto& t : {std::make_pair(el.gu_type, (int64_t) g.n_ff_exp),
                                  std::make_pair(el.d_type, (int64_t) g.n_latent)})
                if (std::find(tiles.begin(), tiles.end(), t) == tiles.end()) tiles.push_back(t);
        }
        for (const auto& [t, rows] : tiles) mmq::load(t, rows, true);
    }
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
    if (g.iq_experts) {   // the MMQ prompt path's buffers (the native fallback's are budgeted too: a GPU may fail mmq::fits)
        sum += mmq::q8_bytes(R, g.n_latent) + mmq::q8_bytes(PromptPath::kMqBatchPairs, g.n_latent) +
               mmq::q8_bytes(PromptPath::kMqBatchPairs, g.n_ff_exp) +
               (uint64_t) PromptPath::kMqBatchPairs * g.n_ff_exp * 4 + (uint64_t) PromptPath::kMqBatchPairs * 4 +
               PromptPath::kMqBoundsSlots * (uint64_t) (g.n_expert + 2) * 4;
        sum += (uint64_t) R * (uint64_t) (g.n_latent / 32) * 36;
        sum += bk::native_expert_scratch_bytes((int64_t) PromptPath::kIqBatchEntries, g.n_ff_exp);
        sum += (uint64_t) (g.n_expert + 1) * 4 + (uint64_t) g.n_expert * 8 + 4;
    }
    sum += kBlasWorkspace;
    return sum + 32 * kMiB;   // the allocations' granules
}

uint64_t PromptPath::reserve_bytes(const Geometry& g, int64_t context) {
    return buffer_bytes(g, context, kHomeChunk) + kMargin;
}

uint64_t PromptPath::work_bytes(int rows) const { return buffer_bytes(m_.geo(), m_.context(), rows); }

void* PromptBuffers::take(size_t bytes, bool& ok) {
    if (!ok) return nullptr;
    const size_t n = (std::max<size_t>(bytes, 16) + 255) & ~size_t(255);
    if (n > left) return core::device_take(owned, bytes, ok);
    // Carve from the end. The untouched prefix holds the shallowest displaced experts.
    left -= n;
    return base + left;
}

cudaError_t PromptPath::alloc_all() {
    const Geometry& g = m_.geo();
    const int64_t R = rows_, P = R * g.n_used;
    // When both fit in the loan, put work at the deep end. The first layers have many
    // copies there and we can read them before work starts. On a smaller loan take staging first.
    const size_t bytes = staging_bytes();   // includes a zeroed page past the last blob
    const bool deep = stage_n_ > 0 && bufs_.left >= bytes + prompt_work_bytes(g, rows_, m_.context(), true);
    bool ok = true;
    if (stage_n_ > 0 && !deep) staging_ = (uint8_t*) bufs_.take(bytes, ok);
    if (ok) ok = work_layout(*w_, g, rows_, m_.context(), bufs_);
    if (ok && deep) staging_ = (uint8_t*) bufs_.take(bytes, ok);
    const auto a = [&](size_t b) { return bufs_.take(b, ok); };
    // Keep the tier budget. Products run in order, so the router can borrow the routed
    // output. Once the experts have been combined, the latent, indexer and key products
    // can use the update if the normalized latent lives separately in xr. The products
    // writing the update use xa beyond the scan output (attention has finished reading xa).
    const int64_t width = std::max<int64_t>(g.n_embd, (int64_t) g.n_head * g.head_dim);
    const size_t half = (size_t) R * g.n_embd * sizeof(uint16_t);
    if (ok && w_->latn == w_->xr && 2 * g.gdp.out_cols() <= g.n_embd && mx::act_bytes(R, width) <= half &&
        input_bytes(g, R, true) <= 2 * half) {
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
    iq_ = false;
    mq_ = false;
    if (g.iq_experts) {
        iq_bounds_.assign((size_t) g.n_expert + 1, 0);
        bool any_mq = false, any_native = false;
        for (int l = 0; l < g.n_moe; ++l) {
            const ExpertLayer& el = m_.pack().experts[(size_t) l];
            if (el.gu_type == kTypeMxfp4 && el.d_type == kTypeMxfp4) continue;
            if (mq_layer_ok(el, g)) any_mq = true;
            else any_native = true;
        }
        if (any_mq) {
            mq_ = true;
            mq_ctx_ = std::make_unique<mmq::Context>();
            mq_xq_tok_ = a(mmq::q8_bytes(R, g.n_latent));
            mq_xq_gu_ = a(mmq::q8_bytes(kMqBatchPairs, g.n_latent));
            mq_xq_h_ = a(mmq::q8_bytes(kMqBatchPairs, g.n_ff_exp));
            mq_gu_ = (float*) a((size_t) kMqBatchPairs * (size_t) g.n_ff_exp * sizeof(float));
            mq_ident_ = (int32_t*) a((size_t) kMqBatchPairs * 4);
            for (int s = 0; s < kMqBoundsSlots; ++s) {
                mq_bounds_[s] = (int32_t*) a((size_t) (g.n_expert + 2) * 4);
                if (cudaHostAlloc((void**) &mq_bounds_h_[s], (size_t) (g.n_expert + 2) * 4, cudaHostAllocDefault) != cudaSuccess) {
                    mq_bounds_h_[s] = nullptr;
                    ok = false;
                    break;
                }
            }
        }
        if (any_native) {
            iq_ = true;
            iq_exq_ = a((size_t) R * (size_t) (g.n_latent / 32) * 36);
            iq_scr_ = a(bk::native_expert_scratch_bytes((int64_t) kIqBatchEntries, g.n_ff_exp));
            iq_ptr_ = (unsigned long long*) a((size_t) g.n_expert * sizeof(unsigned long long));
            iq_start_ = (int32_t*) a((size_t) (g.n_expert + 1) * 4);
            iq_ng_ = (int32_t*) a(4);
        }
    }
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
    for (void* p : bufs_.owned) cudaFree(p);
    bufs_.owned.clear();
    bufs_.base = nullptr;
    bufs_.left = 0;
    staging_ = nullptr;
    stage_n_ = 0;
    *w_ = Work{};
    eb_ = ExpertBufs{};
    iq_ = false;
    iq_exq_ = iq_scr_ = nullptr;
    iq_ptr_ = nullptr;
    iq_start_ = iq_ng_ = nullptr;
    mq_ = false;
    mq_ctx_.reset();
    mq_xq_tok_ = mq_xq_gu_ = mq_xq_h_ = nullptr;
    mq_gu_ = nullptr;
    mq_ident_ = nullptr;
    for (int s = 0; s < kMqBoundsSlots; ++s) {
        mq_bounds_[s] = nullptr;
        if (mq_bounds_h_[s]) cudaFreeHost(mq_bounds_h_[s]);
        mq_bounds_h_[s] = nullptr;
    }
    blobs_.clear();
    iq_bounds_.clear();
    pass_streams_.clear();
    pass_io_.clear();
    tail_streams_ = nullptr, tail_io_ = nullptr, tail_rows_ = 0;   // (the buffers are in bufs_)
    hold_ = false;
}

int PromptPath::pass_limit() const { return kPassChunks; }

void PromptPath::use(int s) {
    const bool tail = s >= pass_cap();   // the short last chunk's
    w_->streams = tail ? tail_streams_ : pass_streams_[(size_t) s];
    w_->io = tail ? tail_io_ : pass_io_[(size_t) s];
}

bool PromptPath::begin(cudaStream_t st, int rows, bool& windows, std::string& err) {
    // the buffers' rows: the read's, in steps of kMinChunk, at most kMaxChunk
    if (!began_) fit_ = kMaxChunk;   // a fresh read tries the widest buffers again
    const int want = std::min(fit_, (std::max(rows, 1) + kMinChunk - 1) / kMinChunk * kMinChunk);
    if (began_ && rows_ >= want) return true;
    if (began_ && !end(st, err)) return false;
    rows_ = want;
    const Geometry& g = m_.geo();
    core::ExpertTier* tier = m_.tier();
    const int NE = g.n_expert, NL = g.n_moe;
    const uint64_t slot = m_.stage_slot();
    if (cudaStreamSynchronize(st) != cudaSuccess || !m_.experts()->prompt_begin(st, err) || cudaStreamSynchronize(st) != cudaSuccess) {
        if (err.empty()) err = "the session stream failed";
        return false;
    }
    tier->settle();
    const auto fallback = [&] {
        free_all();
        if (!restore_tier(st, err)) return false;
        basalt::log::warn("basalt mistral5", "no room for prompt buffers and staging, reading in decode windows");
        windows = true;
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
    // the room: the buffers, and two layers' staging of the experts off the card, which grows as the tier lends
    uint64_t own = work_bytes(rows_) + kMargin;
    const auto savings = [&] {
        const uint64_t budget = prompt_work_bytes(g, rows_, m_.context(), false) + input_bytes(g, rows_, false);
        const uint64_t used = prompt_work_bytes(g, rows_, m_.context(), true) + input_bytes(g, rows_, true);
        return budget > used ? budget - used : 0;
    };
    const int staged_layers = tier->peers().empty() ? 4 : 2;
    int most = most_off();
    bool shrunk = false;
    // the full-width chunks beside the first one of a pass (a pass copies each layer's experts in once for all of them) and the
    // stream of the short last piece when the read has one to ride (ride()): that piece is not one of the pass limit's chunks.
    // The piece's stream is sized in steps of kMinChunk like every other buffer, so a kernel that reads the padding of its last
    // tile stays inside it.
    int tail_rows = most > 0 && ride_ > 0 ? (ride_ + kMinChunk - 1) / kMinChunk * kMinChunk : 0;
    const auto whole = [&] {   // the chunks of the read that are not its riding piece, at the buffers' present width
        const int rem = rows % rows_;
        return std::max(1, (rows + rows_ - 1) / rows_ - (tail_rows > 0 && rem > 0 && rem <= ride_ ? 1 : 0));
    };
    const int chunks = most > 0 ? std::min(pass_limit(), (rows + rows_ - 1) / rows_) : 1;
    const uint64_t extra_per_row = (chunks - 1) * pass_row_bytes(g);
    uint64_t extra = most > 0 ? ((uint64_t) (std::min(pass_limit(), whole()) - 1) * rows_ + (uint64_t) tail_rows) * pass_row_bytes(g) : 0;
    for (int round = 0;; ++round) {
        size_t free_b = 0, total_b = 0;
        if (core::gpu_mem_info(&free_b, &total_b) != cudaSuccess) {
            err = "cannot query free memory for the prompt path";
            return false;
        }
        free_b += tier->lent_bytes();
        const uint64_t avail = free_b > tier->free_floor() ? free_b - tier->free_floor() : 0;
        // above the tier's floor, with one block (the loan or the free memory beside it) as large as the staging
        const uint64_t staging = 2 * (uint64_t) most * slot;
        const uint64_t need = staging_need(own + extra + staging, avail, tier->lent_bytes(), tier->free_floor(),
                                           most > 0 ? staging + kStageRoom : 0);
        if (avail >= need) break;
        // without partial_lend (homes on the card, or non-VMM copies), drop grown ext slots before narrowing the chunk
        if (!shrunk && !tier->partial_lend()) {
            shrunk = true;
            tier->shrink();
            tier->settle();
            most = most_off();
            round = -1;
            continue;
        }
        // lending takes the deepest slots first, so the staging grows only once the layers with the fewest copies give
        // some up: each round asks for what the experts off the card need by then
        const uint64_t short_b = need - avail;
        // The launch margin stays outside the buffers. Keep displaced copies there too,
        // subject to the untouched range after the actual allocations.
        const bool lent = round < 8 && tier->partial_lend() && tier->lend(need, true, savings() + kMargin, staged_layers);
        if (tier->tier_failed()) {
            err = "could not move the expert copies for the prompt";
            return false;
        }
        if (!lent && tail_rows > 0) {   // the riding piece's stream goes first, and the chunks' streams are asked for as a read without
            tail_rows = 0;              // a rider asks: its first pass is the first of the passes the chunks spread over evenly
            const int total = (rows + rows_ - 1) / rows_, passes = (total + pass_limit() - 1) / pass_limit();
            extra = most > 0 ? (uint64_t) (std::min(pass_limit(), (total + passes - 1) / passes) - 1) * rows_ * pass_row_bytes(g) : 0;
            round = -1;
            continue;
        }
        if (!lent && extra > 0) {   // the extra chunks' streams are only worth the room the card can give for them
            extra = 0;
            round = -1;
            continue;
        }
        if (!lent && rows_ > kMinChunk) {
            rows_ = fit_ = std::max(kMinChunk, rows_ / 2);
            basalt::log::info("basalt mistral5", "prompt path: chunks of %d rows (the card is %llu MiB short for wider)", rows_,
                              (unsigned long long) (short_b >> 20));
            own = work_bytes(rows_) + kMargin;
            // Retry the shared expert pass at the new width. Its extra streams shrank too.
            extra = rows_ * extra_per_row;
            round = -1;
            continue;
        }
        if (!lent) {
            basalt::log::warn("basalt mistral5", "prompt path: %llu MiB short after %d lends (%d experts a layer off the card)",
                              (unsigned long long) (short_b >> 20), round, most);
            return fallback();
        }
        tier->settle();
        most = most_off();
    }
    // The chunks keep the single-chunk row boundaries (each takes the rows one chunk after the other would), so a pass of
    // several reads the same numbers. Their streams were lent room above where the tier could give it; else the room left.
    int pass = 1;
    if (most > 0 && rows > rows_) {
        size_t free_b = 0, total_b = 0;
        if (core::gpu_mem_info(&free_b, &total_b) != cudaSuccess) {
            err = "cannot query free memory for prompt passes";
            return false;
        }
        // The buffers take their products' shared layout, savings() less than own (the full budget the start's placement keeps):
        // the other chunks' streams fit beside what the buffers take.
        const uint64_t held = tier->free_floor() + own - savings() + 2 * (uint64_t) most * slot + (uint64_t) tail_rows * pass_row_bytes(g);
        free_b += tier->lent_bytes();
        pass = room_chunks(free_b, held, (uint64_t) rows_ * pass_row_bytes(g), whole(), kMaxPass);
    }
    if (!m_.experts()->prompt_begin(st, err) || cudaStreamSynchronize(st) != cudaSuccess) return false;
    bufs_.base = tier->lent_data();
    // If sharing saves the entire loan, the allocations fit outside it. Protect even its last slot.
    const uint64_t loan = tier->lent_bytes();
    const bool protect = loan && loan <= savings();
    bufs_.left = protect ? 0 : loan;
    stage_n_ = most;
    const cudaError_t status = alloc_all();
    if (status != cudaSuccess) {
        cudaGetLastError();
        if (status == cudaErrorMemoryAllocation) return fallback();
        free_all();
        err = std::string("cannot prepare the prompt buffers: ") + cudaGetErrorString(status);
        return false;
    }
    if (mq_) mmq::iota(mq_ident_, kMqBatchPairs, st);
    pass_streams_.assign(1, w_->streams);
    pass_io_.assign(1, w_->io);
    for (int s = 1; s < pass; ++s) {
        bool ok = true;
        float* sb = (float*) bufs_.take((size_t) rows_ * kStreams * g.n_embd * 4, ok);
        int32_t* io = ok ? (int32_t*) bufs_.take((size_t) 2 * rows_ * 4, ok) : nullptr;
        if (!ok) {   // fewer chunks a pass: those that fit
            if (cudaGetLastError() == cudaErrorMemoryAllocation) break;
            free_all();
            err = "cannot allocate the prompt pass";
            return false;
        }
        pass_streams_.push_back(sb);
        pass_io_.push_back(io);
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
    const uint64_t untouched = protect ? loan : bufs_.left;
    int reused = 0, ready = 0;
    ram_.assign((size_t) NL, {});
    std::vector<const void*> up((size_t) NL * NE), dn((size_t) NL * NE);
    for (int l = 0; l < NL; ++l) {
        const ExpertLayer& el = m_.pack().experts[(size_t) l];
        bk::NativeExpertLayout L = bk::native_expert_layout(el.gu_type, el.d_type, g.n_latent, g.n_ff_exp);
        bk::native_expert_gateless(L, g.clamp);
        int k = 0, nb = 0, tail = stage_n_;
        const int occupied = l < 2 ? 0 : (int) ram_[(size_t) l - 2].size();
        for (int e = 0; e < NE; ++e) {
            const core::ExpertTier::Source src = tier->locate(l, e);
            const uint8_t* dev = src.dev;
            if (!dev) {
                dev = tier->lent_copy(l, e, untouched);
                if (dev) ++reused;
            }
            if (!dev) {
                Staged x{0, tier->host_blob(l, e), m_.pack().experts[(size_t) l].blob_bytes};
                x.batch = x.host && tier->pinned_blob(l, e) != nullptr;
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
                x.k = save && l >= 2 ? --tail : k++;
                uint8_t* to = staging_ + ((size_t) (l & 1) * stage_n_ + x.k) * slot;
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
            dn[(size_t) l * NE + e] = dev + L.down_off;
        }
    }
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
    cudaMemcpyAsync((void*) up_ptrs_, up.data(), up.size() * sizeof(void*), cudaMemcpyHostToDevice, st);
    cudaMemcpyAsync((void*) dn_ptrs_, dn.data(), dn.size() * sizeof(void*), cudaMemcpyHostToDevice, st);
    if (cudaStreamSynchronize(st) != cudaSuccess) {
        free_all();
        err = "cannot write the prompt's expert tables";
        return false;
    }
    blobs_ = up;
    began_ = true;
    return true;
}

bool PromptPath::end(cudaStream_t st, std::string& err) {
    if (!began_) return true;
    began_ = false;
    cudaStreamSynchronize(st);
    free_all();
    return restore_tier(st, err);
}

uint64_t PromptPath::held_bytes() const {
    if (!began_) return 0;
    return work_bytes(rows_) + (staging_ ? staging_bytes() : 0);
}

bool PromptPath::restore_tier(cudaStream_t st, std::string& err) {
    core::ExpertTier* tier = m_.tier();
    // Only a capacity shortfall can leave the copies lent. Decode windows can still read the experts from RAM.
    bool no_room = false;
    if (!tier->reclaim(err, true, &no_room)) {
        if (!no_room) return false;
        basalt::log::warn("basalt mistral5", "the caches kept part of the expert copies: %s", err.c_str());
        err.clear();
    }
    tier->grow();
    if (!m_.experts()->prompt_begin(st, err)) return false;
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

void PromptPath::issue(int l, int rows) {
    const int b = l & 1;
    const uint64_t slot = m_.stage_slot();
    cudaStreamWaitEvent(copy_, done_[b], 0);
    // a layer's second-card homes are on one card, or on each of them with split homes; where a card reaches the main card its homes
    // go card to card (below)
    const size_t n_cards = m_.tier()->peers().size();
    std::vector<char> on_card(n_cards, 0);
    for (const Staged& x : ram_[(size_t) l])
        if (!x.host) on_card[(size_t) x.card] = 1;
    const auto direct_of = [&](size_t card) { return !direct_.empty() && direct_[card]; };
    // otherwise a second card's homes go out to the bounce first, on its own link, once the copies in of this half before have landed
    for (size_t card = 0; card < n_cards; ++card) {
        if (!on_card[card] || direct_of(card)) continue;
        cudaSetDevice(m_.tier()->peers()[card]->device());
        cudaStreamWaitEvent(bounce_.st[card], copied_[b], 0);
        for (const Staged& x : ram_[(size_t) l]) {
            if (x.host || x.card != (int) card) continue;
            batch_dst_.push_back(bounce_slot(b, x.bk));
            batch_src_.push_back(x.peer);
            batch_len_.push_back(x.bytes);
        }
        flush_copies(cudaMemcpyDeviceToHost, bounce_.st[card]);
        cudaEventRecord(bounce_.out[card * 2 + b], bounce_.st[card]);
        cudaSetDevice(m_.device());
    }
    const auto queue = [&](int half, const Staged& x) {
        batch_dst_.push_back(staging_ + ((size_t) half * stage_n_ + x.k) * slot);
        batch_src_.push_back(x.host);
        batch_len_.push_back(x.bytes);
    };
    for (Staged& x : ram_[(size_t) l]) {
        if (!x.host) continue;
        if (x.ready) {
            x.ready = false;
        } else if (x.batch) {
            queue(b, x);
        } else {
            uint8_t* to = staging_ + ((size_t) b * stage_n_ + x.k) * slot;
            cudaMemcpyAsync(to, x.host, x.bytes, cudaMemcpyHostToDevice, copy_);
        }
    }
    // Both halves are free at the start of a pass. On wide chunks the dense blocks can
    // cover a full layer of transfers. Fill a short first batch from the second layer.
    if (l == 0 && rows >= kHomeChunk && ram_.size() > 1 && m_.tier()->peers().empty()) {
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
            for (const Staged& x : ram_[(size_t) l]) {
                if (x.host || x.card != (int) card) continue;
                batch_dst_.push_back(staging_ + ((size_t) b * stage_n_ + x.k) * slot);
                batch_src_.push_back(x.peer);
                batch_len_.push_back(x.bytes);
            }
            flush_copies(cudaMemcpyDeviceToDevice, copy_);
        } else {
            cudaStreamWaitEvent(copy_, bounce_.out[card * 2 + b], 0);
            for (const Staged& x : ram_[(size_t) l]) {
                if (x.host || x.card != (int) card) continue;
                batch_dst_.push_back(staging_ + ((size_t) b * stage_n_ + x.k) * slot);
                batch_src_.push_back(bounce_slot(b, x.bk));
                batch_len_.push_back(x.bytes);
            }
            flush_copies(cudaMemcpyHostToDevice, copy_);
        }
    }
    cudaEventRecord(copied_[b], copy_);
}

// The listed copies on `st` as one batched call: one call for a layer's hundreds of experts costs the host far less than a call
// each, which leaves the launches of the kernels behind it waiting. Where the runtime has no batched copy, or refuses the list,
// they go one by one, and so from then on in that direction. The bytes and where they land are the same either way.
void PromptPath::flush_copies(cudaMemcpyKind kind, cudaStream_t st) {
    if (batch_dst_.empty()) return;
    bool& ok = batch_ok_[kind == cudaMemcpyDeviceToHost ? 0 : kind == cudaMemcpyHostToDevice ? 1 : 2];
    if (!(ok && core::memcpy_batch_async(batch_dst_, batch_src_, batch_len_, st))) {
        ok = false;
        for (size_t i = 0; i < batch_dst_.size(); ++i) cudaMemcpyAsync(batch_dst_[i], batch_src_[i], batch_len_[i], kind, st);
    }
    batch_dst_.clear();
    batch_src_.clear();
    batch_len_.clear();
}

void PromptPath::start(cudaStream_t st) {
    first_pending_ = staging_ && m_.geo().n_moe > 0;
    if (!first_pending_) return;
    cudaEventRecord(done_[0], st);   // the previous pass has finished reading both buffers
    cudaEventRecord(done_[1], st);
}

// The one-matrix plan of a chunk's `rows` rows (bounds {0, rows} and its GEMM blocks), written when the rows change.
void PromptPath::plan_rows(int rows, cudaStream_t st) {
    if (rows == plan_rows_) return;
    const int32_t b[2] = {0, rows};
    cudaMemcpyAsync(bounds1_, b, 8, cudaMemcpyHostToDevice, st);   // pageable: copied before the call returns
    mx::plan_blocks(bounds1_, 1, blk1_, st);
    plan_rows_ = rows;
}

mx::Product PromptPath::one(const Mx8& m, const void* act, int rows) const {
    mx::Product p;
    p.base = m.w;
    p.w_rows = m.rows;
    p.w_cols = m.K;
    p.n = 1;
    p.act = act;
    p.act_rows = rows;
    p.bounds = bounds1_;
    p.blk_off = blk1_;
    p.blocks = mx::max_blocks(rows, 1);
    return p;
}

void PromptPath::mx8(const Mx8& m, const float* x, int rows, float* y, cudaStream_t st) {
    void* planes = y == w_->upd ? out_act_ : act_;
    if (x) mx::quantize_tokens(x, rows, m.K, m.K, planes, st);
    mx8_planes(m, planes, rows, y, st);
}

void PromptPath::gdp_input(const GdpWeights& g, const uint16_t* xa, int rows, float* proj, float* ab, int64_t ld,
                           cudaStream_t st) {
    // The decay records can reuse the MXFP8 planes once the input projection has read them.
    mx8_planes(g.in, xa + rows * g.in.K, rows, proj, st);
    gemm_xb(g.ab.w, g.ab.rows, g.ab.K, xa, rows, ab, ld, false, st);
}

void PromptPath::mx8_planes(const Mx8& m, const void* planes, int rows, float* y, cudaStream_t st) {
    const mx::DenseOut d{m.w, m.rows, y, m.rows};
    if (m.paired) {
        if (!mx::dense_paired_fits(m.K, d))
            throw std::runtime_error("mistral5 prompt: paired MXFP8 weight did not fit dense_paired");
        mx::dense_paired(d, m.K, planes, rows, false, st);
        return;
    }
    if (mx::dense_fits(m.K, &d, 1)) {
        mx::dense(&d, 1, m.K, planes, rows, false, st);
        return;
    }
    plan_rows(rows, st);
    mx::Product p = one(m, planes, rows);
    p.dst = y;
    p.ld_dst = m.rows;
    mx::run(p, st);
}

void PromptPath::mlp(const Mx8& up, const Mx8& down, int rows, float* y, cudaStream_t st) {
    if (!up.paired && mx::dense_relu2_fits(up.K, up.w, up.rows, eb_.xq_h)) {
        mx::dense_relu2_mxfp8(up.w, up.rows, up.K, input_planes(), rows, m_.geo().clamp, eb_.xq_h, st);
    } else {
        plan_rows(rows, st);
        mx::Product u = one(up, input_planes(), rows);
        u.relu2_act = eb_.xq_h;   // H [rows][up.rows] in MXFP8 planes straight from the product
        u.relu2_rows = rows;
        u.relu2_cap = m_.geo().clamp;
        mx::run(u, st);
    }
    const mx::DenseOut dd{down.w, down.rows, y, down.rows};
    if (down.paired) {
        if (!mx::dense_paired_fits(down.K, dd))
            throw std::runtime_error("mistral5 prompt: paired MXFP8 down weight did not fit dense_paired");
        mx::dense_paired(dd, down.K, eb_.xq_h, rows, false, st);
        return;
    }
    if (mx::dense_fits(down.K, &dd, 1)) {
        mx::dense(&dd, 1, down.K, eb_.xq_h, rows, false, st);
        return;
    }
    plan_rows(rows, st);
    mx::Product d = one(down, eb_.xq_h, rows);
    d.dst = y;
    d.ld_dst = down.rows;
    mx::run(d, st);
}

void PromptPath::bf16(const uint16_t* w, int64_t n_out, int64_t K, const float* x, int rows, float* y, int64_t ld_y,
                      cudaStream_t st) {
    if (K > m_.geo().n_embd) throw std::runtime_error("mistral5 prompt bf16: K past the model width");
    bk::f32_to_bf16_bulk(x, act_, (int64_t) rows * K, st);
    gemm_xb(w, n_out, K, act_, rows, y, ld_y, false, st);
}

// y [rows][ld_y] (+)= x [rows][K] . w^T on the BF16 tensor cores, FP32 accumulation.
void PromptPath::gemm_xb(const uint16_t* w, int64_t n_out, int64_t K, const uint16_t* x, int rows, float* y, int64_t ld_y,
                         bool accumulate, cudaStream_t st) {
    const cublasHandle_t h = (cublasHandle_t) blas_;
    cublasSetStream(h, st);
    cublasSetWorkspace(h, blas_ws_, kBlasWorkspace);
    const float one = 1.0f, beta = accumulate ? 1.0f : 0.0f;
    const cublasStatus_t e = cublasGemmEx(h, CUBLAS_OP_T, CUBLAS_OP_N, (int) n_out, rows, (int) K, &one, w, CUDA_R_16BF, (int) K,
                                          x, CUDA_R_16BF, (int) K, &beta, y, CUDA_R_32F, (int) ld_y, CUBLAS_COMPUTE_32F,
                                          CUBLAS_GEMM_DEFAULT);
    if (e != CUBLAS_STATUS_SUCCESS) throw std::runtime_error("mistral5 prompt bf16: cuBLAS status " + std::to_string((int) e));
}

void PromptPath::route(const float* x, int rows, const uint16_t* router, const float* bias, const bk::RouterArgs& ra,
                       const uint16_t* lat_down, float* rlog, int32_t* ids, float* rw, float* lat, cudaStream_t st) {
    const Geometry& g = m_.geo();
    const int64_t E = g.n_embd, n = (int64_t) rows * E;
    // A kernel's first load can wait for the copy stream. Submit the dense blocks first, then
    // stage the first layer alongside their execution and the router's products.
    if (first_pending_) {
        issue(0, rows);
        first_pending_ = false;
    }
    bk::f32_to_bf16_bulk(x, route_act_, n, st);
    gemm_xb(lat_down, g.n_latent, E, route_act_, rows, lat, g.n_latent, false, st);
    gemm_xb(router, g.n_expert, E, route_act_, rows, rlog, g.n_expert, false, st);
    bf16_lo(x, route_act_, n, st);
    gemm_xb(router, g.n_expert, E, route_act_, rows, rlog, g.n_expert, true, st);
    bk::router_select(rlog, bias, rows, ra, ids, rw, st);
}

size_t ExpertBufs::hidden_bytes(const Geometry& g, int rows) {
    return std::max(mx::act_bytes((int64_t) rows * g.n_used, g.n_ff_exp), mx::act_bytes(rows, g.n_ff));
}

void expert_products(const Geometry& g, const ExpertBufs& b, const unsigned long long* up_blobs,
                     const unsigned long long* dn_blobs, const void* xq_lat, int64_t lat_rows, const int32_t* ids, int rows,
                     int64_t max_pairs, float* out, cudaStream_t st, bool colmajor_down, bool down_sectors,
                     const float* rw) {
    const int NE = g.n_expert, LT = g.n_latent, F = g.n_ff_exp;
    bk::moe_sort(ids, rows, g.n_used, NE, b.sort_scr, b.bounds, b.tok, b.dst, nullptr, st);
    mx::plan_blocks_w4(b.bounds, NE, b.blk, st);
    mx::Product up;   // W4A8: the experts' MXFP4 codes widened to E4M3 on the FP8 block-scaled MMA
    up.blobs = up_blobs;
    up.w_rows = F;
    up.w_cols = LT;
    up.n = NE;
    up.act = xq_lat;
    up.act_rows = lat_rows;
    up.bounds = b.bounds;
    up.blk_off = b.blk;
    up.blocks = mx::max_blocks_w4(max_pairs, NE);
    up.ids = b.tok;
    up.w_mxfp4 = true;
    up.relu2_act = b.xq_h;   // the squared ReLU rounded to MXFP8 in the product's epilogue: H never lands in FP32
    up.relu2_rows = max_pairs;
    up.relu2_cap = g.clamp;
    mx::run(up, st);
    mx::Product dn = up;
    dn.relu2_act = nullptr;
    dn.colmajor_w4 = colmajor_down;
    dn.down_sectors = down_sectors;
    dn.blobs = dn_blobs;
    dn.w_rows = LT;
    dn.w_cols = F;
    dn.act = b.xq_h;
    dn.act_rows = max_pairs;
    dn.ids = nullptr;
    dn.dst_ids = b.dst;
    if (rw) {
        cudaMemsetAsync(out, 0, (size_t) rows * (size_t) LT * sizeof(float), st);
        dn.dst_tok = b.tok;
        dn.dst_weights = rw;
    }
    dn.dst = out;
    dn.ld_dst = LT;
    mx::run(dn, st);
}

// A non-MXFP4 layer's experts on the native grouped kernels (layers MMQ cannot take): the rows quantized to q8_1 once,
// the pairs sorted by expert, then batches of the layer's experts whose entries fit the scratch (the blob is [up | down], gateless).
void PromptPath::experts_native(int l, const float* lat, const int32_t* ids, int rows, float* out, cudaStream_t st) {
    const Geometry& g = m_.geo();
    const int NE = g.n_expert, LT = g.n_latent, k = g.n_used;
    const ExpertLayer& el = m_.pack().experts[(size_t) l];
    bk::NativeExpertLayout L = bk::native_expert_layout(el.gu_type, el.d_type, LT, g.n_ff_exp);
    bk::native_expert_gateless(L, g.clamp);
    bk::quantize_q8_1_rows(lat, rows, LT, iq_exq_, st);   // any row count (native_quantize_q8_1 caps at 320 columns)
    bk::moe_sort(ids, rows, k, NE, eb_.sort_scr, eb_.bounds, eb_.tok, eb_.dst, nullptr, st);
    cudaMemcpyAsync(iq_bounds_.data(), eb_.bounds, (size_t) (NE + 1) * 4, cudaMemcpyDeviceToHost, st);
    if (cudaStreamSynchronize(st) != cudaSuccess) throw std::runtime_error("mistral5 prompt: the expert sort's bounds");
    const std::vector<const void*>& blobs = blobs_;
    const int total_entries = iq_bounds_[(size_t) NE];
    std::vector<unsigned long long> ptrs;
    std::vector<int32_t> starts;
    int cur = 0, e = 0;
    while (cur < total_entries) {
        ptrs.clear();
        starts.assign(1, 0);
        int total = 0;
        while (e < NE && iq_bounds_[(size_t) e + 1] <= cur) ++e;
        while (e < NE && total < kIqBatchEntries) {
            const int e0 = std::max(cur, iq_bounds_[(size_t) e]);
            const int e1 = iq_bounds_[(size_t) e + 1];
            if (e1 <= cur) { ++e; continue; }
            const int take = std::min(kIqBatchEntries - total, e1 - e0);
            ptrs.push_back((unsigned long long) blobs[(size_t) l * NE + e]);
            total += take;
            starts.push_back(total);
            cur = e0 + take;
            if (cur >= e1) ++e;
            else break;   // this expert continues in the next batch
        }
        const int groups = (int) ptrs.size();
        if (groups == 0) break;
        const int base = cur - total;
        int32_t ng = groups;
        cudaMemcpyAsync(iq_ptr_, ptrs.data(), ptrs.size() * 8, cudaMemcpyHostToDevice, st);
        cudaMemcpyAsync(iq_start_, starts.data(), starts.size() * 4, cudaMemcpyHostToDevice, st);
        cudaMemcpyAsync(iq_ng_, &ng, 4, cudaMemcpyHostToDevice, st);
        bk::native_expert_grouped(L, iq_ptr_, iq_start_, iq_ng_, eb_.dst + base, eb_.tok + base, groups, total,
                                  iq_exq_, iq_scr_, out, st);
    }
}

// A non-MXFP4 layer's experts on llama.cpp's MMQ int8 tensor cores: the chunk's latent rows quantized once to q8_1, the
// (row, slot) pairs sorted by expert, then batches of the layer's experts whose pair rows fit the buffers: the batch's
// activation rows gathered, the up product (n_ff_exp x n_latent) into FP32 rows, the squared ReLU with the model's soft
// clamp quantized to q8_1 for the down weights, and the down product (n_latent x n_ff_exp) scattered to the pairs' output
// rows. The pointers tables are the same ones the MXFP4 path reads (up_ptrs_, dn_ptrs_), so the staging is unchanged.
void PromptPath::experts_mmq(int l, const float* lat, const int32_t* ids, int rows, float* out, cudaStream_t st) {
    const Geometry& g = m_.geo();
    const int NE = g.n_expert, LT = g.n_latent, F = g.n_ff_exp, k = g.n_used;
    const ExpertLayer& el = m_.pack().experts[(size_t) l];
    const int P = rows * k;
    mmq::quantize(lat, nullptr, mq_xq_tok_, el.gu_type, LT, LT, rows, st);
    bk::moe_sort(ids, rows, k, NE, eb_.sort_scr, eb_.bounds, eb_.tok, eb_.dst, nullptr, st);
    cudaMemcpyAsync(iq_bounds_.data(), eb_.bounds, (size_t) (NE + 1) * 4, cudaMemcpyDeviceToHost, st);
    if (cudaStreamSynchronize(st) != cudaSuccess) throw std::runtime_error("mistral5 prompt: the expert sort's bounds");
    int pos = 0, e = 0, slot = 0;
    while (pos < P) {
        while (e < NE && iq_bounds_[(size_t) e + 1] <= pos) ++e;
        if (e >= NE) break;
        const int first_e = e;
        cudaEventSynchronize(mq_bounds_ev_[slot]);   // the previous batch's upload from this slot's host buffer has landed
        int32_t* bounds_h = mq_bounds_h_[slot];
        int batch = 0, nb = 0, max_rows = 0;
        bounds_h[0] = 0;
        for (int q = e; q < NE && batch < kMqBatchPairs; ++q) {
            const int a0 = std::max(iq_bounds_[(size_t) q], pos), b0 = iq_bounds_[(size_t) q + 1];
            const int rem = std::max(0, b0 - a0);
            const int take = std::min(rem, kMqBatchPairs - batch);
            batch += take;
            max_rows = std::max(max_rows, take);
            // An unrouted expert keeps a bounds entry (a repeated value) so bounds index zt stays aligned with
            // w_ptrs[first_e + zt]; MMQ's tile loop skips the empty expert.
            bounds_h[++nb] = batch;
            if (take < rem) break;   // this expert continues in the next batch
        }
        if (nb == 0) break;
        cudaMemcpyAsync(mq_bounds_[slot], bounds_h, (size_t) (nb + 1) * 4, cudaMemcpyHostToDevice, st);
        cudaEventRecord(mq_bounds_ev_[slot], st);
        mmq::gather_q8(mq_xq_tok_, rows, eb_.tok + pos, mq_xq_gu_, batch, LT, st);
        mmq::Product up;
        up.w_ptrs = (const void* const*) (up_ptrs_ + (size_t) l * NE + first_e);
        up.type = el.gu_type;
        up.w_rows = F;
        up.w_cols = LT;
        up.n = nb;
        up.xq = mq_xq_gu_;
        up.bounds = mq_bounds_[slot];
        up.ids = mq_ident_;
        up.total_rows = batch;
        up.max_rows = max_rows;
        up.dst = mq_gu_;
        up.ld_dst = F;
        mq_ctx_->run(up, st);
        mmq::relu2_clamped_quantize(mq_gu_, mq_xq_h_, el.d_type, batch, F, g.clamp, st);
        mmq::Product dn;
        dn.w_ptrs = (const void* const*) (dn_ptrs_ + (size_t) l * NE + first_e);
        dn.type = el.d_type;
        dn.w_rows = LT;
        dn.w_cols = F;
        dn.n = nb;
        dn.xq = mq_xq_h_;
        dn.bounds = mq_bounds_[slot];
        dn.ids = eb_.dst + pos;
        dn.total_rows = batch;
        dn.max_rows = max_rows;
        dn.dst = out;
        dn.ld_dst = LT;
        mq_ctx_->run(dn, st);
        pos += batch;
        slot = (slot + 1) & (kMqBoundsSlots - 1);
    }
}

void PromptPath::experts(int l, const float* lat, const int32_t* ids, int rows, float* out, cudaStream_t st) {
    const Geometry& g = m_.geo();
    const int NE = g.n_expert, LT = g.n_latent;
    const ExpertLayer& el = m_.pack().experts[(size_t) l];
    const bool colmajor_dn = m_.tier() && m_.tier()->sparse_down();
    if (el.gu_type == kTypeMxfp4 && el.d_type == kTypeMxfp4) {
        mx::quantize_tokens(lat, rows, LT, LT, route_act_, st);
        if (staging_) cudaStreamWaitEvent(st, copied_[l & 1], 0);
        expert_products(g, eb_, reinterpret_cast<const unsigned long long*>(up_ptrs_ + (size_t) l * NE),
                        reinterpret_cast<const unsigned long long*>(dn_ptrs_ + (size_t) l * NE), route_act_, rows, ids, rows,
                        (int64_t) rows * g.n_used, out, st, colmajor_dn, m_.tier() && m_.tier()->fmt(l).down_sectors);
    } else {
        if (staging_) cudaStreamWaitEvent(st, copied_[l & 1], 0);
        if (mq_layer_ok(el, g)) {
            if (!mq_) throw std::runtime_error("mistral5 prompt: the MMQ expert path is not allocated");
            experts_mmq(l, lat, ids, rows, out, st);
        } else {
            if (!iq_) throw std::runtime_error("mistral5 prompt: the native expert fallback is not allocated");
            experts_native(l, lat, ids, rows, out, st);
        }
    }
    if (staging_ && !hold_) {
        cudaEventRecord(done_[l & 1], st);   // only the last chunk releases the layer's staging
        // Let the first sort and products launch before another transfer can block their first use.
        if (l + 1 < g.n_moe) issue(l + 1, rows);
    }
}

bool PromptPath::prepare_idx_panels(const SdsaCache& c, int64_t pos_end, const float* qf, int rows, int heads,
                                    uint32_t*& k_panels, float*& q_panels, cudaStream_t st) {
    k_panels = nullptr;
    q_panels = nullptr;
    const Geometry& g = m_.geo();
    const int n_panel = (rows / 32) * 32;
    if (!began_ || heads != 4 || g.idx_dim != kIdxDim || n_panel <= 0 || pos_end <= g.top_k || pos_end > INT32_MAX)
        return false;
    const auto align256_b = [](size_t b) { return (std::max<size_t>(b, 16) + 255) & ~(size_t) 255; };
    const size_t key_bytes = idx_panel_key_bytes((int) pos_end);
    const size_t key_aligned = align256_b(key_bytes);
    const size_t q_bytes = idx_panel_query_bytes(n_panel);
    const size_t go_bytes =
        (size_t) w_->R * (size_t) std::max<int64_t>(g.gdp.out_cols(), (int64_t) heads * g.idx_dim) * 4u;
    if (key_aligned + q_bytes > go_bytes) return false;
    // w_->go is dead once idx_prepare finishes, but verify qf does not overlap [w_->go, w_->go + go_bytes).
    const uintptr_t go0 = reinterpret_cast<uintptr_t>(w_->go), go1 = go0 + go_bytes;
    const uintptr_t qf0 = reinterpret_cast<uintptr_t>(qf);
    const uintptr_t qf1 = qf0 + (size_t) rows * (size_t) heads * (size_t) g.idx_dim * 4u;
    if (qf0 < go1 && qf1 > go0) return false;
    k_panels = reinterpret_cast<uint32_t*>(w_->go);
    q_panels = reinterpret_cast<float*>(reinterpret_cast<uint8_t*>(w_->go) + key_aligned);
    if (((uintptr_t) k_panels & 15u) != 0 || ((uintptr_t) q_panels & 15u) != 0 || ((uintptr_t) qf & 15u) != 0) {
        k_panels = nullptr;
        q_panels = nullptr;
        return false;
    }
    idx_panels(c, (int) pos_end, qf, n_panel, k_panels, q_panels, st);
    return true;
}

}  // namespace basalt::models::mistral5
