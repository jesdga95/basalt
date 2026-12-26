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
#include "basalt/log.hpp"
#include "basalt/platform/memory.hpp"
#include "basalt/prefill/moe_mxfp8.hpp"
#include "basalt/prefill/mx8_dense.hpp"
#include "models/mistral5/experts.hpp"
#include "models/mistral5/pass_plan.hpp"
#include "models/mistral5/prompt_iq.hpp"
#include "models/mistral5/session_internal.hpp"

#include <cublas_v2.h>

#include <algorithm>
#include <stdexcept>
#include <tuple>

namespace basalt::models::mistral5 {
namespace bk = basalt::kernels;
namespace mx = basalt::prefill::mxfp8;

namespace {

constexpr uint64_t kBlasWorkspace = 32ull << 20;

constexpr int kTypeMxfp4 = 39;
constexpr uint64_t kMiB = 1ull << 20;
constexpr uint64_t kStageRoom = 32 * kMiB;   // beside the staging's own bytes: its zeroed page and the allocation's granule
constexpr uint64_t kMargin = 256 * kMiB;   // beside the path's own bytes: the products' launch scratch

// A chunk's own bytes in a pass beside chunk 0: its streams and its rows.
uint64_t pass_row_bytes(const Geometry& g) { return (uint64_t) kStreams * g.n_embd * 4 + 2 * 4; }

// What a sliced pass of n > 1 chunks of `rows` rows takes beside chunk 0's own buffers (open_pass).
uint64_t sliced_pass_bytes(const Geometry& g, int64_t rows, int n) {
    if (n < 2) return 0;
    const int64_t R = n * rows, P = R * g.n_used;
    return (uint64_t) (n - 1) * rows * pass_row_bytes(g) + (uint64_t) R * g.n_latent * 4 + mx::act_bytes(R, g.n_latent) +
           (uint64_t) P * (4 * 4 + (uint64_t) g.n_latent * 4) + bk::moe_sort_scratch((int) P, g.n_expert) +
           (n > g.n_used ? mx::act_bytes(R, g.n_ff_exp) : 0);
}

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
    for (cudaEvent_t e : {copied_[0], copied_[1], done_[0], done_[1], staged_})
        if (e) cudaEventDestroy(e);
    if (io_h_) cudaFreeHost(io_h_);
    cpu_wait();
    for (void* p : {(void*) ids_h_, (void*) lat_h_, (void*) cpu_out_})
        if (p) cudaFreeHost(p);
    if (ids_d_) cudaFree(ids_d_);
    platform::free_aligned(acts_);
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
    for (cudaEvent_t* e : {&copied_[0], &copied_[1], &done_[0], &done_[1], &staged_})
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
    // The MTP layer runs on the window path. Its MXFP4 weights do not require full-layer prompt staging.
    const auto& layers = m_.pack().experts;
    const auto mxfp4 = [](const ExpertLayer& e) { return e.gu_type == kTypeMxfp4 && e.d_type == kTypeMxfp4; };
    selective_ = !m_.tier()->peer() && std::none_of(layers.begin(), layers.begin() + m_.geo().n_moe, mxfp4);
    mxfp4_card_ = m_.tier()->peers().empty() && std::all_of(layers.begin(), layers.begin() + m_.geo().n_moe, mxfp4);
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
    // A sliced pass's expert rows are one large block beside the staging: the larger of the two first, as blocks_need counts.
    const size_t run = n > 1 ? (size_t) n * P * g.n_latent * sizeof(float) : 0;
    const bool deep = run == 0 && stage_n_ > 0 && bufs_.left >= bytes + prompt_work_bytes(g, rows_, m_.context(), true);
    bool ok = true;
    if (run > bytes) pass_rows_ = (float*) bufs_.take(run, ok);
    if (stage_n_ > 0 && !deep) staging_ = (uint8_t*) bufs_.take(bytes, ok);
    if (run > 0 && run <= bytes) pass_rows_ = (float*) bufs_.take(run, ok);
    pass_bytes_ += run;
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
    if (file_buf_) cudaFreeHost(file_buf_);
    file_buf_ = nullptr;
    staging_ = nullptr;
    stage_n_ = 0;
    *w_ = Work{};
    eb_ = ExpertBufs{};
    chunks_.clear();
    pass_eb_ = ExpertBufs{};
    pass_xq_ = nullptr;
    pass_rows_ = nullptr;
    pass_bytes_ = 0;
    tail_streams_ = nullptr, tail_io_ = nullptr, tail_rows_ = 0;   // (the buffers are in bufs_)
    hold_ = false;
}

int PromptPath::pass_limit() const { return selective_ ? 1 : kPassChunks; }

void PromptPath::use(int s) {
    const bool tail = s >= pass_cap();   // the short last chunk's
    w_->streams = tail ? tail_streams_ : chunks_[(size_t) s].streams;
    w_->io = tail ? tail_io_ : chunks_[(size_t) s].io;
    if (tail || !chunks_[(size_t) s].lat) return;
    const Chunk& c = chunks_[(size_t) s];
    w_->lat = c.lat, w_->rw = c.rw, w_->ex_rows = c.ex_rows, w_->ids = c.ids;
}

// Every chunk's latents, choices, weights and experts' rows in one run of memory each, chunk after chunk, so that a product
// reads an expert's weights once for the whole pass's rows: a narrow chunk alone gives an expert too few rows to fill the
// product's tiles.
bool PromptPath::open_pass(int n) {
    const Geometry& g = m_.geo();
    const size_t R = (size_t) rows_, P = R * g.n_used, LT = (size_t) g.n_latent, G = (size_t) n;
    bool ok = true;
    const auto take = [&](size_t b) {
        pass_bytes_ += b;
        return bufs_.take(b, ok);
    };
    float* lat = (float*) take(G * R * LT * 4);
    float* rw = (float*) take(G * P * 4);
    int32_t* ids = (int32_t*) take(G * P * 4);
    pass_xq_ = take(mx::act_bytes((int64_t) (G * R), g.n_latent));
    pass_eb_.sort_scr = take(bk::moe_sort_scratch((int) (G * P), g.n_expert));
    pass_eb_.bounds = (int32_t*) take((size_t) (g.n_expert + 1) * 4);
    pass_eb_.blk = (int32_t*) take((size_t) (g.n_expert + 1) * 4);
    pass_eb_.tok = (int32_t*) take(G * P * 4), pass_eb_.dst = (int32_t*) take(G * P * 4);
    // An expert takes at most one pair a row, so a range of one expert needs the pass's rows of hidden rows. A chunk's own
    // (rows x n_used pairs) hold that for up to n_used chunks; a longer pass has its own.
    hidden_ = (int64_t) std::max(n, g.n_used) * rows_;
    pass_eb_.xq_h = n > g.n_used ? take(mx::act_bytes(hidden_, g.n_ff_exp)) : eb_.xq_h;
    for (size_t s = 0; ok && s < G; ++s) {
        if (s > 0) {
            Chunk c;
            c.streams = (float*) take(R * kStreams * g.n_embd * 4);
            c.io = (int32_t*) take(2 * R * 4);
            chunks_.push_back(c);
        }
        Chunk& c = chunks_.back();
        c.lat = lat + s * R * LT, c.rw = rw + s * P, c.ids = ids + s * P, c.ex_rows = pass_rows_ + s * P * LT;
    }
    return ok;
}

bool PromptPath::begin(cudaStream_t st, int rows, int left, bool& windows, std::string& err) {
    // the open tables may point at slots that hold other experts by now; a short read's buffers are too narrow for a long one
    if ((aged_ || (began_ && routed_only_ && rows > kRoutedOnlyRows)) && !end(st, err)) return false;
    // the buffers' rows: the read's, in steps of kMinChunk, at most kMaxChunk
    if (!began_) {   // a fresh read tries the widest buffers and two staging rings again
        fit_ = cap_;
        stage_rings_ = 2;
    }
    // A sliced plan counts its passes over the read it was made for: a longer one is planned again, at any width.
    if (began_ && sliced_) {
        if (left <= planned_) return true;
        fit_ = kMaxChunk;
        stage_rings_ = 2;
    }
    const int want = std::min(fit_, (std::max(rows, 1) + kMinChunk - 1) / kMinChunk * kMinChunk);
    if (began_ && !sliced_ && rows_ >= want) return true;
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
        limit_ = kSlicedChunks, cap_ = kMaxChunk;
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
        return selective_ ? std::min(most, iq::kGroup) : most;
    };
    // the room: the buffers, and the staging rings of the experts off the card, which grow as the tier lends
    const auto savings_at = [&](int w) {
        const uint64_t budget = prompt_work_bytes(g, w, m_.context(), false) + input_bytes(g, w, false);
        const uint64_t used = prompt_work_bytes(g, w, m_.context(), true) + input_bytes(g, w, true);
        return budget > used ? budget - used : 0;
    };
    const auto savings = [&] { return savings_at(rows_); };
    int most = most_off();
    sliced_ = false;
    slice_ = kSlice;
    // Slices are what a card short of memory reads in, and their width sets the passes over the experts: they count the
    // buffers as laid out. Otherwise the full budget is kept, as at the start's placement.
    const auto own_bytes = [&] { return work_bytes(rows_) + kMargin - (sliced_ ? savings() : 0); };
    uint64_t own = own_bytes();
    const bool can_slice = prompt_tight_staging() && mxfp4_card_;
    // the layers whose displaced copies go into the staging before the read starts: two a ring, none in the smaller stagings
    const auto staged_layers = [&] { return sliced_ || stage_rings_ < 2 ? 0 : tier->peers().empty() ? 4 : 2; };
    const auto ring_n = [&] { return sliced_ ? std::min(most, slice_) : most; };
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
        const uint64_t staging = (uint64_t) stage_rings_ * (uint64_t) ring_n() * slot;
        const uint64_t need = staging_need(own + extra + staging, avail, tier->lent_bytes(), tier->free_floor(),
                                           most > 0 ? staging + kStageRoom : 0);
        if (avail >= need) break;
        // without partial_lend (homes on the card, or non-VMM copies), drop grown ext slots before narrowing the chunk
        if (!shrunk && !tier->partial_lend() && !tier->frozen()) {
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
        const bool lent = round < 8 && tier->partial_lend() && tier->lend(need, true, (sliced_ ? 0 : savings()) + kMargin, staged_layers());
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
            // sliced, each pass reads every expert again: the widest chunk that fits, a step at a time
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
        const bool slices = can_slice && most > kSlice;
        if (!lent && most > 0 && prompt_tight_staging() && !selective_ && !sliced_ && (slices || stage_rings_ > 1)) {
            // a layer in slices, where that applies: the staging no longer grows with the experts; else one ring instead of two
            // (lending for the one ring can take a layer past kSlice experts: slices then, unless the ring
            // fits by that round: a fit is kept)
            if (slices) sliced_ = true, stage_rings_ = 2;
            else stage_rings_ = 1;
            rows_ = want, fit_ = kMaxChunk;   // the new mode's widest is still to be found
            own = own_bytes();
            if (!slices)
                basalt::log::info("basalt mistral5", "prompt path: one staging layer (the card is %llu MiB short for two)",
                                  (unsigned long long) (short_b >> 20));
            round = -1;
            continue;
        }
        if (!lent && sliced_ && slice_ > kMinSlice) {   // narrower slices: smaller rings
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
        tier->settle();
        most = most_off();
    }
    // The chunks keep the single-chunk row boundaries (each takes the rows one chunk after the other would), so a pass of
    // several reads the same numbers. Their streams were lent room above where the tier could give it; else the room left.
    int pass = 1;
    if (!selective_ && !sliced_ && most > 0 && rows > rows_) {
        size_t free_b = 0, total_b = 0;
        if (core::gpu_mem_info(&free_b, &total_b) != cudaSuccess) {
            err = "cannot query free memory for prompt passes";
            return false;
        }
        // The buffers take their products' shared layout, savings() less than own (the full budget the start's placement keeps):
        // the other chunks' streams fit beside what the buffers take.
        const uint64_t held = tier->free_floor() + own - savings() + (uint64_t) stage_rings_ * (uint64_t) most * slot + (uint64_t) tail_rows * pass_row_bytes(g);
        free_b += tier->lent_bytes();
        pass = room_chunks(free_b, held, (uint64_t) rows_ * pass_row_bytes(g), whole(), kMaxPass);
    }
    // Sliced, a pass of several chunks copies each slice once for all of them, and the copies are most of a chunk's time.
    // The plan with the fewest passes over the read, then the widest slice (small ones cost copy calls and overlap), then the
    // widest chunk (less of the dense work's overhead). One chunk of the width found above always fits.
    if (sliced_) {
        const int64_t read = std::max({rows, left, 1});
        struct Plan {
            int slice, w, n, passes;
            uint64_t need, staging, run;   // its bytes, and the two large blocks among them
        };
        std::vector<Plan> plans;
        const int widest = rows_;
        for (int w = widest; w >= kMinChunk; w -= kMinChunk) {
            const uint64_t base = work_bytes(w) + kMargin - savings_at(w);   // as own_bytes
            for (int slice = slice_; slice >= kMinSlice; slice /= 2) {
                const uint64_t staging = (uint64_t) stage_rings_ * (uint64_t) std::min(most, slice) * slot;
                for (int n = (int) std::min<int64_t>(limit_, (read + w - 1) / w); n >= 1; --n) {
                    const uint64_t run = n > 1 ? (uint64_t) n * w * g.n_used * g.n_latent * 4 : 0;
                    plans.push_back({slice, w, n, (int) ((read + (int64_t) n * w - 1) / ((int64_t) n * w)),
                                     base + staging + sliced_pass_bytes(g, w, n), staging + kStageRoom, run});
                }
            }
        }
        std::sort(plans.begin(), plans.end(), [](const Plan& a, const Plan& b) {
            return std::tie(a.passes, b.slice, b.w, a.n) < std::tie(b.passes, a.slice, a.w, b.n);
        });
        uint64_t avail = 0;
        const auto look = [&] {
            size_t free_b = 0, total_b = 0;
            if (core::gpu_mem_info(&free_b, &total_b) != cudaSuccess) return false;
            free_b += tier->lent_bytes();
            avail = free_b > tier->free_floor() ? free_b - tier->free_floor() : 0;
            return true;
        };
        bool known = look();
        uint64_t refused = UINT64_MAX;   // a lend that failed: nothing as large is asked for again
        for (const Plan& p : plans) {
            if (!known) break;
            const auto need = [&] { return blocks_need(p.need, avail, tier->lent_bytes(), tier->free_floor(), p.staging, p.run); };
            if (const uint64_t ask = need(); ask > avail) {
                if (ask >= refused) continue;
                const bool lent = tier->partial_lend() && tier->lend(ask, true, kMargin, 0);
                if (tier->tier_failed()) {
                    err = "could not move the expert copies for the prompt";
                    return false;
                }
                if (!lent) {
                    refused = ask;
                    continue;
                }
                tier->settle();
                most = most_off();
                known = look();
                if (!known || need() > avail) continue;
            }
            slice_ = p.slice, rows_ = p.w, pass = p.n;
            break;
        }
        if (!known) {
            err = "cannot query free memory for prompt passes";
            return false;
        }
    }
    if (!m_.experts()->prompt_begin(st, err) || cudaStreamSynchronize(st) != cudaSuccess) return false;
    bufs_.base = tier->lent_data();
    // If sharing saves the entire loan, the allocations fit outside it. Protect even its last slot.
    const uint64_t loan = tier->lent_bytes();
    const bool protect = loan && loan <= savings() && !sliced_;   // (slices spent the savings on their width)
    bufs_.left = protect ? 0 : loan;
    stage_n_ = ring_n();
    // The room for the slices' buffers was there but in pieces: fewer chunks, then a narrower one. The staging's clear
    // has written over lent copies, so the loan ends first; the next begin takes a new one.
    const auto narrower = [&] {
        free_all();
        if (pass > 1) limit_ = pass / 2;
        else cap_ = std::max(kMinChunk, rows_ * 3 / 4 / kMinChunk * kMinChunk);
        const bool ok = restore_tier(st, err) && begin(st, rows, left, windows, err);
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
    if (selective_) {
        if (most && tier->reads_open() &&
            cudaHostAlloc((void**) &file_buf_, 2 * (size_t) most * slot, cudaHostAllocDefault) != cudaSuccess) {
            cudaGetLastError();
            file_buf_ = nullptr;   // mapped file fallback
        }
        began_ = true;
        return true;
    }
    if (sliced_ && pass > 1) {
        if (!open_pass(pass)) {   // fewer chunks a pass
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
    bk::NativeExpertLayout L = bk::native_expert_layout(kTypeMxfp4, kTypeMxfp4, g.n_latent, g.n_ff_exp);
    bk::native_expert_gateless(L, g.clamp);
    const uint64_t untouched = protect ? loan : bufs_.left;
    int reused = 0, ready = 0;
    ram_.assign((size_t) NL, {});
    off_k_.assign((size_t) NL, std::vector<int32_t>((size_t) NE, -1));
    std::vector<const void*> up((size_t) NL * NE), dn((size_t) NL * NE);
    units_.clear();
    first_unit_.assign((size_t) NL + 1, 0);
    for (int l = 0; l < NL; ++l) {
        int k = 0, nb = 0, tail = stage_n_;
        first_unit_[(size_t) l] = (int) units_.size();
        units_.push_back({l, 0, 0, 0, NE});
        const int occupied = l < 2 ? 0 : (int) ram_[(size_t) l - 2].size();
        for (int e = 0; e < NE; ++e) {
            const core::ExpertTier::Source src = tier->locate(l, e);
            const uint8_t* dev = src.dev;
            if (!dev) {
                dev = tier->lent_copy(l, e, untouched);
                if (dev) ++reused;
            }
            if (!dev) {
                if (sliced_ && k == stage_n_) {   // the slice's ring is full: the next slice starts at this expert
                    units_.back().k1 = (int) ram_[(size_t) l].size(), units_.back().e1 = e;
                    units_.push_back({l, units_.back().k1, 0, e, NE});
                    k = 0;
                }
                const size_t ring = (units_.size() - 1) % (size_t) stage_rings_;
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
                if (l < staged_layers() && x.host && tail > occupied) {
                    const uint8_t* src_ptr = tier->lent_copy(l, e, loan);
                    const uintptr_t src_addr = (uintptr_t) src_ptr, begin = (uintptr_t) staging_;
                    // The initial clear has already consumed any slot overlapping staging.
                    if (src_ptr && (src_addr + x.bytes <= begin || src_addr >= begin + staging_bytes())) save = src_ptr;
                }
                x.k = save && l >= 2 ? --tail : k++;
                uint8_t* to = staging_ + (ring * stage_n_ + x.k) * slot;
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
                off_k_[(size_t) l][(size_t) e] = (int32_t) ram_[(size_t) l].size();
                ram_[(size_t) l].push_back(x);
            }
            up[(size_t) l * NE + e] = dev;
            dn[(size_t) l * NE + e] = dev + m_.pack().experts[(size_t) l].layout.down_off;
        }
        units_.back().k1 = (int) ram_[(size_t) l].size();
    }
    first_unit_[(size_t) NL] = (int) units_.size();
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
    if (sliced_)
        basalt::log::info("basalt mistral5", "prompt path: chunks of %d rows, each layer's experts in slices of %d", rows_, slice_);
    planned_ = std::max(rows, left);
    limit_ = kSlicedChunks;
    fit_ = std::min(fit_, cap_), cap_ = kMaxChunk;   // (a retry's width holds for this read)
    // a routed-only read copies on the session stream: the staging's clear on copy_ comes first
    routed_only_ = routed_read(std::max(rows, left)) && routed_buffers();
    if (routed_only_ && cudaStreamSynchronize(copy_) != cudaSuccess) {
        free_all();
        err = "cannot clear the prompt's staging";
        return false;
    }
    began_ = true;
    return true;
}

bool PromptPath::end(cudaStream_t st, std::string& err) {
    if (!began_) return true;
    began_ = aged_ = false;
    routed_end();
    cudaStreamSynchronize(st);
    free_all();
    if (used_) {
        basalt::log::info("basalt mistral5", "prompt experts: %lld used, %lld copied, %lld from file",
                          (long long) used_, (long long) transfers_, (long long) file_count_);
        used_ = transfers_ = file_count_ = 0;
    }
    return restore_tier(st, err);
}

uint64_t PromptPath::held_bytes() const {
    if (!began_) return 0;
    return work_bytes(rows_) + pass_bytes_ + (staging_ ? staging_bytes() : 0);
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

void PromptPath::issue(int u, int rows) {
    const Unit& unit = units_[(size_t) u];
    const int l = unit.l, b = u % stage_rings_;
    const std::span<Staged> staged = std::span(ram_[(size_t) l]).subspan((size_t) unit.k0, (size_t) (unit.k1 - unit.k0));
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
        cudaSetDevice(m_.tier()->peers()[card]->device());
        cudaStreamWaitEvent(bounce_.st[card], copied_[b], 0);
        for (const Staged& x : staged) {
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
    for (Staged& x : staged) {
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
    // Both rings are free at the start of a pass. On wide chunks the dense blocks can
    // cover a full layer of transfers. Fill a short first batch from the second layer.
    if (l == 0 && !sliced_ && stage_rings_ > 1 && rows >= kHomeChunk && ram_.size() > 1 && m_.tier()->peers().empty()) {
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
    first_pending_ = staging_ && !selective_ && m_.geo().n_moe > 0 && !routed_only_;
    if (!first_pending_) return;
    for (int b = 0; b < stage_rings_; ++b) cudaEventRecord(done_[b], st);   // the previous pass has finished reading the rings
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
                     const float* rw, int e0, int e1, bool rebase) {
    const int NE = g.n_expert, n = (e1 < 0 ? NE : e1) - e0, LT = g.n_latent, F = g.n_ff_exp;
    if (e0 == 0 && !rebase) bk::moe_sort(ids, rows, g.n_used, NE, b.sort_scr, b.bounds, b.tok, b.dst, nullptr, st);
    // bounds hold positions in the sorted rows, so a range of the experts reads and writes its own rows
    mx::plan_blocks_w4(b.bounds + e0, n, b.blk, st);
    mx::Product up;   // W4A8: the experts' MXFP4 codes widened to E4M3 on the FP8 block-scaled MMA
    up.blobs = up_blobs + e0;
    up.w_rows = F;
    up.w_cols = LT;
    up.n = n;
    up.act = xq_lat;
    up.act_rows = lat_rows;
    up.bounds = b.bounds + e0;
    up.blk_off = b.blk;
    up.blocks = mx::max_blocks_w4(max_pairs, n);
    up.ids = b.tok;
    up.w_mxfp4 = true;
    up.relu2_act = b.xq_h;   // the squared ReLU rounded to MXFP8 in the product's epilogue: H never lands in FP32
    up.relu2_rows = max_pairs;
    up.relu2_cap = g.clamp;
    up.relu2_base = rebase ? b.bounds + e0 : nullptr;   // the hidden rows from this range's first pair
    mx::run(up, st);
    mx::Product dn = up;
    dn.relu2_act = nullptr;
    dn.colmajor_w4 = colmajor_down;
    dn.down_sectors = down_sectors;
    dn.blobs = dn_blobs + e0;
    dn.w_rows = LT;
    dn.w_cols = F;
    dn.act = b.xq_h;
    dn.act_rows = max_pairs;
    dn.act_base = up.relu2_base;
    dn.relu2_base = nullptr;
    dn.ids = nullptr;
    dn.dst_ids = b.dst;
    if (rw) {
        if (e0 == 0) cudaMemsetAsync(out, 0, (size_t) rows * (size_t) LT * sizeof(float), st);
        dn.dst_tok = b.tok;
        dn.dst_weights = rw;
    }
    dn.dst = out;
    dn.ld_dst = LT;
    mx::run(dn, st);
}

void PromptPath::experts(int l, const float* lat, const int32_t* ids, int rows, float* out, cudaStream_t st) {
    const Geometry& g = m_.geo();
    if (selective_) return iq_experts(l, lat, ids, rows, out, st);
    if (routed_only_) return routed_experts(l, lat, ids, rows, out, st);
    const ExpertLayer& layer = m_.pack().experts[(size_t) l];
    const int NE = g.n_expert, LT = g.n_latent;
    const auto* up = reinterpret_cast<const unsigned long long*>(up_ptrs_ + (size_t) l * NE);
    const bool mx4 = layer.gu_type == kTypeMxfp4 && layer.d_type == kTypeMxfp4;
    // Every row's latent is quantized before the first product: the products' rows can cover the latents (lay_work).
    const size_t q8_row = bk::native_q8_1_bytes(LT);
    if (mx4) {
        mx::quantize_tokens(lat, rows, LT, LT, route_act_, st);
    } else {
        for (int r = 0; r < rows; r += 256)
            bk::native_quantize_q8_1(lat + (size_t) r * LT, (uint8_t*) w_->exq + r * q8_row, LT, std::min(256, rows - r), st);
    }
    const bool colmajor_dn = m_.tier() && m_.tier()->fmt(l).sparse_down, dn_sectors = m_.tier() && m_.tier()->fmt(l).down_sectors;
    // a layer's units in turn (one unless sliced_), each waiting for its ring's copies
    for (int u = first_unit_[(size_t) l]; u < first_unit_[(size_t) l + 1]; ++u) {
        const Unit& unit = units_[(size_t) u];
        if (staging_) cudaStreamWaitEvent(st, copied_[u % stage_rings_], 0);
        if (mx4) {
            expert_products(g, eb_, up, reinterpret_cast<const unsigned long long*>(dn_ptrs_ + (size_t) l * NE), route_act_,
                            rows, ids, rows, (int64_t) rows * g.n_used, out, st, colmajor_dn, dn_sectors, nullptr, unit.e0, unit.e1);
        } else {
            // The native products use one window of scratch, even for a much longer staged prompt.
            for (int r = 0; r < rows; r += kRows)
                grouped_experts(*w_, g, layer, up, (const uint8_t*) w_->exq + r * q8_row, ids + (size_t) r * g.n_used,
                                std::min(kRows, rows - r), out + (size_t) r * g.n_used * LT, st);
        }
        if (staging_ && !hold_) {
            cudaEventRecord(done_[u % stage_rings_], st);   // only the last chunk releases the ring
            // Let the first sort and products launch before another transfer can block their first use.
            if (u + 1 < (int) units_.size()) issue(u + 1, rows);
        }
    }
}

// The pairs of a pass may not fit the hidden rows: they are sorted first and the bounds read back, and each unit's experts run
// in ranges whose pairs fit, the hidden rows counted from the range's first pair.
void PromptPath::experts_pass(int l, int rows, cudaStream_t st) {
    const Geometry& g = m_.geo();
    const int NE = g.n_expert;
    const auto* up = reinterpret_cast<const unsigned long long*>(up_ptrs_ + (size_t) l * NE);
    const auto* dn = reinterpret_cast<const unsigned long long*>(dn_ptrs_ + (size_t) l * NE);
    const bool colmajor_dn = m_.tier()->fmt(l).sparse_down, dn_sectors = m_.tier()->fmt(l).down_sectors;
    const Chunk& c = chunks_[0];
    mx::quantize_tokens(c.lat, rows, g.n_latent, g.n_latent, pass_xq_, st);
    bk::moe_sort(c.ids, rows, g.n_used, NE, pass_eb_.sort_scr, pass_eb_.bounds, pass_eb_.tok, pass_eb_.dst, nullptr, st);
    bounds_h_.resize((size_t) NE + 1);
    if (cudaMemcpyAsync(bounds_h_.data(), pass_eb_.bounds, bounds_h_.size() * 4, cudaMemcpyDeviceToHost, st) != cudaSuccess ||
        cudaStreamSynchronize(st) != cudaSuccess)
        throw std::runtime_error("cannot read the prompt's expert ranges back");
    for (int u = first_unit_[(size_t) l]; u < first_unit_[(size_t) l + 1]; ++u) {
        const Unit& unit = units_[(size_t) u];
        if (staging_) cudaStreamWaitEvent(st, copied_[u % stage_rings_], 0);
        // an expert takes at most one pair a row and hidden_ holds the pass's rows: every range takes an expert or more
        for (int a = unit.e0, b = unit.e0; a < unit.e1; a = b) {
            while (b < unit.e1 && bounds_h_[(size_t) b + 1] - bounds_h_[(size_t) a] <= hidden_) ++b;
            if (b == a) throw std::runtime_error("an expert's prompt pairs do not fit the hidden rows");
            if (bounds_h_[(size_t) b] == bounds_h_[(size_t) a]) continue;
            expert_products(g, pass_eb_, up, dn, pass_xq_, rows, c.ids, rows, hidden_, c.ex_rows, st, colmajor_dn, dn_sectors,
                            nullptr, a, b, true);
        }
        if (staging_) {
            cudaEventRecord(done_[u % stage_rings_], st);
            if (u + 1 < (int) units_.size()) issue(u + 1, rows);
        }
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
