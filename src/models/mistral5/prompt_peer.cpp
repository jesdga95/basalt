// src/models/mistral5/prompt_peer.cpp - see prompt_peer.hpp.
#include "models/mistral5/prompt_peer.hpp"

#include "basalt/core/cuda_cc.hpp"
#include "basalt/core/expert_tier.hpp"
#include "basalt/core/on_device.hpp"
#include "basalt/kernels/expert_plan.hpp"
#include "basalt/kernels/iq_kernels.hpp"
#include "basalt/log.hpp"
#include "basalt/models/mistral5/kernels.hpp"
#include "basalt/prefill/moe_mxfp8.hpp"
#include "models/mistral5/prompt.hpp"

#include <algorithm>
#include <mutex>
#include <stdexcept>
#include <string>

namespace basalt::models::mistral5 {
namespace bk = basalt::kernels;
namespace mx = basalt::prefill::mxfp8;

namespace {

constexpr uint64_t kModuleMargin = 64ull << 20;
constexpr int kLadder[] = {3072, 1536, 768, 384, 192, 96, 64};
constexpr int kLadderN = (int) (sizeof kLadder / sizeof kLadder[0]);

uint64_t align16(uint64_t v) { return (v + 15) & ~15ull; }

struct ScratchLayout {
    uint64_t sort = 0, bounds = 0, blk = 0, tok = 0, dst = 0, exp = 0, ids = 0, rw = 0, xq_h = 0, xq_lat = 0;
    uint64_t out = 0, lat_in = 0, comb = 0, norm = 0, up_tab = 0, dn_tab = 0, total = 0;
};

ScratchLayout scratch_layout(const Geometry& g, int block_rows) {
    ScratchLayout l{};
    if (block_rows <= 0 || g.n_used <= 0 || g.n_expert <= 0 || g.n_ff_exp <= 0 || g.n_latent <= 0) return l;
    const int64_t R = block_rows, P = R * g.n_used, F = g.n_ff_exp, LT = g.n_latent, NE = g.n_expert, L = g.n_moe;
    l.sort = align16(bk::moe_sort_scratch((int) P, (int) NE));
    l.bounds = align16((uint64_t) (NE + 1) * 4);
    l.blk = align16((uint64_t) (NE + 1) * 4);
    l.tok = align16((uint64_t) P * 4);
    l.dst = align16((uint64_t) P * 4);
    l.exp = align16((uint64_t) P * 4);
    l.ids = align16((uint64_t) P * 4);
    l.rw = align16((uint64_t) P * 4);
    l.xq_h = align16((uint64_t) mx::act_bytes(P, F));
    l.xq_lat = align16((uint64_t) mx::act_bytes(R, LT));
    l.out = align16((uint64_t) P * (uint64_t) LT * 4);
    l.lat_in = align16((uint64_t) R * (uint64_t) LT * 4);
    l.comb = align16((uint64_t) R * (uint64_t) LT * 4);
    l.norm = align16((uint64_t) LT * 4);
    l.up_tab = align16((uint64_t) L * (uint64_t) NE * 8);
    l.dn_tab = align16((uint64_t) L * (uint64_t) NE * 8);
    l.total = l.sort + l.bounds + l.blk + l.tok + l.dst + l.exp + l.ids + l.rw + l.xq_h + l.xq_lat + l.out + l.lat_in +
              l.comb + l.norm + l.up_tab + l.dn_tab;
    return l;
}

cudaError_t scratch_alloc_raw(PeerScratch& s, const Geometry& g, int block_rows) {
    s = PeerScratch{};
    const ScratchLayout l = scratch_layout(g, block_rows);
    if (l.total == 0) return cudaErrorInvalidValue;
    void* p = nullptr;
    const cudaError_t e = cudaMalloc(&p, (size_t) l.total);
    if (e != cudaSuccess) return e;
    s.block = p;
    s.bytes = l.total;
    s.block_rows = block_rows;
    s.sort_bytes = l.sort;
    s.bounds_bytes = l.bounds;
    s.blk_bytes = l.blk;
    s.tok_bytes = l.tok;
    s.dst_bytes = l.dst;
    s.exp_bytes = l.exp;
    s.ids_bytes = l.ids;
    s.rw_bytes = l.rw;
    s.xq_h_bytes = l.xq_h;
    s.xq_lat_bytes = l.xq_lat;
    s.out_bytes = l.out;
    s.lat_in_bytes = l.lat_in;
    s.comb_bytes = l.comb;
    s.norm_bytes = l.norm;
    s.up_tab_bytes = l.up_tab;
    s.dn_tab_bytes = l.dn_tab;
    uint8_t* base = static_cast<uint8_t*>(p);
    uint64_t off = 0;
    const auto take = [&](uint64_t bytes) -> uint8_t* {
        uint8_t* q = base + off;
        off += bytes;
        return q;
    };
    s.sort_scr = take(l.sort);
    s.bounds = reinterpret_cast<int32_t*>(take(l.bounds));
    s.blk = reinterpret_cast<int32_t*>(take(l.blk));
    s.tok = reinterpret_cast<int32_t*>(take(l.tok));
    s.dst = reinterpret_cast<int32_t*>(take(l.dst));
    s.exp = reinterpret_cast<int32_t*>(take(l.exp));
    s.ids = reinterpret_cast<int32_t*>(take(l.ids));
    s.rw = reinterpret_cast<float*>(take(l.rw));
    s.xq_h = take(l.xq_h);
    s.xq_lat = take(l.xq_lat);
    s.out = reinterpret_cast<float*>(take(l.out));
    s.lat_in = reinterpret_cast<float*>(take(l.lat_in));
    s.comb = reinterpret_cast<float*>(take(l.comb));
    s.lat_norm = reinterpret_cast<float*>(take(l.norm));
    s.up_tab = reinterpret_cast<unsigned long long*>(take(l.up_tab));
    s.dn_tab = reinterpret_cast<unsigned long long*>(take(l.dn_tab));
    return cudaSuccess;
}

int lower_ladder(int br) {
    for (int i = 0; i < kLadderN; ++i)
        if (kLadder[i] < br) return kLadder[i];
    return 0;
}

}  // namespace

struct PromptPeer::Card {
    int device = -1;
    bool prompt_kernels = false;
    cudaStream_t stream = nullptr;
    cudaEvent_t in_ev = nullptr, out_ev = nullptr, out_read_ev = nullptr;
    uint8_t* pin = nullptr;
    size_t pin_bytes = 0;
    float *pin_lat = nullptr, *pin_rw = nullptr, *pin_norm = nullptr, *pin_comb = nullptr;
    int32_t* pin_ids = nullptr;
    PeerScratch scratch;
    int block_rows = 0;
    bool out_read_recorded = false;
};

uint64_t peer_scratch_bytes(const Geometry& g, int block_rows) { return scratch_layout(g, block_rows).total; }

int peer_block_rows(uint64_t avail, const Geometry& g) {
    for (int i = 0; i < kLadderN; ++i)
        if (avail >= peer_scratch_bytes(g, kLadder[i])) return kLadder[i];
    return 0;
}

bool peer_scratch_alloc(PeerScratch& s, const Geometry& g, int block_rows, std::string& err) {
    const cudaError_t e = scratch_alloc_raw(s, g, block_rows);
    if (e == cudaSuccess) return true;
    (void) cudaGetLastError();
    err = std::string("mistral5 prompt peer scratch: ") + cudaGetErrorString(e);
    return false;
}

void peer_scratch_free(PeerScratch& s) {
    if (s.block) cudaFree(s.block);
    s = PeerScratch{};
}

void peer_block_run(const Geometry& g, const PeerScratch& s, const unsigned long long* up_tab, const unsigned long long* dn_tab,
                    const float* lat, const int32_t* ids, const float* rw, const float* lat_norm, int rows, float* comb,
                    cudaStream_t stream) {
    const int LT = g.n_latent;
    mx::quantize_tokens(lat, rows, LT, LT, s.xq_lat, stream);
    ExpertBufs eb{};
    eb.sort_scr = s.sort_scr;
    eb.bounds = s.bounds;
    eb.tok = s.tok;
    eb.dst = s.dst;
    eb.exp = s.exp;
    eb.blk = s.blk;
    eb.xq_h = s.xq_h;
    expert_products(g, eb, up_tab, dn_tab, s.xq_lat, rows, ids, rows, (int64_t) rows * g.n_used, s.out, stream);
    latent_combine(s.out, rw, rows, g.n_used, LT, lat_norm, g.rms_eps, comb, stream);
}

PromptPeer::PromptPeer() = default;
PromptPeer::~PromptPeer() { shutdown(); }

bool PromptPeer::init(const Geometry& g, int main_device, const std::vector<int>& devices, int max_chunk_rows,
                      std::string& err) {
    shutdown();
    {
        const std::lock_guard<std::mutex> lk(err_mu_);
        failed_ = false;
        error_.clear();
    }
    if (g.n_used <= 0 || g.n_expert <= 0 || g.n_ff_exp <= 0 || g.n_latent <= 0 || g.n_moe <= 0 || max_chunk_rows < 1) {
        err = "mistral5 prompt peer: a bad geometry or chunk width";
        return false;
    }
    g_ = g;
    main_dev_ = main_device;
    max_chunk_rows_ = max_chunk_rows;
    n_layers_ = g.n_moe;
    n_expert_ = g.n_expert;
    k_ = g.n_used;
    lt_ = g.n_latent;
    ff_ = g.n_ff_exp;
    layer_card_.assign((size_t) n_layers_, -1);
    card_layer_count_.assign(devices.size(), 0);
    up_host_.assign((size_t) n_layers_ * (size_t) n_expert_, 0);
    dn_host_.assign((size_t) n_layers_ * (size_t) n_expert_, 0);
    cards_.reserve(devices.size());
    for (int dev : devices) {
        auto c = std::make_unique<Card>();
        c->device = dev;
        // Older peers have decode cubins only. Keep their index in the tier and stage their layers on the main card.
        cudaDeviceProp prop{};
        if (cudaGetDeviceProperties(&prop, dev) != cudaSuccess) {
            err = "mistral5 prompt peer: cannot query device " + std::to_string(dev);
            shutdown();
            return false;
        }
        c->prompt_kernels = core::cuda_cc_is_ours(prop.major, prop.minor);
        cards_.push_back(std::move(c));
    }
    for (auto& up : cards_) {
        Card& c = *up;
        const core::OnDevice od(c.device);
        bool ok = cudaStreamCreateWithFlags(&c.stream, cudaStreamNonBlocking) == cudaSuccess &&
                  cudaEventCreateWithFlags(&c.out_ev, cudaEventDisableTiming) == cudaSuccess;
        {
            const core::OnDevice odm(main_dev_);
            ok = ok && cudaEventCreateWithFlags(&c.in_ev, cudaEventDisableTiming) == cudaSuccess &&
                 cudaEventCreateWithFlags(&c.out_read_ev, cudaEventDisableTiming) == cudaSuccess;
        }
        if (!ok) {
            (void) cudaGetLastError();
            err = "mistral5 prompt peer: cannot create the card's stream and events";
            shutdown();
            return false;
        }
    }
    const uint64_t lat_b = align16((uint64_t) max_chunk_rows * (uint64_t) lt_ * 4);
    const uint64_t ids_b = align16((uint64_t) max_chunk_rows * (uint64_t) k_ * 4);
    const uint64_t rw_b = align16((uint64_t) max_chunk_rows * (uint64_t) k_ * 4);
    const uint64_t norm_b = align16((uint64_t) lt_ * 4);
    const uint64_t comb_b = align16((uint64_t) max_chunk_rows * (uint64_t) lt_ * 4);
    const size_t total = (size_t) (lat_b + ids_b + rw_b + norm_b + comb_b);
    for (auto& up : cards_) {
        Card& c = *up;
        const core::OnDevice od(main_dev_);
        uint8_t* p = nullptr;
        if (cudaHostAlloc((void**) &p, total, cudaHostAllocPortable) != cudaSuccess) {
            (void) cudaGetLastError();
            err = "mistral5 prompt peer: cannot pin the card's bounce (" + std::to_string(total >> 20) + " MiB)";
            shutdown();
            return false;
        }
        c.pin = p;
        c.pin_bytes = total;
        uint64_t off = 0;
        c.pin_lat = reinterpret_cast<float*>(p + off), off += lat_b;
        c.pin_ids = reinterpret_cast<int32_t*>(p + off), off += ids_b;
        c.pin_rw = reinterpret_cast<float*>(p + off), off += rw_b;
        c.pin_norm = reinterpret_cast<float*>(p + off), off += norm_b;
        c.pin_comb = reinterpret_cast<float*>(p + off), off += comb_b;
    }
    return true;
}

void PromptPeer::reset_layers() {
    std::fill(layer_card_.begin(), layer_card_.end(), -1);
    std::fill(card_layer_count_.begin(), card_layer_count_.end(), 0);
    std::fill(up_host_.begin(), up_host_.end(), 0);
    std::fill(dn_host_.begin(), dn_host_.end(), 0);
}

void PromptPeer::classify(core::ExpertTier& tier) {
    tier_ = &tier;
    reset_layers();
    if (cards_.empty() || tier.peers().size() < 2) return;
    if (tier.peers().size() != cards_.size()) {
        fail("the tier's peer cards do not match the opened cards");
        return;
    }
    for (size_t c = 0; c < cards_.size(); ++c)
        if (tier.peers()[c]->device() != cards_[c]->device) {
            fail("a peer card's device changed");
            return;
        }
    bk::NativeExpertLayout L = bk::native_expert_layout(39, 39, lt_, ff_);
    bk::native_expert_gateless(L, g_.clamp);
    down_off_ = L.down_off;
    for (int l = 0; l < n_layers_; ++l) {
        const int c = tier.peer_card_index(l);
        if (c < 0 || (size_t) c >= cards_.size()) continue;
        if (!cards_[(size_t) c]->prompt_kernels) continue;
        if (!tier.peer_for(l) || tier.peer_for(l) != tier.peers()[(size_t) c].get()) continue;
        bool all = true;
        for (int e = 0; e < n_expert_; ++e) {
            const core::ExpertTier::Source s = tier.locate(l, e);
            if (!s.peer || !tier.peers()[(size_t) c]->has(l, e)) {
                all = false;
                break;
            }
        }
        if (!all) continue;
        const size_t base = (size_t) l * (size_t) n_expert_;
        for (int e = 0; e < n_expert_; ++e) {
            const uint8_t* p = tier.locate(l, e).peer;
            up_host_[base + (size_t) e] = (unsigned long long) (uintptr_t) p;
            dn_host_[base + (size_t) e] = (unsigned long long) (uintptr_t) (p + down_off_);
        }
        layer_card_[(size_t) l] = c;
        card_layer_count_[(size_t) c]++;
    }
}

bool PromptPeer::set_layer(int layer, int card, const std::vector<unsigned long long>& up,
                           const std::vector<unsigned long long>& dn, std::string& err) {
    if (layer < 0 || layer >= n_layers_ || card < 0 || (size_t) card >= cards_.size() ||
        up.size() != (size_t) n_expert_ || dn.size() != (size_t) n_expert_) {
        err = "mistral5 prompt peer: a bad layer placement";
        return false;
    }
    const int old = layer_card_[(size_t) layer];
    if (old >= 0 && old != card) card_layer_count_[(size_t) old]--;
    if (old != card) card_layer_count_[(size_t) card]++;
    layer_card_[(size_t) layer] = card;
    const size_t base = (size_t) layer * (size_t) n_expert_;
    std::copy(up.begin(), up.end(), up_host_.begin() + (std::ptrdiff_t) base);
    std::copy(dn.begin(), dn.end(), dn_host_.begin() + (std::ptrdiff_t) base);
    return true;
}

int PromptPeer::layer_card(int layer) const {
    if (layer < 0 || layer >= n_layers_ || layer >= (int) layer_card_.size()) return -1;
    const int c = layer_card_[(size_t) layer];
    if (c < 0 || (size_t) c >= cards_.size() || cards_[(size_t) c]->block_rows <= 0) return -1;
    return c;
}

int PromptPeer::device(size_t card) const {
    return card < cards_.size() ? cards_[card]->device : -1;
}

int PromptPeer::block_rows(size_t card) const {
    return card < cards_.size() ? cards_[card]->block_rows : 0;
}

bool PromptPeer::failed(std::string& err) const {
    const std::lock_guard<std::mutex> lk(err_mu_);
    if (!failed_) return false;
    err = "mistral5 prompt peer: " + error_;
    return true;
}

void PromptPeer::fail(const std::string& why) {
    bool first = false;
    {
        const std::lock_guard<std::mutex> lk(err_mu_);
        if (!failed_) {
            failed_ = true;
            error_ = why;
            first = true;
        }
    }
    if (first) basalt::log::error("basalt mistral5", "prompt peer: %s", why.c_str());
}

void PromptPeer::throw_error(const std::string& why) {
    fail(why);
    throw std::runtime_error("mistral5 prompt peer: " + why);
}

bool PromptPeer::open(int chunk_rows, std::string& err) {
    if (failed(err)) return false;
    if (cards_.empty()) return true;
    std::vector<uint64_t> budgets(cards_.size(), 0);
    for (size_t c = 0; c < cards_.size(); ++c) {
        if (card_layer_count_[c] <= 0) continue;
        const core::OnDevice od(cards_[c]->device);
        size_t free_b = 0, total_b = 0;
        const cudaError_t e = cudaMemGetInfo(&free_b, &total_b);
        if (e != cudaSuccess) {
            (void) cudaGetLastError();
            const std::string why = "cannot query the card's free memory: " + std::string(cudaGetErrorString(e));
            fail(why);
            err = "mistral5 prompt peer: " + why;
            return false;
        }
        const uint64_t reserve = tier_ ? tier_->peer_reserve_bytes(c) : 0;
        const uint64_t need = reserve + kModuleMargin;
        budgets[c] = (uint64_t) free_b > need ? (uint64_t) free_b - need : 0;
    }
    return open_with_budget(budgets, chunk_rows, err);
}

bool PromptPeer::open_with_budget(const std::vector<uint64_t>& budgets, int chunk_rows, std::string& err) {
    if (failed(err)) return false;
    if (chunk_rows < 1 || chunk_rows > max_chunk_rows_) {
        err = "mistral5 prompt peer: a chunk of " + std::to_string(chunk_rows) + " rows does not fit the bounce";
        return false;
    }
    free_all();
    if (failed(err)) return false;
    std::string hard_err;
    for (size_t c = 0; c < cards_.size() && hard_err.empty(); ++c) {
        Card& cd = *cards_[c];
        cd.block_rows = 0;
        if (card_layer_count_[c] <= 0) continue;
        const uint64_t budget = c < budgets.size() ? budgets[c] : 0;
        int br = peer_block_rows(budget, g_);
        while (br > 0) {
            const core::OnDevice od(cd.device);
            PeerScratch sc;
            const cudaError_t ce = scratch_alloc_raw(sc, g_, br);
            if (ce == cudaErrorMemoryAllocation) {
                (void) cudaGetLastError();
                br = lower_ladder(br);
                continue;
            }
            if (ce != cudaSuccess) {
                (void) cudaGetLastError();
                hard_err = "card " + std::to_string(cd.device) + " scratch: " + cudaGetErrorString(ce);
                break;
            }
            cudaError_t ue = cudaSuccess;
            if (!up_host_.empty()) {
                ue = cudaMemcpyAsync(sc.up_tab, up_host_.data(), up_host_.size() * sizeof(unsigned long long),
                                     cudaMemcpyHostToDevice, cd.stream);
                if (ue == cudaSuccess)
                    ue = cudaMemcpyAsync(sc.dn_tab, dn_host_.data(), dn_host_.size() * sizeof(unsigned long long),
                                         cudaMemcpyHostToDevice, cd.stream);
                if (ue == cudaSuccess) ue = cudaStreamSynchronize(cd.stream);
            }
            if (ue != cudaSuccess) {
                (void) cudaGetLastError();
                peer_scratch_free(sc);
                hard_err = "cannot upload the layer tables: " + std::string(cudaGetErrorString(ue));
                break;
            }
            cd.scratch = sc;
            cd.block_rows = br;
            cd.out_read_recorded = false;
            break;
        }
        if (br == 0 && hard_err.empty()) {
            basalt::log::warn("basalt mistral5",
                              "prompt peer: card %zu (device %d) disabled: no room for a 64-row block (%d layers staged)",
                              c, cd.device, card_layer_count_[c]);
        }
    }
    if (!hard_err.empty()) {
        free_all();
        fail(hard_err);
        err = "mistral5 prompt peer: " + hard_err;
        return false;
    }
    if (!cards_.empty()) {
        int all_peer = 0;
        for (size_t c = 0; c < cards_.size(); ++c)
            if (cards_[c]->block_rows > 0) all_peer += card_layer_count_[c];
        std::string line = std::to_string(all_peer) + " of " + std::to_string(n_layers_) + " MoE layers all-peer";
        for (size_t c = 0; c < cards_.size(); ++c) {
            const int n = card_layer_count_[c];
            const std::string state = n <= 0 ? "no all-peer layers"
                                             : cards_[c]->block_rows > 0
                                                   ? "block " + std::to_string(cards_[c]->block_rows) + " rows"
                                                   : "disabled";
            line += "; card " + std::to_string(c) + " (device " + std::to_string(cards_[c]->device) + "): " +
                    std::to_string(n) + " layers, " + state;
        }
        line += "; " + std::to_string(n_layers_ - all_peer) + " layers staged";
        basalt::log::info("basalt mistral5", "prompt peer: %s", line.c_str());
    }
    return true;
}

void PromptPeer::free_scratch(Card& c) {
    if (c.scratch.block) {
        cudaFree(c.scratch.block);
        c.scratch = PeerScratch{};
    }
    c.block_rows = 0;
    c.out_read_recorded = false;
}

void PromptPeer::free_all() {
    cudaError_t first = cudaSuccess;
    std::vector<bool> drain_failed(cards_.size(), false);
    for (size_t c = 0; c < cards_.size(); ++c) {
        auto& up = cards_[c];
        if (!up || !up->stream) continue;
        const core::OnDevice od(up->device);
        const cudaError_t e = cudaStreamSynchronize(up->stream);
        if (e != cudaSuccess) {
            drain_failed[c] = true;
            if (first == cudaSuccess) first = e;
        }
    }
    if (first != cudaSuccess) {
        (void) cudaGetLastError();
        fail(std::string("stream drain: ") + cudaGetErrorString(first));
    }
    for (size_t c = 0; c < cards_.size(); ++c) {
        auto& up = cards_[c];
        if (!up) continue;
        // A card whose drain errored may still have work reading its scratch: leave the block mapped (the sticky error
        // above fails the read loudly) rather than freeing memory the GPU may still touch.
        if (drain_failed[c]) continue;
        const core::OnDevice od(up->device);
        free_scratch(*up);
    }
    inflight_card_ = -1;
    inflight_layer_ = -1;
    inflight_rows_ = 0;
}

void PromptPeer::end(cudaStream_t main) {
    (void) main;
    free_all();
}

void PromptPeer::shutdown() {
    free_all();
    for (auto& up : cards_) {
        if (!up) continue;
        Card& c = *up;
        const core::OnDevice od(c.device);
        if (c.out_ev) cudaEventDestroy(c.out_ev);
        c.out_ev = nullptr;
        if (c.stream) {
            cudaStreamDestroy(c.stream);
            c.stream = nullptr;
        }
        {
            const core::OnDevice odm(main_dev_);
            for (cudaEvent_t* e : {&c.in_ev, &c.out_read_ev})
                if (*e) {
                    cudaEventDestroy(*e);
                    *e = nullptr;
                }
            if (c.pin) cudaFreeHost(c.pin);
            c.pin = nullptr;
        }
    }
    cards_.clear();
    layer_card_.clear();
    card_layer_count_.clear();
    up_host_.clear();
    dn_host_.clear();
    tier_ = nullptr;
    inflight_card_ = inflight_layer_ = -1;
    inflight_rows_ = 0;
}

void PromptPeer::launch(int layer, const float* lat, const int32_t* ids, const float* rw, const float* lat_norm, int rows,
                        cudaStream_t main) {
    std::string err;
    if (failed(err)) throw std::runtime_error(err);
    if (inflight_card_ >= 0) {   // an interrupted layer's kernels may still read the bounce
        Card& prev = *cards_[(size_t) inflight_card_];
        const core::OnDevice od(prev.device);
        const cudaError_t e = cudaStreamSynchronize(prev.stream);
        inflight_card_ = inflight_layer_ = -1;
        inflight_rows_ = 0;
        if (e != cudaSuccess) {
            (void) cudaGetLastError();
            throw_error(std::string("previous layer drain: ") + cudaGetErrorString(e));
        }
    }
    const int c = layer_card(layer);
    if (c < 0) throw_error("layer " + std::to_string(layer) + " is not on a peer card");
    Card& cd = *cards_[(size_t) c];
    if (rows < 1 || rows > max_chunk_rows_) throw_error("rows out of range");
    if (!cd.scratch.block || cd.block_rows <= 0) throw_error("the card is not open");
    const size_t lat_bytes = (size_t) rows * (size_t) lt_ * 4;
    const size_t pair_bytes = (size_t) rows * (size_t) k_ * 4;
    const size_t norm_bytes = (size_t) lt_ * 4;
    {
        const core::OnDevice od(main_dev_);
        cudaError_t e = cudaMemcpyAsync(cd.pin_lat, lat, lat_bytes, cudaMemcpyDeviceToHost, main);
        if (e == cudaSuccess) e = cudaMemcpyAsync(cd.pin_ids, ids, pair_bytes, cudaMemcpyDeviceToHost, main);
        if (e == cudaSuccess) e = cudaMemcpyAsync(cd.pin_rw, rw, pair_bytes, cudaMemcpyDeviceToHost, main);
        if (e == cudaSuccess) e = cudaMemcpyAsync(cd.pin_norm, lat_norm, norm_bytes, cudaMemcpyDeviceToHost, main);
        if (e == cudaSuccess) e = cudaEventRecord(cd.in_ev, main);
        if (e != cudaSuccess) {
            (void) cudaGetLastError();
            throw_error(std::string("the layer's inputs to the host failed: ") + cudaGetErrorString(e));
        }
    }
    {
        const core::OnDevice od(cd.device);
        const cudaStream_t s = cd.stream;
        cudaError_t e = cudaStreamWaitEvent(s, cd.in_ev, 0);
        if (e == cudaSuccess && cd.out_read_recorded) e = cudaStreamWaitEvent(s, cd.out_read_ev, 0);
        if (e == cudaSuccess) e = cudaMemcpyAsync(cd.scratch.lat_norm, cd.pin_norm, norm_bytes, cudaMemcpyHostToDevice, s);
        if (e != cudaSuccess) {
            (void) cudaGetLastError();
            throw_error(std::string("the peer stream's wait failed: ") + cudaGetErrorString(e));
        }
        const unsigned long long* up_tab = cd.scratch.up_tab + (size_t) layer * (size_t) n_expert_;
        const unsigned long long* dn_tab = cd.scratch.dn_tab + (size_t) layer * (size_t) n_expert_;
        for (int r0 = 0; r0 < rows && e == cudaSuccess; r0 += cd.block_rows) {
            const int n = std::min(cd.block_rows, rows - r0);
            const size_t bl = (size_t) n * (size_t) lt_ * 4;
            const size_t bp = (size_t) n * (size_t) k_ * 4;
            e = cudaMemcpyAsync(cd.scratch.lat_in, cd.pin_lat + (size_t) r0 * lt_, bl, cudaMemcpyHostToDevice, s);
            if (e == cudaSuccess) e = cudaMemcpyAsync(cd.scratch.ids, cd.pin_ids + (size_t) r0 * k_, bp, cudaMemcpyHostToDevice, s);
            if (e == cudaSuccess) e = cudaMemcpyAsync(cd.scratch.rw, cd.pin_rw + (size_t) r0 * k_, bp, cudaMemcpyHostToDevice, s);
            if (e == cudaSuccess) {
                peer_block_run(g_, cd.scratch, up_tab, dn_tab, cd.scratch.lat_in, cd.scratch.ids, cd.scratch.rw,
                               cd.scratch.lat_norm, n, cd.scratch.comb, s);
                e = cudaGetLastError();
            }
            if (e == cudaSuccess)
                e = cudaMemcpyAsync(cd.pin_comb + (size_t) r0 * lt_, cd.scratch.comb, bl, cudaMemcpyDeviceToHost, s);
        }
        if (e == cudaSuccess) e = cudaEventRecord(cd.out_ev, s);
        if (e != cudaSuccess) {
            (void) cudaGetLastError();
            throw_error(std::string("the peer layer failed: ") + cudaGetErrorString(e));
        }
    }
    inflight_card_ = c;
    inflight_layer_ = layer;
    inflight_rows_ = rows;
}

void PromptPeer::join(int layer, int rows, float* latn, cudaStream_t main) {
    std::string err;
    if (failed(err)) throw std::runtime_error(err);
    if (inflight_card_ < 0) throw_error("no peer layer is in flight");
    if (layer != inflight_layer_)
        throw_error("the joined layer " + std::to_string(layer) + " is not the one launched (" +
                    std::to_string(inflight_layer_) + ")");
    if (rows != inflight_rows_) throw_error("the joined layer's rows do not match");
    Card& cd = *cards_[(size_t) inflight_card_];
    const size_t bytes = (size_t) rows * (size_t) lt_ * 4;
    {
        const core::OnDevice od(main_dev_);
        cudaError_t e = cudaStreamWaitEvent(main, cd.out_ev, 0);
        if (e == cudaSuccess) e = cudaMemcpyAsync(latn, cd.pin_comb, bytes, cudaMemcpyHostToDevice, main);
        if (e == cudaSuccess) e = cudaEventRecord(cd.out_read_ev, main);
        if (e != cudaSuccess) {
            (void) cudaGetLastError();
            inflight_card_ = inflight_layer_ = -1;
            inflight_rows_ = 0;
            throw_error(std::string("the joined layer's copy back failed: ") + cudaGetErrorString(e));
        }
    }
    cd.out_read_recorded = true;
    inflight_card_ = inflight_layer_ = -1;
    inflight_rows_ = 0;
}

}  // namespace basalt::models::mistral5
