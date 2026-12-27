// src/models/mistral5/model.cpp - loads a Mistral 5 pack: the dense weights to their cards, the embedding to mapped host
// memory, the context sized from what they leave, then the routed experts to core::ExpertTier, which keeps on the card as
// many as the rest of it holds and the others in RAM.
#include "models/mistral5/model.hpp"

#include "models/mistral5/experts.hpp"
#include "models/mistral5/idle_kv_recycle.hpp"
#include "models/mistral5/pass_plan.hpp"
#include "models/mistral5/prompt.hpp"
#include "models/mistral5/session_internal.hpp"
#include "models/mistral5/split_plan.hpp"
#include "models/mistral5/split_run.hpp"

#include "basalt/core/alloc_granule.hpp"
#include "basalt/core/expert_tier.hpp"
#include "basalt/core/gpu_mem_info.hpp"
#include "basalt/core/loader.hpp"
#include "basalt/core/mapped_table.hpp"
#include "basalt/core/on_device.hpp"
#include "basalt/core/ram_load.hpp"
#include "basalt/core/start_refusal.hpp"
#include "basalt/core/tier_policy.hpp"
#include "basalt/core/vmm.hpp"
#include "basalt/kernels/elementwise.hpp"
#include "basalt/kernels/mx_screen.hpp"
#include "basalt/kernels/mx_vhead.hpp"
#include "basalt/kernels/iq_kernels.hpp"
#include "basalt/kernels/native_mmvq.hpp"
#include "basalt/prefill/mx8_dense.hpp"
#include "basalt/log.hpp"
#include "basalt/model/batch_rows.hpp"
#include "basalt/model/flag_defaults.hpp"
#include "basalt/models/context_room.hpp"
#include "basalt/models/vram_reserve.hpp"
#include "basalt/platform/file.hpp"
#include "basalt/program/flag_rules.hpp"
#include "basalt/spec/draft_vocab.hpp"

#include <cuda_runtime.h>

#include <algorithm>
#include <cstdio>
#include <iterator>

namespace basalt::models::mistral5 {

namespace {

// The tier's admission constants and kLayerSlotWeights live in pack.hpp so ExpertTier and TpExpertStore share them.
}  // namespace

int verify_window_rows(const model::LoadRequest& req, int drafts) {
    // A single slot drafting kMaxDrafts verifies kSoloRows rows on one card, on a tensor pair and beside a peer alike.
    if (req.sessions <= 1 && drafts == kMaxDrafts &&
        (req.gpus.mode == program::GpuMode::One || req.gpus.mode == program::GpuMode::Tensor ||
         req.gpus.mode == program::GpuMode::Peer))
        return kSoloRows;
    return kRows;
}

uint64_t expert_slot(const std::vector<ExpertLayer>& layers) {
    uint64_t slot = 0;
    for (const ExpertLayer& el : layers) slot = std::max(slot, (el.blob_bytes + 255) / 256 * 256);
    return slot;
}

core::ExpertTier::Reserve tier_reserve(const Sizing& sizing) {
    core::ExpertTier::Reserve res;
    res.copies = sizing.need - sizing.lendable;
    // Prompt buffers for at least an 8K-row chunk and staging for a layer's two-ahead copies of off-card experts.
    res.homes = sizing.need + sizing.prompt_room;
    res.per_off = sizing.prompt_room ? 2 * sizing.slot : 0;
    // Elastic ext_ copy slots live inside the idle prompt workspace during decode and are shrunk on demand by
    // PromptPath::begin(), so beside_homes reserves only the session/KV/scratch room (not the 8K prompt chunk). Beside a
    // second card a prompt closes all of them, and loads them again before its first token: the prompt room stays free there.
    const uint64_t room = sizing.fill_prompt_room ? res.copies : res.homes;
    res.beside_homes = room > kModuleRoom ? room - kModuleRoom : 0;
    res.modules = kModuleRoom;
    return res;
}

uint64_t vhead_bytes(const Geometry& g, const std::vector<ExpertLayer>& experts, const Sizing& sizing,
                     int expert_cache, uint64_t free, uint64_t reserve) {
    if (experts.empty() || !basalt::kernels::mx_vhead_supported(g.n_embd, g.n_vocab, 1)) return 0;
    const uint64_t slot = sizing.slot, layers = experts.size();
    const uint64_t bytes = basalt::kernels::mx_vproxy_bytes(g.n_embd, g.n_vocab) + basalt::kernels::mx_vhead_scratch_bytes();
    uint64_t room = sizing.need + (uint64_t) g.n_used * layers * slot;   // the fewest slots the tier opens with
    if (expert_cache > 0) {   // a given count, with what the tier keeps free beside homes (the larger of its reserves)
        const uint64_t n = std::min<uint64_t>((uint64_t) expert_cache / layers, (uint64_t) g.n_expert);
        const core::ExpertTier::Reserve res = tier_reserve(sizing);
        room = std::max(room, res.homes + ((uint64_t) g.n_expert - n) * res.per_off + n * layers * slot);
    }
    return free >= room + reserve + bytes ? bytes : 0;
}

Mistral5Model::Mistral5Model() = default;

Mistral5Model::~Mistral5Model() {
    if (tp2_) {   // the second card's work on its own thread, then the first card's, then the pair's sync objects
        tp_abort_all();
        if (stream_) {
            const core::OnDevice on(device_);
            cudaStreamSynchronize(stream_);
        }
        tp_prompt_.reset();

        if (tp_worker_ && tp_worker_->active()) {
            tp_worker_->run([this] {
                if (tp_r1_.stream) cudaStreamSynchronize(tp_r1_.stream);
                tp_r1_.batch.reset();
                for (cudaEvent_t e : {tp_r1_.fork_ev, tp_r1_.join_ev})
                    if (e) cudaEventDestroy(e);
                if (tp_r1_.side) cudaStreamDestroy(tp_r1_.side);
                if (tp_r1_.stream) cudaStreamDestroy(tp_r1_.stream);
            });
        }
        batch_.reset();
        for (cudaEvent_t e : {fork_ev_, join_ev_})
            if (e) cudaEventDestroy(e);
        if (side_) cudaStreamDestroy(side_);
        if (stream_) cudaStreamDestroy(stream_);
        tp_experts_.reset();
        for (basalt::kernels::TpSync* p : {tp_dec_, tp_lat_, tp_mtp_, tp_pf_}) basalt::kernels::tp_sync_free(p);
        for (const DevBuf& d : dev_) {
            if (tp_worker_ && tp_worker_->active() && d.device == dev1_) {
                tp_worker_->run([&d] { cudaFree(d.ptr); });
            } else {
                const core::OnDevice on(d.device);
                cudaFree(d.ptr);
            }
        }
        dev_.clear();
        if (tp_worker_ && tp_worker_->active()) tp_worker_->stop();
        if (dctx_row_host_) cudaFreeHost(dctx_row_host_);
        if (dctx_host_) cudaFreeHost(dctx_host_);
        if (embd_host_) cudaFreeHost(embd_host_);
        if (fd_ >= 0) platform::close_fd(fd_);
        return;
    }
    if (stream_) {
        const core::OnDevice on(card_device(0));
        cudaStreamSynchronize(stream_);
    }
    split_shared_.reset();
    for (int c = (int) prompts_.size() - 1; c >= 0; --c) {
        const core::OnDevice on(card_device(c));
        prompts_[(size_t) c].reset();
    }
    prompts_.clear();
    {
        const core::OnDevice on(card_device(0));
        batch_.reset();
        for (cudaEvent_t e : {fork_ev_, join_ev_})
            if (e) cudaEventDestroy(e);
        if (side_) cudaStreamDestroy(side_);
        if (stream_) cudaStreamDestroy(stream_);
    }
    for (int c = (int) std::max(experts_.size(), tiers_.size()) - 1; c >= 0; --c) {
        const core::OnDevice on(card_device(c));
        if (c < (int) experts_.size()) experts_[(size_t) c].reset();   // its thread first, then the tier it reads
        if (c < (int) tiers_.size()) tiers_[(size_t) c].reset();
        if (c < (int) tier_rows_.size() && tier_rows_[(size_t) c]) {
            cudaFreeHost(tier_rows_[(size_t) c]);
            tier_rows_[(size_t) c] = nullptr;
        }
    }
    if (dctx_host_) cudaFreeHost(dctx_host_);
    for (const DevBuf& d : dev_) {
        const core::OnDevice on(d.device);
        cudaFree(d.ptr);
    }
    if (embd_host_) cudaFreeHost(embd_host_);
    if (fd_ >= 0) platform::close_fd(fd_);
}

model::PeerHooks* Mistral5Model::peer() const { return tp2_ ? nullptr : (split() ? nullptr : tier(0)); }

std::string Mistral5Model::gpu_report(int card) const {
    if (card < 0) return {};
    if (split()) return split_report((size_t) card);
    auto* p = peer();
    return p ? p->peer_report((size_t) card) : std::string();
}

int Mistral5Model::card_of_block(size_t block) const {
    if (!split()) return 0;
    const int card = block_owner(cut_first_, (int) pack_.geo.blocks.size(), (int) block);
    return card < 0 ? 0 : card;
}

int Mistral5Model::block_begin(int card) const {
    if (!split()) return 0;
    return card_block_range(cut_first_, (int) pack_.geo.blocks.size(), card).begin;
}

int Mistral5Model::block_end(int card) const {
    if (!split()) return (int) pack_.geo.blocks.size();
    return card_block_range(cut_first_, (int) pack_.geo.blocks.size(), card).end;
}

int Mistral5Model::moe_local(int global_moe) const {
    if (!split()) return global_moe;
    return basalt::models::mistral5::moe_local(pack_.geo, cut_first_, global_moe);
}

int Mistral5Model::tier_expert_layer(int card, int local) const {
    if (!split()) return local;
    return basalt::models::mistral5::tier_moe_layer(pack_.geo, cut_first_, card, local, mtp_);
}

model::SplitSpec Mistral5Model::split_spec(const model::GpuCards& c) const {
    if (!req_) return {};
    const Geometry& g = pack_.geo;
    const int64_t want = req_->max_context > 0 ? req_->max_context : kDefaultContext;
    const bool with_mtp = g.mtp_layers > 0 && req_->spec >= 2;
    std::vector<uint64_t> free_per_card;
    free_per_card.reserve(c.cards.size());
    for (const model::GpuCards::Card& card : c.cards) {
        const bool same = c.diag_same || req_->gpus.diag_same;
        const int dev = same ? c.cards[0].device : card.device;
        const core::OnDevice on(dev);
        size_t free_b = 0, total_b = 0;
        const uint64_t r = basalt::core::gpu_mem_info(&free_b, &total_b) == cudaSuccess ? free_b : 0;
        free_per_card.push_back(r);
    }
    const SplitPlan plan = split_spec_required_of(pack_, g, *req_, kv_, want, slots_, batch_rows_, with_mtp, free_per_card, c.cards,
                                                c.diag_same, reserve_mib_, adapter_dense_bytes_);
    split_required_free_ = free_per_card;
    split_cards_ = c.cards;
    split_optional_ready_ = false;
    split_spec_ = plan.spec;
    split_optional_ = SplitOptionalPlan{};
    split_room_ = plan.room;
    return plan.spec;
}

bool Mistral5Model::split_place(const model::SplitCut& cut, const std::vector<int>& devices, std::string& err) {
    const Geometry& g = pack_.geo;
    const int blocks = (int) g.blocks.size();
    const int n = (int) devices.size();
    if (n < 2) {
        err = "gpu-mode split: fewer than two cards";
        return false;
    }
    if (blocks < n) {
        err = "gpu-mode split: " + std::to_string(blocks) + " layers over " + std::to_string(n) + " cards";
        return false;
    }
    if ((int) cut.first.size() != n) {
        err = "gpu-mode split: the cut does not match the cards";
        return false;
    }
    if (cut.first[0] != 0) {
        err = "gpu-mode split: the cut does not start at layer 0";
        return false;
    }
    for (int c = 0; c < n; ++c) {
        const int begin = cut.first[(size_t) c];
        const int end = c + 1 < n ? cut.first[(size_t) c + 1] : blocks;
        if (begin < 0 || begin > blocks || end > blocks || end <= begin) {
            err = "gpu-mode split: the cut leaves a card no layers";
            return false;
        }
    }
    cut_first_ = cut.first;
    devices_ = devices;
    split_same_ = true;
    for (int d : devices_) split_same_ = split_same_ && d == devices_[0];
    if (split_spec_.fixed.size() >= (size_t) n && !split_spec_.layer.empty()) {
        split_need_.assign((size_t) n, 0);
        for (int c = 0; c < n; ++c) {
            const BlockRange r = card_block_range(cut_first_, blocks, c);
            uint64_t need = split_spec_.fixed[(size_t) c];
            for (int b = r.begin; b < r.end && b < (int) split_spec_.layer.size(); ++b)
                need += split_spec_.layer[(size_t) b];
            split_need_[(size_t) c] = need;
        }
    } else {
        split_need_ = cut.need;
        split_need_.resize((size_t) n, 0);
    }
    if (split_same_) {   // every part runs on card 0, so their needs add against card 0's room, not one each
        uint64_t need = 0;
        for (int c = 0; c < n; ++c) need += split_need_[(size_t) c];
        const uint64_t room = split_room_.empty() ? 0 : split_room_[0];
        basalt::log::info("basalt mistral5", "layer split parts on one card: %.1f GiB need, %.1f GiB room",
                          (double) need / (double) kGiB, (double) room / (double) kGiB);
        if (!split_room_.empty() && need > room) {
            const std::string label =
                req_ && !req_->gpus.cards.empty() && !req_->gpus.cards[0].label.empty() ? req_->gpus.cards[0].label : "card 0";
            err = "gpu-mode split: the parts together need " + std::to_string(need >> 20) + " MiB on " + label + ", " +
                  std::to_string(room >> 20) + " MiB free; lower --max-context or --max-running or change --diag-gpu-cut";
            return false;
        }
    } else {
        for (int c = 0; c < n; ++c) {
            const uint64_t room = (size_t) c < split_room_.size() ? split_room_[(size_t) c] : 0;
            basalt::log::info("basalt mistral5", "layer split card %d: %.1f GiB need, %.1f GiB room", c,
                              (double) split_need_[(size_t) c] / (double) kGiB, (double) room / (double) kGiB);
            if ((size_t) c < split_room_.size() && split_need_[(size_t) c] > room) {
                const std::string label =
                    req_ && (size_t) c < req_->gpus.cards.size() && !req_->gpus.cards[(size_t) c].label.empty()
                        ? req_->gpus.cards[(size_t) c].label
                        : "card " + std::to_string(c);
                err = "gpu-mode split: " + label + " needs " + std::to_string(split_need_[(size_t) c] >> 20) + " MiB, " +
                      std::to_string(room >> 20) + " MiB free; lower --gpu-share, --max-context or --max-running";
                return false;
            }
        }
    }
    moe_lo_.assign((size_t) n, 0);
    tier_n_.assign((size_t) n, 0);
    gdp_lo_.assign((size_t) n, 0);
    gdp_n_.assign((size_t) n, 0);
    sdsa_lo_.assign((size_t) n, 0);
    sdsa_n_.assign((size_t) n, 0);
    for (int c = 0; c < n; ++c) {
        moe_lo_[(size_t) c] = moe_lo_of(g, cut_first_, c);
        tier_n_[(size_t) c] = basalt::models::mistral5::tier_block_layers(g, cut_first_, c);
        gdp_lo_[(size_t) c] = gdp_lo_of(g, cut_first_, c);
        gdp_n_[(size_t) c] = gdp_n_of(g, cut_first_, c);
        sdsa_lo_[(size_t) c] = sdsa_lo_of(g, cut_first_, c);
        sdsa_n_[(size_t) c] = sdsa_n_of(g, cut_first_, c);
    }
    split_mode_ = true;
    std::string line = "layer split:";
    for (int c = 0; c < n; ++c) {
        const BlockRange r = card_block_range(cut_first_, blocks, c);
        line += " layers " + std::to_string(r.begin) + ".." + std::to_string(r.end - 1) + " on CUDA" +
                std::to_string(devices_[(size_t) c]);
        if (c + 1 < n) line += ",";
    }
    basalt::log::info("basalt mistral5", "%s", line.c_str());
    return true;
}

std::string Mistral5Model::split_part(size_t card) const {
    if (card >= split_need_.size()) return {};
    return split_part_text(card, split_need_[card], drafts_ > 0, flags_.vision && pack_.geo.vision);
}

bool Mistral5Model::experts_off() const {
    if (tp2_) return tp_experts_ && tp_experts_->off_card();
    if (split()) {
        for (const auto& e : experts_)
            if (e && e->off_card()) return true;
        return false;
    }
    TierExperts* e = experts();
    return e && e->off_card();
}

std::string& draft_vocab_file() {
    static std::string path;
    return path;
}

std::string& tensor_link_mode() {
    static std::string mode;
    return mode;
}
void Mistral5Model::draft_ctx(const int32_t* prompt, int64_t n, int32_t pick, void* stream) {
    if (tp2_) {
        draft_ctx_tp2(prompt, n, pick);
        return;
    }
    if (!dctx_.on() || !head_screen_) return;
    const std::lock_guard<std::mutex> lock(dctx_mu_);
    if (prompt) dctx_.prompt(prompt, n);
    if (pick >= 0) dctx_.note(pick);
    const int64_t at = dbase_ + dctx_.rows();
    const std::vector<int32_t> ids = dctx_.take(prompt ? 1 : kDraftCtxMin, 1);
    if (ids.empty()) return;
    const int64_t k = (int64_t) ids.size(), rb = (int64_t) mx8_bytes(1, head_.K);
    const cudaStream_t s = (cudaStream_t) stream;
    // the rows first, then the map: a draft read in between scores a token's row as its old token, some token's own row
    // staged in page-locked memory at the rows' own offset, so the copy never holds the host back
    std::copy(ids.begin(), ids.end(), dctx_host_ + (at - dbase_));
    cudaMemcpyAsync(dctx_ids_ + (at - dbase_), dctx_host_ + (at - dbase_), (size_t) k * 4, cudaMemcpyHostToDevice, s);
    kernels::gather_rows(head_.w, rb, dctx_ids_ + (at - dbase_), k, const_cast<uint8_t*>(dhead_.w) + at * rb, s);
    basalt::kernels::mx_screen_pack_rows(dhead_.w, (int) head_.K, dhead_.rows, at, k, head_screen_, s);
    cudaMemcpyAsync(dmap_ + at, dctx_ids_ + (at - dbase_), (size_t) k * 4, cudaMemcpyDeviceToDevice, s);
}

void* Mistral5Model::device_buf(uint64_t bytes, int rank) {
    void* p = nullptr;
    if (rank == 0) {
        int dev = device_;
        cudaGetDevice(&dev);
        if (cudaMalloc(&p, bytes) != cudaSuccess) {
            cudaGetLastError();
            return nullptr;
        }
        dev_.push_back({p, dev});
        return p;
    }
    tp_worker_->run([&] {   // the second card's allocations on its own thread
        if (cudaMalloc(&p, bytes) != cudaSuccess) {
            cudaGetLastError();
            p = nullptr;
        }
    });
    if (p) dev_.push_back({p, dev1_});
    return p;
}

void* Mistral5Model::dense_buf(uint64_t bytes) {
    if (!dense_arena_) return device_buf(bytes);   // split: per-card allocations, no shared arena
    const uint64_t aligned = (bytes + 255) & ~uint64_t(255);
    if (aligned > dense_arena_bytes_ - dense_at_) return nullptr;
    void* p = dense_arena_ + dense_at_;
    dense_at_ += aligned;
    return p;
}

float* Mistral5Model::small(const std::string& name, uint64_t floats, core::LoadPlan& reads, int file, std::string& err) {
    const TensorRef* t = pack_.find(name);
    if (!t || t->type != kTypeF32 || t->bytes != floats * 4) {
        err = name + (t ? " is not F32 of " + std::to_string(floats) + " values" : " is missing");
        return nullptr;
    }
    void* p = dense_buf(t->bytes);
    if (!p) {
        err = "out of device memory loading " + name;
        return nullptr;
    }
    core::LoadItem it;
    it.file = file;
    it.off = t->offset;
    it.bytes = t->bytes;
    it.dev = p;
    int dev = device_;
    cudaGetDevice(&dev);
    it.device = dev;
    reads.add(it);
    return static_cast<float*>(p);
}

bool Mistral5Model::mx8(const std::string& name, int64_t rows, int64_t K, core::LoadPlan& reads, int file, Mx8& m,
                        std::string& err) {
    const TensorRef* t = pack_.find(name);
    if (!t || t->type != kTypeMxfp8 || K % 128 || rows % 16 || t->bytes != mx8_bytes(rows, K)) {
        err = name + (t ? " is not MXFP8 [" + std::to_string(rows) + "][" + std::to_string(K) + "]" : " is missing");
        return false;
    }
    void* p = dense_buf(t->bytes);
    if (!p) {
        err = "out of device memory loading " + name;
        return false;
    }
    core::LoadItem it;
    it.file = file;
    it.off = t->offset;
    it.bytes = t->bytes;
    it.dev = p;
    int dev = device_;
    cudaGetDevice(&dev);
    it.device = dev;
    reads.add(it);
    m = {static_cast<const uint8_t*>(p), rows, K};
    weight_bytes_ += t->bytes;
    return true;
}

bool Mistral5Model::bf16(const std::string& name, int64_t rows, int64_t K, core::LoadPlan& reads, int file, Bf16& m,
                         std::string& err) {
    const TensorRef* t = pack_.find(name);
    if (!t || t->type != kTypeBF16 || t->bytes != (uint64_t) rows * K * 2) {
        err = name + (t ? " is not BF16 [" + std::to_string(rows) + "][" + std::to_string(K) + "]" : " is missing");
        return false;
    }
    void* p = dense_buf(t->bytes);
    if (!p) {
        err = "out of device memory loading " + name;
        return false;
    }
    core::LoadItem it;
    it.file = file;
    it.off = t->offset;
    it.bytes = t->bytes;
    it.dev = p;
    int dev = device_;
    cudaGetDevice(&dev);
    it.device = dev;
    reads.add(it);
    m = {static_cast<const uint16_t*>(p), rows, K};
    weight_bytes_ += t->bytes;
    return true;
}

bool Mistral5Model::ports(const std::string& b, const char* port, core::LoadPlan& reads, int file, Ports& p, std::string& err) {
    const std::string n = b + port;
    return (p.read = small(n + "_read", kStreams, reads, file, err)) && (p.write = small(n + "_write", kStreams, reads, file, err)) &&
           (p.retain = small(n + "_retain", kStreams, reads, file, err));
}

bool Mistral5Model::sdsa(const std::string& b, core::LoadPlan& reads, int file, SdsaWeights& w, std::string& err) {
    const Geometry& g = pack_.geo;
    const int64_t E = g.n_embd, qd = (int64_t) g.n_head * g.head_dim;
    const int64_t kw_rows = ((int64_t) g.idx_dim + g.idx_heads + 15) / 16 * 16;
    return mx8(b + "attn_qkv", qd + 2 * g.head_dim, E, reads, file, w.qkv, err) && mx8(b + "attn_out", E, qd, reads, file, w.out, err) &&
           mx8(b + "idx_q", (int64_t) g.idx_heads * g.idx_dim, E, reads, file, w.idx_q, err) &&
           bf16(b + "idx_kw", kw_rows, E, reads, file, w.idx_kw, err) &&
           (w.q_norm = small(b + "idx_q_norm", (uint64_t) E, reads, file, err)) &&
           (w.q_norm_b = small(b + "idx_q_norm_b", (uint64_t) E, reads, file, err)) &&
           (w.k_norm = small(b + "idx_k_norm", (uint64_t) g.idx_dim, reads, file, err)) &&
           (w.k_norm_b = small(b + "idx_k_norm_b", (uint64_t) g.idx_dim, reads, file, err));
}

bool Mistral5Model::moe(const std::string& b, int layer, core::LoadPlan& reads, int file, MoeWeights& w, std::string& err) {
    const Geometry& g = pack_.geo;
    const int64_t E = g.n_embd, LT = g.n_latent;
    w.layer = layer;
    const TensorRef* up = pack_.find(b + "shexp_up");
    const int64_t sf = up && up->shape.size() == 2 ? (int64_t) up->shape[1] : 0;
    return (w.norm = small(b + "moe_norm", (uint64_t) E, reads, file, err)) &&
           (w.bias = small(b + "moe_router_bias", (uint64_t) g.n_expert, reads, file, err)) &&
           (w.lat_norm = small(b + "moe_lat_norm", (uint64_t) LT, reads, file, err)) &&
           bf16(b + "moe_router", g.n_expert, E, reads, file, w.router, err) &&
           bf16(b + "moe_lat_down", LT, E, reads, file, w.lat_down, err) && bf16(b + "moe_lat_up", E, LT, reads, file, w.lat_up, err) &&
           mx8(b + "shexp_up", sf, E, reads, file, w.sh_up, err) && mx8(b + "shexp_down", E, sf, reads, file, w.sh_down, err);
}

model::Result Mistral5Model::plan(const model::LoadRequest& req, core::LoadPlan& reads,
                                  std::vector<std::unique_ptr<model::ModelSession>>&) {
    if (req.paths.empty()) return {model::Status::Error, "mistral5: no model path"};
    std::string err;
    const std::string& path = req.paths.front();
    if (!open_pack(path, pack_, err)) return {model::Status::Error, "mistral5: " + err};
    if (!req.adapters.empty()) {   // read before any weight moves
        if (req.gpus.mode == program::GpuMode::Tensor) return {model::Status::Error, core::refuse_settings(kNoAdapters)};
        if (!bank_.read(adapter_places(pack_.geo), req.adapters, err)) return {model::Status::Error, core::refuse_settings("--adapter: " + err)};
        pack_.geo.adapter_rank = std::max(1, bank_.max_rank());
        adapter::Cost cost;
        if (!adapter::cost(adapter_places(pack_.geo), req.adapters, cost, err))
            return {model::Status::Error, core::refuse_settings("--adapter: " + err)};
        adapter_dense_bytes_ = cost.dense;
    } else {
        adapter_dense_bytes_ = 0;
    }
    flags_ = req;
    cudaGetDevice(&device_);
    kv_ = req.kv == "int8" ? KvFmt::Int8 : KvFmt::Fp8;
    const bool split_req = req.gpus.mode == program::GpuMode::Split;
    const bool tensor_req = req.gpus.cards.size() > 1 && req.gpus.mode == program::GpuMode::Tensor;
    if (split_req && req.kv_host_vmm)
        return {model::Status::Error, "mistral5: --kv-resident host is not supported with --gpu-mode split"};
    kv_host_vmm_ = req.kv_host_vmm && !split_req && !tensor_req && core::vmm::host_granularity() > 0;
    if (req.kv_host_vmm && !kv_host_vmm_ && !tensor_req)
        basalt::log::warn("basalt mistral5", "--kv-resident host requested, but host NUMA VMM is unavailable; using VRAM KV cells");
    const Geometry& g = pack_.geo;
    local_geo_ = g;
    auto fail = [&](const std::string& e) { return model::Result{model::Status::Error, "mistral5: " + e}; };
    const size_t n_cards = req.gpus.cards.size();
    const bool tensor = n_cards > 1 && req.gpus.mode == program::GpuMode::Tensor;
    if (req.gpus.mode == program::GpuMode::One && n_cards > 1)
        return fail("gpu-mode one card takes exactly one card");
    if (n_cards > 1 && req.gpus.mode != program::GpuMode::Peer &&
        req.gpus.mode != program::GpuMode::Split && !tensor)
        return fail("a second card runs in --gpu-mode peer, split or tensor");
    if ((req.gpus.mode == program::GpuMode::Peer || req.gpus.mode == program::GpuMode::Split) &&
        (n_cards < 2 || n_cards > (size_t) (kMaxSecondCards + 1)))
        return fail(std::string("gpu-mode ") + (req.gpus.mode == program::GpuMode::Peer ? "peer" : "split") +
                    " takes two to six cards");
    // the MTP block's experts are the pack's last layer: without the MTP block nothing reads them, so the tier leaves them out
    // (idea from #3131 by Amekn)
    if (g.mtp_layers == 0 || req.spec < 2) pack_.experts.resize((size_t) g.n_moe);
    desc_.arch = "mistral5";
    desc_.n_layers = (int64_t) g.blocks.size();
    desc_.n_embd = g.n_embd;
    desc_.n_vocab = g.n_vocab;
    desc_.n_expert = g.n_expert;
    desc_.n_expert_used = g.n_used;
    desc_.n_ff_exp = g.n_ff_exp;
    desc_.n_expert_shared = 1;
    desc_.context_length = g.context_length;
    for (const ExpertLayer& e : pack_.experts) {
        desc_.expert_gate_up_type.push_back(e.gu_type);
        desc_.expert_down_type.push_back(e.d_type);
    }
    fd_ = platform::duplicate_fd(pack_.file.file()->fd());
    if (fd_ < 0) return fail("cannot duplicate the descriptor for " + path);
    const int file = reads.file_fd(fd_);
    if (req.gpus.diag_same) {
        if (req.gpus.mode != program::GpuMode::Split)
            return fail("--diag-gpu-same needs --gpu-mode split with two cards and --diag-gpu-cut L, the layer the second part starts at");
        if (req.gpus.cards.size() != 2 || req.gpus.diag_cut <= 0)
            return fail("--diag-gpu-same needs two cards and --diag-gpu-cut L, the layer the second part starts at");
    }

    if (tensor) return plan_tp2(req, reads, file);
    const int64_t E = g.n_embd, V = g.n_vocab;

    // the context and the card layout are settled before any weights are placed: an invalid context is refused before the
    // load reads a byte, and the split's cut tells every tensor its card
    const int64_t want = req.max_context > 0 ? req.max_context : kDefaultContext;
    if (want < 1024 || (g.context_length > 0 && want > g.context_length))
        return fail("--max-context " + std::to_string(want) + " is outside 1,024 .. " + std::to_string(g.context_length));
    const program::VramReserve reserve =
        program::resolve_vram_reserve(req.vram_reserve_given, req.vram_reserve_mib, models::kMistral5Reserve.mib, 0);
    reserve_mib_ = reserve.mib;
    slots_ = std::max(1, req.sessions);
    const bool with_mtp = g.mtp_layers > 0 && req.spec >= 2;
    drafts_ = with_mtp ? std::min({req.spec - 1, g.mtp_depth, kMaxDrafts}) : 0;
    batch_rows_ = slots_ > 1 ? std::max(kRows, model::batch_window_rows(slots_, drafts_ + 1, kBatchCap)) : 0;
    if (req.gpus.mode == program::GpuMode::Split && req.gpus.cards.size() >= 2) {
        if (req.expert_cache > 0)
            return fail("gpu-mode split does not run --expert-cache (each card's tier would cap its copies)");
        req_ = &req;
        const bool opened = split_open(req.gpus, err);
        req_ = nullptr;
        if (!opened) return fail(err);
    }
    kv_pools_.clear();
    kv_pools_.reserve((size_t) cards());
    for (int c = 0; c < cards(); ++c) kv_pools_.push_back(std::make_unique<core::SharedKvPool>());
    // the token embedding: BF16 rows in mapped host memory, gathered by the card (in VRAM when host pinning fails)
    {
        const core::OnDevice on(device_);
        const TensorRef* t = pack_.find("token_embd");
        if (!t || t->type != kTypeBF16 || t->bytes != (uint64_t) V * E * 2) return fail("token_embd is not BF16 [n_vocab][n_embd]");
        core::LoadItem it;
        it.file = file;
        it.off = t->offset;
        it.bytes = t->bytes;
        it.device = device_;
        core::MappedTable embd;
        if (!core::alloc_mapped_or_vram(t->bytes, it, "basalt mistral5", "the token embedding",
                                        [&](uint64_t b) { return device_buf(b); }, embd, err))
            return fail(err);
        embd_host_ = static_cast<uint16_t*>(embd.host);
        embd_dev_ = static_cast<uint16_t*>(embd.dev);
        reads.add(it);
    }
    // Pack all dense weights into one 256-byte-aligned arena to avoid per-tensor 2 MiB CUDA allocation rounding.
    // Split loads keep per-card device_buf allocations instead (dense_buf falls back when no arena is set).
    if (!split()) {
        const core::OnDevice on(device_);
        const bool want_mtp = g.mtp_layers > 0 && req.spec >= 2;
        std::string missing;
        dense_arena_bytes_ = dense_weight_bytes(pack_, want_mtp, missing);
        if (!missing.empty()) return fail(missing + " is missing");
        dense_arena_ = static_cast<uint8_t*>(device_buf(dense_arena_bytes_));
        if (!dense_arena_) return fail("out of device memory for dense weights");
        dense_at_ = 0;
    }
    {
        const core::OnDevice on(device_);
        if (!mx8("output", V, E, reads, file, head_, err) || !(output_norm_ = small("output_norm", (uint64_t) E, reads, file, err)) ||
            !(readout_ = small("readout", kStreams, reads, file, err)))
            return fail(err);
    }

    const GdpShape& gs = g.gdp;
    int n_gdp = 0, n_sdsa = 0;
    blocks_.assign(g.blocks.size(), BlockWeights{});
    for (size_t i = 0; i < g.blocks.size(); ++i) {
        const core::OnDevice on(card_device(card_of_block(i)));
        BlockWeights& w = blocks_[i];
        w.b = g.blocks[i];
        const std::string b = "blk." + std::to_string(w.b.layer) + ".";
        auto S = [&](const std::string& n, uint64_t f) { return small(b + n, f, reads, file, err); };
        if (w.b.kind == Kind::Mlp) {
            if (!(w.ffn_norm = S("ffn_norm", (uint64_t) E)) || !ports(b, "ffn", reads, file, w.ffn, err) ||
                !mx8(b + "ffn_up", g.n_ff, E, reads, file, w.up, err) || !mx8(b + "ffn_down", E, g.n_ff, reads, file, w.down, err))
                return fail(err);
            continue;
        }
        if (!(w.attn_norm = S("attn_norm", (uint64_t) E)) || !ports(b, "attn", reads, file, w.attn, err)) return fail(err);
        if (w.b.kind == Kind::Gdp) {
            w.state = n_gdp++;
            GdpWeights& d = w.gdp;
            const int64_t in_rows = gs.conv_cols() + gs.out_cols();
            if (!mx8(b + "gdp_in", in_rows, E, reads, file, d.in, err) || !mx8(b + "gdp_out", E, gs.out_cols(), reads, file, d.out, err) ||
                !bf16(b + "gdp_ab", (int64_t) gs.heads * (1 + gs.n), E, reads, file, d.ab, err) ||
                !(d.conv = S("gdp_conv", (uint64_t) gs.conv_cols() * gs.conv)) || !(d.a_log = S("gdp_a_log", (uint64_t) gs.heads)) ||
                !(d.dt_bias = S("gdp_dt_bias", (uint64_t) gs.heads)) || !(d.norm = S("gdp_norm", (uint64_t) gs.out_cols())))
                return fail(err);
        } else {
            w.state = n_sdsa++;
            if (!sdsa(b, reads, file, w.sdsa, err)) return fail(err);
        }
        if (w.b.moe >= 0) {
            if (!(w.ffn_norm = S("ffn_norm", (uint64_t) E)) || !ports(b, "ffn", reads, file, w.ffn, err) ||
                !(w.moe.read = S("moe_read", kStreams)) || !moe(b, moe_local(w.b.moe), reads, file, w.moe, err))
                return fail(err);
        }
    }
    // the MTP block: drafts with --spec 2 or more
    if (with_mtp) {
        const core::OnDevice on(device_);
        MtpWeights& m = mtp_w_;
        const std::string b = "mtp.";
        auto S = [&](const std::string& n, uint64_t f) { return small(b + n, f, reads, file, err); };
        if (!(m.enorm = S("enorm", (uint64_t) E)) || !(m.hnorm = S("hnorm", (uint64_t) E)) || !(m.norm = S("norm", (uint64_t) E)) ||
            !(m.attn_norm = S("attn_norm", (uint64_t) E)) || !(m.ffn_norm = S("ffn_norm", (uint64_t) E)) ||
            !mx8(b + "eh_proj", E, 2 * E, reads, file, m.eh, err) || !sdsa(b, reads, file, m.sdsa, err) ||
            !moe(b, split() ? mtp_tier_layer(g, cut_first_) : g.n_moe, reads, file, m.moe, err))
            return fail(err);
        mtp_ = true;
        if (!draft_vocab(err)) return fail(err);
        // the drafts pick from the draft head through a 2-bit copy of its rows: the rows near the copy's best scored exactly
        const int64_t dv = dmap_ ? dhead_.rows : V;
        if (!basalt::kernels::mx_screen_supported((int) E) ||
            !(head_screen_ = (uint8_t*) device_buf(basalt::kernels::mx_screen_bytes((int) E, dv))))
            return fail("the draft head's 2-bit copy: " + std::to_string(basalt::kernels::mx_screen_bytes((int) E, dv) >> 20) + " MiB");
        basalt::log::info("basalt mistral5", "draft head: a 2-bit copy of its %lld rows, %.0f MiB", (long long) dv,
                          (double) basalt::kernels::mx_screen_bytes((int) E, dv) / (1 << 20));
    }
    for (const ExpertLayer& el : pack_.experts)
        if (el.blob_bytes != (uint64_t) g.n_ff_exp * (g.n_latent / 32) * 17 + (uint64_t) g.n_latent * (g.n_ff_exp / 32) * 17)
            return fail("experts.layout: a blob is not an MXFP4 [up | down] expert of the geometry");

    // [vision] the encoder's weights in page-locked RAM; an encode borrows its buffers from the expert tier's slots
    if (req.vision) {
        const core::OnDevice on(device_);
        if (!g.vision) return fail("--vision: the pack has no image encoder");
        if (!vis_.stage(pack_, fd_, err, platform::ram_reserve())) return fail("vision: " + err);
        basalt::log::info("basalt mistral5", "image encoder: %.2f GiB staged in page-locked RAM, a picture takes %.2f GiB of the card "
                          "while it is read", (double) vis_.weights_bytes() / (double) kGiB, (double) ImageEncoder::region_bytes(g) / (double) kGiB);
    }
    if (adapters() != nullptr) {
        const int ncards = split() ? cards() : 1;
        for (int c = 0; c < ncards; ++c) {
            const core::OnDevice on(card_device(c));
            const int64_t first = split() ? block_begin(c) : 0;
            const int64_t last = split() ? block_end(c) : (int64_t) g.blocks.size();
            if (!bank_.upload(err) || !bank_.upload_experts(first, last, err) ||
                !bank_.holds(first, last, true, err))
                return fail(err);
        }
    }
    // the context: what the weights leave, less the card's spare
    size_t free_b = 0, total_b = 0;
    basalt::core::gpu_mem_info(&free_b, &total_b);
    program::log_vram_reserve("basalt mistral5", reserve);
    // the reserve is the tier's floor: free beside the tier and the session's bytes for good
    if (req.kv_floor != 0) return fail("--kv-pool N|full: the pool holds one conversation of the context and the slots' state; no floor");
    // the KV pool: one conversation of the whole context's cells and every slot's own state (a few allocation granules
    // each beside). The start's placement leaves room for one slot's (continuous.md): the others' map as they run, out of
    // the expert tier's slots when the card is short (Session::ensure), unless the tier is frozen and cannot give any up:
    // then every slot's state is left free at the start.
    if (!split()) {
        const Sizing sz = size_start(g, kv_, mtp_, drafts_, want, req, pack_.experts, free_b);
        slots_ = sz.slots;
        batch_rows_ = sz.batch_rows;
        verify_rows_ = sz.verify_rows;
        kv_pool(0).pool.set_budget(sz.pool);
        const uint64_t need = sz.need, cells = sz.cells;
        reserve_mib_ = reserve.mib;
        basalt::log::info("basalt mistral5", "%d slot%s: KV pool %.0f MiB (cells %.0f%s, a slot's state %.0f), shared scratch %.0f MiB",
                          slots_, slots_ > 1 ? "s" : "", (double) kv_pool(0).pool.budget() / 1048576.0, (double) cells / 1048576.0,
                          kv_host_vmm_ ? " host-VMM" : "", (double) slot_bytes(g, mtp_, verify_rows_) / 1048576.0,
                          (double) batch_bytes(g, batch_rows_, verify_rows_, want) / 1048576.0);
        const uint64_t reserved = (uint64_t) reserve.mib * kMiB;
        if (need + reserved > free_b)
            return {model::Status::Error, core::refuse_settings(models::context_room_refusal(want, need + reserved, reserved, free_b))};
        ctx_ = want;
        // the verify head's 2-bit copy (mx_vhead), before the tier takes the card
        if (vhead_bytes(g, pack_.experts, sz, req.expert_cache, free_b, (uint64_t) reserve.mib * kMiB) > 0) {
            if (vproxy_.empty()) vproxy_.assign(1, nullptr);
            const size_t pb = basalt::kernels::mx_vproxy_bytes((int) E, V);
            vproxy_[0] = static_cast<uint8_t*>(device_buf(pb));
            vhead_scr_ = vproxy_[0] ? device_buf(basalt::kernels::mx_vhead_scratch_bytes()) : nullptr;
            if (!vhead_scr_) return fail("the verify head's 2-bit copy: " + std::to_string(pb >> 20) + " MiB");
            basalt::log::info("basalt mistral5", "verify head: a 2-bit copy of its %lld rows, %.0f MiB", (long long) V,
                              (double) pb / (double) kMiB);
        }
        if (!open_tier(req, sz, reads, err)) return fail(err);
        uint64_t on_card = 0;
        for (const core::ExpertTier::CardSlots& c : tier()->slots_by_card()) on_card += c.bytes;
        const int layers = (int) pack_.experts.size();
        basalt::log::info("basalt mistral5", "weights: %.2f GiB on the card, experts (MXFP4) %.2f GiB on the cards (%lld of %d a layer), "
                          "%.2f GiB in RAM, embedding %.2f GiB in %s; context %lld, %s KV%s%s",
                          (double) weight_bytes_ / (double) kGiB, (double) on_card / (double) kGiB,
                          (long long) (tier()->gpu_slots() / layers), g.n_expert, (double) tier()->ram_bytes() / (double) kGiB,
                          (double) V * E * 2 / (double) kGiB, embd_host_ ? "RAM" : "VRAM", (long long) ctx_,
                          kv_ == KvFmt::Fp8 ? "fp8" : "int8", kv_host_vmm_ ? " (host-VMM)" : "", mtp_ ? (", MTP drafts " + std::to_string(drafts_)).c_str() : "");
    } else {
        const int nc = cards();
        std::vector<uint64_t> card_need((size_t) nc, 0);
        // With split_same_ every part runs on card 0: one free reading, the parts' needs summed against it
        const bool same = split_same();
        uint64_t need_sum = 0, free_one = 0;
        for (int c = 0; c < nc; ++c) {
            const core::OnDevice on(card_device(c));
            const bool card0 = c == 0;
            const uint64_t cells_c = cell_bytes_for_card(g, kv_, mtp_ && card0, block_begin(c), block_end(c)) *
                                         (uint64_t) want + (uint64_t) slots_ * (4ull << 20);
            const uint64_t slot_c = slot_bytes_for_card(g, mtp_, card0, (size_t) c < gdp_n_.size() ? gdp_n_[(size_t) c] : 0, verify_rows_);
            kv_pools_[(size_t) c]->pool.set_budget(cells_c + (uint64_t) slots_ * slot_c);
            const int caches_c = batch_rows_ > 0 ? sdsa_n(c) + ((card0 && mtp_) ? 1 : 0) : 0;
            const uint64_t scratch_c = ((!same || c == 0) ? card_window_bytes(g, c, window_rows(), want) : 0) +
                                       (batch_rows_ > 0 ? (same && c > 0 ? batch_card_table_bytes(g, caches_c)
                                                                          : batch_card_bytes(g, batch_rows_, want, caches_c))
                                                        : 0) +
                                       (card0 ? batch_main_bytes(g, batch_rows_, want, mtp_) : 0);
            card_need[(size_t) c] = cells_c + core::policy::slot_state_room(slot_c, slots_, req.diag_tier_frozen) +
                                    scratch_c + kModuleRoom;
            basalt::log::info("basalt mistral5", "card %d, %d slot%s: KV pool %.0f MiB (cells %.0f, a slot's state %.0f)", c, slots_,
                              slots_ > 1 ? "s" : "", (double) kv_pools_[(size_t) c]->pool.budget() / 1048576.0,
                              (double) cells_c / 1048576.0, (double) slot_c / 1048576.0);
            size_t free_c = 0, total_c = 0;
            if (basalt::core::gpu_mem_info(&free_c, &total_c) != cudaSuccess)
                return fail("cannot query the free device memory");
            if (same) {
                need_sum += card_need[(size_t) c];
                if (c == 0) free_one = free_c;
            } else {
                const uint64_t keep = card0 ? (uint64_t) reserve.mib * kMiB : 0;
                if (card_need[(size_t) c] + keep > free_c)
                    return {model::Status::Error,
                            core::refuse_settings("--max-context " + std::to_string(want) + " needs " +
                                                  std::to_string(card_need[(size_t) c] >> 20) + " MiB on card " +
                                                  std::to_string(c) + ", " + std::to_string(free_c >> 20) +
                                                  " MiB available; lower --gpu-share, --max-context or --max-running, or use --kv int8")};
            }
        }
        if (same) {
            const uint64_t reserve_bytes = (uint64_t) reserve.mib * kMiB;
            const uint64_t room = need_sum + reserve_bytes;
            basalt::log::info("basalt mistral5", "split parts together on card 0: %.0f MiB needed, %.0f MiB reserve, %.0f MiB free",
                              (double) need_sum / 1048576.0, (double) reserve_bytes / 1048576.0, (double) free_one / 1048576.0);
            if (room > free_one)
                return {model::Status::Error,
                        core::refuse_settings("--max-context " + std::to_string(want) + " needs " +
                                              std::to_string(room >> 20) + " MiB (parts together plus reserve), " +
                                              std::to_string(free_one >> 20) +
                                              " MiB available; lower --max-context or --max-running or change --diag-gpu-cut")};
        }
        ctx_ = want;
        if (!open_tier(req, card_need, reads, err)) return fail(err);
        for (int c = 0; c < nc; ++c) {
            const core::ExpertTier* t = tier(c);
            if (!t) continue;
            uint64_t on_card = 0;
            for (const core::ExpertTier::CardSlots& cs : t->slots_by_card()) on_card += cs.bytes;
            const int layers = std::max(tier_layers(c), 1);
            basalt::log::info("basalt mistral5", "card %d: experts (MXFP4) %.2f GiB on the card (%lld of %d a layer), %.2f GiB in RAM",
                              c, (double) on_card / (double) kGiB, (long long) (t->gpu_slots() / layers), g.n_expert,
                              (double) t->ram_bytes() / (double) kGiB);
        }
    }
    return {};
}

uint64_t Mistral5Model::prompt_room() const { return tp2_ ? 0 : prompt_room(0); }

uint64_t Mistral5Model::prompt_room(int card) const {
    const uint64_t held = card >= 0 && card < (int) prompts_.size() && prompts_[(size_t) card]
                              ? prompts_[(size_t) card]->held_bytes()
                              : 0;
    const uint64_t reserve = prompt_reserve_bytes(card);
    return reserve > held ? reserve - held : 0;
}

void Mistral5Model::register_session(Session* s) {
    const std::lock_guard<std::mutex> lk(sessions_mu_);
    sessions_.push_back(s);
}

void Mistral5Model::unregister_session(Session* s) {
    const std::lock_guard<std::mutex> lk(sessions_mu_);
    s->clear_idle_kept();
    sessions_.erase(std::remove(sessions_.begin(), sessions_.end(), s), sessions_.end());
}

bool Mistral5Model::claim_idle_kv(Session* s) {
    if (split()) return false;
    const std::lock_guard<std::mutex> lk(sessions_mu_);
    if (!s->idle_kept()) return false;
    s->clear_idle_kept();
    return true;
}

uint64_t Mistral5Model::idle_kept_bytes(const Session* except, const Session* except2) const {
    if (split()) return 0;
    const std::lock_guard<std::mutex> lk(sessions_mu_);
    uint64_t total = 0;
    for (const Session* s : sessions_) {
        if (s == except || s == except2) continue;
        total += s->idle_kept_pool_bytes();
    }
    return total;
}

bool Mistral5Model::reclaim_idle_kv(Session* except, uint64_t need_pool, uint64_t need_vram, uint64_t keep_free,
                                    bool count_reservoir) {
    if (split()) return false;
    const std::lock_guard<std::mutex> lk(sessions_mu_);
    bool freed_any = false;
    const auto satisfied = [&] {
        if (need_pool == UINT64_MAX) return false;
        if (need_pool > 0) {
            const std::lock_guard<std::mutex> plk(kv_pool(0).mu);
            if (kv_pool(0).pool.free() < need_pool) return false;
        }
        if (need_vram > 0 || keep_free > 0) {
            size_t free_b = 0, total_b = 0;
            if (core::gpu_mem_info(&free_b, &total_b) != cudaSuccess) {
                (void) cudaGetLastError();
                return false;
            }
            if (!idle_kv_vram_satisfied(need_vram, keep_free, (uint64_t) free_b, kv_pool(0).reservoir.free_bytes(),
                                        count_reservoir))
                return false;
        }
        return true;
    };
    for (Session* s : sessions_) {
        if (s == except || !s->idle_kept()) continue;
        if (idle_kv_stop_for_reservoir_floor(count_reservoir, need_pool, need_vram, keep_free,
                                              kv_pool(0).reservoir.active(), kv_pool(0).reservoir.owned_pages(),
                                              kv_pool(0).reservoir.floor_pages()))
            break;
        if (satisfied()) break;
        if (s->release_idle_kv_locked() > 0) freed_any = true;
    }
    return freed_any;
}

}  // namespace basalt::models::mistral5
