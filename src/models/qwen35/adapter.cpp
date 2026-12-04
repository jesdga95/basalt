// src/models/qwen35/adapter.cpp - the Qwen3.5-family dense hybrid (Qwen3.8-27B): registers the architecture, reads its
// pack into the shared dense stack and hands out its sessions.
#include "basalt/core/gpu_mem_info.hpp"
#include "basalt/platform/system.hpp"
#include "basalt/core/expert_tier.hpp"
#include "basalt/ggml/ggml.h"
#include "models/qwen35/adapter.hpp"

#include "basalt/core/diag.hpp"
#include "basalt/kernels/moe_ffn.hpp"
#include "basalt/core/on_device.hpp"
#include "basalt/core/loader.hpp"
#include "basalt/core/prompt_stage.hpp"
#include "basalt/core/model_file.hpp"
#include "basalt/model/flags.hpp"
#include "basalt/model/peer_hooks.hpp"
#include "basalt/model/split_hooks.hpp"
#include "basalt/model/rope_flags.hpp"
#include "basalt/program/options.hpp"
#include "basalt/log.hpp"
#include "basalt/platform/file.hpp"
#include "basalt/program/qwen_forms.hpp"
#include "models/qwen35/meta.hpp"

#include <cuda_runtime.h>

#include <algorithm>
#include <cstdio>
#include <cstdlib>
#include <map>
#include <memory>
#include <optional>

namespace basalt::models::qwen35 {
namespace {

// The expert tier's admission of a miss that wants a card slot.  The same four numbers the other
// tiered models use (hy4flash, ernie55):
// CPU uses of a missed expert that earn it a slot on the card.  The other tiered models use 2, but the 122B's
// working set is far larger than its card, so a slot that is won after two uses is won by an expert that comes
// once: the copy in and the copy out cost more than the CPU's share of the work saves.  Sixteen uses picks the
// experts that recur, and the decode rate is the best of the sweep (37.1 tok/s against 32.8 at two uses and 35.9
// with no promotion at all).
constexpr int kAdmitUses = 16;
// copies a decode window may claim per row (a window's rows route to mostly different experts)
constexpr int kClaimsPerRow = 128;
// tokens after which the lookup counts that choose the main card's victims halve: the experts that
// recur over hundreds of tokens keep their slots through runs of experts that come once
constexpr int kVictimHalfLife = 256;
// how many more lookups an admitted miss needs over its victim before promoting
constexpr int kAdmitMargin = 2;

// the pack's DFlash 2 block drafter's shape (qwen35.dflash.* metadata)
bool block_meta(const GgufFile& gg, dense::BlockDrafter& d, int H, int n_layers, std::string& err) {
    const auto u = [&](const char* k) { const MetaValue* v = gg.get(std::string("qwen35.dflash.") + k); return v ? (int) v->u : 0; };
    const auto f = [&](const char* k) { const MetaValue* v = gg.get(std::string("qwen35.dflash.") + k); return v ? (float) v->num() : 0.0f; };
    d.block = u("block_size");
    d.mask_id = u("mask_token_id");
    d.conv_group = u("conv_group");
    d.rank = u("selector_rank");
    d.top_k = u("selector_top_k");
    d.window = u("sliding_window");
    d.n_head = u("attention.head_count");
    d.n_kv = u("attention.head_count_kv");
    d.head_dim = u("attention.key_length");
    d.theta = f("rope.freq_base");
    d.eps = f("attention.layer_norm_rms_epsilon");
    const int n_blocks = u("block_count");
    d.target_layers.clear();
    if (const MetaValue* t = gg.get("qwen35.dflash.target_layers"))
        for (const MetaValue& x : t->items) d.target_layers.push_back((int) x.u);
    bool targets_ok = !d.target_layers.empty();
    for (int tl : d.target_layers) targets_ok = targets_ok && tl >= 0 && tl < n_layers;
    const int ck = u("conv_kernel");
    const bool conv_ok = (ck == 0 && d.conv_group == 0) || (ck == 2 && d.conv_group > 0 && H % d.conv_group == 0);
    if (d.block < 2 || d.block > 16 || !targets_ok || !conv_ok || n_blocks <= 0 ||
        d.n_kv <= 0 || d.n_head <= 0 || d.n_head % d.n_kv != 0 || d.n_head / d.n_kv > 8 ||
        (d.head_dim != 128 && d.head_dim != 256) || d.top_k <= 0 || d.top_k > 64 || d.rank <= 0 ||
        d.window <= 0) {
        err = "qwen35: the pack's block drafter has a shape the engine does not run";
        return false;
    }
    d.layers.clear();
    for (int l = 0; l < n_blocks; ++l) d.layers.emplace_back();
    d.present = true;
    return true;
}


// The device bytes a weight takes: its payload in its card's weight block, 256-byte aligned (load_weights carves every
// tensor from one allocation per card, so the planner counts exactly what the load takes).
uint64_t weight_bytes(const TensorInfo& t) { return (tensor_payload_bytes(t) + 255) & ~(uint64_t) 255; }

// Whether the load places tensor `name` on a card: the layers [lo, hi), and with lo == 0 the head and the drafter in use.
bool on_card(const std::string& name, const dense::Options& o, int lo, int hi) {
    if (name.starts_with("blk.")) {
        const int il = std::atoi(name.c_str() + 4);
        return il >= lo && il < hi;
    }
    return lo == 0 && (name.starts_with("output") || (o.drafter == dense::Drafter::Block && name.starts_with("dflash.")) ||
                       (o.drafter == dense::Drafter::Mtp && name.starts_with("mtp.")));
}

// The dense stack's options for a run of these flags (the drafter the pack carries, when drafting).
dense::Options run_options(const GgufFile& gg, int64_t max_context, int sessions, int spec, bool draft, bool vision, const std::string& kv,
                           int64_t kv_resident, bool prefer_mtp = false, const std::string& diag_dump = std::string(),
                           bool diag_tier_frozen = false, int diag_tier_vram = -1, int diag_tier_ram = -1) {
    const auto has = [&](const char* name) {
        for (const TensorInfo& t : gg.tensors())
            if (t.name == name) return true;
        return false;
    };
    const bool has_mtp = has("mtp.fc.weight");
    const bool block = draft && !(prefer_mtp && has_mtp) && has("dflash.fc.0.weight"), mtp = draft && !block && has_mtp;
    dense::Options o;
    o.max_context = max_context;
    o.sessions = sessions;
    o.spec = spec;
    o.draft = draft;
    o.drafter = block ? dense::Drafter::Block : mtp ? dense::Drafter::Mtp : dense::Drafter::None;
    o.vision = vision;
    o.kv_int8 = kv == "int8" || kv == "nvfp4";
    o.kv_fp4 = kv == "nvfp4";
    o.kv_k8v5 = kv == "k8v5";
    o.kv_resident = kv_resident;
    o.diag_dump = diag_dump;
    o.diag_tier_frozen = diag_tier_frozen;
    o.diag_tier_vram = diag_tier_vram;
    o.diag_tier_ram = diag_tier_ram;
    o.arch = is_moe(gg) ? "qwen35moe" : "qwen35";
    return o;
}

// What a split divides (dense::split_spec) from the pack's bytes per layer, with each card's room: what that device has
// free now, less the reserve on the main card and a margin on every card.
model::SplitSpec plan_pack(const GgufFile& gg, const dense::Geometry& g, const dense::Options& o, const dense::BlockDrafter& bd,
                           const std::vector<int>& devices, int reserve_mib) {
    std::vector<uint64_t> layer((size_t) g.n_layers, 0);
    uint64_t main_weights = 0;
    for (const TensorInfo& t : gg.tensors()) {
        if (t.name.starts_with("blk.")) {
            const int il = std::atoi(t.name.c_str() + 4);
            if (il >= 0 && il < g.n_layers) layer[(size_t) il] += weight_bytes(t);
        } else if (on_card(t.name, o, 0, 0)) {
            main_weights += weight_bytes(t);
        }
    }
    constexpr uint64_t kMargin = 512ull << 20;
    const uint64_t reserve = ((uint64_t) std::max(reserve_mib, 0) << 20) + kMargin;
    model::SplitSpec s = dense::split_spec(g, o, bd, layer, main_weights, (int) devices.size());
    for (size_t i = 0; i < devices.size(); ++i) {
        size_t free_b = 0, total = 0;
        const core::OnDevice on(devices[i]);
        basalt::core::gpu_mem_info(&free_b, &total);
        const uint64_t keep = i == 0 ? reserve : kMargin;
        s.room.push_back(free_b > keep ? free_b - keep : 0);
    }
    return s;
}

class Loaded final : public model::LoadedModel, private model::PeerHooks, private model::SplitHooks {
public:
    ~Loaded() override {
        if (pack_fd_ >= 0) platform::close_fd(pack_fd_);
        model_.reset();
        for (auto& [dev, b] : blocks_) {
            const core::OnDevice on(dev);
            cudaFree(b.base);
        }
        if (embd_) cudaFreeHost(embd_);
        if (experts_dev_) cudaFree(experts_dev_);
    }

    const model::ModelDesc& desc() const override { return desc_; }

    std::string gpu_report(int card) const override {
        if (card < 0) return {};
        if (split_at_ > 0) return split_report((size_t) card);
        if (card == 0) return peer_main();
        return peer_report((size_t) card);
    }

    // The weights and the model are planned, the sessions made in attach(): the prompt split times its cards on the landed
    // weights before them, as it is measured.
    model::Result plan(const model::LoadRequest& req, core::LoadPlan& reads, std::vector<std::unique_ptr<model::ModelSession>>&) override {
        std::string err;
        if (req.paths.empty()) return {model::Status::Error, "qwen35: no model path"};
        if (!plan_load(req, reads, err)) return {model::Status::Error, err};
        return {};
    }

    model::Result attach(const model::LoadRequest& req, std::vector<std::unique_ptr<model::ModelSession>>& sessions) override {
        if (std::string err; !dense::attach_drafter(*model_, err)) return {model::Status::Error, err};
        if (stage_.device >= 0) {
            std::string err;
            if (!dense::warm_prompt_split(*model_, err)) return {model::Status::Error, err};
            core::log_prompt_split("basalt qwen35", {stage_});
        }
        const uint64_t reserve = (uint64_t) std::max(req.vram_reserve_mib, 0) << 20;
        for (int i = 0; i < std::max(req.sessions, 1); ++i) {
            std::string err;
            // with the KV pool a slot costs nothing idle: slots past the first are made while the pool still holds one
            // conversation of the whole context (running slots are admitted by its pages)
            if (i > 0 && !dense::room_for_session(*model_, reserve)) {
                basalt::log::info("basalt qwen35", "%d slots of %d: the next would leave the KV pool short of one conversation "
                                  "of the whole context", i, req.sessions);
                break;
            }
            std::unique_ptr<model::ModelSession> s = dense::make_session(*model_, err);
            if (!s) return {model::Status::Error, err};
            sessions.push_back(std::move(s));
        }
        if (std::string err; !dense::size_kv_pool(*model_, reserve, err))
            return {model::Status::Error, err};
        return {};
    }

private:
    bool plan_load(const model::LoadRequest& req, core::LoadPlan& reads, std::string& err) {
        const std::string& path = req.paths.front();
        const GgufFile gg(path);
        desc_ = describe_meta(gg);
        dense::Geometry g = geometry(gg, err);
        if (!err.empty()) return false;
        if (req.spec > 16 && g.n_embd != 5120) {
            err = "qwen35: verification windows past 16 rows require embedding width 5120";
            return false;
        }
        // the rope scaling of the run (rope_flags.hpp): the model's own base and trained context, the pack's keys, the flags
        g.rope.scaling.freq_base = g.rope.theta;
        g.rope.scaling.orig_ctx = (double) (g.context_length > 0 ? g.context_length : 262144);
        if (!model::resolve_rope_scaling(req.rope, model::rope_keys(gg, is_moe(gg) ? "qwen35moe" : "qwen35"), req.max_context, "basalt qwen35", g.rope.scaling,
                                         err)) {
            err = "qwen35: " + err;
            return false;
        }
        g.rope.theta = (float) g.rope.scaling.freq_base;
        // the longest context: the trained one, or as far as the scaling stretches it
        const int64_t longest = g.rope.scaling.type == kernels::RopeScalingType::None
                                    ? g.context_length
                                    : (int64_t) (g.rope.scaling.orig_ctx / g.rope.scaling.freq_scale());
        if (longest > 0 && req.max_context > longest) {
            err = "qwen35: --max-context " + std::to_string((long long) req.max_context) + " is beyond the model's " +
                  std::to_string((long long) longest) +
                  (g.rope.scaling.type == kernels::RopeScalingType::None ? " (--rope-scaling yarn --rope-scale F extends it)"
                                                                         : " with this rope scaling");
            return false;
        }
        for (const TensorInfo& t : gg.tensors()) tensors_[t.name] = t;
        moe_ = is_moe(gg);
        dense::Options o = run_options(gg, req.max_context, req.sessions, req.spec, req.draft, req.vision, req.kv, req.kv_resident,
                                       req.diag_mtp_drafter, req.diag_dump, req.diag_tier_frozen,
                                       req.diag_tier_vram, req.diag_tier_ram);
        // with every cell on the main card (one card, or a peer that only reads prompts' last layers), the sessions' cells
        // come from a pool (dense::Options::kv_pool); a layer split's later layers keep their cells on the cards that hold them
        o.kv_pool = req.kv_pool && req.gpus.mode != program::GpuMode::Split && o.kv_resident == 0;
        const bool want_block = o.drafter == dense::Drafter::Block, want_mtp = o.drafter == dense::Drafter::Mtp;
        if (moe_ && (req.gpus.cards.size() > 1 || want_block)) {
            err = "qwen35moe: one card and the pack's MTP drafter only";
            return false;
        }
        if (moe_ && !plan_experts(path, g, want_mtp, err, req.diag_tier_vram, req.diag_tier_ram,
                                   req.diag_force_tier, req.expert_cache, req.pool_workers)) return false;
        dense::BlockDrafter bd_meta;
        if (want_block && !block_meta(gg, bd_meta, g.n_embd, g.n_layers, err)) return false;
        if (want_block) bd_meta.window = (int) std::min<int64_t>(bd_meta.window, req.max_context);
        if (req.gpus.cards.size() > 1 && !plan_cards(gg, g, o, bd_meta, req, err)) return false;
        plan_file_ = plan_.file(path);
        stage_file_ = stage_plan_.file(path);
        // a layer split's later layers sit on the cards that hold them; two cards stay on the second card alone
        const bool many = bounds_.size() > 2;
        {   // each card's weights in one block
            if (many) {
                const int nc = (int) bounds_.size() - 1;
                for (int c = 0; c < nc; ++c) {
                    const core::OnDevice on(req.gpus.cards[(size_t) c].device);
                    if (!reserve_block(gg, o, bounds_[(size_t) c], bounds_[(size_t) c + 1], err)) return false;
                }
            } else {
                const int end = split_at_ > 0 ? split_at_ : g.n_layers;
                if (!reserve_block(gg, o, 0, end, err)) return false;
                if (split_at_ > 0) {
                    const core::OnDevice on(req.gpus.cards[1].device);
                    if (!reserve_block(gg, o, split_at_, g.n_layers, err)) return false;
                }
            }
        }
        // the prompt split's copy of the last layers: its card's block reserved now, its weights read in the start's pass
        if (split_at_ == 0 && req.gpus.cards.size() > 1 && !plan_stage(gg, g, req.gpus, err)) return false;
        dense::Weights w;
        const int H = g.n_embd;
        // the token embedding stays in page-locked host memory; the kernels read the rows they need
        const TensorInfo* te = need(gg, "token_embd.weight", kTypeBf16, (int64_t) H * g.n_vocab, err);
        if (!te) return false;
        if (cudaHostAlloc(&embd_, tensor_payload_bytes(*te), cudaHostAllocMapped | cudaHostAllocPortable) != cudaSuccess) {
            err = "out of page-locked memory for the token embedding";
            return false;
        }
        {   // read into the page-locked host memory with the rest
            core::LoadItem it;
            it.file = plan_file_;
            it.off = gg.data_start() + te->offset;
            it.bytes = tensor_payload_bytes(*te);
            it.host = (uint8_t*) embd_;
            plan_.add(it);   // (the token embedding is host memory: never the stage's)
        }
        void* dev_embd = nullptr;
        if (cudaHostGetDevicePointer(&dev_embd, embd_, 0) != cudaSuccess) {
            (void) cudaGetLastError();
            err = "cannot map page-locked memory for the token embedding";
            return false;
        }
        w.embd = (const uint16_t*) dev_embd;
        w.out_norm = floats(gg, "output_norm.weight", H, err);
        if (!w.out_norm || !linear(gg, "output", g.n_vocab, H, w.head, err)) return false;
        const int AQ = g.n_head * g.head_dim, KV = g.n_kv * g.head_dim;
        // a layer split's later layers go to the card that holds them (their own weights there; the other cards' entries empty)
        dense::Weights peer_w;
        std::vector<dense::Weights> chain_w(many ? bounds_.size() - 1 : 0);
        for (int il = 0; il < g.n_layers; ++il) {
            dense::Layer L, P;
            L.kind = P.kind = g.kinds[(size_t) il];
            int owner = 0;
            if (many && il >= bounds_[1]) {
                int c = 1;
                while (c + 1 < (int) bounds_.size() && il >= bounds_[(size_t) c + 1]) ++c;
                owner = c;
                const uint64_t before = dev_bytes_;
                const core::OnDevice on(req.gpus.cards[(size_t) c].device);
                if (!layer(gg, g, il, P, err)) return false;
                peer_bytes_ += dev_bytes_ - before;
                dev_bytes_ = before;
            } else if (split_at_ > 0 && il >= split_at_) {
                const uint64_t before = dev_bytes_;
                const core::OnDevice on(req.gpus.cards[1].device);
                if (!layer(gg, g, il, P, err)) return false;
                peer_bytes_ += dev_bytes_ - before;
                dev_bytes_ = before;
            } else if (!layer(gg, g, il, L, err)) {
                return false;
            }
            w.layers.push_back(L);
            peer_w.layers.push_back(P);
            if (many) {
                const int nc = (int) bounds_.size() - 1;
                for (int c = 1; c < nc; ++c) {
                    dense::Layer E;
                    E.kind = g.kinds[(size_t) il];
                    chain_w[(size_t) c].layers.push_back(c == owner ? P : E);
                }
            }
        }
        dense::Weights stage_w;   // the prompt split's layers on its card (empty entries below them), queued on their own
        if (stage_.device >= 0) {
            const uint64_t before = dev_bytes_;
            const core::OnDevice on(stage_.device);
            queue_to_ = &stage_plan_;
            for (int il = 0; il < g.n_layers; ++il) {
                dense::Layer L;
                L.kind = g.kinds[(size_t) il];
                if (il >= stage_.lo && !layer(gg, g, il, L, err)) return false;
                stage_w.layers.push_back(L);
            }
            queue_to_ = &plan_;
            dev_bytes_ = before;
        }
        if (want_block && !block_drafter(gg, w.dflash, H, g.n_layers, err)) return false;
        if (want_block) w.dflash.window = (int) std::min<int64_t>(w.dflash.window, req.max_context);
        if (want_mtp) {   // the pack's drafter layer, for --spec
            dense::Mtp& d = w.mtp;
            dense::Layer& L = d.layer;
            L.kind = dense::Mixer::Attention;
            d.norm_e = floats(gg, "mtp.pre_fc_norm_embedding.weight", H, err);
            d.norm_h = floats(gg, "mtp.pre_fc_norm_hidden.weight", H, err);
            d.norm = floats(gg, "mtp.norm.weight", H, err);
            L.attn_norm = floats(gg, "mtp.attn_norm.weight", H, err);
            L.ffn_norm = floats(gg, "mtp.post_attention_norm.weight", H, err);
            L.q_norm = floats(gg, "mtp.attn_q_norm.weight", g.head_dim, err);
            L.k_norm = floats(gg, "mtp.attn_k_norm.weight", g.head_dim, err);
            if (!d.norm_e || !d.norm_h || !d.norm || !L.attn_norm || !L.ffn_norm || !L.q_norm || !L.k_norm ||
                !linear(gg, "mtp.fc", H, 2 * H, d.fc, err) || !linear(gg, "mtp.attn_q", 2 * AQ, H, L.q, err) ||
                !linear(gg, "mtp.attn_k", KV, H, L.k, err) || !linear(gg, "mtp.attn_v", KV, H, L.v, err) ||
                !linear(gg, "mtp.attn_output", H, AQ, L.o, err))
                return false;
            if (moe_ ? !moe_ffn(gg, g, "mtp.", g.n_layers, L, err)
                     : (!linear(gg, "mtp.ffn_gate", g.n_ff, H, L.gate, err) || !linear(gg, "mtp.ffn_up", g.n_ff, H, L.up, err) ||
                        !linear(gg, "mtp.ffn_down", H, g.n_ff, L.down, err)))
                return false;
            d.present = true;
        }
        size_t free_b = 0, total_b = 0;
        basalt::core::gpu_mem_info(&free_b, &total_b);
        basalt::log::info("basalt qwen35", "%zu tensors, %.2f GiB on the GPU, %.2f GiB of embedding in page-locked RAM; "
                          "%.2f GiB free", n_tensors_, (double) dev_bytes_ / 1073741824.0, (double) tensor_payload_bytes(*te) / 1073741824.0,
                          (double) free_b / 1073741824.0);
        if (split_at_ > 0 && !many)
            basalt::log::info("basalt qwen35", "layer split: %.2f GiB of layers %d-%d on CUDA%d", (double) peer_bytes_ / 1073741824.0, split_at_,
                              g.n_layers - 1, req.gpus.cards[1].device);
        o.host_embedding_bytes = tensor_payload_bytes(*te);
        o.gpu_weight_bytes = dev_bytes_ + peer_bytes_;
        o.layer_end = split_at_;
        if (o.vision) {
            core::ModelFile file;
            core::ModelSources srcs;
            if (!file.open(path, err)) return false;
            core::model_sources(file, srcs);
            o.mmproj = srcs.vision;
        }
        // with the KV pool a session holds no cells and the slots are made as the memory allows (attach): one slot and one
        // conversation of the whole context must fit
        const bool mtp = o.drafter == dense::Drafter::Mtp;
        const uint64_t full_s = dense::session_bytes(g, o.max_context, mtp, o.kv_format(), o.kv_resident, 0, split_at_);
        const uint64_t need_b = dense::shared_bytes(g, o.max_context, o.kv_format(), o.kv_resident) +
                                (o.kv_pool ? full_s : (uint64_t) o.sessions * full_s) +
                                (req.gpus.cards.size() < 2 ? 0
                                 : split_at_ > 0           ? dense::stage_main_bytes(g, w.dflash)
                                                           : dense::prompt_split_main_bytes(g, w.dflash, o.max_context));
        if (const uint64_t host_b = dense::session_host_bytes(g, o.max_context, o.kv_format(), o.kv_resident))
            basalt::log::info("basalt qwen35", "K/V streaming: %lld of %lld cells per attention layer in VRAM, %.2f GiB in page-locked "
                              "RAM per slot", (long long) dense::resident_cells(o.max_context, o.kv_resident), (long long) o.max_context,
                              (double) host_b / 1073741824.0);
        const uint64_t reserve = (uint64_t) std::max(req.vram_reserve_mib, 0) << 20;
        if (need_b + reserve + (512ull << 20) > free_b) {
            err = "qwen35: " + std::to_string((long long) o.sessions) + " session(s) of " + std::to_string((long long) o.max_context) +
                  " cells need " + std::to_string((unsigned long long) (need_b >> 20)) + " MiB, " +
                  std::to_string((unsigned long long) (free_b >> 20)) + " MiB are free; lower --max-context or --max-running";
            return false;
        }
        if (tier_spec_) {
            o.tier_spec = std::shared_ptr<core::ExpertTierSpec>(tier_spec_.release());
            o.tier_reads = &reads;
            // the room the tier leaves free: the model's own weights on the card (the plan places them after the tier
            // opens, so the tier has to leave their room now)
            uint64_t device_bytes = 0;
            for (const core::LoadItem& it : plan_.items())
                if (it.dev != nullptr) device_bytes += core::conv_out_bytes(it.conv, it.bytes);
            for (const core::LoadItem& it : stage_plan_.items())
                if (it.dev != nullptr) device_bytes += core::conv_out_bytes(it.conv, it.bytes);
            o.tier_reserve_bytes = device_bytes;
        }
        model_ = dense::make_model(g, w, o, err);
        if (!model_) return false;
        if (many) {
            std::vector<int> devs;
            devs.reserve(req.gpus.cards.size());
            for (const model::GpuCards::Card& c : req.gpus.cards) devs.push_back(c.device);
            if (!dense::attach_split_chain(*model_, devs.data(), bounds_.data(), chain_w.data(), (int) devs.size(), err)) return false;
        } else if (split_at_ > 0 && !dense::attach_split(*model_, req.gpus.cards[1].device, split_at_, peer_w, err)) {
            return false;
        }
        if (stage_.device >= 0 && !plan_stage_memory(stage_w, err)) return false;
        reads.append(plan_);
        if (stage_.device >= 0) reads.append(stage_plan_);
        return true;
    }

    // Where the layers go with more than one card: split mode cuts them by the shares (SplitHooks); peer mode keeps every
    // layer on the main card, refused when they do not fit there, and gives the second card the last layers of a long prompt.
    bool plan_cards(const GgufFile& gg, const dense::Geometry& g, const dense::Options& o, const dense::BlockDrafter& bd,
                    const model::LoadRequest& req, std::string& err) {
        gg_ = &gg;
        geo_ = &g;
        opt_ = &o;
        bd_ = &bd;
        req_ = &req;
        if (o.kv_fp4 || o.kv_k8v5) {   // neither the layer cut nor the stage copies quantized cells between the cards
            err = std::string("gpu-mode ") + (req.gpus.mode == program::GpuMode::Split ? "split" : "peer") + ": --kv " +
                  (o.kv_fp4 ? "nvfp4" : "k8v5") +
                  " keeps every cell on the main card, and the stage and the layer cut move fp16 and int8 cells; "
                  "use one card (gpu 0) or --kv int8";
            return false;
        }
        if (req.gpus.mode == program::GpuMode::Split) return split_open(req.gpus, err);
        const model::SplitSpec s = split_spec(req.gpus);
        uint64_t all = s.fixed[0];
        for (uint64_t b : s.layer) all += b;
        if (all > s.room[0]) {
            err = "gpu-mode peer: Qwen3.8-27B and its cells need " + model::gib(all) + " on " + req.gpus.cards[0].label + ", " +
                  model::gib(s.room[0]) + " free; use gpu-mode split or lower --max-context or --max-running";
            return false;
        }
        if (dense::resident_cells(o.max_context, o.kv_resident) < o.max_context) {   // the stage copies cells between the cards' caches
            err = "gpu-mode peer: " + req.gpus.cards[1].label + " would read nothing: K/V streaming (--kv-resident) keeps part of the cache in RAM";
            return false;
        }
        if (dense::prompt_split_main_bytes(g, dense::BlockDrafter{}, o.max_context) == 0) {
            err = "gpu-mode peer: " + req.gpus.cards[1].label + " would read nothing: a context of " + std::to_string((long long) o.max_context) +
                  " holds no prompt that a second card would read; raise --max-context";
            return false;
        }
        return peer_open(req.gpus, err);
    }

    // ---- gpu-mode split (SplitHooks): the layers cut by the shares, each layer's cells and state on its card
    model::SplitSpec split_spec(const model::GpuCards& c) const override {
        std::vector<int> devices;
        devices.reserve(c.cards.size());
        for (const model::GpuCards::Card& card : c.cards) devices.push_back(card.device);
        return plan_pack(*gg_, *geo_, *opt_, *bd_, devices, req_->vram_reserve_mib);
    }
    bool split_place(const model::SplitCut& cut, const std::vector<int>& devices, std::string& err) override {
        if (devices.size() < 2 || devices[1] == devices[0]) {
            err = "Qwen3.8-27B does not run a layer split with a later part on the main card (--diag-gpu-same)";
            return false;
        }
        for (size_t i = 2; i < devices.size(); ++i)
            if (devices[i] == devices[0]) {
                err = "Qwen3.8-27B does not run a layer split with a later part on the main card (--diag-gpu-same)";
                return false;
            }
        split_at_ = cut.first[1];
        split_need_ = cut.need;
        bounds_.clear();
        if (devices.size() > 2) {
            bounds_.assign(cut.first.begin(), cut.first.end());
            bounds_.push_back(geo_->n_layers);
        }
        std::string line = "layer split:";
        for (size_t i = 0; i < devices.size(); ++i) {
            const int end = i + 1 < cut.first.size() ? cut.first[i + 1] : geo_->n_layers;
            char buf[96];
            std::snprintf(buf, sizeof buf, " layers %d-%d (%.2f GiB) on CUDA%d%s", cut.first[i], end - 1,
                          (double) cut.need[i] / 1073741824.0, devices[i], i + 1 == devices.size() ? "" : ",");
            line += buf;
        }
        basalt::log::info("basalt qwen35", "%s", line.c_str());
        return true;
    }
    std::string split_part(size_t card) const override {
        return std::string(card == 0 ? "head, drafter, " : "") + "their cells and state (" + model::gib(split_need_[card]) + ")";
    }

    // ---- gpu-mode peer (PeerHooks): the second card reads the last layers of a long prompt (the prompt split's one stage)
    bool peer_card(size_t, int, std::string&) override { return true; }   // its stage's buffers are made with its weights (plan_stage)
    uint64_t peer_room(size_t card) const override {
        constexpr uint64_t kMargin = 512ull << 20;
        const uint64_t free = req_->gpus.cards[card].free;
        return free > kMargin ? free - kMargin : 0;
    }
    model::PeerSpec peer_spec() const override {
        model::PeerSpec s;
        s.stage_layers = geo_->n_layers;
        s.stage_lo = std::max(0, geo_->n_layers - dense::kPromptSplitLayers);
        return s;
    }
    bool peer_place(const model::PeerPlacement& p, std::string&) override {
        stage_lo_ = p.stage_first[1];
        return true;
    }
    std::string peer_main() const override { return "every layer and its cells"; }

    // The stage's one block on the second card, from the cut the share gave (stage_lo_): reserved here, before the rest is
    // sized; without room on that card the mode is refused.
    bool plan_stage(const GgufFile& gg, const dense::Geometry& g, const model::GpuCards& gpus, std::string& err) {
        const int dev = gpus.cards[1].device;
        {
            const core::OnDevice on(dev);
            if (!reserve_block(gg, dense::Options{}, stage_lo_, g.n_layers, err)) {
                err = "gpu-mode peer: " + gpus.cards[1].label + " has no room for the prompt layers: " + err;
                return false;
            }
        }
        stage_ = core::PromptStage{dev, stage_lo_, g.n_layers, core::StageHome::Card, 0};
        for (const TensorInfo& t : gg.tensors())
            if (t.name.starts_with("blk.") && std::atoi(t.name.c_str() + 4) >= stage_lo_) stage_.bytes += tensor_payload_bytes(t);
        return true;
    }

    // The stage's memory beside its weights' block, before the sessions; when it does not fit, the mode is refused.
    bool plan_stage_memory(const dense::Weights& sw, std::string& err) {
        if (dense::plan_prompt_split(*model_, stage_.device, stage_.lo, sw, err)) return true;
        err = "gpu-mode peer: " + err;
        return false;
    }

    // layer il's weights (on the current device)
    bool layer(const GgufFile& gg, const dense::Geometry& g, int il, dense::Layer& L, std::string& err) {
        const int H = g.n_embd;
        const int C = g.conv_channels(), VD = g.value_width(), HV = g.gdn_v_heads, AQ = g.n_head * g.head_dim;
        const int KV = g.n_kv * g.head_dim;
        const std::string p = "blk." + std::to_string(il) + ".";
        L.kind = g.kinds[(size_t) il];
        L.attn_norm = floats(gg, p + "attn_norm.weight", H, err);
        L.ffn_norm = floats(gg, p + "post_attention_norm.weight", H, err);
        if (!L.attn_norm || !L.ffn_norm) return false;
        if (L.kind == dense::Mixer::Gdn) {
            if (!linear(gg, p + "attn_qkv", C, H, L.qkv, err) || !linear(gg, p + "attn_gate", VD, H, L.z, err) ||
                !linear(gg, p + "ssm_out", H, VD, L.out, err))
                return false;
            L.w_ab = bf16_pair(gg, p + "ssm_alpha.weight", p + "ssm_beta.weight", (int64_t) HV * H, err);
            L.dt = floats(gg, p + "ssm_dt.bias", HV, err);
            L.ssm_a = floats(gg, p + "ssm_a", HV, err);
            L.conv = floats(gg, p + "ssm_conv1d.weight", (int64_t) C * g.gdn_conv, err);
            L.gamma = floats(gg, p + "ssm_norm.weight", g.gdn_state, err);
            if (!L.w_ab || !L.dt || !L.ssm_a || !L.conv || !L.gamma) return false;
        } else {
            if (!linear(gg, p + "attn_q", 2 * AQ, H, L.q, err) || !linear(gg, p + "attn_k", KV, H, L.k, err) ||
                !linear(gg, p + "attn_v", KV, H, L.v, err) || !linear(gg, p + "attn_output", H, AQ, L.o, err))
                return false;
            L.q_norm = floats(gg, p + "attn_q_norm.weight", g.head_dim, err);
            L.k_norm = floats(gg, p + "attn_k_norm.weight", g.head_dim, err);
            if (!L.q_norm || !L.k_norm) return false;
        }
        if (moe_) return moe_ffn(gg, g, p, il, L, err);
        if (!linear(gg, p + "ffn_gate", g.n_ff, H, L.gate, err) || !linear(gg, p + "ffn_up", g.n_ff, H, L.up, err) ||
            !linear(gg, p + "ffn_down", H, g.n_ff, L.down, err))
            return false;
        return true;
    }

    // a routed-expert layer's FFN (`p` the tensor prefix: "blk.N." or "mtp."): the shared expert's three projections (the
    // dense stack's gate, up and down), the router with the shared expert's gate as its last row, the layer's experts
    bool moe_ffn(const GgufFile& gg, const dense::Geometry& g, const std::string& p, int il, dense::Layer& L, std::string& err) {
        const int H = g.n_embd;
        if (!linear(gg, p + "ffn_gate_shexp", g.n_ff, H, L.gate, err) || !linear(gg, p + "ffn_up_shexp", g.n_ff, H, L.up, err) ||
            !linear(gg, p + "ffn_down_shexp", H, g.n_ff, L.down, err))
            return false;
        L.router = bf16_concat(gg, p + "ffn_gate_inp.weight", (int64_t) g.moe_experts * H, p + "ffn_gate_inp_shexp.weight", H, err);
        L.experts = experts_dev_ + (uint64_t) il * layer_bytes_;
        return L.router != nullptr;
    }

    // Whether the routed experts fit on the card in one allocation.  The dense weights, the KV cache and the session's
    // scratch take their share first, so this asks the driver what is left and leaves the tier's own reserve.
    bool experts_fit(const dense::Geometry& g, uint64_t bytes, bool force_tier) const {
        // --diag-force-tier forces the tier on a model whose experts would fit, so the tier's path can be compared
        // with the flat one on the same geometry.
        if (force_tier) return false;
        size_t free_bytes = 0, total_bytes = 0;
        if (cudaMemGetInfo(&free_bytes, &total_bytes) != cudaSuccess) return false;
        // the tier's VRAM tier wants room of its own, and the modules that load after the experts do too
        const uint64_t reserve = (uint64_t) (512ull << 20);
        return bytes + reserve <= (uint64_t) free_bytes;
    }

    // The tier's spec: one entry per routed-expert layer, the pack's experts section, and the NVFP4 format the dense
    // stack's experts are in (the CPU pool's dot product for them exists: src/kernels/cpu/nvfp4_avx2*.inc).
    core::ExpertTierSpec tier_spec(const dense::Geometry& g, const core::ModelSources& srcs, bool mtp, const std::string& path,
                                 int diag_tier_vram = -1, int diag_tier_ram = -1, int expert_cache = 0, int pool_workers = 0) {
        core::ExpertTierSpec s;
        s.area = "basalt qwen35moe";
        s.name = "qwen35moe";
        s.n_layers = g.n_layers;
        s.n_expert = g.moe_experts;
        // The experts that live on the card (the tier's homes), per layer.  -1 is sized from the free memory; 0 is
        // sized from the reserve.  The tier's sizes can be fixed with --diag-tier-vram / --diag-tier-ram.
        if (diag_tier_vram >= 0) s.diag_tier_vram = diag_tier_vram;
        if (diag_tier_ram >= 0) s.diag_tier_ram = diag_tier_ram;
        s.top_k = g.moe_used;
        s.n_embd = g.n_embd;
        s.n_ff = g.moe_ff;
        const uint64_t blob = (uint64_t) kernels::moe::blob_bytes(g.n_embd, g.moe_ff);
        for (int l = 0; l < g.n_layers; ++l)
            s.layers.push_back({GGML_TYPE_NVFP4, GGML_TYPE_NVFP4, (uint64_t) l * blob * (uint64_t) g.moe_experts, blob, 0});
        // The drafter's layer (the MTP) has its own experts, in the pack's own mtp/experts section: the tier's last
        // layer, so the drafter's routed experts are placed like the body's.
        if (mtp && srcs.mtp_experts.bytes > 0) {
            const uint64_t mtp_blob = (srcs.mtp_experts.bytes + (uint64_t) g.moe_experts - 1) / (uint64_t) g.moe_experts;
            // the tier's offsets are relative to its range (expert_tier.cpp reads range.offset + the layer's offset),
            // so the drafter's offset is the distance from the body's section, and the range covers both.
            const uint64_t mtp_rel = srcs.mtp_experts.offset - srcs.experts.offset;
            s.layers.push_back({GGML_TYPE_NVFP4, GGML_TYPE_NVFP4, mtp_rel, mtp_blob, 0});
            s.n_layers = g.n_layers + 1;
        }
        s.path = path;                  // the tier opens the pack itself for its experts (fd -1: by path)
        s.fd = pack_fd_;   // the tier registers the pack with the load plan by its descriptor
        s.range = srcs.experts;
        // the tier's range covers the body's experts and, when the drafter has its own, the drafter's beside them
        if (mtp && srcs.mtp_experts.bytes > 0)
            s.range.bytes = (srcs.mtp_experts.offset + srcs.mtp_experts.bytes) - srcs.experts.offset;
        // The VRAM tier's slots over all the layers (0: what the free memory allows, -1: auto) and the CPU pool's threads.
        s.expert_cache = expert_cache;
        s.pool_workers = pool_workers;
        // The card's slots are homes, not copies.  A copy is a temporary resident: the tier evicts it for the next
        // lookup, so with more experts a layer than the card holds, nearly every lookup promotes one and the next
        // drops it, and the card serves almost nothing (the tier's VRAM hit rate collapses).  A home stays: the card
        // holds the same experts every window and the tier's copy churn stops.  The experts that do not fit the card
        // live in RAM and the CPU pool computes them.
        s.keep_homes = true;
        // The admission of a miss that wants a card slot.  Left at their defaults, every miss that is not a repeat
        // claims a slot, so the tier's claim queue (128 in flight) is full every window and the misses that follow are
        // refused: the tier tries to promote millions of times and promotes 128.  These are the settings the other
        // tiered models use (hy4flash, ernie55): a couple of CPU uses earn a slot, a window's rows each get their own
        // budget, the lookup counts that choose the victims halve so an expert that recurs keeps its slot, and a
        // promotion needs to be clearly hotter than the victim it would displace.
        s.admit_uses = kAdmitUses;
        s.claims_per_row = kClaimsPerRow;
        s.victim_half_life = kVictimHalfLife;
        s.admit_margin = kAdmitMargin;
        s.vram_reserve_mib = 512;
        s.peer_reserve_mib = 0;
        return s;
    }

    // every layer's routed experts (then the drafter layer's, when it runs) in one device allocation, read from the pack's
    // `experts` and `mtp/experts` sections in the start's pass
    bool plan_experts(const std::string& path, const dense::Geometry& g, bool mtp, std::string& err,
                       int diag_tier_vram = -1, int diag_tier_ram = -1, bool force_tier = false, int expert_cache = 0,
                       int pool_workers = 0) {
        core::ModelFile file;
        core::ModelSources srcs;
        if (!file.open(path, err)) return false;
        core::model_sources(file, srcs);
        layer_bytes_ = (uint64_t) kernels::moe::blob_bytes(g.n_embd, g.moe_ff) * (uint64_t) g.moe_experts;
        const uint64_t main_bytes = layer_bytes_ * (uint64_t) g.n_layers, mtp_bytes = mtp ? layer_bytes_ : 0;
        if (srcs.experts.bytes != main_bytes || (mtp && srcs.mtp_experts.bytes != layer_bytes_)) {
            err = "qwen35moe: the pack's experts are " + std::to_string((unsigned long long) srcs.experts.bytes) + " bytes (" +
                  std::to_string((unsigned long long) srcs.mtp_experts.bytes) + " for the drafter's), the model needs " +
                  std::to_string((unsigned long long) main_bytes) + " (" + std::to_string((unsigned long long) layer_bytes_) + ")";
            return false;
        }
        // The experts fit on the card in one allocation, or they do not and the tier keeps them: its VRAM tier holds
        // the hot ones, its host tier the rest (read from the pack), and its CPU pool the ones neither holds.  The tier
        // is opened by the session that runs the model (dense/session.cpp), because the tier's size is planned from
        // what the session leaves free.
        if (!experts_fit(g, main_bytes + mtp_bytes, force_tier)) {
            // The tier's reads go through the load plan, which reads the pack by the descriptor the tier registers it
            // with (plan.file_fd).  So the adapter holds the pack open for the start's one pass over it.
            pack_fd_ = platform::open_fd_utf8(path);
            if (pack_fd_ < 0) {
                err = "qwen35moe: cannot open " + path + " for the expert tier's reads";
                return false;
            }
            tier_spec_.reset(new core::ExpertTierSpec(
                tier_spec(g, srcs, mtp, path, diag_tier_vram, diag_tier_ram, expert_cache, pool_workers)));
            return true;   // the model opens the tier and the experts stay in the pack
        }
        if (cudaMalloc((void**) &experts_dev_, main_bytes + mtp_bytes) != cudaSuccess) {
            (void) cudaGetLastError();
            err = "qwen35moe: out of device memory for " + std::to_string((unsigned long long) ((main_bytes + mtp_bytes) >> 20)) +
                  " MiB of experts";
            return false;
        }
        const auto add = [&](const core::FileRange& r, uint64_t at) {
            core::LoadItem it;
            it.file = plan_file_;
            it.off = r.offset;
            it.bytes = r.bytes;
            it.dev = experts_dev_ + at;
            cudaGetDevice(&it.device);
            plan_.add(it);
        };
        add(srcs.experts, 0);
        if (mtp) add(srcs.mtp_experts, main_bytes);
        dev_bytes_ += main_bytes + mtp_bytes;
        return true;
    }

    // the pack's DFlash 2 block drafter (dflash.* tensors, qwen35.dflash.* metadata)
    bool block_drafter(const GgufFile& gg, dense::BlockDrafter& d, int H, int n_layers, std::string& err) {
        if (!block_meta(gg, d, H, n_layers, err)) return false;
        d.layers.clear();
        d.present = false;
        const auto u = [&](const char* k) { const MetaValue* v = gg.get(std::string("qwen35.dflash.") + k); return v ? (int) v->u : 0; };
        const int layers = u("block_count"), ff = u("feed_forward_length");
        if (ff <= 0) {
            err = "qwen35: the pack's block drafter has an invalid feed_forward_length";
            return false;
        }
        const int AQ = d.n_head * d.head_dim, KV = d.n_kv * d.head_dim;
        const int conv = d.conv_group > 0 ? 2 * 2 * (H / d.conv_group) : 0;
        for (size_t j = 0; j < d.target_layers.size(); ++j) {
            d.fc.emplace_back();
            if (!linear(gg, "dflash.fc." + std::to_string(j), H, H, d.fc.back(), err)) return false;
        }
        d.hidden_norm = floats(gg, "dflash.hidden_norm.weight", H, err);
        d.norm = floats(gg, "dflash.norm.weight", H, err);
        if (!d.hidden_norm || !d.norm) return false;
        for (int l = 0; l < layers; ++l) {
            const std::string p = "dflash.blk." + std::to_string(l) + ".";
            dense::BlockDrafter::Layer L;
            L.attn_norm = floats(gg, p + "attn_norm.weight", H, err);
            L.ffn_norm = floats(gg, p + "post_attention_norm.weight", H, err);
            L.q_norm = floats(gg, p + "attn_q_norm.weight", d.head_dim, err);
            L.k_norm = floats(gg, p + "attn_k_norm.weight", d.head_dim, err);
            if (conv > 0) {
                L.base_a = floats(gg, p + "attn_conv.base", 4 * (int64_t) H, err);
                L.base_f = floats(gg, p + "ffn_conv.base", 4 * (int64_t) H, err);
                if (!L.base_a || !L.base_f ||
                    !linear(gg, p + "attn_conv", conv, H, L.conv_a, err) ||
                    !linear(gg, p + "ffn_conv", conv, H, L.conv_f, err))
                    return false;
            }
            if (!L.attn_norm || !L.ffn_norm || !L.q_norm || !L.k_norm ||
                !linear(gg, p + "attn_q", AQ, H, L.q, err) || !linear(gg, p + "attn_k", KV, H, L.k, err) ||
                !linear(gg, p + "attn_v", KV, H, L.v, err) || !linear(gg, p + "attn_output", H, AQ, L.o, err) ||
                !linear(gg, p + "ffn_gate", ff, H, L.gate, err) || !linear(gg, p + "ffn_up", ff, H, L.up, err) ||
                !linear(gg, p + "ffn_down", H, ff, L.down, err))
                return false;
            d.layers.push_back(L);
        }
        d.sel_h = bf16(gg, "dflash.selector.hidden.weight", (int64_t) d.rank * H, err);
        d.pred = bf16(gg, "dflash.selector.pred", (int64_t) d.rank * desc_.n_vocab, err);
        d.succ = bf16(gg, "dflash.selector.succ", (int64_t) d.rank * desc_.n_vocab, err);
        if (!d.sel_h || !d.pred || !d.succ) return false;
        if (gg.find("dflash.selector.unary_scale") != nullptr) {
            d.sel_u_scale = floats(gg, "dflash.selector.unary_scale", d.block - 1, err);
            d.sel_c_scale = floats(gg, "dflash.selector.corr_scale", d.block - 1, err);
            if (!d.sel_u_scale || !d.sel_c_scale) return false;
        }
        d.present = true;
        return true;
    }

    // two BF16 tensors of different sizes in one buffer, the first then the second (a router's rows, then one more row)
    const uint16_t* bf16_concat(const GgufFile& gg, const std::string& a, int64_t ea, const std::string& b, int64_t eb,
                                std::string& err) {
        const TensorInfo* ta = need(gg, a, kTypeBf16, ea, err);
        const TensorInfo* tb = ta ? need(gg, b, kTypeBf16, eb, err) : nullptr;
        if (!tb) return nullptr;
        void* d = take(tensor_payload_bytes(*ta) + tensor_payload_bytes(*tb), a, err);
        if (!d) return nullptr;
        uint64_t at = 0;
        for (const TensorInfo* t : {ta, tb}) {
            queue(gg, *t, (char*) d + at);
            at += tensor_payload_bytes(*t);
        }
        dev_bytes_ += at;
        return (const uint16_t*) d;
    }

    const uint16_t* bf16(const GgufFile& gg, const std::string& name, int64_t elems, std::string& err) {
        const TensorInfo* t = need(gg, name, kTypeBf16, elems, err);
        return t ? (const uint16_t*) upload(gg, *t, err) : nullptr;
    }

    const TensorInfo* need(const GgufFile& gg, const std::string& name, int type, int64_t elems, std::string& err) {
        (void) gg;
        auto it = tensors_.find(name);
        if (it == tensors_.end()) {
            err = "qwen35: the pack has no " + name;
            return nullptr;
        }
        const TensorInfo* t = &it->second;
        if ((int) t->type != type || (int64_t) t->elements() != elems) {
            err = "qwen35: " + name + " is not the expected type and size";
            return nullptr;
        }
        return t;
    }

    // One allocation on the current device for the tensors the load places there (on_card's), carved by take().
    bool reserve_block(const GgufFile& gg, const dense::Options& o, int lo, int hi, std::string& err) {
        uint64_t bytes = 0;
        for (const TensorInfo& t : gg.tensors())
            if (on_card(t.name, o, lo, hi)) bytes += weight_bytes(t);
        int dev = 0;
        cudaGetDevice(&dev);
        Block& b = blocks_[dev];
        if (cudaMalloc((void**) &b.base, bytes) != cudaSuccess) {
            (void) cudaGetLastError();
            blocks_.erase(dev);
            err = "qwen35: out of device memory for " + std::to_string((unsigned long long) (bytes >> 20)) + " MiB of weights on CUDA" +
                  std::to_string(dev);
            return false;
        }
        b.size = bytes;
        return true;
    }
    // `bytes` of the current device's block (256-byte aligned)
    void* take(uint64_t bytes, const std::string& name, std::string& err) {
        int dev = 0;
        cudaGetDevice(&dev);
        const auto it = blocks_.find(dev);
        const uint64_t need = (bytes + 255) & ~(uint64_t) 255;
        if (it == blocks_.end() || it->second.used + need > it->second.size) {
            err = "qwen35: " + name + " does not fit the weights' block on CUDA" + std::to_string(dev);
            return nullptr;
        }
        void* d = it->second.base + it->second.used;
        it->second.used += need;
        ++n_tensors_;
        return d;
    }

    void* upload(const GgufFile& gg, const TensorInfo& t, std::string& err) {
        void* d = take(tensor_payload_bytes(t), t.name, err);
        if (!d) return nullptr;
        queue(gg, t, d);
        dev_bytes_ += tensor_payload_bytes(t);
        return d;
    }

    // `t`'s bytes to device memory `dst` on the current device, read in the start's one pass
    void queue(const GgufFile& gg, const TensorInfo& t, void* dst) {
        core::LoadItem it;
        it.file = queue_to_ == &plan_ ? plan_file_ : stage_file_;
        it.off = gg.data_start() + t.offset;
        it.bytes = tensor_payload_bytes(t);
        it.dev = dst;
        cudaGetDevice(&it.device);
        queue_to_->add(it);
    }

    const float* floats(const GgufFile& gg, const std::string& name, int64_t elems, std::string& err) {
        const TensorInfo* t = need(gg, name, kTypeF32, elems, err);
        return t ? (const float*) upload(gg, *t, err) : nullptr;
    }

    // two BF16 tensors in one buffer, the first then the second
    const uint16_t* bf16_pair(const GgufFile& gg, const std::string& a, const std::string& b, int64_t elems, std::string& err) {
        const TensorInfo* ta = need(gg, a, kTypeBf16, elems, err);
        const TensorInfo* tb = ta ? need(gg, b, kTypeBf16, elems, err) : nullptr;
        if (!tb) return nullptr;
        void* d = take(tensor_payload_bytes(*ta) + tensor_payload_bytes(*tb), a, err);
        if (!d) return nullptr;
        uint64_t at = 0;
        for (const TensorInfo* t : {ta, tb}) {
            queue(gg, *t, (char*) d + at);
            at += tensor_payload_bytes(*t);
        }
        dev_bytes_ += at;
        return (const uint16_t*) d;
    }

    // `<base>.weight` (Q8_0, NVFP4_PLANES or F8_E4M3, rows x cols) and, for the last two, its tensor scale `<base>.scale`
    // (F32 [1]; the F8 head's may be F32 [rows], a scale per row)
    bool linear(const GgufFile& gg, const std::string& base, int64_t rows, int64_t cols, dense::Linear& l, std::string& err) {
        auto it = tensors_.find(base + ".weight");
        if (it == tensors_.end()) {
            err = "qwen35: the pack has no " + base + ".weight";
            return false;
        }
        const int type = (int) it->second.type;
        if (err = linear_type_error(base, it->second.type, rows, cols); !err.empty()) return false;
        const TensorInfo* t = need(gg, base + ".weight", type, rows * cols, err);
        if (!t || (int64_t) t->shape[0] != cols) {
            if (err.empty()) err = "qwen35: " + base + ".weight has the wrong shape";
            return false;
        }
        l.type = type;
        l.rows = rows;
        l.cols = cols;
        l.w = upload(gg, *t, err);
        if (!l.w) return false;
        if (type == kTypeNvfp4Planes || type == kTypeF8) {
            auto sc = tensors_.find(base + ".scale");
            if (type == kTypeF8 && base == "output" && sc != tensors_.end() && (int64_t) sc->second.elements() == rows && rows > 1) {
                l.row_scales = floats(gg, base + ".scale", rows, err);
                return l.row_scales != nullptr;
            }
            l.scale = floats(gg, base + ".scale", 1, err);
            if (!l.scale) return false;
        }
        return true;
    }

    model::ModelDesc desc_;
    dense::ModelPtr model_;
    std::map<std::string, TensorInfo> tensors_;
    struct Block {
        uint8_t* base = nullptr;
        uint64_t size = 0, used = 0;
    };
    std::map<int, Block> blocks_;        // per CUDA device: its weights, one allocation
    size_t n_tensors_ = 0;
    uint64_t dev_bytes_ = 0;
    void* embd_ = nullptr;
    bool moe_ = false;                   // the pack is qwen35moe: routed-expert layers
    uint8_t* experts_dev_ = nullptr;     // every layer's routed experts (the drafter layer's after them)
    uint64_t layer_bytes_ = 0;           // one layer's
    std::unique_ptr<core::ExpertTierSpec> tier_spec_;   // the tier's spec, when the experts do not fit on the card
    int pack_fd_ = -1;          // the pack, held open for the tier's reads through the load plan
    core::LoadPlan plan_;                // the model's reads, for the start's one pass
    core::LoadPlan stage_plan_;          // the prompt split's, joined once its stage's memory is held
    core::LoadPlan* queue_to_ = &plan_;
    int plan_file_ = 0, stage_file_ = 0;
    int split_at_ = 0;                   // the first layer on the second card (0: no split)
    std::vector<uint64_t> split_need_;   // the split's bytes on each card, as the cut counted them
    std::vector<int> bounds_;            // 0 .. n_layers when three or more cards run layers (empty: one card, or two)
    uint64_t peer_bytes_ = 0;            // the weights there
    core::PromptStage stage_;         // the prompt split's stage (device -1: none)
    int stage_lo_ = 0;                // its first layer, as the share cut it
    // what the hooks read while a start plans its cards
    const GgufFile* gg_ = nullptr;
    const dense::Geometry* geo_ = nullptr;
    const dense::Options* opt_ = nullptr;
    const dense::BlockDrafter* bd_ = nullptr;
    const model::LoadRequest* req_ = nullptr;
};

class Adapter final : public model::ModelAdapter {
public:

public:
    explicit Adapter(bool moe) : moe_(moe) {}
    const char* arch() const override { return moe_ ? "qwen35moe" : "qwen35"; }
    std::string validate(const GgufFile& g) const override { return validate_meta(g); }
    model::ModelDesc describe(const GgufFile& g) const override { return describe_meta(g); }

    std::unique_ptr<model::LoadedModel> make_model() const override { return std::make_unique<Loaded>(); }

    model::TokenizerSpec tokenizer_spec() const override { return {"tokenizer.ggml.tokens", "qwen"}; }
    PreTokenizer pretokenizer() const override { return {"qwen35", program::tokenizer::pretok_qwen35}; }
    model::TokenNames token_names() const override { return program::qwen_token_names(); }
    program::grammar::ToolForm tool_form() const override { return program::qwen_tool_form(); }
    // with the KV pool the slots are state slots, as many as kMaxRunning, their windows packed into batch windows of
    // kBatch rows
    int max_slots() const override { return kMaxRunning; }
    int quality_window() const override { return 0; }
    // the slots cost their recurrent state alone while every cell backs from the KV pool (not with --kv-resident, nor on a
    // layer split, whose later layers' cells sit on the cards that hold them)
    int pool_slots(const program::CommonOptions& o) const override {
        const size_t b = o.gpu_mode.find_first_not_of(" \t"), e = o.gpu_mode.find_last_not_of(" \t");
        const bool split = b != std::string::npos && o.gpu_mode.compare(b, e - b + 1, "split") == 0;   // (--gpu-mode, as given)
        return o.kv_pool && o.kv_resident == 0 && !split ? kMaxRunning : 1;
    }
    // with a second card (a peer's prompt split or a layer split) a prompt reads alone (dense prefill_window_rows)
    bool reads_beside(const program::CommonOptions& o) const override { return o.gpu_mode.find_first_not_of(" \t") == std::string::npos; }
    program::GpuModes gpu_modes() const override { return {2, 8, 0}; }   // peer: one prompt stage; split: up to 8 cards

    bool parse_flag(const std::string& a, model::FlagArgs& args, program::CommonOptions& o, int& code) const override {
        (void) code;
        if (model::parse_rope_flag(a, args, o.rope)) {}
        else if (a == "--spec") { o.spec = std::atoi(args.next("--spec")); o.spec_given = true; }
        else if (a == "--kv") o.kv = args.next("--kv");
        else if (a == "--kv-resident") o.kv_resident = std::atoll(args.next("--kv-resident"));
        else if (a == "--suffix-draft") o.suffix_draft = std::max(0, std::atoi(args.next("--suffix-draft")));
        else if (a == "--draft-log") basalt::core::diagnostics().draft_log = args.next("--draft-log");
        else if (a == "--diag-tree-verify") basalt::core::diagnostics().exp["dense-tree-check"] = 1.0;
        else return false;
        return true;
    }

    // the pack's drafter runs in windows of up to 16 unless --spec says otherwise (0 or 1: plain decode)
    int planned_spec(const program::CommonOptions& o) const override {
        if (o.spec_given) return o.spec >= 2 ? o.spec : 0;
        return has_drafter(o.model) ? default_spec() : 0;
    }

    std::optional<int> finish_flags(program::CommonOptions& o) const override {
        if (!o.kv.empty() && o.kv != "fp16" && o.kv != "int8" && o.kv != "nvfp4" && o.kv != "k8v5") {
            basalt::log::error("basalt qwen35", "--kv %s: fp16 (the default), int8, nvfp4 or k8v5", o.kv.c_str());
            return 2;
        }
        if ((o.kv == "nvfp4" || o.kv == "k8v5") && o.kv_resident > 0) {
            basalt::log::error("basalt qwen35", "--kv %s keeps every cell on the card: leave --kv-resident off", o.kv.c_str());
            return 2;
        }
        if (const auto code = model::check_rope_flags(o.rope, "basalt qwen35")) return code;
        if (o.kv_resident < 0) {
            basalt::log::error("basalt qwen35", "--kv-resident %lld: cells per attention layer kept in VRAM, or 0 (all)",
                               (long long) o.kv_resident);
            return 2;
        }
        int spec_limit = 16;
        if (o.spec_given && o.spec > 16 && !moe_) {
            core::ModelFile file;
            std::string err;
            if (file.open(o.model, err) && file.load_meta(err)) {
                const core::Json* tensors = file.meta().get("tensors");
                if (tensors && tensors->get("dflash.selector.unary_scale")) spec_limit = 32;
            }
        }
        if (o.spec_given && (o.spec < 0 || o.spec > spec_limit)) {
            basalt::log::error("basalt qwen35", "--spec %d: 0 (off) to %d", o.spec, spec_limit);
            return 2;
        }
        if (!o.spec_given) o.spec = has_drafter(o.model) ? default_spec() : 0;
        if (o.spec >= 2 && !has_drafter(o.model)) {
            basalt::log::warn("basalt qwen35", "--spec %d off: the pack has no drafter layer", o.spec);
            o.spec = 0;
        }
        return std::nullopt;
    }

private:
    static constexpr int kMaxRunning = 64;
    // a routed-expert layer reads a different expert set for each row of a window, so its best window is shorter
    int default_spec() const { return moe_ ? 8 : 16; }
    static bool has_drafter(const std::string& path) {
        core::ModelFile file;
        std::string err;
        if (path.empty() || !file.open(path, err) || !file.load_meta(err)) return false;
        const core::Json* t = file.meta().get("tensors");
        return t != nullptr && (t->get("mtp.fc.weight") != nullptr || t->get("dflash.fc.0.weight") != nullptr);
    }
    const char* model_name(const core::Json&) const override { return moe_ ? "Qwen3.6-35B-A3B" : "Qwen3.8-27B"; }
    bool moe_;
};

}  // namespace

std::unique_ptr<model::ModelAdapter> make_adapter() { return std::make_unique<Adapter>(false); }
std::unique_ptr<model::ModelAdapter> make_moe_adapter() { return std::make_unique<Adapter>(true); }

}  // namespace basalt::models::qwen35

// The routed-expert variant is the same adapter and layers with a routed-expert FFN, so it is registered from this library
// as its own architecture id; the composition root finds it as basalt::models::qwen35moe::make_adapter().
namespace basalt::models::qwen35moe {
std::unique_ptr<model::ModelAdapter> make_adapter() { return qwen35::make_moe_adapter(); }
}  // namespace basalt::models::qwen35moe
