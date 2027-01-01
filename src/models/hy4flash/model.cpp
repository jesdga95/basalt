// src/models/hy4flash/model.cpp - loads a Hy4-flash pack: the dense tensors to the main card, the embedding to host memory,
// the routed experts to RAM.
#include "basalt/models/vram_reserve.hpp"
#include "basalt/platform/clock.hpp"
#include "basalt/program/flag_rules.hpp"
#include "basalt/core/gpu_mem_info.hpp"
#include "models/hy4flash/model.hpp"

#include "basalt/prefill/moe_stq.hpp"

#include "basalt/artifact/dequant.hpp"
#include "basalt/artifact/gguf_reader.hpp"
#include "basalt/ggml/ggml.h"
#include "basalt/core/device_copy.hpp"
#include "basalt/core/loader.hpp"
#include "basalt/core/on_device.hpp"
#include "basalt/core/vmm.hpp"
#include "basalt/kernels/window_gemm.hpp"
#include "basalt/log.hpp"
#include "basalt/model/pack_json.hpp"
#include "basalt/prefill/moe_mmq.hpp"
#include "basalt/prefill/moe_mxfp8.hpp"
#include "basalt/kernels/cpu/exl3_cpu.hpp"
#include "basalt/kernels/cpu/pool.hpp"
#include "basalt/kernels/exl3_kernels.hpp"
#include "basalt/kernels/iq_kernels.hpp"
#include "basalt/platform/file.hpp"
#include "basalt/platform/memory.hpp"
#include "models/hy4flash/context_policy.hpp"
#include "models/hy4flash/places.hpp"
#include "models/hy4flash/session_bufs.hpp"

#include <cuda_runtime.h>

#include <algorithm>
#include <cstring>
#include <iterator>
#include <numeric>
#include <set>
#include <string_view>

namespace basalt::models::hy4flash {
#include "model_layout_helpers.inc"

bool Hy4Model::split_place(const model::SplitCut& cut, const std::vector<int>& devices, std::string& err) {
    const Geometry& g = pack_.geo;
    int cut_l = cut.first[1];
    if (cut_l <= g.n_dense) {   // card 0 keeps a layer its tier can serve its experts from
        cut_l = g.n_dense + 1;
        basalt::log::info("basalt hy4flash", "layer split: the cut moved to layer %d, so the first card holds an expert layer", cut_l);
    }
    if (req_ && req_->draft) {   // the drafter reads its target layers' caches and selections, which stand on its own card
        std::vector<int> kv, ix;
        if (!dfly_target_layers(pack_, kv, ix, err)) return false;
        int lo = g.n_layers;
        for (int l : kv) lo = std::min(lo, l);
        for (int l : ix) lo = std::min(lo, l);
        if (lo < cut_l) {
            err = "gpu-mode split: the drafter reads target layer " + std::to_string(lo) + ", which its card does not run; "
                  "cut the model at layer " + std::to_string(lo) + " or before, with --diag-gpu-cut (or use --spec 0)";
            return false;
        }
    }
    cut_ = cut_l;
    second_ = devices[1];
    if (cut_l >= g.n_layers) {   // a card that runs no layer is not a split (and its tier would divide by a zero layer count)
        err = "gpu-mode split: the cut leaves the second card no layer (layer " + std::to_string(cut_l) + " of " +
              std::to_string(g.n_layers) + ")";
        return false;
    }
    if (cut_l != cut.first[1] && !split_spec_.layer.empty()) {   // the driver approved the cut before the clamp: re-count this one
        uint64_t need[2] = {split_spec_.fixed.empty() ? 0 : split_spec_.fixed[0],
                            split_spec_.fixed.size() < 2 ? 0 : split_spec_.fixed[1]};
        for (int l = 0; l < g.n_layers; ++l) need[l >= cut_l] += split_spec_.layer[(size_t) l];
        for (int c = 0; c < 2; ++c)
            if (c < (int) split_room_.size() && need[c] > split_room_[c]) {
                err = "gpu-mode split: at the cut before layer " + std::to_string(cut_l) + ", card " + std::to_string(c) +
                      " holds " + model::gib(need[c]) + " and has only " + model::gib(split_room_[(size_t) c]);
                return false;
            }
        split_need_.assign(std::begin(need), std::end(need));   // the bytes as this cut counts them, not the driver's
    } else {
        split_need_ = cut.need;
    }
    tier_lo_[0] = g.n_dense;
    tier_n_[0] = cut_ - g.n_dense;
    tier_lo_[1] = std::max(cut_, g.n_dense);
    tier_n_[1] = g.n_layers - tier_lo_[1];
    basalt::log::info("basalt hy4flash", "layer split: layers 0..%d on CUDA%d, %d..%d with the head on CUDA%d", cut_ - 1, device_, cut_,
                      g.n_layers - 1, second_);
    return true;
}

std::string Hy4Model::split_part(size_t card) const {
    if (card >= split_need_.size()) return {};
    return "with their experts and caches (" + model::gib(split_need_[card]) + ")" + (card == 0 ? "" : ", head and drafter");
}

std::string Hy4Model::gpu_report(int card) const {
    if (card < 0) return {};
    if (cut_ > 0) return split_report((size_t) card);
    auto* p = peer();
    return p ? p->peer_report((size_t) card) : std::string();
}

program::VramReserve Hy4Model::vram_reserve() const {
    return program::resolve_vram_reserve(flags_.vram_reserve_given, flags_.vram_reserve_mib, models::default_vram_reserve_mib(models::kHy4flashReserve, cards()), 0);
}

model::Result Hy4Model::plan(const model::LoadRequest& req, core::LoadPlan& reads,
                             std::vector<std::unique_ptr<model::ModelSession>>& sessions) {
    if (req.paths.empty()) return {model::Status::Error, "hy4flash: no model path"};
    if (!req.ple_io.empty() && req.ple_io != "direct" && req.ple_io != "ram")
        return {model::Status::Error, "hy4flash: --ple-io " + req.ple_io + ": direct or ram"};
    std::string err;
    const std::string& path = req.paths.front();
    if (!open_pack(path, pack_, err)) return {model::Status::Error, "hy4flash: " + err};
    cudaGetDevice(&device_);
    const Geometry& g = pack_.geo;
    tier_lo_ = {g.n_dense, g.n_dense};
    tier_n_ = {g.n_layers - g.n_dense, g.n_layers - g.n_dense};
    desc_.arch = "hy4flash";
    desc_.n_layers = g.n_layers;
    desc_.n_embd = g.n_embd;
    desc_.n_vocab = g.n_vocab;
    desc_.n_expert = g.n_expert;
    desc_.n_expert_used = g.n_used;
    desc_.n_ff_exp = g.n_ff_exp;
    desc_.n_expert_shared = g.n_shared;
    desc_.context_length = g.context_length;
    // the grouped kernels take every layer's routed pair (and every per-expert pair in a v8 pack): refuse unsupported at load
    auto check_pair = [&](int l, int gu_t, int d_t, uint64_t want_bytes, int expert_idx) -> bool {
        const bool exl3 = is_exl3_type(gu_t);
        if (!(exl3 ? kernels::exl3_expert_supported(gu_t, d_t, g.n_latent, g.n_ff_exp)
                   : kernels::native_expert_supported(gu_t, d_t, g.n_latent, g.n_ff_exp))) {
            err = "layer " + std::to_string(l) +
                  (expert_idx >= 0 ? (" expert " + std::to_string(expert_idx)) : "") +
                  ": no grouped expert kernels for gate/up " +
                  std::string(ggml_type_name((uint32_t) gu_t)) + " (" + std::to_string(gu_t) +
                  "), down " + std::string(ggml_type_name((uint32_t) d_t)) + " (" + std::to_string(d_t) + ")";
            return false;
        }
        const kernels::NativeExpertLayout L = kernels::native_expert_layout(gu_t, d_t, g.n_latent, g.n_ff_exp);
        if (want_bytes > 0 && L.bytes != want_bytes) {
            err = "layer " + std::to_string(l) +
                  (expert_idx >= 0 ? (" expert " + std::to_string(expert_idx)) : "") +
                  ": expert blob size " + std::to_string(want_bytes) + " does not match layout " + std::to_string(L.bytes);
            return false;
        }
        return true;
    };
    bool has_exl3 = false;
    for (int l = 0; l < g.n_layers; ++l) {
        const ExpertLayer& e = pack_.experts[(size_t) l];
        if (e.present) {
            if (e.has_per_expert()) {
                // v8: a layer runs one path. Its experts are all EXL3/STQ (the grouped dispatch and the prompt
                // dequant take each expert's own rate) or all plain quant types sharing the layer line's pair
                // (every uniform launch and the MMQ prompt path read the layer-level types).
                const bool fam0 = is_exl3_type(e.gu_type_of(0));
                const bool pair0 = kernels::cpu::stq_pair_supported(e.gu_type_of(0));
                if (is_exl3_type(e.gu_type) != fam0 || is_exl3_type(e.d_type) != fam0 ||
                    (fam0 && (kernels::cpu::stq_pair_supported(e.gu_type) != pair0 ||
                              kernels::cpu::stq_pair_supported(e.d_type) != pair0)))
                    return {model::Status::Error, "hy4flash: layer " + std::to_string(l) +
                                             " layer-line types do not match its per-expert codebook family"};
                std::set<int> gu_types, d_types;
                for (int ex = 0; ex < g.n_expert; ++ex) {
                    gu_types.insert(e.gu_type_of(ex));
                    d_types.insert(e.d_type_of(ex));
                    if (!check_pair(l, e.gu_type_of(ex), e.d_type_of(ex), e.blob_size(ex), ex))
                        return {model::Status::Error, "hy4flash: " + err};
                    if (is_exl3_type(e.gu_type_of(ex)) != fam0)
                        return {model::Status::Error, "hy4flash: layer " + std::to_string(l) +
                                                 " mixes EXL3/STQ and plain experts (one layer runs one family)"};
                    if (fam0 && kernels::cpu::stq_pair_supported(e.gu_type_of(ex)) != pair0)
                        return {model::Status::Error, "hy4flash: layer " + std::to_string(l) +
                                                 " mixes EXL3-mul1 and STQ-PAIR1 experts (one layer runs one codebook)"};
                    if (!fam0 && (e.gu_type_of(ex) != e.gu_type || e.d_type_of(ex) != e.d_type))
                        return {model::Status::Error, "hy4flash: layer " + std::to_string(l) + " expert " + std::to_string(ex) +
                                                 "'s types differ from the layer line, which the prompt path reads"};
                    if (!fam0 && e.blob_size(ex) != e.blob_bytes)
                        // the MMQ prompt products step expert to expert at the layer's stride: a plain layer's experts must
                        // all fill the layer's slot exactly
                        return {model::Status::Error, "hy4flash: layer " + std::to_string(l) + " expert " + std::to_string(ex) +
                                                  "'s blob is smaller than the layer's slot, which the prompt path strides by"};
                }
                // the v8 grouped dispatch keeps one bucket per distinct rate in fixed-size arrays (session's
                // kStqMaxBuckets == kExl3MaxRateBuckets): covers all 11 EXL3 and 36 W16/sub-24/W18 PAIR1 rates
                if (fam0 && (gu_types.size() > (size_t) kernels::cpu::kExl3MaxRateBuckets ||
                             d_types.size() > (size_t) kernels::cpu::kExl3MaxRateBuckets))
                    return {model::Status::Error, "hy4flash: layer " + std::to_string(l) +
                                                  " mixes more expert rates than the grouped kernel runs"};
            } else if (!check_pair(l, e.gu_type, e.d_type, e.blob_bytes, -1)) {
                return {model::Status::Error, "hy4flash: " + err};
            }
            has_exl3 = has_exl3 || layer_is_exl3(e);
        }
        desc_.expert_gate_up_type.push_back(e.gu_type);
        desc_.expert_down_type.push_back(e.d_type);
    }
    stq_pack_ = has_exl3;
    diag_dump_ = req.diag_dump;
    if (!diag_dump_.empty()) basalt::log::info("basalt hy4flash", "--diag-dump: each layer's streams to %s", diag_dump_.c_str());

    fd_ = platform::open_fd_utf8(path);
    if (fd_ < 0) return {model::Status::Error, "hy4flash: cannot open " + path};
    const int file = reads.file_fd(fd_);
    kv_row_ = kv_row_format(req.kv);
    kv_host_vmm_ = req.kv_host_vmm && core::vmm::host_granularity() > 0;
    if (req.kv_host_vmm && !kv_host_vmm_)
        basalt::log::warn("basalt hy4flash", "--kv-resident host requested, but host NUMA VMM is unavailable; using VRAM KV cells");
    exl3_mxfp8_prompt_ = req.exl3_mxfp8_prompt;
    if (exl3_mxfp8_prompt_ && g.n_latent != g.n_ff_exp)
        return {model::Status::Error, "hy4flash: --exl3-mxfp8-prompt needs n_latent == n_ff_exp (this pack has n_latent " +
                                      std::to_string(g.n_latent) + ", n_ff_exp " + std::to_string(g.n_ff_exp) + ")"};
    diag_rows_ = req.diag_rows;
    if (!req.adapters.empty()) {
        if (!bank_.read(places(), req.adapters, err)) return {model::Status::Error, "hy4flash: " + err};
        pack_.geo.adapter_rank = std::max(1, bank_.max_rank());
    }
    // gpu-mode split: the layer split cut before any tensor is placed, so every allocation below knows its card
    req_ = &req;
    if (req.gpus.mode == program::GpuMode::Split && req.gpus.cards.size() >= 2) {
        if (req.expert_cache > 0) {
            req_ = nullptr;
            return {model::Status::Error, "hy4flash: gpu-mode split does not run --expert-cache (both cards would cap their tiers)"};
        }
    }
    const bool split_ok = split_open(req.gpus, err);
    req_ = nullptr;   // the request is the caller's: only the hooks above read it, through this pointer
    if (!split_ok) return {model::Status::Error, "hy4flash: " + err};

    uint64_t dense = 0;
    for (const auto& [name, t] : pack_.tensors) {
        if (name == "token_embd.weight") {
            const uint64_t row_bytes = t.type == kTypeBF16 ? (uint64_t) g.n_embd * 2
                                     : t.type == kTypeQ8_0 ? ((uint64_t) g.n_embd / 32) * 34 : 0;
            const uint64_t need_bytes = (uint64_t) g.n_vocab * row_bytes;
            if (row_bytes == 0 || t.shape.size() != 2 || t.shape[0] != (uint64_t) g.n_embd ||
                t.shape[1] < (uint64_t) g.n_vocab || t.bytes < need_bytes) {
                return {model::Status::Error, "hy4flash: token_embd.weight is not Q8_0 or BF16 [n_embd][vocab]"};
            }
            embd_type_ = t.type;
            embd_.resize(t.bytes);
            core::LoadItem it;
            it.file = file;
            it.off = t.offset;
            it.bytes = t.bytes;
            it.host = embd_.data();
            reads.add(it);
            continue;
        }
        if (name == "per_layer_token_embd.weight") continue;
        DevTensor d;
        d.type = t.type;
        d.bytes = t.bytes;
        d.shape = t.shape;
        // dense EXL3 (mul1) projections of a hybrid pack: type 224 + k2, blob [trellis output-major | suh | svh];
        // inputs are whole 128-value blocks, outputs a multiple of 64 (a 64-row tail is stored at 128 rows: the blob
        // covers dense_exl3_rows_padded(shape[1]) rows, e.g. attn_kv_a_mqa 576 -> 640)
        if (t.type >= kernels::kDenseExl3TypeBase && t.type <= kernels::kDenseExl3TypeBase + 16) {
            const int k2 = kernels::dense_exl3_k2(t.type);
            const int64_t k_in = t.shape.size() == 2 ? (int64_t) t.shape[0] : 0;
            const int64_t rows = t.shape.size() == 2 ? (int64_t) t.shape[1] : 0;
            if (!k2 || t.shape.size() != 2 || k_in <= 0 || rows <= 0 || k_in % kernels::cpu::kExl3Had || rows % 64 ||
                t.bytes != kernels::dense_exl3_blob_bytes(k_in, kernels::dense_exl3_rows_padded(rows), k2))
                return {model::Status::Error, "hy4flash: dense EXL3 tensor " + name + " is not a type 224+k2 blob of"
                        " 128-input blocks and 64-output blocks with a matching size"};
            d.exl3_k2 = k2;
        }
        // the output head: the pack's BF16 rows rounded to Q8_0 as they load, read by the target and the drafts alike
        const bool head_q8 = name == "output.weight";
        if (head_q8) {
            if (t.type != kTypeBF16 || t.shape.size() != 2 || t.shape[0] % 32 != 0)
                return {model::Status::Error, "hy4flash: output.weight is not BF16 rows of whole Q8_0 blocks"};
            d.type = kTypeQ8_0;
            d.bytes = t.shape[0] * t.shape[1] / 32 * 34;
        }
        // The router's weights are BF16 in the checkpoint and F32 in the pack (low 16 bits are zero): load as BF16
        // (exact bit-for-bit logits, 123 MiB VRAM saved -> ~32 more expert slots on GPU 0, half router traffic).
        const bool router_bf16 = t.type == kTypeF32 && name.size() > kRouterSuffix.size() &&
                                 name.compare(name.size() - kRouterSuffix.size(), kRouterSuffix.size(), kRouterSuffix) == 0;
        if (router_bf16) {
            d.type = kTypeBF16;
            d.bytes = t.bytes / 2;
        }
        // the card of a split runs the tensor's layer (the global tensors and the head ride with the head card)
        const int tl = model::pack_json::tensor_layer(name);
        d.device = card_device(tl >= 0 ? card_of(tl) : head_card());
        OnDevice here(d.device);
        // the prompt products (MMQ) read the last row of a matrix whose rows are not a multiple of 256 values on to the next
        // multiple: zeros past the end, so the read stays inside the allocation wherever it lies
        const uint64_t past = !t.shape.empty() && prefill::mmq::supported(d.type) ? prefill::mmq::read_past_bytes(d.type, (int64_t) t.shape[0]) : 0;
        if (cudaMalloc(&d.ptr, d.bytes + past) != cudaSuccess) return {model::Status::Error, "hy4flash: out of device memory loading " + name};
        if (past > 0 && cudaMemset((uint8_t*) d.ptr + d.bytes, 0, past) != cudaSuccess) {
            cudaFree(d.ptr);
            return {model::Status::Error, "hy4flash: cannot clear the tail of " + name};
        }
        core::LoadItem it;
        it.file = file;
        it.off = t.offset;
        it.bytes = t.bytes;
        it.dev = d.ptr;
        it.device = d.device;
        if (head_q8) it.conv = core::Conv::Bf16ToQ8_0;
        if (router_bf16) it.conv = core::Conv::Bf16High;
        reads.add(it);
        dense += d.bytes;
        dev_.emplace(name, std::move(d));
    }
    // DFLY HOOK: the drafter's weights, with the dense ones so the context is sized after them (no pack drafter, or --spec 0: none)
    spec_ = req.spec;
    if (req.draft)
        if (model::Result r = dfly_plan(pack_, reads, file, card_device(head_card()), dfly_); !r.ok()) return r;
    for (int c = 0; adapters() != nullptr && c < cards(); ++c) {
        OnDevice here(card_device(c));
        if (!bank_.upload(err) || !bank_.holds(0, g.n_layers, false, err))
            return {model::Status::Error, "hy4flash: " + err};
    }
    if (dfly_) {
        const DevTensor* out_w = tensor("output.weight");
        if (!out_w || !out_w->ptr) return {model::Status::Error, "hy4flash: pack has no output.weight tensor"};
        dfly_->head_q8 = out_w->ptr;   // the drafts read the target's own Q8_0 head
    }
    // [vision] the image encoder staged before the context and the tier are sized: it holds no VRAM afterwards
    if (req.vision) {
        if (!vis_.stage(pack_.vision, g.n_embd, err)) return {model::Status::Error, "hy4flash: vision: " + err};
        basalt::log::info("basalt hy4flash", "image encoder staged: %.0f MiB of weights in pinned memory, an image borrows the "
                          "expert tier's slots while it is read", (double) vis_.weights_bytes() / 1048576.0);
    }
    // the Engram table before the context and the tier are sized: under --ple-io ram its RAM is taken and held here,
    // and its bytes are a part of the start's one pass
    if (pack_.engram.present) {
        engram_ = std::make_unique<ngram::PleReader>();
        const EngramInfo& e = pack_.engram;
        if (req.ple_io == "ram") {
            if (!engram_ram_.open(path, e.file_offset, e.rows * (uint64_t) e.row_bytes, core::RamTable::kNgramPart, reads, err) ||
                !engram_->open_ram(engram_ram_.data(), e.rows, err, e.row_bytes))
                return {model::Status::Error, "hy4flash: " + err};
        } else if (!engram_->open(path, e.file_offset, e.rows, 256, 1 << 20, err, e.row_bytes)) {
            return {model::Status::Error, "hy4flash: " + err};
        }
    }
    // the context: refused when its caches would take more than half of what the weights leave; with a split, per card, and
    // the run takes what both cards agree on (--diag-gpu-same puts both parts on one card, which sizes as a single card does)
    {
        const int64_t want = req.max_context > 0 ? req.max_context : kDefaultContext;
        if (cards() == 2 && !req.gpus.diag_same) {
            int64_t least = 0;
            for (int c = 0; c < 2; ++c) {
                int sparse = 0;
                for (int l = 0; l < g.n_layers; ++l)
                    if (card_of(l) == c && !g.swa[(size_t) l]) ++sparse;
                OnDevice here(card_device(c));
                size_t free_b = 0, total_b = 0;
                basalt::core::gpu_mem_info(&free_b, &total_b);
                const ctxp::Plan p = ctxp::plan_context(want, g.context_length, free_b, sparse, kv_row_, kv_host_vmm_);
                if (!p.error.empty())
                    return {model::Status::Error, "hy4flash: card " + std::to_string(c) + ": " + p.error};
                least = least == 0 ? p.context : std::min(least, p.context);
            }
            ctx_ = least;
        } else {
            size_t free_b = 0, total_b = 0;
            basalt::core::gpu_mem_info(&free_b, &total_b);
            int sparse = 0;
            for (int l = 0; l < g.n_layers; ++l) sparse += !g.swa[(size_t) l];
            const ctxp::Plan p = ctxp::plan_context(want, g.context_length, free_b, sparse, kv_row_, kv_host_vmm_);
            if (!p.error.empty()) return {model::Status::Error, "hy4flash: " + p.error};
            ctx_ = p.context;
        }
    }
    if (kv_host_vmm_) {
        const uint64_t kv_host = kv_host_bytes_for(-1);
        reads.planned_ram_bytes += kv_host;
        basalt::log::info("basalt hy4flash",
                          "--kv-resident host: sparse latent KV rows backed in host NUMA VMM (%.2f GiB at %lld ctx; pooled indexer keys and SWA rings in VRAM)",
                          (double) kv_host / (double) kGiB, (long long) ctx_);
    }
    basalt::log::info("basalt hy4flash", "%zu dense tensors, %.2f GiB on the GPU", dev_.size(), (double) dense / (double) kGiB);

    // the sessions first, then the expert tier, sized from what they leave and opened by the first session; its reads are
    // queued in the start's plan
    flags_ = req;
    path_ = path;
    gpus_ = req.gpus;
    planning_ = &reads;
    model::Result r;
    {
        std::unique_ptr<model::ModelSession> s = make_session(*this, err);
        if (!s) r = {model::Status::Error, "hy4flash: " + err};
        else sessions.push_back(std::move(s));
    }
    // each card's KV pool: what the weights and the first session leave above the reserve, the kernel modules' and graphs'
    // room and a prompt chunk's buffers, which holds a whole-context conversation; the expert tier, sized next, gives its
    // copies way to the caches as they grow (a session's own memory is reserved address space until it backs a position)
    const auto card_free = [&](int c, uint64_t& free_b) {
        OnDevice here(card_device(c));
        size_t f = 0, t = 0;
        if (basalt::core::gpu_mem_info(&f, &t) != cudaSuccess) {
            r = {model::Status::Error, "hy4flash: cannot query the free device memory"};
            return false;
        }
        free_b = f;
        return true;
    };
    if (r.ok()) program::log_vram_reserve("basalt hy4flash", vram_reserve());
    for (int c = 0; r.ok() && c < cards(); ++c) {
        uint64_t free_b = 0;
        if (!card_free(c, free_b)) break;
        const uint64_t keep = ((uint64_t) vram_reserve().mib << 20) + kPoolKeep;
        kv_pool_[(size_t) c].pool.set_budget(free_b > keep ? free_b - keep : 0);
    }
    // --kv-pool full|N: each card's floor is held now, before the expert tier takes what the card has left
    // (a floor that does not fit is refused once the slots are made, with the count of tokens every card fits)
    for (int c = 0; r.ok() && c < cards() && req.kv_floor != 0; ++c) {
        OnDevice here(card_device(c));
        std::string e;
        if (!core::hold_kv_floor(kv_pool_[(size_t) c], req.kv_floor, kv_floor_shape(c), kv_pool_[(size_t) c].pool.budget(), e, true))
            r = {model::Status::Error, e};
    }
    const auto check_floors = [&] {
        std::vector<core::KvFloorCheck> floors;
        for (int c = 0; c < cards(); ++c) floors.push_back({&kv_pool_[(size_t) c], 0});
        if (std::string e; !core::check_kv_floors(floors, e)) r = {model::Status::Error, e};
    };
    // one slot: no slot's buffers come out of the budgets later, so the floors are checked before the tier opens
    if (r.ok() && req.sessions <= 1) check_floors();
    if (r.ok()) r = sessions.front()->prepare();
    // the slots beside the first, once the tier is placed: the start's placement is the one-slot placement, and what they
    // take now comes out of the pools' budget
    for (int i = 1; r.ok() && i < std::max(req.sessions, 1); ++i) {
        std::unique_ptr<model::ModelSession> s = make_session(*this, err);
        if (!s) r = {model::Status::Error, "hy4flash: " + err};
        else sessions.push_back(std::move(s));
    }
    for (int c = 0; r.ok() && c < cards() && sessions.size() > 1; ++c) {
        core::KvPool& p = kv_pool_[(size_t) c].pool;
        const uint64_t took = (uint64_t) (sessions.size() - 1) * slot_buffer_bytes(c);
        p.set_budget(p.budget() > took ? p.budget() - took : 0);
    }
    if (r.ok() && sessions.size() > 1) check_floors();
    batch_.set_slots((int) sessions.size());
    planning_ = nullptr;
    return r;
}

model::Result Hy4Model::attach(const model::LoadRequest&, std::vector<std::unique_ptr<model::ModelSession>>&) {
    const core::OnDevice on(device_);
    std::string err;
    {   // Repack eligible 2D Q8_0 dense projections in-place to wgemm::q8_planes (0 extra persistent VRAM) for
        // native_q8_planes_mmvq in decode and prefill::q8 INT8 tensor-core GEMM in prompt chunks.
        auto ends_with = [](const std::string& s, std::string_view suf) {
            return s.size() >= suf.size() && s.compare(s.size() - suf.size(), suf.size(), suf) == 0;
        };
        auto eligible = [&](const std::string& name, const DevTensor& d) -> bool {
            if (d.q8_planes || d.type != kTypeQ8_0 || !d.ptr || d.shape.size() != 2) return false;
            if (name == "output.weight" || ends_with(name, "attn_k_b.weight") || ends_with(name, "attn_v_b.weight"))
                return false;
            const uint64_t n_in = d.shape[0], n_out = d.shape[1];
            return n_in >= 256 && (n_in % 256) == 0 && n_out >= 2 && (n_out % 2) == 0 &&
                   d.bytes == n_out * (n_in / 32) * 34;
        };
        for (int c = 0; c < cards(); ++c) {
            const int dev_id = card_device(c);
            uint64_t max_b = 0;
            for (const auto& [name, d] : dev_)
                if (d.device == dev_id && eligible(name, d)) max_b = std::max(max_b, d.bytes);
            if (max_b == 0) continue;
            OnDevice here(dev_id);
            void* tmp = nullptr;
            if (cudaMalloc(&tmp, (size_t) max_b) != cudaSuccess) {
                cudaGetLastError();
                return {model::Status::Error, "hy4flash: out of device memory converting Q8_0 projections to planes"};
            }
            auto pack_pair = [&](const std::string& na, const std::string& nb) -> model::Result {
                auto ia = dev_.find(na), ib = dev_.find(nb);
                if (ia == dev_.end() || ib == dev_.end()) return {};
                DevTensor& a = ia->second;
                DevTensor& b = ib->second;
                if (a.device != dev_id || b.device != dev_id || !eligible(na, a) || !eligible(nb, b) ||
                    a.shape[0] != b.shape[0])
                    return {};
                const int64_t n_in = (int64_t) a.shape[0], n_a = (int64_t) a.shape[1], n_b = (int64_t) b.shape[1];
                const int64_t total = n_a + n_b;
                const size_t codes_a = (size_t) n_a * (size_t) n_in, codes_b = (size_t) n_b * (size_t) n_in;
                const size_t sc_a = (size_t) n_a * (size_t) (n_in / 32) * 2, sc_b = (size_t) n_b * (size_t) (n_in / 32) * 2;
                void* packed = nullptr;
                if (cudaMalloc(&packed, (size_t) (a.bytes + b.bytes)) != cudaSuccess) {
                    cudaGetLastError();
                    return {};   // fall back to standalone in-place conversion on tight VRAM
                }
                auto* dst = static_cast<uint8_t*>(packed);
                auto* src = static_cast<const uint8_t*>(tmp);
                kernels::wgemm::q8_planes(a.ptr, n_a, n_in, tmp, nullptr);
                bool ok = basalt::core::device_copy(dst, src, codes_a, cudaMemcpyDeviceToDevice) == cudaSuccess &&
                          basalt::core::device_copy(dst + codes_a + codes_b, src + codes_a, sc_a, cudaMemcpyDeviceToDevice) == cudaSuccess;
                if (ok) {
                    kernels::wgemm::q8_planes(b.ptr, n_b, n_in, tmp, nullptr);
                    ok = basalt::core::device_copy(dst + codes_a, src, codes_b, cudaMemcpyDeviceToDevice) == cudaSuccess &&
                         basalt::core::device_copy(dst + codes_a + codes_b + sc_a, src + codes_b, sc_b, cudaMemcpyDeviceToDevice) == cudaSuccess;
                }
                if (!ok) {
                    cudaFree(packed);
                    return {model::Status::Error, "hy4flash: device copy failed packing " + na + " + " + nb};
                }
                cudaDeviceSynchronize();
                cudaFree(a.ptr);
                cudaFree(b.ptr);
                a.ptr = dst;
                a.q8_planes = true;
                a.q8_planes_base = packed;
                a.q8_planes_scales = reinterpret_cast<const uint16_t*>(dst + codes_a + codes_b);
                a.q8_planes_row0 = 0;
                a.q8_planes_total = (int) total;
                b.ptr = dst + codes_a;
                b.q8_planes = true;
                b.q8_planes_base = packed;
                b.q8_planes_scales = reinterpret_cast<const uint16_t*>(dst + codes_a + codes_b + sc_a);
                b.q8_planes_row0 = (int) n_a;
                b.q8_planes_total = (int) total;
                return {};
            };
            for (int l = 0; l < pack_.geo.n_layers; ++l) {
                const std::string p = "blk." + std::to_string(l) + ".";
                if (auto r = pack_pair(p + "attn_q_a.weight", p + "attn_kv_a_mqa.weight"); !r.ok()) {
                    cudaFree(tmp);
                    return r;
                }
                const auto [ga, ub] = l < pack_.geo.n_dense
                    ? std::pair<std::string, std::string>{p + "ffn_gate.weight", p + "ffn_up.weight"}
                    : std::pair<std::string, std::string>{p + "ffn_gate_shexp.weight", p + "ffn_up_shexp.weight"};
                if (auto r = pack_pair(ga, ub); !r.ok()) {
                    cudaFree(tmp);
                    return r;
                }
            }
            for (auto& [name, d] : dev_) {
                if (d.device != dev_id || !eligible(name, d)) continue;
                const int64_t n_in = (int64_t) d.shape[0], n_out = (int64_t) d.shape[1];
                kernels::wgemm::q8_planes(d.ptr, n_out, n_in, tmp, nullptr);
                if (basalt::core::device_copy(d.ptr, tmp, (size_t) d.bytes, cudaMemcpyDeviceToDevice) != cudaSuccess) {
                    cudaFree(tmp);
                    return {model::Status::Error, "hy4flash: device copy failed converting " + name + " to planes"};
                }
                d.q8_planes = true;
            }
            cudaDeviceSynchronize();
            cudaFree(tmp);
        }
    }
    for (size_t c = 0; c < shared_tier_.size(); ++c) {   // a tier reserves and backs its slots on the card that runs its layers
        if (!shared_tier_[c].tier) continue;
        OnDevice here(card_device((int) c));
        if (!shared_tier_[c].tier->attach(err)) return {model::Status::Error, "hy4flash: " + err};
    }
    if (dfly_) {   // the drafts' head screen, made from the head the reads placed
        OnDevice here(card_device(head_card()));
        if (!dfly_->pack_screen(nullptr, err)) return {model::Status::Error, "hy4flash: " + err};
    }
    return {};
}

model::PeerHooks* Hy4Model::peer() const { return cut_ > 0 ? nullptr : shared_tier_[0].tier.get(); }

}  // namespace basalt::models::hy4flash
