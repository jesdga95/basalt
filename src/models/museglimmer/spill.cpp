// src/models/museglimmer/spill.cpp - single-card pinned host-RAM offload planning, allocation and PCIe streaming.
#include "models/museglimmer/spill.hpp"

#include "models/museglimmer/drafter.hpp"
#include "models/museglimmer/model.hpp"

#include "basalt/core/alloc_granule.hpp"
#include "basalt/core/loader.hpp"
#include "basalt/core/vmm.hpp"
#include "basalt/kernels/nvfp4_planes.hpp"
#include "basalt/models/vram_reserve.hpp"
#include "basalt/program/flag_rules.hpp"

#include <cuda_runtime.h>

#include <algorithm>
#include <string>

namespace basalt::models::museglimmer {
namespace {

constexpr uint64_t kGiB = 1ull << 30;
constexpr uint64_t kMiB = 1ull << 20;
constexpr int kTypeBF16 = 30;
constexpr int kTypeNvfp4Planes = 45;

uint64_t align4k(uint64_t n) { return (n + 4095ull) & ~4095ull; }

}  // namespace

uint64_t gguf_layer_bytes(const Pack& pack, int l) {
    const std::string prefix = "blk." + std::to_string(l) + ".";
    uint64_t bytes = 0;
    for (const auto& m : gguf_projections(pack.geo))
        bytes += gguf_slot_bytes(pack.find(prefix + m.name + ".weight")->bytes);
    return bytes;
}

SpillLayout make_spill_layout(const Geometry& g) {
    namespace nvfp4p = basalt::kernels::nvfp4p;
    const int64_t E = g.n_embd, qd = (int64_t) g.n_head * g.hd, kd = (int64_t) g.n_kv * g.hd;
    const uint64_t b_qgkv = (uint64_t) nvfp4p::bytes(2 * qd + 2 * kd, E);
    const uint64_t b_o    = (uint64_t) nvfp4p::bytes(E, qd);
    const uint64_t b_gate = (uint64_t) nvfp4p::bytes(g.n_ff, E);
    const uint64_t b_up   = (uint64_t) nvfp4p::bytes(g.n_ff, E);
    const uint64_t b_down = (uint64_t) nvfp4p::bytes(E, g.n_ff);
    SpillLayout l;
    l.off_qgkv = 0;
    l.off_o    = align4k(l.off_qgkv + b_qgkv);
    l.off_gate = align4k(l.off_o + b_o);
    l.off_up   = align4k(l.off_gate + b_gate);
    l.off_down = align4k(l.off_up + b_up);
    l.stage_bytes = align4k(l.off_down + b_down);
    l.layer_vram_saved = core::cuda_malloc_bytes(l.stage_bytes);
    l.stage_vram_cost = 2 * core::cuda_malloc_bytes(l.stage_bytes);
    return l;
}

uint64_t full_card_weight_bytes(const Pack& pack, const model::LoadRequest& req, int64_t want) {
    const Geometry& g = pack.geo;
    uint64_t w = 0;
    if (pack.has_stq) {
        for (const auto& [name, t] : pack.tensors) {
            if (name.starts_with("dflash.") || name.starts_with("v.")) continue;
            if (t.type == kTypeBF16) {
                w += core::cuda_malloc_bytes(t.bytes * 2);
                continue;
            }
            if (name.ends_with(".ffn_up.input_scale")) continue;
            w += core::cuda_malloc_bytes(t.bytes);
        }
    } else {
        const SpillLayout lay = make_spill_layout(g);
        const auto gguf_count = std::count(g.gguf_layers.begin(), g.gguf_layers.end(), true);
        uint64_t raw = 0;
        for (int l = 0; l < g.n_layers; ++l)
            if (g.is_gguf(l)) raw += gguf_layer_bytes(pack, l);
        w = (uint64_t) (g.n_layers - gguf_count) * lay.layer_vram_saved + core::cuda_malloc_bytes(raw);
        for (const auto& [name, t] : pack.tensors) {
            if (name.starts_with("dflash.") || name.starts_with("v.")) continue;
            if (name.starts_with("blk.") && name.ends_with(".weight") && (t.type == kTypeNvfp4Planes || gguf_text_type(t.type))) continue;
            if (t.type == kTypeBF16) {
                w += core::cuda_malloc_bytes(t.bytes * 2);
                continue;
            }
            if (name.ends_with(".ffn_up.input_scale")) continue;
            w += core::cuda_malloc_bytes(t.bytes);
        }
    }
    if (req.draft) w += drafter_card_bytes(pack);
    w += core::cuda_malloc_bytes((uint64_t) rope_lo_floats(g.hd) * 4) +
         core::cuda_malloc_bytes((uint64_t) rope_hi_floats(g.hd, want) * 4);
    return w;
}

std::vector<int> interleaved_spill_order(int n_layers, int n_spill) {
    std::vector<int> order((size_t) std::max(n_layers, 0), -1);
    if (n_spill <= 0 || n_layers <= 0) return order;
    if (n_spill >= n_layers) {
        for (int i = 0; i < n_layers; ++i) order[(size_t) i] = i;
        return order;
    }
    for (int i = 0; i < n_spill; ++i) {
        const int l = (int) (((int64_t) (i + 1) * n_layers) / (n_spill + 1));
        order[(size_t) l] = i;
    }
    return order;
}

bool compute_spill_plan(const Pack& pack, const model::LoadRequest& req, uint64_t card_free, uint64_t host_avail,
                        int64_t want, KvType kv, SpillPlan& sp, SpillLayout& lay, std::string& err) {
    const Geometry& g = pack.geo;
    lay = make_spill_layout(g);
    sp = SpillPlan{};
    sp.layer_order.assign((size_t) g.n_layers, -1);
    if (pack.has_stq) return true;   // STQ_PAIR1 packs stay on the original per-tensor loader

    const bool drafter = req.draft && g.draft.layers > 0;
    const int nv_layers = g.n_layers - (int) std::count(g.gguf_layers.begin(), g.gguf_layers.end(), true);
    const uint64_t full_w = full_card_weight_bytes(pack, req, want);
    const TensorRef* te = pack.find("token_embd.weight");
    const uint64_t embd_raw = te ? te->bytes : 0;
    const uint64_t embd_vram = te ? core::cuda_malloc_bytes(te->bytes) : 0;
    const program::VramReserve reserve =
        program::resolve_vram_reserve(req.vram_reserve_given, req.vram_reserve_mib, models::kMuseglimmerReserve.mib, 0);
    const uint64_t vis_extra = vision_room(pack, req.vision, drafter);
    const uint64_t spare_vis = (uint64_t) reserve.mib * kMiB + vis_extra;
    const uint64_t n_sess = (uint64_t) std::max(req.sessions, 1);
    const uint64_t shared = shared_bytes(g, want, kv, (int) n_sess, drafter, pack.has_stq);
    const uint64_t conv = kSessionOwn + conv_bytes(g, want, kv, drafter);
    const uint64_t gran = core::vmm::supported() ? core::vmm::granularity() : 0;
    const core::KvFloorShape shape = kv_floor_shape(pack, kv, want, (int) n_sess, drafter, gran);
    const uint64_t attach_need = attach_bytes(pack, want, kv, (int) n_sess, drafter) + spare_vis + shape.plan.conv(want) + kSessionGraphs;
    const uint64_t non_weight = std::max(shared + spare_vis + conv, attach_need);
    constexpr uint64_t kSpillMargin = 96 * kMiB;

    if (full_w + non_weight > card_free) {
        sp.embd_host = (embd_raw > 0);
        sp.embd_vram_saved = sp.embd_host ? embd_vram : 0;
        const uint64_t after_embd = full_w - sp.embd_vram_saved + non_weight;
        int need_spill = 0;
        if (after_embd > card_free) {
            const uint64_t deficit = after_embd + lay.stage_vram_cost + kSpillMargin - card_free;
            need_spill = (int) ((deficit + lay.layer_vram_saved - 1) / lay.layer_vram_saved);
        }
        if (need_spill > nv_layers && !g.gguf_layers.empty()) {
            err = "museglimmer: GGUF layers and the requested context need " + std::to_string((after_embd + kMiB - 1) >> 20) +
                  " MiB with the embedding on host; " + std::to_string(card_free >> 20) +
                  " MiB free and too few NVFP4 layers to spill; lower --max-context";
            return false;
        }
        if (need_spill > g.n_layers) {
            err = "museglimmer: even offloading all " + std::to_string(g.n_layers) + " layers needs more VRAM than free (" +
                  std::to_string(card_free >> 20) + " MiB)";
            return false;
        }
        sp.n_spill = need_spill;
    }

    if (sp.n_spill > 0) {
        const auto order = interleaved_spill_order(nv_layers, sp.n_spill);
        for (int l = 0, nv = 0; l < g.n_layers; ++l)
            if (!g.is_gguf(l)) sp.layer_order[(size_t) l] = order[(size_t) nv++];
        sp.vram_saved = sp.embd_vram_saved + (uint64_t) sp.n_spill * lay.layer_vram_saved - lay.stage_vram_cost;
    } else {
        sp.vram_saved = sp.embd_vram_saved;
    }
    sp.host_bytes = (sp.embd_host ? embd_raw : 0) + (uint64_t) sp.n_spill * lay.stage_bytes;

    if (sp.host_bytes > 0 && host_avail > 0) {
        const uint64_t ram_keep = 2 * kGiB;
        const uint64_t ram_cap = req.resident_budget > 0
                                     ? std::min(req.resident_budget, host_avail > ram_keep ? host_avail - ram_keep : 0)
                                     : (host_avail > ram_keep ? host_avail - ram_keep : 0);
        if (sp.host_bytes > ram_cap) {
            err = "museglimmer: host offload needs " + std::to_string(sp.host_bytes >> 20) + " MiB pinned RAM (+ " +
                  std::to_string(ram_keep >> 20) + " MiB reserve), only " + std::to_string(host_avail >> 20) + " MiB available";
            return false;
        }
    }
    return true;
}

void MuseGlimmerModel::spill_begin(cudaStream_t st) const {
    if (spill_hosts_.empty()) return;
    cudaEventRecord(spill_start_, st);
    cudaStreamWaitEvent(spill_stream_, spill_start_, 0);
    cudaMemcpyAsync(spill_stage_[0], spill_hosts_[0], spill_stage_bytes_, cudaMemcpyHostToDevice, spill_stream_);
    cudaEventRecord(spill_ready_[0], spill_stream_);
    if (spill_hosts_.size() > 1) {
        cudaMemcpyAsync(spill_stage_[1], spill_hosts_[1], spill_stage_bytes_, cudaMemcpyHostToDevice, spill_stream_);
        cudaEventRecord(spill_ready_[1], spill_stream_);
    }
}

void MuseGlimmerModel::spill_wait(int spill_idx, cudaStream_t st) const {
    if (spill_idx < 0) return;
    cudaStreamWaitEvent(st, spill_ready_[spill_idx & 1], 0);
}

void MuseGlimmerModel::spill_release(int spill_idx, cudaStream_t st) const {
    if (spill_idx < 0) return;
    const size_t next = (size_t) spill_idx + 2;
    if (next < spill_hosts_.size()) {
        const int b = spill_idx & 1;
        cudaEventRecord(spill_freed_[b], st);
        cudaStreamWaitEvent(spill_stream_, spill_freed_[b], 0);
        cudaMemcpyAsync(spill_stage_[b], spill_hosts_[next], spill_stage_bytes_, cudaMemcpyHostToDevice, spill_stream_);
        cudaEventRecord(spill_ready_[b], spill_stream_);
    }
}

void MuseGlimmerModel::spill_end(cudaStream_t st) const {
    if (spill_hosts_.empty()) return;
    cudaEventRecord(spill_join_, spill_stream_);
    cudaStreamWaitEvent(st, spill_join_, 0);
}

bool MuseGlimmerModel::mat_host_mapped(const std::string& name, int64_t rows, int64_t K, core::LoadPlan& reads, int file,
                                       Mat& m, std::string& err) {
    namespace nvfp4p = basalt::kernels::nvfp4p;
    const TensorRef* t = pack_.find(name + ".weight");
    if (!t || t->type != kTypeNvfp4Planes || t->bytes != (uint64_t) nvfp4p::bytes(rows, K) || t->shape.size() != 2 ||
        (int64_t) t->shape[0] != K || (int64_t) t->shape[1] != rows || !nvfp4p::fits(rows, K)) {
        err = name + ".weight" + (t ? " is not NVFP4_PLANES [" + std::to_string(rows) + "][" + std::to_string(K) + "]" : " is missing");
        return false;
    }
    void* hp = nullptr;
    if (cudaHostAlloc(&hp, t->bytes, cudaHostAllocMapped) != cudaSuccess || !hp) {
        err = "out of pinned host memory loading " + name;
        return false;
    }
    host_pinned_.push_back(hp);
    embd_host_ = hp;
    void* dp = nullptr;
    if (cudaHostGetDevicePointer(&dp, hp, 0) != cudaSuccess || !dp) {
        err = "cannot map pinned host memory for " + name;
        return false;
    }
    core::LoadItem it;
    it.file = file;
    it.off = t->offset;
    it.bytes = t->bytes;
    it.host = static_cast<uint8_t*>(hp);
    it.dev = nullptr;
    reads.add(it);
    m.w = static_cast<const uint8_t*>(dp);
    m.rows = rows;
    m.K = K;
    host_weight_bytes_ += t->bytes;
    m.scale = small_f32(name + ".scale", reads, file, err);
    return m.scale != nullptr;
}

bool MuseGlimmerModel::mat_into_host(const std::string& name, int64_t rows, int64_t K, core::LoadPlan& reads, int file,
                                     uint8_t* host_dst, const uint8_t* stage_dev, Mat& m, std::string& err) {
    namespace nvfp4p = basalt::kernels::nvfp4p;
    const TensorRef* t = pack_.find(name + ".weight");
    if (!t || t->type != kTypeNvfp4Planes || t->bytes != (uint64_t) nvfp4p::bytes(rows, K) || t->shape.size() != 2 ||
        (int64_t) t->shape[0] != K || (int64_t) t->shape[1] != rows || !nvfp4p::fits(rows, K)) {
        err = name + ".weight" + (t ? " is not NVFP4_PLANES [" + std::to_string(rows) + "][" + std::to_string(K) + "]" : " is missing");
        return false;
    }
    core::LoadItem it;
    it.file = file;
    it.off = t->offset;
    it.bytes = t->bytes;
    it.host = host_dst;
    it.dev = nullptr;
    reads.add(it);
    m.w = stage_dev;
    m.rows = rows;
    m.K = K;
    host_weight_bytes_ += t->bytes;
    m.scale = small_f32(name + ".scale", reads, file, err);
    return m.scale != nullptr;
}

bool MuseGlimmerModel::mat_into_dev(const std::string& name, int64_t rows, int64_t K, core::LoadPlan& reads, int file,
                                    void* dev_dst, Mat& m, std::string& err) {
    namespace nvfp4p = basalt::kernels::nvfp4p;
    const TensorRef* t = pack_.find(name + ".weight");
    if (!t || t->type != kTypeNvfp4Planes || t->bytes != (uint64_t) nvfp4p::bytes(rows, K) || t->shape.size() != 2 ||
        (int64_t) t->shape[0] != K || (int64_t) t->shape[1] != rows || !nvfp4p::fits(rows, K)) {
        err = name + ".weight" + (t ? " is not NVFP4_PLANES [" + std::to_string(rows) + "][" + std::to_string(K) + "]" : " is missing");
        return false;
    }
    core::LoadItem it;
    it.file = file;
    it.off = t->offset;
    it.bytes = t->bytes;
    it.dev = dev_dst;
    it.device = load_dev_;
    reads.add(it);
    m.w = static_cast<const uint8_t*>(dev_dst);
    m.rows = rows;
    m.K = K;
    weight_bytes_ += t->bytes;
    m.scale = small_f32(name + ".scale", reads, file, err);
    return m.scale != nullptr;
}

}  // namespace basalt::models::museglimmer
