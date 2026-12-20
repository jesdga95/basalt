// src/models/museglimmer/model.cpp - loads a Muse Glimmer pack: every weight to the main card as the release stores it, the
// norms' BF16 weights made fp32 factors, the context sized from what the weights leave, the sessions' caches from the KV
// pool.
#include "models/museglimmer/model.hpp"

#include "models/museglimmer/drafter.hpp"
#include "models/museglimmer/prompt.hpp"
#include "models/museglimmer/spill.hpp"

#include "basalt/models/vram_reserve.hpp"
#include "basalt/program/flag_rules.hpp"
#include "basalt/core/alloc_granule.hpp"
#include "basalt/core/gpu_mem_info.hpp"
#include "basalt/core/vmm.hpp"
#include "basalt/core/device_copy.hpp"
#include "basalt/core/loader.hpp"
#include "basalt/core/on_device.hpp"
#include "basalt/core/start_refusal.hpp"
#include "basalt/kernels/iq_kernels.hpp"
#include "basalt/kernels/nvfp4_planes.hpp"
#include "basalt/log.hpp"
#include "basalt/platform/file.hpp"
#include "basalt/platform/memory.hpp"

#include <cuda_runtime.h>

#include <algorithm>
#include <chrono>
#include <cmath>
#include <cstdio>
#include <cstring>

namespace basalt::models::museglimmer {
namespace {

constexpr uint64_t kGiB = 1ull << 30;
constexpr uint64_t kMiB = 1ull << 20;
constexpr int kTypeF32 = 0;
constexpr int kTypeBF16 = 30;
constexpr int kTypeNvfp4Planes = 45;
constexpr uint64_t kCardSpare = (uint64_t) models::kMuseglimmerReserve.mib * kMiB;   // the default reserve

// --kv's word as the cache format (the adapter checked it: fp16, fp8, int8 or nvfp4)
KvType kv_type_of(const std::string& kv) {
    return kv == "fp8" ? KvType::F8 : kv == "int8" ? KvType::I8 : kv == "nvfp4" ? KvType::N4 : KvType::F16;
}

// A cell of a window layer (`window`) or a global one under --kv `kv`
uint64_t cell_bytes(const Geometry& g, KvType kv, bool window) { return (uint64_t) kv_cell_bytes(layer_kv(kv, window, !g.gguf_layers.empty()), g.n_kv, g.hd); }

}  // namespace

// One conversation's caches and fixed region at `context` positions.
uint64_t conv_bytes(const Geometry& g, int64_t context, KvType kv, bool drafter) {
    uint64_t n = pool_fixed_bytes(g, drafter);
    for (int l = 0; l < g.n_layers; ++l)
        n += 2 * cell_bytes(g, kv, g.swa[(size_t) l]) * (g.swa[(size_t) l] ? (uint64_t) ring_cells(g) : (uint64_t) context);
    return n;
}

void pool_cells(const Geometry& g, KvType kv, std::vector<uint64_t>& full, std::vector<uint64_t>& ring, int64_t& ring_cap, int l0, int l1) {
    full.clear();
    ring.clear();
    ring_cap = ring_cells(g);
    for (int l = l0; l < (l1 < 0 ? g.n_layers : l1); ++l) {
        std::vector<uint64_t>& to = g.swa[(size_t) l] ? ring : full;
        to.push_back(cell_bytes(g, kv, g.swa[(size_t) l]));
        to.push_back(cell_bytes(g, kv, g.swa[(size_t) l]));
    }
}

namespace {
uint64_t logits_bytes(const Geometry& g) { return (uint64_t) kRows * g.n_vocab * 4 + 1024; }
uint64_t ring_stride(const DraftGeometry& d) { return ((uint64_t) draft_ring_cells(d) * d.n_kv * d.hd * 2 + 255) & ~(uint64_t) 255; }
}  // namespace

uint64_t pool_fixed_bytes(const Geometry& g, bool drafter) {
    return logits_bytes(g) + (drafter && g.draft.layers > 0 ? 2 * (uint64_t) g.draft.layers * ring_stride(g.draft) : 0);
}

void pool_draft_rings(const Geometry& g, uint8_t* at, std::vector<uint16_t*>& dk, std::vector<uint16_t*>& dv) {
    const uint64_t st = ring_stride(g.draft);
    uint8_t* p = at + logits_bytes(g);
    dk.assign((size_t) g.draft.layers, nullptr);
    dv.assign((size_t) g.draft.layers, nullptr);
    for (int l = 0; l < g.draft.layers; ++l) {
        dk[(size_t) l] = (uint16_t*) (p + 2 * (uint64_t) l * st);
        dv[(size_t) l] = (uint16_t*) (p + (2 * (uint64_t) l + 1) * st);
    }
}

core::KvFloorShape kv_floor_shape(const Pack& pack, KvType kv, int64_t context, int sessions, bool drafter, uint64_t gran, int l0, int l1,
                                  bool main) {
    const Geometry& g = pack.geo;
    std::vector<uint64_t> full, ring;
    int64_t ring_cap = 0;
    pool_cells(g, kv, full, ring, ring_cap, l0, l1);
    const auto stride = [](const std::vector<uint64_t>& v) {   // add_cells: each cache at a 16-byte offset
        uint64_t n = 0;
        for (const uint64_t c : v) n += (c + 15) & ~(uint64_t) 15;
        return n;
    };
    const uint64_t fixed = main ? pool_fixed_bytes(g, drafter) : 0, full_b = stride(full), ring_b = stride(ring);
    core::KvFloorShape s;
    s.plan.slots = std::max(sessions, 1);
    s.plan.context = context;
    s.plan.conv = [=](int64_t p) {
        return core::kv_pages(fixed, gran) + core::kv_pages((uint64_t) std::min(p, context) * full_b, gran) +
               core::kv_pages((uint64_t) std::min(p, ring_cap) * ring_b, gran);
    };
    return s;
}

void window_workspace(const Geometry& g, size_t& partial, size_t& tickets) {
    namespace wg = basalt::kernels::wgemm;
    partial = tickets = 0;
    const int64_t E = g.n_embd, qd = (int64_t) g.n_head * g.hd, kd = (int64_t) g.n_kv * g.hd;
    wg::Call c[4];
    for (wg::Call& x : c) x.fmt = wg::Format::Nvfp4;
    c[0].K = E, c[0].m[0].rows = 2 * qd + 2 * kd;                               // the stacked attention projections
    c[1].K = qd, c[1].m[0].rows = E;                                            // the output projection
    c[2].K = E, c[2].m[0].rows = c[2].m[1].rows = g.n_ff, c[2].n = 2, c[2].epi = wg::Epilogue::SwiGLU;   // gate and up
    c[3].K = g.n_ff, c[3].m[0].rows = E;                                        // down
    for (const wg::Call& x : c) {
        size_t p = 0, t = 0;
        wg::workspace_need(x, p, t);
        partial = std::max(partial, p);
        tickets = std::max(tickets, t);
    }
    wg::Call h;   // the head
    h.fmt = wg::Format::Nvfp4;
    h.K = E, h.m[0].rows = g.vocab_rows();
    size_t p = 0, t = 0;
    wg::workspace_need(h, p, t);
    partial = std::max(partial, p);
    tickets = std::max(tickets, t);
    const DraftGeometry& d = g.draft;
    if (d.layers == 0) return;
    // the drafter's products (drafter.cpp): a tap's block of fc, q k v, o, gate and up, down, k v of the context, the
    // convolutions' kernel projections and the selector's (BF16)
    const int64_t dq = (int64_t) d.n_head * d.hd, dk = (int64_t) d.n_kv * d.hd;
    wg::Call dc[7];
    for (wg::Call& x : dc) x.fmt = wg::Format::Nvfp4;
    dc[0].K = E, dc[0].m[0].rows = E;
    dc[1].K = E, dc[1].m[0].rows = dq, dc[1].m[1].rows = dc[1].m[2].rows = dk, dc[1].n = 3;
    dc[2].K = dq, dc[2].m[0].rows = E;
    dc[3].K = E, dc[3].m[0].rows = dc[3].m[1].rows = d.n_ff, dc[3].n = 2, dc[3].epi = wg::Epilogue::SwiGLU;
    dc[4].K = d.n_ff, dc[4].m[0].rows = E;
    dc[5].fmt = wg::Format::Bf16, dc[5].K = E, dc[5].m[0].rows = 4 * E / d.conv_group;
    dc[6].fmt = wg::Format::Bf16, dc[6].K = E, dc[6].m[0].rows = d.rank;
    for (const wg::Call& x : dc) {
        wg::workspace_need(x, p, t);
        partial = std::max(partial, p);
        tickets = std::max(tickets, t);
    }
}

MuseGlimmerModel::MuseGlimmerModel() = default;

MuseGlimmerModel::~MuseGlimmerModel() {
    for (cudaStream_t s : clear_streams_)
        if (s) cudaStreamDestroy(s);
    if (spill_stream_) cudaStreamDestroy(spill_stream_);
    if (spill_start_) cudaEventDestroy(spill_start_);
    if (spill_join_) cudaEventDestroy(spill_join_);
    for (int i = 0; i < 2; ++i) {
        if (spill_ready_[i]) cudaEventDestroy(spill_ready_[i]);
        if (spill_freed_[i]) cudaEventDestroy(spill_freed_[i]);
    }
    for (const auto& [d, p] : dev_) {
        const core::OnDevice on(d);
        cudaFree(p);
    }
    for (void* h : host_pinned_)
        if (h) cudaFreeHost(h);
    if (fd_ >= 0) platform::close_fd(fd_);
}

void* MuseGlimmerModel::device_buf(uint64_t bytes) {
    const core::OnDevice on(load_dev_);
    void* p = nullptr;
    if (cudaMalloc(&p, bytes) != cudaSuccess) return nullptr;
    dev_.push_back({load_dev_, p});
    return p;
}

// A norm's BF16 weights as the fp32 factors the kernels read: 1 + w for a layer's centered norms, w for the final one.
float* MuseGlimmerModel::norm(const std::string& name, bool centered, std::string& err) {
    const int64_t E = pack_.geo.n_embd;
    const TensorRef* t = pack_.find(name);
    if (!t || t->type != kTypeBF16 || t->bytes != (uint64_t) E * 2) {
        err = name + (t ? " is not BF16 [n_embd]" : " is missing");
        return nullptr;
    }
    std::vector<uint16_t> raw((size_t) E);
    if (!platform::pread_all(fd_, raw.data(), t->bytes, t->offset)) {
        err = "cannot read " + name;
        return nullptr;
    }
    std::vector<float> f((size_t) E);
    for (int64_t i = 0; i < E; ++i) {
        uint32_t u = (uint32_t) raw[(size_t) i] << 16;
        float w;
        std::memcpy(&w, &u, 4);
        f[(size_t) i] = centered ? 1.0f + w : w;
    }
    float* p = (float*) device_buf((uint64_t) E * 4);
    if (!p || core::device_copy(p, f.data(), f.size() * 4, cudaMemcpyHostToDevice) != cudaSuccess) {
        err = "out of device memory loading " + name;
        return nullptr;
    }
    return p;
}

float* MuseGlimmerModel::small_f32(const std::string& name, core::LoadPlan& reads, int file, std::string& err) {
    const TensorRef* t = pack_.find(name);
    if (!t || t->type != kTypeF32 || t->bytes != 4) {
        err = name + (t ? " is not one F32" : " is missing");
        return nullptr;
    }
    void* p = device_buf(t->bytes);
    if (!p) {
        err = "out of device memory loading " + name;
        return nullptr;
    }
    core::LoadItem it;
    it.file = file;
    it.off = t->offset;
    it.bytes = t->bytes;
    it.dev = p;
    it.device = load_dev_;
    reads.add(it);
    return static_cast<float*>(p);
}

bool MuseGlimmerModel::mat(const std::string& name, int64_t rows, int64_t K, core::LoadPlan& reads, int file, Mat& m, std::string& err) {
    namespace nvfp4p = basalt::kernels::nvfp4p;
    const TensorRef* t = pack_.find(name + ".weight");
    if (!t || t->type != kTypeNvfp4Planes || t->bytes != (uint64_t) nvfp4p::bytes(rows, K) || t->shape.size() != 2 ||
        (int64_t) t->shape[0] != K || (int64_t) t->shape[1] != rows || !nvfp4p::fits(rows, K)) {
        err = name + ".weight" + (t ? " is not NVFP4_PLANES [" + std::to_string(rows) + "][" + std::to_string(K) + "]" : " is missing");
        return false;
    }
    void* p = device_buf(t->bytes);
    if (!p) {
        err = "out of device memory loading " + name;
        return false;
    }
    core::LoadItem it;
    it.file = file;
    it.off = t->offset;
    it.bytes = t->bytes;
    it.dev = p;
    it.device = load_dev_;
    reads.add(it);
    m.w = static_cast<uint8_t*>(p);
    m.rows = rows;
    m.K = K;
    weight_bytes_ += t->bytes;
    m.scale = small_f32(name + ".scale", reads, file, err);
    return m.scale != nullptr;
}

bool MuseGlimmerModel::proj_mat(const std::string& name, int64_t rows, int64_t K, core::LoadPlan& reads, int file,
                                Mat& nv, StqMat& stq, std::string& err) {
    const TensorRef* t = pack_.find(name + ".weight");
    int rate_n = 0;
    if (t && stq_pair_type(t->type, rate_n)) {
        if (t->section != "stq" || t->shape.size() != 2 || (int64_t) t->shape[0] != K || (int64_t) t->shape[1] != rows ||
            t->bytes != stq_pair_blob_bytes(rows, K, rate_n)) {
            err = name + ".weight: malformed STQ_PAIR1 tensor";
            return false;
        }
        void* p = device_buf(t->bytes);
        if (!p) {
            err = "out of device memory loading " + name;
            return false;
        }
        core::LoadItem it;
        it.file = file;
        it.off = t->offset;
        it.bytes = t->bytes;
        it.dev = p;
        it.device = load_dev_;
        reads.add(it);
        stq.blob = static_cast<const uint8_t*>(p);
        stq.rows = rows;
        stq.K = K;
        stq.rate_n = rate_n;
        stq.bytes = t->bytes;
        weight_bytes_ += t->bytes;
        return true;
    }
    return mat(name, rows, K, reads, file, nv, err);
}

uint64_t attach_bytes(const Pack& pack, int64_t context, KvType kv, int sessions, bool drafter);

uint64_t shared_bytes(const Geometry& g, int64_t context, KvType kv, int sessions, bool drafter, bool has_stq) {
    Pack p;
    p.geo = g;
    p.has_stq = has_stq;
    return attach_bytes(p, context, kv, sessions, drafter) + 256 * kMiB;
}

model::Result MuseGlimmerModel::plan(const model::LoadRequest& req, core::LoadPlan& reads, std::vector<std::unique_ptr<model::ModelSession>>&) {
    if (req.paths.empty()) return {model::Status::Error, "museglimmer: no model path"};
    std::string err;
    const std::string& path = req.paths.front();
    if (!open_pack(path, pack_, err)) return {model::Status::Error, "museglimmer: " + err};
    flags_ = req;
    cudaGetDevice(&device_);
    load_dev_ = device_;
    kv_ = kv_type_of(req.kv);
    const Geometry& g = pack_.geo;
    const int64_t want = req.max_context > 0 ? req.max_context : kDefaultContext;
    // [split] the cut before the weights: each layer's weights and cells on its card
    cut_ = CardCut{};
    cut_.n_layers = g.n_layers;
    cut_.devices = {device_};
    if (req.gpus.mode == program::GpuMode::Split && req.gpus.cards.size() > 1) {
        split_want_ = want;
        split_vision_ = vision_room(pack_, req.vision, true, req.draft && g.draft.layers > 0);
        if (!split_open(req.gpus, err)) return {model::Status::Error, err};
    }
    desc_.arch = "museglimmer";
    desc_.n_layers = g.n_layers;
    desc_.n_embd = g.n_embd;
    desc_.n_vocab = g.n_vocab;
    desc_.context_length = g.context_length;
    fd_ = platform::open_fd_utf8(path);
    if (fd_ < 0) return {model::Status::Error, "museglimmer: cannot open " + path};
    const int file = reads.file_fd(fd_);
    auto fail = [&](const std::string& e) { return model::Result{model::Status::Error, "museglimmer: " + e}; };
    const int64_t E = g.n_embd, Vr = g.vocab_rows();
    const int64_t qd = (int64_t) g.n_head * g.hd, kd = (int64_t) g.n_kv * g.hd;

    SpillPlan sp;
    SpillLayout slay;
    if (!cut_.split()) {
        size_t free_b0 = 0, total_b0 = 0;
        basalt::core::gpu_mem_info(&free_b0, &total_b0);
        const uint64_t host_avail = platform::available_memory();
        std::string sp_err;
        if (!compute_spill_plan(pack_, req, (uint64_t) free_b0, host_avail, want, kv_, sp, slay, sp_err))
            return {model::Status::Error, core::refuse_settings(sp_err)};
    } else {
        slay = make_spill_layout(g);
        sp.layer_order.assign((size_t) g.n_layers, -1);
    }

    if (sp.embd_host) {
        if (!mat_host_mapped("token_embd", Vr, E, reads, file, embd_, err)) return fail(err);
    } else {
        if (!mat("token_embd", Vr, E, reads, file, embd_, err)) return fail(err);
    }
    if (!mat("output", Vr, E, reads, file, head_, err)) return fail(err);
    // [split] the final norm runs in the last layer's ffn_end: on that layer's card
    load_dev_ = device_of(card_of(g.n_layers - 1));
    if (!(output_norm_ = norm("output_norm.weight", false, err))) return fail(err);
    load_dev_ = device_;
    if (req.draft && g.draft.layers > 0 && !load_drafter(reads, file, err)) return fail(err);
    // the window layers' rotary tables for the longest context the model takes (a global layer rotates nothing), on
    // every card
    {
        std::vector<float> lo(rope_lo_floats(g.hd)), hi(rope_hi_floats(g.hd, want));
        rope_tables(g.hd, g.hd / 2, g.rope_base, want, lo.data(), hi.data());
        rope_swa_.clear();
        for (int c = 0; c < cut_.cards(); ++c) {
            load_dev_ = device_of(c);
            float* dl = (float*) device_buf(lo.size() * 4);
            float* dh = (float*) device_buf(hi.size() * 4);
            if (!dl || !dh || core::device_copy(dl, lo.data(), lo.size() * 4, cudaMemcpyHostToDevice) != cudaSuccess ||
                core::device_copy(dh, hi.data(), hi.size() * 4, cudaMemcpyHostToDevice) != cudaSuccess)
                return fail("out of device memory for the rotary tables");
            rope_swa_.push_back({dl, dh});
        }
    }
    if (sp.n_spill > 0) {
        load_dev_ = device_;
        spill_stage_bytes_ = sp.slot_bytes;
        for (int b = 0; b < 2; ++b) {
            spill_stage_[b] = static_cast<uint8_t*>(device_buf(sp.slot_bytes));
            if (!spill_stage_[b]) return fail("out of device memory for the layer spill staging buffer");
        }
        if (cudaStreamCreateWithFlags(&spill_stream_, cudaStreamNonBlocking) != cudaSuccess ||
            cudaEventCreateWithFlags(&spill_start_, cudaEventDisableTiming) != cudaSuccess ||
            cudaEventCreateWithFlags(&spill_join_, cudaEventDisableTiming) != cudaSuccess ||
            cudaEventCreateWithFlags(&spill_ready_[0], cudaEventDisableTiming) != cudaSuccess ||
            cudaEventCreateWithFlags(&spill_ready_[1], cudaEventDisableTiming) != cudaSuccess ||
            cudaEventCreateWithFlags(&spill_freed_[0], cudaEventDisableTiming) != cudaSuccess ||
            cudaEventCreateWithFlags(&spill_freed_[1], cudaEventDisableTiming) != cudaSuccess)
            return fail("cannot create spill stream/events");
        spill_hosts_.assign((size_t) sp.n_spill, nullptr);
        for (int k = 0; k < sp.n_spill; ++k) {
            void* hp = nullptr;
            if (cudaHostAlloc(&hp, sp.slot_bytes, cudaHostAllocDefault) != cudaSuccess || !hp)
                return fail("out of pinned host memory for spilled layer " + std::to_string(k));
            host_pinned_.push_back(hp);
            spill_hosts_[(size_t) k] = static_cast<uint8_t*>(hp);
        }
    }
    // Keep the raw matrices on each card in one allocation. Per-matrix allocations round to driver pages.
    std::vector<uint8_t*> gguf_at((size_t) cut_.cards());
    if (!g.gguf_layers.empty()) {
        for (int c = 0; c < cut_.cards(); ++c) {
            uint64_t bytes = 0;
            for (int l = cut_.begin(c); l < cut_.end(c); ++l)
                if (g.is_gguf(l) && sp.layer_order[(size_t) l] < 0) bytes += gguf_layer_bytes(pack_, l);
            if (bytes == 0) continue;
            load_dev_ = device_of(c);
            gguf_at[(size_t) c] = static_cast<uint8_t*>(device_buf(bytes));
            if (!gguf_at[(size_t) c]) return fail("out of device memory for the GGUF projections");
        }
    }
    // [gguf] One FP32 tensor scale per GGUF projection (amax / (6 * 448)), computed in attach() once the raw blocks are
    // on the card.  One small allocation a card holds every projection's scale; Mat::scale points at its slot.
    std::vector<float*> gguf_scale_at((size_t) cut_.cards(), nullptr);
    std::vector<int64_t> gguf_next((size_t) cut_.cards(), 0);
    if (!g.gguf_layers.empty()) {
        for (int c = 0; c < cut_.cards(); ++c) {
            int64_t count = 0;
            for (int l = cut_.begin(c); l < cut_.end(c); ++l)
                if (g.is_gguf(l)) count += (int64_t) gguf_projections(g).size();
            if (count == 0) continue;
            load_dev_ = device_of(c);
            gguf_scale_at[(size_t) c] = static_cast<float*>(device_buf((uint64_t) count * sizeof(float)));
            if (!gguf_scale_at[(size_t) c]) return fail("out of device memory for the GGUF projection scales");
        }
    }
    layers_.assign((size_t) g.n_layers, LayerWeights{});
    layer_bytes_.clear();
    for (int l = 0; l < g.n_layers; ++l) {
        LayerWeights& w = layers_[(size_t) l];
        const std::string b = "blk." + std::to_string(l) + ".";
        w.sh = g.shape(l);
        load_dev_ = device_of(card_of(l));
        w.rope = w.sh.window > 0 ? rope_swa_[(size_t) card_of(l)] : rope_full_;
        const uint64_t before = weight_bytes_;
        const int sk = sp.layer_order[(size_t) l];
        w.is_gguf = g.is_gguf(l);
        if (w.is_gguf) {
            w.spill_idx = sk;
            uint8_t* at = sk < 0 ? gguf_at[(size_t) card_of(l)] : spill_stage_[sk & 1];
            uint8_t* hp = sk < 0 ? nullptr : spill_hosts_[(size_t) sk];
            for (const auto& m : gguf_projections(g)) {
                const TensorRef& t = *pack_.find(b + m.name + ".weight");
                reads.add({.file = file, .off = t.offset, .bytes = t.bytes, .host = hp,
                           .dev = hp ? nullptr : at, .device = load_dev_});
                const uint64_t slot = gguf_slot_bytes(t.bytes);
                float* sc = gguf_scale_at[(size_t) card_of(l)] + gguf_next[(size_t) card_of(l)]++;
                w.*m.mat = {at, sc, m.rows, m.cols, t.type};
                at += slot;
                if (hp) {
                    hp += slot;
                    host_weight_bytes_ += t.bytes;
                } else weight_bytes_ += t.bytes;
            }
            weight_bytes_ += (uint64_t) gguf_projections(g).size() * sizeof(float);
            if (sk < 0) gguf_at[(size_t) card_of(l)] = at;
        } else if (pack_.has_stq) {
            if (!proj_mat(b + "attn_qgkv", 2 * qd + 2 * kd, E, reads, file, w.qgkv, w.stq_qgkv, err) ||
                !proj_mat(b + "attn_output", E, qd, reads, file, w.o, w.stq_o, err) ||
                !proj_mat(b + "ffn_gate", g.n_ff, E, reads, file, w.gate, w.stq_gate, err) ||
                !proj_mat(b + "ffn_up", g.n_ff, E, reads, file, w.up, w.stq_up, err) ||
                !proj_mat(b + "ffn_down", E, g.n_ff, reads, file, w.down, w.stq_down, err))
                return fail(err);
            const bool g_stq = w.stq_gate.blob != nullptr, u_stq = w.stq_up.blob != nullptr, d_stq = w.stq_down.blob != nullptr;
            if (g_stq != u_stq || g_stq != d_stq)
                return fail(b + "ffn: mixed STQ_PAIR1 and NVFP4 within one layer's MLP is not supported");
        } else if (sk >= 0) {
            w.spill_idx = sk;
            uint8_t* hbase = spill_hosts_[(size_t) sk];
            const uint8_t* sbase = spill_stage_[sk & 1];
            if (!mat_into_host(b + "attn_qgkv", 2 * qd + 2 * kd, E, reads, file, hbase + slay.off_qgkv, sbase + slay.off_qgkv, w.qgkv, err) ||
                !mat_into_host(b + "attn_output", E, qd, reads, file, hbase + slay.off_o, sbase + slay.off_o, w.o, err) ||
                !mat_into_host(b + "ffn_gate", g.n_ff, E, reads, file, hbase + slay.off_gate, sbase + slay.off_gate, w.gate, err) ||
                !mat_into_host(b + "ffn_up", g.n_ff, E, reads, file, hbase + slay.off_up, sbase + slay.off_up, w.up, err) ||
                !mat_into_host(b + "ffn_down", E, g.n_ff, reads, file, hbase + slay.off_down, sbase + slay.off_down, w.down, err))
                return fail(err);
        } else {
            uint8_t* dbase = static_cast<uint8_t*>(device_buf(slay.stage_bytes));
            if (!dbase) return fail("out of device memory loading layer " + std::to_string(l));
            if (!mat_into_dev(b + "attn_qgkv", 2 * qd + 2 * kd, E, reads, file, dbase + slay.off_qgkv, w.qgkv, err) ||
                !mat_into_dev(b + "attn_output", E, qd, reads, file, dbase + slay.off_o, w.o, err) ||
                !mat_into_dev(b + "ffn_gate", g.n_ff, E, reads, file, dbase + slay.off_gate, w.gate, err) ||
                !mat_into_dev(b + "ffn_up", g.n_ff, E, reads, file, dbase + slay.off_up, w.up, err) ||
                !mat_into_dev(b + "ffn_down", E, g.n_ff, reads, file, dbase + slay.off_down, w.down, err))
                return fail(err);
        }
        layer_bytes_.push_back(weight_bytes_ - before);
        // [split] a layer's attention norm runs in the layer before's ffn_end (layer 0's in the embedding's step): on that
        // layer's card
        if (!w.is_gguf) load_dev_ = device_of(card_of(std::max(l - 1, 0)));
        w.attn_norm = norm(b + "attn_norm.weight", true, err);
        load_dev_ = device_of(card_of(l));
        if (!w.attn_norm || !(w.post_attn = norm(b + "post_attention_norm.weight", true, err)) ||
            !(w.ffn_norm = norm(b + "ffn_norm.weight", true, err)) || !(w.post_ffw = norm(b + "post_ffw_norm.weight", true, err)))
            return fail(err);
        if (!w.is_gguf) {
            const bool need_gu_scale = !w.stq_gate.blob || !w.stq_up.blob;
            const bool need_down_scale = !w.stq_down.blob;
            if (need_gu_scale || pack_.find(b + "ffn_gate.input_scale")) {
                if (!(w.in_gate_up = small_f32(b + "ffn_gate.input_scale", reads, file, err))) return fail(err);
            }
            if (need_down_scale || pack_.find(b + "ffn_down.input_scale")) {
                if (!(w.in_down = small_f32(b + "ffn_down.input_scale", reads, file, err))) return fail(err);
            }
        }
    }
    if (pack_.has_stq) {
        for (int c = 0; c < cut_.cards(); ++c) {
            const core::OnDevice on(device_of(c));
            stq_dense_prepare_device();
        }
    }
    load_dev_ = device_;

    if (!g.gguf_layers.empty()) {
        // Resolve the device's MMA kernel before any decode graph capture.
        for (int c = 0; c < cut_.cards(); ++c) {
            const core::OnDevice on(device_of(c));
            kernels::iq_mmvq_mma_available();
        }
    }

    // [vision] the tower's weights staged in page-locked RAM; it keeps none of the card: a request's pictures borrow their
    // region from the prompt path's buffers (Session::encode_image) and give it back; only what those do not cover of the
    // region stays free beside the caches
    uint64_t vision_extra = 0;
    if (req.vision) {
        vision::Geometry vg;
        const core::Json* kv = pack_.file.meta().get("gguf_kv");
        if (!kv || !vision::read_geometry(*kv, g.n_embd, g.rms_eps, vg, err)) return fail("--vision: the pack has no image encoder: " + err);
        const vision::TensorFind find = [this](const std::string& n, int& type, uint64_t& off, uint64_t& bytes) {
            const TensorRef* t = pack_.find(n);
            if (!t) return false;
            type = t->type, off = t->offset, bytes = t->bytes;
            return true;
        };
        if (!vis_.stage(vg, fd_, find, err)) return fail("vision: " + err);
        vision_extra = vision_room(pack_, true, cut_.split(), has_drafter());
        basalt::log::info("basalt museglimmer", "image encoder: %.2f GiB staged in page-locked RAM, a request's pictures take up to %.2f GiB "
                          "of the card while they are read, %.2f GiB of it lent by the prompt path's buffers",
                          (double) vis_.weights_bytes() / (double) kGiB, (double) vis_.region_bytes() / (double) kGiB,
                          (double) PromptPath::bytes(g, has_drafter(), pack_.has_stq) / (double) kGiB);
    }

    // the context: what the weights leave, less the card's spare
    if (want < 1024 || (g.context_length > 0 && want > g.context_length))
        return fail("--max-context " + std::to_string(want) + " is outside 1,024 .. " + std::to_string(g.context_length));
    pools_.clear();
    for (int c = 0; c < cut_.cards(); ++c) pools_.push_back(std::make_unique<core::SharedKvPool>());
    if (cut_.split()) return split_fit(want, vision_extra);
    size_t free_b = 0, total_b = 0;
    basalt::core::gpu_mem_info(&free_b, &total_b);
    const program::VramReserve reserve =
        program::resolve_vram_reserve(req.vram_reserve_given, req.vram_reserve_mib, models::kMuseglimmerReserve.mib, 0);
    program::log_vram_reserve("basalt museglimmer", reserve);
    const uint64_t spare = (uint64_t) reserve.mib * kMiB;
    const uint64_t n_sess = (uint64_t) std::max(req.sessions, 1);
    card_spare_ = spare;
    pool_spares_ = {spare + vision_extra};
    const uint64_t one_conv =
        shared_bytes(g, want, kv_, (int) n_sess, has_drafter(), pack_.has_stq) + spare + vision_extra + kSessionOwn + conv_bytes(g, want, kv_, has_drafter());
    const uint64_t gran = core::vmm::supported() ? core::vmm::granularity() : 0;
    if (req.kv_floor != 0 && gran == 0) return fail("--kv-pool " + core::kv_floor_text(req.kv_floor) + " needs the driver's virtual memory management");
    kv_floor_ = req.kv_floor;
    floor_shape_ = kv_floor_shape(pack_, kv_, want, (int) n_sess, has_drafter(), gran);
    floor_shapes_ = {floor_shape_};
    if (one_conv > free_b)
        return {model::Status::Error, core::refuse_settings("--max-context " + std::to_string(want) + " needs " + std::to_string(one_conv >> 20) +
                                                            " MiB, " + std::to_string(free_b >> 20) + " MiB available; lower --max-context")};
    std::vector<model::KvFloorLaid> laid;
    if (const std::string e = model::plan_kv_floor(req.kv_floor, {{floor_shape_, free_b - one_conv, UINT64_MAX, 0, floor_shape_.plan.conv(want)}}, laid);
        !e.empty())
        return {model::Status::Error, e};
    floor_extras_ = {laid[0].extra};
    ctx_ = want;
    if (host_weight_bytes_ > 0) {
        basalt::log::info("basalt museglimmer", "weights: %.2f GiB on card + %.2f GiB in pinned RAM (%s, %d/%d layers streamed "
                          "over PCIe, 2x%.0f MiB stage); context %lld x %llu sessions, %s KV",
                          (double) weight_bytes_ / (double) kGiB, (double) host_weight_bytes_ / (double) kGiB,
                          embd_host_ ? "token_embd mapped" : "token_embd on card", (int) spill_hosts_.size(), g.n_layers,
                          (double) spill_stage_bytes_ / (double) kMiB, (long long) ctx_, (unsigned long long) n_sess, kv_name(kv_));
    } else {
        basalt::log::info("basalt museglimmer", "weights: %.2f GiB on card (%s, projections, embedding and head); context %lld x %llu sessions, %s KV",
                          (double) weight_bytes_ / (double) kGiB,
                          pack_.has_stq ? "STQ_PAIR1 + NVFP4" : (g.gguf_layers.empty() ? "NVFP4 as the release stores them" : "GGUF + NVFP4"),
                          (long long) ctx_, (unsigned long long) n_sess, kv_name(kv_));
    }
    return {};
}

model::Result MuseGlimmerModel::attach(const model::LoadRequest& req, std::vector<std::unique_ptr<model::ModelSession>>& sessions) {
    const int cards = cut_.cards();
    clear_streams_.assign((size_t) cards, nullptr);
    for (int c = 0; c < cards; ++c) {
        const core::OnDevice on(device_of(c));
        int lo = 0, hi = 0;
        cudaDeviceGetStreamPriorityRange(&lo, &hi);
        if (cudaStreamCreateWithPriority(&clear_streams_[(size_t) c], cudaStreamNonBlocking, hi) != cudaSuccess)
            return {model::Status::Error, "museglimmer: cannot create a stream"};
    }
    // what one conversation of the whole context maps on card c, its window graphs counted
    const auto one_conv = [&](int c) { return floor_shapes_[(size_t) c].plan.conv(ctx_) + kSessionGraphs; };
    for (int i = 0; i < std::max(req.sessions, 1); ++i) {
        // a slot costs only its own small buffers idle: slots past the first are made while every card's pool keeps one
        // conversation of the whole context
        bool short_of = false;
        for (int c = 0; c < cards && i > 0; ++c) {
            const core::OnDevice on(device_of(c));
            short_of |= pool_room(c) < one_conv(c) + (c == 0 ? kSessionOwn : 0) + floor_extras_[(size_t) c];
        }
        if (short_of) {
            basalt::log::info("basalt museglimmer", "%d slots of %d: the next would leave the KV pool short of one conversation of the "
                              "whole context", i, req.sessions);
            break;
        }
        std::string err;
        auto s = make_session(*this, err);
        if (!s) return {model::Status::Error, "museglimmer: " + err};
        sessions.push_back(std::move(s));
    }
    for (auto& s : sessions)
        if (model::Result r = s->prepare(); !r.ok()) return r;
    std::vector<core::KvFloorCheck> floors;
    uint64_t all = 0;
    for (int c = 0; c < cards; ++c) {
        const core::OnDevice on(device_of(c));
        const uint64_t budget = pool_room(c);
        const core::KvFloorPlan one{1, ctx_, [&, c](int64_t p) { return floor_shapes_[(size_t) c].plan.conv(p) + kSessionGraphs; }};
        if (std::string e = core::kv_pool_context_refusal(cards > 1 ? floor_shapes_[(size_t) c].label : "", one, budget); !e.empty())
            return {model::Status::Error, e};
        kv_pool(c).pool.set_budget(budget);
        all += budget;
        if (kv_floor_ != 0) {
            core::KvFloorShape held = floor_shapes_[(size_t) c];
            std::string e;
            if (!core::hold_kv_floor(kv_pool(c), kv_floor_, held, budget, e, true)) return {model::Status::Error, e};
            floors.push_back({&kv_pool(c), (uint64_t) held.plan.slots * kSessionGraphs});
        }
    }
    if (std::string e; !floors.empty() && !core::check_kv_floors(floors, e)) return {model::Status::Error, e};
    int64_t positions = INT64_MAX;   // the card that fills first
    for (int c = 0; c < cards; ++c)
        if (const uint64_t pb = position_bytes(c)) positions = std::min(positions, (int64_t) (kv_pool(c).pool.budget() / pb));
    basalt::log::info("basalt museglimmer", "KV pool: %.2f GiB%s for the running slots' logits (%.0f MiB each at least), rings and cells, "
                      "%lld positions in all (%.1f KiB each)", (double) all / (double) kGiB, cards > 1 ? " over the cards" : "",
                      (double) least_ / (double) kMiB, (long long) (positions == INT64_MAX ? 0 : positions), (double) position_bytes() / 1024.0);
    // [gguf] Each raw projection's tensor scale amax / (6 * 448), for the prompt path's one-pass NVFP4 conversion.
    // One scan a layer: non-spilled layers read their card's raw blocks; a spilled layer is staged through its slot.
    if (!pack_.geo.gguf_layers.empty()) {
        const Geometry& g = pack_.geo;
        const std::chrono::steady_clock::time_point t0 = std::chrono::steady_clock::now();
        for (int c = 0; c < cards; ++c) {
            const core::OnDevice on(device_of(c));
            for (int l = cut_.begin(c); l < cut_.end(c); ++l) {
                LayerWeights& w = layers_[(size_t) l];
                if (!w.is_gguf) continue;
                cudaStream_t st = nullptr;
                if (w.spill_idx >= 0) {
                    st = spill_stream_;
                    const int64_t slot = w.spill_idx & 1;
                    if (cudaMemcpyAsync(spill_stage_[slot], spill_hosts_[(size_t) w.spill_idx], spill_stage_bytes_,
                                        cudaMemcpyHostToDevice, st) != cudaSuccess)
                        return {model::Status::Error, "museglimmer: cannot stage a spilled GGUF layer for its tensor scale"};
                }
                for (const auto& m : gguf_projections(g)) {
                    Mat& mm = w.*m.mat;
                    kernels::iq_amax_scale(mm.ggml_type, mm.w, mm.rows, mm.K, const_cast<float*>(mm.scale), st);
                }
                if (st && cudaStreamSynchronize(st) != cudaSuccess)
                    return {model::Status::Error, "museglimmer: a GGUF layer's tensor scale kernel failed"};
            }
            if (cudaDeviceSynchronize() != cudaSuccess)
                return {model::Status::Error, "museglimmer: the GGUF projection scales failed"};
        }
        const double ms = std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - t0).count();
        basalt::log::info("basalt museglimmer", "GGUF projection scales: amax / (6 * 448) of %d layers in %.1f ms", g.n_layers, ms);
    }
    return {};
}

uint64_t MuseGlimmerModel::position_bytes(int card) const {
    const Geometry& g = pack_.geo;
    uint64_t n = 0;
    for (int l = 0; l < g.n_layers; ++l)
        if (!g.swa[(size_t) l] && (card < 0 || card_of(l) == card)) n += 2 * cell_bytes(g, kv_, false);
    return n;
}

uint64_t MuseGlimmerModel::pool_room(int card) const {
    size_t free_b = 0, total_b = 0;
    const core::OnDevice on(device_of(card));
    basalt::core::gpu_mem_info(&free_b, &total_b);
    const uint64_t spare = pool_spares_[(size_t) card];
    return free_b > spare ? free_b - spare : 0;
}

// The dry run of a start (memory_plan.hpp): plan()'s weights from the pack's tensor table and its context check against
// what they leave.
uint64_t vision_room(const Pack& pack, bool vision, bool split, bool drafter) {
    // On a single-card hybrid pack the encoder borrows the parked prompt buffer
    // and checks the live free memory for the requested resolution.
    if (!vision || (!split && !pack.geo.gguf_layers.empty())) return 0;
    vision::Geometry vg;
    std::string err;
    const core::Json* kv = pack.file.meta().get("gguf_kv");
    if (!kv || !vision::read_geometry(*kv, pack.geo.n_embd, pack.geo.rms_eps, vg, err)) return 0;
    const uint64_t region = vision::region_bytes(vg), lent = PromptPath::bytes(pack.geo, drafter, pack.has_stq);
    return region > lent ? region - lent : 0;
}

void plan_memory(const model::MemoryAsk& ask, model::MemoryPlan& p) {
    const model::LoadRequest& req = ask.req;
    const bool split = req.gpus.mode == program::GpuMode::Split && ask.cards.size() > 1;
    if (ask.cards.size() != 1 && !split) {
        p.reason = "museglimmer: the dry run covers one card or a split";
        return;
    }
    struct Read {
        Pack pack;
        std::string err;
        bool ok = false;
    };
    const Read& read = ask.reads->get<Read>([&](Read& r) { r.ok = open_pack(req.paths.front(), r.pack, r.err); });
    if (!read.ok) {
        p.reason = "museglimmer: " + read.err;
        return;
    }
    const Pack& pack = read.pack;
    const Geometry& g = pack.geo;
    const int64_t want = ask.context > 0 ? ask.context : kDefaultContext;
    const KvType kv = kv_type_of(ask.kv);
    p.kv = ask.kv;
    p.context = want;
    p.longest = g.context_length;
    if (split) {
        plan_split_memory(ask, pack, want, kv, p);
        return;
    }
    model::CardMemory c;
    c.device = ask.cards[0].device;
    c.role = "main";
    c.free = ask.cards[0].free;
    c.total = ask.cards[0].total;
    if (pack.has_stq) {
        for (const auto& [name, t] : pack.tensors) {
            if (name.starts_with("dflash.") || name.starts_with("v.")) continue;   // drafter below; vision staged in RAM
            if (t.type == kTypeBF16) {   // a norm: its fp32 factors
                c.weights += core::cuda_malloc_bytes(t.bytes * 2);
                continue;
            }
            if (name.ends_with(".ffn_up.input_scale")) continue;   // the prompt path reads gate's for both
            c.weights += core::cuda_malloc_bytes(t.bytes);
        }
        if (req.draft) c.weights += drafter_card_bytes(pack);
        c.weights += core::cuda_malloc_bytes((uint64_t) rope_lo_floats(g.hd) * 4) + core::cuda_malloc_bytes((uint64_t) rope_hi_floats(g.hd, want) * 4);
    } else {
        c.weights = full_card_weight_bytes(pack, req, want);
        SpillPlan sp;
        SpillLayout slay;
        std::string sp_err;
        if (compute_spill_plan(pack, req, c.free, ask.host_available, want, kv, sp, slay, sp_err)) {
            c.weights = c.weights > sp.vram_saved ? c.weights - sp.vram_saved : 0;
            p.host.pinned += sp.host_bytes;
        } else if (!sp_err.empty()) {
            p.why = sp_err;
        }
    }
    const program::VramReserve reserve =
        program::resolve_vram_reserve(req.vram_reserve_given, req.vram_reserve_mib, models::kMuseglimmerReserve.mib, 0);
    const bool drafter = req.draft && g.draft.layers > 0;
    c.reserve = (uint64_t) reserve.mib * kMiB + vision_room(pack, req.vision, false, drafter);
    const uint64_t n_sess = (uint64_t) std::max(req.sessions, 1);
    const uint64_t shared = shared_bytes(g, want, kv, (int) n_sess, drafter, pack.has_stq);
    const uint64_t conv = kSessionOwn + conv_bytes(g, want, kv, drafter);
    uint64_t need = shared + c.reserve + conv;
    c.workspace = shared;
    c.kv_full = conv;
    for (int l = 0; l < g.n_layers; ++l)
        if (!g.swa[(size_t) l]) c.kv_per_token += 2 * cell_bytes(g, kv, false);
    const uint64_t free_b = c.free > c.weights ? c.free - c.weights : 0;
    const core::KvFloorShape shape = kv_floor_shape(pack, kv, want, (int) n_sess, drafter, core::vmm::supported() ? core::vmm::granularity() : 0);
    if (!p.why.empty()) {
        // already refused by compute_spill_plan
    } else if (want < 1024 || (g.context_length > 0 && want > g.context_length)) {
        p.why = "--max-context " + std::to_string(want) + " is outside 1,024 .. " + std::to_string(g.context_length);
    } else if (c.weights > c.free) {
        p.why = "museglimmer: out of device memory for " + std::to_string(c.weights >> 20) + " MiB of weights, " +
                std::to_string(c.free >> 20) + " MiB are free";
    } else if (need > free_b) {
        p.why = "--max-context " + std::to_string(want) + " needs " + std::to_string(need >> 20) + " MiB, " +
                std::to_string(free_b >> 20) + " MiB available; lower --max-context";
    } else {
        std::vector<model::KvFloorLaid> laid;
        p.why = model::plan_kv_floor(req.kv_floor, {{shape, free_b - need, UINT64_MAX, 0, shape.plan.conv(want)}}, laid);
        need += laid[0].extra;
        c.kv = laid[0].bytes;
        c.kv_full = std::max(c.kv_full, c.kv);
    }
    if (p.why.empty()) {
        const uint64_t placed = attach_bytes(pack, want, kv, (int) n_sess, drafter) + c.reserve;
        const uint64_t budget = free_b > placed ? free_b - placed : 0;
        const core::KvFloorPlan one{1, want, [&](int64_t q) { return shape.plan.conv(q) + kSessionGraphs; }};
        p.why = core::kv_pool_context_refusal("", one, budget);
        if (p.why.empty() && req.kv_floor != 0) {
            std::vector<model::KvFloorLaid> laid;
            p.why = model::plan_kv_floor(req.kv_floor, {{shape, budget, budget, (uint64_t) shape.plan.slots * kSessionGraphs, 0}}, laid);
        }
    }
    p.cards.push_back(c);
    p.host.available = ask.host_available;
}

static bool selector_table(const std::string& name) {
    return name == "dflash.selector.pred" || name == "dflash.selector.succ";
}

uint64_t drafter_host_bytes(const Pack& pack) {
    uint64_t n = 0;
    for (const auto& [name, t] : pack.tensors)
        if (selector_table(name)) n += t.bytes;
    return n;
}

uint64_t drafter_card_bytes(const Pack& pack, bool map_selector) {
    uint64_t n = 0;
    for (const auto& [name, t] : pack.tensors)
        if (name.starts_with("dflash.") && !(map_selector && selector_table(name)))
            n += core::cuda_malloc_bytes(t.type == kTypeBF16 && t.shape.size() != 2 ? t.bytes * 2 : t.bytes);
    return n;
}

}  // namespace basalt::models::museglimmer
