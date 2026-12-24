// src/models/museglimmer/model.cpp - loads a Muse Glimmer pack: every weight to the main card as the release stores it, the
// norms' BF16 weights made fp32 factors, the context sized from what the weights leave, the sessions' caches from the KV
// pool.
#include "models/museglimmer/model.hpp"

#include "models/museglimmer/drafter.hpp"
#include "models/museglimmer/places.hpp"
#include "models/museglimmer/prompt.hpp"

#include "basalt/models/vram_reserve.hpp"
#include "basalt/program/flag_rules.hpp"
#include "basalt/core/alloc_granule.hpp"
#include "basalt/core/gpu_mem_info.hpp"
#include "basalt/core/vmm.hpp"
#include "basalt/core/device_copy.hpp"
#include "basalt/core/loader.hpp"
#include "basalt/core/on_device.hpp"
#include "basalt/core/start_refusal.hpp"
#include "basalt/kernels/cpu/exl3_cpu.hpp"
#include "basalt/kernels/nvfp4_planes.hpp"
#include "basalt/log.hpp"
#include "basalt/platform/file.hpp"
#include "basalt/platform/memory.hpp"

#include <cuda_runtime.h>

#include <algorithm>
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

// --kv's word as the cache format (the adapter checked it: fp16, fp8, int8 or nvfp4)
KvType kv_type_of(const std::string& kv) {
    return kv == "fp8" ? KvType::F8 : kv == "int8" ? KvType::I8 : kv == "nvfp4" ? KvType::N4 : KvType::F16;
}

// A cell of a window layer (`window`) or a global one under --kv `kv`
uint64_t cell_bytes(const Geometry& g, KvType kv, bool window) { return (uint64_t) kv_cell_bytes(layer_kv(kv, window), g.n_kv, g.hd); }

// One conversation's device caches and fixed region at `context` positions.
uint64_t conv_bytes(const Geometry& g, int64_t context, KvType kv, bool drafter, int rows, bool kv_host_vmm = false) {
    uint64_t n = pool_fixed_bytes(g, drafter, rows);
    for (int l = 0; l < g.n_layers; ++l) {
        if (kv_host_vmm && !g.swa[(size_t) l]) continue;
        n += 2 * cell_bytes(g, kv, g.swa[(size_t) l]) * (g.swa[(size_t) l] ? (uint64_t) ring_cells(g) : (uint64_t) context);
    }
    return n;
}

uint64_t conv_host_bytes(const Geometry& g, int64_t context, KvType kv) {
    uint64_t n = 0;
    for (int l = 0; l < g.n_layers; ++l)
        if (!g.swa[(size_t) l]) n += 2 * cell_bytes(g, kv, false) * (uint64_t) context;
    return n;
}

// The optional second buffer must leave room for the rest of the requested KV pool.
bool staging_fits(uint64_t need, uint64_t free_b, const core::KvFloorPlan& plan, int64_t floor) {
    if (need > free_b) return false;
    if (floor == 0) return true;
    const uint64_t bytes = plan.bytes(floor), held = plan.conv(plan.context);
    return bytes <= held || bytes - held <= free_b - need;
}

int global_layers(const Geometry& g) {
    int n = 0;
    for (int l = 0; l < g.n_layers; ++l) n += g.swa[(size_t) l] ? 0 : 1;
    return n;
}

// `--kv-resident auto` on one card is placed as `--kv-resident 0` is, every cell in VRAM: token_embd leaves the card before
// any global layer does. What the check after it counts past that placement (the window graphs, the pool's page rounding,
// kAutoUncounted, an image encoder's modules past their estimate) comes off the free bytes, or a card short of it alone
// would keep the embedding and spill layers.
SingleCardPlacement plan_auto_placement(const Pack& pack, const model::LoadRequest& req, int64_t want, KvType kv, uint64_t free_vram,
                                        bool vram_known, std::optional<uint64_t> host_pinnable, uint64_t adapter_bytes) {
    constexpr uint64_t kPast = kSessionGraphs + kAutoUncounted + 80 * kMiB;
    model::LoadRequest device = req;
    device.kv_host_vmm = device.kv_host_vmm_auto = false;
    return plan_single_card_placement(pack, device, want, kv, free_vram > kPast ? free_vram - kPast : 0, vram_known, host_pinnable,
                                      adapter_bytes);
}

}  // namespace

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
// Why this pack or this start takes no adapter; null: it does.
const char* no_adapters(const Pack& pack, const model::LoadRequest& req) {
    return pack.mx8 || pack.has_stq ? "--adapter: this pack's 8-bit or STQ projections take no adapter, the NVFP4 pack does"
           : req.gpus.mode == program::GpuMode::Split && req.gpus.cards.size() > 1 ? "--adapter: this model's layer split takes no adapter"
                                                                                   : nullptr;
}
uint64_t logits_bytes(const Geometry& g, int rows) { return (uint64_t) rows * g.n_vocab * 4 + 1024; }
uint64_t ring_stride(const DraftGeometry& d) { return ((uint64_t) draft_ring_cells(d) * d.n_kv * d.hd * 2 + 255) & ~(uint64_t) 255; }
}  // namespace

uint64_t pool_fixed_bytes(const Geometry& g, bool drafter, int rows) {
    return logits_bytes(g, rows) + (drafter && g.draft.layers > 0 ? 2 * (uint64_t) g.draft.layers * ring_stride(g.draft) : 0);
}

void pool_draft_rings(const Geometry& g, int rows, uint8_t* at, std::vector<uint16_t*>& dk, std::vector<uint16_t*>& dv) {
    const uint64_t st = ring_stride(g.draft);
    uint8_t* p = at + logits_bytes(g, rows);
    dk.assign((size_t) g.draft.layers, nullptr);
    dv.assign((size_t) g.draft.layers, nullptr);
    for (int l = 0; l < g.draft.layers; ++l) {
        dk[(size_t) l] = (uint16_t*) (p + 2 * (uint64_t) l * st);
        dv[(size_t) l] = (uint16_t*) (p + (2 * (uint64_t) l + 1) * st);
    }
}

void window_workspace(const Geometry& g, size_t& partial, size_t& tickets, bool mx8) {
    namespace wg = basalt::kernels::wgemm;
    partial = tickets = 0;
    const int64_t E = g.n_embd, qd = (int64_t) g.n_head * g.hd, kd = (int64_t) g.n_kv * g.hd;
    wg::Call c[6];
    for (wg::Call& x : c) x.fmt = wg::Format::Nvfp4;
    c[0].K = E, c[0].m[0].rows = 2 * qd + 2 * kd;                               // the stacked attention projections
    c[1].K = qd, c[1].m[0].rows = E;                                            // the output projection
    c[2].K = E, c[2].m[0].rows = c[2].m[1].rows = g.n_ff, c[2].n = 2, c[2].epi = wg::Epilogue::SwiGLU;   // gate and up
    c[3].K = g.n_ff, c[3].m[0].rows = E;                                        // down
    c[4].K = E, c[4].m[0].rows = g.vocab_rows();                                // the head
    if (g.adapter_rank > 0) c[5].K = E, c[5].m[0].rows = g.n_ff;                // gate or up alone, before an adapter's step
    size_t p = 0, t = 0;
    if (!mx8) {   // an 8-bit pack's text products are not window_gemm's
        for (const wg::Call& x : c) {
            if (x.K == 0) continue;
            wg::workspace_need(x, p, t);
            partial = std::max(partial, p);
            tickets = std::max(tickets, t);
        }
    }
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
    release_dev_from(0);
    if (embd_host_) cudaFreeHost(embd_host_);
    if (fd_ >= 0) platform::close_fd(fd_);
}

void MuseGlimmerModel::release_dev_from(size_t mark) {
    for (size_t i = dev_.size(); i > mark; --i) {
        const auto& [d, p] = dev_[i - 1];
        const core::OnDevice on(d);
        cudaFree(p);
    }
    if (mark < dev_.size()) dev_.resize(mark);
    load_dev_ = device_;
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

// An 8-bit pack's matrix: its MXFP8 blocks as stored, one read; no tensor scale.
bool MuseGlimmerModel::mx8_mat(const std::string& name, int64_t rows, int64_t K, core::LoadPlan& reads, int file, Mat& m,
                               std::string& err) {
    const TensorRef* t = pack_.find(name + ".weight");
    if (!t || t->type != kTypeMxfp8 || K % 128 || rows % 16 || t->bytes != mx8_bytes(rows, K) || t->shape.size() != 2 ||
        (int64_t) t->shape[0] != K || (int64_t) t->shape[1] != rows) {
        err = name + ".weight" + (t ? " is not MXFP8 [" + std::to_string(rows) + "][" + std::to_string(K) + "]" : " is missing");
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
    m.scale = nullptr;
    m.rows = rows;
    m.K = K;
    weight_bytes_ += t->bytes;
    return true;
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
        stq.window = basalt::kernels::cpu::stq_pair_window(t->type);
        stq.bytes = t->bytes;
        weight_bytes_ += t->bytes;
        return true;
    }
    return mat(name, rows, K, reads, file, nv, err);
}

bool prompt_aliases_two(const Geometry& g, int64_t context, KvType kv) {
    const size_t kd = (size_t) g.n_kv * g.hd;
    const size_t min_b = host_vmm_alias_bytes(g, context, kv);
    const size_t min_floats = (min_b + sizeof(float) - 1) / sizeof(float);
    const size_t stage_bytes =
        std::max({(size_t) kChunk * (size_t) g.n_embd, ((size_t) context * kd + 1) / 2, min_floats}) * sizeof(float);
    const size_t cell_b = (size_t) kv_cell_bytes(kv, g.n_kv, g.hd);
    const size_t stride = (((size_t) context * cell_b) + 255) & ~(size_t) 255;
    return stride + (size_t) context * cell_b <= stage_bytes;
}

uint64_t shared_bytes(const Geometry& g, int64_t context, KvType kv, int sessions, bool drafter, bool has_stq, bool mx8,
                      int rows, bool kv_host_vmm, int kv_stage_slots, bool text_split) {
    Pack p;
    p.geo = g;
    p.has_stq = has_stq;
    p.mx8 = mx8;
    return attach_bytes(p, context, kv, sessions, drafter, rows, kv_host_vmm, kv_stage_slots, text_split) + 256 * kMiB;
}

SingleCardPlacement plan_single_card_placement(const Pack& pack, const model::LoadRequest& req, int64_t want, KvType kv,
                                               uint64_t free_vram, bool vram_known, std::optional<uint64_t> host_pinnable,
                                               uint64_t adapter_bytes) {
    const Geometry& g = pack.geo;
    const bool drafter = req.draft && g.draft.layers > 0;
    const bool kv_host_vmm = req.kv_host_vmm && core::vmm::host_granularity() > 0;
    const program::VramReserve reserve =
        program::resolve_vram_reserve(req.vram_reserve_given, req.vram_reserve_mib, models::kMuseglimmerReserve.mib, 0);
    const int64_t stage_cells = kv_host_vmm ? want : 0;
    const uint64_t n_sess = (uint64_t) std::max(req.sessions, 1);
    const int rows = verify_rows(pack, req, false);
    const uint64_t packed_w = packed_card_weight_bytes(pack, req, want) + adapter_bytes;
    const uint64_t res_b = (uint64_t) reserve.mib * kMiB + vision_room(pack, req.vision, drafter, stage_cells);
    const uint64_t conv_b = kSessionOwn + conv_bytes(g, want, kv, drafter, rows, kv_host_vmm);
    int alloc_slots = 0;
    if (kv_host_vmm) {
        if (n_sess == 1 && prompt_aliases_two(g, want, kv)) {
            alloc_slots = 0;
        } else {
            const uint64_t free_b0 = vram_known && free_vram > packed_w ? free_vram - packed_w : 0;
            const core::KvFloorShape shape = kv_floor_shape(pack, kv, want, (int) n_sess, drafter, rows,
                                                            core::vmm::supported() ? core::vmm::granularity() : 0, 0, -1, true, kv_host_vmm);
            const uint64_t need2 = shared_bytes(g, want, kv, (int) n_sess, drafter, pack.has_stq, pack.mx8, rows, kv_host_vmm, 2) + res_b + conv_b;
            alloc_slots = staging_fits(need2, free_b0, shape.plan, req.kv_floor) ? 2 : (n_sess == 1 ? 0 : 1);
        }
    }
    std::optional<uint64_t> embd_pinnable = host_pinnable;
    if (kv_host_vmm && embd_pinnable.has_value()) {
        const uint64_t kv_host_b = n_sess * conv_host_bytes(g, want, kv);
        *embd_pinnable = *embd_pinnable > kv_host_b ? *embd_pinnable - kv_host_b : 0;
    }
    return decide_single_card_placement(
        pack,
        packed_w,
        shared_bytes(g, want, kv, (int) n_sess, drafter, pack.has_stq, pack.mx8, rows, kv_host_vmm, alloc_slots),
        res_b,
        conv_b,
        free_vram,
        vram_known,
        embd_pinnable);
}

bool MuseGlimmerModel::mat_host_mapped(const std::string& name, int64_t rows, int64_t K, core::LoadPlan& reads, int file, Mat& m,
                                       std::string& err) {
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
    host_embedding_bytes_ += t->bytes;
    m.scale = small_f32(name + ".scale", reads, file, err);
    return m.scale != nullptr;
}

bool MuseGlimmerModel::mat_into_dev(const std::string& name, int64_t rows, int64_t K, core::LoadPlan& reads, int file, void* dev_dst,
                                    Mat& m, std::string& err) {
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

model::Result MuseGlimmerModel::plan(const model::LoadRequest& req, core::LoadPlan& reads, std::vector<std::unique_ptr<model::ModelSession>>&) {
    if (req.paths.empty()) return {model::Status::Error, "museglimmer: no model path"};
    std::string err;
    const std::string& path = req.paths.front();
    if (!open_pack(path, pack_, err)) return {model::Status::Error, "museglimmer: " + err};
    adapter::Cost adapter_cost;
    if (!req.adapters.empty()) {   // read before any weight moves
        if (const char* off = no_adapters(pack_, req); off != nullptr) return {model::Status::Error, core::refuse_settings(off)};
        if (!adapter::cost(adapter_places(pack_.geo), req.adapters, adapter_cost, err)) return {model::Status::Error, core::refuse_settings("--adapter: " + err)};
        if (!bank_.read(adapter_places(pack_.geo), req.adapters, err)) return {model::Status::Error, core::refuse_settings("--adapter: " + err)};
        pack_.geo.adapter_rank = std::max(1, bank_.max_rank());
    }
    flags_ = req;
    cudaGetDevice(&device_);
    load_dev_ = device_;
    kv_ = kv_type_of(req.kv);
    kv_host_vmm_ = req.kv_host_vmm && core::vmm::host_granularity() > 0;
    if (req.kv_host_vmm && !kv_host_vmm_)
        basalt::log::warn("basalt museglimmer", "--kv-resident %s requested, but host NUMA VMM is unavailable; using VRAM KV cells",
                          req.kv_host_vmm_auto ? "auto" : "host");
    const Geometry& g = pack_.geo;
    const int64_t want = req.max_context > 0 ? req.max_context : kDefaultContext;
    // [split] the cut before the weights: each layer's weights and cells on its card
    cut_ = CardCut{};
    cut_.n_layers = g.n_layers;
    cut_.devices = {device_};
    model::GpuCards split_cards = req.gpus;
    if (req.gpus.mode == program::GpuMode::Split && req.gpus.cards.size() > 1) {
        split_want_ = want;
        split_rows_ = split_verify_rows(pack_, req, want, kv_, split_cards);
        split_vision_ = vision_room(pack_, req.vision, req.draft && g.draft.layers > 0, kv_host_vmm_ ? want : 0);
        if (!split_open(split_cards, err)) return {model::Status::Error, err};
    }
    // `auto` on one card starts as `--kv-resident 0`, every cell in VRAM; the free memory measured beside the placed weights
    // decides below whether global layers spill.
    const bool kv_auto = kv_host_vmm_ && req.kv_host_vmm_auto && !cut_.split();
    if (kv_auto) kv_host_vmm_ = false;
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

    // Keep token_embd in mapped pinned host RAM on single-card loads whose weights + workspace + one conversation exceed free VRAM.
    bool map_embd_host = false;
    if (!cut_.split() && !pack_.mx8) {
        size_t free_b0 = 0, total_b0 = 0;
        const cudaError_t mem_err = basalt::core::gpu_mem_info(&free_b0, &total_b0);
        if (mem_err != cudaSuccess) {
            (void) cudaGetLastError();
            basalt::log::warn("basalt museglimmer", "could not query free VRAM before placement (%s); keeping token_embd on device",
                              cudaGetErrorString(mem_err));
        }
        const std::optional<uint64_t> host_pinnable = basalt::platform::known_pinnable_memory();
        const SingleCardPlacement pl =
            kv_auto ? plan_auto_placement(pack_, req, want, kv_, (uint64_t) free_b0, mem_err == cudaSuccess, host_pinnable, adapter_cost.dense)
                    : plan_single_card_placement(pack_, req, want, kv_, (uint64_t) free_b0, mem_err == cudaSuccess, host_pinnable, adapter_cost.dense);
        map_embd_host = pl.map_embd_host;
    }

    if (pack_.mx8) {
        if (!mx8_mat("token_embd", Vr, E, reads, file, embd_, err) || !mx8_mat("output", Vr, E, reads, file, head_, err))
            return fail(err);
    } else {
        if (map_embd_host) {
            if (!mat_host_mapped("token_embd", Vr, E, reads, file, embd_, err)) return fail(err);
        } else {
            if (!mat("token_embd", Vr, E, reads, file, embd_, err)) return fail(err);
        }
        if (!mat("output", Vr, E, reads, file, head_, err)) return fail(err);
    }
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
    if (pack_.has_stq) {
        for (int c = 0; c < cut_.cards(); ++c) {
            const core::OnDevice on(device_of(c));
            stq_dense_prepare_device();
        }
    }
    load_dev_ = device_;
    if (adapters() != nullptr) {
        if (!bank_.upload(err) || !bank_.holds(0, g.n_layers, true, err)) return fail(err);
        if (bank_.touches(embed_place(g))) {
            const std::vector<float> one((size_t) E, 1.0f);
            ones_ = (float*) device_buf((uint64_t) E * 4);
            if (!ones_ || core::device_copy(ones_, one.data(), one.size() * 4, cudaMemcpyHostToDevice) != cudaSuccess)
                return fail("out of device memory for the adapters");
        }
    }

    // [vision] the tower's weights staged in page-locked RAM; it keeps none of the card: a request's pictures borrow their
    // region from the prompt path's buffers (Session::encode_image) and give it back; only what those do not cover of the
    // region stays free beside the caches. What staging leaves on the card (the encoder's kernels, streams and product
    // handle) comes out of the card's spare, which is there for the kernels' modules: at most half of it, so the graphs
    // and scratch allocated after the plan keep the other half.
    const program::VramReserve reserve =
        program::resolve_vram_reserve(req.vram_reserve_given, req.vram_reserve_mib, models::kMuseglimmerReserve.mib, 0);
    const uint64_t asked = (uint64_t) reserve.mib * kMiB;
    uint64_t vision_extra = 0, vision_modules = 0;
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
        size_t before = 0, after = 0, total = 0;
        basalt::core::gpu_mem_info(&before, &total);
        if (!vis_.stage(vg, fd_, find, err)) return fail("vision: " + err);
        basalt::core::gpu_mem_info(&after, &total);
        vision_modules = std::min<uint64_t>(before > after ? before - after : 0, asked / 2);
        const int64_t stage_cells = kv_host_vmm_ ? want : 0;
        vision_extra = vision_room(pack_, true, has_drafter(), stage_cells);
        basalt::log::info("basalt museglimmer", "image encoder: %.2f GiB staged in page-locked RAM (its kernels' %.0f MiB inside the "
                          "card's spare), a request's pictures take %.2f GiB of the card while they are read, %.2f GiB of it lent by "
                          "the prompt path's buffers",
                          (double) vis_.weights_bytes() / (double) kGiB, (double) vision_modules / (double) kMiB,
                          (double) vis_.region_bytes() / (double) kGiB,
                          (double) PromptPath::bytes(g, has_drafter(), pack_.has_stq, stage_cells, pack_.mx8) / (double) kGiB);
    }

    // the context: what the weights leave, less the card's spare
    if (want < 1024 || (g.context_length > 0 && want > g.context_length))
        return fail("--max-context " + std::to_string(want) + " is outside 1,024 .. " + std::to_string(g.context_length));
    const size_t dev_mark = dev_.size();
    const uint64_t weight_mark = weight_bytes_;
    const LayerSlab slab = make_layer_slab(g);
    auto place_layers = [&](core::LoadPlan& layer_reads) -> bool {
        const int layer_file = layer_reads.file_fd(fd_);
        layers_.assign((size_t) g.n_layers, LayerWeights{});
        layer_bytes_.clear();
        weight_bytes_ = weight_mark;
        for (int l = 0; l < g.n_layers; ++l) {
            LayerWeights& w = layers_[(size_t) l];
            const std::string b = "blk." + std::to_string(l) + ".";
            w.sh = g.shape(l);
            load_dev_ = device_of(card_of(l));
            w.rope = w.sh.window > 0 ? rope_swa_[(size_t) card_of(l)] : rope_full_;
            const uint64_t before = weight_bytes_;
            if (pack_.mx8) {
                if (!mx8_mat(b + "attn_qgkv", 2 * qd + 2 * kd, E, layer_reads, layer_file, w.qgkv, err) ||
                    !mx8_mat(b + "attn_output", E, qd, layer_reads, layer_file, w.o, err) ||
                    !mx8_mat(b + "ffn_gate_up", 2 * (int64_t) g.n_ff, E, layer_reads, layer_file, w.gate_up, err) ||
                    !mx8_mat(b + "ffn_down", E, g.n_ff, layer_reads, layer_file, w.down, err))
                    return false;
            } else if (layer_nvfp4_packable(pack_, l)) {
                uint8_t* dbase = static_cast<uint8_t*>(device_buf(slab.slab_bytes));
                if (!dbase) {
                    err = "out of device memory loading layer " + std::to_string(l);
                    return false;
                }
                if (!mat_into_dev(b + "attn_qgkv", 2 * qd + 2 * kd, E, layer_reads, layer_file, dbase + slab.off_qgkv, w.qgkv, err) ||
                    !mat_into_dev(b + "attn_output", E, qd, layer_reads, layer_file, dbase + slab.off_o, w.o, err) ||
                    !mat_into_dev(b + "ffn_gate", g.n_ff, E, layer_reads, layer_file, dbase + slab.off_gate, w.gate, err) ||
                    !mat_into_dev(b + "ffn_up", g.n_ff, E, layer_reads, layer_file, dbase + slab.off_up, w.up, err) ||
                    !mat_into_dev(b + "ffn_down", E, g.n_ff, layer_reads, layer_file, dbase + slab.off_down, w.down, err))
                    return false;
            } else if (!proj_mat(b + "attn_qgkv", 2 * qd + 2 * kd, E, layer_reads, layer_file, w.qgkv, w.stq_qgkv, err) ||
                !proj_mat(b + "attn_output", E, qd, layer_reads, layer_file, w.o, w.stq_o, err) ||
                !proj_mat(b + "ffn_gate", g.n_ff, E, layer_reads, layer_file, w.gate, w.stq_gate, err) ||
                !proj_mat(b + "ffn_up", g.n_ff, E, layer_reads, layer_file, w.up, w.stq_up, err) ||
                !proj_mat(b + "ffn_down", E, g.n_ff, layer_reads, layer_file, w.down, w.stq_down, err))
                return false;
            const bool g_stq = w.stq_gate.blob != nullptr, u_stq = w.stq_up.blob != nullptr, d_stq = w.stq_down.blob != nullptr;
            if (g_stq != u_stq || g_stq != d_stq) {
                err = b + "ffn: mixed STQ_PAIR1 and NVFP4 within one layer's MLP is not supported";
                return false;
            }
            layer_bytes_.push_back(weight_bytes_ - before);
            // [split] a layer's attention norm runs in the layer before's ffn_end (layer 0's in the embedding's step): on that
            // layer's card
            load_dev_ = device_of(card_of(std::max(l - 1, 0)));
            w.attn_norm = norm(b + "attn_norm.weight", true, err);
            load_dev_ = device_of(card_of(l));
            if (!w.attn_norm || !(w.post_attn = norm(b + "post_attention_norm.weight", true, err)) ||
                !(w.ffn_norm = norm(b + "ffn_norm.weight", true, err)) || !(w.post_ffw = norm(b + "post_ffw_norm.weight", true, err)))
                return false;
            if (pack_.mx8) continue;   // no static activation scales: the prompt path rounds an 8-bit pack's rows per block
            const bool need_gu_scale = !w.stq_gate.blob || !w.stq_up.blob;
            const bool need_down_scale = !w.stq_down.blob;
            if (need_gu_scale || pack_.find(b + "ffn_gate.input_scale")) {
                if (!(w.in_gate_up = small_f32(b + "ffn_gate.input_scale", layer_reads, layer_file, err))) return false;
            }
            if (need_down_scale || pack_.find(b + "ffn_down.input_scale")) {
                if (!(w.in_down = small_f32(b + "ffn_down.input_scale", layer_reads, layer_file, err))) return false;
            }
        }
        load_dev_ = device_;
        return true;
    };
    pools_.clear();
    for (int c = 0; c < cut_.cards(); ++c) pools_.push_back(std::make_unique<core::SharedKvPool>());
    if (cut_.split()) {
        if (req.kv_host_vmm_auto)
            return fail("--kv-resident auto is not supported with --gpu-mode split; use --kv-resident host");
        const bool can_retry = split_auto_cut(split_cards);
        for (int attempt = 0;; ++attempt) {
            core::LoadPlan layer_reads;
            if (!place_layers(layer_reads)) return fail(err);
            SplitFitMiss miss;
            model::Result fit = split_fit(want, vision_extra, vision_modules, &miss);
            if (!fit.ok() && split_rows_ > kRows) {
                // The measured free memory or the requested pool floor can leave less room than the cut predicted.
                split_rows_ = kRows;
                fit = split_fit(want, vision_extra, vision_modules, &miss);
            }
            if (fit.ok()) {
                host_vmm_layer_.assign((size_t) g.n_layers, 0);
                if (kv_host_vmm_) {
                    for (int l = 0; l < g.n_layers; ++l)
                        if (!g.swa[(size_t) l]) host_vmm_layer_[(size_t) l] = 1;
                }
                reads.append(layer_reads);
                return fit;
            }
            if (!can_retry || miss.shortfall() == 0 || attempt + 1 >= g.n_layers) return fit;
            const model::SplitCut prev = split_placement();
            if (!tighten_split_cards(split_cards, prev, asked, miss.card, miss.shortfall())) return fit;
            release_dev_from(dev_mark);
            std::string retry_err;
            if (!split_open(split_cards, retry_err) || split_placement().first == prev.first) return fit;
            basalt::log::info("basalt museglimmer", "gpu-mode split: %s short by %llu MiB at %s; retrying with %s",
                              split_cards.cards[(size_t) miss.card].label.c_str(),
                              (unsigned long long) ((miss.shortfall() + kMiB - 1) >> 20),
                              model::cut_layers(prev, (size_t) miss.card, g.n_layers).c_str(),
                              model::cut_layers(split_placement(), (size_t) miss.card, g.n_layers).c_str());
        }
    }
    core::LoadPlan layer_reads;
    if (!place_layers(layer_reads)) return fail(err);
    reads.append(layer_reads);
    size_t free_b = 0, total_b = 0;
    if (const cudaError_t mem_err = basalt::core::gpu_mem_info(&free_b, &total_b); mem_err != cudaSuccess) {
        (void) cudaGetLastError();
        return fail(std::string("cannot query free VRAM: ") + cudaGetErrorString(mem_err));
    }
    program::log_vram_reserve("basalt museglimmer", reserve);
    const uint64_t spare = asked > vision_modules ? asked - vision_modules : 0;   // [vision]
    const uint64_t n_sess = (uint64_t) std::max(req.sessions, 1);
    card_spare_ = spare;
    pool_spares_ = {spare + vision_extra};
    const auto one_conv_with = [&](int alloc_slots) {
        return shared_bytes(g, want, kv_, (int) n_sess, has_drafter(), pack_.has_stq, pack_.mx8, verify_rows(), kv_host_vmm_,
                            alloc_slots) +
               spare + vision_extra + kSessionOwn + conv_bytes(g, want, kv_, has_drafter(), verify_rows(), kv_host_vmm_);
    };
    const uint64_t gran = core::vmm::supported() ? core::vmm::granularity() : 0;
    if (req.kv_floor != 0 && gran == 0) return fail("--kv-pool " + core::kv_floor_text(req.kv_floor) + " needs the driver's virtual memory management");
    kv_floor_ = req.kv_floor;
    if (kv_auto) {
        const core::KvFloorShape dev = kv_floor_shape(pack_, kv_, want, (int) n_sess, has_drafter(), verify_rows(), gran);
        const uint64_t workspace = shared_bytes(g, want, kv_, (int) n_sess, has_drafter(), pack_.has_stq, pack_.mx8, verify_rows(), false, 0);
        const uint64_t conv = kSessionOwn + conv_bytes(g, want, kv_, has_drafter(), verify_rows());
        if (!device_kv_fits(dev, kv_floor_, workspace, spare + vision_extra + kAutoUncounted, conv, free_b)) {
            // host staging widens the prompt path's planes, which then lend the image encoder more of its region
            kv_host_vmm_ = true;
            vision_extra = vision_room(pack_, req.vision, has_drafter(), want);
            pool_spares_ = {spare + vision_extra};
        }
    }
    floor_shape_ = kv_floor_shape(pack_, kv_, want, (int) n_sess, has_drafter(), verify_rows(), gran, 0, -1, true, kv_host_vmm_);
    floor_shapes_ = {floor_shape_};
    int alloc_slots = 0;
    kv_alias_prompt_ = false;
    kv_stage_slots_ = 0;
    if (kv_host_vmm_) {
        if (n_sess == 1) {
            if (prompt_aliases_two(g, want, kv_)) {
                kv_alias_prompt_ = true;
                kv_stage_slots_ = 2;
            } else if (staging_fits(one_conv_with(2), free_b, floor_shape_.plan, kv_floor_)) {
                kv_stage_slots_ = alloc_slots = 2;
            } else {
                kv_alias_prompt_ = true;
                kv_stage_slots_ = 1;
            }
        } else {
            alloc_slots = staging_fits(one_conv_with(2), free_b, floor_shape_.plan, kv_floor_) ? 2 : 1;
            kv_stage_slots_ = alloc_slots;
        }
    }
    const uint64_t one_conv = one_conv_with(alloc_slots);
    if (one_conv > free_b)
        return {model::Status::Error, core::refuse_settings("--max-context " + std::to_string(want) + " needs " + std::to_string(one_conv >> 20) +
                                                            " MiB, " + std::to_string(free_b >> 20) + " MiB available; lower --max-context")};
    std::vector<model::KvFloorLaid> laid;
    if (const std::string e = model::plan_kv_floor(req.kv_floor, {{floor_shape_, free_b - one_conv, UINT64_MAX, 0, floor_shape_.plan.conv(want)}}, laid);
        !e.empty())
        return {model::Status::Error, e};
    floor_extras_ = {laid[0].extra};
    ctx_ = want;
    std::string mix_err;
    assign_host_vmm_layers(pack_, want, kv_, has_drafter(), verify_rows(), gran, (int) n_sess, free_b, one_conv,
                           req.kv_floor, kv_host_vmm_, req.kv_host_vmm_auto, host_vmm_layer_, floor_shape_,
                           floor_shapes_, floor_extras_[0], mix_err);
    if (!mix_err.empty()) return {model::Status::Error, mix_err};
    const char* fmt = pack_.has_stq ? "STQ_PAIR1 + NVFP4" : pack_.mx8 ? "MXFP8" : "NVFP4";
    const int globals = global_layers(g), spilled = host_vmm_layers();
    if (kv_auto && !kv_host_vmm_)
        basalt::log::info("basalt museglimmer", "host-VMM auto: the whole KV fits, all %d global layers in VRAM", globals);
    else if (kv_auto)
        basalt::log::info("basalt museglimmer", "host-VMM auto: %d of %d global layers in VRAM, %d in host NUMA VMM",
                          globals - spilled, globals, spilled);
    const std::string kv_note =
        kv_host_vmm_ ? " (" + std::to_string(spilled) + " of " + std::to_string(globals) + " global layers in host NUMA VMM)" : std::string();
    if (host_embedding_bytes_ > 0)
        basalt::log::info("basalt museglimmer", "weights: %.2f GiB %s on card + %.2f GiB in pinned RAM (token_embd mapped); context %lld x %llu sessions, %s KV%s",
                          (double) weight_bytes_ / (double) kGiB, fmt, (double) host_embedding_bytes_ / (double) kGiB, (long long) ctx_, (unsigned long long) n_sess, kv_name(kv_), kv_note.c_str());
    else
        basalt::log::info("basalt museglimmer", "weights: %.2f GiB of %s on the card (projections, embedding and head); context %lld x %llu sessions, %s KV%s",
                          (double) weight_bytes_ / (double) kGiB, fmt, (long long) ctx_, (unsigned long long) n_sess, kv_name(kv_), kv_note.c_str());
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
    const uint64_t active_slots = std::max<uint64_t>((uint64_t) sessions.size(), 1);
    for (int c = 0; c < cards; ++c) {
        const core::OnDevice on(device_of(c));
        const uint64_t per_slot = one_conv(c);
        const uint64_t max_need = per_slot > 0 && active_slots > UINT64_MAX / per_slot ? UINT64_MAX : active_slots * per_slot;
        const uint64_t budget = cap_kv_pool_budget(pool_room(c), max_need);
        const core::KvFloorPlan one{1, ctx_, [&, c](int64_t p) { return floor_shapes_[(size_t) c].plan.conv(p) + kSessionGraphs; }};
        if (std::string e = core::kv_pool_context_refusal(cards > 1 ? floor_shapes_[(size_t) c].label : "", one, budget); !e.empty())
            return {model::Status::Error, e};
        kv_pool(c).pool.set_budget(budget);
        all += budget;
        if (kv_floor_ != 0) {
            core::KvFloorShape held = floor_shapes_[(size_t) c];
            std::string e;
            if (!core::hold_kv_floor(kv_pool(c), kv_floor_, held, budget, e, true)) return {model::Status::Error, e};
            floors.push_back({&kv_pool(c), active_slots * kSessionGraphs});
        }
    }
    if (std::string e; !floors.empty() && !core::check_kv_floors(floors, e)) return {model::Status::Error, e};
    if (kv_host_vmm_) {
        const uint64_t hpb = host_position_bytes();
        const int globals = global_layers(pack_.geo), spilled = host_vmm_layers();
        basalt::log::info("basalt museglimmer",
                          "KV pool: %.2f GiB%s for the running slots' logits (%.0f MiB each at least)%s; "
                          "%d of %d global layers in host NUMA VMM (up to %lld positions/slot, %.1f KiB each, %.2f GiB at full)",
                          (double) all / (double) kGiB, cards > 1 ? " over the cards" : "",
                          (double) least_ / (double) kMiB, spilled < globals ? ", window rings and the other global layers" : " and window rings",
                          spilled, globals, (long long) ctx_, (double) hpb / 1024.0,
                          (double) (hpb * (uint64_t) ctx_) / (double) kGiB);
    } else {
        int64_t positions = INT64_MAX;   // the card that fills first
        for (int c = 0; c < cards; ++c)
            if (const uint64_t pb = position_bytes(c)) positions = std::min(positions, (int64_t) (kv_pool(c).pool.budget() / pb));
        const int64_t capped_positions = cap_kv_pool_positions(positions == INT64_MAX ? 0 : positions, (int64_t) sessions.size(), ctx_);
        basalt::log::info("basalt museglimmer", "KV pool: %.2f GiB%s for the running slots' logits (%.0f MiB each at least), rings and cells, "
                          "%lld positions in all (%.1f KiB each)", (double) all / (double) kGiB, cards > 1 ? " over the cards" : "",
                          (double) least_ / (double) kMiB, (long long) capped_positions, (double) position_bytes() / 1024.0);
    }
    return {};
}

int MuseGlimmerModel::host_vmm_layers() const {
    if (!kv_host_vmm_) return 0;
    int n = 0;
    for (uint8_t h : host_vmm_layer_) n += h ? 1 : 0;
    return n;
}

uint64_t MuseGlimmerModel::position_bytes(int card) const {
    const Geometry& g = pack_.geo;
    uint64_t n = 0;
    for (int l = 0; l < g.n_layers; ++l)
        if (!g.swa[(size_t) l] && !layer_host_vmm(l) && (card < 0 || card_of(l) == card))
            n += 2 * cell_bytes(g, kv_, false);
    return n;
}

uint64_t MuseGlimmerModel::host_position_bytes(int card) const {
    const Geometry& g = pack_.geo;
    uint64_t n = 0;
    for (int l = 0; l < g.n_layers; ++l)
        if (!g.swa[(size_t) l] && (!kv_host_vmm_ || layer_host_vmm(l)) && (card < 0 || card_of(l) == card))
            n += 2 * cell_bytes(g, kv_, false);
    return n;
}

uint64_t MuseGlimmerModel::pool_room(int card) const {
    size_t free_b = 0, total_b = 0;
    const core::OnDevice on(device_of(card));
    if (basalt::core::gpu_mem_info(&free_b, &total_b) != cudaSuccess) {
        (void) cudaGetLastError();
        return 0;
    }
    const uint64_t spare = pool_spares_[(size_t) card];
    return free_b > spare ? free_b - spare : 0;
}

// The dry run of a start (memory_plan.hpp): plan()'s weights from the pack's tensor table and its context check against
// what they leave.
uint64_t vision_room(const Pack& pack, bool vision, bool drafter, int64_t stage_cells) {
    if (!vision) return 0;
    vision::Geometry vg;
    std::string err;
    const core::Json* kv = pack.file.meta().get("gguf_kv");
    if (!kv || !vision::read_geometry(*kv, pack.geo.n_embd, pack.geo.rms_eps, vg, err)) return 0;
    const uint64_t region = vision::region_bytes(vg);
    const uint64_t lent = PromptPath::bytes(pack.geo, drafter, pack.has_stq, stage_cells, pack.mx8);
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
    Pack pack = read.pack;
    adapter::Cost adapters;
    if (!req.adapters.empty()) {
        std::string why = no_adapters(pack, req) != nullptr ? no_adapters(pack, req) : "";
        if (why.empty() && !adapter::cost(adapter_places(pack.geo), req.adapters, adapters, why)) why = "--adapter: " + why;
        if (!why.empty()) {
            p.why = why;
            return;
        }
        pack.geo.adapter_rank = std::max(1, adapters.rank);
    }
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
    const bool drafter = req.draft && g.draft.layers > 0;
    bool kv_host_vmm = req.kv_host_vmm && core::vmm::host_granularity() > 0;
    const bool kv_auto = kv_host_vmm && req.kv_host_vmm_auto;
    const uint64_t gran = core::vmm::supported() ? core::vmm::granularity() : 0;
    const uint64_t n_sess = (uint64_t) std::max(req.sessions, 1);
    const int rows = verify_rows(pack, req, false);
    const std::optional<uint64_t> host_pinnable =
        ask.host_pinnable.has_value()
            ? ask.host_pinnable
            : (ask.host_available > 0 ? std::optional<uint64_t>{ask.host_available} : std::nullopt);
    const SingleCardPlacement pl = kv_auto ? plan_auto_placement(pack, req, want, kv, c.free, true, host_pinnable, adapters.dense)
                                           : plan_single_card_placement(pack, req, want, kv, c.free, true, host_pinnable, adapters.dense);
    c.weights = pl.gpu_weights;
    c.reserve = pl.reserve;
    c.kv_full = pl.conv;
    p.host.pinned = pl.host_embedding;
    const uint64_t free_b = c.free > c.weights ? c.free - c.weights : 0;
    if (kv_auto) {   // plan()'s choice: every cell in VRAM, else the mixed layout
        kv_host_vmm = !device_kv_fits(kv_floor_shape(pack, kv, want, (int) n_sess, drafter, rows, gran), req.kv_floor, pl.workspace,
                                      pl.reserve + kAutoUncounted, pl.conv, free_b);
        if (kv_host_vmm) {
            c.reserve = pl.reserve - vision_room(pack, req.vision, drafter) + vision_room(pack, req.vision, drafter, want);
            c.kv_full = kSessionOwn + conv_bytes(g, want, kv, drafter, rows, true);
        }
    }
    const auto need_with = [&](int alloc_slots) {
        const uint64_t sh = shared_bytes(g, want, kv, (int) n_sess, drafter, pack.has_stq, pack.mx8, rows, kv_host_vmm, alloc_slots);
        return sh + c.reserve + c.kv_full;
    };
    core::KvFloorShape shape = kv_floor_shape(pack, kv, want, (int) n_sess, drafter, rows, gran, 0, -1, true, kv_host_vmm);
    const int alloc_slots = !kv_host_vmm ? 0
                          : (n_sess == 1 && prompt_aliases_two(g, want, kv)) ? 0
                          : (staging_fits(need_with(2), free_b, shape.plan, req.kv_floor) ? 2 : (n_sess == 1 ? 0 : 1));
    const uint64_t shared = shared_bytes(g, want, kv, (int) n_sess, drafter, pack.has_stq, pack.mx8, rows, kv_host_vmm, alloc_slots);
    c.workspace = shared;
    uint64_t need = shared + c.reserve + c.kv_full;
    const int globals = global_layers(g);
    int spilled = kv_host_vmm ? globals : 0;
    if (kv_auto && kv_host_vmm) {
        std::vector<uint8_t> host_layer;
        std::vector<core::KvFloorShape> shapes;
        std::string mix_err;
        uint64_t extra = 0;
        const uint64_t base = shape.plan.conv(want);
        spilled -= assign_host_vmm_layers(pack, want, kv, drafter, rows, gran, (int) n_sess, free_b, need, req.kv_floor, true, true,
                                          host_layer, shape, shapes, extra, mix_err);
        const uint64_t kept = shape.plan.conv(want) - base;   // the global layers that stay in VRAM
        c.kv_full += kept;
        need += kept;
    }
    c.kv_per_token = (uint64_t) (globals - spilled) * 2 * cell_bytes(g, kv, false);
    if (want < 1024 || (g.context_length > 0 && want > g.context_length)) {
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
        const uint64_t placed = attach_bytes(pack, want, kv, (int) n_sess, drafter, rows, kv_host_vmm, alloc_slots) + c.reserve;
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
    p.host.pinned += n_sess * (uint64_t) spilled * 2 * cell_bytes(g, kv, false) * (uint64_t) want;
}

uint64_t drafter_card_bytes(const Pack& pack) {
    uint64_t n = 0;
    for (const auto& [name, t] : pack.tensors)
        if (name.starts_with("dflash.")) n += core::cuda_malloc_bytes(t.type == kTypeBF16 && t.shape.size() != 2 ? t.bytes * 2 : t.bytes);
    return n;
}

}  // namespace basalt::models::museglimmer
