// src/models/museglimmer/model.cpp - loads the pack's matrices as stored and widens BF16 norms to fp32.
// The context is sized from what the weights leave, the sessions' caches from the KV pool.
#include "models/museglimmer/model.hpp"
#include "models/museglimmer/ablation.hpp"

#include "models/museglimmer/drafter.hpp"
#include "models/museglimmer/places.hpp"
#include "models/museglimmer/prompt.hpp"

#include "basalt/models/context_room.hpp"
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
#include "basalt/kernels/dequant_bf16.hpp"
#include "basalt/kernels/iq_kernels.hpp"
#include "basalt/kernels/native_mmvq.hpp"
#include "basalt/kernels/nvfp4_planes.hpp"
#include "basalt/log.hpp"
#include "basalt/platform/file.hpp"
#include "basalt/platform/memory.hpp"
#include "basalt/prefill/moe_mmq.hpp"

#include <cuda_runtime.h>

#include <algorithm>
#include <cmath>
#include <cstdio>
#include <cstring>

namespace basalt::models::museglimmer {
namespace {

constexpr int kTypeQ2_0 = 42;
// --kv's word as the cache format (the adapter checked it: fp16, fp8, int8, nvfp4 or zha)
KvType kv_type_of(const std::string& kv) {
    return kv == "fp8" ? KvType::F8 : (kv == "int8" || kv == "zha") ? KvType::I8 : kv == "nvfp4" ? KvType::N4 : KvType::F16;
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
    if (pack.geo.native) return "--adapter: native GGUF projections do not take adapters";
    if (pack.mx8) return "--adapter: this pack's 8-bit projections take no adapter, the NVFP4 or STQ pack does";
    if (req.gpus.mode == program::GpuMode::Split && req.gpus.cards.size() > 1) return "--adapter: this model's layer split takes no adapter";
    if (mlp_formats_mixed(pack))
        return "--adapter: this pack mixes STQ and NVFP4 within one layer's MLP (ffn_gate, ffn_up, ffn_down), which takes no adapter";
    return nullptr;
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
    if (g.native) {
        partial = (size_t) kRows * 4 * std::max({E, qd, (int64_t) g.n_ff, (int64_t) g.draft.n_ff});
        if (g.draft.layers == 0) return;
    }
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
    for (void* p : host_bufs_) cudaFreeHost(p);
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
    if (pack_.geo.native) {
        if (!t || t->type != kTypeF32 || t->bytes != (uint64_t) E * 4) {
            err = name + " must contain folded F32 norm factors";
            return nullptr;
        }
        std::vector<float> factors((size_t) E);
        float* p = (float*) device_buf(t->bytes);
        if (!p || !platform::pread_all(fd_, factors.data(), t->bytes, t->offset) ||
            core::device_copy(p, factors.data(), t->bytes, cudaMemcpyHostToDevice) != cudaSuccess) {
            err = "cannot load " + name;
            return nullptr;
        }
        return p;
    }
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

// The loader writes the host address of a mapped table. The row kernel reads its device alias.
const uint8_t* MuseGlimmerModel::matrix_data(const TensorRef& t, core::LoadPlan& reads, int file, bool host, std::string& err) {
    core::LoadItem it;
    it.file = file;
    it.off = t.offset;
    it.bytes = t.bytes;
    void* dp = nullptr;
    if (host) {
        void* hp = nullptr;
        if (cudaHostAlloc(&hp, t.bytes, cudaHostAllocMapped) != cudaSuccess || !hp) {
            err = "out of pinned host memory loading " + t.name;
            return nullptr;
        }
        if (cudaHostGetDevicePointer(&dp, hp, 0) != cudaSuccess || !dp) {
            cudaFreeHost(hp);
            err = "cannot map pinned host memory for " + t.name;
            return nullptr;
        }
        host_bufs_.push_back(hp);
        it.host = static_cast<uint8_t*>(hp);
        if (t.name == "token_embd.weight") host_embedding_bytes_ += t.bytes;
        else host_weight_bytes_ += t.bytes;
    } else {
        dp = device_buf(t.bytes);
        if (!dp) {
            err = "out of device memory loading " + t.name;
            return nullptr;
        }
        it.dev = dp;
        it.device = load_dev_;
        weight_bytes_ += t.bytes;
    }
    reads.add(it);
    return static_cast<const uint8_t*>(dp);
}

bool MuseGlimmerModel::mat(const std::string& name, int64_t rows, int64_t K, core::LoadPlan& reads, int file, Mat& m,
                           std::string& err, bool host) {
    namespace nvfp4p = basalt::kernels::nvfp4p;
    const TensorRef* t = pack_.find(name + ".weight");
    // A GGUF base can carry the release drafter's NVFP4 planes and per-tensor scales.
    const bool draft = name.starts_with("dflash.");
    if (pack_.geo.native && !(draft && t && t->type == kTypeNvfp4Planes)) {
        namespace bk = basalt::kernels;
        const int ty = t ? t->type : -1;
        const bool embed = name == "token_embd";
        if (ty == 40) {
            const auto* s = pack_.find(name + ".scale");
            if (embed || !s || s->type != kTypeF32 || s->bytes != sizeof(float) ||
                !platform::pread_all(fd_, &m.gguf_scale, sizeof(float), s->offset) ||
                !std::isfinite(m.gguf_scale) || m.gguf_scale <= 0) {
                err = "unsupported NVFP4 embedding or invalid scale for " + name;
                return false;
            }
        }
        const bool ok = draft ? (ty == 2 || ty == 8 || ty == 12 || ty == 13 || ty == 14 || ty == kTypeBF16)
                              : ((ty >= 6 && ty <= 8) || (ty >= 10 && ty <= 14) || (ty >= 16 && ty <= 23) ||
                                 ty == 29 || ty == kTypeBF16 || ty == 40 || ty == kTypeQ2_0);
        const uint64_t rb = ty == 2 ? bk::native_mmvq_weight_bytes(ty, (int) K, 1) : bk::iq_row_bytes(ty, K);
        if (!ok || K <= 0 || K % 256 || rows <= 0 || !rb || t->bytes != rb * rows || t->shape.size() != 2 ||
            t->shape[0] != (uint64_t) K || t->shape[1] != (uint64_t) rows ||
            (!draft && !embed && name != "output" && ty != kTypeBF16 && !prefill::mmq::fits(ty, rows))) {
            err = "missing, invalid or unsupported GGUF matrix " + name;
            return false;
        }
    } else if (!t || t->type != kTypeNvfp4Planes || t->bytes != (uint64_t) nvfp4p::bytes(rows, K) || t->shape.size() != 2 ||
        (int64_t) t->shape[0] != K || (int64_t) t->shape[1] != rows || !nvfp4p::fits(rows, K)) {
        err = name + ".weight" + (t ? " is not NVFP4_PLANES [" + std::to_string(rows) + "][" + std::to_string(K) + "]" : " is missing");
        return false;
    }
    host = host || mapped_.count(t->name);
    m.w = matrix_data(*t, reads, file, host, err);
    if (!m.w) return false;
    m.rows = rows;
    m.K = K;
    m.type = t->type;
    if (host && pack_.geo.native) mapped_copies_.push_back({&m, host_bufs_.back(), t->bytes});
    if (m.native()) return true;
    m.scale = small_f32(name + ".scale", reads, file, err);
    return m.scale != nullptr;
}

// An 8-bit pack's matrix: its MXFP8 blocks as stored, one read; no tensor scale.
bool MuseGlimmerModel::mx8_mat(const std::string& name, int64_t rows, int64_t K, core::LoadPlan& reads, int file, Mat& m,
                               std::string& err, bool host) {
    const TensorRef* t = pack_.find(name + ".weight");
    if (!t || t->type != kTypeMxfp8 || K % 128 || rows % 16 || t->bytes != mx8_bytes(rows, K) || t->shape.size() != 2 ||
        (int64_t) t->shape[0] != K || (int64_t) t->shape[1] != rows) {
        err = name + ".weight" + (t ? " is not MXFP8 [" + std::to_string(rows) + "][" + std::to_string(K) + "]" : " is missing");
        return false;
    }
    m.w = matrix_data(*t, reads, file, host, err);
    if (!m.w) return false;
    m.scale = nullptr;
    m.rows = rows;
    m.K = K;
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
        return proj_mat_into_dev(name, rows, K, reads, file, p, t->bytes, nv, stq, err);
    }
    return mat(name, rows, K, reads, file, nv, err);
}

uint64_t shared_bytes(const Geometry& g, int64_t context, KvType kv, int sessions, bool drafter, bool has_stq, bool mx8,
                      int rows, bool kv_host_vmm, int kv_stage_slots, bool text_split, bool split) {
    Pack p;
    p.geo = g;
    p.has_stq = has_stq;
    p.mx8 = mx8;
    // Beside them: kernel modules, cuBLAS, stream resources, and with several slots what the others hold before their first
    // cells (logits, rings, window graphs), which no plan counts. A lone session on one card used under 64 MiB of it at 256K
    // tokens with a 4096-token picture.
    const uint64_t uncounted = (sessions > 1 || split ? 256 : 96) * kMiB;
    return attach_bytes(p, context, kv, sessions, drafter, rows, kv_host_vmm, kv_stage_slots, text_split, split) + uncounted;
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

bool MuseGlimmerModel::proj_mat_into_dev(const std::string& name, int64_t rows, int64_t K, core::LoadPlan& reads, int file,
                                         void* dev_dst, uint64_t dst_cap, Mat& nv, StqMat& stq, std::string& err) {
    const TensorRef* t = pack_.find(name + ".weight");
    int rate_n = 0;
    if (t && stq_pair_type(t->type, rate_n)) {
        if (t->section != "stq" || t->shape.size() != 2 || (int64_t) t->shape[0] != K || (int64_t) t->shape[1] != rows ||
            t->bytes != stq_pair_blob_bytes(rows, K, rate_n) || t->bytes > dst_cap) {
            err = name + ".weight: malformed STQ_PAIR1 tensor";
            return false;
        }
        core::LoadItem it;
        it.file = file, it.off = t->offset, it.bytes = t->bytes, it.dev = dev_dst, it.device = load_dev_;
        reads.add(it);
        stq.blob = static_cast<const uint8_t*>(dev_dst);
        stq.rows = rows, stq.K = K, stq.rate_n = rate_n;
        stq.window = basalt::kernels::cpu::stq_pair_window(t->type), stq.bytes = t->bytes;
        weight_bytes_ += t->bytes;
        return true;
    }
    if (!t || t->bytes > dst_cap) { err = name + ".weight: slab capacity mismatch"; return false; }
    return mat_into_dev(name, rows, K, reads, file, dev_dst, nv, err);
}

namespace {
uint64_t place_native(const Pack& pack, uint64_t free, uint64_t need, uint64_t budget, uint64_t& weights,
                      std::set<std::string>* mapped) {
    if (!pack.geo.native || free <= need) return 0;
    need += std::min<uint64_t>(128 * kMiB, free - need);
    uint64_t pinned = 0;
    const auto take = [&](const TensorRef& t) {
        if (weights <= free - need || t.bytes > budget - pinned) return;
        pinned += t.bytes;
        weights -= core::cuda_malloc_bytes(t.bytes);
        if (mapped) mapped->insert(t.name);
    };
    if (const auto* t = pack.find("token_embd.weight")) take(*t);
    for (const auto& [name, t] : pack.tensors) {
        if (weights <= free - need) break;
        if (name.starts_with("blk.") && t.shape.size() == 2) take(t);
    }
    return pinned;
}

uint64_t slot_room(const Geometry& g, int sessions, KvType kv, bool draft) {
    return (uint64_t) std::max(0, sessions - 1) * conv_bytes(g, 256, kv, draft, kRows);
}
uint64_t mapped_budget(uint64_t available, uint64_t limit) {
    const uint64_t room = available > 4 * kGiB ? available - 4 * kGiB : 0;
    return std::min(room, limit ? limit : 4 * kGiB);
}
}  // namespace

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
    pack_.geo.hierarchical = req.kv == "zha";
    if (pack_.geo.hierarchical && (std::max(req.sessions, 1) != 1 || req.gpus.cards.size() > 1 || req.draft))
        return {model::Status::Error, "--kv zha needs one session, one GPU and --spec 0"};
    const Geometry& g = pack_.geo;
    const int64_t want = req.max_context > 0 ? req.max_context : kDefaultContext;
    if (g.hierarchical) {
        if (want > g.context_length && g.context_length > 0)
            return {model::Status::Error, "--kv zha: requested context exceeds the pack limit"};
        const int slots = g.n_layers, layers = (int) std::count(g.swa.begin(), g.swa.end(), false);
        bool known = false;
        const uint64_t available = platform::ram_budget(&known);
        const uint64_t budget = known ? available : UINT64_MAX;
        if (!hierarchy_.init(false, g.n_kv, slots, layers, want, budget, err))
            return {model::Status::Error, "museglimmer: " + err};
        basalt::log::info("basalt museglimmer", "experimental ZHA: %llu MiB mapped INT8 leaves, %d global layers, approximate attention",
                          (unsigned long long) ((2ull * layers * want * zha::row_bytes(false, g.n_kv)) >> 20), layers);
    }
    AblationBank ablation;
    if (!req.ablate_file.empty() && !load_ablation_file(req.ablate_file, g.n_layers, g.n_embd, ablation, err))
        return {model::Status::Error, "museglimmer: " + err};
    kv_host_vmm_ = req.kv_host_vmm && core::vmm::host_granularity() > 0;
    if (req.kv_host_vmm && !kv_host_vmm_)
        basalt::log::warn("basalt museglimmer", "--kv-resident %s requested, but host NUMA VMM is unavailable; using VRAM KV cells",
                          req.kv_host_vmm_auto ? "auto" : "host");
    // [split] the cut before the weights: each layer's weights and cells on its card
    cut_ = CardCut{};
    cut_.n_layers = g.n_layers;
    cut_.devices = {device_};
    model::GpuCards split_cards = req.gpus;
    if (req.gpus.mode == program::GpuMode::Split && req.gpus.cards.size() > 1) {
        if (g.native) return {model::Status::Error, "museglimmer: native GGUF packs require a single card"};
        split_want_ = want;
        if (std::max(req.sessions, 1) > 1 && split_cards.cards.size() == 2) split_cards.main_first = false;
        split_rows_ = split_verify_rows(pack_, req, want, kv_, split_cards);
        split_vision_ = vision_room(pack_, req.vision, req.draft && g.draft.layers > 0, kv_host_vmm_ ? want : 0, true);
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
    const uint64_t ablation_bytes = (uint64_t) (ablation.attn_active + ablation.mlp_active) * E * sizeof(float);
    const int64_t qd = (int64_t) g.n_head * g.hd, kd = (int64_t) g.n_kv * g.hd;

    // Keep token_embd in mapped pinned host RAM on single-card loads whose weights + workspace + one conversation exceed free VRAM.
    SingleCardPlacement placement;
    bool defer_embd = false;
    std::optional<uint64_t> host_pinnable;
    if (!cut_.split()) {
        size_t free_b0 = 0, total_b0 = 0;
        const cudaError_t mem_err = basalt::core::gpu_mem_info(&free_b0, &total_b0);
        if (mem_err != cudaSuccess) {
            (void) cudaGetLastError();
            basalt::log::warn("basalt museglimmer", "could not query free VRAM before placement (%s); keeping token_embd on device",
                              cudaGetErrorString(mem_err));
        }
        host_pinnable = platform::known_pinnable_memory();
        placement =
            kv_auto ? plan_auto_placement(pack_, req, want, kv_, (uint64_t) free_b0, mem_err == cudaSuccess, host_pinnable, adapter_cost.dense)
                    : plan_single_card_placement(pack_, req, want, kv_, (uint64_t) free_b0, mem_err == cudaSuccess, host_pinnable, adapter_cost.dense);
        if (g.native) {
            placement.gpu_weights += ablation_bytes;
            const uint64_t need = placement.workspace + placement.reserve + placement.conv +
                                  slot_room(g, req.sessions, kv_, req.draft);
            const uint64_t budget = mapped_budget(platform::available_memory(), req.resident_budget);
            const uint64_t pinned = place_native(pack_, free_b0, need, std::min(budget, host_pinnable.value_or(budget)),
                                                 placement.gpu_weights, &mapped_);
            if (placement.gpu_weights > free_b0 || need > free_b0 - placement.gpu_weights)
                return fail("GGUF weights and context exceed available VRAM and mapped RAM budget");
            placement.map_embd_host = mapped_.count("token_embd.weight") != 0;
            basalt::log::info("basalt museglimmer", "GGUF: %llu MiB in mapped RAM (%zu matrices before caching)",
                              (unsigned long long) (pinned >> 20), mapped_.size());
        }
        // With device KV, `auto` included, leave a resident input table until the other allocations reveal the actual remaining VRAM.
        defer_embd = !g.native && (kv_auto || !req.kv_host_vmm) && mem_err == cudaSuccess && !placement.map_embd_host;
    }

    // Keep the input first in the file reads even when its allocation comes last.
    core::LoadPlan card_reads;
    core::LoadPlan& head_reads = defer_embd ? card_reads : reads;
    const int head_file = head_reads.file_fd(fd_);
    const auto load_vocab = [&](const std::string& name, core::LoadPlan& dst, int index, Mat& m, bool host) {
        return pack_.mx8 ? mx8_mat(name, Vr, E, dst, index, m, err, host) : mat(name, Vr, E, dst, index, m, err, host);
    };
    const auto load_embd = [&] { return load_vocab("token_embd", reads, file, embd_, placement.map_embd_host); };
    if (!defer_embd && !load_embd()) return fail(err);
    if (!load_vocab("output", head_reads, head_file, head_, false)) return fail(err);
    // [split] the final norm runs in the last layer's ffn_end: on that layer's card
    load_dev_ = device_of(card_of(g.n_layers - 1));
    if (!(output_norm_ = norm("output_norm.weight", false, err))) return fail(err);
    load_dev_ = device_;
    if (req.draft && g.draft.layers > 0 && !load_drafter(head_reads, head_file, err)) return fail(err);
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
    if (!ablation.layers.empty())
        basalt::log::info("basalt museglimmer", "ablation%s%s: %d attn, %d mlp layers active (%.2f MiB)",
                          ablation.recipe.empty() ? "" : " ", ablation.recipe.c_str(),
                          ablation.attn_active, ablation.mlp_active, (double) ablation_bytes / (double) kMiB);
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

    // [vision] the tower's weights staged in page-locked (or pageable) RAM; it keeps none of the card: a request's pictures borrow their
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
        vision_extra = vision_room(pack_, true, has_drafter(), stage_cells, cut_.split());
        basalt::log::info("basalt museglimmer", "image encoder: %.2f GiB staged in %s RAM (its kernels' %.0f MiB inside the "
                          "card's spare), a request's pictures take %.2f GiB of the card while they are read, %.2f GiB of it lent by "
                          "the prompt path's buffers",
                          (double) vis_.weights_bytes() / (double) kGiB, vis_.weights_pinned() ? "page-locked" : "pageable",
                          (double) vision_modules / (double) kMiB,
                          (double) vis_.region_bytes() / (double) kGiB,
                          (double) PromptPath::bytes(g, has_drafter(), pack_.has_stq, stage_cells, pack_.mx8, 0, cut_.split()) / (double) kGiB);
    }

    // the context: what the weights leave, less the card's spare
    if (want < 1024 || (g.context_length > 0 && want > g.context_length))
        return fail("--max-context " + std::to_string(want) + " is outside 1,024 .. " + std::to_string(g.context_length));
    const size_t dev_mark = dev_.size();
    const uint64_t weight_mark = weight_bytes_;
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
            LayerSlab slab;
            if (g.native) {
                if (!mat(b + "attn_q", qd, E, layer_reads, layer_file, w.q, err) || !mat(b + "attn_gate", qd, E, layer_reads, layer_file, w.attn_gate, err) ||
                    !mat(b + "attn_k", kd, E, layer_reads, layer_file, w.k, err) || !mat(b + "attn_v", kd, E, layer_reads, layer_file, w.v, err))
                    return false;
                if (!proj_mat(b + "attn_output", E, qd, layer_reads, layer_file, w.o, w.stq_o, err) ||
                    !proj_mat(b + "ffn_gate", g.n_ff, E, layer_reads, layer_file, w.gate, w.stq_gate, err) ||
                    !proj_mat(b + "ffn_up", g.n_ff, E, layer_reads, layer_file, w.up, w.stq_up, err) ||
                    !proj_mat(b + "ffn_down", E, g.n_ff, layer_reads, layer_file, w.down, w.stq_down, err))
                    return false;
            } else if (pack_.mx8) {
                if (!mx8_mat(b + "attn_qgkv", 2 * qd + 2 * kd, E, layer_reads, layer_file, w.qgkv, err) ||
                    !mx8_mat(b + "attn_output", E, qd, layer_reads, layer_file, w.o, err) ||
                    !mx8_mat(b + "ffn_gate_up", 2 * (int64_t) g.n_ff, E, layer_reads, layer_file, w.gate_up, err) ||
                    !mx8_mat(b + "ffn_down", E, g.n_ff, layer_reads, layer_file, w.down, err))
                    return false;
            } else if (make_layer_slab(pack_, l, slab)) {
                uint8_t* dbase = static_cast<uint8_t*>(device_buf(slab.slab_bytes));
                if (!dbase) {
                    err = "out of device memory loading layer " + std::to_string(l);
                    return false;
                }
                auto into = [&](const char* k, int64_t r, int64_t c, uint64_t off, uint64_t end, Mat& m, StqMat& s) {
                    return proj_mat_into_dev(b + k, r, c, layer_reads, layer_file, dbase + off, end - off, m, s, err);
                };
                if (!into("attn_qgkv", 2 * qd + 2 * kd, E, slab.off_qgkv, slab.off_o, w.qgkv, w.stq_qgkv) ||
                    !into("attn_output", E, qd, slab.off_o, slab.off_gate, w.o, w.stq_o) ||
                    !into("ffn_gate", g.n_ff, E, slab.off_gate, slab.off_up, w.gate, w.stq_gate) ||
                    !into("ffn_up", g.n_ff, E, slab.off_up, slab.off_down, w.up, w.stq_up) ||
                    !into("ffn_down", E, g.n_ff, slab.off_down, slab.slab_bytes, w.down, w.stq_down))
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
            if (!pack_.mx8 && !g.native) {
                const bool need_gu_scale = !w.stq_gate.blob || !w.stq_up.blob;
                const bool need_down_scale = !w.stq_down.blob;
                if (need_gu_scale || pack_.find(b + "ffn_gate.input_scale")) {
                    if (!(w.in_gate_up = small_f32(b + "ffn_gate.input_scale", layer_reads, layer_file, err))) return false;
                }
                if (need_down_scale || pack_.find(b + "ffn_down.input_scale")) {
                    if (!(w.in_down = small_f32(b + "ffn_down.input_scale", layer_reads, layer_file, err))) return false;
                }
            }
            if (!ablation.layers.empty()) {
                const AblationLayer& al = ablation.layers[(size_t) l];
                auto up_vec = [&](const std::vector<float>& src, float scale, const float*& dst, float& dst_s) {
                    if (src.empty()) return true;
                    float* buf = (float*) device_buf(src.size() * sizeof(float));
                    if (!buf || core::device_copy(buf, src.data(), src.size() * sizeof(float),
                                                  cudaMemcpyHostToDevice) != cudaSuccess) {
                        err = "out of device memory for ablation vector";
                        return false;
                    }
                    dst = buf;
                    dst_s = scale;
                    return true;
                };
                if (!up_vec(al.attn, al.attn_scale, w.ablate_attn, w.ablate_attn_s) ||
                    !up_vec(al.mlp, al.mlp_scale, w.ablate_mlp, w.ablate_mlp_s))
                    return false;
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
    if (!place_layers(card_reads)) return fail(err);
    size_t free_b = 0, total_b = 0;
    const auto measure = [&]() -> model::Result {
        const cudaError_t mem_err = basalt::core::gpu_mem_info(&free_b, &total_b);
        if (mem_err == cudaSuccess) return {};
        (void) cudaGetLastError();
        return fail(std::string("cannot query free VRAM: ") + cudaGetErrorString(mem_err));
    };
    if (auto r = measure(); !r.ok()) return r;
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
        if (defer_embd) {   // the table leaves the card before any global layer does
            const TensorRef* t = pack_.find("token_embd.weight");
            const uint64_t table = t ? core::cuda_malloc_bytes(t->bytes) + kAutoTableSlack : 0;
            if (t && !device_kv_fits(dev, kv_floor_, workspace, spare + vision_extra, conv, free_b > table ? free_b - table : 0)) {
                if (const auto pins = platform::known_pinnable_memory()) host_pinnable = pins;
                placement.try_map_embedding(*t, host_pinnable);
            }
            if (!load_embd()) return fail(err);
            if (auto r = measure(); !r.ok()) return r;
            defer_embd = false;
        }
        if (!device_kv_fits(dev, kv_floor_, workspace, spare + vision_extra, conv, free_b)) {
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
    if (defer_embd) {
        const TensorRef* t = pack_.find("token_embd.weight");
        if (t && embedding_spill_fits(t->bytes, one_conv, free_b, t->type == kTypeNvfp4Planes)) {
            // A failed refresh cannot lift a known pin limit. If both readings failed, let the driver decide.
            if (const auto pins = platform::known_pinnable_memory()) host_pinnable = pins;
            placement.try_map_embedding(*t, host_pinnable);
        }
        if (!load_embd()) return fail(err);
        if (auto r = measure(); !r.ok()) return r;
    }
    reads.append(card_reads);
    if (one_conv > free_b)
        return {model::Status::Error, core::refuse_settings(models::context_room_refusal(want, one_conv, spare + vision_extra, free_b))};
    ctx_ = want;
    floor_extras_ = {0};
    std::string mix_err;
    assign_host_vmm_layers(pack_, want, kv_, has_drafter(), verify_rows(), gran, (int) n_sess, free_b, one_conv,
                           least_spare(asked, req.vision, vision_extra), req.kv_floor, kv_host_vmm_, req.kv_host_vmm_auto,
                           host_vmm_layer_, floor_shape_, floor_shapes_, floor_extras_[0], mix_err);
    if (!mix_err.empty()) return {model::Status::Error, mix_err};
    const char* fmt = g.native ? "GGUF" : pack_.has_stq ? "STQ_PAIR1 + NVFP4" : pack_.mx8 ? "MXFP8" : "NVFP4";
    const int globals = global_layers(g), spilled = host_vmm_layers();
    if (kv_auto && !kv_host_vmm_)
        basalt::log::info("basalt museglimmer", "host-VMM auto: the whole KV fits, all %d global layers in VRAM", globals);
    else if (kv_auto)
        basalt::log::info("basalt museglimmer", "host-VMM auto: %d of %d global layers in VRAM, %d in host NUMA VMM",
                          globals - spilled, globals, spilled);
    const std::string kv_note =
        kv_host_vmm_ ? " (" + std::to_string(spilled) + " of " + std::to_string(globals) + " global layers in host NUMA VMM)" : std::string();
    if (host_embedding_bytes_ + host_weight_bytes_ > 0)
        basalt::log::info("basalt museglimmer", "weights: %.2f GiB %s on card + %.2f GiB in mapped RAM; context %lld x %llu sessions, %s KV%s",
                          (double) weight_bytes_ / (double) kGiB, fmt, (double) (host_embedding_bytes_ + host_weight_bytes_) / (double) kGiB, (long long) ctx_, (unsigned long long) n_sess, kv_name(kv_), kv_note.c_str());
    else
        basalt::log::info("basalt museglimmer", "weights: %.2f GiB of %s on the card (projections, embedding and head); context %lld x %llu sessions, %s KV%s",
                          (double) weight_bytes_ / (double) kGiB, fmt, (long long) ctx_, (unsigned long long) n_sess, kv_name(kv_), kv_note.c_str());
    return {};
}

model::Result MuseGlimmerModel::attach(const model::LoadRequest& req, std::vector<std::unique_ptr<model::ModelSession>>& sessions) {
    const int cards = cut_.cards();
    const bool cache = cards == 1 && geo().native && req.sessions <= 1 && !mapped_copies_.empty();
    if (cache && mapped_copies_.front().mat == &embd_)
        std::rotate(mapped_copies_.begin(), mapped_copies_.begin() + 1, mapped_copies_.end());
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
    if (cache) {
        // beside a drafter, what plan() leaves for the allocations nobody counts (shared_bytes) stays free too
        const uint64_t uncounted = has_drafter() ? 256 * kMiB : 0;
        const uint64_t keep = one_conv(0) + floor_extras_[0] + uncounted;
        uint64_t room = pool_room(), remaining = 0, cached = 0;
        size_t count = 0;
        struct ExtraCached {
            Mat* mat;
            const void* host;
            void* dst;
            uint64_t bytes;
        };
        std::vector<ExtraCached> extra_cached;
        for (const auto& c : mapped_copies_) {
            if (room >= keep && core::cuda_malloc_bytes(c.bytes) <= room - keep) {
                auto* dst = static_cast<uint8_t*>(device_buf(c.bytes));
                if (dst) {
                    room = pool_room();
                    if (room >= keep) {
                        if (core::device_copy(dst, c.host, c.bytes, cudaMemcpyHostToDevice) != cudaSuccess)
                            return {model::Status::Error, "museglimmer: cannot cache a mapped weight"};
                        c.mat->w = dst;
                        cached += c.bytes;
                        extra_cached.push_back({c.mat, c.host, dst, c.bytes});
                        room = pool_room();
                        continue;
                    }
                    cudaFree(dst);
                    dev_.pop_back();
                } else {
                    cudaGetLastError();
                }
                room = pool_room();
            }
            remaining += c.bytes;
            ++count;
        }
        // Roll back optional cached matrices if allocator rounding or driver allocation drift
        // left pool_room() below what one full-context conversation needs.
        size_t evicted = 0;
        while (!extra_cached.empty() && pool_room(0) < keep && !dev_.empty() && dev_.back().second == extra_cached.back().dst) {
            const ExtraCached back = extra_cached.back();
            extra_cached.pop_back();
            back.mat->w = static_cast<uint8_t*>(const_cast<void*>(back.host));
            cudaFree(back.dst);
            dev_.pop_back();
            cached -= back.bytes;
            remaining += back.bytes;
            ++count;
            ++evicted;
        }
        if (evicted)
            basalt::log::info("basalt museglimmer", "GGUF: released %zu cached %s back to mapped RAM to preserve KV room",
                              evicted, evicted == 1 ? "matrix" : "matrices");
        basalt::log::info("basalt museglimmer", "GGUF text: %.2f GiB on device including %llu MiB cached, %llu MiB (%zu %s) over PCIe",
                          (double) (weight_bytes_ + cached) / (double) kGiB, (unsigned long long) (cached >> 20),
                          (unsigned long long) (remaining >> 20), count, count == 1 ? "matrix" : "matrices");
    }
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
uint64_t vision_room(const Pack& pack, bool vision, bool drafter, int64_t stage_cells, bool split) {
    if (!vision) return 0;
    vision::Geometry vg;
    std::string err;
    const core::Json* kv = pack.file.meta().get("gguf_kv");
    if (!kv || !vision::read_geometry(*kv, pack.geo.n_embd, pack.geo.rms_eps, vg, err)) return 0;
    const uint64_t region = vision::region_bytes(vg);
    const uint64_t lent = PromptPath::bytes(pack.geo, drafter, pack.has_stq, stage_cells, pack.mx8, 0, split);
    return region > lent ? region - lent : 0;
}

void plan_memory(const model::MemoryAsk& ask, model::MemoryPlan& p) {
    const model::LoadRequest& req = ask.req;
    const bool split = req.gpus.mode == program::GpuMode::Split && ask.cards.size() > 1;
    if (ask.cards.size() != 1 && !split) {
        p.reason = "museglimmer: the dry run covers one card or a split";
        return;
    }
    const PackRead& read = ask.reads->get<PackRead>([&](PackRead& r) { r.ok = open_pack(req.paths.front(), r.pack, r.err); });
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
    Geometry& g = pack.geo;
    const int64_t want = ask.context > 0 ? ask.context : kDefaultContext;
    const KvType kv = kv_type_of(ask.kv);
    g.hierarchical = ask.kv == "zha";
    if (g.hierarchical && (std::max(req.sessions, 1) != 1 || ask.cards.size() > 1 || req.draft)) {
        p.reason = "--kv zha needs one session, one GPU and --spec 0";
        return;
    }
    p.kv = ask.kv;
    p.context = want;
    p.longest = g.context_length;
    if (split && g.native) {
        p.reason = "museglimmer: native GGUF packs require a single card";
        return;
    }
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
    if (g.native) {
        const uint64_t need = pl.workspace + pl.reserve + pl.conv + slot_room(g, req.sessions, kv, drafter);
        const uint64_t budget = mapped_budget(ask.host_available, req.resident_budget);
        p.host.pinned = place_native(pack, c.free, need, std::min(budget, host_pinnable.value_or(budget)), c.weights, nullptr);
    }
    const uint64_t free_b = c.free > c.weights ? c.free - c.weights : 0;
    if (kv_auto) {   // plan()'s choice: every cell in VRAM, else the mixed layout
        kv_host_vmm = !device_kv_fits(kv_floor_shape(pack, kv, want, (int) n_sess, drafter, rows, gran), req.kv_floor, pl.workspace,
                                      pl.reserve, pl.conv, free_b);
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
    const uint64_t need = shared + c.reserve + c.kv_full;
    const int globals = global_layers(g);
    int spilled = kv_host_vmm ? globals : 0;
    if (want < 1024 || (g.context_length > 0 && want > g.context_length)) {
        p.why = "--max-context " + std::to_string(want) + " is outside 1,024 .. " + std::to_string(g.context_length);
    } else if (c.weights > c.free) {
        p.why = "museglimmer: out of device memory for " + std::to_string(c.weights >> 20) + " MiB of weights, " +
                std::to_string(c.free >> 20) + " MiB are free";
    } else if (need > free_b) {
        p.why = models::context_room_refusal(want, need, c.reserve, free_b);
    } else {
        std::vector<uint8_t> host_layer;
        std::vector<core::KvFloorShape> shapes;
        uint64_t extra = 0;
        const uint64_t base = shape.plan.conv(want);
        const uint64_t room = kv_host_vmm ? vision_room(pack, req.vision, drafter, want) : 0;   // in c.reserve
        spilled -= assign_host_vmm_layers(pack, want, kv, drafter, rows, gran, (int) n_sess, free_b, need,
                                          least_spare(c.reserve - room, req.vision, room), req.kv_floor, kv_host_vmm, kv_auto,
                                          host_layer, shape, shapes, extra, p.why);
        c.kv = req.kv_floor != 0 ? shape.plan.bytes(req.kv_floor) : 0;
        c.kv_full = std::max(c.kv_full + shape.plan.conv(want) - base, c.kv);   // with the global layers that stay in VRAM
    }
    c.kv_per_token = (uint64_t) (globals - spilled) * 2 * cell_bytes(g, kv, false);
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
