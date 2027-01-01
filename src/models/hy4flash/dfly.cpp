// src/models/hy4flash/dfly.cpp - the DFly2 drafter on the device: weights, the tap, and the block pass (dfly.hpp).
#include "basalt/core/alloc_granule.hpp"
#include "basalt/core/device_copy.hpp"
#include "basalt/core/on_device.hpp"
#include "models/hy4flash/dfly.hpp"

#include "basalt/kernels/bf16_gemv.hpp"
#include "basalt/kernels/dense_ops.hpp"
#include "basalt/kernels/native_mmvq.hpp"
#include "basalt/kernels/pdl.hpp"
#include "basalt/kernels/q80_screen.hpp"
#include "basalt/kernels/sampler.hpp"
#include "basalt/log.hpp"
#include "basalt/models/hy4flash/dfly_kernels.hpp"
#include "basalt/models/hy4flash/kernels.hpp"
#include "models/hy4flash/pack.hpp"

#include <cuda_runtime.h>

#include <algorithm>
#include <cmath>
#include <cstdio>
#include <cstring>
#include <stdexcept>

namespace basalt::models::hy4flash {
namespace {
namespace bk = basalt::kernels;

// The pack's drafter shape from its metadata and tensor shapes, when it has one.
bool read_dfly_dims(const Pack& pack, DflyDims& d, bool& present, std::string& err) {
    present = false;
    const core::Json* meta = pack.file.meta().get("dfly2");
    if (!meta || !meta->is_object()) return true;
    present = true;
    const core::ModelFile::Section* sec = pack.file.find("dfly");
    if (!sec) {
        err = "meta.dfly2 names no dfly section";
        return false;
    }
    DflyPack dp;
    if (!parse_dfly_meta(*meta, sec->offset, dp, err) || !dfly_check_shapes(dp.tensors, dp.dims, err)) return false;
    d = dp.dims;
    d.vocab = pack.geo.n_vocab;
    return true;
}
}  // namespace

// ---- weights ------------------------------------------------------------------------------------------------------------

DflyWeights::~DflyWeights() {
    const core::OnDevice on(device_);
    for (auto& [name, p] : slots_)
        if (p) cudaFree(p);
    if (head_screen) cudaFree(head_screen);
    if (head_copy_) cudaFree(head_copy_);
}

bool DflyWeights::allocate(const DflyDims& d, std::string& err, uint64_t head_copy_bytes) {
    cudaGetDevice(&device_);
    dims = d;
    if (!d.lc_rank && !bk::q80_screen_supported(d.E)) {
        err = "no draft head screen for a width of " + std::to_string(d.E);
        return false;
    }
    const size_t screen = d.lc_rank ? 0 : bk::q80_screen_bytes(d.E, d.vocab);
    if (screen && cudaMalloc(&head_screen, screen) != cudaSuccess) {
        err = "out of device memory for the drafter's head screen";
        return false;
    }
    bytes_ += screen;
    if (head_copy_bytes) {
        if (cudaMalloc(&head_copy_, (size_t) head_copy_bytes) != cudaSuccess) {
            err = "out of device memory for the drafter's copy of the target head";
            return false;
        }
        head_copy_bytes_ = head_copy_bytes;
        bytes_ += head_copy_bytes;
    }
    for (const DflySpec& s : dfly_specs(d)) {
        if ((s.q8 || s.q4) && (s.shape.size() != 2 || s.shape[1] % 32 != 0)) {
            err = "the drafter's " + s.name + " rows are not whole blocks of 32";
            return false;
        }
        const uint64_t b = s.bytes();
        void* p = nullptr;
        if (cudaMalloc(&p, b) != cudaSuccess) {
            err = "out of device memory for the drafter's " + s.name;
            return false;
        }
        slots_[s.name] = p;
        bytes_ += b;
    }
    auto bf = [&](const std::string& n) { return (const uint16_t*) slot(n); };
    auto q = [&](const std::string& n) { return (const void*) slot(n); };
    auto f = [&](const std::string& n) { return (const float*) slot(n); };
    layer.clear();
    for (int i = 0; i < d.layers; ++i) {
        const std::string p = std::to_string(i) + ".";
        DflyLayer l;
        l.q_a = q(p + "self_attn.q_a_proj.weight");
        l.q_b = q(p + "self_attn.q_b_proj.weight");
        l.kv_a = q(p + "self_attn.kv_a_proj_with_mqa.weight");
        l.kv_b = bf(p + "self_attn.kv_b_proj.weight");
        l.gate = q(p + "self_attn.linear_gate.weight");
        l.o = q(p + "self_attn.o_proj.weight");
        l.mlp_gate = q(p + "mlp.gate_proj.weight");
        l.mlp_up = q(p + "mlp.up_proj.weight");
        l.mlp_down = q(p + "mlp.down_proj.weight");
        l.in_ln = f(p + "input_layernorm.weight");
        l.q_a_ln = f(p + "self_attn.q_a_layernorm.weight");
        l.kv_a_ln = f(p + "self_attn.kv_a_layernorm.weight");
        l.post_proj_ln = f(p + "self_attn.post_proj_norm.weight");
        l.post_attn_ln = f(p + "post_attention_layernorm.weight");
        l.sink = f(p + "self_attn.learnable_sink_param");
        layer.push_back(l);
    }
    eh_proj = q("mtp_fusion.eh_proj.weight");
    const std::string c = d.correction_prefix();
    hc_gate = q(c + "gate_proj.weight");
    hc_up = q(c + "up_proj.weight");
    hc_down = q(c + "down_proj.weight");
    lc_out = q(c + "out_proj.weight");
    slot_scale = f(c + "slot_scale");
    gate1 = f("mtp_fusion.gate1");
    gate2 = f("mtp_fusion.gate2");
    enorm = f("mtp_fusion.enorm.weight");
    hnorm = f("mtp_fusion.hnorm.weight");
    fuse_gate = f("mtp_fusion.gate");
    hc_hidden_norm = f(c + "hidden_norm.weight");
    hc_embed_norm = f(c + "embed_norm.weight");
    final_norm = f("final_norm.weight");
    conf_w = f("confidence_head.proj.weight");
    conf_b = f("confidence_head.proj.bias");
    return true;
}

void* DflyWeights::slot(const std::string& name) const {
    auto it = slots_.find(name);
    return it == slots_.end() ? nullptr : it->second;
}

bool DflyWeights::copy_head(const void* src, int src_device, uint64_t bytes, std::string& err) {
    head_q8 = nullptr;
    if (!head_copy_ || !src) {
        err = "the drafter has no head copy to fill";
        return false;
    }
    if (bytes != head_copy_bytes_) {
        err = "the target head is " + std::to_string(bytes) + " bytes, the drafter's copy " +
              std::to_string(head_copy_bytes_);
        return false;
    }
    constexpr uint64_t kChunk = 8ull << 20;
    const size_t chunk = (size_t) std::min<uint64_t>(bytes, kChunk);
    void* stage = nullptr;
    if (cudaMallocHost(&stage, chunk) != cudaSuccess) {
        (void) cudaGetLastError();
        err = "out of pinned host memory for the drafter's head copy";
        return false;
    }
    cudaError_t ce = cudaSuccess;
    for (uint64_t off = 0; off < bytes && ce == cudaSuccess; off += chunk) {
        const size_t n = (size_t) std::min<uint64_t>(chunk, bytes - off);
        {
            const core::OnDevice on(src_device);
            ce = cudaMemcpy(stage, (const uint8_t*) src + off, n, cudaMemcpyDeviceToHost);
        }
        if (ce != cudaSuccess) break;
        {
            const core::OnDevice on(device_);
            ce = cudaMemcpy((uint8_t*) head_copy_ + off, stage, n, cudaMemcpyHostToDevice);
        }
    }
    cudaFreeHost(stage);
    if (ce != cudaSuccess) {
        err = std::string("copying the target head to the drafter's GPU: ") + cudaGetErrorString(ce);
        return false;
    }
    head_q8 = head_copy_;
    return true;
}

bool DflyWeights::pack_screen(void* stream, std::string& err) {
    if (dims.lc_rank && head_q8) return true;   // logit correction needs the whole vocabulary
    const core::OnDevice on(device_);
    if (!head_q8 || !head_screen) {
        err = "the drafter has no head to screen";
        return false;
    }
    bk::q80_screen_pack(head_q8, dims.E, dims.vocab, head_screen, stream);
    if (cudaStreamSynchronize((cudaStream_t) stream) != cudaSuccess) {
        err = std::string("packing the drafter's head screen: ") + cudaGetErrorString(cudaGetLastError());
        return false;
    }
    return true;
}

model::Result dfly_plan(const Pack& pack, core::LoadPlan& reads, int file, int device, std::unique_ptr<DflyWeights>& out,
                        int head_device, uint64_t head_bytes) {
    out.reset();
    const core::Json* meta = pack.file.meta().get("dfly2");
    if (!meta || !meta->is_object()) return {};
    const core::ModelFile::Section* sec = pack.file.find("dfly");
    if (!sec) return {model::Status::Error, "hy4flash: meta.dfly2 names no dfly section"};
    const Geometry& g = pack.geo;
    DflyPack dp;
    std::string err;
    if (!parse_dfly_meta(*meta, sec->offset, dp, err) || !dfly_check_shapes(dp.tensors, dp.dims, err))
        return {model::Status::Error, "hy4flash: " + err};
    DflyDims& d = dp.dims;
    if (d.lc_rank && d.vocab != g.n_vocab)
        return {model::Status::Error, "hy4flash: logit correction vocabulary differs from the target"};
    d.vocab = g.n_vocab;
    d.rms_eps = g.rms_eps;
    d.rope_base = g.rope_base;
    if (d.E != g.n_embd || d.mask_id >= g.n_vocab || d.topk != g.idx_top_k)
        return {model::Status::Error, "hy4flash: the drafter's width, mask token or selection width are not the target's"};
    for (int i = 0; i < d.layers; ++i) {
        const int kv = d.kv_layers[(size_t) i], ix = d.idx_layers[(size_t) i];
        if (kv < 0 || kv >= g.n_layers || ix < 0 || ix >= g.n_layers || g.swa[(size_t) kv] || !g.indexed[(size_t) ix])
            return {model::Status::Error, "hy4flash: draft layer " + std::to_string(i) + " names a target layer that is not a sparse one"};
        if (g.heads[(size_t) kv] != d.heads)
            return {model::Status::Error, "hy4flash: draft layer " + std::to_string(i) + "'s head count does not match target layer " + std::to_string(kv)};
    }
    auto w = std::make_unique<DflyWeights>();
    const uint64_t head_copy = head_device >= 0 && head_device != device ? head_bytes : 0;
    {
        const core::OnDevice on(device);
        if (!w->allocate(d, err, head_copy)) return {model::Status::Error, "hy4flash: " + err};
    }
    for (const DflySpec& s : dfly_specs(d)) {
        const DflyTensor& t = dp.tensors.at(s.name);
        core::LoadItem it;
        it.file = file;
        it.off = t.offset;
        it.bytes = t.bytes;
        it.dev = w->slot(s.name);
        it.device = device;
        it.conv = s.f32 ? core::Conv::Bf16ToF32 : s.q4 ? core::Conv::Bf16ToQ4_0 : s.q8 ? core::Conv::Bf16ToQ8_0 : core::Conv::Copy;
        reads.add(it);
    }
    if (head_copy)
        basalt::log::info("basalt hy4flash",
                          "drafter: %d layers reading target layers %d..%d, %.2f GiB on GPU %d (Q8_0 and Q4_0 projections, "
                          "%.2f GiB copy of the target head)",
                          d.layers, d.kv_layers.front(), d.kv_layers.back(), (double) w->bytes() / (double) (1ull << 30), device,
                          (double) head_copy / (double) (1ull << 30));
    else
        basalt::log::info("basalt hy4flash", "drafter: %d layers reading target layers %d..%d, %.2f GiB on the GPU (Q8_0 and Q4_0 projections)",
                          d.layers, d.kv_layers.front(), d.kv_layers.back(), (double) w->bytes() / (double) (1ull << 30));
    out = std::move(w);
    return {};
}

bool dfly_target_layers(const Pack& pack, std::vector<int>& kv, std::vector<int>& idx, std::string& err) {
    kv.clear();
    idx.clear();
    const core::Json* meta = pack.file.meta().get("dfly2");
    if (!meta || !meta->is_object()) return true;   // no drafter: no layers to place
    const core::Json* jkv = meta->get("target_kv_layers");
    const core::Json* jix = meta->get("target_index_layers");
    if (!jkv || !jkv->is_array() || !jix || !jix->is_array() || jkv->items.empty() || jix->items.empty()) {
        err = "meta.dfly2 names no target_kv_layers and target_index_layers arrays";
        return false;
    }
    for (const core::Json& v : jkv->items)
        if (v.is_number()) kv.push_back((int) v.num());
    for (const core::Json& v : jix->items)
        if (v.is_number()) idx.push_back((int) v.num());
    if (kv.empty() || idx.empty()) {
        err = "meta.dfly2's target_kv_layers and target_index_layers are empty";
        return false;
    }
    return true;
}

bool dfly_weight_bytes(const Pack& pack, uint64_t& bytes, std::string& err) {
    bytes = 0;
    DflyDims d;
    bool present = false;
    if (!read_dfly_dims(pack, d, present, err)) return false;
    if (!present) return true;   // no drafter
    bytes = d.lc_rank ? 0 : core::cuda_malloc_bytes(bk::q80_screen_bytes(d.E, d.vocab));
    for (const DflySpec& s : dfly_specs(d)) {
        if ((s.q8 || s.q4) && (s.shape.size() != 2 || s.shape[1] % 32 != 0)) {
            err = "the drafter's " + s.name + " rows are not whole blocks of 32";
            return false;
        }
        bytes += core::cuda_malloc_bytes(s.bytes());
    }
    return true;
}

uint64_t dfly_head_q8_bytes(const Pack& pack) {
    const auto it = pack.tensors.find("output.weight");
    if (it != pack.tensors.end() && it->second.shape.size() == 2) {
        const uint64_t rows = it->second.shape[0], cols = it->second.shape[1];
        if (rows > 0 && cols > 0 && (rows % 32) == 0) return rows * cols / 32 * 34;
    }
    const Geometry& g = pack.geo;
    if (g.n_embd <= 0 || g.n_vocab <= 0 || (g.n_embd % 32) != 0) return 0;
    return (uint64_t) g.n_vocab * (uint64_t) (g.n_embd / 32) * 34;
}

bool dfly_runner_sizes(const Pack& pack, int sel_cap, KvRow row, DflyRunnerSizes& out, std::string& err) {
    out = {};
    DflyDims d;
    bool present = false;
    if (!read_dfly_dims(pack, d, present, err)) return false;
    if (!present) return true;
    const uint64_t R = kDflyMaxDrafts, E = (uint64_t) d.E, H = (uint64_t) d.heads;
    const uint64_t cap = (uint64_t) std::max(sel_cap, 0);
    auto dev = [&](uint64_t floats) { out.device += core::cuda_malloc_bytes(std::max<uint64_t>(floats * 4, 16)); };
    dev(R * E); dev(R * E); dev(R * E); dev(R * E); dev(R * E); dev(R * E); dev(R * E);
    dev(R * (uint64_t) d.q_lora); dev(R * (uint64_t) d.q_lora); dev(R * H * 256); dev(R * kDflyRowWidth);
    dev(R * H * kDflyRank); dev(R * H * kDflyRowWidth); dev(R * H * kDflyRank); dev(R * H * kDflyV); dev(R * H * kDflyV);
    dev(R * (uint64_t) d.ffn); dev(R * (uint64_t) d.ffn); dev(R * (uint64_t) d.ffn);
    dev((uint64_t) (cap + kDflyMaxDrafts) * kDflyRowWidth / 2 + 1);
    if (kv_packed(row)) dev((uint64_t) kDflyMaxDrafts * kv_row_bytes(row) / 4);
    dev((uint64_t) kDflyMaxLayers * 16);
    const size_t attw = mla_attend_work_bytes((int) H, (int) cap + kDflyMaxDrafts, kDflyMaxDrafts);
    dev((attw + 3) / 4);
    dev(2 * E); dev(E); dev(E);
    dev((uint64_t) d.hc_ffn); dev((uint64_t) d.hc_ffn); dev((uint64_t) d.hc_ffn);
    dev(E + (uint64_t) d.lc_rank); dev(1);
    if (d.lc_rank) {
        dev(R * (uint64_t) d.vocab); dev((uint64_t) d.vocab);
    } else {
        dev(E); dev(bk::q80_screen_scratch_bytes(d.vocab) / 4 + 1);
    }
    const uint64_t widest_in = std::max<uint64_t>({2 * E, (uint64_t) d.q_lora, H * (uint64_t) kDflyV, (uint64_t) d.ffn,
                                                  (uint64_t) d.hc_ffn});
    dev(bk::native_q8_1_bytes((int) widest_in, kDflyMaxDrafts) / 4 + 1);
    dev(bk::native_q8_1_bytes((int) widest_in, kDflyMaxDrafts) / 4 + 1);
    dev(1);
    dev((uint64_t) d.mask_rows() * E);
    dev(E);   // the staged tap row
    out.head = core::cuda_malloc_bytes(std::max<uint64_t>(cap * (uint64_t) kDflyRowWidth * 2, 16));
    out.pinned = 2 * std::max<uint64_t>(E * 4, 16) + 16 + 16 + (uint64_t) kDflyMaxLayers * 16 * 4 +
                 std::max<uint64_t>((uint64_t) d.layers * cap * (uint64_t) kDflyRowWidth * 2, 16);
    return true;
}
bool dfly_reserve_scratch(int device, uint64_t per_slot, int sessions, std::vector<void*>& out, std::string& err) {
    const core::OnDevice on(device);
    for (int i = 0; i < sessions; ++i) {
        void* p = nullptr;
        if (cudaMalloc(&p, (size_t) per_slot) != cudaSuccess) {
            (void) cudaGetLastError();
            dfly_release_scratch(device, out);
            err = "--drafter-gpu " + std::to_string(device) + ": out of device memory reserving the drafter's per-slot scratch";
            return false;
        }
        out.push_back(p);
    }
    return true;
}
void dfly_release_scratch(int device, std::vector<void*>& out) {
    if (out.empty()) return;
    const core::OnDevice on(device);
    for (void* p : out) cudaFree(p);
    out.clear();
}

// ---- the tap ------------------------------------------------------------------------------------------------------------

std::unique_ptr<DflyTap> DflyTap::create(const DflyDims& d, int sel_cap, std::string& err) {
    std::unique_ptr<DflyTap> t(new DflyTap());
    cudaGetDevice(&t->device_);
    t->E_ = d.E;
    t->cap_ = sel_cap;
    t->layers_ = d.layers;
    t->idx_layers_ = d.idx_layers;
    if (cudaMalloc(&t->hid_, (size_t) kDflyTapRows * d.E * 4) != cudaSuccess ||
        cudaMalloc(&t->sel_, (size_t) d.layers * kDflyTapRows * sel_cap * 4) != cudaSuccess) {
        err = "out of device memory for the drafter's tap";
        return nullptr;
    }
    return t;
}

DflyTap::~DflyTap() {
    const core::OnDevice on(device_);
    if (hid_) cudaFree(hid_);
    if (sel_) cudaFree(sel_);
}

void DflyTap::begin_window(int64_t pos0) {
    pos0_ = pos0;
    hid_ok_ = 0;
    std::fill(std::begin(sel_ok_), std::end(sel_ok_), 0u);
}

void DflyTap::invalidate() { pos0_ = -1; hid_ok_ = 0; std::fill(std::begin(sel_ok_), std::end(sel_ok_), 0u); }

void DflyTap::hidden(int row, const float* fin, void* stream) {
    if (row < 0 || row >= kDflyTapRows) return;
    cudaMemcpyAsync(hid_ + (size_t) row * E_, fin, (size_t) E_ * 4, cudaMemcpyDeviceToDevice, (cudaStream_t) stream);
    hid_ok_ |= 1u << row;
}

void DflyTap::selection(int layer, int row, const int32_t* cells, int n, void* stream) {
    if (row < 0 || row >= kDflyTapRows || n > cap_) return;
    for (int i = 0; i < layers_; ++i) {
        if (idx_layers_[(size_t) i] != layer) continue;
        n_[row][i] = n;
        if (n > 0)
            cudaMemcpyAsync(sel_ + ((size_t) i * kDflyTapRows + row) * cap_, cells, (size_t) n * 4, cudaMemcpyDeviceToDevice, (cudaStream_t) stream);
        sel_ok_[row] |= 1u << i;
    }
}

int DflyTap::source_row(int64_t pos) const { return dfly_source_row(pos0_, hid_ok_, sel_ok_, layers_, pos); }

// ---- the block pass -----------------------------------------------------------------------------------------------------

struct DflyRunner::Impl {
    Env env;
    const DflyWeights* w = nullptr;
    DflyDims d;
    std::vector<void*> bufs;
    std::vector<void*> pinned;
    float *X = nullptr, *X1 = nullptr, *xn = nullptr, *o = nullptr, *o2 = nullptr, *mlp = nullptr, *z = nullptr;
    float *qa = nullptr, *qan = nullptr, *q = nullptr, *kvraw = nullptr, *qabs = nullptr, *qcur = nullptr, *olat = nullptr,
          *vout = nullptr, *gate = nullptr, *g = nullptr, *u = nullptr, *h = nullptr;
    uint16_t* ctx = nullptr;   ///< the rows a layer attends, fp16: the selected ones, then the block's own
    uint8_t* packed = nullptr;   ///< block rows in the target's packed format before decoding into ctx
    int32_t *meta_d = nullptr, *meta_h = nullptr;   ///< per layer, the rows' first cells (0) and counts
    void* attw = nullptr;                           ///< the attention's workspace (zeroed once)
    float *cat = nullptr, *fused = nullptr, *emb0 = nullptr, *hg = nullptr, *hu = nullptr, *hh = nullptr,
          *hd = nullptr, *hcout = nullptr, *craw = nullptr;
    void* screen = nullptr;   ///< the head screen's scratch
    float *logits = nullptr, *delta = nullptr;
    int32_t* pick = nullptr;
    float *h_emb = nullptr, *h_conf = nullptr;
    int32_t* h_tok = nullptr;
    float* mask = nullptr;   ///< immutable mask rows for fusion and the ungated tail
    float bias = 0.f;          ///< the confidence head's bias
    bool ready = false;        ///< the mask row and the bias are read (at the first block: a session is made before the weights are placed)
    int n = 0;                 ///< drafts of the block begin() enqueued
    int32_t anchor = 0;
    int device = -1;
    int main_device = -1;
    bool pending = false;
    cudaStream_t off_stream = nullptr;   ///< the runner's own stream when offloaded
    cudaStream_t main_stream = nullptr;  ///< the last target stream that staged into it
    cudaEvent_t head_done = nullptr;     ///< recorded on the target stream after the head-side staging copies
    uint16_t* head_ctx = nullptr;        ///< target cache rows gathered on the main card, one layer at a time
    float* hidden = nullptr;             ///< the tap's source hidden row on the runner card
    float* h_hidden = nullptr;           ///< pinned staging of the tap's hidden row
    uint16_t* h_ctx = nullptr;           ///< pinned staging of every layer's gathered target cache rows

    bool offloaded() const { return main_device >= 0 && main_device != device; }

    ~Impl() {
        if (offloaded()) {
            if (off_stream) {
                const core::OnDevice on(device);
                (void) cudaStreamSynchronize(off_stream);
            }
            {
                const core::OnDevice on(main_device);
                if (main_stream) (void) cudaStreamSynchronize(main_stream);
                if (head_done) cudaEventDestroy(head_done);
                if (head_ctx) cudaFree(head_ctx);
            }
            if (off_stream) {
                const core::OnDevice on(device);
                cudaStreamDestroy(off_stream);
            }
        }
        {
            const core::OnDevice on(device);
            for (void* p : bufs) cudaFree(p);
        }
        for (void* p : pinned) cudaFreeHost(p);
    }
    float* dev(size_t floats, bool& ok) {
        void* p = nullptr;
        if (!ok || cudaMalloc(&p, std::max<size_t>(floats * 4, 16)) != cudaSuccess) {
            ok = false;
            return nullptr;
        }
        bufs.push_back(p);
        return (float*) p;
    }
    float* host(size_t floats, bool& ok) {
        void* p = nullptr;
        if (!ok || cudaMallocHost(&p, std::max<size_t>(floats * 4, 16)) != cudaSuccess) {
            ok = false;
            return nullptr;
        }
        pinned.push_back(p);
        return (float*) p;
    }

    // y[r] = W x[r] for `rows` (at most a block's) packed rows, W [n_out][n_in] in Q8_0 (or Q4_0 with q4): the rows in q8_1,
    // then MMVQ
    void mm(const void* wt, const float* x, int ldx, float* y, int ldy, int n_in, int n_out, int rows, void* st, bool q4 = false) {
        if (ldx != n_in || ldy != n_out || rows > kDflyMaxDrafts) throw std::logic_error("dfly: a projection's rows are not packed");
        bk::native_quantize_q8_1(x, act_q8, n_in, rows, st);
        mmq(wt, act_q8, y, n_in, n_out, rows, st, q4);
    }
    // the MMVQ alone, over rows already in q8_1
    void mmq(const void* wt, const void* xq, float* y, int n_in, int n_out, int rows, void* st, bool q4 = false) {
        if (rows > kDflyMaxDrafts) throw std::logic_error("dfly: a projection's rows are not packed");
        bk::native_mmvq(q4 ? 2 : 8, wt, xq, y, n_in, n_out, rows, st);   // GGUF type ids: Q4_0, Q8_0
    }
    void* act_q8 = nullptr;   // a projection's input rows in q8_1
    void* in_q8 = nullptr;    // rows that several projections read, in q8_1 once
};

std::unique_ptr<DflyRunner> DflyRunner::create(const Env& env, std::string& err) {
    int dev = env.device;
    if (dev < 0) cudaGetDevice(&dev);
    const int main_dev = env.main_device >= 0 ? env.main_device : dev;
    const core::OnDevice on(dev);
    std::unique_ptr<DflyRunner> r(new DflyRunner());
    r->p_ = std::make_unique<Impl>();
    Impl& p = *r->p_;
    p.device = dev;
    p.main_device = main_dev;
    p.env = env;
    p.env.device = dev;
    p.env.main_device = main_dev;
    p.w = env.w;
    p.d = env.w->dims;
    const DflyDims& d = p.d;
    const size_t R = kDflyMaxDrafts, E = (size_t) d.E, H = (size_t) d.heads;
    bool ok = true;
    p.X = p.dev(R * E, ok); p.X1 = p.dev(R * E, ok); p.xn = p.dev(R * E, ok); p.o = p.dev(R * E, ok); p.o2 = p.dev(R * E, ok);
    p.mlp = p.dev(R * E, ok); p.z = p.dev(R * E, ok);
    p.qa = p.dev(R * d.q_lora, ok); p.qan = p.dev(R * d.q_lora, ok); p.q = p.dev(R * H * 256, ok); p.kvraw = p.dev(R * kDflyRowWidth, ok);
    p.qabs = p.dev(R * H * kDflyRank, ok); p.qcur = p.dev(R * H * kDflyRowWidth, ok); p.olat = p.dev(R * H * kDflyRank, ok);
    p.vout = p.dev(R * H * kDflyV, ok); p.gate = p.dev(R * H * kDflyV, ok);
    p.g = p.dev(R * d.ffn, ok); p.u = p.dev(R * d.ffn, ok); p.h = p.dev(R * d.ffn, ok);
    p.ctx = (uint16_t*) p.dev((size_t) (env.sel_cap + kDflyMaxDrafts) * kDflyRowWidth / 2 + 1, ok);
    if (kv_packed(env.row)) p.packed = (uint8_t*) p.dev((size_t) kDflyMaxDrafts * kv_row_bytes(env.row) / 4, ok);
    p.meta_d = (int32_t*) p.dev(kDflyMaxLayers * 16, ok);
    const size_t attw = mla_attend_work_bytes((int) H, env.sel_cap + kDflyMaxDrafts, kDflyMaxDrafts);
    p.attw = p.dev((attw + 3) / 4, ok);
    if (ok) cudaMemset(p.attw, 0, attw);
    p.cat = p.dev(2 * E, ok); p.fused = p.dev(E, ok); p.emb0 = p.dev(E, ok);
    p.hg = p.dev(d.hc_ffn, ok); p.hu = p.dev(d.hc_ffn, ok); p.hh = p.dev(d.hc_ffn, ok);
    p.hcout = p.dev(E + d.lc_rank, ok);
    p.craw = p.dev(1, ok);
    if (d.lc_rank) {
        p.logits = p.dev(R * d.vocab, ok);
        p.delta = p.dev(d.vocab, ok);
    } else {
        p.hd = p.dev(E, ok);
        p.screen = p.dev(bk::q80_screen_scratch_bytes(d.vocab) / 4 + 1, ok);
    }
    const int widest_in = std::max({2 * d.E, d.q_lora, d.heads * (int) kDflyV, d.ffn, d.hc_ffn});
    p.act_q8 = p.dev(bk::native_q8_1_bytes(widest_in, kDflyMaxDrafts) / 4 + 1, ok);
    p.in_q8 = p.dev(bk::native_q8_1_bytes(widest_in, kDflyMaxDrafts) / 4 + 1, ok);
    p.pick = (int32_t*) p.dev(1, ok);
    p.h_emb = p.host(E, ok); p.h_conf = p.host(1, ok);
    p.mask = p.dev((size_t) d.mask_rows() * E, ok);
    p.h_tok = (int32_t*) p.host(1, ok);
    p.meta_h = (int32_t*) p.host(kDflyMaxLayers * 16, ok);
    if (ok && p.offloaded()) {
        p.hidden = p.dev(E, ok);
        p.h_hidden = p.host(E, ok);
        const size_t stride = (size_t) std::max(env.sel_cap, 0) * (size_t) kDflyRowWidth;
        const size_t hc_bytes = std::max<size_t>((size_t) d.layers * stride * 2, 16);
        void* hc = nullptr;
        if (ok && cudaMallocHost(&hc, hc_bytes) == cudaSuccess) {
            p.h_ctx = (uint16_t*) hc;
            p.pinned.push_back(hc);
        } else {
            ok = false;
        }
        {
            const core::OnDevice mon(main_dev);
            if (ok && cudaMalloc(&p.head_ctx, std::max<size_t>(stride * 2, 16)) != cudaSuccess) ok = false;
        }
        if (ok && cudaStreamCreateWithFlags(&p.off_stream, cudaStreamNonBlocking) != cudaSuccess) ok = false;
        {
            const core::OnDevice mon(main_dev);
            if (ok && cudaEventCreateWithFlags(&p.head_done, cudaEventDisableTiming) != cudaSuccess) ok = false;
        }
    }
    if (!ok) {
        err = "out of memory for the drafter's scratch";
        return nullptr;
    }
    return r;
}

DflyRunner::~DflyRunner() = default;

bool DflyRunner::begin(int32_t anchor, int64_t pos, int n, const DflyTap& tap, int row, const void* const* cache, void* stream,
                       std::string& err, int64_t rope_pos) {
    Impl& p = *p_;
    const DflyDims& d = p.d;
    const DflyWeights& w = *p.w;
    if (n < 1 || n > d.max_drafts() || row < 0) {
        err = "dfly: a block of " + std::to_string(n) + " drafts";
        return false;
    }
    const bool off = p.offloaded();
    const int R = d.query_rows(n), E = d.E, H = d.heads;
    cudaStream_t main_st = (cudaStream_t) stream;
    cudaStream_t st = off ? p.off_stream : main_st;
    // the rows each layer attends: nctx of the target's (the cells its row selected, or every position before the anchor),
    // then the block's rows up to the query's own
    int nctxs[kDflyMaxLayers];
    for (int i = 0; i < d.layers; ++i) {
        const int cnt = tap.count(i, row);
        nctxs[i] = cnt < 0 ? (int) pos : cnt;
        if (nctxs[i] < 0 || nctxs[i] + R > 4096 || nctxs[i] > p.env.sel_cap) {
            err = "dfly: " + std::to_string(nctxs[i]) + " selected rows";
            return false;
        }
    }
    const core::OnDevice on(p.device);
    if (p.pending) cudaStreamSynchronize(st);   // the host rows the last block copied from are free again
    if (!p.ready) {   // a session is made before the load places the embedding and the weights: these are read now
        std::vector<float> mask((size_t) d.mask_rows() * E);
        if (!p.env.embed || !p.env.embed(d.mask_id, mask.data())) {
            err = "no embedding row for the drafter's mask token";
            return false;
        }
        for (int r = 1; r < d.mask_rows(); ++r) std::copy_n(mask.data(), E, mask.data() + (size_t) r * E);
        if (core::device_copy(p.mask, mask.data(), mask.size() * sizeof(float), cudaMemcpyHostToDevice) != cudaSuccess ||
            core::device_copy(&p.bias, w.conf_b, sizeof(float), cudaMemcpyDeviceToHost) != cudaSuccess) {
            err = "dfly: failed to initialize mask embeddings or confidence bias";
            return false;
        }
        p.ready = true;
    }
    for (int i = 0; i < d.layers; ++i) {
        for (int r = 0; r < kDflyMaxDrafts; ++r) {
            p.meta_h[i * 16 + r] = 0;
            p.meta_h[i * 16 + 8 + r] = r < R ? nctxs[i] + r + 1 : 1;
        }
    }
    if (off) {
        // Stage the tap row, the selected cells and the gathered target rows on the head card, then cross through pinned
        // host memory (no peer-access assumption between the runner and the head card).
        {
            const core::OnDevice mon(p.main_device);
            p.main_stream = main_st;
            if (cudaMemcpyAsync(p.h_hidden, tap.hidden_row(row), (size_t) E * 4, cudaMemcpyDeviceToHost, main_st) != cudaSuccess) {
                err = std::string("dfly: staging the tap row: ") + cudaGetErrorString(cudaGetLastError());
                return false;
            }
            for (int i = 0; i < d.layers; ++i) {
                const int cnt = tap.count(i, row), nctx = nctxs[i];
                const int32_t* cells = cnt < 0 ? nullptr : tap.cells(i, row);
                if (kv_packed(p.env.row)) dfly_gather_packed((const uint8_t*) cache[i], cells, nctx, p.env.row, p.head_ctx, main_st);
                else if (p.env.row == KvRow::F32) dfly_gather_rows((const float*) cache[i], cells, nctx, kDflyRowWidth, p.head_ctx, main_st);
                else dfly_gather_rows((const uint16_t*) cache[i], cells, nctx, kDflyRowWidth, p.head_ctx, main_st);
                uint16_t* dst = p.h_ctx + (size_t) i * (size_t) std::max(p.env.sel_cap, 0) * kDflyRowWidth;
                if (cudaMemcpyAsync(dst, p.head_ctx, (size_t) nctx * kDflyRowWidth * 2, cudaMemcpyDeviceToHost, main_st) != cudaSuccess) {
                    err = std::string("dfly: staging target cache rows: ") + cudaGetErrorString(cudaGetLastError());
                    return false;
                }
            }
            if (cudaEventRecord(p.head_done, main_st) != cudaSuccess) {
                err = std::string("dfly: recording the head staging event: ") + cudaGetErrorString(cudaGetLastError());
                return false;
            }
        }
        if (cudaStreamWaitEvent(st, p.head_done, 0) != cudaSuccess ||
            cudaMemcpyAsync(p.hidden, p.h_hidden, (size_t) E * 4, cudaMemcpyHostToDevice, st) != cudaSuccess) {
            err = std::string("dfly: staging into the runner GPU: ") + cudaGetErrorString(cudaGetLastError());
            return false;
        }
    }
    try {
        if (!p.env.embed(anchor, p.h_emb)) {
            err = "dfly: the anchor token has no embedding row";
            return false;
        }
        cudaMemcpyAsync(p.emb0, p.h_emb, (size_t) E * 4, cudaMemcpyHostToDevice, st);
        const int first = d.fusion_rows();
        if (R > first) cudaMemcpyAsync(p.X + first * E, p.mask, (size_t) (R - first) * E * sizeof(float), cudaMemcpyDeviceToDevice, st);
        cudaMemcpyAsync(p.meta_d, p.meta_h, (size_t) d.layers * 16 * 4, cudaMemcpyHostToDevice, st);

        // Gated Fusion on the anchor's row: x0 = e + gate * eh_proj(enorm(e) :: hnorm(h))
        const float* hidden_row = off ? p.hidden : tap.hidden_row(row);
        bk::rms_norm_rows(p.emb0, w.enorm, p.cat, 1, E, d.rms_eps, st, 2 * E);
        bk::rms_norm_rows(hidden_row, w.hnorm, p.cat + E, 1, E, d.rms_eps, st, 2 * E);
        p.mm(w.eh_proj, p.cat, 2 * E, p.fused, E, 2 * E, E, 1, st);
        dfly_gate_add(p.emb0, p.fused, w.fuse_gate, E, p.X, st);
        if (d.lc_rank && R > 1) {
            dfly_gate_add(p.mask, p.fused, w.gate1, E, p.X + E, st);
            if (R > 2) dfly_gate_add(p.mask, p.fused, w.gate2, E, p.X + 2 * E, st);
        }

        MlaArgs a;
        a.row = p.env.row;
        a.block_local = true;
        a.heads = H;
        a.nope = kDflyNope;
        a.rope = kDflyRopeDim;
        a.rank = kDflyRank;
        a.rope_base = d.rope_base;
        a.scale = 1.0f / std::sqrt((float) (kDflyNope + kDflyRopeDim));
        a.rms_eps = d.rms_eps;
        const int QW = 256;
        for (int i = 0; i < d.layers; ++i) {
            const DflyLayer& L = w.layer[(size_t) i];
            const int nctx = nctxs[i];
            if (off) {
                const uint16_t* src = p.h_ctx + (size_t) i * (size_t) std::max(p.env.sel_cap, 0) * kDflyRowWidth;
                if (nctx > 0 && cudaMemcpyAsync(p.ctx, src, (size_t) nctx * kDflyRowWidth * 2, cudaMemcpyHostToDevice, st) != cudaSuccess) {
                    err = std::string("dfly: uploading target cache rows: ") + cudaGetErrorString(cudaGetLastError());
                    return false;
                }
            } else {
                // the target's rows this block reads: the cells its row selected (or every position before the anchor)
                const int cnt = tap.count(i, row);
                const int32_t* cells = cnt < 0 ? nullptr : tap.cells(i, row);
                if (kv_packed(a.row)) dfly_gather_packed((const uint8_t*) cache[i], cells, nctx, a.row, p.ctx, st);
                else if (a.row == KvRow::F32) dfly_gather_rows((const float*) cache[i], cells, nctx, kDflyRowWidth, p.ctx, st);
                else dfly_gather_rows((const uint16_t*) cache[i], cells, nctx, kDflyRowWidth, p.ctx, st);
            }

            {
            bk::PdlScope pdl(true, /*first_plain=*/true);
            bk::rms_norm_rows(p.X, L.in_ln, p.xn, R, E, d.rms_eps, st);
            bk::native_quantize_q8_1(p.xn, p.in_q8, E, R, st);   // q_a, kv_a and the gate read it
            if (E == 3072) {
                const Q8xMat mats[2] = {
                    {L.q_a, p.in_q8, p.qa, d.q_lora},
                    {L.kv_a, p.in_q8, p.kvraw, kDflyRowWidth},
                };
                q8x_mmvq(mats, 2, E, R, st);
                bk::rms_norm_rows(p.qa, L.q_a_ln, p.qan, R, d.q_lora, d.rms_eps, st);
                p.mm(L.q_b, p.qan, d.q_lora, p.q, H * QW, d.q_lora, H * QW, R, st);
            } else {
                p.mmq(L.q_a, p.in_q8, p.qa, E, d.q_lora, R, st);
                bk::rms_norm_rows(p.qa, L.q_a_ln, p.qan, R, d.q_lora, d.rms_eps, st);
                p.mm(L.q_b, p.qan, d.q_lora, p.q, H * QW, d.q_lora, H * QW, R, st);
                p.mmq(L.kv_a, p.in_q8, p.kvraw, E, kDflyRowWidth, R, st);
            }
            dfly_absorb_k(L.kv_b, p.q, H * QW, QW, R, H, p.qabs, st);
            // the block's rows land after the selected ones, turned by their rotary positions: position rp + r of this base is
            // row nctx + r of ctx
            const int64_t rp = rope_pos < 0 ? pos : rope_pos;
            if (kv_packed(a.row)) {
                mla_prepare(p.q, p.qabs, p.kvraw, L.kv_a_ln, a, (int) rp, R, 0, p.qcur, p.packed, st);
                dfly_gather_packed(p.packed, nullptr, R, a.row, p.ctx + (int64_t) nctx * kDflyRowWidth, st);
            } else {
                mla_prepare(p.q, p.qabs, p.kvraw, L.kv_a_ln, a, (int) rp, R, 0, p.qcur, p.ctx + (int64_t) nctx * kDflyRowWidth, st);
            }
            RowSpans rs;
            rs.firsts = p.meta_d + i * 16;
            rs.counts = p.meta_d + i * 16 + 8;
            mla_attend(p.qcur, p.ctx, rs, R, L.sink, a, 0, p.env.sel_cap + kDflyMaxDrafts, p.attw, p.olat, st);
            dfly_expand_v(L.kv_b, p.olat, R, H, p.vout, st);
            p.mmq(L.gate, p.in_q8, p.gate, E, H * kDflyV, R, st, true);
            mul_sigmoid(p.gate, p.vout, R * H * kDflyV, st);
            p.mm(L.o, p.vout, H * kDflyV, p.o, E, H * kDflyV, E, R, st, true);
            bk::rms_norm_rows(p.o, L.post_proj_ln, p.o2, R, E, d.rms_eps, st);
            add_vectors(p.X, p.o2, p.X1, R * E, st);
            bk::rms_norm_rows(p.X1, L.post_attn_ln, p.xn, R, E, d.rms_eps, st);
            bk::native_quantize_q8_1(p.xn, p.in_q8, E, R, st);   // the MLP's gate and up read it
            p.mmq(L.mlp_gate, p.in_q8, p.g, E, d.ffn, R, st, true);
            p.mmq(L.mlp_up, p.in_q8, p.u, E, d.ffn, R, st, true);
            bk::swiglu_scaled(p.g, p.u, nullptr, nullptr, p.h, R, d.ffn, d.ffn, st);
            p.mm(L.mlp_down, p.h, d.ffn, p.mlp, E, d.ffn, E, R, st, true);
            add_vectors(p.X1, p.mlp, p.X, R * E, st);
            }
        }
        bk::rms_norm_rows(p.X, w.final_norm, p.z, R, E, d.rms_eps, st);
    } catch (const std::exception& e) {
        err = std::string("dfly: ") + e.what();
        return false;
    }
    const cudaError_t ce = cudaGetLastError();
    if (ce != cudaSuccess) {
        err = std::string("dfly: CUDA: ") + cudaGetErrorString(ce);
        return false;
    }
    p.n = n;
    p.anchor = anchor;
    p.pending = true;
    return true;
}

void DflyRunner::copy_block(float* host, int rows, void* stream) const {
    const core::OnDevice on(p_->device);
    cudaStream_t st = p_->offloaded() ? p_->off_stream : (cudaStream_t) stream;
    cudaMemcpyAsync(host, p_->z, (size_t) rows * p_->d.E * 4, cudaMemcpyDeviceToHost, st);
    cudaStreamSynchronize(st);
}

bool DflyRunner::finish(int32_t* ids, float* conf, int& made, void* stream, std::string& err,
                        const std::function<void(int, int32_t)>& on_row, const std::function<bool(const float*, int)>& need, bool sampled_chance) {
    Impl& p = *p_;
    const core::OnDevice on(p.device);
    made = 0;
    if (!p.pending) {
        err = "dfly: no block was begun";
        return false;
    }
    p.pending = false;
    const DflyDims& d = p.d;
    const DflyWeights& w = *p.w;
    cudaStream_t st = p.offloaded() ? p.off_stream : (cudaStream_t) stream;
    const int E = d.E;
    std::string why;
    const auto synced = [&] {
        if (cudaStreamSynchronize(st) == cudaSuccess) return true;
        why = std::string("dfly: CUDA: ") + cudaGetErrorString(cudaGetLastError());
        return false;
    };
    // Check the draft's chance before selecting its token. A rejected first slot skips the entire vocabulary pass.
    const auto step = [&](int j, int32_t prev, int32_t& tok, float& chance, bool& go) {
        try {
            // begin() already uploaded the anchor. Each later pick synchronizes before we reuse its staging row.
            if (j > 0) {
                if (!p.env.embed(prev, p.h_emb)) {
                    why = "dfly: a draft token has no embedding row";
                    return false;
                }
                cudaMemcpyAsync(p.emb0, p.h_emb, (size_t) E * 4, cudaMemcpyHostToDevice, st);
            }
            const float* zrow = p.z + (size_t) (d.lc_rank ? j : j + 1) * E;
            if (d.lc_rank) cudaMemcpyAsync(p.hcout, zrow, E * sizeof(float), cudaMemcpyDeviceToDevice, st);
            {
            bk::PdlScope pdl(true, /*first_plain=*/true);
            bk::rms_norm_rows(zrow, w.hc_hidden_norm, p.cat, 1, E, d.rms_eps, st, 2 * E);
            bk::rms_norm_rows(p.emb0, w.hc_embed_norm, p.cat + E, 1, E, d.rms_eps, st, 2 * E);
            bk::native_quantize_q8_1(p.cat, p.in_q8, 2 * E, 1, st);   // the gate and up read it
            if (2 * E == 6144) {
                const Q8xMat mats[2] = {
                    {w.hc_gate, p.in_q8, p.hg, d.hc_ffn},
                    {w.hc_up, p.in_q8, p.hu, d.hc_ffn},
                };
                q8x_mmvq(mats, 2, 2 * E, 1, st);
            } else {
                p.mmq(w.hc_gate, p.in_q8, p.hg, 2 * E, d.hc_ffn, 1, st);
                p.mmq(w.hc_up, p.in_q8, p.hu, 2 * E, d.hc_ffn, 1, st);
            }
            bk::swiglu_scaled(p.hg, p.hu, nullptr, nullptr, p.hh, 1, d.hc_ffn, d.hc_ffn, st);
            if (d.lc_rank) {
                p.mm(w.hc_down, p.hh, d.hc_ffn, p.hcout + E, d.lc_rank, d.hc_ffn, d.lc_rank, 1, st);
                bk::scale_values(p.hcout + E, w.slot_scale + j, d.lc_rank, st);
            } else {
                p.mm(w.hc_down, p.hh, d.hc_ffn, p.hd, E, d.hc_ffn, E, 1, st);
                add_vectors(zrow, p.hd, p.hcout, E, st);
            }
            f32_gemm_rows(p.hcout, w.conf_w, 1, E + d.lc_rank, 1.0f, 1, p.craw, st);
            }
            cudaMemcpyAsync(p.h_conf, p.craw, 4, cudaMemcpyDeviceToHost, st);
            if (need) {
                // The previous pick is final. Overlap its Engram reads with this slot's
                // confidence work, including when the policy stops before the next pick.
                if (on_row && j > 0) on_row(j, prev);
                if (!synced()) return false;
                chance = 1.0f / (1.0f + std::exp(-(*p.h_conf + p.bias)));   // conf[j]: the chances so far
                if (!need(conf, j)) {
                    go = false;
                    return true;
                }
            }
            if (d.lc_rank) {
                // Only the correction depends on the previous token. Share the target head read across the block.
                if (j == 0) p.mm(w.head_q8, p.z, E, p.logits, d.vocab, E, d.vocab, p.n, st);
                p.mm(w.lc_out, p.hcout + E, d.lc_rank, p.delta, d.vocab, d.lc_rank, d.vocab, 1, st);
                bk::add_scaled(p.delta, p.logits + (size_t) j * d.vocab, nullptr, d.vocab, st);
                if (sampled_chance && need) {
                    // need already consumed the raw confidence. Reuse its buffers for the winner's probability.
                    if (!bk::sample_greedy_top_prob(p.delta, 1, d.vocab, nullptr, p.pick, p.craw, st)) {
                        why = "dfly: corrected top probability unavailable";
                        return false;
                    }
                    cudaMemcpyAsync(p.h_conf, p.craw, sizeof(float), cudaMemcpyDeviceToHost, st);
                } else if (!bk::sample_greedy_cluster(p.delta, 1, d.vocab, p.pick, st)) {
                    why = "dfly: corrected greedy selection unavailable";
                    return false;
                }
            } else {
                bk::native_quantize_q8_1(p.hcout, p.act_q8, E, 1, st);
                bk::q80_screen_top1(w.head_screen, w.head_q8, p.act_q8, E, d.vocab, p.screen, p.pick, st);
            }
            cudaMemcpyAsync(p.h_tok, p.pick, 4, cudaMemcpyDeviceToHost, st);
            if (!need && on_row && j > 0) on_row(j, prev);
            if (!synced()) return false;
        } catch (const std::exception& e) {
            why = std::string("dfly: ") + e.what();
            return false;
        }
        tok = *p.h_tok;
        if (sampled_chance && need && d.lc_rank) chance = dfly_sampled_chance(chance, *p.h_conf);
        if (!need) chance = 1.0f / (1.0f + std::exp(-(*p.h_conf + p.bias)));
        return true;
    };
    if (!dfly_draft_loop(p.n, p.anchor, step, ids, conf, made)) {
        err = why.empty() ? "dfly: the heads failed" : why;
        return false;
    }
    return true;
}

// ---- what a session holds -----------------------------------------------------------------------------------------------

DflyHook::~DflyHook() = default;

bool DflyHook::init(const DflyWeights* w, int sel_cap, int64_t ctx, std::function<bool(int32_t, float*)> embed,
                    const std::string& dump, KvRow row, std::string& err) {
    if (!w) return true;
    row_ = row;
    dump_ = dump;
    embed_ = embed;
    w_ = w;
    ctx_ = ctx;
    tap_ = DflyTap::create(w->dims, sel_cap, err);
    if (!tap_) return false;
    DflyRunner::Env env;
    env.w = w;
    cudaGetDevice(&env.main_device);
    env.device = w->device();
    env.embed = std::move(embed);
    env.sel_cap = sel_cap;
    env.row = row;
    runner_ = DflyRunner::create(env, err);
    if (!runner_) {
        tap_.reset();
        w_ = nullptr;
        return false;
    }
    return true;
}

model::Result DflyHook::draft_begin(int32_t anchor, int64_t pos, int n, const std::vector<uint8_t*>& cache, void* stream,
                                    int64_t rope_pos) {
    if (!runner_) return {model::Status::NotImplemented, "hy4flash: the pack has no drafter, or --spec is 0"};
    pending_ = 0;
    n = w_->dims.draft_count(n, pos, ctx_);
    if (!n) return {};
    const int row = tap_->source_row(pos);
    if (row < 0) return {};   // no hidden state to draft from (a prompt's end): the window goes plain
    const void* caches[kDflyMaxLayers];
    for (int i = 0; i < w_->dims.layers; ++i) caches[i] = cache[(size_t) w_->dims.kv_layers[(size_t) i]];
    std::string err;
    if (!runner_->begin(anchor, pos, n, *tap_, row, caches, stream, err, rope_pos)) return {model::Status::Error, "hy4flash: " + err};
    pending_ = n;
    if (!dump_.empty() && dumped_ < 200) {   // --diag-dump: this block's inputs, for a comparison with a reference
        ++dumped_;
        cudaStreamSynchronize((cudaStream_t) stream);
        const std::string base = dump_ + "/dfly_" + std::to_string(pos) + "_";
        auto put = [&](const std::string& name, const void* dev, size_t bytes) {
            std::vector<uint8_t> h(bytes);
            basalt::core::device_copy(h.data(), dev, bytes, cudaMemcpyDeviceToHost);
            if (std::FILE* f = std::fopen((base + name).c_str(), "wb")) {
                std::fwrite(h.data(), 1, bytes, f);
                std::fclose(f);
            }
        };
        dump_pos_ = pos;
        dump_anchor_ = anchor;
        dump_n_ = n;
        put("hid.f32", tap_->hidden_row(row), (size_t) w_->dims.E * 4);
        for (int i = 0; i < w_->dims.layers; ++i)
            if (tap_->count(i, row) < 0 && row_ == KvRow::Fp16) put("kv" + std::to_string(i) + ".f16", caches[i], (size_t) pos * kDflyRowWidth * 2);
    }
    return {};
}

model::Result DflyHook::draft_end(int32_t* ids, float* conf, int max_n, int& n, void* stream,
                                  const model::ModelSession::DraftNeed& need, bool sampled_chance) {
    if (!runner_) return {model::Status::NotImplemented, "hy4flash: the pack has no drafter, or --spec is 0"};
    n = 0;
    if (pending_ == 0) return {};
    std::string err;
    int32_t tok[kDflyMaxDrafts];
    float ch[kDflyMaxDrafts];
    const int block = pending_, most = std::min(max_n, block);
    pending_ = 0;
    int made = 0;
    std::function<bool(const float*, int)> wanted;
    if (need) wanted = [&](const float* c, int j) { return j < most && need(c, j, most); };
    if (!runner_->finish(tok, ch, made, stream, err, on_row_, wanted, sampled_chance)) return {model::Status::Error, "hy4flash: " + err};
    if (dump_pos_ >= 0 && !dump_.empty()) {   // --diag-dump: what the block computed
        std::vector<float> z((size_t) w_->dims.query_rows(block) * w_->dims.E), a(w_->dims.E), m(w_->dims.E);
        runner_->copy_block(z.data(), w_->dims.query_rows(block), stream);
        embed_(dump_anchor_, a.data());
        embed_(w_->dims.mask_id, m.data());
        const std::string base = dump_ + "/dfly_" + std::to_string(dump_pos_) + "_out_";
        auto wr = [&](const char* name, const void* p, size_t bytes) {
            if (std::FILE* f = std::fopen((base + name).c_str(), "wb")) { std::fwrite(p, 1, bytes, f); std::fclose(f); }
        };
        wr("z.f32", z.data(), z.size() * 4);
        wr("anchor_emb.f32", a.data(), a.size() * 4);
        wr("mask_emb.f32", m.data(), m.size() * 4);
        wr("tok.i32", tok, (size_t) made * 4);
        dump_pos_ = -1;
    }
    n = std::min(max_n, made);
    std::copy(tok, tok + n, ids);
    std::copy(ch, ch + n, conf);
    return {};
}
}  // namespace basalt::models::hy4flash
