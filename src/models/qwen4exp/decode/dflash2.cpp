// src/models/qwen4exp/decode/dflash2.cpp - see the header.
#include "basalt/models/qwen4exp/decode/dflash2.hpp"

#include "basalt/core/diag.hpp"
#include "basalt/core/gpu_mem_info.hpp"
#include "basalt/core/loader.hpp"
#include "basalt/core/on_device.hpp"
#include "basalt/kernels/dense_ops.hpp"
#include "basalt/kernels/gqa_attn.hpp"
#include "basalt/kernels/head_topk.hpp"
#include "basalt/kernels/logprobs.hpp"
#include "basalt/kernels/native_mmvq.hpp"
#include "basalt/kernels/nvfp4_planes.hpp"
#include "basalt/kernels/pdl.hpp"
#include "basalt/kernels/window_segs.hpp"
#include "basalt/log.hpp"
#include "basalt/models/qwen4exp/decode/dflash2_checks.hpp"
#include "basalt/models/qwen4exp/decode/native_head.hpp"
#include "basalt/models/qwen4exp/kernels/q80_vhead.hpp"
#include "basalt/models/qwen4exp/kernels/verify_kernels.hpp"

#include <algorithm>
#include <chrono>
#include <climits>
#include <cstring>
#include <optional>
#include <vector>

namespace basalt::core {
namespace wg = basalt::kernels::wgemm;

namespace {

constexpr int kGgmlQ8_0 = 8;

// A lane's buffers: `rows` tap rows (a commit's rows), lane 0's also a draft of `draft_rows` rows.  act: bf16 values, the
// widest of a commit's packed taps and a draft's rows (its normed input, attention output and SwiGLU rows); kv: the K (and
// V) rows kv_layers' layers take at once, or a draft's.
struct LaneSize {
    int64_t rows = 0, act = 0, kv = 0;
};
LaneSize lane_size(const Dflash2Config& c, int64_t n_embd, int64_t rows, int64_t draft_rows) {
    const int64_t NT = (int64_t) c.targets.size(), AQ = (int64_t) c.n_head * c.head_dim;
    LaneSize z;
    z.rows = rows;
    z.act = std::max(rows * NT * n_embd, draft_rows * std::max({n_embd, AQ, (int64_t) c.ff}));
    z.kv = std::max(draft_rows, std::min((int64_t) c.layers * rows, (int64_t) Dflash2Drafter::kTapRows));
    return z;
}
uint64_t lane_bytes(const Dflash2Config& c, int64_t n_embd, const LaneSize& z) {
    const int64_t NT = (int64_t) c.targets.size(), KV = (int64_t) c.n_kv * c.head_dim;
    return (uint64_t) (z.rows * NT * n_embd * 4 + z.act * 2 + z.rows * n_embd * 4 + 2 * z.kv * KV * 4 + z.rows * 3 * 4);
}

// An integer setting in int's range (a value outside it is refused, not truncated).
int num(const Json& m, const char* k, bool& ok) {
    const Json* v = m.get(k);
    const bool whole = v != nullptr && v->type == Json::Type::Int && v->u <= (uint64_t) INT_MAX;
    if (!whole) { ok = false; return 0; }
    return v->neg ? -(int) v->u : (int) v->u;
}

float bf16_to_f32(uint16_t h) {
    uint32_t u = (uint32_t) h << 16;
    float f;
    std::memcpy(&f, &u, 4);
    return f;
}

}  // namespace

bool Dflash2Config::from_meta(const Json& meta, const ModelGeometry& g, uint64_t section_bytes, Dflash2Config& c,
                              std::string& err) {
    const Json* d = meta.get("dflash2");
    if (d == nullptr || !d->is_object()) { err = "dflash2: the pack has no meta.dflash2"; return false; }
    bool ok = true;
    c.layers = num(*d, "layers", ok);
    c.block = num(*d, "block", ok);
    c.mask_id = num(*d, "mask_token_id", ok);
    c.window = num(*d, "window", ok);
    c.n_head = num(*d, "heads", ok);
    c.n_kv = num(*d, "kv_heads", ok);
    c.head_dim = num(*d, "head_dim", ok);
    c.ff = num(*d, "ff", ok);
    c.conv_group = num(*d, "conv_group", ok);
    c.rank = num(*d, "rank", ok);
    c.top_k = num(*d, "top_k", ok);
    const Json* th = d->get("rope_theta");
    const Json* eps = d->get("eps");
    const Json* causal = d->get("causal");
    const Json* t = d->get("target_layers");
    if (!ok || th == nullptr || eps == nullptr || causal == nullptr || t == nullptr || !t->is_array()) {
        err = "dflash2: meta.dflash2 lacks a setting";
        return false;
    }
    c.theta = (float) th->num();
    c.eps = (float) eps->num();
    c.causal = causal->b;
    c.targets.clear();
    if (t->count != t->items.size()) { err = "dflash2: more target layers than the engine reads"; return false; }
    for (const Json& x : t->items) {
        if (!dflash2_target_ok(x, g.n_layers)) { err = "dflash2: a target layer outside the model"; return false; }
        c.targets.push_back((int) x.u);
    }
    if (c.block < 2 || c.block > 16 || c.layers < 1 || c.head_dim != 128 || c.n_kv < 1 || c.n_head % c.n_kv != 0 ||
        c.conv_group < 1 || g.n_embd % c.conv_group != 0 || c.top_k < 1 || c.top_k > kernels::kLogprobMaxTop ||
        c.rank < 1 || c.window < 1 || c.targets.empty()) {
        err = "dflash2: a drafter shape the engine does not run";
        return false;
    }
    if (!dflash2_shapes_bounded(g.n_embd, c.n_head, c.n_kv, c.head_dim, c.ff, c.conv_group, (int64_t) c.targets.size(),
                                c.rank, c.window)) {
        err = "dflash2: a drafter shape past the engine's limits";
        return false;
    }
    if (!dflash2_shapes_fit(g.n_embd, c.layers, c.n_head, c.n_kv, c.head_dim, c.ff, c.conv_group, (int64_t) c.targets.size(),
                            section_bytes)) {
        err = "dflash2: the drafter's shapes do not fit its section";
        return false;
    }
    return true;
}

void Dflash2Drafter::destroy_batch_graphs() {
    {
        const OnDevice on(device_);
        for (BatchGraph& g : batch_graphs_)
            if (g.exec != nullptr) {
                cudaGraphExecDestroy(g.exec);
                g.exec = nullptr;
            }
    }
    if (tp_on_ && tp_.dev >= 0) {
        const OnDevice on1(tp_.dev);
        for (BatchGraph& g : batch_graphs_)
            if (g.exec1 != nullptr) {
                cudaGraphExecDestroy(g.exec1);
                g.exec1 = nullptr;
            }
    }
    batch_graphs_.clear();
    batch_warmed_ = false;
}

void Dflash2Drafter::clear_draft_graphs() {
    {
        const OnDevice on(device_);
        for (cudaGraphExec_t& g : draft_graphs_) {
            if (g != nullptr) {
                cudaGraphExecDestroy(g);
                g = nullptr;
            }
        }
    }
    if (tp_on_ && tp_.dev >= 0) {
        const OnDevice on1(tp_.dev);
        for (cudaGraphExec_t& g : tp_.draft_graphs) {
            if (g != nullptr) {
                cudaGraphExecDestroy(g);
                g = nullptr;
            }
        }
    }
    draft_warmed_ = false;
}

void Dflash2Drafter::reset_tp_vocab_map() {
    const OnDevice on(device_);
    if (tp_stage_pending_ && tp_stage_done_ != nullptr) (void) cudaEventSynchronize(tp_stage_done_);
    tp_stage_pending_ = false;
    if (tp_stage_done_ != nullptr) { cudaEventDestroy(tp_stage_done_); tp_stage_done_ = nullptr; }
    if (tp_h_stage_ != nullptr) { cudaFreeHost(tp_h_stage_); tp_h_stage_ = nullptr; }
    tp_map_ = nullptr;
    tp_n_base0_ = 0;
    tp_n_rows_ = 0;
}

Dflash2Drafter::~Dflash2Drafter() {
    destroy_batch_graphs();
    clear_draft_graphs();
    if (tp_sync_ready_) {
        kernels::tp_sync_free(tp_sync_);
        tp_sync_ready_ = false;
    }
    if (tp_.dev >= 0) {
        const OnDevice on1(tp_.dev);
        for (void* p : tp_.allocs) cudaFree(p);
        for (Lane& ln : tp_.lane)
            if (ln.h_pos) cudaFreeHost(ln.h_pos);
        if (tp_.own) cudaStreamDestroy(tp_.own);
        if (tp_.early) cudaStreamDestroy(tp_.early);
        if (tp_.draft_s) cudaStreamDestroy(tp_.draft_s);
        if (tp_.early_done) cudaEventDestroy(tp_.early_done);
        if (tp_.draft_done) cudaEventDestroy(tp_.draft_done);
    }
    const OnDevice on(device_);
    reset_tp_vocab_map();
    vocab_map_.reset();
    for (void* p : allocs_) cudaFree(p);
    if (h_meta_) cudaFreeHost(h_meta_);
    if (h_ids_) cudaFreeHost(h_ids_);
    if (h_conf_) cudaFreeHost(h_conf_);
    if (h_draws_) cudaFreeHost(h_draws_);
    if (pred_host_) cudaFreeHost(pred_host_);
    if (succ_host_) cudaFreeHost(succ_host_);
    for (float* p : relay_ver_)
        if (p) cudaFreeHost(p);
    for (float* p : relay_prefill_)
        if (p) cudaFreeHost(p);
    for (Lane& ln : lane_)
        if (ln.h_pos) cudaFreeHost(ln.h_pos);
    if (own_) cudaStreamDestroy(own_);
    if (early_) cudaStreamDestroy(early_);
    if (early_done_) cudaEventDestroy(early_done_);
}

void* Dflash2Drafter::dev(size_t bytes, bool& ok) {
    void* p = nullptr;
    if (!ok || cudaMalloc(&p, std::max<size_t>(bytes, 16)) != cudaSuccess) {
        ok = false;
        (void) cudaGetLastError();
        return nullptr;
    }
    allocs_.push_back(p);
    return p;
}

void* Dflash2Drafter::tp_dev(size_t bytes, bool& ok) {
    void* p = nullptr;
    if (!ok || cudaMalloc(&p, std::max<size_t>(bytes, 16)) != cudaSuccess) {
        ok = false;
        (void) cudaGetLastError();
        return nullptr;
    }
    tp_.allocs.push_back(p);
    return p;
}

uint64_t Dflash2Drafter::plan_bytes(const Dflash2Config& c, const ModelGeometry& g, int sessions, int window_rows,
                                    uint64_t section_bytes, uint64_t head_bytes) {
    const uint64_t cap = (uint64_t) c.window + 64;
    const uint64_t rings = (uint64_t) c.layers * 2 * cap * c.n_kv * c.head_dim * 2;   // session 0's; the others' come on use
    // the draft scratch for a block per batch slot
    const int64_t rows = (int64_t) c.block * std::min(std::max(sessions, 1), kBatchSlots);
    const uint64_t taps = lane_bytes(c, g.n_embd, lane_size(c, g.n_embd, std::max(window_rows, 1), rows)) +
                          lane_bytes(c, g.n_embd, lane_size(c, g.n_embd, kTapRows, 0));
    const int64_t N = g.n_embd, AQ = (int64_t) c.n_head * c.head_dim, groups = N / c.conv_group;
    const uint64_t per_row = (uint64_t) (4 * N + 4 * groups + 3 * AQ + 3 * (int64_t) c.ff + c.rank + kernels::kLogprobStride) * 4 + 2 * N;
    // the solo draft's mask-token rows and candidate_path's pair scores
    const uint64_t solo = (uint64_t) (c.block - 1) * N * 4 + kernels::candidate_path_pair_floats(c.block - 1, c.top_k) * 4;
    const uint64_t att = kernels::gqa_decode_scratch_floats(cap + c.block, (int) rows, c.n_head, c.head_dim) * 4;
    // the head's top-k scratch (rows of an int8 head of these bytes, at most)
    const uint64_t topk = kernels::head_topk::scratch_bytes((int64_t) (head_bytes / (uint64_t) g.n_embd), (int) rows);
    return section_bytes + rings + taps + topk + solo + (uint64_t) rows * per_row + att + (64ull << 20);
}

int Dflash2Drafter::tap_slot(int64_t l) const {
    for (size_t k = 0; k < c_.targets.size(); ++k)
        if (c_.targets[k] == l) return (int) k;
    return -1;
}

bool Dflash2Drafter::map_selector_codebooks(const uint16_t* pred, const uint16_t* succ, size_t bytes) {
    const OnDevice on(device_);
    void* pred_device = nullptr;
    void* succ_device = nullptr;
    auto map = [&](void*& host, void*& device) {
        void* block = nullptr;
        if (cudaHostAlloc(&block, bytes, cudaHostAllocMapped | cudaHostAllocPortable) != cudaSuccess) return false;
        host = block;
        return cudaHostGetDevicePointer(&device, host, 0) == cudaSuccess;
    };
    void* pred_host = nullptr;
    void* succ_host = nullptr;
    if (!map(pred_host, pred_device) || !map(succ_host, succ_device)) {
        (void) cudaGetLastError();
        if (pred_host) cudaFreeHost(pred_host);
        if (succ_host) cudaFreeHost(succ_host);
        return false;
    }
    std::memcpy(pred_host, pred, bytes);
    std::memcpy(succ_host, succ, bytes);
    pred_host_ = pred_host;
    succ_host_ = succ_host;
    pred_all_ = static_cast<const uint16_t*>(pred_device);
    succ_all_ = static_cast<const uint16_t*>(succ_device);
    return true;
}

bool Dflash2Drafter::shortlist_selector(const uint16_t* pred, const uint16_t* succ, const std::vector<int32_t>& listed,
                                        std::string& err) {
    const OnDevice on(device_);
    const size_t rank = (size_t) c_.rank, n = listed.size();
    // the listed tokens' rows on the device, and each token's row there (-1: not listed)
    std::vector<int32_t> col((size_t) sel_rows_, -1);
    std::vector<uint16_t> rows(n * rank);
    bool ok = true;
    uint16_t* dp = (uint16_t*) dev(n * rank * 2, ok);
    uint16_t* ds = (uint16_t*) dev(n * rank * 2, ok);
    int32_t* dc = (int32_t*) dev(col.size() * 4, ok);
    for (size_t i = 0; i < n; ++i) col[(size_t) listed[i]] = (int32_t) i;
    for (auto [src, dst] : {std::pair{pred, dp}, std::pair{succ, ds}}) {
        for (size_t i = 0; i < n; ++i) std::memcpy(&rows[i * rank], src + (size_t) listed[i] * rank, rank * 2);
        ok = ok && cudaMemcpy(dst, rows.data(), rows.size() * 2, cudaMemcpyHostToDevice) == cudaSuccess;
    }
    ok = ok && cudaMemcpy(dc, col.data(), col.size() * 4, cudaMemcpyHostToDevice) == cudaSuccess;
    if (!ok) { err = "dflash2: out of device memory for the selector's shortlist"; return false; }
    pred_ = dp;
    succ_ = ds;
    col_of_ = dc;
    basalt::log::info("basalt dflash2", "selector rows of %zu listed tokens on the device, the whole codebooks in %.1f MiB of "
                      "pinned host memory", n, (double) ((size_t) sel_rows_ * rank * 4) / 1048576.0);
    return true;
}

bool Dflash2Drafter::setup_remote_taps(uint64_t remote_mask, int n_prefill_slots, std::string& err, int n_ver_slots) {
    const OnDevice on(device_);
    for (float* p : relay_ver_)
        if (p) cudaFreeHost(p);
    relay_ver_.clear();
    for (float* p : relay_prefill_)
        if (p) cudaFreeHost(p);
    relay_prefill_.clear();
    remote_cols_.clear();
    remote_targets_.clear();
    if (remote_mask == 0) return true;
    for (size_t k = 0; k < c_.targets.size() && k < 64; ++k)
        if ((remote_mask & (1ull << k)) != 0) {
            remote_cols_.push_back((int) k);
            remote_targets_.push_back(c_.targets[k]);
        }
    if (remote_cols_.empty()) return true;
    const size_t rld = (size_t) remote_tap_ld();
    const int nv = std::max(n_ver_slots, 1);
    const size_t ver_bytes = (size_t) std::max<int>(kernels::kVerifyMaxT, lane_[0].rows) * rld * sizeof(float);
    relay_ver_.resize((size_t) nv, nullptr);
    for (int i = 0; i < nv; ++i) {
        if (cudaHostAlloc((void**) &relay_ver_[(size_t) i], ver_bytes, cudaHostAllocPortable) != cudaSuccess) {
            (void) cudaGetLastError();
            err = "dflash2: pinned host relay for remote decode taps failed";
            return false;
        }
    }
    const int ns = std::max(n_prefill_slots, 1);
    const size_t pf_bytes = (size_t) kTapRows * rld * sizeof(float);
    relay_prefill_.resize((size_t) ns, nullptr);
    for (int i = 0; i < ns; ++i) {
        if (cudaHostAlloc((void**) &relay_prefill_[(size_t) i], pf_bytes, cudaHostAllocPortable) != cudaSuccess) {
            (void) cudaGetLastError();
            err = "dflash2: pinned host relay for remote prefill taps failed";
            return false;
        }
    }
    basalt::log::info("basalt dflash2", "remote taps on earlier stages: %zu of %zu target layers (%.1f MiB pinned relay)",
                      remote_cols_.size(), c_.targets.size(),
                      (double) ((size_t) nv * ver_bytes + (size_t) ns * pf_bytes) / 1048576.0);
    return true;
}

void Dflash2Drafter::copy_remote_taps(int lane, int row0, int n, int relay_slot, cudaStream_t s) const {
    if (remote_cols_.empty() || n <= 0) return;
    const float* src_base = lane == 0
                                ? (!relay_ver_.empty() ? relay_ver_[(size_t) (relay_slot % (int) relay_ver_.size())] : nullptr)
                                : (!relay_prefill_.empty() ? relay_prefill_[(size_t) (relay_slot % (int) relay_prefill_.size())] : nullptr);
    if (src_base == nullptr) return;
    const int64_t N = n_embd_, K = tap_ld(), RLD = remote_tap_ld();
    for (size_t r = 0; r < remote_cols_.size(); ++r) {
        const int k = remote_cols_[r];
        cudaMemcpy2DAsync(lane_[lane].taps + (size_t) row0 * K + (size_t) k * N, (size_t) K * sizeof(float),
                          src_base + (size_t) row0 * RLD + r * (size_t) N, (size_t) RLD * sizeof(float),
                          (size_t) N * sizeof(float), (size_t) n, cudaMemcpyHostToDevice, s);
    }
}

bool Dflash2Drafter::load(const FileRange& section, const FileRange& vocab, const Json& meta, const ModelGeometry& g, int sessions,
                          int window_rows, std::string& err, int tp_dev_id) {
    if (cudaGetDevice(&device_) != cudaSuccess) device_ = 0;
    const OnDevice on_main(device_);
    if (!Dflash2Config::from_meta(meta, g, section.bytes, c_, err)) return false;
    vocab_ = vocab;
    const Json* tens = meta.get("dflash2")->get("tensors");
    if (tens == nullptr || !tens->is_object()) { err = "dflash2: meta.dflash2 has no tensor table"; return false; }
    n_embd_ = g.n_embd;
    const int64_t N = n_embd_;
    const int NT = (int) c_.targets.size();
    const int groups = (int) (N / c_.conv_group);
    std::vector<uint8_t> host((size_t) section.bytes);
    if (!read_range_at(section, 0, host.data(), section.bytes, err)) return false;

    // a tensor's place in the section; `type` its stored type (BF16 when the record names none)
    auto find_as = [&](const std::string& name, int64_t elems, uint64_t& off, std::string& type) {
        const Json* t = tens->get(name);
        const Json* ty = t ? t->get("type") : nullptr;
        type = ty != nullptr && ty->is_string() ? ty->s : "BF16";
        const uint64_t want = type == "BF16"           ? (uint64_t) elems * 2
                              : type == "Q8_0"         ? (uint64_t) elems / 32 * 34
                              : type == "NVFP4_PLANES" ? (uint64_t) elems / 64 * 36
                                                       : 0;
        if (want == 0 || !dflash2_span(t, want, section.bytes, off)) {
            err = "dflash2: tensor " + name + " is missing or has the wrong size or type";
            return false;
        }
        return true;
    };
    auto find = [&](const std::string& name, int64_t elems, uint64_t& off) {
        std::string type;
        if (!find_as(name, elems, off, type)) return false;
        if (type != "BF16") { err = "dflash2: tensor " + name + " is not BF16"; return false; }
        return true;
    };

    // Check whether TP=2 sharding of the drafter layers is supported for this pack
    const int64_t AQ_full = (int64_t) c_.n_head * c_.head_dim, KV_full = (int64_t) c_.n_kv * c_.head_dim;
    bool can_tp = (tp_dev_id >= 0 && tp_dev_id != device_ &&
                   c_.n_head % 2 == 0 && c_.n_kv % 2 == 0 && c_.ff % 2 == 0 &&
                   (AQ_full / 2) % 1024 == 0 && (c_.ff / 2) % 1024 == 0);
    if (can_tp) {
        auto is_q8 = [&](const std::string& name) {
            const Json* t = tens->get(name);
            const Json* ty = t ? t->get("type") : nullptr;
            return ty != nullptr && ty->is_string() && ty->s == "Q8_0";
        };
        for (int l = 0; l < c_.layers && can_tp; ++l) {
            const std::string p = "layers." + std::to_string(l) + ".";
            can_tp = is_q8(p + "self_attn.q_proj.weight") && is_q8(p + "self_attn.k_proj.weight") &&
                     is_q8(p + "self_attn.v_proj.weight") && is_q8(p + "self_attn.o_proj.weight") &&
                     is_q8(p + "mlp.gate_proj.weight") && is_q8(p + "mlp.up_proj.weight") &&
                     is_q8(p + "mlp.down_proj.weight");
        }
    }
    tp_on_ = can_tp;
    n_head_local_ = tp_on_ ? c_.n_head / 2 : c_.n_head;
    n_kv_local_ = tp_on_ ? c_.n_kv / 2 : c_.n_kv;
    ff_local_ = tp_on_ ? c_.ff / 2 : c_.ff;
    const int64_t AQ = (int64_t) n_head_local_ * c_.head_dim, KV = (int64_t) n_kv_local_ * c_.head_dim;

    const int B = c_.block;
    // the draft scratch: a block per batch slot (draft takes the first block's rows)
    const int RB = B * std::min(std::max(sessions, 1), kBatchSlots);
    rows_max_ = RB;

    // the selector's codebooks, [vocab][rank] each (the vocabulary checked at bind).  With a draft vocabulary the device
    // holds the listed tokens' rows only (kernels::SelectorRows): the whole tables stay in mapped host memory for the
    // other tokens, and the section goes to the device without them.
    const std::string pred_name = "candidate_selector.predecessor_codebook";
    const std::string succ_name = "candidate_selector.successor_codebook";
    {
        const Json* t = tens->get(pred_name);
        const Json* b = t ? t->get("bytes") : nullptr;
        sel_rows_ = b ? (int64_t) (b->u64() / 2 / (uint64_t) c_.rank) : 0;
    }
    const uint64_t table_bytes = (uint64_t) sel_rows_ * c_.rank * 2;
    uint64_t pred_off = 0, succ_off = 0;
    if (!find(pred_name, sel_rows_ * c_.rank, pred_off) || !find(succ_name, sel_rows_ * c_.rank, succ_off)) return false;
    const auto* pred_data = reinterpret_cast<const uint16_t*>(host.data() + pred_off);
    const auto* succ_data = reinterpret_cast<const uint16_t*>(host.data() + succ_off);
    const uint64_t cut[2] = {std::min(pred_off, succ_off), std::max(pred_off, succ_off)};   // in the section's order
    std::vector<int32_t> listed;
    // the shortlist keeps the device offsets past each cut aligned, and takes codebooks that do not overlap
    bool shortlist = dflash2_head_mode(vocab_.empty() ? 0 : vocab_.size()) == Dflash2Head::Listed &&
                     (tp_on_ || (table_bytes % 256 == 0 && cut[0] + table_bytes <= cut[1]));
    if (shortlist) {
        if (!dflash2_read_list(vocab_, sel_rows_, c_.top_k, listed, err)) return false;
        if (!map_selector_codebooks(pred_data, succ_data, table_bytes)) {
            basalt::log::warn("basalt dflash2", "selector codebooks could not be mapped; using device tables");
            shortlist = false;
        }
    }

    bool ok = true;
    if (!tp_on_) {
        // a span's place on the device: the section's offset less the cut codebooks before it
        auto dev_off = [&](uint64_t off) {
            if (!shortlist) return off;
            return off - (off >= cut[0] + table_bytes ? table_bytes : 0) - (off >= cut[1] + table_bytes ? table_bytes : 0);
        };
        auto in_cut = [&](uint64_t off, uint64_t bytes) {
            for (uint64_t c : cut)
                if (shortlist && off < c + table_bytes && c < off + bytes) return true;
            return false;
        };
        {   // the section's bytes to the device, less the cut codebooks
            w_ = (uint8_t*) dev(section.bytes - (shortlist ? 2 * table_bytes : 0), ok);
            const uint64_t from[3] = {0, cut[0] + table_bytes, cut[1] + table_bytes};
            const uint64_t to[3] = {cut[0], cut[1], section.bytes};
            for (int k = 0; ok && k < (shortlist ? 3 : 1); ++k) {
                const uint64_t a = shortlist ? from[k] : 0, z = shortlist ? to[k] : section.bytes;
                ok = cudaMemcpy(w_ + dev_off(a), host.data() + a, z - a, cudaMemcpyHostToDevice) == cudaSuccess;
            }
            if (!ok) { err = "dflash2: the weights do not fit on the device"; return false; }
        }
        // a device tensor's bytes; one inside a cut codebook is refused
        auto at = [&](const std::string& name, uint64_t off, uint64_t bytes) -> uint8_t* {
            if (in_cut(off, bytes)) { err = "dflash2: tensor " + name + " overlaps the selector's codebooks"; return nullptr; }
            return w_ + dev_off(off);
        };
        auto f32 = [&](const std::string& name, int64_t elems) -> float* {
            uint64_t off = 0;
            if (!find(name, elems, off)) return nullptr;
            std::vector<float> v((size_t) elems);
            const uint16_t* src = (const uint16_t*) (host.data() + off);
            for (int64_t i = 0; i < elems; ++i) v[(size_t) i] = bf16_to_f32(src[i]);
            float* d = (float*) dev((size_t) elems * 4, ok);
            if (!ok || cudaMemcpy(d, v.data(), (size_t) elems * 4, cudaMemcpyHostToDevice) != cudaSuccess) {
                err = "dflash2: out of device memory";
                return nullptr;
            }
            return d;
        };
        // a projection as stored: BF16 rows, NVFP4 planes (its FP32 scale in the record), or Q8_0 blocks laid out as Q8 planes
        // in place
        void* q8_tmp = nullptr;
        size_t q8_cap = 0;
        auto mat = [&](const std::string& name, int64_t rows, int64_t K) -> Mat {
            Mat m;
            uint64_t off = 0;
            std::string type;
            if (!err.empty() || !find_as(name, rows * K, off, type)) return m;
            const uint64_t bytes = type == "BF16" ? (uint64_t) (rows * K) * 2
                                   : type == "Q8_0" ? (uint64_t) (rows * K) / 32 * 34 : (uint64_t) (rows * K) / 64 * 36;
            uint8_t* w = at(name, off, bytes);
            if (w == nullptr) return m;
            m.w = w;
            if (type == "BF16") return m;
            if (type == "NVFP4_PLANES") {
                const Json* sc = tens->get(name)->get("scale");
                if (sc == nullptr || !sc->is_number() || !kernels::nvfp4p::fits(rows, K)) {
                    err = "dflash2: NVFP4 tensor " + name + " lacks its scale or has a shape the engine does not run";
                    return m;
                }
                const float v = (float) sc->num();
                float* d = (float*) dev(sizeof(float), ok);
                if (!ok || cudaMemcpy(d, &v, sizeof v, cudaMemcpyHostToDevice) != cudaSuccess) {
                    err = "dflash2: out of device memory";
                    return m;
                }
                m.scale = d;
                m.fmt = wg::Format::Nvfp4;
                return m;
            }
            const size_t n = (size_t) (rows * K) / 32 * 34;
            if (n > q8_cap) {
                if (q8_tmp) cudaFree(q8_tmp);
                q8_tmp = nullptr;
                q8_cap = n;
                if (cudaMalloc(&q8_tmp, n) != cudaSuccess) { err = "dflash2: out of device memory"; return m; }
            }
            if (cudaMemcpy(q8_tmp, w, n, cudaMemcpyDeviceToDevice) != cudaSuccess) { err = "dflash2: load failed"; return m; }
            wg::q8_planes(q8_tmp, rows, K, w, nullptr);
            m.fmt = wg::Format::Q8;
            return m;
        };
        fc_ = mat("fc.weight", N, N * NT);
        hidden_norm_ = f32("hidden_norm.weight", N);
        norm_ = f32("norm.weight", N);
        sel_h_ = mat("candidate_selector.hidden_projection.weight", c_.rank, N);
        if (!shortlist) {
            pred_ = (const uint16_t*) (w_ + pred_off);
            succ_ = (const uint16_t*) (w_ + succ_off);
        } else if (!shortlist_selector(pred_data, succ_data, listed, err)) {
            if (q8_tmp) cudaFree(q8_tmp);
            return false;
        }
        L_.resize((size_t) c_.layers);
        for (int l = 0; l < c_.layers && err.empty(); ++l) {
            const std::string p = "layers." + std::to_string(l) + ".";
            Layer& D = L_[(size_t) l];
            D.q = mat(p + "self_attn.q_proj.weight", AQ, N);
            D.k = mat(p + "self_attn.k_proj.weight", KV, N);
            D.v = mat(p + "self_attn.v_proj.weight", KV, N);
            D.o = mat(p + "self_attn.o_proj.weight", N, AQ);
            D.gate = mat(p + "mlp.gate_proj.weight", ff_local_, N);
            D.up = mat(p + "mlp.up_proj.weight", ff_local_, N);
            D.down = mat(p + "mlp.down_proj.weight", N, ff_local_);
            D.conv_a = mat(p + "attention_conv.kernel_projection.weight", 4LL * groups, N);
            D.conv_f = mat(p + "mlp_conv.kernel_projection.weight", 4LL * groups, N);
            if (err.empty() && (D.k.fmt != D.q.fmt || D.v.fmt != D.q.fmt || D.up.fmt != D.gate.fmt))
                err = "dflash2: layer " + std::to_string(l) + "'s projections of one product are stored in different types";
            D.attn_norm = f32(p + "input_layernorm.weight", N);
            D.post_norm = f32(p + "post_attention_layernorm.weight", N);
            D.q_norm = f32(p + "self_attn.q_norm.weight", c_.head_dim);
            D.k_norm = f32(p + "self_attn.k_norm.weight", c_.head_dim);
            D.base_a = f32(p + "attention_conv.base_kernel", 4 * N);
            D.base_f = f32(p + "mlp_conv.base_kernel", 4 * N);
        }
        if (q8_tmp) cudaFree(q8_tmp);
        if (!err.empty()) return false;
        if (cudaDeviceSynchronize() != cudaSuccess) { err = "dflash2: load failed on the device"; return false; }
    } else {
        // TP=2 DFlash 2: shard all drafter layers' Q/K/V/O and gate/up/down 50/50 across device_ (Rank 0) and tp_dev_id (Rank 1).
        tp_.dev = tp_dev_id;
        if (!kernels::tp_sync_alloc(tp_sync_, device_, tp_.dev, (int) ((int64_t) RB * N), 0, err)) {
            err = "dflash2 TP=2 sync: " + err;
            return false;
        }
        tp_sync_ready_ = true;

        enum class Slice { Full, Row0, Row1, Col0, Col1 };
        auto upload_bf16 = [&](const std::string& name, int64_t elems, bool on_rank1) -> const uint16_t* {
            uint64_t off = 0;
            if (!err.empty() || !find(name, elems, off)) return nullptr;
            const size_t nb = (size_t) elems * 2;
            const OnDevice on(on_rank1 ? tp_.dev : device_);
            void* p = on_rank1 ? tp_dev(nb, ok) : dev(nb, ok);
            if (!ok || cudaMemcpy(p, host.data() + off, nb, cudaMemcpyHostToDevice) != cudaSuccess) {
                err = "dflash2 TP=2: out of device memory (" + name + ")";
                return nullptr;
            }
            return (const uint16_t*) p;
        };
        auto upload_f32 = [&](const std::string& name, int64_t elems, bool on_rank1) -> float* {
            uint64_t off = 0;
            if (!err.empty() || !find(name, elems, off)) return nullptr;
            std::vector<float> v((size_t) elems);
            const uint16_t* src = (const uint16_t*) (host.data() + off);
            for (int64_t i = 0; i < elems; ++i) v[(size_t) i] = bf16_to_f32(src[i]);
            const OnDevice on(on_rank1 ? tp_.dev : device_);
            float* d = (float*) (on_rank1 ? tp_dev((size_t) elems * 4, ok) : dev((size_t) elems * 4, ok));
            if (!ok || cudaMemcpy(d, v.data(), (size_t) elems * 4, cudaMemcpyHostToDevice) != cudaSuccess) {
                err = "dflash2 TP=2: out of device memory (" + name + ")";
                return nullptr;
            }
            return d;
        };
        void* q8_tmp[2] = {nullptr, nullptr};
        size_t q8_cap[2] = {0, 0};
        std::vector<uint8_t> col_buf;
        static const int df_fp4 = (int) basalt::core::exp_flag("dflash2_nvfp4", 2.0);
        auto upload_mat = [&](const std::string& name, int64_t full_rows, int64_t full_K, Slice sl, bool on_rank1,
                              bool try_nvfp4 = false) -> Mat {
            Mat m;
            uint64_t off = 0;
            std::string type;
            if (!err.empty() || !find_as(name, full_rows * full_K, off, type)) return m;
            const int ri = on_rank1 ? 1 : 0;
            const OnDevice on(on_rank1 ? tp_.dev : device_);
            if (type == "BF16") {
                const size_t nb = (size_t) (full_rows * full_K) * 2;
                void* p = on_rank1 ? tp_dev(nb, ok) : dev(nb, ok);
                if (!ok || cudaMemcpy(p, host.data() + off, nb, cudaMemcpyHostToDevice) != cudaSuccess) {
                    err = "dflash2 TP=2: out of device memory (" + name + ")";
                    return m;
                }
                m.w = (const uint8_t*) p;
                m.fmt = wg::Format::Bf16;
                return m;
            }
            if (type == "NVFP4_PLANES") {
                const Json* sc = tens->get(name)->get("scale");
                if (sl != Slice::Full || sc == nullptr || !sc->is_number() || !kernels::nvfp4p::fits(full_rows, full_K)) {
                    err = "dflash2 TP=2: NVFP4 tensor " + name + " lacks its scale or has an unsupported shape";
                    return m;
                }
                const size_t nb = (size_t) (full_rows * full_K) / 64 * 36;
                void* p = on_rank1 ? tp_dev(nb, ok) : dev(nb, ok);
                const float v = (float) sc->num();
                float* d = (float*) (on_rank1 ? tp_dev(sizeof(float), ok) : dev(sizeof(float), ok));
                if (!ok || cudaMemcpy(p, host.data() + off, nb, cudaMemcpyHostToDevice) != cudaSuccess ||
                    cudaMemcpy(d, &v, sizeof v, cudaMemcpyHostToDevice) != cudaSuccess) {
                    err = "dflash2 TP=2: out of device memory (" + name + ")";
                    return m;
                }
                m.w = (const uint8_t*) p;
                m.scale = d;
                m.fmt = wg::Format::Nvfp4;
                return m;
            }
            // Q8_0 -> sliced compact Q8_0 -> NVFP4_PLANES (when enabled) or wg::q8_planes on target device
            const int64_t out_rows = (sl == Slice::Row0 || sl == Slice::Row1) ? full_rows / 2 : full_rows;
            const int64_t out_K = (sl == Slice::Col0 || sl == Slice::Col1) ? full_K / 2 : full_K;
            const size_t nb = (size_t) (out_rows * out_K) / 32 * 34;
            const uint8_t* src_ptr = host.data() + off;
            if (sl == Slice::Row1) {
                src_ptr += nb;
            } else if (sl == Slice::Col0 || sl == Slice::Col1) {
                col_buf.resize(nb);
                const size_t full_rb = (size_t) full_K / 32 * 34;
                const size_t half_rb = (size_t) out_K / 32 * 34;
                const size_t col_off = (sl == Slice::Col1) ? half_rb : 0;
                for (int64_t r = 0; r < full_rows; ++r)
                    std::memcpy(col_buf.data() + (size_t) r * half_rb, src_ptr + (size_t) r * full_rb + col_off, half_rb);
                src_ptr = col_buf.data();
            }
            if (nb > q8_cap[ri]) {
                if (q8_tmp[ri]) cudaFree(q8_tmp[ri]);
                q8_tmp[ri] = nullptr;
                q8_cap[ri] = nb;
                if (cudaMalloc(&q8_tmp[ri], nb) != cudaSuccess) { err = "dflash2 TP=2: out of device memory"; return m; }
            }
            if (!ok || cudaMemcpy(q8_tmp[ri], src_ptr, nb, cudaMemcpyHostToDevice) != cudaSuccess) {
                err = "dflash2 TP=2: upload failed (" + name + ")";
                return m;
            }
            if (try_nvfp4 && kernels::nvfp4p::fits(out_rows, out_K)) {
                const size_t fp4_b = kernels::nvfp4p::bytes(out_rows, out_K);
                void* dst = on_rank1 ? tp_dev(fp4_b, ok) : dev(fp4_b, ok);
                float* sc = (float*) (on_rank1 ? tp_dev(sizeof(float), ok) : dev(sizeof(float), ok));
                if (!ok) { err = "dflash2 TP=2: out of device memory (" + name + ")"; return m; }
                kernels::nvfp4p::from_q8(q8_tmp[ri], out_rows, out_K, dst, sc, nullptr);
                m.w = (const uint8_t*) dst;
                m.scale = sc;
                m.fmt = wg::Format::Nvfp4;
                return m;
            }
            void* dst = on_rank1 ? tp_dev(nb, ok) : dev(nb, ok);
            if (!ok) { err = "dflash2 TP=2: out of device memory (" + name + ")"; return m; }
            wg::q8_planes(q8_tmp[ri], out_rows, out_K, dst, nullptr);
            m.w = (const uint8_t*) dst;
            m.fmt = wg::Format::Q8;
            return m;
        };

        // Rank 0-only head/selector weights (+ norm on Rank 1 for TP=2 head_topk)
        if (!shortlist) {
            pred_ = upload_bf16(pred_name, sel_rows_ * c_.rank, false);
            succ_ = upload_bf16(succ_name, sel_rows_ * c_.rank, false);
        } else if (!shortlist_selector(pred_data, succ_data, listed, err)) {
            return false;
        }
        norm_ = upload_f32("norm.weight", N, false);
        tp_.norm = upload_f32("norm.weight", N, true);
        sel_h_ = upload_mat("candidate_selector.hidden_projection.weight", c_.rank, N, Slice::Full, false);
        // Replicated fc + hidden_norm on both ranks
        const bool fp4_fc = df_fp4 >= 2;
        const bool fp4_layers = df_fp4 >= 1;
        fc_ = upload_mat("fc.weight", N, N * NT, Slice::Full, false, fp4_fc);
        hidden_norm_ = upload_f32("hidden_norm.weight", N, false);
        tp_.fc = upload_mat("fc.weight", N, N * NT, Slice::Full, true, fp4_fc);
        tp_.hidden_norm = upload_f32("hidden_norm.weight", N, true);

        // Sharded drafter layers on Rank 0 and Rank 1
        L_.resize((size_t) c_.layers);
        tp_.L.resize((size_t) c_.layers);
        for (int l = 0; l < c_.layers && err.empty(); ++l) {
            const std::string p = "layers." + std::to_string(l) + ".";
            Layer& D0 = L_[(size_t) l];
            Layer& D1 = tp_.L[(size_t) l];
            D0.q = upload_mat(p + "self_attn.q_proj.weight", AQ_full, N, Slice::Row0, false, fp4_layers);
            D1.q = upload_mat(p + "self_attn.q_proj.weight", AQ_full, N, Slice::Row1, true, fp4_layers);
            D0.k = upload_mat(p + "self_attn.k_proj.weight", KV_full, N, Slice::Row0, false, fp4_layers);
            D1.k = upload_mat(p + "self_attn.k_proj.weight", KV_full, N, Slice::Row1, true, fp4_layers);
            D0.v = upload_mat(p + "self_attn.v_proj.weight", KV_full, N, Slice::Row0, false, fp4_layers);
            D1.v = upload_mat(p + "self_attn.v_proj.weight", KV_full, N, Slice::Row1, true, fp4_layers);
            D0.o = upload_mat(p + "self_attn.o_proj.weight", N, AQ_full, Slice::Col0, false, fp4_layers);
            D1.o = upload_mat(p + "self_attn.o_proj.weight", N, AQ_full, Slice::Col1, true, fp4_layers);
            D0.gate = upload_mat(p + "mlp.gate_proj.weight", c_.ff, N, Slice::Row0, false, fp4_layers);
            D1.gate = upload_mat(p + "mlp.gate_proj.weight", c_.ff, N, Slice::Row1, true, fp4_layers);
            D0.up = upload_mat(p + "mlp.up_proj.weight", c_.ff, N, Slice::Row0, false, fp4_layers);
            D1.up = upload_mat(p + "mlp.up_proj.weight", c_.ff, N, Slice::Row1, true, fp4_layers);
            D0.down = upload_mat(p + "mlp.down_proj.weight", N, c_.ff, Slice::Col0, false, fp4_layers);
            D1.down = upload_mat(p + "mlp.down_proj.weight", N, c_.ff, Slice::Col1, true, fp4_layers);
            D0.conv_a = upload_mat(p + "attention_conv.kernel_projection.weight", 4LL * groups, N, Slice::Full, false);
            D1.conv_a = upload_mat(p + "attention_conv.kernel_projection.weight", 4LL * groups, N, Slice::Full, true);
            D0.conv_f = upload_mat(p + "mlp_conv.kernel_projection.weight", 4LL * groups, N, Slice::Full, false);
            D1.conv_f = upload_mat(p + "mlp_conv.kernel_projection.weight", 4LL * groups, N, Slice::Full, true);
            D0.attn_norm = upload_f32(p + "input_layernorm.weight", N, false);
            D1.attn_norm = upload_f32(p + "input_layernorm.weight", N, true);
            D0.post_norm = upload_f32(p + "post_attention_layernorm.weight", N, false);
            D1.post_norm = upload_f32(p + "post_attention_layernorm.weight", N, true);
            D0.q_norm = upload_f32(p + "self_attn.q_norm.weight", c_.head_dim, false);
            D1.q_norm = upload_f32(p + "self_attn.q_norm.weight", c_.head_dim, true);
            D0.k_norm = upload_f32(p + "self_attn.k_norm.weight", c_.head_dim, false);
            D1.k_norm = upload_f32(p + "self_attn.k_norm.weight", c_.head_dim, true);
            D0.base_a = upload_f32(p + "attention_conv.base_kernel", 4 * N, false);
            D1.base_a = upload_f32(p + "attention_conv.base_kernel", 4 * N, true);
            D0.base_f = upload_f32(p + "mlp_conv.base_kernel", 4 * N, false);
            D1.base_f = upload_f32(p + "mlp_conv.base_kernel", 4 * N, true);
        }
        {
            const OnDevice on0(device_);
            if (q8_tmp[0]) cudaFree(q8_tmp[0]);
            if (cudaDeviceSynchronize() != cudaSuccess) ok = false;
        }
        {
            const OnDevice on1(tp_.dev);
            if (q8_tmp[1]) cudaFree(q8_tmp[1]);
            if (cudaDeviceSynchronize() != cudaSuccess) ok = false;
        }
        if (!err.empty()) return false;
        if (!ok) { err = "dflash2 TP=2: load failed on the device"; return false; }
    }
    host.clear();
    host.shrink_to_fit();
    // the rings: a window and a block past it, so a block's own cells never cover a position the window still reads
    cap_ = c_.window + 64;
    rings_.assign((size_t) std::max(sessions, 1), std::vector<Ring>((size_t) c_.layers));
    from_.assign(rings_.size(), 0);
    if (tp_on_) tp_.rings.assign((size_t) std::max(sessions, 1), std::vector<Ring>((size_t) c_.layers));
    if (!rings_for(0, err)) return false;

    Dflash2Config local_c = c_;
    local_c.n_head = n_head_local_;
    local_c.n_kv = n_kv_local_;
    local_c.ff = ff_local_;
    const unsigned pin_flags = tp_on_ ? cudaHostAllocPortable : cudaHostAllocDefault;
    // lane 0: a window's rows and the drafts' (it holds the draft's activations and K/V rows); lane 1: a prompt chunk's
    const LaneSize zs[2] = {lane_size(local_c, N, std::max(window_rows, 1), RB), lane_size(local_c, N, kTapRows, 0)};
    for (int k = 0; k < 2; ++k) {
        Lane& ln = lane_[k];
        const LaneSize& z = zs[k];
        ln.rows = (int) z.rows;
        ln.kv_rows = (int) z.kv;
        ln.taps = (float*) dev((size_t) z.rows * NT * N * 4, ok);
        // zeroed: the start's warm commit reads row 0 before any window has written the taps (solo.cpp)
        if (ok && cudaMemset(ln.taps, 0, (size_t) z.rows * NT * N * 4) != cudaSuccess) ok = false;
        ln.act = dev((size_t) z.act * 2, ok);
        ln.ctx = (float*) dev((size_t) z.rows * N * 4, ok);
        ln.kb = (float*) dev((size_t) z.kv * KV * 4, ok);
        ln.vb = (float*) dev((size_t) z.kv * KV * 4, ok);
        ln.pos3 = (int32_t*) dev((size_t) z.rows * 3 * 4, ok);
        if (ok && cudaHostAlloc((void**) &ln.h_pos, (size_t) kStages * z.rows * 3 * 4, pin_flags) != cudaSuccess)
            ok = false;
    }
    act_ = lane_[0].act;
    kb_ = lane_[0].kb;
    vb_ = lane_[0].vb;
    xn_ = (float*) dev((size_t) RB * N * 4, ok);
    if (ok && cudaStreamCreateWithFlags(&own_, cudaStreamNonBlocking) != cudaSuccess) ok = false;
    if (ok && cudaStreamCreateWithFlags(&early_, cudaStreamNonBlocking) != cudaSuccess) ok = false;
    if (ok && cudaEventCreateWithFlags(&early_done_, cudaEventDisableTiming) != cudaSuccess) ok = false;
    x_ = (float*) dev((size_t) RB * N * 4, ok);
    dyn_ = (float*) dev((size_t) RB * 4 * groups * 4, ok);
    q_ = (float*) dev((size_t) RB * AQ * 4, ok);
    qo_ = (float*) dev((size_t) RB * AQ * 4, ok);
    tmp_ = (float*) dev((size_t) RB * N * 4, ok);
    g_ = (float*) dev((size_t) RB * ff_local_ * 4, ok);
    u_ = (float*) dev((size_t) RB * ff_local_ * 4, ok);
    att_cells_ = cap_ + 64;
    att_scr_ = (float*) dev(kernels::gqa_decode_scratch_floats(att_cells_ + B, RB, n_head_local_, c_.head_dim) * 4, ok);
    selh_ = (float*) dev((size_t) RB * c_.rank * 4, ok);
    mask_x_ = (float*) dev((size_t) (B - 1) * N * 4, ok);
    mask_x_set_ = false;
    pairs_ = (float*) dev(kernels::candidate_path_pair_floats(B - 1, c_.top_k) * 4, ok);
    hq_ = dev((size_t) RB * N * 2 + 4096, ok);
    lp_ = (float*) dev((size_t) RB * kernels::kLogprobStride * 4, ok);
    tok_ = (int32_t*) dev((size_t) (4 * RB + 64) * 4, ok);   // draft_batch: the tokens, then 3 positions a row
    picks_ = (int32_t*) dev((size_t) (RB + 64) * 4, ok);
    ids_ = (int32_t*) dev((size_t) (RB + 64) * 4, ok);
    conf_ = (float*) dev((size_t) (RB + 64) * 4, ok);
    q_ids_ = (int32_t*) dev((size_t) kBatchSlots * (size_t) (B - 1) * (size_t) c_.top_k * 4, ok);
    q_p_ = (float*) dev((size_t) kBatchSlots * (size_t) (B - 1) * (size_t) c_.top_k * 4, ok);
    d_draws_ = (kernels::CandidateDraw*) dev((size_t) kBatchSlots * sizeof(kernels::CandidateDraw), ok);
    if (!ok || cudaHostAlloc((void**) &h_meta_, (size_t) (4 * RB + 64) * 4, pin_flags) != cudaSuccess ||
        cudaHostAlloc((void**) &h_ids_, (size_t) (RB + 64) * 4, cudaHostAllocDefault) != cudaSuccess ||
        cudaHostAlloc((void**) &h_conf_, (size_t) (RB + 64) * 4, cudaHostAllocDefault) != cudaSuccess ||
        cudaHostAlloc((void**) &h_draws_, (size_t) kBatchSlots * sizeof(kernels::CandidateDraw), cudaHostAllocDefault) !=
            cudaSuccess) {
        err = "dflash2: out of device memory for its rings and scratch";
        return false;
    }
    cudaMemset(picks_, 0, (size_t) (RB + 64) * 4);
    // the window gemm's workspace: every call shape for each lane (a commit's shapes, lane 0's also a draft's)
    size_t need_p[2] = {0, 0}, need_t[2] = {0, 0};
    for (int k = 0; k < 2; ++k) {
        size_t np = 0, nt = 0;
        auto need = [&](int64_t K, std::initializer_list<int64_t> rows, int T, wg::Epilogue epi = wg::Epilogue::Store) {
            for (wg::Format f : {wg::Format::Bf16, wg::Format::Q8, wg::Format::Nvfp4}) {
                if (epi == wg::Epilogue::SwiGLU && f != wg::Format::Nvfp4) continue;
                wg::Call cl;
                cl.fmt = f;
                cl.K = K;
                cl.epi = epi;
                cl.n = 0;
                for (int64_t r : rows) cl.m[cl.n++].rows = r;
                size_t p = 0, t = 0;
                wg::workspace_need(cl, p, t);
                const size_t gr = (size_t) (T + wg::kRows - 1) / wg::kRows;
                np = std::max(np, p * gr);
                nt = std::max(nt, t * gr);
            }
        };
        Lane& ln = lane_[k];
        need(N * NT, {N}, ln.rows);
        need(N, {KV, KV}, ln.rows);
        if (c_.layers > 1) need(N, {KV, KV, KV}, ln.rows);
        if (k == 0) {
            need(N, {4LL * groups}, RB);
            need(N, {AQ, KV, KV}, RB);
            need(AQ, {N}, RB);
            need(N, {ff_local_, ff_local_}, RB);
            need(N, {ff_local_, ff_local_}, RB, wg::Epilogue::SwiGLU);
            need(ff_local_, {N}, RB);
            need(N, {c_.rank}, RB);
        }
        need_p[k] = np;
        need_t[k] = nt;
        ln.ws.partial = (float*) dev(np * 4, ok);
        ln.ws.tickets = (int32_t*) dev(nt * 4, ok);
        ln.ws.partial_floats = np;
        ln.ws.tickets_n = nt;
        if (ok) cudaMemset(ln.ws.tickets, 0, nt * 4);
    }
    if (!ok) { err = "dflash2: out of device memory for its workspace"; return false; }
    for (int k = 0; k < 2; ++k) {
        const uint64_t bytes = lane_bytes(local_c, N, zs[k]) + (lane_[k].ws.partial_floats + lane_[k].ws.tickets_n) * 4;
        basalt::log::info("basalt dflash2", "lane %d: %d tap rows, %.1f MiB on the device", k, lane_[k].rows,
                          (double) bytes / 1048576.0);
    }
    // the block's input rows: the anchor (set per draft), then the mask token
    std::vector<int32_t> tk((size_t) RB, c_.mask_id);
    cudaMemcpy(tok_, tk.data(), (size_t) RB * 4, cudaMemcpyHostToDevice);
    if (cudaGetLastError() != cudaSuccess) { err = "dflash2: load failed on the device"; return false; }
    kernels::gqa_warmup();   // opt HD=256 NTL=2 into extended dynamic SMEM before draft graph capture
    df_batch_graph_on_ = basalt::core::exp_flag("df_batch_graph", 1) != 0;

    if (tp_on_) {
        const OnDevice on1(tp_.dev);
        for (int k = 0; k < 2; ++k) {
            Lane& ln = tp_.lane[k];
            const LaneSize& z = zs[k];
            ln.rows = (int) z.rows;
            ln.kv_rows = (int) z.kv;
            ln.taps = (float*) tp_dev((size_t) z.rows * NT * N * 4, ok);
            if (ok && cudaMemset(ln.taps, 0, (size_t) z.rows * NT * N * 4) != cudaSuccess) ok = false;
            ln.act = tp_dev((size_t) z.act * 2, ok);
            ln.ctx = (float*) tp_dev((size_t) z.rows * N * 4, ok);
            ln.kb = (float*) tp_dev((size_t) z.kv * KV * 4, ok);
            ln.vb = (float*) tp_dev((size_t) z.kv * KV * 4, ok);
            ln.pos3 = (int32_t*) tp_dev((size_t) z.rows * 3 * 4, ok);
            if (ok && cudaHostAlloc((void**) &ln.h_pos, (size_t) kStages * z.rows * 3 * 4, pin_flags) != cudaSuccess) ok = false;
            ln.ws.partial = (float*) tp_dev(need_p[k] * 4, ok);
            ln.ws.tickets = (int32_t*) tp_dev(need_t[k] * 4, ok);
            ln.ws.partial_floats = need_p[k];
            ln.ws.tickets_n = need_t[k];
            if (ok) cudaMemset(ln.ws.tickets, 0, need_t[k] * 4);
        }
        tp_.act = tp_.lane[0].act;
        tp_.kb = tp_.lane[0].kb;
        tp_.vb = tp_.lane[0].vb;
        tp_.xn = (float*) tp_dev((size_t) RB * N * 4, ok);
        tp_.x = (float*) tp_dev((size_t) RB * N * 4, ok);
        tp_.dyn = (float*) tp_dev((size_t) RB * 4 * groups * 4, ok);
        tp_.q = (float*) tp_dev((size_t) RB * AQ * 4, ok);
        tp_.qo = (float*) tp_dev((size_t) RB * AQ * 4, ok);
        tp_.tmp = (float*) tp_dev((size_t) RB * N * 4, ok);
        tp_.g = (float*) tp_dev((size_t) RB * ff_local_ * 4, ok);
        tp_.u = (float*) tp_dev((size_t) RB * ff_local_ * 4, ok);
        tp_.att_scr = (float*) tp_dev(kernels::gqa_decode_scratch_floats(att_cells_ + B, RB, n_head_local_, c_.head_dim) * 4, ok);
        tp_.mask_x = (float*) tp_dev((size_t) (B - 1) * N * 4, ok);
        tp_.tok = (int32_t*) tp_dev((size_t) (4 * RB + 64) * 4, ok);
        if (ok && cudaStreamCreateWithFlags(&tp_.own, cudaStreamNonBlocking) != cudaSuccess) ok = false;
        if (ok && cudaStreamCreateWithFlags(&tp_.early, cudaStreamNonBlocking) != cudaSuccess) ok = false;
        if (ok && cudaStreamCreateWithFlags(&tp_.draft_s, cudaStreamNonBlocking) != cudaSuccess) ok = false;
        if (ok && cudaEventCreateWithFlags(&tp_.early_done, cudaEventDisableTiming) != cudaSuccess) ok = false;
        if (ok && cudaEventCreateWithFlags(&tp_.draft_done, cudaEventDisableTiming) != cudaSuccess) ok = false;
        if (!ok) { err = "dflash2 TP=2: out of device memory on rank 1"; return false; }
        cudaMemcpy(tp_.tok, tk.data(), (size_t) RB * 4, cudaMemcpyHostToDevice);
        if (cudaGetLastError() != cudaSuccess) { err = "dflash2 TP=2: rank 1 setup failed"; return false; }
        kernels::gqa_warmup();
        basalt::log::info("basalt dflash2", "TP=2 enabled across CUDA%d + CUDA%d (%d layers, %dQ/%dKV heads/GPU, ff=%d/GPU, win=%d, weights=%s)",
                          device_, tp_.dev, c_.layers, n_head_local_, n_kv_local_, ff_local_, c_.window,
                          L_[0].q.fmt == wg::Format::Nvfp4 ? (fc_.fmt == wg::Format::Nvfp4 ? "nvfp4+fc" : "nvfp4") : "q8");
    }
    loaded_ = true;
    return true;
}

// the native head's logits for `rows` quantized rows: a Q8_0 head held as bit planes is read by its own kernel
void Dflash2Drafter::head_logits(const void* x_q8_1, int rows, cudaStream_t s) {
    if (head_->planes())
        kernels::q80p_mmvq(head_->weights(), x_q8_1, logits_, (int) n_embd_, (int) n_vocab_, rows, s);
    else
        kernels::native_mmvq(head_->type(), head_->weights(), x_q8_1, logits_, (int) n_embd_, (int) n_vocab_, rows, s);
}

uint64_t Dflash2Drafter::bind_bytes(const NativeHead& head, int64_t n_vocab) const {
    if (head.i8p() != nullptr && n_embd_ == kernels::head_topk::kHidden && c_.top_k <= kernels::head_topk::kTop)
        return Dflash2VocabMap::plan_bytes(vocab_, n_vocab, c_.top_k, rows_max_);
    return (uint64_t) c_.block * (uint64_t) n_vocab * 4 + kernels::row_logprobs_scratch_floats(c_.block, (int) n_vocab) * 4;
}

bool Dflash2Drafter::bind(const NativeHead* head, int64_t n_vocab, std::string& err) {
    const OnDevice on(device_);
    if (head == nullptr || !head->loaded() || (head->i8p() == nullptr && !kernels::native_mmvq_supported(head->type()))) {
        err = "dflash2: the target's head is not in a form the drafter reads";
        return false;
    }
    if (native_embed() == nullptr) { err = "dflash2: the target's embedding is not the native table"; return false; }
    if ((device_ != 0 || tp_on_) && !native_embed()->portable()) {
        err = "dflash2: the target's embedding is not in portable pinned memory for a non-primary GPU";
        return false;
    }
    if (sel_rows_ != n_vocab) { err = "dflash2: the selector's vocabulary is not the target's"; return false; }
    head_ = head;
    destroy_batch_graphs();
    clear_draft_graphs();
    draft_graphs_.assign(rings_.size(), nullptr);
    if (tp_on_) tp_.draft_graphs.assign(rings_.size(), nullptr);
    vocab_map_.reset();
    reset_tp_vocab_map();
    tp_.n_base1 = 0;
    mask_x_set_ = false;   // the mask rows again from the embedding bound now
    n_vocab_ = n_vocab;
    bool ok = true;
    const int B = c_.block;
    if (head->i8p() != nullptr && n_embd_ == kernels::head_topk::kHidden && c_.top_k <= kernels::head_topk::kTop) {
        // the int8 rows' 16 best per column, no logits: over the draft vocabulary's rows and the context rows when the pack
        // lists one, else over every row.  Under TP=2 with dflash2_tp_head=1, split the listed vocabulary 50/50 across ranks.
        i8_planes_ = static_cast<const uint8_t*>(head->i8p());
        i8_scales_ = reinterpret_cast<const float*>(i8_planes_ + (((size_t) n_vocab * (size_t) n_embd_ + 15) & ~(size_t) 15));
        static const bool tp_head_flag = basalt::core::exp_flag("dflash2_tp_head", 1.0) != 0.0;
        const bool want_tp_head = tp_on_ && tp_head_flag && tp_.norm != nullptr &&
                                  dflash2_head_mode(vocab_.empty() ? 0 : vocab_.size()) == Dflash2Head::Listed;
        bool split_done = false;
        int64_t scored = n_vocab;
        if (want_tp_head) {
            std::vector<int32_t> base;
            if (!dflash2_read_list(vocab_, n_vocab, c_.top_k, base, err)) return false;
            const int64_t n_base = (int64_t) base.size();
            if (n_base >= 256) {
                const int64_t nb0 = (n_base / 2) & ~127LL;
                const int64_t nb1 = n_base - nb0;
                const int64_t nb1_pad = ((nb1 + 127) / 128) * 128;
                const int64_t nr0 = (nb0 + Dflash2CtxRows::kRows + 127) / 128 * 128;
                tp_n_base0_ = nb0;
                tp_n_rows_ = nr0;
                tp_map_ = (int32_t*) dev((size_t) nr0 * 4, ok);
                if (ok && cudaHostAlloc((void**) &tp_h_stage_, (size_t) Dflash2CtxRows::kRows * 4, cudaHostAllocDefault) != cudaSuccess) {
                    tp_h_stage_ = nullptr;
                    ok = false;
                }
                if (ok && cudaEventCreateWithFlags(&tp_stage_done_, cudaEventDisableTiming) != cudaSuccess) {
                    tp_stage_done_ = nullptr;
                    ok = false;
                }
                if (!ok) { (void) cudaGetLastError(); err = "dflash2: out of device memory for the draft vocabulary"; return false; }
                tp_ctx_.reset(n_vocab, base.data(), n_base);
                if (cudaMemcpy(tp_map_, base.data(), (size_t) nb0 * 4, cudaMemcpyHostToDevice) != cudaSuccess ||
                    cudaMemset(tp_map_ + nb0, 0xff, (size_t) (nr0 - nb0) * 4) != cudaSuccess) {   // -1: unused
                    err = "dflash2: the draft vocabulary's map did not reach the device";
                    return false;
                }
                tp_r1_lp_ = (float*) dev((size_t) rows_max_ * kernels::kLogprobStride * 4, ok);
                std::vector<int32_t> h_local((size_t) nb1_pad, -1);
                for (int64_t i = 0; i < nb1; ++i) h_local[(size_t) i] = (int32_t) i;
                bool ok1 = ok;
                {
                    const OnDevice on1(tp_.dev);
                    tp_.head_planes = (uint8_t*) tp_dev((size_t) nb1 * (size_t) n_embd_, ok1);
                    tp_.head_scales = (float*) tp_dev((size_t) nb1 * sizeof(float), ok1);
                    tp_.head_ids = (int32_t*) tp_dev((size_t) nb1 * sizeof(int32_t), ok1);
                    tp_.head_local_ids = (int32_t*) tp_dev((size_t) nb1_pad * sizeof(int32_t), ok1);
                    tp_.topk_scr = tp_dev(kernels::head_topk::scratch_bytes(nb1_pad, rows_max_), ok1);
                    tp_.lp = (float*) tp_dev((size_t) rows_max_ * kernels::kLogprobStride * 4, ok1);
                    if (ok1 &&
                        (cudaMemcpy(tp_.head_ids, base.data() + nb0, (size_t) nb1 * sizeof(int32_t),
                                    cudaMemcpyHostToDevice) != cudaSuccess ||
                         cudaMemcpy(tp_.head_local_ids, h_local.data(), (size_t) nb1_pad * sizeof(int32_t),
                                    cudaMemcpyHostToDevice) != cudaSuccess)) {
                        ok1 = false;
                    }
                }
                if (ok1) {
                    const OnDevice on0(device_);
                    int32_t* d_ids0 = nullptr;
                    if (cudaMalloc(&d_ids0, (size_t) nb1 * sizeof(int32_t)) == cudaSuccess &&
                        cudaMemcpy(d_ids0, base.data() + nb0, (size_t) nb1 * sizeof(int32_t), cudaMemcpyHostToDevice) == cudaSuccess) {
                        kernels::tp_gather_i8_rows(i8_planes_, i8_scales_, d_ids0, (int) nb1, (int) n_embd_,
                                                   tp_.head_planes, tp_.head_scales, nullptr);
                        if (cudaDeviceSynchronize() == cudaSuccess) tp_.n_base1 = nb1_pad;
                    }
                    if (d_ids0) cudaFree(d_ids0);
                }
                if (tp_.n_base1 == 0) {
                    err = "dflash2 TP=2: failed to set up rank 1 draft head_topk slice";
                    return false;
                }
                // Warm-load head_topk's CUDA module on Rank 1 before any TP=2 all-reduce is in flight
                // (avoids lazy module load stalling the host thread while Rank 1 spins in Draft #1).
                {
                    const OnDevice on1(tp_.dev);
                    const int D1 = c_.block - 1;
                    cudaMemsetAsync(tp_.act, 0, (size_t) D1 * (size_t) n_embd_ * 2, tp_.draft_s);
                    kernels::head_topk::run(static_cast<const uint16_t*>(tp_.act), D1, D1, D1, tp_.head_planes, tp_.head_scales,
                                            tp_.head_local_ids, tp_.n_base1, tp_.lp, kernels::kLogprobStride, tp_.topk_scr, tp_.draft_s);
                    cudaStreamSynchronize(tp_.draft_s);
                }
                basalt::log::info("basalt dflash2",
                                  "TP=2 draft head_topk split: rank 0 %lld+%lld rows, rank 1 %lld rows (%.1f MiB on CUDA%d)",
                                  (long long) nb0, (long long) Dflash2CtxRows::kRows, (long long) nb1,
                                  (double) ((size_t) nb1 * (size_t) n_embd_) / 1048576.0, tp_.dev);
                scored = nr0;
                split_done = true;
            }
        }
        if (!split_done) {
            if (!vocab_map_.init(vocab_, n_vocab, c_.top_k, "dflash2", err)) return false;
            scored = vocab_map_.on() ? vocab_map_.rows() : n_vocab;
        }
        topk_scr_ = dev(kernels::head_topk::scratch_bytes(scored, rows_max_), ok);
        if (!ok) { err = "dflash2: out of device memory for the head's top-k scratch"; return false; }
        return true;
    }
    if (head->weights() == nullptr) { err = "dflash2: the int8 head's top-k takes a 2048-wide model and top_k 16 or less"; return false; }
    logits_ = (float*) dev((size_t) B * n_vocab * 4, ok);
    lp_scr_ = (float*) dev(kernels::row_logprobs_scratch_floats(B, (int) n_vocab) * 4, ok);
    if (!ok) { err = "dflash2: out of device memory for the head's rows"; return false; }
    return true;
}

void Dflash2Drafter::note_prompt(const int32_t* ids, int64_t n) {
    if (tp_.n_base1 > 0 && tp_map_ != nullptr) {
        if (ids == nullptr) return;
        const std::lock_guard<std::mutex> lock(tp_ctx_mu_);
        tp_ctx_.note_prompt(ids, n);
        return;
    }
    vocab_map_.note_prompt(ids, n);
}

bool Dflash2Drafter::send_vocab(const int32_t* anchors, int n, cudaStream_t s, std::string& err) {
    if (tp_.n_base1 > 0 && tp_map_ != nullptr) {
        if (tp_stage_pending_) {
            if (cudaEventSynchronize(tp_stage_done_) != cudaSuccess) {
                err = "dflash2: the context rows' upload failed";
                return false;
            }
            tp_stage_pending_ = false;
            const std::lock_guard<std::mutex> lock(tp_ctx_mu_);
            tp_ctx_.released();
        }
        Dflash2CtxRows::Upload u;
        {
            const std::lock_guard<std::mutex> lock(tp_ctx_mu_);
            for (int i = 0; i < n; ++i) tp_ctx_.note(anchors[i]);
            u = tp_ctx_.stage(tp_h_stage_);
            if (u.spans == 0 && tp_ctx_.busy()) { err = "dflash2: the context rows' staging is lost"; return false; }
        }
        if (u.spans == 0) return true;
        bool ok = true;
        for (int k = 0; k < u.spans; ++k)
            ok = ok && cudaMemcpyAsync(tp_map_ + tp_n_base0_ + u.first[k], tp_h_stage_ + u.first[k], (size_t) u.n[k] * 4,
                                       cudaMemcpyHostToDevice, s) == cudaSuccess;
        if (!ok || cudaEventRecord(tp_stage_done_, s) != cudaSuccess) {
            (void) cudaGetLastError();
            if (cudaStreamSynchronize(s) == cudaSuccess) {
                const std::lock_guard<std::mutex> lock(tp_ctx_mu_);
                tp_ctx_.released();
            }
            err = "dflash2: the context rows' upload failed";
            return false;
        }
        tp_stage_pending_ = true;
        const std::lock_guard<std::mutex> lock(tp_ctx_mu_);
        tp_ctx_.sent(u);
        return true;
    }
    if (vocab_map_.on()) return vocab_map_.send(anchors, n, s, "dflash2", err);
    return true;
}

void Dflash2Drafter::gemm(const Mat* const* w, const int64_t* rows, float* const* y, int n, int64_t K, const void* act,
                          int T, const kernels::wgemm::Workspace& ws, cudaStream_t s, kernels::q8mma::Table table) const {
    if (w[0]->fmt == wg::Format::Q8 && kernels::q8mma::takes(table, K, T)) {
        for (int i0 = 0; i0 < n; i0 += kernels::q8mma::kMaxSegs) {   // each matrix's rows are its own in any group
            const int m = std::min(kernels::q8mma::kMaxSegs, n - i0);
            kernels::q8mma::Seg sg[kernels::q8mma::kMaxSegs];
            for (int i = 0; i < m; ++i)
                sg[i] = {w[i0 + i]->w, w[i0 + i]->w + rows[i0 + i] * K, (int) rows[i0 + i], y[i0 + i], rows[i0 + i]};
            kernels::q8mma::run(table, sg, m, K, static_cast<const uint16_t*>(act), T, s);
        }
        return;
    }
    for (int i0 = 0; i0 < n; i0 += wg::kMaxMatrices) {   // each matrix's rows are its own in any group
        wg::Call cl;
        cl.fmt = w[0]->fmt;
        cl.K = K;
        cl.n = std::min(wg::kMaxMatrices, n - i0);
        for (int i = 0; i < cl.n; ++i) cl.m[i] = {w[i0 + i]->w, rows[i0 + i], w[i0 + i]->scale, y[i0 + i], rows[i0 + i]};
        wg::gemm(cl, act, T, ws, s);
    }
}

// layers l0 .. l1 - 1's K and V rows of the committed context (ln.act, T rows) in one launch: layer l's at kb / vb +
// (l - l0) * T * KV.  kv_layers(ln, T): the layers whose rows fit the lane's buffers together, at most kTapRows rows.
int Dflash2Drafter::kv_layers(const Lane& ln, int T) const {
    const int t = std::max(T, 1);
    return std::max(1, std::min({c_.layers, kTapRows / t, ln.kv_rows / t}));
}
void Dflash2Drafter::kv_project(Lane& ln, const std::vector<Layer>& layers, int T, int l0, int l1, cudaStream_t s) const {
    const int64_t KV = (int64_t) n_kv_local_ * c_.head_dim;
    const size_t m = 2 * (size_t) (l1 - l0);
    std::vector<const Mat*> w(m);
    std::vector<int64_t> r(m, KV);
    std::vector<float*> y(m);
    for (int l = l0; l < l1; ++l) {
        const size_t i = 2 * (size_t) (l - l0);
        w[i] = &layers[(size_t) l].k;
        w[i + 1] = &layers[(size_t) l].v;
        y[i] = ln.kb + (size_t) (l - l0) * T * KV;
        y[i + 1] = ln.vb + (size_t) (l - l0) * T * KV;
    }
    gemm(w.data(), r.data(), y.data(), (int) m, n_embd_, ln.act, T, ln.ws, s);
}

uint64_t Dflash2Drafter::ring_set_bytes() const {
    return (uint64_t) c_.layers * 2 * (uint64_t) cap_ * (uint64_t) n_kv_local_ * (uint64_t) c_.head_dim * 2;
}

void Dflash2Drafter::forget_before(int sess, int64_t pos) {
    std::lock_guard<std::mutex> guard(from_mu_);
    if (sess >= 0 && (size_t) sess < from_.size()) from_[(size_t) sess] = std::max<int64_t>(pos, 0);
}

void Dflash2Drafter::skip_prompt_gap(int sess, int64_t tail) {
    std::lock_guard<std::mutex> guard(from_mu_);
    if (sess >= 0 && (size_t) sess < from_.size() && from_[(size_t) sess] > 0)
        from_[(size_t) sess] = std::max(from_[(size_t) sess], tail);
}

bool Dflash2Drafter::rings_for(int sess, std::string& err) {
    const OnDevice on(device_);
    if (sess < 0 || (size_t) sess >= rings_.size()) {
        err = "dflash2: rings for a session the drafter does not hold";
        return false;
    }
    if (has_rings(sess)) return true;
    // one allocation a set: a ring's bytes alone would each round up to the driver's page
    const uint64_t one = (uint64_t) cap_ * (uint64_t) n_kv_local_ * (uint64_t) c_.head_dim * 2, bytes = ring_set_bytes();
    auto alloc_one = [&](int dev_id, std::vector<void*>& list, std::vector<Ring>& rs) -> bool {
        const OnDevice on_d(dev_id);
        void* p = nullptr;
        if (cudaMalloc(&p, bytes) != cudaSuccess) {
            err = std::string("dflash2: a session's rings: ") + cudaGetErrorString(cudaGetLastError());
            return false;
        }
        if (cudaMemset(p, 0, bytes) != cudaSuccess || cudaStreamSynchronize(nullptr) != cudaSuccess) {
            err = std::string("dflash2: zeroing a session's rings: ") + cudaGetErrorString(cudaGetLastError());
            cudaFree(p);
            return false;
        }
        list.push_back(p);
        uint8_t* base = (uint8_t*) p;
        for (size_t l = 0; l < rs.size(); ++l) {
            rs[l].k = (uint16_t*) (base + (2 * l) * one);
            rs[l].v = (uint16_t*) (base + (2 * l + 1) * one);
        }
        return true;
    };
    if (!alloc_one(device_, allocs_, rings_[(size_t) sess])) return false;
    if (tp_on_ && !alloc_one(tp_.dev, tp_.allocs, tp_.rings[(size_t) sess])) {
        const OnDevice on0(device_);
        cudaFree(allocs_.back());
        allocs_.pop_back();
        rings_[(size_t) sess].assign((size_t) c_.layers, Ring{});
        return false;
    }
    if (sess > 0)
        basalt::log::info("basalt dflash2", "session %d's ring set: %.1f MiB on the device", sess, (double) bytes / 1048576.0);
    return true;
}

void Dflash2Drafter::commit_rank(int rank, int lane, int sess, int row0, int n, int64_t pos, cudaStream_t s, int relay_slot) {
    Lane& ln = rank == 1 ? tp_.lane[lane] : lane_[lane];
    const Mat& fc = rank == 1 ? tp_.fc : fc_;
    const float* hnorm = rank == 1 ? tp_.hidden_norm : hidden_norm_;
    const std::vector<Layer>& layers = rank == 1 ? tp_.L : L_;
    const std::vector<Ring>& rgs = (rank == 1 ? tp_.rings : rings_)[(size_t) sess];
    const int64_t N = n_embd_, KV = (int64_t) n_kv_local_ * c_.head_dim, K = tap_ld();
    // the staging is a ring: lane 0's stream is synced each round (take), lane 1's commits return once run, and the rows
    // committed between two syncs are far fewer than the ring holds
    if (ln.at + n > (int64_t) kStages * ln.rows) ln.at = 0;
    int32_t* hp = ln.h_pos + (size_t) ln.at * 3;
    ln.at += n;
    for (int t = 0; t < n; ++t) hp[t * 3] = hp[t * 3 + 1] = hp[t * 3 + 2] = (int32_t) (pos + t);
    cudaMemcpyAsync(ln.pos3, hp, (size_t) n * 3 * 4, cudaMemcpyHostToDevice, s);
    if (rank == 0) copy_remote_taps(lane, row0, n, relay_slot, s);
    std::optional<kernels::PdlScope> pdl(std::in_place, true, true);
    wg::pack(ln.taps + (size_t) row0 * K, K, K, n, ln.act, s);
    {
        const Mat* w[1] = {&fc};
        const int64_t r[1] = {N};
        float* y[1] = {ln.ctx};
        gemm(w, r, y, 1, K, ln.act, n, ln.ws, s, kernels::q8mma::Table::Fc);
    }
    wg::norm_pack(ln.ctx, hnorm, c_.eps, N, n, ln.act, nullptr, s);
    kernels::RopeSpec rope;
    rope.rot = c_.head_dim;
    rope.theta = c_.theta;
    const int per = kv_layers(ln, n);
    for (int l0 = 0; l0 < c_.layers; l0 += per) {
        const int l1 = std::min(c_.layers, l0 + per);
        kv_project(ln, layers, n, l0, l1, s);
        for (int l = l0; l < l1; ++l) {
            const Layer& D = layers[(size_t) l];
            const Ring& rg = rgs[(size_t) l];
            kernels::attn_qk_prepare(nullptr, ln.kb + (size_t) (l - l0) * n * KV, ln.vb + (size_t) (l - l0) * n * KV, nullptr,
                                     D.k_norm, c_.eps, rope, ln.pos3, n, 0, n_kv_local_, nullptr, rg.k, rg.v, pos, s, c_.head_dim,
                                     false, cap_);
        }
    }
    pdl.reset();
}

bool Dflash2Drafter::commit(int lane, int sess, int row0, int n, int64_t pos, cudaStream_t s, std::string& err,
                            int relay_slot) {
    if (n <= 0) return true;
    if (lane < 0 || lane > 1 || sess < 0 || (size_t) sess >= rings_.size() || row0 < 0 || row0 + n > lane_[lane].rows) {
        err = "dflash2: a commit outside the drafter's rows";
        return false;
    }
    if (!has_rings(sess)) { err = "dflash2: a commit for a session without its rings"; return false; }
    { std::lock_guard<std::mutex> guard(from_mu_); from_[(size_t) sess] = std::min(from_[(size_t) sess], pos); }
    // Launch Rank 1 first so both GPUs run concurrently
    if (tp_on_) {
        const OnDevice on1(tp_.dev);
        cudaStream_t s1 = lane == 1 ? tp_.own : tp_.draft_s;
        commit_rank(1, lane, sess, row0, n, pos, s1, 0);
        if (cudaGetLastError() != cudaSuccess) { err = "dflash2 TP=2: rank 1 commit failed"; return false; }
    }
    {
        const OnDevice on0(device_);
        cudaStream_t s0 = lane == 1 ? own_ : s;
        commit_rank(0, lane, sess, row0, n, pos, s0, relay_slot);
        if (lane == 1 && cudaStreamSynchronize(s0) != cudaSuccess) { err = "dflash2: a prompt commit failed"; return false; }
        if (cudaGetLastError() != cudaSuccess) { err = "dflash2: commit failed on the device"; return false; }
    }
    if (tp_on_ && lane == 1) {
        const OnDevice on1(tp_.dev);
        if (cudaStreamSynchronize(tp_.own) != cudaSuccess) { err = "dflash2 TP=2: rank 1 prompt commit failed"; return false; }
    }
    return true;
}

bool Dflash2Drafter::commit_after(cudaEvent_t after, int sess, int n, int64_t pos, cudaStream_t s, std::string& err,
                                  int ver_slot, cudaEvent_t tp_after) {
    if (n <= 0) return true;
    if (sess < 0 || (size_t) sess >= rings_.size() || n > lane_[0].rows || !has_rings(sess)) {
        err = "dflash2: early commit outside the drafter's rows";
        return false;
    }
    if (tp_on_ && tp_after == nullptr) {
        err = "dflash2 TP=2: missing rank 1 taps event for early commit";
        return false;
    }
    { std::lock_guard<std::mutex> guard(from_mu_); from_[(size_t) sess] = std::min(from_[(size_t) sess], pos); }
    if (tp_on_) {
        const OnDevice on1(tp_.dev);
        if (cudaStreamWaitEvent(tp_.early, tp_after, 0) != cudaSuccess) {
            err = "dflash2 TP=2: rank 1 early commit could not wait";
            return false;
        }
        commit_rank(1, 0, sess, 0, n, pos, tp_.early, 0);
        if (cudaEventRecord(tp_.early_done, tp_.early) != cudaSuccess ||
            cudaStreamWaitEvent(tp_.draft_s, tp_.early_done, 0) != cudaSuccess) {
            err = "dflash2 TP=2: rank 1 early commit could not be joined";
            return false;
        }
    }
    {
        const OnDevice on0(device_);
        if (cudaStreamWaitEvent(early_, after, 0) != cudaSuccess) { err = "dflash2: an early commit could not wait"; return false; }
        commit_rank(0, 0, sess, 0, n, pos, early_, ver_slot);
        if (cudaEventRecord(early_done_, early_) != cudaSuccess || cudaStreamWaitEvent(s, early_done_, 0) != cudaSuccess) {
            err = "dflash2: an early commit could not be joined";
            return false;
        }
        if (cudaGetLastError() != cudaSuccess) { err = "dflash2: early commit failed on the device"; return false; }
    }
    return true;
}

bool Dflash2Drafter::commit_window(const int* sess, const int* row0, const int* n, const int64_t* pos, int count,
                                   cudaStream_t s, std::string& err, int ver_slot) {
    int T = 0;
    for (int i = 0; i < count; ++i) {
        if (sess[i] < 0 || (size_t) sess[i] >= rings_.size() || row0[i] < 0 || n[i] < 0 || row0[i] + n[i] > lane_[0].rows) {
            err = "dflash2: a commit outside the drafter's rows";
            return false;
        }
        if (!has_rings(sess[i])) { err = "dflash2: a commit for a session without its rings"; return false; }
        T = std::max(T, row0[i] + n[i]);
    }
    if (T == 0) return true;
    {
        std::lock_guard<std::mutex> guard(from_mu_);
        for (int i = 0; i < count; ++i)
            if (n[i] > 0) from_[(size_t) sess[i]] = std::min(from_[(size_t) sess[i]], pos[i]);
    }
    auto run_rank = [&](int rank, cudaStream_t sr) -> bool {
        const OnDevice on(rank == 1 ? tp_.dev : device_);
        Lane& ln = rank == 1 ? tp_.lane[0] : lane_[0];
        const Mat& fc = rank == 1 ? tp_.fc : fc_;
        const float* hnorm = rank == 1 ? tp_.hidden_norm : hidden_norm_;
        const std::vector<Layer>& layers = rank == 1 ? tp_.L : L_;
        const auto& all_rings = rank == 1 ? tp_.rings : rings_;
        const int64_t N = n_embd_, KV = (int64_t) n_kv_local_ * c_.head_dim, K = tap_ld();
        if (ln.at + T > (int64_t) kStages * ln.rows) ln.at = 0;
        int32_t* hp = ln.h_pos + (size_t) ln.at * 3;
        ln.at += T;
        for (int t = 0; t < T; ++t) hp[t * 3] = hp[t * 3 + 1] = hp[t * 3 + 2] = 0;   // rows no slot keeps: projected, not stored
        for (int i = 0; i < count; ++i)
            for (int t = 0; t < n[i]; ++t) {
                int32_t* h = hp + (size_t) (row0[i] + t) * 3;
                h[0] = h[1] = h[2] = (int32_t) (pos[i] + t);
            }
        cudaMemcpyAsync(ln.pos3, hp, (size_t) T * 3 * 4, cudaMemcpyHostToDevice, sr);
        if (rank == 0) copy_remote_taps(0, 0, T, ver_slot, sr);
        const kernels::PdlScope pdl(true, true);
        wg::pack(ln.taps, K, K, T, ln.act, sr);
        {
            const Mat* w[1] = {&fc};
            const int64_t r[1] = {N};
            float* y[1] = {ln.ctx};
            gemm(w, r, y, 1, K, ln.act, T, ln.ws, sr, kernels::q8mma::Table::Fc);
        }
        wg::norm_pack(ln.ctx, hnorm, c_.eps, N, T, ln.act, nullptr, sr);
        kernels::RopeSpec rope;
        rope.rot = c_.head_dim;
        rope.theta = c_.theta;
        const int per = kv_layers(ln, T);
        for (int l = 0; l < c_.layers; ++l) {
            const Layer& D = layers[(size_t) l];
            const int l0 = l - l % per;
            if (l == l0) kv_project(ln, layers, T, l0, std::min(c_.layers, l0 + per), sr);
            const float* kb = ln.kb + (size_t) (l - l0) * T * KV;
            const float* vb = ln.vb + (size_t) (l - l0) * T * KV;
            for (int i = 0; i < count; ++i) {
                if (n[i] <= 0) continue;
                const Ring& rg = all_rings[(size_t) sess[i]][(size_t) l];
                kernels::attn_qk_prepare(nullptr, kb + (size_t) row0[i] * KV, vb + (size_t) row0[i] * KV, nullptr, D.k_norm,
                                         c_.eps, rope, ln.pos3 + (size_t) row0[i] * 3, n[i], 0, n_kv_local_, nullptr, rg.k, rg.v,
                                         pos[i], sr, c_.head_dim, false, cap_);
            }
        }
        return cudaGetLastError() == cudaSuccess;
    };
    if (tp_on_ && !run_rank(1, tp_.draft_s)) { err = "dflash2 TP=2: rank 1 commit_window failed"; return false; }
    if (!run_rank(0, s)) { err = "dflash2: commit failed on the device"; return false; }
    return true;
}

// Static-shaped solo draft body up through head_topk + sel_h (+ TP head merge): captured per session when use_pos_dev is true.
// candidate_path + D2H copies run after this on Rank 0 so Leviathan CandidateDraw (temperature/seed/pos0) stays dynamic.
void Dflash2Drafter::record_draft_body_rank(int rank, int sess, int64_t pos, int64_t min_pos, bool use_pos_dev, bool use_pdl,
                                            cudaStream_t s) {
    const int B = c_.block, D1 = B - 1;
    const int64_t N = n_embd_, AQ = (int64_t) n_head_local_ * c_.head_dim, KV = (int64_t) n_kv_local_ * c_.head_dim;
    const int groups = (int) (N / c_.conv_group);
    const std::vector<Layer>& layers = rank == 1 ? tp_.L : L_;
    const std::vector<Ring>& rgs = (rank == 1 ? tp_.rings : rings_)[(size_t) sess];
    Lane& ln0 = rank == 1 ? tp_.lane[0] : lane_[0];
    void* act = rank == 1 ? tp_.act : act_;
    float* xn = rank == 1 ? tp_.xn : xn_;
    float* kb = rank == 1 ? tp_.kb : kb_;
    float* vb = rank == 1 ? tp_.vb : vb_;
    float* x = rank == 1 ? tp_.x : x_;
    float* dyn = rank == 1 ? tp_.dyn : dyn_;
    float* q = rank == 1 ? tp_.q : q_;
    float* qo = rank == 1 ? tp_.qo : qo_;
    float* tmp = rank == 1 ? tp_.tmp : tmp_;
    float* g = rank == 1 ? tp_.g : g_;
    float* u = rank == 1 ? tp_.u : u_;
    float* att_scr = rank == 1 ? tp_.att_scr : att_scr_;
    float* mask_x = rank == 1 ? tp_.mask_x : mask_x_;
    int32_t* tok = rank == 1 ? tp_.tok : tok_;

    // the anchor, then 3 positions a row, in one copy
    cudaMemcpyAsync(tok, h_meta_, (size_t) (1 + 3 * B) * 4, cudaMemcpyHostToDevice, s);
    const int32_t* pos3 = tok + 1;
    cudaMemcpyAsync(x + N, mask_x, (size_t) D1 * N * 4, cudaMemcpyDeviceToDevice, s);
    native_embed()->gather_dev(tok, 1, x, s);
    kernels::WindowSegs segs;
    segs.n = 1;
    segs.row0[1] = B;
    kernels::RopeSpec rope;
    rope.rot = c_.head_dim;
    rope.theta = c_.theta;
    std::optional<kernels::PdlScope> pdl;
    if (use_pdl) pdl.emplace(true, true);
    for (int l = 0; l < c_.layers; ++l) {
        const Layer& D = layers[(size_t) l];
        const Ring& rg = rgs[(size_t) l];
        wg::norm_pack(x, D.attn_norm, c_.eps, N, B, act, xn, s);
        {
            const Mat* w[1] = {&D.conv_a};
            const int64_t r[1] = {4LL * groups};
            float* y[1] = {dyn};
            gemm(w, r, y, 1, N, act, B, ln0.ws, s);
        }
        kernels::dyn_conv2_bf16(xn, dyn, 4LL * groups, D.base_a, act, B, N, c_.conv_group, s, &segs);
        {
            const Mat* w[3] = {&D.q, &D.k, &D.v};
            const int64_t r[3] = {AQ, KV, KV};
            float* y[3] = {q, kb, vb};
            gemm(w, r, y, 3, N, act, B, ln0.ws, s);
        }
        kernels::attn_qk_prepare(q, kb, vb, D.q_norm, D.k_norm, c_.eps, rope, pos3, B, n_head_local_, n_kv_local_, qo, rg.k, rg.v,
                                 use_pos_dev ? 0 : pos, s, c_.head_dim, false, cap_, use_pos_dev ? pos3 : nullptr);
        kernels::GqaWindowSeg gs;
        gs.k_cache = rg.k;
        gs.v_cache = rg.v;
        gs.pos0 = use_pos_dev ? 0 : pos;
        gs.T = B;
        gs.hi = use_pos_dev ? B : pos + B;
        gs.pos_dev = use_pos_dev ? pos3 : nullptr;
        gs.window = c_.window;
        gs.cap = cap_;
        gs.causal = c_.causal;
        gs.min_pos = use_pos_dev ? 0 : min_pos;
        // one segment: every split of the context the plain layout gives (a batch draft's many segments take the wide one)
        kernels::gqa_window_attn_segs(qo, n_head_local_, n_kv_local_, c_.head_dim, &gs, 1, att_scr, att_cells_, nullptr, s, false,
                                      static_cast<uint16_t*>(act));
        {
            const Mat* w[1] = {&D.o};
            const int64_t r[1] = {N};
            float* y[1] = {tmp};
            gemm(w, r, y, 1, AQ, act, B, ln0.ws, s, kernels::q8mma::Table::Projection);
        }
        if (tp_on_) kernels::tp_allreduce_f32(tmp, tmp, B * (int) N, tp_sync_[rank], s);
        kernels::dyn_conv2_add(tmp, dyn + 2 * groups, 4LL * groups, D.base_a + 2 * N, x, B, N, c_.conv_group, s, &segs);
        wg::norm_pack(x, D.post_norm, c_.eps, N, B, act, xn, s);
        {
            const Mat* w[1] = {&D.conv_f};
            const int64_t r[1] = {4LL * groups};
            float* y[1] = {dyn};
            gemm(w, r, y, 1, N, act, B, ln0.ws, s);
        }
        kernels::dyn_conv2_bf16(xn, dyn, 4LL * groups, D.base_f, act, B, N, c_.conv_group, s, &segs);
        if (D.gate.fmt == wg::Format::Nvfp4 && D.up.fmt == wg::Format::Nvfp4) {
            wg::Call gu;
            gu.fmt = wg::Format::Nvfp4;
            gu.K = N;
            gu.n = 2;
            gu.epi = wg::Epilogue::SwiGLU;
            gu.m[0] = {D.gate.w, ff_local_, D.gate.scale, nullptr, ff_local_};
            gu.m[1] = {D.up.w, ff_local_, D.up.scale, nullptr, ff_local_};
            gu.act_out = g;
            wg::gemm(gu, act, B, ln0.ws, s);
            const Mat* w[1] = {&D.down};
            const int64_t r[1] = {N};
            float* y[1] = {tmp};
            gemm(w, r, y, 1, ff_local_, g, B, ln0.ws, s, kernels::q8mma::Table::Projection);
        } else {
            {
                const Mat* w[2] = {&D.gate, &D.up};
                const int64_t r[2] = {ff_local_, ff_local_};
                float* y[2] = {g, u};
                gemm(w, r, y, 2, N, act, B, ln0.ws, s, kernels::q8mma::Table::SwiGLU);
            }
            kernels::swiglu_bf16(g, u, act, B, ff_local_, ff_local_, s);
            {
                const Mat* w[1] = {&D.down};
                const int64_t r[1] = {N};
                float* y[1] = {tmp};
                gemm(w, r, y, 1, ff_local_, act, B, ln0.ws, s, kernels::q8mma::Table::Projection);
            }
        }
        if (tp_on_) kernels::tp_allreduce_f32(tmp, tmp, B * (int) N, tp_sync_[rank], s);
        kernels::dyn_conv2_add(tmp, dyn + 2 * groups, 4LL * groups, D.base_f + 2 * N, x, B, N, c_.conv_group, s, &segs);
    }
    if (rank == 1) {
        if (tp_.n_base1 > 0 && tp_.topk_scr != nullptr) {
            wg::norm_pack(tp_.x + N, tp_.norm, c_.eps, N, D1, tp_.act, tp_.xn, s);
            kernels::head_topk::run(static_cast<const uint16_t*>(tp_.act), D1, D1, D1, tp_.head_planes, tp_.head_scales,
                                    tp_.head_local_ids, tp_.n_base1, tp_.lp, kernels::kLogprobStride, tp_.topk_scr, s);
            kernels::tp_dflash2_push_lp(tp_.lp, tp_.head_ids, tp_r1_lp_, D1, D1, D1,
                                        kernels::kLogprobStride, c_.top_k, tp_sync_[1], s);
        }
        pdl.reset();
        return;
    }
    // rows 1 .. B - 1: the head's candidates and the selector's projection
    wg::norm_pack(x_ + N, norm_, c_.eps, N, D1, act_, xn_, s);
    if (topk_scr_ != nullptr) {
        kernels::head_topk::run(static_cast<const uint16_t*>(act_), D1, D1, D1, i8_planes_, i8_scales_, head_map(),
                                head_rows(), lp_, kernels::kLogprobStride, topk_scr_, s);
    } else {
        kernels::native_quantize_q8_1(xn_, hq_, (int) N, D1, s);
        head_logits(hq_, D1, s);
        kernels::row_logprobs(logits_, D1, (int) n_vocab_, picks_, c_.top_k, lp_, lp_scr_, s);
    }
    {
        const Mat* w[1] = {&sel_h_};
        const int64_t r[1] = {c_.rank};
        float* y[1] = {selh_};
        gemm(w, r, y, 1, N, act_, D1, lane_[0].ws, s);
    }
    if (tp_on_ && tp_.n_base1 > 0 && topk_scr_ != nullptr) {
        kernels::tp_dflash2_merge_lp(lp_, tp_r1_lp_, D1, D1, D1, kernels::kLogprobStride, c_.top_k, tp_sync_[0], s);
    }
    pdl.reset();
}

bool Dflash2Drafter::ensure_draft_graph(int sess, cudaStream_t s) {
    if ((size_t) sess >= draft_graphs_.size()) draft_graphs_.resize(rings_.size(), nullptr);
    if (tp_on_ && (size_t) sess >= tp_.draft_graphs.size()) tp_.draft_graphs.resize(rings_.size(), nullptr);
    if (draft_graphs_[(size_t) sess] != nullptr && (!tp_on_ || tp_.draft_graphs[(size_t) sess] != nullptr)) return true;

    // Drain any prior cross-stream waits once before capturing the graph.
    {
        const OnDevice on0(device_);
        if (cudaStreamSynchronize(s) != cudaSuccess) { (void) cudaGetLastError(); draft_graph_off_ = true; return false; }
    }
    if (tp_on_) {
        const OnDevice on1(tp_.dev);
        if (cudaStreamSynchronize(tp_.draft_s) != cudaSuccess) { (void) cudaGetLastError(); draft_graph_off_ = true; return false; }
    }

    auto capture_one = [&](int rank, cudaStream_t sr, bool try_pdl, cudaGraphExec_t& out) -> bool {
        const OnDevice on(rank == 1 ? tp_.dev : device_);
        if (cudaStreamBeginCapture(sr, cudaStreamCaptureModeThreadLocal) != cudaSuccess) {
            (void) cudaGetLastError();
            return false;
        }
        record_draft_body_rank(rank, sess, 0, 0, true, try_pdl, sr);
        cudaGraph_t graph = nullptr;
        const cudaError_t ce = cudaStreamEndCapture(sr, &graph);
        if (ce != cudaSuccess || graph == nullptr) {
            if (graph) cudaGraphDestroy(graph);
            (void) cudaGetLastError();
            return false;
        }
        cudaGraphExec_t ex = nullptr;
        cudaError_t ie = cudaGraphInstantiateWithFlags(&ex, graph, cudaGraphInstantiateFlagUseNodePriority);
        if (ie != cudaSuccess) {
            (void) cudaGetLastError();
            ie = cudaGraphInstantiate(&ex, graph, 0);
        }
        cudaGraphDestroy(graph);
        if (ie != cudaSuccess || ex == nullptr) {
            (void) cudaGetLastError();
            return false;
        }
        if (cudaGraphUpload(ex, sr) != cudaSuccess || cudaStreamSynchronize(sr) != cudaSuccess) {
            (void) cudaGetLastError();
            cudaGraphExecDestroy(ex);
            return false;
        }
        out = ex;
        return true;
    };

    for (int attempt = 0; attempt < 2; ++attempt) {
        const bool try_pdl = !draft_graph_pdl_off_ && attempt == 0;
        cudaGraphExec_t g0 = nullptr, g1 = nullptr;
        const bool ok0 = capture_one(0, s, try_pdl, g0);
        const bool ok1 = ok0 && (!tp_on_ || capture_one(1, tp_.draft_s, try_pdl, g1));
        if (ok0 && ok1) {
            draft_graphs_[(size_t) sess] = g0;
            if (tp_on_) tp_.draft_graphs[(size_t) sess] = g1;
            basalt::log::info("basalt dflash2", "captured%s draft graph for session %d (block=%d, layers=%d, pdl=%s)",
                              tp_on_ ? " TP=2" : "", sess, c_.block, c_.layers, try_pdl ? "on" : "off");
            return true;
        }
        if (g0) { const OnDevice on0(device_); cudaGraphExecDestroy(g0); }
        if (g1) { const OnDevice on1(tp_.dev); cudaGraphExecDestroy(g1); }
        if (try_pdl) { draft_graph_pdl_off_ = true; continue; }
        basalt::log::warn("basalt dflash2", "draft graph capture failed: running uncaptured");
        draft_graph_off_ = true;
        return false;
    }
    draft_graph_off_ = true;
    return false;
}

bool Dflash2Drafter::draft(int sess, int32_t anchor, int64_t pos, cudaStream_t s, std::string& err,
                           const kernels::CandidateDraw* draw_in) {
    if (sess < 0 || (size_t) sess >= rings_.size() || head_ == nullptr) {
        err = "dflash2: a draft for a session the drafter does not hold";
        return false;
    }
    if (!has_rings(sess)) { err = "dflash2: a draft for a session without its rings"; return false; }
    const auto t0 = std::chrono::steady_clock::now();
    const int B = c_.block, D1 = B - 1;
    h_meta_[0] = anchor;
    for (int t = 0; t < B; ++t) h_meta_[1 + 3 * t] = h_meta_[2 + 3 * t] = h_meta_[3 + 3 * t] = (int32_t) (pos + t);
    int64_t min_pos = 0;
    bool pos_ok = pos >= 0 && pos + B <= INT_MAX;
    {
        std::lock_guard<std::mutex> guard(from_mu_);
        min_pos = std::min(from_[(size_t) sess], pos);
        if (from_[(size_t) sess] > 0 && pos - c_.window < from_[(size_t) sess]) pos_ok = false;
    }
    if (!mask_x_set_) {   // the mask rows once: a draft gathers only its anchor
        const std::vector<int32_t> mk((size_t) D1, c_.mask_id);
        {
            const OnDevice on0(device_);
            cudaMemcpyAsync(tok_ + 1, mk.data(), (size_t) D1 * 4, cudaMemcpyHostToDevice, s);
            native_embed()->gather_dev(tok_ + 1, D1, mask_x_, s);
        }
        if (tp_on_) {
            const OnDevice on1(tp_.dev);
            cudaMemcpyAsync(tp_.tok + 1, mk.data(), (size_t) D1 * 4, cudaMemcpyHostToDevice, tp_.draft_s);
            native_embed()->gather_dev(tp_.tok + 1, D1, tp_.mask_x, tp_.draft_s);
        }
        mask_x_set_ = true;
    }
    {
        const OnDevice on0(device_);
        // a window keeps drafts (scored tokens), then the anchor: the one kept token the rows may lack
        if (!send_vocab(&anchor, 1, s, err)) return false;
    }
    static const bool graph_on = basalt::core::exp_flag("dflash2_graph", 1) != 0;
    if (graph_on && !draft_graph_off_ && draft_warmed_ && pos_ok && ensure_draft_graph(sess, s)) {
        if (tp_on_) {
            const OnDevice on1(tp_.dev);
            const cudaError_t le1 = cudaGraphLaunch(tp_.draft_graphs[(size_t) sess], tp_.draft_s);
            if (le1 != cudaSuccess) {
                err = std::string("dflash2 TP=2: rank 1 draft graph launch: ") + cudaGetErrorString(le1);
                return false;
            }
            cudaEventRecord(tp_.draft_done, tp_.draft_s);
        }
        {
            const OnDevice on0(device_);
            const cudaError_t le0 = cudaGraphLaunch(draft_graphs_[(size_t) sess], s);
            if (le0 != cudaSuccess) {
                if (tp_on_) kernels::tp_sync_abort(tp_sync_[0]);
                err = std::string("dflash2: draft graph launch: ") + cudaGetErrorString(le0);
                return false;
            }
        }
    } else {
        if (tp_on_) {
            const OnDevice on1(tp_.dev);
            record_draft_body_rank(1, sess, pos, min_pos, false, true, tp_.draft_s);
            cudaEventRecord(tp_.draft_done, tp_.draft_s);
        }
        {
            const OnDevice on0(device_);
            record_draft_body_rank(0, sess, pos, min_pos, false, true, s);
        }
        draft_warmed_ = true;
    }
    {
        const OnDevice on0(device_);
        kernels::CandidateDraw draw;
        if (draw_in != nullptr && draw_in->temperature > 0.0f) {
            draw = *draw_in;
            draw.q_ids = q_ids_;
            draw.q_p = q_p_;
        }
        kernels::candidate_path(lp_, kernels::kLogprobStride, c_.top_k, selh_, pred_, succ_, c_.rank, tok_, D1, ids_, conf_, draw, s,
                                nullptr, nullptr, pairs_, {col_of_, pred_all_, succ_all_});
        cudaMemcpyAsync(h_ids_, ids_, (size_t) D1 * 4, cudaMemcpyDeviceToHost, s);
        cudaMemcpyAsync(h_conf_, conf_, (size_t) D1 * 4, cudaMemcpyDeviceToHost, s);
        if (cudaGetLastError() != cudaSuccess) { err = "dflash2: draft failed on the device"; return false; }
    }
    ms_draft += std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - t0).count();
    ++rounds;
    return true;
}

bool Dflash2Drafter::draft_batch(const int* sess, const int32_t* anchor, const int64_t* pos, int count, cudaStream_t s,
                                 std::string& err, const kernels::CandidateDraw* draws) {
    const OnDevice on(device_);
    if (count < 1 || count > kBatchSlots || head_ == nullptr) {
        err = "dflash2: a batch draft past the drafter's slots";
        return false;
    }
    if (count == 1) {
        if (!draft(sess[0], anchor[0], pos[0], s, err, draws)) return false;
        batch_synced_ = false;
        return true;
    }
    for (int i = 0; i < count; ++i)
        if (sess[i] < 0 || (size_t) sess[i] >= rings_.size() || !has_rings(sess[i])) {
            err = "dflash2: a draft for a session without its rings";
            return false;
        }
    const auto t0 = std::chrono::steady_clock::now();
    if (!send_vocab(anchor, count, s, err)) return false;   // every pass's anchors in one upload
    const int pass = pass_slots();
    for (int i0 = 0; i0 < count; i0 += pass)
        if (!draft_pass(sess + i0, anchor + i0, pos + i0, std::min(pass, count - i0), i0, s, err,
                        draws != nullptr ? draws + i0 : nullptr))
            return false;
    batch_synced_ = false;
    ms_draft += std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - t0).count();
    rounds += count;
    return true;
}

// Static-shaped body of draft_pass up through sel_h + head_topk (+ TP head merge): captured per active slot-set key
// `[out0, sess[0..count-1]]` when use_pos_dev is true (reading each slot's position from the uploaded device pos3 buffer).
void Dflash2Drafter::emit_draft_pass_rank(int rank, const int* sess, const int64_t* pos, const int64_t* min_pos, int count,
                                          int out0, bool use_pos_dev, bool use_pdl, cudaStream_t sr) {
    const int B = c_.block, D1 = B - 1, RB = B * count;
    const int64_t N = n_embd_, AQ = (int64_t) n_head_local_ * c_.head_dim, KV = (int64_t) n_kv_local_ * c_.head_dim;
    const int groups = (int) (N / c_.conv_group);
    const std::vector<Layer>& layers = rank == 1 ? tp_.L : L_;
    const auto& all_rings = rank == 1 ? tp_.rings : rings_;
    Lane& ln0 = rank == 1 ? tp_.lane[0] : lane_[0];
    void* act = rank == 1 ? tp_.act : act_;
    float* xn = rank == 1 ? tp_.xn : xn_;
    float* kb = rank == 1 ? tp_.kb : kb_;
    float* vb = rank == 1 ? tp_.vb : vb_;
    float* x = rank == 1 ? tp_.x : x_;
    float* dyn = rank == 1 ? tp_.dyn : dyn_;
    float* q = rank == 1 ? tp_.q : q_;
    float* qo = rank == 1 ? tp_.qo : qo_;
    float* tmp = rank == 1 ? tp_.tmp : tmp_;
    float* g = rank == 1 ? tp_.g : g_;
    float* u = rank == 1 ? tp_.u : u_;
    float* att_scr = rank == 1 ? tp_.att_scr : att_scr_;
    int32_t* tok = rank == 1 ? tp_.tok : tok_;

    int32_t* ht = h_meta_ + (size_t) 4 * B * out0;
    cudaMemcpyAsync(tok, ht, (size_t) RB * 4 * 4, cudaMemcpyHostToDevice, sr);   // tokens, then positions (3 a row)
    native_embed()->gather_dev(tok, RB, x, sr);
    const int32_t* pos3 = tok + RB;
    kernels::WindowSegs segs;
    segs.n = count;
    for (int i = 0; i <= count; ++i) segs.row0[i] = i * B;
    kernels::RopeSpec rope;
    rope.rot = c_.head_dim;
    rope.theta = c_.theta;
    kernels::GqaWindowSeg gs[kernels::kWindowSegsMax];
    std::optional<kernels::PdlScope> pdl;
    if (use_pdl) pdl.emplace(true, true);
    for (int l = 0; l < c_.layers; ++l) {
        const Layer& D = layers[(size_t) l];
        wg::norm_pack(x, D.attn_norm, c_.eps, N, RB, act, xn, sr);
        {
            const Mat* w[1] = {&D.conv_a};
            const int64_t r[1] = {4LL * groups};
            float* y[1] = {dyn};
            gemm(w, r, y, 1, N, act, RB, ln0.ws, sr);
        }
        kernels::dyn_conv2_bf16(xn, dyn, 4LL * groups, D.base_a, act, RB, N, c_.conv_group, sr, &segs);
        {
            const Mat* w[3] = {&D.q, &D.k, &D.v};
            const int64_t r[3] = {AQ, KV, KV};
            float* y[3] = {q, kb, vb};
            gemm(w, r, y, 3, N, act, RB, ln0.ws, sr);
        }
        kernels::PrepSegs ps;   // the blocks' q/k preparation and ring writes in one launch
        ps.n = count;
        for (int i = 0; i <= count; ++i) ps.row0[i] = i * B;
        for (int i = 0; i < count; ++i) {
            const Ring& rg = all_rings[(size_t) sess[i]][(size_t) l];
            ps.kc[i] = rg.k;
            ps.vc[i] = rg.v;
            if (use_pos_dev) {
                ps.cell0[i] = pos3 + (size_t) (i * B) * 3;
                ps.cell_host[i] = 0;
            } else {
                ps.cell_host[i] = pos[i];
            }
            kernels::GqaWindowSeg& gseg = gs[i];
            gseg = kernels::GqaWindowSeg{};
            gseg.k_cache = rg.k;
            gseg.v_cache = rg.v;
            gseg.pos0 = use_pos_dev ? 0 : pos[i];
            gseg.T = B;
            gseg.hi = use_pos_dev ? B : pos[i] + B;
            gseg.window = c_.window;
            gseg.cap = cap_;
            gseg.causal = c_.causal;
            gseg.min_pos = use_pos_dev ? 0 : min_pos[i];
            gseg.pos_dev = use_pos_dev ? pos3 + (size_t) (i * B) * 3 : nullptr;
        }
        kernels::attn_qk_prepare_segs(q, kb, vb, D.q_norm, D.k_norm, c_.eps, rope, pos3, n_head_local_, n_kv_local_, qo, ps, sr,
                                      c_.head_dim, false, cap_);
        kernels::gqa_window_attn_segs(qo, n_head_local_, n_kv_local_, c_.head_dim, gs, count, att_scr, att_cells_, nullptr, sr, true,
                                      static_cast<uint16_t*>(act));
        {
            const Mat* w[1] = {&D.o};
            const int64_t r[1] = {N};
            float* y[1] = {tmp};
            gemm(w, r, y, 1, AQ, act, RB, ln0.ws, sr, kernels::q8mma::Table::Projection);
        }
        if (tp_on_) kernels::tp_allreduce_f32(tmp, tmp, RB * (int) N, tp_sync_[rank], sr);
        kernels::dyn_conv2_add(tmp, dyn + 2 * groups, 4LL * groups, D.base_a + 2 * N, x, RB, N, c_.conv_group, sr, &segs);
        wg::norm_pack(x, D.post_norm, c_.eps, N, RB, act, xn, sr);
        {
            const Mat* w[1] = {&D.conv_f};
            const int64_t r[1] = {4LL * groups};
            float* y[1] = {dyn};
            gemm(w, r, y, 1, N, act, RB, ln0.ws, sr);
        }
        kernels::dyn_conv2_bf16(xn, dyn, 4LL * groups, D.base_f, act, RB, N, c_.conv_group, sr, &segs);
        if (D.gate.fmt == wg::Format::Nvfp4 && D.up.fmt == wg::Format::Nvfp4) {
            wg::Call gu;
            gu.fmt = wg::Format::Nvfp4;
            gu.K = N;
            gu.n = 2;
            gu.epi = wg::Epilogue::SwiGLU;
            gu.m[0] = {D.gate.w, ff_local_, D.gate.scale, nullptr, ff_local_};
            gu.m[1] = {D.up.w, ff_local_, D.up.scale, nullptr, ff_local_};
            gu.act_out = g;
            wg::gemm(gu, act, RB, ln0.ws, sr);
            const Mat* w[1] = {&D.down};
            const int64_t r[1] = {N};
            float* y[1] = {tmp};
            gemm(w, r, y, 1, ff_local_, g, RB, ln0.ws, sr, kernels::q8mma::Table::Projection);
        } else {
            {
                const Mat* w[2] = {&D.gate, &D.up};
                const int64_t r[2] = {ff_local_, ff_local_};
                float* y[2] = {g, u};
                gemm(w, r, y, 2, N, act, RB, ln0.ws, sr, kernels::q8mma::Table::SwiGLU);
            }
            kernels::swiglu_bf16(g, u, act, RB, ff_local_, ff_local_, sr);
            {
                const Mat* w[1] = {&D.down};
                const int64_t r[1] = {N};
                float* y[1] = {tmp};
                gemm(w, r, y, 1, ff_local_, act, RB, ln0.ws, sr, kernels::q8mma::Table::Projection);
            }
        }
        if (tp_on_) kernels::tp_allreduce_f32(tmp, tmp, RB * (int) N, tp_sync_[rank], sr);
        kernels::dyn_conv2_add(tmp, dyn + 2 * groups, 4LL * groups, D.base_f + 2 * N, x, RB, N, c_.conv_group, sr, &segs);
    }
    if (rank == 1) {
        if (tp_.n_base1 > 0 && tp_.topk_scr != nullptr) {
            wg::norm_pack(tp_.x, tp_.norm, c_.eps, N, RB, tp_.act, tp_.xn, sr);
            kernels::head_topk::run(static_cast<const uint16_t*>(tp_.act), count * D1, B, D1, tp_.head_planes, tp_.head_scales,
                                    tp_.head_local_ids, tp_.n_base1, tp_.lp, kernels::kLogprobStride, tp_.topk_scr, sr);
            kernels::tp_dflash2_push_lp(tp_.lp, tp_.head_ids, tp_r1_lp_, count * D1, B, D1,
                                        kernels::kLogprobStride, c_.top_k, tp_sync_[1], sr);
        }
        pdl.reset();
        return;
    }
    // every row through the head's norm (rows 1 .. B - 1 of each block are the candidates), the selector's projection
    wg::norm_pack(x_, norm_, c_.eps, N, RB, act_, xn_, sr);
    if (topk_scr_ != nullptr) {   // rows 1 .. B - 1 of each block
        kernels::head_topk::run(static_cast<const uint16_t*>(act_), count * D1, B, D1, i8_planes_, i8_scales_, head_map(),
                                head_rows(), lp_, kernels::kLogprobStride, topk_scr_, sr);
    } else {   // the head's logits a block at a time (its rows are one block's)
        for (int i = 0; i < count; ++i) {
            const size_t r1 = (size_t) i * B + 1;
            kernels::native_quantize_q8_1(xn_ + r1 * N, hq_, (int) N, D1, sr);
            head_logits(hq_, D1, sr);
            kernels::row_logprobs(logits_, D1, (int) n_vocab_, picks_, c_.top_k, lp_ + r1 * kernels::kLogprobStride, lp_scr_, sr);
        }
    }
    {
        const Mat* w[1] = {&sel_h_};
        const int64_t r[1] = {c_.rank};
        float* y[1] = {selh_};
        gemm(w, r, y, 1, N, act_, RB, lane_[0].ws, sr);
    }
    if (tp_on_ && tp_.n_base1 > 0 && topk_scr_ != nullptr) {
        kernels::tp_dflash2_merge_lp(lp_, tp_r1_lp_, count * D1, B, D1, kernels::kLogprobStride, c_.top_k, tp_sync_[0], sr);
    }
    pdl.reset();
}

// One pass of draft_batch: the blocks of slots out0 .. out0 + count - 1 of the call.  Each pass stages its tokens and
// positions in its own part of the pinned metadata and lands its drafts in its own part of the pinned drafts, so no pass
// waits for the one before it on the host.
bool Dflash2Drafter::draft_pass(const int* sess, const int32_t* anchor, const int64_t* pos, int count, int out0, cudaStream_t s,
                                std::string& err, const kernels::CandidateDraw* draws) {
    const int B = c_.block, D1 = B - 1, RB = B * count;
    if (count < 1 || RB > rows_max_ || count > kernels::kWindowSegsMax || out0 + count > kBatchSlots) {
        err = "dflash2: a batch draft past the drafter's rows";
        return false;
    }
    // the blocks' tokens (the anchor, then the mask token) and positions, one upload
    int32_t* ht = h_meta_ + (size_t) 4 * B * out0;
    int32_t* hp = ht + RB;
    int64_t min_pos[kernels::kWindowSegsMax] = {};
    bool pos_ok = true;
    {
        // pos_ok gates the unclamped graph path (emit_draft_pass_rank runs with min_pos=0 there), so this
        // read must hold from_mu_ like every other from_ access: a concurrent skip_prompt_gap (read
        // worker) or forget_before (slot checkpoint) can raise from_[sess] for the same session.
        std::lock_guard<std::mutex> guard(from_mu_);
        for (int i = 0; i < count; ++i) {
            if (pos[i] < 0 || pos[i] + B > INT_MAX) pos_ok = false;
            const int64_t f = from_[(size_t) sess[i]];
            min_pos[i] = std::min(f, pos[i]);
            if (f > 0 && pos[i] - c_.window < f) pos_ok = false;
        }
    }
    for (int i = 0; i < count; ++i)
        for (int t = 0; t < B; ++t) {
            ht[i * B + t] = t == 0 ? anchor[i] : c_.mask_id;
            int32_t* p3 = hp + (size_t) (i * B + t) * 3;
            p3[0] = p3[1] = p3[2] = (int32_t) (pos[i] + t);
        }
    bool launched_graph = false;
    if (df_batch_graph_on_ && pos_ok && topk_scr_ != nullptr) {
        std::vector<int> key;
        key.reserve((size_t) count + 1);
        key.push_back(out0);
        for (int i = 0; i < count; ++i) key.push_back(sess[i]);
        BatchGraph* bg = nullptr;
        for (BatchGraph& g : batch_graphs_)
            if (g.key == key) { bg = &g; break; }
        if (bg == nullptr && batch_graphs_.size() < 16) {
            batch_graphs_.push_back(BatchGraph{key, nullptr, nullptr, false});
            bg = &batch_graphs_.back();
        }
        auto launch_pair = [&](BatchGraph& g) -> bool {
            if (g.exec == nullptr || (tp_on_ && g.exec1 == nullptr)) return false;
            if (tp_on_) {
                const OnDevice on1(tp_.dev);
                const cudaError_t le1 = cudaGraphLaunch(g.exec1, tp_.draft_s);
                if (le1 != cudaSuccess) {
                    basalt::log::warn("basalt dflash2", "TP=2 rank 1 batch draft graph launch failed (%s); falling back to eager",
                                      cudaGetErrorString(le1));
                    cudaGraphExecDestroy(g.exec1);
                    g.exec1 = nullptr;
                    {
                        const OnDevice on0(device_);
                        cudaGraphExecDestroy(g.exec);
                        g.exec = nullptr;
                    }
                    return false;
                }
                cudaEventRecord(tp_.draft_done, tp_.draft_s);
            }
            {
                const OnDevice on0(device_);
                const cudaError_t le0 = cudaGraphLaunch(g.exec, s);
                if (le0 == cudaSuccess) return true;
                if (tp_on_) {
                    // Rank 1 already launched its paired graph; abort any spinning all-reduce before reporting failure.
                    kernels::tp_sync_abort(tp_sync_[0]);
                    err = std::string("dflash2 TP=2: rank 0 batch draft graph launch failed: ") + cudaGetErrorString(le0);
                    return false;
                }
                basalt::log::warn("basalt dflash2", "batch draft graph launch failed (%s); falling back to eager",
                                  cudaGetErrorString(le0));
                cudaGraphExecDestroy(g.exec);
                g.exec = nullptr;
                return false;
            }
        };
        if (bg != nullptr && bg->exec != nullptr && (!tp_on_ || bg->exec1 != nullptr)) {
            launched_graph = launch_pair(*bg);
            if (!err.empty()) return false;
        } else if (!batch_warmed_) {
            batch_warmed_ = true;
        } else if (bg != nullptr && !bg->tried) {
            bg->tried = true;
            const int64_t min_mb = (int64_t) basalt::core::exp_flag("df_graph_min_mb", 450);
            auto check_vram = [&](int dev_id) {
                const OnDevice on(dev_id);
                size_t vfree = 0, vtot = 0;
                const bool ok_v = basalt::core::gpu_mem_info(&vfree, &vtot) == cudaSuccess &&
                                  (min_mb <= 0 || vfree >= (size_t) min_mb * 1048576ull);
                if (!ok_v) (void) cudaGetLastError();
                return ok_v;
            };
            auto capture_rank = [&](int rank, cudaStream_t sr, cudaGraphExec_t& out, size_t& nnodes, long& pdl_n) -> bool {
                const OnDevice on(rank == 1 ? tp_.dev : device_);
                if (cudaStreamSynchronize(sr) != cudaSuccess ||
                    cudaStreamBeginCapture(sr, cudaStreamCaptureModeThreadLocal) != cudaSuccess) {
                    (void) cudaGetLastError();
                    return false;
                }
                kernels::pdl_count() = 0;
                emit_draft_pass_rank(rank, sess, pos, nullptr, count, out0, true, true, sr);
                pdl_n = kernels::pdl_count();
                cudaGraph_t graph = nullptr;
                const cudaError_t ce = cudaStreamEndCapture(sr, &graph);
                if (ce != cudaSuccess || graph == nullptr) {
                    if (graph != nullptr) cudaGraphDestroy(graph);
                    (void) cudaGetLastError();
                    return false;
                }
                (void) cudaGraphGetNodes(graph, nullptr, &nnodes);
                cudaGraphExec_t exec = nullptr;
                const cudaError_t ie = cudaGraphInstantiateWithFlags(&exec, graph, 0);
                cudaGraphDestroy(graph);
                if (ie != cudaSuccess || exec == nullptr ||
                    cudaGraphUpload(exec, sr) != cudaSuccess ||
                    cudaStreamSynchronize(sr) != cudaSuccess) {
                    (void) cudaGetLastError();
                    if (exec != nullptr) cudaGraphExecDestroy(exec);
                    return false;
                }
                out = exec;
                return true;
            };
            const bool vram_ok = check_vram(device_) && (!tp_on_ || check_vram(tp_.dev));
            if (vram_ok) {
                cudaGraphExec_t ex0 = nullptr, ex1 = nullptr;
                size_t nn0 = 0, nn1 = 0;
                long pdl0 = 0, pdl1 = 0;
                const bool ok0 = capture_rank(0, s, ex0, nn0, pdl0);
                const bool ok1 = ok0 && (!tp_on_ || capture_rank(1, tp_.draft_s, ex1, nn1, pdl1));
                if (ok0 && ok1) {
                    bg->exec = ex0;
                    bg->exec1 = ex1;
                    basalt::log::info("basalt dflash2", "captured%s batch draft graph (count=%d, %zu nodes, %ld PDL)",
                                      tp_on_ ? " TP=2" : "", count, nn0, pdl0);
                    launched_graph = launch_pair(*bg);
                    if (!err.empty()) return false;
                } else {
                    if (ex0 != nullptr) { const OnDevice on0(device_); cudaGraphExecDestroy(ex0); }
                    if (ex1 != nullptr) { const OnDevice on1(tp_.dev); cudaGraphExecDestroy(ex1); }
                }
            }
        }
    }
    if (!launched_graph) {
        if (tp_on_) {
            const OnDevice on1(tp_.dev);
            emit_draft_pass_rank(1, sess, pos, min_pos, count, out0, false, true, tp_.draft_s);
            cudaEventRecord(tp_.draft_done, tp_.draft_s);
        }
        {
            const OnDevice on0(device_);
            emit_draft_pass_rank(0, sess, pos, min_pos, count, out0, false, true, s);
        }
    }
    {
        const OnDevice on0(device_);
        const kernels::CandidateDraw* d_draws = nullptr;
        if (draws != nullptr) {
            kernels::CandidateDraw* hd = h_draws_ + out0;
            for (int i = 0; i < count; ++i) {
                hd[i] = draws[i];
                if (hd[i].temperature > 0.0f) {
                    hd[i].q_ids = q_ids_ + (size_t) (out0 + i) * (size_t) D1 * (size_t) c_.top_k;
                    hd[i].q_p = q_p_ + (size_t) (out0 + i) * (size_t) D1 * (size_t) c_.top_k;
                } else {
                    hd[i].q_ids = nullptr;
                    hd[i].q_p = nullptr;
                }
            }
            cudaMemcpyAsync(d_draws_ + out0, hd, (size_t) count * sizeof(kernels::CandidateDraw), cudaMemcpyHostToDevice, s);
            d_draws = d_draws_ + out0;
        }
        int32_t* pass_ids = ids_ + (size_t) out0 * (size_t) D1;
        float* pass_conf = conf_ + (size_t) out0 * (size_t) D1;
        kernels::candidate_path_slots(lp_ + (size_t) kernels::kLogprobStride, kernels::kLogprobStride, c_.top_k, selh_ + (size_t) c_.rank,
                                      pred_, succ_, c_.rank, tok_, D1, pass_ids, pass_conf, count, (int64_t) B * kernels::kLogprobStride,
                                      (int64_t) B * c_.rank, B, D1, s, {col_of_, pred_all_, succ_all_}, d_draws);
        cudaMemcpyAsync(h_ids_ + (size_t) out0 * D1, pass_ids, (size_t) count * D1 * 4, cudaMemcpyDeviceToHost, s);
        cudaMemcpyAsync(h_conf_ + (size_t) out0 * D1, pass_conf, (size_t) count * D1 * 4, cudaMemcpyDeviceToHost, s);
        if (cudaGetLastError() != cudaSuccess) { err = "dflash2: batch draft failed on the device"; return false; }
    }
    return true;
}

int Dflash2Drafter::take_batch(int i, cudaStream_t s, int32_t* ids, float* conf, int max_n) {
    if (!batch_synced_) {
        {
            const OnDevice on0(device_);
            cudaStreamSynchronize(s);
        }
        if (tp_on_) {
            const OnDevice on1(tp_.dev);
            cudaEventSynchronize(tp_.draft_done);
        }
        batch_synced_ = true;
    }
    const int D1 = drafts(), n = std::min(D1, max_n);
    std::copy(h_ids_ + (size_t) i * D1, h_ids_ + (size_t) i * D1 + n, ids);
    std::copy(h_conf_ + (size_t) i * D1, h_conf_ + (size_t) i * D1 + n, conf);
    return n;
}

int Dflash2Drafter::take(cudaStream_t s, int32_t* ids, float* conf, int max_n) {
    {
        const OnDevice on0(device_);
        cudaStreamSynchronize(s);
    }
    if (tp_on_) {
        const OnDevice on1(tp_.dev);
        cudaEventSynchronize(tp_.draft_done);
    }
    const int n = std::min(drafts(), max_n);
    std::copy(h_ids_, h_ids_ + n, ids);
    std::copy(h_conf_, h_conf_ + n, conf);
    return n;
}

}  // namespace basalt::core
