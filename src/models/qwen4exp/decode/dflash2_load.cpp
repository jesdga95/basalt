// src/models/qwen4exp/decode/dflash2_load.cpp - the DFlash2 drafter's config, byte plan, selector codebooks and load.
#include "basalt/models/qwen4exp/decode/dflash2.hpp"

#include "basalt/core/diag.hpp"
#include "basalt/core/gpu_mem_info.hpp"
#include "basalt/core/loader.hpp"
#include "basalt/core/on_device.hpp"
#include "basalt/kernels/bf16_bits.hpp"
#include "basalt/kernels/dense_ops.hpp"
#include "basalt/kernels/gqa_attn.hpp"
#include "basalt/kernels/logprobs.hpp"
#include "basalt/kernels/native_mmvq.hpp"
#include "basalt/models/qwen4exp/kernels/q80_vhead.hpp"
#include "basalt/models/qwen4exp/kernels/verify_kernels.hpp"
#include "basalt/kernels/nvfp4_planes.hpp"
#include "basalt/kernels/head_topk.hpp"
#include "basalt/kernels/pdl.hpp"
#include "basalt/kernels/window_segs.hpp"
#include "basalt/log.hpp"
#include "basalt/models/qwen4exp/decode/dflash2_checks.hpp"
#include "basalt/models/qwen4exp/decode/native_head.hpp"

#include <algorithm>
#include <chrono>
#include <climits>
#include <cstring>
#include <optional>
#include <vector>

namespace basalt::core {
namespace wg = basalt::kernels::wgemm;

namespace {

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
                          int window_rows, std::string& err, bool mapped_shared, int tp_dev_id, kernels::TpLink tp_link) {
    mapped_shared_ = mapped_shared;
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
            for (int64_t i = 0; i < elems; ++i) v[(size_t) i] = kernels::f32_from_bf16(src[i]);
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
        tp_link_ = tp_link;
        if (!kernels::tp_sync_alloc(tp_sync_, device_, tp_.dev, (int) ((int64_t) RB * N), 0, tp_link_, err)) {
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
            for (int64_t i = 0; i < elems; ++i) v[(size_t) i] = kernels::f32_from_bf16(src[i]);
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
        auto upload_mat = [&](const std::string& name, int64_t full_rows, int64_t full_K, Slice sl, bool on_rank1) -> Mat {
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
            // Q8_0 -> sliced compact Q8_0 -> wg::q8_planes on the target device (the stored codes, regrouped)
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
        fc_ = upload_mat("fc.weight", N, N * NT, Slice::Full, false);
        hidden_norm_ = upload_f32("hidden_norm.weight", N, false);
        tp_.fc = upload_mat("fc.weight", N, N * NT, Slice::Full, true);
        tp_.hidden_norm = upload_f32("hidden_norm.weight", N, true);

        // Sharded drafter layers on Rank 0 and Rank 1
        L_.resize((size_t) c_.layers);
        tp_.L.resize((size_t) c_.layers);
        for (int l = 0; l < c_.layers && err.empty(); ++l) {
            const std::string p = "layers." + std::to_string(l) + ".";
            Layer& D0 = L_[(size_t) l];
            Layer& D1 = tp_.L[(size_t) l];
            D0.q = upload_mat(p + "self_attn.q_proj.weight", AQ_full, N, Slice::Row0, false);
            D1.q = upload_mat(p + "self_attn.q_proj.weight", AQ_full, N, Slice::Row1, true);
            D0.k = upload_mat(p + "self_attn.k_proj.weight", KV_full, N, Slice::Row0, false);
            D1.k = upload_mat(p + "self_attn.k_proj.weight", KV_full, N, Slice::Row1, true);
            D0.v = upload_mat(p + "self_attn.v_proj.weight", KV_full, N, Slice::Row0, false);
            D1.v = upload_mat(p + "self_attn.v_proj.weight", KV_full, N, Slice::Row1, true);
            D0.o = upload_mat(p + "self_attn.o_proj.weight", N, AQ_full, Slice::Col0, false);
            D1.o = upload_mat(p + "self_attn.o_proj.weight", N, AQ_full, Slice::Col1, true);
            D0.gate = upload_mat(p + "mlp.gate_proj.weight", c_.ff, N, Slice::Row0, false);
            D1.gate = upload_mat(p + "mlp.gate_proj.weight", c_.ff, N, Slice::Row1, true);
            D0.up = upload_mat(p + "mlp.up_proj.weight", c_.ff, N, Slice::Row0, false);
            D1.up = upload_mat(p + "mlp.up_proj.weight", c_.ff, N, Slice::Row1, true);
            D0.down = upload_mat(p + "mlp.down_proj.weight", N, c_.ff, Slice::Col0, false);
            D1.down = upload_mat(p + "mlp.down_proj.weight", N, c_.ff, Slice::Col1, true);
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
    cap_ = ring_cells(c_);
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
    if (ok && mapped_shared_ && cudaEventCreateWithFlags(&lane0_ev_, cudaEventDisableTiming) != cudaSuccess) ok = false;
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
    conf_ = (float*) dev((size_t) (RB + 64) * 4, ok);
    const size_t q_cells = bank_offset(kBatchSlots + 1, B - 1, c_.top_k);
    if (!mapped_shared_) {
        ids_ = (int32_t*) dev((size_t) (RB + 64) * 4, ok);
        solo_ids_ = (int32_t*) dev((size_t) (B - 1) * sizeof(int32_t), ok);
        q_ids_ = (int32_t*) dev(q_cells * sizeof(int32_t), ok);
        q_p_ = (float*) dev(q_cells * sizeof(float), ok);
        ids_bank_[0] = ids_;
        q_ids_bank_[0] = q_ids_;
        q_p_bank_[0] = q_p_;
    } else {
        const size_t ids_bytes = (size_t) (RB + 64) * 4;
        const size_t solo_bytes = (size_t) (B - 1) * sizeof(int32_t);
        const size_t q_ids_bytes = q_cells * sizeof(int32_t);
        const size_t q_p_bytes = q_cells * sizeof(float);
        if (ok && (cudaHostAlloc(&solo_ids_host_, solo_bytes, cudaHostAllocMapped | cudaHostAllocPortable) != cudaSuccess ||
                   cudaHostGetDevicePointer((void**) &solo_ids_, solo_ids_host_, 0) != cudaSuccess)) {
            ok = false;
            (void) cudaGetLastError();
        }
        for (int b = 0; b < kOutBanks && ok; ++b) {
            if (cudaHostAlloc(&ids_host_[b], ids_bytes, cudaHostAllocMapped | cudaHostAllocPortable) != cudaSuccess ||
                cudaHostAlloc(&q_ids_host_[b], q_ids_bytes, cudaHostAllocMapped | cudaHostAllocPortable) != cudaSuccess ||
                cudaHostAlloc(&q_p_host_[b], q_p_bytes, cudaHostAllocMapped | cudaHostAllocPortable) != cudaSuccess ||
                cudaHostGetDevicePointer((void**) &ids_bank_[b], ids_host_[b], 0) != cudaSuccess ||
                cudaHostGetDevicePointer((void**) &q_ids_bank_[b], q_ids_host_[b], 0) != cudaSuccess ||
                cudaHostGetDevicePointer((void**) &q_p_bank_[b], q_p_host_[b], 0) != cudaSuccess) {
                ok = false;
                (void) cudaGetLastError();
            }
        }
        ids_ = ids_bank_[0];
        q_ids_ = q_ids_bank_[0];
        q_p_ = q_p_bank_[0];
    }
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
}  // namespace basalt::core
