// src/models/mistral5/model_tp2.cpp - --gpu-mode tensor: the dense weights split between two cards (rows, the
// products' inner dimension, or whole), the experts' store, the attach, the draft head's spare rows and the pair's sync
// recovery.
#include "models/mistral5/model.hpp"
#include "basalt/core/device_take.hpp"
#include "basalt/model/batch_rows.hpp"

#include "models/mistral5/prompt.hpp"
#include "models/mistral5/session_internal.hpp"

#include "basalt/core/gpu_mem_info.hpp"
#include "basalt/core/mapped_table.hpp"
#include "basalt/core/on_device.hpp"
#include "basalt/core/start_refusal.hpp"
#include "basalt/kernels/expert_plan.hpp"
#include "basalt/kernels/mx_screen.hpp"
#include "basalt/kernels/mx_vhead.hpp"
#include "basalt/log.hpp"
#include "basalt/models/vram_reserve.hpp"
#include "basalt/platform/file.hpp"
#include "basalt/platform/process.hpp"
#include "basalt/program/flag_rules.hpp"
#include "basalt/spec/draft_vocab.hpp"

#include <cuda_runtime.h>

#include <algorithm>
#include <cstring>
#include <iterator>

namespace basalt::models::mistral5 {
namespace bk = basalt::kernels;

namespace {

constexpr uint64_t kGiB = 1ull << 30;
constexpr uint64_t kMiB = 1ull << 20;
// Both GPUs' CUDA contexts are already active before gpu_mem_info, and late modules/graphs fit comfortably inside reserve_mib_.
constexpr uint64_t kModuleRoom = 0;
constexpr int kTypeF32 = 0;
constexpr int kTypeBF16 = 30;
constexpr int kTypeMxfp8 = 46;

uint64_t mx8_bytes(int64_t rows, int64_t K) { return (uint64_t) rows * (uint64_t) (K / 128) * 132; }

void add_dev_read(core::LoadPlan& reads, int file, uint64_t off, uint64_t bytes, void* dev, int device) {
    core::LoadItem it;
    it.file = file;
    it.off = off;
    it.bytes = bytes;
    it.dev = dev;
    it.device = device;
    reads.add(it);
}

void add_dev_peer(core::LoadPlan& reads, const void* src, int from_device, uint64_t bytes, void* dst, int to_device) {
    core::LoadItem it;
    it.from = static_cast<const uint8_t*>(src);
    it.from_device = from_device;
    it.bytes = bytes;
    it.dev = dst;
    it.device = to_device;
    it.count = 0;
    reads.add(it);
}

}  // namespace

bool Mistral5Model::small_rep_tp2(const std::string& name, uint64_t floats, core::LoadPlan& reads, int file,
                                  const float*& p0, const float*& p1, std::string& err) {
    const TensorRef* t = pack_.find(name);
    if (!t || t->type != kTypeF32 || t->bytes != floats * 4) {
        err = name + (t ? " is not F32 of " + std::to_string(floats) + " values" : " is missing");
        return false;
    }
    void* d0 = device_buf(t->bytes, 0);
    void* d1 = device_buf(t->bytes, 1);
    if (!d0 || !d1) {
        err = "out of device memory loading " + name;
        return false;
    }
    add_dev_read(reads, file, t->offset, t->bytes, d0, device_);
    add_dev_peer(reads, d0, device_, t->bytes, d1, dev1_);
    p0 = static_cast<const float*>(d0);
    p1 = static_cast<const float*>(d1);
    return true;
}

bool Mistral5Model::small_split_tp2(const std::string& name, const std::vector<uint64_t>& sec_floats,
                                    core::LoadPlan& reads, int file, const float*& p0, const float*& p1,
                                    std::string& err) {
    uint64_t total_floats = 0;
    for (uint64_t sf : sec_floats) {
        if ((sf & 1u) != 0) {
            err = name + ": section size is not even for gpu-mode tensor";
            return false;
        }
        total_floats += sf;
    }
    const TensorRef* t = pack_.find(name);
    if (!t || t->type != kTypeF32 || t->bytes != total_floats * 4) {
        err = name + (t ? " is not F32 of " + std::to_string(total_floats) + " values" : " is missing");
        return false;
    }
    const uint64_t half_bytes = (total_floats / 2) * 4;
    auto* d0 = static_cast<uint8_t*>(device_buf(half_bytes, 0));
    auto* d1 = static_cast<uint8_t*>(device_buf(half_bytes, 1));
    if (!d0 || !d1) {
        err = "out of device memory loading " + name;
        return false;
    }
    uint64_t src_off = 0, dst_off = 0;
    for (uint64_t sf : sec_floats) {
        const uint64_t hb = (sf / 2) * 4;
        add_dev_read(reads, file, t->offset + src_off, hb, d0 + dst_off, device_);
        add_dev_read(reads, file, t->offset + src_off + hb, hb, d1 + dst_off, dev1_);
        src_off += sf * 4;
        dst_off += hb;
    }
    p0 = reinterpret_cast<const float*>(d0);
    p1 = reinterpret_cast<const float*>(d1);
    return true;
}

bool Mistral5Model::ports_rep_tp2(const std::string& b, const char* port, core::LoadPlan& reads, int file, Ports& p0,
                                  Ports& p1, std::string& err) {
    const std::string n = b + port;
    return small_rep_tp2(n + "_read", kStreams, reads, file, p0.read, p1.read, err) &&
           small_rep_tp2(n + "_write", kStreams, reads, file, p0.write, p1.write, err) &&
           small_rep_tp2(n + "_retain", kStreams, reads, file, p0.retain, p1.retain, err);
}

bool Mistral5Model::mx8_rep_tp2(const std::string& name, int64_t rows, int64_t K, core::LoadPlan& reads, int file,
                                Mx8& m0, Mx8& m1, std::string& err) {
    const TensorRef* t = pack_.find(name);
    if (!t || t->type != kTypeMxfp8 || K % 128 || rows % 16 || t->bytes != mx8_bytes(rows, K)) {
        err = name + (t ? " is not MXFP8 [" + std::to_string(rows) + "][" + std::to_string(K) + "]" : " is missing");
        return false;
    }
    void* d0 = device_buf(t->bytes, 0);
    void* d1 = device_buf(t->bytes, 1);
    if (!d0 || !d1) {
        err = "out of device memory loading " + name;
        return false;
    }
    add_dev_read(reads, file, t->offset, t->bytes, d0, device_);
    add_dev_peer(reads, d0, device_, t->bytes, d1, dev1_);
    m0 = {static_cast<const uint8_t*>(d0), rows, K};
    m1 = {static_cast<const uint8_t*>(d1), rows, K};
    weight_bytes_ += t->bytes;   // per-rank dense byte counter
    return true;
}

bool Mistral5Model::mx8_rows_tp2(const std::string& name, int64_t full_rows, int64_t K,
                                 const std::vector<int64_t>& sec_rows, core::LoadPlan& reads, int file, Mx8& m0,
                                 Mx8& m1, std::string& err) {
    int64_t sum_rows = 0;
    for (int64_t sr : sec_rows) {
        if (sr <= 0 || (sr & 1) != 0) {
            err = name + ": section row count is not even for gpu-mode tensor";
            return false;
        }
        sum_rows += sr;
    }
    const int64_t local_rows = full_rows / 2;
    const TensorRef* t = pack_.find(name);
    if (!t || t->type != kTypeMxfp8 || sum_rows != full_rows || K % 128 || local_rows % 128 ||
        t->bytes != mx8_bytes(full_rows, K)) {
        err = name + (t ? " is not tensor-mode row-shardable MXFP8 [" + std::to_string(full_rows) + "][" + std::to_string(K) + "]"
                        : " is missing");
        return false;
    }
    const uint64_t rb = mx8_bytes(1, K);
    const uint64_t local_bytes = (uint64_t) local_rows * rb;
    auto* d0 = static_cast<uint8_t*>(device_buf(local_bytes, 0));
    auto* d1 = static_cast<uint8_t*>(device_buf(local_bytes, 1));
    if (!d0 || !d1) {
        err = "out of device memory loading " + name;
        return false;
    }
    uint64_t src_off = 0, dst_off = 0;
    for (int64_t sr : sec_rows) {
        const uint64_t hb = (uint64_t) (sr / 2) * rb;
        add_dev_read(reads, file, t->offset + src_off, hb, d0 + dst_off, device_);
        add_dev_read(reads, file, t->offset + src_off + hb, hb, d1 + dst_off, dev1_);
        src_off += (uint64_t) sr * rb;
        dst_off += hb;
    }
    m0 = {d0, local_rows, K};
    m1 = {d1, local_rows, K};
    weight_bytes_ += local_bytes;
    return true;
}

bool Mistral5Model::mx8_qkv_tp2(const std::string& name, int64_t q_rows, int64_t kv_rows, int64_t K,
                                core::LoadPlan& reads, int file, Mx8& m0, Mx8& m1, std::string& err) {
    const int64_t full_rows = q_rows + kv_rows;
    const int64_t local_q = q_rows / 2;
    const int64_t local_rows = local_q + kv_rows;
    const TensorRef* t = pack_.find(name);
    if (!t || t->type != kTypeMxfp8 || (q_rows & 1) != 0 || K % 128 || local_rows % 128 ||
        t->bytes != mx8_bytes(full_rows, K)) {
        err = name + " is not tensor-mode shardable SDSA QKV MXFP8";
        return false;
    }
    const uint64_t rb = mx8_bytes(1, K);
    const uint64_t q_half_b = (uint64_t) local_q * rb;
    const uint64_t kv_b = (uint64_t) kv_rows * rb;
    const uint64_t local_bytes = q_half_b + kv_b;
    auto* d0 = static_cast<uint8_t*>(device_buf(local_bytes, 0));
    auto* d1 = static_cast<uint8_t*>(device_buf(local_bytes, 1));
    if (!d0 || !d1) {
        err = "out of device memory loading " + name;
        return false;
    }
    add_dev_read(reads, file, t->offset, q_half_b, d0, device_);
    add_dev_read(reads, file, t->offset + q_half_b, q_half_b, d1, dev1_);
    add_dev_read(reads, file, t->offset + (uint64_t) q_rows * rb, kv_b, d0 + q_half_b, device_);
    add_dev_peer(reads, d0 + q_half_b, device_, kv_b, d1 + q_half_b, dev1_);

    m0 = {d0, local_rows, K};
    m1 = {d1, local_rows, K};
    weight_bytes_ += local_bytes;
    return true;
}

bool Mistral5Model::mx8_ksplit_tp2(const std::string& name, int64_t rows, int64_t full_K, core::LoadPlan& reads,
                                   int file, Mx8& m0, Mx8& m1, std::string& err) {
    const int64_t half_K = full_K / 2;
    const TensorRef* t = pack_.find(name);
    if (!t || t->type != kTypeMxfp8 || full_K % 256 || rows % 128 || t->bytes != mx8_bytes(rows, full_K)) {
        err = name + (t ? " is not tensor-mode K-shardable MXFP8 [" + std::to_string(rows) + "][" + std::to_string(full_K) + "]"
                        : " is missing");
        return false;
    }
    const uint64_t rb = mx8_bytes(1, full_K);
    const uint64_t local_bytes = mx8_bytes(rows, half_K);
    void* d0 = device_buf(local_bytes, 0);
    void* d1 = device_buf(local_bytes, 1);
    if (!d0 || !d1) {
        err = "out of device memory loading " + name;
        return false;
    }
    const uint64_t off = kshard_stage_.size();
    kshard_stage_.resize(off + t->bytes);
    ksplit_jobs_.push_back({off, d0, d1, rows, rb});
    // Host LoadItems are queued in plan_tp2 once kshard_stage_'s final buffer address is fixed.
    (void) reads;
    (void) file;
    m0 = {static_cast<const uint8_t*>(d0), rows, half_K};
    m1 = {static_cast<const uint8_t*>(d1), rows, half_K};
    weight_bytes_ += local_bytes;
    return true;
}

bool Mistral5Model::bf16_rep_tp2(const std::string& name, int64_t rows, int64_t K, core::LoadPlan& reads, int file,
                                 Bf16& m0, Bf16& m1, std::string& err) {
    const TensorRef* t = pack_.find(name);
    if (!t || t->type != kTypeBF16 || t->bytes != (uint64_t) rows * K * 2) {
        err = name + (t ? " is not BF16 [" + std::to_string(rows) + "][" + std::to_string(K) + "]" : " is missing");
        return false;
    }
    void* d0 = device_buf(t->bytes, 0);
    void* d1 = device_buf(t->bytes, 1);
    if (!d0 || !d1) {
        err = "out of device memory loading " + name;
        return false;
    }
    add_dev_read(reads, file, t->offset, t->bytes, d0, device_);
    add_dev_peer(reads, d0, device_, t->bytes, d1, dev1_);
    m0 = {static_cast<const uint16_t*>(d0), rows, K};
    m1 = {static_cast<const uint16_t*>(d1), rows, K};
    weight_bytes_ += t->bytes;
    return true;
}

bool Mistral5Model::bf16_rows_tp2(const std::string& name, int64_t full_rows, int64_t K,
                                  const std::vector<int64_t>& sec_rows, core::LoadPlan& reads, int file, Bf16& m0,
                                  Bf16& m1, std::string& err) {
    int64_t sum_rows = 0;
    for (int64_t sr : sec_rows) {
        if (sr <= 0 || (sr & 1) != 0) {
            err = name + ": section row count is not even for gpu-mode tensor";
            return false;
        }
        sum_rows += sr;
    }
    const int64_t local_rows = full_rows / 2;
    const TensorRef* t = pack_.find(name);
    if (!t || t->type != kTypeBF16 || sum_rows != full_rows || t->bytes != (uint64_t) full_rows * K * 2) {
        err = name + (t ? " is not BF16 [" + std::to_string(full_rows) + "][" + std::to_string(K) + "]" : " is missing");
        return false;
    }
    const uint64_t rb = (uint64_t) K * 2;
    const uint64_t local_bytes = (uint64_t) local_rows * rb;
    auto* d0 = static_cast<uint8_t*>(device_buf(local_bytes, 0));
    auto* d1 = static_cast<uint8_t*>(device_buf(local_bytes, 1));
    if (!d0 || !d1) {
        err = "out of device memory loading " + name;
        return false;
    }
    uint64_t src_off = 0, dst_off = 0;
    for (int64_t sr : sec_rows) {
        const uint64_t hb = (uint64_t) (sr / 2) * rb;
        add_dev_read(reads, file, t->offset + src_off, hb, d0 + dst_off, device_);
        add_dev_read(reads, file, t->offset + src_off + hb, hb, d1 + dst_off, dev1_);
        src_off += (uint64_t) sr * rb;
        dst_off += hb;
    }
    m0 = {reinterpret_cast<const uint16_t*>(d0), local_rows, K};
    m1 = {reinterpret_cast<const uint16_t*>(d1), local_rows, K};
    weight_bytes_ += local_bytes;
    return true;
}

bool Mistral5Model::bf16_ksplit_tp2(const std::string& name, int64_t rows, int64_t full_K, core::LoadPlan& reads,
                                    int file, Bf16& m0, Bf16& m1, std::string& err) {
    const int64_t half_K = full_K / 2;
    const TensorRef* t = pack_.find(name);
    if (!t || t->type != kTypeBF16 || (full_K % 4) != 0 || t->bytes != (uint64_t) rows * full_K * 2) {
        err = name + " is not tensor-mode K-shardable BF16";
        return false;
    }
    const uint64_t rb = (uint64_t) full_K * 2;
    const uint64_t local_bytes = (uint64_t) rows * half_K * 2;
    void* d0 = device_buf(local_bytes, 0);
    void* d1 = device_buf(local_bytes, 1);
    if (!d0 || !d1) {
        err = "out of device memory loading " + name;
        return false;
    }
    const uint64_t off = kshard_stage_.size();
    kshard_stage_.resize(off + t->bytes);
    ksplit_jobs_.push_back({off, d0, d1, rows, rb});
    (void) reads;
    (void) file;
    m0 = {static_cast<const uint16_t*>(d0), rows, half_K};
    m1 = {static_cast<const uint16_t*>(d1), rows, half_K};
    weight_bytes_ += local_bytes;
    return true;
}

bool Mistral5Model::sdsa_tp2(const std::string& b, core::LoadPlan& reads, int file, SdsaWeights& w0, SdsaWeights& w1,
                             std::string& err) {
    const Geometry& g = pack_.geo;
    const int64_t E = g.n_embd, qd = (int64_t) g.n_head * g.head_dim;
    const int64_t kw_rows = ((int64_t) g.idx_dim + g.idx_heads + 15) / 16 * 16;
    return mx8_qkv_tp2(b + "attn_qkv", qd, 2 * g.head_dim, E, reads, file, w0.qkv, w1.qkv, err) &&
           mx8_ksplit_tp2(b + "attn_out", E, qd, reads, file, w0.out, w1.out, err) &&
           mx8_rep_tp2(b + "idx_q", (int64_t) g.idx_heads * g.idx_dim, E, reads, file, w0.idx_q, w1.idx_q, err) &&
           bf16_rep_tp2(b + "idx_kw", kw_rows, E, reads, file, w0.idx_kw, w1.idx_kw, err) &&
           small_rep_tp2(b + "idx_q_norm", (uint64_t) E, reads, file, w0.q_norm, w1.q_norm, err) &&
           small_rep_tp2(b + "idx_q_norm_b", (uint64_t) E, reads, file, w0.q_norm_b, w1.q_norm_b, err) &&
           small_rep_tp2(b + "idx_k_norm", (uint64_t) g.idx_dim, reads, file, w0.k_norm, w1.k_norm, err) &&
           small_rep_tp2(b + "idx_k_norm_b", (uint64_t) g.idx_dim, reads, file, w0.k_norm_b, w1.k_norm_b, err);
}

bool Mistral5Model::moe_tp2(const std::string& b, int layer, core::LoadPlan& reads, int file, MoeWeights& w0,
                            MoeWeights& w1, std::string& err) {
    const Geometry& g = pack_.geo;
    const int64_t E = g.n_embd, LT = g.n_latent;
    w0.layer = w1.layer = layer;
    const TensorRef* up = pack_.find(b + "shexp_up");
    const int64_t sf = up && up->shape.size() == 2 ? (int64_t) up->shape[1] : 0;
    if (sf <= 0 || (sf % 256) != 0) {
        err = b + "shexp_up width is not divisible by 256 for gpu-mode tensor";
        return false;
    }
    return small_rep_tp2(b + "moe_norm", (uint64_t) E, reads, file, w0.norm, w1.norm, err) &&
           small_rep_tp2(b + "moe_router_bias", (uint64_t) g.n_expert, reads, file, w0.bias, w1.bias, err) &&
           small_rep_tp2(b + "moe_lat_norm", (uint64_t) LT, reads, file, w0.lat_norm, w1.lat_norm, err) &&
           bf16_rep_tp2(b + "moe_router", g.n_expert, E, reads, file, w0.router, w1.router, err) &&
           bf16_rep_tp2(b + "moe_lat_down", LT, E, reads, file, w0.lat_down, w1.lat_down, err) &&
           bf16_ksplit_tp2(b + "moe_lat_up", E, LT, reads, file, w0.lat_up, w1.lat_up, err) &&
           mx8_rows_tp2(b + "shexp_up", sf, E, {sf}, reads, file, w0.sh_up, w1.sh_up, err) &&
           mx8_ksplit_tp2(b + "shexp_down", E, sf, reads, file, w0.sh_down, w1.sh_down, err);
}

bool Mistral5Model::draft_vocab_tp2(std::string& err) {
    std::string path = draft_vocab_file();
    const bool given = !path.empty();
    if (path == "none") {
        err = "--gpu-mode tensor with MTP requires a subset draft vocabulary (omit --draft-vocab none)";
        return false;
    }
    if (!given) path = platform::install_root() + "/data/draft-vocab/mistral5-mtp.txt";
    const int V = (int) pack_.geo.n_vocab;
    std::vector<int32_t> ids;
    std::string note;
    if (const std::string e = spec::read_draft_vocab(path, given, V, V, 16, ids, note); !e.empty()) {
        err = "--draft-vocab " + path + ": " + e;
        return false;
    }
    if (ids.empty()) {
        err = "--gpu-mode tensor with MTP requires a valid draft vocabulary list (" + path + ")";
        return false;
    }
    ids.resize(ids.size() / 16 * 16);
    dbase_ = (int64_t) ids.size();
    dctx_.init(V, ids.data(), dbase_, kDraftCtxRows, kDraftCtxPromptRows);
    ids.resize((size_t) (dbase_ + kDraftCtxRows), ids.back());
    const int64_t n = (int64_t) ids.size(), K = pack_.geo.n_embd;
    // Shard the subset draft head and 2-bit screen across both cards:
    //   Rank 0: [0, n0) static base rows (multiple of 32 tiles)
    //   Rank 1: [n0, n) upper base rows plus kDraftCtxRows dynamic spare rows (local_at = at - n0)
    const int64_t n0 = std::min((dbase_ / 32) * 32, ((n / 2 + 31) / 32) * 32);
    const int64_t n1 = n - n0;
    const uint64_t w0_bytes = mx8_bytes(n0, K), w1_bytes = mx8_bytes(n1, K);
    const uint64_t m0_bytes = (uint64_t) n0 * 4, m1_bytes = (uint64_t) n1 * 4;
    auto* w0 = static_cast<uint8_t*>(device_buf(w0_bytes, 0));
    auto* m0 = static_cast<int32_t*>(device_buf(m0_bytes, 0));
    auto* w1 = static_cast<uint8_t*>(device_buf(w1_bytes, 1));
    auto* m1 = static_cast<int32_t*>(device_buf(m1_bytes, 1));
    dctx_ids_[1] = static_cast<int32_t*>(device_buf((uint64_t) kDraftCtxRows * 4, 1));
    bool cp0 = false, cp1 = false;
    if (w0 && m0 && w1 && m1 && dctx_ids_[1]) {
        tp_worker_->run_pair(
            [&] { cp0 = cudaMemcpy(m0, ids.data(), (size_t) m0_bytes, cudaMemcpyHostToDevice) == cudaSuccess; },
            [&] { cp1 = cudaMemcpy(m1, ids.data() + n0, (size_t) m1_bytes, cudaMemcpyHostToDevice) == cudaSuccess; });
    }
    if (!w0 || !m0 || !w1 || !m1 || !dctx_ids_[1] || !cp0 || !cp1 ||
        cudaHostAlloc((void**) &dctx_host_, (size_t) kDraftCtxRows * 4, cudaHostAllocPortable) != cudaSuccess) {
        cudaGetLastError();
        err = "out of memory for the tensor-mode sharded draft head";
        return false;
    }
    if (tp_link_ == bk::TpLink::Host) {
        dvocab_init_ids_ = ids;
        const size_t rb = (size_t) mx8_bytes(1, K);
        if (cudaHostAlloc((void**) &dctx_row_host_, (size_t) kDraftCtxRows * rb, cudaHostAllocPortable) != cudaSuccess) {
            cudaGetLastError();
            err = "cannot pin host staging for tensor-mode draft head updates";
            return false;
        }
    }
    dhead_[0] = {w0, n0, K};
    dhead_[1] = {w1, n1, K};
    dmap_[0] = m0;
    dmap_[1] = m1;
    basalt::log::info("basalt mistral5",
                      "tensor-mode sharded draft head: %lld + %lld of %d tokens across GPU %d/%d (%s, %.0f + %.0f MiB)",
                      (long long) n0, (long long) n1, V, device_, dev1_, path.c_str(),
                      (double) w0_bytes / 1048576.0, (double) w1_bytes / 1048576.0);
    return true;
}

bool Mistral5Model::upload_ksplit_tp2(std::string& err) {
    if (ksplit_jobs_.empty()) return true;
    const core::OnDevice on(device_);
    size_t max_half = 0;
    for (const KSplitJob& j : ksplit_jobs_)
        max_half = std::max(max_half, (size_t) j.rows * (size_t) (j.row_bytes / 2));
    uint8_t *h0 = nullptr, *h1 = nullptr;
    if (cudaHostAlloc((void**) &h0, max_half, cudaHostAllocPortable) != cudaSuccess ||
        cudaHostAlloc((void**) &h1, max_half, cudaHostAllocPortable) != cudaSuccess) {
        cudaGetLastError();
        if (h0) cudaFreeHost(h0);
        if (h1) cudaFreeHost(h1);
        err = "cannot pin staging buffer for tensor-mode K-split weight upload";
        return false;
    }
    cudaStream_t st0 = nullptr, st1 = nullptr;
    bool ok0 = cudaStreamCreateWithFlags(&st0, cudaStreamNonBlocking) == cudaSuccess;
    bool ok1 = false;
    tp_worker_->run([&] { ok1 = cudaStreamCreateWithFlags(&st1, cudaStreamNonBlocking) == cudaSuccess; });
    bool ok = ok0 && ok1;
    for (const KSplitJob& j : ksplit_jobs_) {
        if (!ok) break;
        const size_t half = (size_t) (j.row_bytes / 2);
        const size_t total_half = (size_t) j.rows * half;
        const uint8_t* src = kshard_stage_.data() + j.stage_off;
        for (int64_t r = 0; r < j.rows; ++r) {
            const uint8_t* row = src + (size_t) r * (size_t) j.row_bytes;
            std::memcpy(h0 + (size_t) r * half, row, half);
            std::memcpy(h1 + (size_t) r * half, row + half, half);
        }
        bool e0 = false, e1 = false;
        tp_worker_->run_pair(
            [&] {
                e0 = cudaMemcpyAsync(j.dst0, h0, total_half, cudaMemcpyHostToDevice, st0) == cudaSuccess &&
                     cudaStreamSynchronize(st0) == cudaSuccess;
            },
            [&] {
                e1 = cudaMemcpyAsync(j.dst1, h1, total_half, cudaMemcpyHostToDevice, st1) == cudaSuccess &&
                     cudaStreamSynchronize(st1) == cudaSuccess;
            });
        ok = e0 && e1;
    }
    if (st0) cudaStreamDestroy(st0);
    if (st1) tp_worker_->run([&] { cudaStreamDestroy(st1); });
    cudaFreeHost(h0);
    cudaFreeHost(h1);
    kshard_stage_.clear();
    kshard_stage_.shrink_to_fit();
    ksplit_jobs_.clear();
    if (!ok) {
        err = std::string("tensor-mode K-split weight upload failed: ") + cudaGetErrorString(cudaGetLastError());
        return false;
    }
    return true;
}

model::Result Mistral5Model::plan_tp2(const model::LoadRequest& req, core::LoadPlan& reads, int file) {
    auto fail = [&](const std::string& e) { return model::Result{model::Status::Error, "mistral5: " + e}; };
    std::string err;
    const Geometry& g = pack_.geo;
    if (req.gpus.cards.size() != 2) return fail("--gpu-mode tensor requires exactly 2 GPUs");
    if (req.sessions > basalt::kernels::kWindowSegsMax)
        return fail("--max-running " + std::to_string(req.sessions) + " exceeds maximum " +
                    std::to_string(basalt::kernels::kWindowSegsMax));
    slots_ = std::max(1, req.sessions);
    if (req.vision) {
        if (!g.vision) return fail("--vision: the pack has no image encoder");
        if (!vis_.stage(pack_, fd_, err)) return fail("vision: " + err);
        basalt::log::info("basalt mistral5",
                          "image encoder (tp2): %.2f GiB staged in page-locked RAM, a picture takes %.2f GiB of GPU 0 while read",
                          (double) vis_.weights_bytes() / (double) kGiB, (double) vis_.region_bytes() / (double) kGiB);
    }
    const int64_t want = req.max_context > 0 ? req.max_context : kDefaultContext;
    if (want < 1024 || (g.context_length > 0 && want > g.context_length))
        return fail("--max-context " + std::to_string(want) + " is outside 1,024 .. " + std::to_string(g.context_length));
    if (req.kv_floor != 0) return fail("--kv-pool N|full is not supported with mistral5");
    if ((g.gdp.heads % 2) != 0 || (g.n_head % 2) != 0 || (g.n_ff % 256) != 0 || (g.n_vocab % 256) != 0 ||
        (g.gdp.out_cols() % 256) != 0 || ((g.n_head * g.head_dim) % 256) != 0 || (g.n_latent % 4) != 0)
        return fail("pack geometry is not divisible for gpu-mode tensor");

    dev1_ = req.gpus.cards[1].device;
    if (dev1_ == device_) return fail("--gpu-mode tensor requires two distinct CUDA devices");
    tp2_ = true;
    local_geo_ = g;
    local_geo_.gdp.heads = g.gdp.heads / 2;
    local_geo_.n_head = g.n_head / 2;
    local_geo_.n_ff = g.n_ff / 2;

    // Start Rank 1 worker thread BEFORE querying VRAM so dev1's CUDA context (~350-450 MiB) is materialized first.
    tp_worker_ = std::make_unique<TpWorker>();
    if (!tp_worker_->start_thread(dev1_, err)) return fail(err);
    if (!bk::tp_link_choose(device_, dev1_, tensor_link_mode(), tp_link_, err)) return fail(err);

    // Allocate decode (and MTP) TpSync pairs up front so their mailboxes are accounted for in free VRAM.
    // Decode max_f32_elems = 131072 (>= 65536 enables head top-k inbox; holds up to 32 rows x (3072 + 768) = 122880 floats).
    // Side-stream latent AR sync (tp_lat_) holds up to 32 rows x 768 = 24576 floats (128 KiB/card).
    const int64_t dec_elems = slots_ > 1 ? 524288 : 131072;
    const int64_t lat_elems = slots_ > 1 ? 131072 : 32768;
    if (!bk::tp_sync_alloc(tp_dec_, device_, dev1_, dec_elems, 0, tp_link_, err)) return fail(err);
    if (!bk::tp_sync_alloc(tp_lat_, device_, dev1_, lat_elems, 0, tp_link_, err)) return fail(err);
    const bool want_mtp = g.mtp_layers > 0 && req.spec >= 2;
    const int64_t mtp_elems = slots_ > 1 ? 131072 : 4096;
    if (want_mtp && !bk::tp_sync_alloc(tp_mtp_, device_, dev1_, mtp_elems, 0, tp_link_, err)) return fail(err);

    const int64_t E = g.n_embd, V = g.n_vocab;
    // Token embedding MUST reside in portable mapped host RAM so both GPUs read it directly.
    {
        const TensorRef* t = pack_.find("token_embd");
        if (!t || t->type != kTypeBF16 || t->bytes != (uint64_t) V * E * 2)
            return fail("token_embd is not BF16 [n_vocab][n_embd]");
        core::LoadItem it;
        it.file = file;
        it.off = t->offset;
        it.bytes = t->bytes;
        core::MappedTable embd;
        if (!core::alloc_mapped_or_vram(t->bytes, it, "basalt mistral5", "the token embedding",
                                        [&](uint64_t) -> void* { return nullptr; }, embd, err) ||
            !embd.host)
            return fail("gpu-mode tensor requires page-locked mapped host RAM for token_embd (" + err + ")");
        embd_host_ = static_cast<uint16_t*>(embd.host);
        embd_dev_ = static_cast<uint16_t*>(embd.dev);
        reads.add(it);
    }

    // Track output head file offset for TpLink::Host draft-row fallback.
    if (const TensorRef* ht = pack_.find("output")) head_file_off_ = ht->offset;

    // Collect K-split staging records alongside file reads; finalize host LoadItems after kshard_stage_ stops growing.
    struct PendingKRead {
        uint64_t file_off = 0;
        uint64_t stage_off = 0;
        uint64_t bytes = 0;
    };
    std::vector<PendingKRead> kreads;
    auto record_kread = [&](const std::string& name, size_t prev_jobs) {
        if (ksplit_jobs_.size() == prev_jobs) return;
        const TensorRef* t = pack_.find(name);
        const KSplitJob& j = ksplit_jobs_.back();
        kreads.push_back({t->offset, j.stage_off, t->bytes});
    };

    // bk::tp_head_striped(V): 128-row blocks alternate between the cards (sections of 256 rows, 128 to each)
    if (!mx8_rows_tp2("output", V, E, std::vector<int64_t>(V % 256 ? 1 : V / 256, V % 256 ? V : 256), reads, file,
                      head_[0], head_[1], err) ||
        !small_rep_tp2("output_norm", (uint64_t) E, reads, file, output_norm_[0], output_norm_[1], err) ||
        !small_rep_tp2("readout", kStreams, reads, file, readout_[0], readout_[1], err))
        return fail(err);

    const GdpShape& gs = g.gdp;
    int n_gdp = 0, n_sdsa = 0;
    blocks_[0].assign(g.blocks.size(), BlockWeights{});
    blocks_[1].assign(g.blocks.size(), BlockWeights{});
    for (size_t i = 0; i < g.blocks.size(); ++i) {
        BlockWeights& w0 = blocks_[0][i];
        BlockWeights& w1 = blocks_[1][i];
        w0.b = w1.b = g.blocks[i];
        const std::string b = "blk." + std::to_string(w0.b.layer) + ".";
        if (w0.b.kind == Kind::Mlp) {
            const size_t jn = ksplit_jobs_.size();
            if (!small_rep_tp2(b + "ffn_norm", (uint64_t) E, reads, file, w0.ffn_norm, w1.ffn_norm, err) ||
                !ports_rep_tp2(b, "ffn", reads, file, w0.ffn, w1.ffn, err) ||
                !mx8_rows_tp2(b + "ffn_up", g.n_ff, E, {g.n_ff}, reads, file, w0.up, w1.up, err) ||
                !mx8_ksplit_tp2(b + "ffn_down", E, g.n_ff, reads, file, w0.down, w1.down, err))
                return fail(err);
            record_kread(b + "ffn_down", jn);
            continue;
        }
        if (!small_rep_tp2(b + "attn_norm", (uint64_t) E, reads, file, w0.attn_norm, w1.attn_norm, err) ||
            !ports_rep_tp2(b, "attn", reads, file, w0.attn, w1.attn, err))
            return fail(err);
        if (w0.b.kind == Kind::Gdp) {
            w0.state = w1.state = n_gdp++;
            GdpWeights &d0 = w0.gdp, &d1 = w1.gdp;
            const int64_t in_rows = gs.conv_cols() + gs.out_cols();
            const std::vector<int64_t> in_secs = {gs.q_cols(), gs.k_cols(), gs.v_cols(), gs.out_cols()};
            const std::vector<int64_t> ab_secs = {gs.heads, (int64_t) gs.heads * gs.n};
            const std::vector<uint64_t> conv_secs = {(uint64_t) gs.q_cols() * gs.conv,
                                                     (uint64_t) gs.k_cols() * gs.conv,
                                                     (uint64_t) gs.v_cols() * gs.conv};
            const size_t jn = ksplit_jobs_.size();
            if (!mx8_rows_tp2(b + "gdp_in", in_rows, E, in_secs, reads, file, d0.in, d1.in, err) ||
                !mx8_ksplit_tp2(b + "gdp_out", E, gs.out_cols(), reads, file, d0.out, d1.out, err) ||
                !bf16_rows_tp2(b + "gdp_ab", (int64_t) gs.heads * (1 + gs.n), E, ab_secs, reads, file, d0.ab, d1.ab, err) ||
                !small_split_tp2(b + "gdp_conv", conv_secs, reads, file, d0.conv, d1.conv, err) ||
                !small_split_tp2(b + "gdp_a_log", {(uint64_t) gs.heads}, reads, file, d0.a_log, d1.a_log, err) ||
                !small_split_tp2(b + "gdp_dt_bias", {(uint64_t) gs.heads}, reads, file, d0.dt_bias, d1.dt_bias, err) ||
                !small_split_tp2(b + "gdp_norm", {(uint64_t) gs.out_cols()}, reads, file, d0.norm, d1.norm, err))
                return fail(err);
            record_kread(b + "gdp_out", jn);
        } else {
            w0.state = w1.state = n_sdsa++;
            const size_t jn = ksplit_jobs_.size();
            if (!sdsa_tp2(b, reads, file, w0.sdsa, w1.sdsa, err)) return fail(err);
            record_kread(b + "attn_out", jn);
        }
        if (w0.b.moe >= 0) {
            const size_t jn = ksplit_jobs_.size();
            if (!small_rep_tp2(b + "ffn_norm", (uint64_t) E, reads, file, w0.ffn_norm, w1.ffn_norm, err) ||
                !ports_rep_tp2(b, "ffn", reads, file, w0.ffn, w1.ffn, err) ||
                !small_rep_tp2(b + "moe_read", kStreams, reads, file, w0.moe.read, w1.moe.read, err) ||
                !moe_tp2(b, w0.b.moe, reads, file, w0.moe, w1.moe, err))
                return fail(err);
            if (ksplit_jobs_.size() == jn + 2) {
                const TensorRef* lu = pack_.find(b + "moe_lat_up");
                const TensorRef* sd = pack_.find(b + "shexp_down");
                kreads.push_back({lu->offset, ksplit_jobs_[jn].stage_off, lu->bytes});
                kreads.push_back({sd->offset, ksplit_jobs_[jn + 1].stage_off, sd->bytes});
            }
        }
    }

    if (want_mtp) {
        MtpWeights &m0 = mtp_w_[0], &m1 = mtp_w_[1];
        const std::string b = "mtp.";
        const size_t jn0 = ksplit_jobs_.size();
        if (!small_rep_tp2(b + "enorm", (uint64_t) E, reads, file, m0.enorm, m1.enorm, err) ||
            !small_rep_tp2(b + "hnorm", (uint64_t) E, reads, file, m0.hnorm, m1.hnorm, err) ||
            !small_rep_tp2(b + "norm", (uint64_t) E, reads, file, m0.norm, m1.norm, err) ||
            !small_rep_tp2(b + "attn_norm", (uint64_t) E, reads, file, m0.attn_norm, m1.attn_norm, err) ||
            !small_rep_tp2(b + "ffn_norm", (uint64_t) E, reads, file, m0.ffn_norm, m1.ffn_norm, err) ||
            !mx8_rep_tp2(b + "eh_proj", E, 2 * E, reads, file, m0.eh, m1.eh, err) ||
            !sdsa_tp2(b, reads, file, m0.sdsa, m1.sdsa, err))
            return fail(err);
        record_kread(b + "attn_out", jn0);
        const size_t jn1 = ksplit_jobs_.size();
        if (!moe_tp2(b, g.n_moe, reads, file, m0.moe, m1.moe, err)) return fail(err);
        if (ksplit_jobs_.size() == jn1 + 2) {
            const TensorRef* lu = pack_.find(b + "moe_lat_up");
            const TensorRef* sd = pack_.find(b + "shexp_down");
            kreads.push_back({lu->offset, ksplit_jobs_[jn1].stage_off, lu->bytes});
            kreads.push_back({sd->offset, ksplit_jobs_[jn1 + 1].stage_off, sd->bytes});
        }
        mtp_ = true;
        drafts_ = std::min({req.spec - 1, g.mtp_depth, kMaxDrafts});
        if (!draft_vocab_tp2(err)) return fail(err);
        const size_t sb0 = bk::mx_screen_bytes((int) E, dhead_[0].rows);
        const size_t sb1 = bk::mx_screen_bytes((int) E, dhead_[1].rows);
        if (!bk::mx_screen_supported((int) E) ||
            !(head_screen_[0] = static_cast<uint8_t*>(device_buf(sb0, 0))) ||
            !(head_screen_[1] = static_cast<uint8_t*>(device_buf(sb1, 1))))
            return fail("tensor-mode sharded draft head 2-bit screen out of VRAM");
    }

    // one slot: its verification window (kSoloRows drafting kMaxDrafts) sizes the head's rows
    if (req.kv_resident < 0) return fail("--kv-resident must be >= 0");
    const Sizing sz = size_start(g, kv_, mtp_, drafts_, want, req, pack_.experts, 0);
    slots_ = std::max(1, req.sessions);
    batch_rows_ = 0;
    verify_rows_ = sz.verify_rows;
    resident_ = sz.resident;
    if (resident_ < want) {
        const uint64_t kv_bytes = g.sdsa_layers() * kv_row_bytes(kv_) + (mtp_ ? kv_row_bytes(KvFmt::Bf16) : 0);
        basalt::log::info("basalt mistral5", "KV streaming (tensor): first %lld positions on card, %.2f MiB per shared mapped page",
                          (long long) resident_, (double) (kv_bytes * kKvPage) / 1048576.0);
    }
    // the main head's 2-bit verify proxy, split as the head is
    const bool want_vhead = bk::mx_vhead_supported((int) E, (int) head_[0].rows, verify_rows_) &&
                            bk::mx_vhead_supported((int) E, (int) head_[1].rows, verify_rows_);
    if (want_vhead) {
        const size_t vb0 = bk::mx_vproxy_bytes((int) E, head_[0].rows);
        const size_t vb1 = bk::mx_vproxy_bytes((int) E, head_[1].rows);
        vproxy_[0] = static_cast<uint8_t*>(device_buf(vb0, 0));
        vproxy_[1] = static_cast<uint8_t*>(device_buf(vb1, 1));
        if (!vproxy_[0] || !vproxy_[1]) {
            if (vproxy_[0] && !dev_[0].empty() && dev_[0].back() == vproxy_[0]) { cudaFree(vproxy_[0]); dev_[0].pop_back(); }
            if (vproxy_[1] && !dev_[1].empty() && dev_[1].back() == vproxy_[1]) {
                tp_worker_->run([p = vproxy_[1]] { cudaFree(p); }); dev_[1].pop_back();
            }
            vproxy_[0] = vproxy_[1] = nullptr;
            basalt::log::warn("basalt mistral5", "tensor-mode mx_vhead proxy skipped (insufficient VRAM)");
        } else {
            basalt::log::info("basalt mistral5", "tensor-mode sharded mx_vhead proxy: %.0f + %.0f MiB across GPU %d/%d",
                              (double) vb0 / 1048576.0, (double) vb1 / 1048576.0, device_, dev1_);
        }
    }

    // Queue all K-split host reads now that kshard_stage_ has its final stable address.
    if (!kreads.empty()) {
        reads.planned_ram_bytes += kshard_stage_.size();
        for (const PendingKRead& kr : kreads) {
            core::LoadItem it;
            it.file = file;
            it.off = kr.file_off;
            it.bytes = kr.bytes;
            it.host = kshard_stage_.data() + kr.stage_off;
            it.part = "tp2 k-split weights";
            reads.add(it);
        }
        reads.after_reads([this](std::string& e) { return upload_ksplit_tp2(e); });
    }

    for (const ExpertLayer& el : pack_.experts)
        if (el.blob_bytes != (uint64_t) g.n_ff_exp * (g.n_latent / 32) * 17 + (uint64_t) g.n_latent * (g.n_ff_exp / 32) * 17)
            return fail("experts.layout: a blob is not an MXFP4 [up | down] expert of the geometry");

    size_t free0 = 0, total0 = 0, free1 = 0, total1 = 0;
    core::gpu_mem_info(&free0, &total0);
    tp_worker_->run([&] { core::gpu_mem_info(&free1, &total1); });

    const int def_reserve = models::default_vram_reserve_mib(models::kMistral5Reserve, 2);
    const program::VramReserve reserve =
        program::resolve_vram_reserve(req.vram_reserve_given, req.vram_reserve_mib, def_reserve, 0);
    program::log_vram_reserve("basalt mistral5", reserve);
    reserve_mib_ = reserve.mib;

    batch_rows_ = slots_ > 1 ? std::max(kRows, model::batch_window_rows(slots_, drafts_ + 1, kBatchCap)) : 0;
    // KV pool on each rank: index keys + resident K/V prefix + halved GDP states (logits outside VMM).
    const uint64_t kv_bytes = g.sdsa_layers() * kv_row_bytes(kv_) + (mtp_ ? kv_row_bytes(KvFmt::Bf16) : 0);
    const int64_t offload = std::max<int64_t>(0, want - resident_);
    const uint64_t cells = cell_bytes(local_geo_, kv_, mtp_) * (uint64_t) want - kv_bytes * (uint64_t) offload + (4ull << 20);
    const uint64_t tail_cache = resident_ < want ? kv_tail_cache_bytes(g.sdsa_layers(), kv_, mtp_) : 0;
    const uint64_t slot_fixed = tp_slot_bytes(local_geo_, mtp_, verify_rows_) * (uint64_t) slots_;
    kv_pool_[0].pool.set_budget(cells + slot_fixed + (4ull << 20));
    kv_pool_[1].pool.set_budget(cells + slot_fixed + (4ull << 20));
    const uint64_t logits_r0 = (uint64_t) slots_ * (uint64_t) verify_rows_ * (uint64_t) (V % 256 ? V : V + V / 2) * 4;
    const uint64_t logits_r1 = (uint64_t) slots_ * (uint64_t) verify_rows_ * (uint64_t) (V / 2) * 4;
    const uint64_t batch_r0_extra = (batch_rows_ > 0 && bk::tp_head_striped(V)) ? (uint64_t) batch_rows_ * (uint64_t) (V / 2) * 4 : 0;
    const uint64_t scratch_b0 = batch_bytes(local_geo_, batch_rows_, verify_rows_, want, /*need_lp=*/true, /*need_draft_screen=*/true,
                                            /*need_draft_logits=*/false) + batch_r0_extra;
    const uint64_t scratch_b1 = batch_bytes(local_geo_, batch_rows_, verify_rows_, want, /*need_lp=*/false, /*need_draft_screen=*/true,
                                            /*need_draft_logits=*/false);
    const uint64_t vhead_scr_b = (vproxy_[0] && vproxy_[1]) ? (uint64_t) bk::mx_vhead_scratch_bytes() * (uint64_t) slots_ : 0;
    const uint64_t need0 = cells + slot_fixed + tail_cache + logits_r0 + scratch_b0 + vhead_scr_b + kModuleRoom;
    const uint64_t need1 = cells + slot_fixed + tail_cache + logits_r1 + scratch_b1 + vhead_scr_b + kModuleRoom;

    if (need0 + (uint64_t) reserve.mib * kMiB > free0 || need1 + (uint64_t) reserve.mib * kMiB > free1) {
        return {model::Status::Error,
                core::refuse_settings("--max-context " + std::to_string(want) + " needs " + std::to_string(need0 >> 20) +
                                      "/" + std::to_string(need1 >> 20) + " MiB on GPU " + std::to_string(device_) + "/" +
                                      std::to_string(dev1_) + " (" + std::to_string(free0 >> 20) + "/" +
                                      std::to_string(free1 >> 20) + " MiB free)")};
    }
    ctx_ = want;

    uint64_t slot = 0;
    for (const ExpertLayer& el : pack_.experts) slot = std::max(slot, (el.blob_bytes + 255) / 256 * 256);
    stage_slot_ = slot;
    stage_experts_ = g.n_expert;

    TpExpertStore::Config ecfg;
    ecfg.dev0 = device_;
    ecfg.dev1 = dev1_;
    ecfg.n_layers = (int) pack_.experts.size();
    ecfg.n_moe = g.n_moe;
    ecfg.n_expert = g.n_expert;
    ecfg.top_k = g.n_used;
    ecfg.n_latent = g.n_latent;
    ecfg.n_ff_exp = g.n_ff_exp; ecfg.clamp = g.clamp;
    ecfg.window_rows = window_rows(); ecfg.slot_bytes = slot;
    ecfg.fd = fd_; ecfg.path = req.paths.front();
    ecfg.experts_range = pack_.experts_range; ecfg.layers = pack_.experts;
    ecfg.expert_profile = req.expert_profile;
    ecfg.pool_workers = req.pool_workers; ecfg.pool_affinity = req.pool_affinity;
    ecfg.pool_affinity_given = req.pool_affinity_given;
    ecfg.vram_reserve_mib = reserve_mib_; ecfg.expert_cache = req.expert_cache;
    ecfg.diag_tier_vram = req.diag_tier_vram; ecfg.resident_budget = req.resident_budget;
    ecfg.host_staging = TpPromptPath::host_bytes(verify_rows_) + sz.host_tail;
    ecfg.diag_tier_frozen = req.diag_tier_frozen;
    // Automatic copies use the unbacked KV tail when fully resident; Session::ensure_tp2 lends it back.
    uint64_t lendable = 0;
    if (resident_ == want && want > kDefaultContext && req.expert_cache <= 0 && !req.resident_budget &&
        !req.diag_tier_frozen && req.diag_tier_vram < 0 && req.diag_tier_ram < 0)
        lendable = cell_bytes(local_geo_, kv_, mtp_) * (uint64_t) (want - kDefaultContext);
    ecfg.need_r0 = need0 - lendable;
    ecfg.need_r1 = need1 - lendable;
    ecfg.layer_weights = tp_layer_slot_weights(ecfg.n_layers);
    if (g.mtp_layers > 0 && ecfg.n_layers == g.n_moe) {
        ecfg.profile_layers = g.n_moe + 1;
        ecfg.profile_layer_lo = 0;
    }

    // Shared portable tail pages grow after load; leave their RAM free when checking RAM fit.
    reads.planned_ram_bytes += sz.host_tail;
    tp_experts_ = std::make_unique<TpExpertStore>();
    if (!tp_experts_->open(ecfg, *tp_worker_, reads, err)) return fail(err);

    basalt::log::info("basalt mistral5",
                      "gpu-mode tensor (GPU %d + GPU %d, link %s): %.2f GiB dense/card, experts %.2f + %.2f GiB on cards (%lld + %lld slots), "
                      "%.2f GiB in RAM, embedding %.2f GiB in RAM; context %lld, %s KV%s",
                      device_, dev1_, bk::tp_link_name(tp_link_), (double) weight_bytes_ / (double) kGiB,
                      (double) tp_experts_->gpu_bytes(0) / (double) kGiB, (double) tp_experts_->gpu_bytes(1) / (double) kGiB,
                      (long long) tp_experts_->gpu_slots(0), (long long) tp_experts_->gpu_slots(1),
                      (double) tp_experts_->ram_bytes() / (double) kGiB, (double) V * E * 2 / (double) kGiB,
                      (long long) ctx_, kv_name(kv_),
                      mtp_ ? (", MTP drafts " + std::to_string(drafts_)).c_str() : "");
    return {};
}

bool Mistral5Model::shared_init_tp2(std::string& err) {
    bool ok0 = false, ok1 = false;
    std::string e0, e1;
    auto init_rank = [&](int r, std::string& er) -> bool {
        int prio_lo = 0, prio_hi = 0;
        cudaDeviceGetStreamPriorityRange(&prio_lo, &prio_hi);
        if (cudaStreamCreateWithFlags(&stream_[r], cudaStreamNonBlocking) != cudaSuccess ||
            cudaStreamCreateWithPriority(&side_[r], cudaStreamNonBlocking, prio_hi) != cudaSuccess ||
            cudaEventCreateWithFlags(&fork_ev_[r], cudaEventDisableTiming) != cudaSuccess ||
            cudaEventCreateWithFlags(&join_ev_[r], cudaEventDisableTiming) != cudaSuccess) {
            er = "cannot create streams/events on GPU " + std::to_string(device(r));
            return false;
        }
        batch_[r] = std::make_unique<BatchScratch>();
        bk::moe_plan_warm(pack_.geo.n_expert);
        if (!batch_init(*batch_[r], local_geo_, batch_rows_, verify_rows_, ctx_, slots_, mtp_, er, /*need_lp=*/r == 0,
                        /*need_draft_screen=*/true, /*need_draft_logits=*/false))
            return false;
        if (batch_rows_ > 0) {
            bool bok = true;
            batch_[r]->keep0_d = (int32_t*) core::device_take(batch_[r]->bufs, sizeof(int32_t), bok);
            if (bok) cudaMemset(batch_[r]->keep0_d, 0, sizeof(int32_t));
            if (r == 0 && bok && bk::tp_head_striped(pack_.geo.n_vocab))
                batch_[0]->r0_logits = (float*) core::device_take(batch_[0]->bufs, (size_t) batch_rows_ * (size_t) head_[0].rows * 4, bok);
            if (!bok) { er = "out of device memory for tensor-mode batch logits"; return false; }
        }
        return true;
    };
    tp_worker_->run_pair([&] { ok0 = init_rank(0, e0); }, [&] { ok1 = init_rank(1, e1); });
    if (!ok0 || !ok1) {
        err = !ok0 ? e0 : e1;
        return false;
    }
    if (batch_rows_ > 0 && tp_link_ != bk::TpLink::P2P) {
        const size_t hb = (size_t) batch_rows_ * (size_t) head_[1].rows * 4;
        if (cudaHostAlloc((void**) &batch_[0]->r1_logits_host, hb, cudaHostAllocMapped | cudaHostAllocPortable) != cudaSuccess ||
            cudaHostGetDevicePointer((void**) &batch_[0]->r1_logits_dev0, batch_[0]->r1_logits_host, 0) != cudaSuccess) {
            err = "cannot map host buffer for tensor-mode batch logits";
            return false;
        }
        bool dp1 = false;
        tp_worker_->run([&] { dp1 = cudaHostGetDevicePointer((void**) &batch_[0]->r1_logits_dev1, batch_[0]->r1_logits_host, 0) == cudaSuccess; });
        if (!dp1) {
            err = "cannot map rank 1 host pointer for tensor-mode batch logits";
            return false;
        }
    }
    tp_prompt_ = std::make_unique<TpPromptPath>(*this);
    return tp_prompt_->init(err);
}

model::Result Mistral5Model::attach_tp2(std::vector<std::unique_ptr<model::ModelSession>>& sessions) {
    std::string err;
    if (!tp_experts_->attach(*tp_worker_, err)) return {model::Status::Error, "mistral5: " + err};

    // Gather BOTH ranks' sharded draft head rows from vocab-sharded head_[0] & head_[1] in parallel.
    if (dmap_[0] && dmap_[1]) {
        const int64_t rb = (int64_t) mx8_bytes(1, pack_.geo.n_embd);
        if (tp_link_ == bk::TpLink::P2P) {
            bool g0 = false, g1 = false;
            auto gather = [&](int r, bool& ok) {
                gather_rows_tp2(head_[0].w, head_[1].w, head_[0].rows, rb, dmap_[r], dhead_[r].rows,
                                const_cast<uint8_t*>(dhead_[r].w), nullptr, bk::tp_head_striped(pack_.geo.n_vocab));
                ok = cudaDeviceSynchronize() == cudaSuccess;
            };
            tp_worker_->run_pair([&] { gather(0, g0); }, [&] { gather(1, g1); });
            if (!g0 || !g1) return {model::Status::Error, "mistral5: tensor-mode sharded draft head gather failed"};
        } else {
            const int64_t n0 = dhead_[0].rows, n1 = dhead_[1].rows, n = n0 + n1;
            std::vector<uint8_t> tmp((size_t) n * (size_t) rb);
            for (int64_t i = 0; i < n; ++i) {
                const uint64_t id = (uint64_t) dvocab_init_ids_[(size_t) i];
                if (!platform::pread_all(fd_, tmp.data() + (size_t) i * (size_t) rb, (uint64_t) rb,
                                         head_file_off_ + id * (uint64_t) rb))
                    return {model::Status::Error, "mistral5: pread of tensor-mode draft head row failed"};
            }
            dvocab_init_ids_.clear();
            dvocab_init_ids_.shrink_to_fit();
            bool u0 = false, u1 = false;
            tp_worker_->run_pair(
                [&] { u0 = cudaMemcpy(const_cast<uint8_t*>(dhead_[0].w), tmp.data(), (size_t) n0 * (size_t) rb, cudaMemcpyHostToDevice) == cudaSuccess; },
                [&] { u1 = cudaMemcpy(const_cast<uint8_t*>(dhead_[1].w), tmp.data() + (size_t) n0 * (size_t) rb, (size_t) n1 * (size_t) rb, cudaMemcpyHostToDevice) == cudaSuccess; });
            if (!u0 || !u1) return {model::Status::Error, "mistral5: tensor-mode host sharded draft head upload failed"};
        }
    }

    if (head_screen_[0] && head_screen_[1]) {
        bool p0 = false, p1 = false;
        tp_worker_->run_pair(
            [&] {
                bk::mx_screen_pack(draft_head(0).w, (int) pack_.geo.n_embd, draft_head(0).rows, head_screen_[0], nullptr);
                p0 = cudaDeviceSynchronize() == cudaSuccess;
            },
            [&] {
                bk::mx_screen_pack(draft_head(1).w, (int) pack_.geo.n_embd, draft_head(1).rows, head_screen_[1], nullptr);
                p1 = cudaDeviceSynchronize() == cudaSuccess;
            });
        if (!p0 || !p1) return {model::Status::Error, "mistral5: tensor-mode sharded draft head 2-bit screen pack failed"};
    }
    if (vproxy_[0] && vproxy_[1]) {
        bool p0 = false, p1 = false;
        tp_worker_->run_pair(
            [&] { bk::mx_vproxy_pack(head_[0].w, (int) pack_.geo.n_embd, head_[0].rows, vproxy_[0], nullptr); p0 = cudaDeviceSynchronize() == cudaSuccess; },
            [&] { bk::mx_vproxy_pack(head_[1].w, (int) pack_.geo.n_embd, head_[1].rows, vproxy_[1], nullptr); p1 = cudaDeviceSynchronize() == cudaSuccess; });
        if (!p0 || !p1) return {model::Status::Error, "mistral5: tensor-mode sharded mx_vhead proxy pack failed"};
    }
    bool dp0 = false, dp1 = false; std::string de0, de1;
    tp_worker_->run_pair([&] { dp0 = pack_paired_downs(0, de0); }, [&] { dp1 = pack_paired_downs(1, de1); });
    if (!dp0 || !dp1) return {model::Status::Error, "mistral5: " + (!dp0 ? de0 : de1)};

    if (!shared_init_tp2(err)) return {model::Status::Error, "mistral5: " + err};
    for (int i = 0; i < slots_; ++i) {
        auto s = make_session(*this, err);
        if (!s) return {model::Status::Error, "mistral5: " + err};
        sessions.push_back(std::move(s));
    }
    for (auto& s : sessions)
        if (model::Result r = s->prepare(); !r.ok()) return r;
    return {};
}

// All dynamic spare rows live on Rank 1 ([n0..n)); updates enqueue on stream_[1] before draft_chain launches.
void Mistral5Model::draft_ctx_tp2(const int32_t* prompt, int64_t n, int32_t pick) {
    if (!dctx_.on() || !head_screen_[1]) return;
    const std::lock_guard<std::mutex> lock(dctx_mu_);
    if (prompt) dctx_.prompt(prompt, n);
    if (pick >= 0) dctx_.note(pick);
    const int64_t at = dbase_ + dctx_.rows();
    const std::vector<int32_t> ids = dctx_.take(prompt ? 1 : kDraftCtxMin, 1);
    if (ids.empty()) return;
    const int64_t k = (int64_t) ids.size(), off = at - dbase_;
    const int64_t local_at = at - dhead_[0].rows;
    const int64_t rb = (int64_t) mx8_bytes(1, pack_.geo.n_embd);
    std::copy(ids.begin(), ids.end(), dctx_host_ + off);

    if (tp_link_ == bk::TpLink::P2P) {
        tp_worker_->run([&] {
            const cudaStream_t s = stream_[1];
            cudaMemcpyAsync(dctx_ids_[1] + off, dctx_host_ + off, (size_t) k * 4, cudaMemcpyHostToDevice, s);
            gather_rows_tp2(head_[0].w, head_[1].w, head_[0].rows, rb, dctx_ids_[1] + off, k,
                            const_cast<uint8_t*>(dhead_[1].w) + local_at * rb, s, bk::tp_head_striped(pack_.geo.n_vocab));
            bk::mx_screen_pack_rows(dhead_[1].w, (int) pack_.geo.n_embd, dhead_[1].rows, local_at, k, head_screen_[1], s);
            cudaMemcpyAsync(dmap_[1] + local_at, dctx_ids_[1] + off, (size_t) k * 4, cudaMemcpyDeviceToDevice, s);
        });
    } else {
        uint8_t* stage = dctx_row_host_ + off * rb;
        for (int64_t i = 0; i < k; ++i) {
            const uint64_t id = (uint64_t) ids[(size_t) i];
            if (!platform::pread_all(fd_, stage + i * rb, (uint64_t) rb, head_file_off_ + id * (uint64_t) rb)) {
                basalt::log::error("basalt mistral5", "tensor-mode draft_ctx: pread failed for token %lld", (long long) id);
                return;
            }
        }
        tp_worker_->run([&] {
            const cudaStream_t s = stream_[1];
            cudaMemcpyAsync(dctx_ids_[1] + off, dctx_host_ + off, (size_t) k * 4, cudaMemcpyHostToDevice, s);
            cudaMemcpyAsync(const_cast<uint8_t*>(dhead_[1].w) + local_at * rb, stage, (size_t) k * (size_t) rb,
                            cudaMemcpyHostToDevice, s);
            bk::mx_screen_pack_rows(dhead_[1].w, (int) pack_.geo.n_embd, dhead_[1].rows, local_at, k, head_screen_[1], s);
            cudaMemcpyAsync(dmap_[1] + local_at, dctx_ids_[1] + off, (size_t) k * 4, cudaMemcpyDeviceToDevice, s);
        });
    }
}

}  // namespace basalt::models::mistral5
