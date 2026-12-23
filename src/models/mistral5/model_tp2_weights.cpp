#include "models/mistral5/model.hpp"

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

namespace {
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
    // a drafter without its own MoE norm routes after its mixer, on the shared expert's input
    const bool after_mixer = b == "mtp." && !pack_.find(b + "moe_norm");
    if (after_mixer) w0.norm = w1.norm = nullptr;
    return (after_mixer || small_rep_tp2(b + "moe_norm", (uint64_t) E, reads, file, w0.norm, w1.norm, err)) &&
           small_rep_tp2(b + "moe_router_bias", (uint64_t) g.n_expert, reads, file, w0.bias, w1.bias, err) &&
           small_rep_tp2(b + "moe_lat_norm", (uint64_t) LT, reads, file, w0.lat_norm, w1.lat_norm, err) &&
           bf16_rep_tp2(b + "moe_router", g.n_expert, E, reads, file, w0.router, w1.router, err) &&
           bf16_rep_tp2(b + "moe_lat_down", LT, E, reads, file, w0.lat_down, w1.lat_down, err) &&
           bf16_ksplit_tp2(b + "moe_lat_up", E, LT, reads, file, w0.lat_up, w1.lat_up, err) &&
           mx8_rows_tp2(b + "shexp_up", sf, E, {sf}, reads, file, w0.sh_up, w1.sh_up, err) &&
           mx8_ksplit_tp2(b + "shexp_down", E, sf, reads, file, w0.sh_down, w1.sh_down, err);
}

}  // namespace basalt::models::mistral5
