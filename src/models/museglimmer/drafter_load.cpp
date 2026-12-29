// src/models/museglimmer/drafter_load.cpp - the drafter's weights to the main card (drafter.hpp): its NVFP4 projections as
// the release stores them (or opt-in STQ_PAIR1 projections packed into one slab), the convolutions' kernel projections and
// selector hidden projection BF16 or STQ_PAIR1, the selector codebooks BF16 as stored, and the norms' and base kernels'
// BF16 values as fp32 (exact). The live swap for vision (unload_drafter / reload_drafter) frees the same
// allocations and rebuilds them, from a pinned host copy when RAM allows, else from the pack.
#include "models/museglimmer/drafter.hpp"

#include "basalt/core/device_copy.hpp"
#include "basalt/core/loader.hpp"
#include "basalt/core/on_device.hpp"
#include "basalt/kernels/cpu/exl3_cpu.hpp"
#include "basalt/log.hpp"
#include "basalt/platform/file.hpp"
#include "basalt/platform/memory.hpp"

#include <chrono>
#include <cstdlib>
#include <cstring>

namespace basalt::models::museglimmer {
namespace {
constexpr uint64_t kRamMargin = 256ull << 20;   ///< keep this much pinned headroom beside the drafter's RAM copy
}  // namespace

bool MuseGlimmerModel::draft_cache_fill(void* p, uint64_t bytes, const std::string& name, std::string& err) {
    if (draft_cache_pos_ >= draft_cache_active_->size() || !(*draft_cache_active_)[draft_cache_pos_]) {
        err = name + ": the drafter's RAM cache is short";
        return false;
    }
    if (cudaMemcpy(p, (*draft_cache_active_)[draft_cache_pos_++], bytes, cudaMemcpyHostToDevice) != cudaSuccess) {
        err = "out of device memory loading " + name;
        return false;
    }
    return true;
}

float* MuseGlimmerModel::f32_of_bf16(const std::string& name, int64_t n, std::string& err) {
    const TensorRef* t = pack_.find(name);
    if (!t || t->type != kTypeBF16 || t->bytes != (uint64_t) n * 2) {
        err = name + (t ? " is not BF16 of " + std::to_string(n) + " values" : " is missing");
        return nullptr;
    }
    if (draft_cache_active_) {
        float* p = (float*) device_buf((uint64_t) n * 4);
        if (!p || !draft_cache_fill(p, (uint64_t) n * 4, name, err)) return nullptr;
        return p;
    }
    std::vector<uint16_t> raw((size_t) n);
    if (!platform::pread_all(fd_, raw.data(), t->bytes, t->offset)) {
        err = "cannot read " + name;
        return nullptr;
    }
    std::vector<float> f((size_t) n);
    for (int64_t i = 0; i < n; ++i) {
        const uint32_t u = (uint32_t) raw[(size_t) i] << 16;
        std::memcpy(&f[(size_t) i], &u, 4);
    }
    float* p = (float*) device_buf((uint64_t) n * 4);
    if (!p || core::device_copy(p, f.data(), f.size() * 4, cudaMemcpyHostToDevice) != cudaSuccess) {
        err = "out of device memory loading " + name;
        return nullptr;
    }
    return p;
}

const uint16_t* MuseGlimmerModel::bf16_as_stored(const std::string& name, int64_t rows, int64_t cols, core::LoadPlan& reads, int file,
                                                 std::string& err) {
    const TensorRef* t = pack_.find(name);
    if (!t || t->type != kTypeBF16 || t->bytes != (uint64_t) rows * cols * 2 || t->shape.size() != 2 || (int64_t) t->shape[0] != cols ||
        (int64_t) t->shape[1] != rows) {
        err = name + (t ? " is not BF16 [" + std::to_string(rows) + "][" + std::to_string(cols) + "]" : " is missing");
        return nullptr;
    }
    void* p = device_buf(t->bytes);
    if (!p) {
        err = "out of device memory loading " + name;
        return nullptr;
    }
    if (draft_cache_active_) {
        if (!draft_cache_fill(p, t->bytes, name, err)) return nullptr;
        weight_bytes_ += t->bytes;
        return static_cast<const uint16_t*>(p);
    }
    core::LoadItem it;
    it.file = file;
    it.off = t->offset;
    it.bytes = t->bytes;
    it.dev = p;
    it.device = device_;
    reads.add(it);
    weight_bytes_ += t->bytes;
    return static_cast<const uint16_t*>(p);
}

bool MuseGlimmerModel::stq_tensor_into_dev(const std::string& tensor_name, int64_t rows, int64_t K, core::LoadPlan& reads,
                                           int file, void* dev_dst, uint64_t dst_cap, StqMat& stq, std::string& err) {
    const TensorRef* t = pack_.find(tensor_name);
    int rate_n = 0;
    if (!t || !stq_pair_type(t->type, rate_n) || t->section != "stq" || t->shape.size() != 2 ||
        (int64_t) t->shape[0] != K || (int64_t) t->shape[1] != rows ||
        t->bytes != stq_pair_blob_bytes(rows, K, rate_n) || t->bytes > dst_cap) {
        err = tensor_name + ": malformed STQ_PAIR1 tensor";
        return false;
    }
    // A replay fills each fresh device_buf at its allocation site; a write into the STQ slab lands in memory the
    // slab's own fill already covered, so only a queued read is skipped here.
    if (!draft_cache_active_) {
        core::LoadItem it;
        it.file = file;
        it.off = t->offset;
        it.bytes = t->bytes;
        it.dev = dev_dst;
        it.device = load_dev_;
        reads.add(it);
    }
    stq.blob = static_cast<const uint8_t*>(dev_dst);
    stq.rows = rows;
    stq.K = K;
    stq.rate_n = rate_n;
    stq.window = basalt::kernels::cpu::stq_pair_window(t->type);
    stq.bytes = t->bytes;
    weight_bytes_ += t->bytes;
    return true;
}

bool MuseGlimmerModel::bf16_or_stq(const std::string& name, int64_t rows, int64_t cols, core::LoadPlan& reads, int file,
                                   uint8_t* slab_base, const DraftSlab* slab, const uint16_t*& bf16, StqMat& stq,
                                   std::string& err) {
    const TensorRef* t = pack_.find(name);
    int rate_n = 0;
    if (t && stq_pair_type(t->type, rate_n)) {
        if (slab && slab_base) {
            auto it = slab->offsets.find(name);
            if (it != slab->offsets.end() && it->second <= slab->slab_bytes)
                return stq_tensor_into_dev(name, rows, cols, reads, file, slab_base + it->second,
                                           slab->slab_bytes - it->second, stq, err);
        }
        void* p = device_buf(t->bytes);
        if (!p) {
            err = "out of device memory loading " + name;
            return false;
        }
        // A replay's fresh allocation takes its copy now, like the other leaf loaders.
        if (draft_cache_active_ && !draft_cache_fill(p, t->bytes, name, err)) return false;
        return stq_tensor_into_dev(name, rows, cols, reads, file, p, t->bytes, stq, err);
    }
    bf16 = bf16_as_stored(name, rows, cols, reads, file, err);
    return bf16 != nullptr;
}

bool MuseGlimmerModel::build_drafter(core::LoadPlan& reads, int file, std::string& err) {
    const Geometry& g = pack_.geo;
    const DraftGeometry& d = g.draft;
    auto w = std::make_unique<DraftWeights>();
    w->g = d;
    const uint64_t before = weight_bytes_;
    DraftSlab slab;
    uint8_t* slab_base = nullptr;
    const bool has_slab = make_draft_slab(pack_, slab);
    if (has_slab) {
        slab_base = static_cast<uint8_t*>(device_buf(slab.slab_bytes));
        if (!slab_base) {
            err = "out of device memory loading drafter STQ slab";
            return false;
        }
        // One device_buf for the whole slab: a replay fills it in one copy, covering every tensor written into it.
        if (draft_cache_active_ && !draft_cache_fill(slab_base, slab.slab_bytes, "drafter STQ slab", err)) return false;
    }
    const auto load_proj = [&](const std::string& name, int64_t rows, int64_t K, Mat& nv, StqMat& stq) -> bool {
        const std::string tname = name + ".weight";
        const TensorRef* t = pack_.find(tname);
        int rate_n = 0;
        if (t && stq_pair_type(t->type, rate_n)) {
            w->has_stq = true;
            if (has_slab) {
                auto it = slab.offsets.find(tname);
                if (it != slab.offsets.end() && it->second <= slab.slab_bytes)
                    return stq_tensor_into_dev(tname, rows, K, reads, file, slab_base + it->second,
                                               slab.slab_bytes - it->second, stq, err);
            }
            return proj_mat(name, rows, K, reads, file, nv, stq, err);
        }
        w->has_nvfp4 = true;
        return mat(name, rows, K, reads, file, nv, err);
    };
    const int64_t E = g.n_embd, qd = (int64_t) d.n_head * d.hd, kd = (int64_t) d.n_kv * d.hd, dyn = 4 * E / d.conv_group;
    for (int j = 0; j < kTaps; ++j)
        if (!load_proj("dflash.fc." + std::to_string(j), E, E, w->fc[j], w->stq_fc[j])) return false;
    if (!(w->hidden_norm = f32_of_bf16("dflash.hidden_norm.weight", E, err)) || !(w->norm = f32_of_bf16("dflash.norm.weight", E, err)) ||
        !bf16_or_stq("dflash.selector.hidden.weight", d.rank, E, reads, file, slab_base, has_slab ? &slab : nullptr,
                     w->sel_h, w->stq_sel_h, err) ||
        !(w->pred = bf16_as_stored("dflash.selector.pred", g.n_vocab, d.rank, reads, file, err)) ||
        !(w->succ = bf16_as_stored("dflash.selector.succ", g.n_vocab, d.rank, reads, file, err)))
        return false;
    if (w->stq_sel_h.blob) w->has_stq = true;
    w->layers.assign((size_t) d.layers, DraftLayer{});
    for (int l = 0; l < d.layers; ++l) {
        DraftLayer& L = w->layers[(size_t) l];
        const std::string b = "dflash.blk." + std::to_string(l) + ".";
        if (!load_proj(b + "attn_q", qd, E, L.q, L.stq_q) || !load_proj(b + "attn_k", kd, E, L.k, L.stq_k) ||
            !load_proj(b + "attn_v", kd, E, L.v, L.stq_v) || !load_proj(b + "attn_output", E, qd, L.o, L.stq_o) ||
            !load_proj(b + "ffn_gate", d.n_ff, E, L.gate, L.stq_gate) ||
            !load_proj(b + "ffn_up", d.n_ff, E, L.up, L.stq_up) ||
            !load_proj(b + "ffn_down", E, d.n_ff, L.down, L.stq_down))
            return false;
        if ((L.stq_gate.blob != nullptr) != (L.stq_up.blob != nullptr)) {
            err = b + "ffn: mixed STQ_PAIR1 and NVFP4 between gate and up is not supported";
            return false;
        }
        if (!bf16_or_stq(b + "attn_conv.weight", dyn, E, reads, file, slab_base, has_slab ? &slab : nullptr,
                         L.conv_a, L.stq_conv_a, err) ||
            !bf16_or_stq(b + "ffn_conv.weight", dyn, E, reads, file, slab_base, has_slab ? &slab : nullptr,
                         L.conv_f, L.stq_conv_f, err) ||
            !(L.attn_norm = f32_of_bf16(b + "attn_norm.weight", E, err)) || !(L.ffn_norm = f32_of_bf16(b + "post_attention_norm.weight", E, err)) ||
            !(L.q_norm = f32_of_bf16(b + "attn_q_norm.weight", d.hd, err)) || !(L.k_norm = f32_of_bf16(b + "attn_k_norm.weight", d.hd, err)) ||
            !(L.base_a = f32_of_bf16(b + "attn_conv.base", 4 * E, err)) || !(L.base_f = f32_of_bf16(b + "ffn_conv.base", 4 * E, err)))
            return false;
        if (L.stq_conv_a.blob || L.stq_conv_f.blob) w->has_stq = true;
    }
    w->bytes = weight_bytes_ - before;
    if (w->has_stq) {
        basalt::log::info("basalt museglimmer", "drafter: DFlash 2, %d layers, blocks of %d, %.2f GiB on the card (%s)",
                          d.layers, d.block, (double) w->bytes / (double) (1ull << 30),
                          w->has_nvfp4 ? "STQ_PAIR1 + NVFP4" : "STQ_PAIR1");
    } else {
        basalt::log::info("basalt museglimmer", "drafter: DFlash 2, %d layers, blocks of %d, %.2f GiB on the card as the release stores it",
                          d.layers, d.block, (double) w->bytes / (double) (1ull << 30));
    }
    draft_ = std::move(w);
    return true;
}

bool MuseGlimmerModel::load_drafter(core::LoadPlan& reads, int file, std::string& err) {
    draft_dev_begin_ = dev_.size();
    if (!build_drafter(reads, file, err)) {
        draft_dev_end_ = dev_.size();
        return false;
    }
    draft_dev_end_ = dev_.size();
    return true;
}

bool MuseGlimmerModel::unload_drafter() {
    // LOCAL FEATURE (LOCAL-FEATURES.md §2, vision room lend list): the drafter's weights are one lend
    // candidate for the image encoder — always eligible, no flag; BASALT_NO_DRAFTER_SWAP=1 vetoes at load
    // (flags_.drafter_swap), leaving vision on the legacy lend-only path.
    if (!flags_.drafter_swap) return false;
    if (!draft_ || cut_.split() || draft_dev_begin_ >= draft_dev_end_ || draft_dev_end_ > dev_.size()) return false;
    const core::OnDevice on(device_);
    cudaDeviceSynchronize();
    const size_t begin = draft_dev_begin_, end = draft_dev_end_;
    uint64_t total = 0;
    for (size_t i = begin; i < end; ++i) total += dev_sizes_[i];
    // Prefer a pinned host copy when it fits with headroom; on a slow bus or a full host the disk re-read is the fallback,
    // so only commit to RAM when the budget clearly covers it (an unknown budget tries and falls back on allocation failure).
    bool known = false;
    const uint64_t budget = platform::ram_budget(&known, /*pinned=*/true);
    const bool ram_ok = !known || budget >= total + kRamMargin;
    if (!ram_ok) {   // a stale copy from an earlier swap must not outlive a host too full for this one
        for (uint8_t* p : draft_cache_) cudaFreeHost(p);
        draft_cache_.clear();
        draft_cache_pinned_ = false;
    }
    if (ram_ok) {
        // The weights are the same bytes every swap: a pinned copy already held is reused as is. Rebuilding it
        // unconditionally leaked the old one - the vector keeps pointers, and nothing freed them but the destructor
        // and the !ram_ok path, so each RAM swap stranded ~1.74 GiB of pinned memory until the budget check flapped.
        const bool reuse = draft_cache_pinned_ && draft_cache_.size() == end - begin;
        if (!reuse) {
            for (uint8_t* p : draft_cache_) cudaFreeHost(p);
            draft_cache_.clear();
            draft_cache_pinned_ = false;
            std::vector<uint8_t*> cache;
            cache.reserve(end - begin);
            bool ok = true;
            for (size_t i = begin; i < end && ok; ++i) {
                uint8_t* h = nullptr;
                if (cudaMallocHost((void**) &h, (size_t) dev_sizes_[i], cudaHostAllocDefault) != cudaSuccess) {
                    ok = false;
                    break;
                }
                if (cudaMemcpy(h, dev_[i].second, (size_t) dev_sizes_[i], cudaMemcpyDeviceToHost) != cudaSuccess) {
                    cudaFreeHost(h);
                    ok = false;
                    break;
                }
                cache.push_back(h);
            }
            cudaDeviceSynchronize();
            if (ok) {
                draft_cache_ = std::move(cache);
                draft_cache_pinned_ = true;
            } else {
                for (uint8_t* p : cache) cudaFreeHost(p);
                draft_cache_.clear();
                draft_cache_pinned_ = false;
                basalt::log::info("basalt museglimmer", "drafter: RAM copy declined (%.2f GiB), the next reload reads the pack",
                                  (double) total / (double) (1ull << 30));
            }
        }
    }
    const uint64_t w_bytes = draft_->bytes;
    draft_ = nullptr;
    weight_bytes_ = weight_bytes_ >= w_bytes ? weight_bytes_ - w_bytes : 0;
    prune_dev_range(begin, end);
    draft_dev_begin_ = draft_dev_end_ = 0;
    basalt::log::info("basalt museglimmer", "drafter: unloaded %.2f GiB to %s for the image encoder",
                      (double) total / (double) (1ull << 30), draft_cache_pinned_ ? "pinned RAM" : "the pack");
    return true;
}

bool MuseGlimmerModel::reload_drafter() {
    if (draft_) return true;
    if (cut_.split() || fd_ < 0) return false;
    const uint64_t weight_before = weight_bytes_;
    const int saved_dev = load_dev_;
    load_dev_ = device_;
    core::Loader loader;
    std::string err;
    if (!loader.prepare({-1}, err)) {
        load_dev_ = saved_dev;
        return false;
    }
    // One attempt: build (queuing the disk reads, or replaying the pinned cache) then place them.
    auto attempt = [&](bool from_ram) -> bool {
        core::LoadPlan plan;
        const int file = plan.file_fd(fd_);
        draft_dev_begin_ = dev_.size();
        if (from_ram) {
            draft_cache_active_ = &draft_cache_;
            draft_cache_pos_ = 0;
        }
        bool ok = build_drafter(plan, file, err);
        if (from_ram) draft_cache_active_ = nullptr;
        if (!ok) return false;
        // A replay that consumed fewer entries than the cache holds means a build_drafter allocation missed its
        // replay branch: the weights it read would be uninitialized, so refuse instead of placing them.
        if (from_ram && draft_cache_pos_ != draft_cache_.size()) {
            err = "museglimmer: the drafter's pinned cache replayed out of step";
            return false;
        }
        if (!from_ram && !core::place_start(loader, plan, err)) {
            draft_ = nullptr;   // the queued reads never landed: the pointers are unfilled
            return false;
        }
        return true;
    };
    // RAM only when it has been measured faster than the disk (or neither has been measured yet); a full cache is not
    // rebuilt here - unload_drafter already decided it, and the disk path below covers a stale or partial copy.
    const bool use_ram = draft_cache_pinned_ && !draft_cache_.empty() &&
                         !(draft_ram_ms_ >= 0 && draft_disk_ms_ >= 0 && draft_ram_ms_ >= draft_disk_ms_);
    auto t0 = std::chrono::steady_clock::now();
    if (use_ram) {
        if (attempt(true)) {
            draft_dev_end_ = dev_.size();
            draft_ram_ms_ = std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - t0).count();
            load_dev_ = saved_dev;
            basalt::log::info("basalt museglimmer", "drafter: reloaded from pinned RAM in %.1f ms", draft_ram_ms_);
            return true;
        }
        prune_dev_range(draft_dev_begin_, dev_.size());
        weight_bytes_ = weight_before;
        basalt::log::info("basalt museglimmer", "drafter: RAM reload failed (%s), reading the pack", err.c_str());
    }
    t0 = std::chrono::steady_clock::now();
    const bool ok = attempt(false);
    draft_disk_ms_ = std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - t0).count();
    load_dev_ = saved_dev;
    if (!ok) {
        prune_dev_range(draft_dev_begin_, dev_.size());
        weight_bytes_ = weight_before;
        draft_dev_begin_ = draft_dev_end_ = 0;
        basalt::log::info("basalt museglimmer", "drafter: reload failed (%s), running without the drafter", err.c_str());
        return false;
    }
    draft_dev_end_ = dev_.size();
    basalt::log::info("basalt museglimmer", "drafter: reloaded from the pack in %.1f ms", draft_disk_ms_);
    return true;
}

}  // namespace basalt::models::museglimmer
