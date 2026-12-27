// src/models/deepseek41/model_tp2.cpp - gpu-mode tensor: what each of the two ranks holds of the dense layers.
//
// Both ranks run every layer. The residual streams, the mixes, the norms, the query and key latents, the compressor, the
// indexer and the caches are the same on both (each rank computes them from bitwise equal inputs); the products the
// attention output and the shared expert sum over are halved: rank r holds query heads 32r..32r+31 (q_b's rows), output
// groups 4r..4r+3 (wo_a's rows), wo_b's columns of those groups, and half the shared expert (gate and up rows, down
// columns). The routed experts run as in peer mode: the second card is a peer of the first card's tier.
#include "models/deepseek41/model.hpp"

#include "basalt/core/on_device.hpp"
#include "basalt/log.hpp"
#include "basalt/model/pack_json.hpp"

#include <cuda_runtime.h>

#include <cstring>

namespace basalt::models::deepseek41 {

namespace {

// Elements and bytes of one block of a row-major weight type (rows of whole blocks); false for a type tensor mode does
// not cut.
bool block_of(int type, uint64_t& elems, uint64_t& bytes) {
    switch (type) {
        case 30: elems = 32; bytes = 64; return true;    // BF16: native_mmvq reads it in groups of 32
        case 2: elems = 32; bytes = 18; return true;     // Q4_0
        case 6: elems = 32; bytes = 22; return true;     // Q5_0
        case 8: elems = 32; bytes = 34; return true;     // Q8_0
        case 12: elems = 256; bytes = 144; return true;  // Q4_K
        case 13: elems = 256; bytes = 176; return true;  // Q5_K
        case 14: elems = 256; bytes = 210; return true;  // Q6_K
        case 46: elems = 128; bytes = 132; return true;  // MXFP8
        default: return false;
    }
}

enum class Cut { Copy, Rows, Cols, Skip };

// What rank 1 holds of a layer tensor, and how both ranks cut it.
Cut cut_of(const std::string& suffix) {
    if (suffix == "attn_q_b.weight" || suffix == "attn_output_a.weight" || suffix == "ffn_gate_shexp.weight" ||
        suffix == "ffn_up_shexp.weight" || suffix == "output.weight")   // the head: each rank half the vocabulary
        return Cut::Rows;
    if (suffix == "attn_output_b.weight" || suffix == "ffn_down_shexp.weight") return Cut::Cols;
    // the routing runs on rank 0 alone (the experts' host phase is its)
    if (suffix == "ffn_gate_inp.weight" || suffix == "exp_probs_b.bias") return Cut::Skip;
    return Cut::Copy;
}

std::string suffix_of(const std::string& name) {
    // "blk.<n>.<suffix>"
    const size_t a = name.find('.');
    const size_t b = a == std::string::npos ? a : name.find('.', a + 1);
    return b == std::string::npos ? std::string() : name.substr(b + 1);
}

}  // namespace

bool DsModel::tp_open(const model::LoadRequest& req, std::string& err) {
    tp_ = false;
    if (req.gpus.mode != program::GpuMode::Tensor) return true;
    if (req.gpus.cards.size() != 2) {
        err = "gpu-mode tensor runs on two cards";
        return false;
    }
    if (req.gpus.cards[0].device == req.gpus.cards[1].device) {
        err = "gpu-mode tensor requires two distinct CUDA devices";
        return false;
    }
    if (req.sessions > kMaxRows / kMaxT) {   // a batch window holds every session's window (kMaxT rows each)
        err = "gpu-mode tensor runs at most " + std::to_string(kMaxRows / kMaxT) + " conversations (--max-running)";
        return false;
    }
    if (!req.adapters.empty()) {
        err = "gpu-mode tensor does not take adapters yet";
        return false;
    }
    tp_ = true;
    second_ = req.gpus.cards[1].device;
    // several sessions: each further one captures its own windows' and drafter's graphs on the first card as it runs;
    // the tier leaves them room (a capture that finds none ends the engine)
    if (req.sessions > 1 && !req.vram_reserve_given) {
        tiers_.vram_reserve_mib += kTpSessionGraphMib * (req.sessions - 1);
        basalt::log::info("basalt deepseek41", "gpu-mode tensor: %d MiB VRAM reserve for %d sessions' graphs", tiers_.vram_reserve_mib,
                          req.sessions);
    }
    basalt::log::info("basalt deepseek41", "gpu-mode tensor: rank 0 on CUDA%d (the tier and the head), rank 1 on CUDA%d (a peer of the tier)",
                      device_, second_);
    return true;
}

// Rank 1's caches grow beside the tier's peer homes on its card: the peer leaves their room, and each further
// session's graphs, head halves and pair on that card.
void DsModel::tp_reserve_peer(const model::LoadRequest& req) {
    const int64_t need = (int64_t) (context_bytes(1) >> 20) + 1024 + (int64_t) (std::max(req.sessions, 1) - 1) * kTpSessionGraphMib;
    tiers_.peer_reserve_mib = std::max(tiers_.peer_reserve_mib, (int) need);
    basalt::log::info("basalt deepseek41", "gpu-mode tensor: the peer card keeps %d MiB beside its homes", tiers_.peer_reserve_mib);
}

const DevTensor* DsModel::tensor_r(int rank, int layer, const char* suffix) const {
    return tensor_rn(rank, "blk." + std::to_string(layer) + "." + suffix);
}

const DevTensor* DsModel::tensor_rn(int rank, const std::string& name) const {
    if (!tp_) return tensor(name);
    const auto& m = tp_dev_[(size_t) (rank & 1)];
    auto it = m.find(name);
    if (it != m.end()) return &it->second;
    return rank == 0 ? tensor(name) : nullptr;
}

// Rank 1's copies and both ranks' halves, placed beside the dense tensors before the tier sizes what the cards have left.
bool DsModel::tp_load(core::LoadPlan& plan, int dense_file, std::string& err) {
    uint64_t r1 = 0, r0 = 0;
    for (const auto& [name, t] : pack_.tensors) {
        const int tl = model::pack_json::tensor_layer(name);
        // of the globals rank 1 holds the head's half and its norm
        if (tl < 0 && name != "output.weight" && name != "output_norm.weight") continue;
        const std::string suffix = tl >= 0 ? suffix_of(name) : name;
        const Cut cut = cut_of(suffix);
        if (cut == Cut::Skip) continue;
        DevTensor d;
        d.type = t.type;
        d.shape = t.shape;
        d.device = second_;
        if (cut == Cut::Copy) {
            d.bytes = t.bytes;
            core::OnDevice here(d.device);
            if (cudaMalloc(&d.ptr, d.bytes) != cudaSuccess) {
                err = "gpu-mode tensor: out of device memory on rank 1 for " + name;
                return false;
            }
            core::LoadItem it;
            it.file = dense_file;
            it.off = t.offset;
            it.bytes = t.bytes;
            it.dev = d.ptr;
            it.device = d.device;
            plan.add(it);
            tp_owned_.push_back({d.ptr, d.device});
            r1 += d.bytes;
            tp_dev_[1].emplace(name, std::move(d));
            continue;
        }
        uint64_t be = 0, bb = 0;
        if (t.shape.size() != 2 || !block_of(t.type, be, bb)) {
            err = "gpu-mode tensor: " + name + " has a type (" + std::to_string(t.type) + ") or shape it cannot halve";
            return false;
        }
        const uint64_t n_in = t.shape[0], rows = t.shape[1];
        const uint64_t row_bytes = n_in / be * bb;
        if (n_in % be || row_bytes * rows != t.bytes || (cut == Cut::Rows ? rows % 2 : (n_in / 2) % be) ||
            (name == "output.weight" && rows != (uint64_t) pack_.geo.n_vocab)) {
            err = "gpu-mode tensor: " + name + " does not halve on its blocks";
            return false;
        }
        const DevTensor* whole = tensor(name);
        if (!whole || !whole->ptr) {
            err = "gpu-mode tensor: " + name + " is not on the main card";
            return false;
        }
        if (cut == Cut::Rows) {
            const uint64_t half = t.bytes / 2;
            DevTensor v = d;   // rank 0: the first rows of the whole tensor, a view
            v.ptr = whole->ptr;
            v.device = whole->device;
            v.bytes = half;
            v.shape = {n_in, rows / 2};
            tp_dev_[0].emplace(name, std::move(v));
            d.bytes = half;
            d.shape = {n_in, rows / 2};
            core::OnDevice here(d.device);
            if (cudaMalloc(&d.ptr, d.bytes) != cudaSuccess) {
                err = "gpu-mode tensor: out of device memory on rank 1 for " + name;
                return false;
            }
            core::LoadItem it;
            it.file = dense_file;
            it.off = t.offset + half;
            it.bytes = half;
            it.dev = d.ptr;
            it.device = d.device;
            plan.add(it);
            tp_owned_.push_back({d.ptr, d.device});
            r1 += d.bytes;
            tp_dev_[1].emplace(name, std::move(d));
            continue;
        }
        // columns: both ranks' halves are cut from the whole tensor once it landed (tp_finish)
        for (int rank = 0; rank < 2; ++rank) {
            DevTensor h = d;
            h.device = rank == 0 ? whole->device : second_;
            h.bytes = t.bytes / 2;
            h.shape = {n_in / 2, rows};
            core::OnDevice here(h.device);
            if (cudaMalloc(&h.ptr, h.bytes) != cudaSuccess) {
                err = "gpu-mode tensor: out of device memory on rank " + std::to_string(rank) + " for " + name;
                return false;
            }
            tp_owned_.push_back({h.ptr, h.device});
            (rank == 0 ? r0 : r1) += h.bytes;
            tp_dev_[(size_t) rank].emplace(name, std::move(h));
            tp_cols_.push_back({name, rank});
        }
    }
    basalt::log::info("basalt deepseek41", "gpu-mode tensor: rank 1 holds %.2f GiB of dense tensors, rank 0 %.2f GiB of column halves",
                      (double) r1 / (1ull << 30), (double) r0 / (1ull << 30));
    return true;
}

bool DsModel::tp_finish(std::string& err) {
    if (!tp_) return true;
    for (const TpCols& c : tp_cols_) {
        const DevTensor* whole = tensor(c.name);
        auto it = tp_dev_[(size_t) c.rank].find(c.name);
        if (!whole || it == tp_dev_[(size_t) c.rank].end()) {
            err = "gpu-mode tensor: lost " + c.name;
            return false;
        }
        DevTensor& h = it->second;
        uint64_t be = 0, bb = 0;
        block_of(whole->type, be, bb);
        const uint64_t rows = whole->shape[1];
        const uint64_t row_bytes = whole->bytes / rows, half = row_bytes / 2;
        core::OnDevice here(whole->device);
        const cudaError_t e = cudaMemcpy2D(h.ptr, half, (const uint8_t*) whole->ptr + (size_t) c.rank * half, row_bytes, half, rows,
                                           cudaMemcpyDefault);
        if (e != cudaSuccess) {
            err = "gpu-mode tensor: cannot cut " + c.name + ": " + cudaGetErrorString(e);
            return false;
        }
    }
    tp_cols_.clear();
    return true;
}

}  // namespace basalt::models::deepseek41
