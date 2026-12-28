// src/models/qwen4exp/load/dense_stq.hpp - the pack's dense STQ-Trellis (PAIR1) projections (meta.dense_stq) by layer:
// which card holds a tensor and where it lies in that card's block. A layer's rows go to the card that runs the layer
// (with a layer split, each stage holds only its own layers' rows); a tensor outside every layer goes with CUDA0. The
// plan is host only; place() queues the reads and points the weight table at the block. Mirrors DenseI8.
#pragma once

#include "basalt/core/model_file.hpp"

#include <algorithm>
#include <cstdint>
#include <cstdlib>
#include <set>
#include <string>
#include <vector>

namespace basalt::core {
class LoadPlan;
class WeightTable;
}  // namespace basalt::core

namespace basalt::models::qwen4exp {

class DenseStq {
public:
    struct Tensor {
        std::string name;
        int64_t layer = -1;                 ///< its blk.N; -1: outside every layer
        uint64_t offset = 0;                ///< in the section
        uint64_t in = 0, out = 0;
        int type_id = 0, rate_n = 0, window = 16;
        /// The pair-major trellis [out/32][in/16][2][rate_n] u16: out * in * rate_n / 128 bytes.
        uint64_t trellis_bytes() const { return out * in * (uint64_t) rate_n / 128; }
        uint64_t suh_bytes() const { return in * 2; }   ///< the input scales, fp16 [in]
        uint64_t svh_bytes() const { return out * 2; }   ///< the output scales, fp16 [out]
        uint64_t blob_bytes() const { return trellis_bytes() + suh_bytes() + svh_bytes(); }
        uint64_t bytes() const { return (blob_bytes() + kAlign - 1) / kAlign * kAlign; }
    };
    /// A tensor placed in a card's block: its blob at `at`.
    struct Placed {
        const Tensor* t = nullptr;
        uint64_t at = 0;
    };
    static constexpr uint64_t kAlign = 256;

    static int64_t layer_of(const std::string& name) {
        if (name.rfind("blk.", 0) != 0) return -1;
        char* end = nullptr;
        const long l = std::strtol(name.c_str() + 4, &end, 10);
        return end != name.c_str() + 4 && *end == '.' ? l : -1;
    }

    /// Whether `type_id` is an STQ-PAIR1 dense type - 192..212 (W16, n 24..64) or 217..227 (W18, n 44..64) - and its
    /// rate n and codeword width (false for any other id; the dense kernels' rates start at 24, so the W16 n16..22
    /// ids 213..216 are not dense types).
    static bool stq_pair_type(int type_id, int& rate_n, int& window) {
        if (type_id >= 192 && type_id <= 212) {
            rate_n = 24 + 2 * (type_id - 192);
            window = 16;
            return true;
        }
        if (type_id >= 217 && type_id <= 227) {
            rate_n = 44 + 2 * (type_id - 217);
            window = 18;
            return true;
        }
        return false;
    }

    /// The tensors of meta.dense_stq that `index_names` holds (the draft layer's are bound with it). No meta.dense_stq:
    /// an empty plan. False with `err` on a record without its fields or an invalid type_id / shape.
    bool open(const basalt::core::Json* ds, const std::set<std::string>& index_names, std::string& err) {
        t_.clear();
        section_.clear();
        if (ds == nullptr) return true;
        const basalt::core::Json* sec = ds->get("section");
        const basalt::core::Json* tensors = ds->get("tensors");
        if (sec == nullptr || !sec->is_string() || tensors == nullptr || !tensors->is_object()) {
            err = "dense_stq: the index names no section or tensors";
            return false;
        }
        section_ = sec->s;
        // the optional metadata: each, when present, must state the one value the kernels are built for
        if (const basalt::core::Json* had = ds->get("hadamard")) {
            if ((int) had->num() != 128) {
                err = "dense_stq: hadamard must be 128, the record states " + std::to_string((int) had->num());
                return false;
            }
        }
        if (const basalt::core::Json* to = ds->get("tile_order")) {
            if (to->s != "pair_major") {
                err = "dense_stq: tile_order must be pair_major, the record states " + to->s;
                return false;
            }
        }
        if (const basalt::core::Json* cd = ds->get("codebook_digest")) {
            if (cd->s != "c089b4eb") {
                err = "dense_stq: codebook_digest must be c089b4eb, the record states " + cd->s;
                return false;
            }
        }
        const basalt::core::Json* cb = ds->get("codebook");
        if (cb != nullptr) {
            if (cb->s != "pair1-w16-v1" && cb->s != "pair1-w18-v1" && cb->s != "pair1-w16+w18-v1") {
                err = "dense_stq: codebook must be pair1-w16-v1, pair1-w18-v1 or pair1-w16+w18-v1, the record states " +
                      cb->s;
                return false;
            }
        }
        bool has_w16 = false, has_w18 = false;
        for (const auto& [name, e] : tensors->members) {
            if (!index_names.count(name)) continue;
            const basalt::core::Json *off = e.get("offset"), *in = e.get("in"), *out = e.get("out"),
                                *tid = e.get("type_id");
            if (off == nullptr || in == nullptr || out == nullptr || tid == nullptr) {
                err = "dense_stq: " + name + " lacks its offset, in, out or type_id";
                return false;
            }
            Tensor t;
            t.name = name;
            t.layer = layer_of(name);
            t.offset = off->u64();
            t.in = in->u64();
            t.out = out->u64();
            t.type_id = (int) tid->num();
            int rate_n = 0, window = 16;
            if (!stq_pair_type(t.type_id, rate_n, window)) {
                err = "dense_stq: " + name + " has type_id " + std::to_string(t.type_id) +
                      ", which is not an STQ-PAIR1 dense type";
                return false;
            }
            if (t.offset % kAlign != 0) {
                err = "dense_stq: " + name + "'s offset " + std::to_string(t.offset) + " is not " +
                      std::to_string(kAlign) + "-byte aligned";
                return false;
            }
            if (t.in == 0 || t.in % 128 != 0) {
                err = "dense_stq: " + name + "'s in " + std::to_string(t.in) + " is not a positive multiple of 128";
                return false;
            }
            if (t.out == 0 || t.out % 128 != 0) {
                err = "dense_stq: " + name + "'s out " + std::to_string(t.out) + " is not a positive multiple of 128";
                return false;
            }
            if (const basalt::core::Json* rn = e.get("rate_n")) {
                if ((int) rn->num() != rate_n) {
                    err = "dense_stq: " + name + " states rate_n " + std::to_string((int) rn->num()) + ", its type_id " +
                          std::to_string(t.type_id) + " gives " + std::to_string(rate_n);
                    return false;
                }
            }
            if (const basalt::core::Json* wn = e.get("window")) {
                if ((int) wn->num() != window) {
                    err = "dense_stq: " + name + " states window " + std::to_string((int) wn->num()) + ", its type_id " +
                          std::to_string(t.type_id) + " gives " + std::to_string(window);
                    return false;
                }
            }
            t.rate_n = rate_n;
            t.window = window;
            if (window == 18) has_w18 = true;
            else has_w16 = true;
            t_.push_back(std::move(t));
        }
        if (cb != nullptr && !t_.empty()) {
            const char* want_cb = has_w16 && has_w18 ? "pair1-w16+w18-v1" : has_w16 ? "pair1-w16-v1" : "pair1-w18-v1";
            if (cb->s != want_cb) {
                err = "dense_stq: codebook " + cb->s + " does not match the tensor windows, expected " + want_cb;
                t_.clear();
                return false;
            }
        }
        return true;
    }

    bool empty() const { return t_.empty(); }
    const std::string& section() const { return section_; }
    const std::vector<Tensor>& tensors() const { return t_; }

    /// Whether the card that runs layers [lb, le) holds `t` (`outside`: it is CUDA0, which holds the rest).
    static bool holds(const Tensor& t, int64_t lb, int64_t le, bool outside) {
        return t.layer < 0 ? outside : t.layer >= lb && t.layer < le;
    }
    /// The block of the card that runs layers [lb, le): its tensors in order, each at its offset in the block.
    std::vector<Placed> place_plan(int64_t lb, int64_t le, bool outside) const {
        std::vector<Placed> p;
        uint64_t at = 0;
        for (const Tensor& t : t_)
            if (holds(t, lb, le, outside)) {
                p.push_back({&t, at});
                at += t.bytes();
            }
        return p;
    }
    uint64_t bytes(int64_t lb, int64_t le, bool outside) const {
        uint64_t n = 0;
        for (const Tensor& t : t_)
            if (holds(t, lb, le, outside)) n += t.bytes();
        return n;
    }
    /// Per layer (n_layers entries) and outside every layer.
    void bytes_by_layer(int64_t n_layers, std::vector<uint64_t>& per, uint64_t& outside) const {
        per.assign((size_t) n_layers, 0);
        outside = 0;
        for (const Tensor& t : t_) {
            if (t.layer >= 0 && t.layer < n_layers) per[(size_t) t.layer] += t.bytes();
            else outside += t.bytes();
        }
    }
    /// The widest input and output the card that runs layers [lb, le) holds (0 when it holds none): the bounds a
    /// single-token StqDecodeScratch is sized for.
    void max_dims(int64_t lb, int64_t le, bool outside, int64_t& max_in, int64_t& max_out) const {
        max_in = 0;
        max_out = 0;
        for (const Tensor& t : t_)
            if (holds(t, lb, le, outside)) {
                max_in = std::max<int64_t>(max_in, (int64_t) t.in);
                max_out = std::max<int64_t>(max_out, (int64_t) t.out);
            }
    }
    /// Widest input, output, and ffn_gate output dimensions held by layers [lb, le) (`outside`: CUDA0's non-layer tensors).
    void prompt_bounds(int64_t lb, int64_t le, bool outside, int64_t& max_in, int64_t& max_out, int64_t& max_ff) const {
        max_in = 0;
        max_out = 0;
        max_ff = 0;
        for (const Tensor& t : t_)
            if (holds(t, lb, le, outside)) {
                max_in = std::max<int64_t>(max_in, (int64_t) t.in);
                max_out = std::max<int64_t>(max_out, (int64_t) t.out);
                if (t.name.find("ffn_gate") != std::string::npos && t.name.size() >= 6 && t.name.ends_with("weight"))
                    max_ff = std::max<int64_t>(max_ff, (int64_t) t.out);
            }
    }

    /// Places the block of layers [lb, le) at `block` (bytes(lb, le, outside) of memory of device `dev`): every read
    /// queued on `reads`, each tensor's row in `wt` pointing at its trellis, suh and svh, with `decode_scratch` (a
    /// single-token StqDecodeScratch on that device, null when none) the decode reads share.
    bool place(const basalt::core::ModelFile& mf, basalt::core::WeightTable& wt, uint8_t* block, int64_t lb, int64_t le,
               bool outside, int dev, const void* decode_scratch, basalt::core::LoadPlan& reads,
               std::string& err) const;

private:
    std::vector<Tensor> t_;
    std::string section_;
};

}  // namespace basalt::models::qwen4exp