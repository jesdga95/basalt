// src/models/mistral5/dflash.hpp - Mistral 5's DFlash 2 block drafter (the pack's `dflash2` section, meta.dflash2:
// tools/convert/dflash2_attach.py), in place of the MTP block on one card or beside a peer.
//
// Its context is the target: for each readout sublayer, the normed mix of the streams that sublayer's mixer reads (the
// sublayer number one past the last is the final readout, the row the head reads), per row, side by side (the taps). They
// are projected (fc), normed (hidden_norm) and, per drafter layer, keyed (k, k_norm, RoPE) and valued (v) into the session's
// ring of that layer at the row's position. Only kept rows are committed.
#pragma once

#include "basalt/core/model_file.hpp"
#include "basalt/kernels/window_gemm.hpp"
#include "basalt/spec/dflash2_block.hpp"
#include "models/mistral5/pack.hpp"

#include <cuda_runtime.h>

#include <algorithm>
#include <cstdint>
#include <string>
#include <vector>

namespace basalt::models::mistral5 {

/// The drafter's shape, from meta.dflash2.
struct DflashGeometry {
    int layers = 0, block = 0, mask_id = 0, window = 0, n_head = 0, n_kv = 0, hd = 0, ff = 0, conv_group = 0;
    int rank = 0, top_k = 0;
    float theta = 0.f, eps = 1e-6f;
    std::vector<int> readouts;   ///< the sublayers it taps, in the fc's order; the pattern's length: the final readout

    /// The tap slot of the readout before sublayer `layer` (Block::layer), or -1.
    int tap_slot(int layer) const {
        const auto it = std::find(readouts.begin(), readouts.end(), layer);
        return it == readouts.end() ? -1 : (int) (it - readouts.begin());
    }
    /// A ring's cells: a window and room past it for a block and a verify window's rows.
    int64_t ring_cells() const { return (int64_t) window + 64; }
    /// One session's rings: fp16 keys and values of every layer.
    uint64_t ring_bytes() const { return (uint64_t) layers * 2 * ring_cells() * n_kv * hd * 2; }
};

/// A projection as the window gemm reads it: BF16 rows, Q8 planes or NVFP4 planes (`scale` its fp32 multiplier).
struct DflashMat {
    const uint8_t* w = nullptr;
    const float* scale = nullptr;
    int64_t rows = 0, K = 0;
    kernels::wgemm::Format fmt = kernels::wgemm::Format::Bf16;
};
struct DflashLayer {
    DflashMat q, k, v, o, gate, up, down, conv_a, conv_f;
    spec::dflash2::LayerVecs vecs;
};
struct DflashWeights {
    DflashMat fc, sel_h;                               ///< [E][readouts E], [rank][E]
    const float *hidden_norm = nullptr, *norm = nullptr;
    const uint16_t *pred = nullptr, *succ = nullptr;   ///< BF16 [vocab][rank]
    std::vector<DflashLayer> layers;
};

/// The drafter: its weights.
class Dflash {
public:
    Dflash() = default;
    ~Dflash();
    Dflash(const Dflash&) = delete;
    Dflash& operator=(const Dflash&) = delete;

    // dflash_load.cpp
    /// meta.dflash2 checked against the model's widths; false with `err` when the engine cannot run it.
    static bool parse(const core::Json& meta, const Geometry& g, uint64_t section_bytes, DflashGeometry& out, std::string& err);
    /// The device bytes of the weights.
    static uint64_t weight_bytes(const Pack& pack);
    /// Reads the section's weights to the current device.
    bool load(const Pack& pack, std::string& err);

    const DflashGeometry& geo() const { return d_; }
    int drafts() const { return d_.block - 1; }
    /// The taps, bf16 [rows][readouts][E]: row r's of slot j at taps + r * tap_ld() + j * E.
    int64_t tap_ld() const { return (int64_t) d_.readouts.size() * E_; }

private:
    friend struct DflashTestAccess;   // the tests' view of the weights
    DflashGeometry d_;
    DflashWeights w_;
    int64_t E_ = 0;
    std::vector<void*> bufs_;
};

}  // namespace basalt::models::mistral5
