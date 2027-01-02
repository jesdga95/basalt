// src/models/mistral5/dflash_load.cpp - the block drafter's record and weights (dflash.hpp): meta.dflash2 checked against
// what the engine runs, then the section to the card as the pack stores it, the projections where the window gemm reads
// them (BF16 rows, Q8_0 blocks laid out as Q8 planes in place, NVFP4 planes with the record's scale), the norms' and base
// kernels' BF16 values as fp32 (exact).
#include "models/mistral5/dflash.hpp"

#include "basalt/core/alloc_granule.hpp"
#include "basalt/kernels/bf16_bits.hpp"
#include "basalt/kernels/gqa_attn.hpp"
#include "basalt/kernels/logprobs.hpp"
#include "basalt/kernels/nvfp4_planes.hpp"
#include "basalt/log.hpp"
#include "basalt/spec/dflash2_checks.hpp"

#include <algorithm>
#include <cstdint>
#include <string>
#include <vector>

namespace basalt::models::mistral5 {
namespace {

using core::Json;
namespace wg = kernels::wgemm;

// Where the record puts the tensors: each one's pointer in a DflashWeights (which stays where it is meanwhile) and its
// offset in the section.
struct Places {
    struct Mat {
        DflashMat* m;
        uint64_t off, bytes;
        float scale;
    };
    struct Vec {
        const float** v;
        uint64_t off;
        int64_t n;
    };
    struct Table {
        const uint16_t** t;
        uint64_t off;
    };
    std::vector<Mat> mats;
    std::vector<Vec> vecs;
    std::vector<Table> tables;

    /// The fp32 values beside the section on the card: the vectors', and a scale per NVFP4 projection.
    uint64_t floats() const {
        uint64_t n = 0;
        for (const Vec& v : vecs) n += (uint64_t) v.n;
        for (const Mat& m : mats) n += m.m->fmt == wg::Format::Nvfp4;
        return n;
    }
};

// Whether the window gemm takes a projection stored at `off`: 16-byte aligned, K in whole chunks of its format, NVFP4 in
// whole tiles.
bool gemm_takes(const DflashMat& m, uint64_t off) {
    if (off % 16 != 0 || m.K % wg::k_chunk(m.fmt) != 0) return false;
    return m.fmt != wg::Format::Nvfp4 || kernels::nvfp4p::fits(m.rows, m.K);
}

// meta.dflash2.tensors, each entry checked as the walk below names it.
struct Record {
    const Json& tensors;
    uint64_t section_bytes;
    Places& at;
    std::string& err;

    // The entry `name` of `elems` values: its offset in the section and its stored type.
    bool span(const std::string& name, int64_t elems, uint64_t& off, std::string& type) {
        const Json* t = tensors.get(name);
        type = core::dflash2_stored_type(t);
        const uint64_t want = core::dflash2_stored_bytes(type, (uint64_t) elems);
        if (want != 0 && core::dflash2_span(t, want, section_bytes, off)) return true;
        err = "dflash2: tensor " + name + " is missing or has the wrong size or type";
        return false;
    }
    bool bf16(const std::string& name, int64_t elems, uint64_t& off) {
        std::string type;
        if (!span(name, elems, off, type)) return false;
        if (type == "BF16") return true;
        err = "dflash2: tensor " + name + " is not BF16";
        return false;
    }
    // A projection [rows][K] in any of the three stored types.
    bool mat(const std::string& name, int64_t rows, int64_t K, DflashMat& m) {
        uint64_t off = 0;
        std::string type;
        if (!span(name, rows * K, off, type)) return false;
        m.rows = rows, m.K = K;
        m.fmt = type == "BF16" ? wg::Format::Bf16 : type == "Q8_0" ? wg::Format::Q8 : wg::Format::Nvfp4;
        if (!gemm_takes(m, off)) {
            err = "dflash2: tensor " + name + " has a shape or an offset the engine's products do not take";
            return false;
        }
        const Json* scale = tensors.get(name)->get("scale");
        const bool scaled = scale != nullptr && scale->is_number();
        if (m.fmt == wg::Format::Nvfp4 && !scaled) {
            err = "dflash2: NVFP4 tensor " + name + " lacks its scale";
            return false;
        }
        at.mats.push_back({&m, off, core::dflash2_stored_bytes(type, (uint64_t) (rows * K)), scaled ? (float) scale->num() : 0.f});
        return true;
    }
    // A vector of `n` BF16 values the kernels read as fp32.
    bool vec(const std::string& name, int64_t n, const float*& v) {
        uint64_t off = 0;
        if (!bf16(name, n, off)) return false;
        at.vecs.push_back({&v, off, n});
        return true;
    }
    // A BF16 table [rows][cols] read as stored.
    bool table(const std::string& name, int64_t rows, int64_t cols, const uint16_t*& t) {
        uint64_t off = 0;
        if (!bf16(name, rows * cols, off)) return false;
        at.tables.push_back({&t, off});
        return true;
    }
};

// Layer l's tensors, by the names tools/convert/dflash2_attach.py records them under.
bool layer_tensors(Record& r, const DflashGeometry& d, int64_t E, int l, DflashLayer& L) {
    const std::string p = "layers." + std::to_string(l) + ".";
    const int64_t qd = (int64_t) d.n_head * d.hd, kd = (int64_t) d.n_kv * d.hd, dyn = 4 * E / d.conv_group;
    const struct {
        const char* name;
        int64_t rows, K;
        DflashMat& m;
    } mats[] = {{"self_attn.q_proj.weight", qd, E, L.q},
                {"self_attn.k_proj.weight", kd, E, L.k},
                {"self_attn.v_proj.weight", kd, E, L.v},
                {"self_attn.o_proj.weight", E, qd, L.o},
                {"mlp.gate_proj.weight", d.ff, E, L.gate},
                {"mlp.up_proj.weight", d.ff, E, L.up},
                {"mlp.down_proj.weight", E, d.ff, L.down},
                {"attention_conv.kernel_projection.weight", dyn, E, L.conv_a},
                {"mlp_conv.kernel_projection.weight", dyn, E, L.conv_f}};
    for (const auto& m : mats)
        if (!r.mat(p + m.name, m.rows, m.K, m.m)) return false;
    // a call's matrices share one format (q, k and v; gate and up)
    if (L.k.fmt != L.q.fmt || L.v.fmt != L.q.fmt || L.up.fmt != L.gate.fmt) {
        r.err = "dflash2: layer " + std::to_string(l) + "'s projections of one product are stored in different types";
        return false;
    }
    const struct {
        const char* name;
        int64_t n;
        const float*& v;
    } vecs[] = {{"input_layernorm.weight", E, L.vecs.attn_norm},     {"post_attention_layernorm.weight", E, L.vecs.ffn_norm},
                {"self_attn.q_norm.weight", d.hd, L.vecs.q_norm},    {"self_attn.k_norm.weight", d.hd, L.vecs.k_norm},
                {"attention_conv.base_kernel", 4 * E, L.vecs.base_a}, {"mlp_conv.base_kernel", 4 * E, L.vecs.base_f}};
    for (const auto& v : vecs)
        if (!r.vec(p + v.name, v.n, v.v)) return false;
    return true;
}

// Every tensor the engine reads, to its place in `w`.
bool tensors(Record& r, const DflashGeometry& d, const Geometry& g, DflashWeights& w) {
    const int64_t E = g.n_embd;
    w.layers.assign((size_t) d.layers, DflashLayer{});
    if (!r.mat("fc.weight", E, E * (int64_t) d.readouts.size(), w.fc) || !r.vec("hidden_norm.weight", E, w.hidden_norm) ||
        !r.vec("norm.weight", E, w.norm) || !r.mat("candidate_selector.hidden_projection.weight", d.rank, E, w.sel_h) ||
        !r.table("candidate_selector.predecessor_codebook", g.n_vocab, d.rank, w.pred) ||
        !r.table("candidate_selector.successor_codebook", g.n_vocab, d.rank, w.succ))
        return false;
    for (int l = 0; l < d.layers; ++l)
        if (!layer_tensors(r, d, E, l, w.layers[(size_t) l])) return false;
    return true;
}

// The record's settings; a block whose rows see the rows after them is refused.
bool settings(const Json& rec, DflashGeometry& d, std::string& err) {
    std::string lacks;
    const auto miss = [&](bool missing, const char* k) {
        if (missing && lacks.empty()) lacks = k;
    };
    const auto whole = [&](const char* k) {
        bool ok = true;
        const int v = core::dflash2_int(rec, k, ok);
        miss(!ok, k);
        return v;
    };
    const auto real = [&](const char* k) {
        const Json* v = rec.get(k);
        miss(v == nullptr || !v->is_number(), k);
        return v != nullptr ? (float) v->num() : 0.f;
    };
    d.layers = whole("layers");
    d.block = whole("block");
    d.mask_id = whole("mask_token_id");
    d.window = whole("window");
    d.n_head = whole("heads");
    d.n_kv = whole("kv_heads");
    d.hd = whole("head_dim");
    d.ff = whole("ff");
    d.conv_group = whole("conv_group");
    d.rank = whole("rank");
    d.top_k = whole("top_k");
    d.theta = real("rope_theta");
    d.eps = real("eps");
    const Json* causal = rec.get("causal");
    miss(causal == nullptr || causal->type != Json::Type::Bool, "causal");
    if (!lacks.empty()) {
        err = "dflash2: meta.dflash2 lacks " + lacks;
        return false;
    }
    if (!causal->b) err = "dflash2: a block that is not causal";
    return causal->b;
}

// The sublayer a target layer names when the engine taps it: a mixer's, whose normed input is the tap, or the pattern's
// length, the final readout; else -1. An expert sublayer is its mixer's block, so no block has its number.
int readout(const Json& x, const Geometry& g) {
    const uint64_t n = g.pattern.size();
    if (x.type != Json::Type::Int || x.neg || x.u > n) return -1;
    if (x.u == n) return (int) n;
    for (const Block& b : g.blocks)
        if ((uint64_t) b.layer == x.u) return b.kind == Kind::Mlp ? -1 : b.layer;
    return -1;
}

// target_layers as the readouts, in the fc's order.
bool readouts(const Json& rec, const Geometry& g, DflashGeometry& d, std::string& err) {
    const Json* t = rec.get("target_layers");
    if (t == nullptr || !t->is_array() || t->items.empty()) {
        err = "dflash2: meta.dflash2 lacks target_layers";
        return false;
    }
    if (t->count != t->items.size()) {
        err = "dflash2: more target layers than the engine reads";
        return false;
    }
    d.readouts.clear();
    for (const Json& x : t->items) {
        const int l = readout(x, g);
        const std::string at = "dflash2: target_layers[" + std::to_string(d.readouts.size()) + "] ";
        if (l < 0) {
            err = at + "is no mixer's sublayer of " + g.pattern + " nor its length, the final readout";
            return false;
        }
        if (!d.readouts.empty() && l <= d.readouts.back()) {
            err = at + "does not come after the one before it";
            return false;
        }
        d.readouts.push_back(l);
    }
    return true;
}

// A block the verify window holds, the anchor and its drafts a row each, and a mask token of the vocabulary.
bool block_runs(const DflashGeometry& d, const Geometry& g) {
    return d.block >= 2 && d.block <= kRows && d.mask_id >= 0 && d.mask_id < g.n_vocab;
}
// The shared attention's heads (kernels::gqa_window_attn_segs).
bool attention_runs(const DflashGeometry& d) {
    return d.hd == 128 && d.n_head % d.n_kv == 0 && d.n_head / d.n_kv <= kernels::kGqaMaxGroup && d.theta > 0.f && d.eps > 0.f;
}
// The selector's candidates and codebook width (kernels::candidate_path).
bool selector_runs(const DflashGeometry& d) {
    return d.top_k >= 1 && d.top_k <= kernels::kLogprobMaxTop && d.rank % 32 == 0 && d.rank <= 1024;
}

// Whether the engine runs the drafter's shape; `err` names what it does not.
bool runs(const DflashGeometry& d, const Geometry& g, uint64_t section_bytes, std::string& err) {
    const int64_t taps = (int64_t) d.readouts.size();
    if (d.layers < 1 || !core::dflash2_shapes_bounded(g.n_embd, d.n_head, d.n_kv, d.hd, d.ff, d.conv_group, taps, d.rank, d.window))
        err = "dflash2: a drafter shape past the engine's limits";
    else if (!block_runs(d, g))
        err = "dflash2: a block of " + std::to_string(d.block) + " rows with mask token " + std::to_string(d.mask_id) +
              " (the engine verifies 2 to " + std::to_string(kRows) + " rows, the token one of the vocabulary's)";
    else if (!attention_runs(d))
        err = "dflash2: an attention the engine does not run (heads of 128, at most " + std::to_string(kernels::kGqaMaxGroup) +
              " to a KV head)";
    else if (!selector_runs(d))
        err = "dflash2: a selector the engine does not run (top_k at most " + std::to_string(kernels::kLogprobMaxTop) +
              ", a rank in 32s up to 1024)";
    else if (!core::dflash2_shapes_fit(g.n_embd, d.layers, d.n_head, d.n_kv, d.hd, d.ff, d.conv_group, taps, section_bytes))
        err = "dflash2: the drafter's shapes do not fit its section";
    else
        return true;
    return false;
}

// meta.dflash2 into `d`, its tensors' places into `w` and `at`.
bool resolve(const Json& meta, const Geometry& g, uint64_t section_bytes, DflashGeometry& d, DflashWeights& w, Places& at,
             std::string& err) {
    const Json* rec = meta.get("dflash2");
    if (rec == nullptr || !rec->is_object()) {
        err = "dflash2: the pack has no meta.dflash2";
        return false;
    }
    if (!settings(*rec, d, err) || !readouts(*rec, g, d, err) || !runs(d, g, section_bytes, err)) return false;
    const Json* table = rec->get("tensors");
    if (table == nullptr || !table->is_object()) {
        err = "dflash2: meta.dflash2 has no tensor table";
        return false;
    }
    Record r{*table, section_bytes, at, err};
    return tensors(r, d, g, w);
}

void* device_buf(std::vector<void*>& bufs, uint64_t bytes) {
    void* p = nullptr;
    if (cudaMalloc(&p, bytes) != cudaSuccess) return nullptr;
    bufs.push_back(p);
    return p;
}

// The section's bytes to `dev`, a piece at a time.
bool upload(const core::FileRange& section, uint64_t bytes, uint8_t* dev, std::string& err) {
    constexpr uint64_t kPiece = 64ull << 20;
    std::vector<uint8_t> host((size_t) std::min(bytes, kPiece));
    for (uint64_t off = 0; off < bytes; off += kPiece) {
        const uint64_t n = std::min(kPiece, bytes - off);
        if (!core::read_range_at(section, off, host.data(), n, err)) return false;
        cudaMemcpy(dev + off, host.data(), n, cudaMemcpyHostToDevice);
    }
    return true;
}

// Every tensor's pointer: the projections and the tables in the section at `base`, the vectors (their BF16 values widened)
// and the NVFP4 scales in `f32`.
void place(const Places& at, uint8_t* base, float* f32) {
    std::vector<float> host;
    host.reserve((size_t) at.floats());
    std::vector<uint16_t> raw;
    for (const Places::Vec& v : at.vecs) {
        raw.resize((size_t) v.n);
        cudaMemcpy(raw.data(), base + v.off, raw.size() * 2, cudaMemcpyDeviceToHost);
        *v.v = f32 + host.size();
        for (const uint16_t x : raw) host.push_back(kernels::f32_from_bf16(x));
    }
    for (const Places::Mat& m : at.mats) {
        m.m->w = base + m.off;
        if (m.m->fmt != wg::Format::Nvfp4) continue;
        m.m->scale = f32 + host.size();
        host.push_back(m.scale);
    }
    for (const Places::Table& t : at.tables) *t.t = reinterpret_cast<const uint16_t*>(base + t.off);
    cudaMemcpy(f32, host.data(), host.size() * 4, cudaMemcpyHostToDevice);
}

// The Q8_0 projections' blocks as Q8 planes in place, the same bytes, through a copy of the largest.
bool q8_planes(const Places& at) {
    uint64_t most = 0;
    for (const Places::Mat& m : at.mats)
        if (m.m->fmt == wg::Format::Q8) most = std::max(most, m.bytes);
    void* blocks = nullptr;
    if (most == 0) return true;
    if (cudaMalloc(&blocks, most) != cudaSuccess) return false;
    for (const Places::Mat& m : at.mats) {
        if (m.m->fmt != wg::Format::Q8) continue;
        cudaMemcpy(blocks, m.m->w, m.bytes, cudaMemcpyDeviceToDevice);
        wg::q8_planes(blocks, m.m->rows, m.m->K, const_cast<uint8_t*>(m.m->w), nullptr);
    }
    cudaDeviceSynchronize();
    cudaFree(blocks);
    return true;
}

}  // namespace

Dflash::~Dflash() {
    for (void* p : bufs_) cudaFree(p);
}

bool Dflash::parse(const Json& meta, const Geometry& g, uint64_t section_bytes, DflashGeometry& out, std::string& err) {
    DflashWeights w;
    Places at;
    return resolve(meta, g, section_bytes, out, w, at, err);
}

uint64_t Dflash::weight_bytes(const Pack& pack) {
    DflashGeometry d;
    DflashWeights w;
    Places at;
    std::string err;
    const uint64_t section = pack.file.range("dflash2").size();
    if (!resolve(pack.file.meta(), pack.geo, section, d, w, at, err)) return 0;
    return core::cuda_malloc_bytes(section) + core::cuda_malloc_bytes(at.floats() * 4);
}

bool Dflash::load(const Pack& pack, std::string& err) {
    const core::FileRange section = pack.file.range("dflash2");
    const uint64_t bytes = section.size();
    Places at;
    if (!resolve(pack.file.meta(), pack.geo, bytes, d_, w_, at, err)) return false;
    E_ = pack.geo.n_embd;
    uint8_t* base = static_cast<uint8_t*>(device_buf(bufs_, bytes));
    float* f32 = static_cast<float*>(device_buf(bufs_, at.floats() * 4));
    if (base == nullptr || f32 == nullptr) {
        err = "dflash2: the weights do not fit on the device";
        return false;
    }
    if (!upload(section, bytes, base, err)) return false;
    place(at, base, f32);
    if (!q8_planes(at) || cudaGetLastError() != cudaSuccess) {
        err = "dflash2: load failed on the device";
        return false;
    }
    basalt::log::info("basalt mistral5", "drafter: DFlash 2, %d layers, blocks of %d, %zu readouts, %.2f GiB on the card", d_.layers,
                      d_.block, d_.readouts.size(), (double) weight_bytes(pack) / (double) (1ull << 30));
    return true;
}

}  // namespace basalt::models::mistral5
