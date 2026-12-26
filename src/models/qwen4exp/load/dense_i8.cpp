// src/models/qwen4exp/load/dense_i8.cpp - see dense_i8.hpp.
#include "dense_i8.hpp"

#include "basalt/core/loader.hpp"
#include "basalt/core/weights.hpp"
#include "basalt/kernels/native_mmvq.hpp"
#include "basalt/models/qwen4exp/decode/gdn_head_split.hpp"
#include "basalt/models/qwen4exp/decode/layout.hpp"
#include "basalt/models/qwen4exp/decode/native_dense.hpp"
#include "basalt/platform/file.hpp"

#include <cuda_runtime.h>
#include <cstdio>
#include <cstring>

namespace basalt::models::qwen4exp {
namespace {

enum class TpShardKind { Replicate, RowHalf, ColHalf, RowGdnQkv, RowGdnGate, ColGdnOut };

std::string tensor_suffix(const std::string& name) {
    if (name.rfind("blk.", 0) != 0) return {};
    const size_t dot = name.find('.', 4);
    return dot == std::string::npos ? std::string{} : name.substr(dot + 1);
}

TpShardKind shard_kind_of(const std::string& name) {
    const std::string s = tensor_suffix(name);
    if (s == "attn_qkv.weight") return TpShardKind::RowGdnQkv;
    if (s == "attn_gate.weight") return TpShardKind::RowGdnGate;
    if (s == "ssm_out.weight") return TpShardKind::ColGdnOut;
    if (s == "attn_q.weight" || s == "attn_k.weight" || s == "attn_v.weight" ||
        s == "ffn_gate_shexp.weight" || s == "ffn_up_shexp.weight")
        return TpShardKind::RowHalf;
    if (s == "attn_output.weight" || s == "ffn_down_shexp.weight")
        return TpShardKind::ColHalf;
    return TpShardKind::Replicate;
}

void sharded_dims(const DenseI8::Tensor& t, TpShardKind k, uint64_t& in_sub, uint64_t& out_sub) {
    switch (k) {
        case TpShardKind::RowHalf:
        case TpShardKind::RowGdnQkv:
        case TpShardKind::RowGdnGate:
            in_sub = t.in;
            out_sub = t.out / 2;
            break;
        case TpShardKind::ColHalf:
        case TpShardKind::ColGdnOut:
            in_sub = t.in / 2;
            out_sub = t.out;
            break;
        case TpShardKind::Replicate:
            in_sub = t.in;
            out_sub = t.out;
            break;
    }
}

uint64_t align_up(uint64_t v, uint64_t a) { return (v + a - 1) / a * a; }

}  // namespace

basalt::core::ModelGeometry tp2_geometry(const basalt::core::ModelGeometry& g_full) {
    basalt::core::ModelGeometry g = g_full;
    g.ssm_k_heads = g_full.ssm_k_heads / 2;
    g.ssm_v_heads = g_full.ssm_v_heads / 2;
    g.ssm_conv_channels = 2 * g.ssm_k_heads * g.ssm_state_size + g.ssm_v_heads * g.ssm_state_size;
    g.ssm_value_dim = g.ssm_v_heads * g.ssm_state_size;
    g.n_head = g_full.n_head / 2;
    g.n_head_kv = g_full.n_head_kv / 2;
    g.shared_ff = g_full.n_ff / 2;
    return g;
}

bool DenseI8::place(const basalt::core::ModelFile& mf, basalt::core::WeightTable& wt, uint8_t* block, int64_t lb, int64_t le,
                    bool outside, int dev, void* q8_1, basalt::core::LoadPlan& reads, std::string& err) const {
    const basalt::core::FileRange r = mf.range(section_);
    if (r.empty()) {
        err = "dense_i8: the pack has no " + section_ + " section";
        return false;
    }
    const int file = reads.file(r.path);
    for (const Placed& p : place_plan(lb, le, outside)) {
        const Tensor& t = *p.t;
        const basalt::core::WeightRef* ref = wt.find(t.name);
        if (ref == nullptr) {
            err = "dense_i8: " + t.name + " is in the dense index but not in the weight table";
            return false;
        }
        if (ref->ne0 != (int64_t) t.in || ref->ne1 != (int64_t) t.out || t.in % 128 != 0 || t.out % 128 != 0) {
            err = "dense_i8: " + t.name + " is " + std::to_string(t.out) + " x " + std::to_string(t.in) + " in the index, " +
                  std::to_string(ref->ne1) + " x " + std::to_string(ref->ne0) + " in the model";
            return false;
        }
        uint8_t* codes = block + p.at;
        uint8_t* scales = codes + t.codes_bytes();
        basalt::core::LoadItem c;
        c.file = file;
        c.off = r.offset + t.offset;
        c.bytes = t.in * t.out;
        c.dev = codes;
        c.device = dev;
        reads.add(c);
        basalt::core::LoadItem sc = c;
        sc.off = r.offset + t.scales_offset;
        sc.bytes = t.out * 4;
        sc.dev = scales;
        reads.add(sc);
        wt.set_i8(t.name, codes, scales);
        // decode reads the same copy as a native matrix of the int8-row form, the scales right after the codes
        if (q8_1 != nullptr && basalt::core::NativeDense::projection_name(t.name) &&
            !wt.set_native(t.name, codes, basalt::kernels::kNativeI8Row, q8_1)) {
            err = "dense_i8: " + t.name + " also has GGUF blocks loaded";
            return false;
        }
    }
    return true;
}

uint64_t DenseI8::bytes_tp2(const basalt::core::ModelGeometry& /*g_full*/) const {
    uint64_t total = 0;
    for (const Tensor& t : t_) {
        uint64_t in_sub = 0, out_sub = 0;
        sharded_dims(t, shard_kind_of(t.name), in_sub, out_sub);
        total += align_up(in_sub * out_sub, kAlign) + align_up(out_sub * 4, kAlign);
    }
    return total;
}

bool DenseI8::place_tp2_pair(const basalt::core::ModelFile& mf, basalt::core::WeightTable& wt0, uint8_t* block0,
                             void* q8_1_0, basalt::core::WeightTable& wt1, uint8_t* block1, void* q8_1_1,
                             const basalt::core::ModelGeometry& g_full, basalt::core::LoadPlan& reads,
                             std::string& err) const {
    const basalt::core::FileRange r = mf.range(section_);
    if (r.empty()) {
        err = "dense_i8 (tp2): the pack has no " + section_ + " section";
        return false;
    }
    const int file = reads.file(r.path);
    FILE* fp = basalt::platform::open_file_utf8(r.path, "rb");
    if (fp == nullptr) {
        err = "dense_i8 (tp2): cannot open " + r.path;
        return false;
    }
    std::vector<uint8_t> raw, col0, col1;
    uint64_t at = 0;
    const basalt::core::GdnHeadSlice sl0{(int) g_full.ssm_k_heads, (int) g_full.ssm_v_heads,
                                         (int) g_full.ssm_state_size, 0, (int) (g_full.ssm_k_heads / 2)};
    const basalt::core::GdnHeadSlice sl1{(int) g_full.ssm_k_heads, (int) g_full.ssm_v_heads,
                                         (int) g_full.ssm_state_size, (int) (g_full.ssm_k_heads / 2),
                                         (int) (g_full.ssm_k_heads / 2)};
    const std::vector<basalt::core::GdnRun> qkv_runs[2] = {basalt::core::gdn_qkv_runs(sl0),
                                                           basalt::core::gdn_qkv_runs(sl1)};
    const std::vector<basalt::core::GdnRun> vh_runs[2] = {basalt::core::gdn_vhead_runs(sl0, g_full.ssm_state_size),
                                                          basalt::core::gdn_vhead_runs(sl1, g_full.ssm_state_size)};

    basalt::core::WeightTable* wts[2] = {&wt0, &wt1};
    uint8_t* blocks[2] = {block0, block1};
    void* q8s[2] = {q8_1_0, q8_1_1};

    for (const Tensor& t : t_) {
        const TpShardKind kind = shard_kind_of(t.name);
        uint64_t in_sub = 0, out_sub = 0;
        sharded_dims(t, kind, in_sub, out_sub);
        if (in_sub % 128 != 0 || out_sub % 128 != 0 || (in_sub * out_sub) % kAlign != 0) {
            std::fclose(fp);
            err = "dense_i8 (tp2): " + t.name + " sharded shape " + std::to_string(out_sub) + " x " +
                  std::to_string(in_sub) + " is not aligned";
            return false;
        }
        const uint64_t cb = align_up(in_sub * out_sub, kAlign);
        const uint64_t sb = align_up(out_sub * 4, kAlign);

        for (int rank = 0; rank < 2; ++rank) {
            const basalt::core::WeightRef* ref = wts[rank]->find(t.name);
            if (ref == nullptr) {
                std::fclose(fp);
                err = "dense_i8 (tp2): " + t.name + " is missing from rank " + std::to_string(rank) + " weight table";
                return false;
            }
            if (ref->ne0 != (int64_t) t.in || ref->ne1 != (int64_t) t.out) {
                std::fclose(fp);
                err = "dense_i8 (tp2): " + t.name + " shape mismatch";
                return false;
            }
        }

        const bool is_col = (kind == TpShardKind::ColHalf || kind == TpShardKind::ColGdnOut);
        if (is_col) {
            const size_t full_bytes = (size_t) (t.in * t.out);
            const size_t sub_bytes = (size_t) (in_sub * out_sub);
            raw.resize(full_bytes);
            col0.resize(sub_bytes);
            col1.resize(sub_bytes);
            if (basalt::platform::fseek64(fp, (int64_t) (r.offset + t.offset), SEEK_SET) != 0 ||
                std::fread(raw.data(), 1, full_bytes, fp) != full_bytes) {
                std::fclose(fp);
                err = "dense_i8 (tp2): failed reading column-sliced tensor " + t.name;
                return false;
            }
            if (kind == TpShardKind::ColGdnOut) {
                basalt::core::gdn_gather_cols(raw.data(), (int64_t) t.out, (int64_t) t.in, 1, 1, vh_runs[0],
                                              col0.data());
                basalt::core::gdn_gather_cols(raw.data(), (int64_t) t.out, (int64_t) t.in, 1, 1, vh_runs[1],
                                              col1.data());
            } else {
                const uint64_t half = t.in / 2;
                for (uint64_t row = 0; row < t.out; ++row) {
                    std::memcpy(col0.data() + row * half, raw.data() + row * t.in, (size_t) half);
                    std::memcpy(col1.data() + row * half, raw.data() + row * t.in + half, (size_t) half);
                }
            }
            const uint8_t* hbufs[2] = {col0.data(), col1.data()};
            for (int rank = 0; rank < 2; ++rank) {
                uint8_t* codes = blocks[rank] + at;
                uint8_t* scales = codes + cb;
                cudaSetDevice(rank);
                if (cudaMemcpy(codes, hbufs[rank], sub_bytes, cudaMemcpyHostToDevice) != cudaSuccess) {
                    cudaSetDevice(0);
                    std::fclose(fp);
                    err = "dense_i8 (tp2): cudaMemcpy failed for " + t.name;
                    return false;
                }
                // Both ranks keep full [out] FP32 row scales for exact partial dot products
                basalt::core::LoadItem sc;
                sc.file = file;
                sc.off = r.offset + t.scales_offset;
                sc.bytes = t.out * 4;
                sc.dev = scales;
                sc.device = rank;
                reads.add(sc);
            }
            cudaSetDevice(0);
        } else {
            for (int rank = 0; rank < 2; ++rank) {
                uint8_t* codes = blocks[rank] + at;
                uint8_t* scales = codes + cb;
                if (kind == TpShardKind::Replicate) {
                    basalt::core::LoadItem c;
                    c.file = file;
                    c.off = r.offset + t.offset;
                    c.bytes = t.in * t.out;
                    c.dev = codes;
                    c.device = rank;
                    reads.add(c);
                    basalt::core::LoadItem sc = c;
                    sc.off = r.offset + t.scales_offset;
                    sc.bytes = t.out * 4;
                    sc.dev = scales;
                    reads.add(sc);
                } else if (kind == TpShardKind::RowHalf) {
                    const uint64_t r0 = rank == 0 ? 0 : out_sub;
                    basalt::core::LoadItem c;
                    c.file = file;
                    c.off = r.offset + t.offset + r0 * t.in;
                    c.bytes = out_sub * t.in;
                    c.dev = codes;
                    c.device = rank;
                    reads.add(c);
                    basalt::core::LoadItem sc = c;
                    sc.off = r.offset + t.scales_offset + r0 * 4;
                    sc.bytes = out_sub * 4;
                    sc.dev = scales;
                    reads.add(sc);
                } else {
                    const auto& runs = (kind == TpShardKind::RowGdnQkv) ? qkv_runs[rank] : vh_runs[rank];
                    uint64_t dst_row = 0;
                    for (const basalt::core::GdnRun& run : runs) {
                        basalt::core::LoadItem c;
                        c.file = file;
                        c.off = r.offset + t.offset + (uint64_t) run.start * t.in;
                        c.bytes = (uint64_t) run.len * t.in;
                        c.dev = codes + dst_row * t.in;
                        c.device = rank;
                        reads.add(c);
                        basalt::core::LoadItem sc = c;
                        sc.off = r.offset + t.scales_offset + (uint64_t) run.start * 4;
                        sc.bytes = (uint64_t) run.len * 4;
                        sc.dev = scales + dst_row * 4;
                        reads.add(sc);
                        dst_row += (uint64_t) run.len;
                    }
                }
            }
        }

        for (int rank = 0; rank < 2; ++rank) {
            uint8_t* codes = blocks[rank] + at;
            uint8_t* scales = codes + cb;
            wts[rank]->set_shape(t.name, (int64_t) in_sub, (int64_t) out_sub);
            wts[rank]->set_i8(t.name, codes, scales);
            if (q8s[rank] != nullptr && basalt::core::NativeDense::projection_name(t.name) &&
                !wts[rank]->set_native(t.name, codes, basalt::kernels::kNativeI8Row, q8s[rank])) {
                std::fclose(fp);
                err = "dense_i8 (tp2): " + t.name + " also has GGUF blocks loaded";
                return false;
            }
        }
        at += cb + sb;
    }

    std::fclose(fp);
    return true;
}

bool tp2_shard_arena_weights(basalt::core::WeightTable& wt, const basalt::core::ModelGeometry& g_full, int rank, int dev,
                             void*& out_buf, std::string& err) {
    out_buf = nullptr;
    const basalt::core::GdnHeadSlice sl{(int) g_full.ssm_k_heads, (int) g_full.ssm_v_heads,
                                        (int) g_full.ssm_state_size,
                                        rank * (int) (g_full.ssm_k_heads / 2), (int) (g_full.ssm_k_heads / 2)};
    const std::vector<basalt::core::GdnRun> qkv_runs = basalt::core::gdn_qkv_runs(sl);
    const std::vector<basalt::core::GdnRun> vh_runs = basalt::core::gdn_vhead_runs(sl, 1);

    struct SliceJob {
        std::string name;
        const basalt::core::WeightRef* ref;
        const std::vector<basalt::core::GdnRun>* runs;
        size_t row_bytes;
        int64_t new_ne0;
        int64_t new_ne1;
        uint64_t dst_off;
        uint64_t dst_bytes;
    };
    std::vector<SliceJob> jobs;
    uint64_t total = 0;

    auto add_job = [&](const std::string& name, const std::vector<basalt::core::GdnRun>& runs, bool is_1d) -> bool {
        const basalt::core::WeightRef* ref = wt.find(name);
        if (ref == nullptr || ref->data == nullptr) {
            err = "tp2_shard_arena_weights: missing " + name;
            return false;
        }
        const size_t eb = (ref->kind == basalt::core::WeightKind::F32) ? 4u : 2u;
        const int64_t sub_len = basalt::core::gdn_runs_len(runs);
        const size_t row_bytes = is_1d ? eb : (size_t) ref->ne0 * eb;
        const uint64_t dst_bytes = (uint64_t) sub_len * (uint64_t) row_bytes;
        const int64_t new_ne0 = is_1d ? sub_len : ref->ne0;
        const int64_t new_ne1 = is_1d ? ref->ne1 : sub_len;
        jobs.push_back({name, ref, &runs, row_bytes, new_ne0, new_ne1, total, dst_bytes});
        total += align_up(dst_bytes, 256);
        return true;
    };

    for (int64_t l = 0; l < g_full.n_layers; ++l) {
        if (basalt::core::is_qsa_layer(g_full, l)) continue;
        const std::string p = "blk." + std::to_string(l) + ".";
        if (!add_job(p + "ssm_conv1d.weight", qkv_runs, false) ||
            !add_job(p + "ssm_alpha.weight", vh_runs, false) ||
            !add_job(p + "ssm_beta.weight", vh_runs, false) ||
            !add_job(p + "ssm_a", vh_runs, true) ||
            !add_job(p + "ssm_dt.bias", vh_runs, true))
            return false;
    }

    if (total == 0) return true;
    cudaSetDevice(dev);
    if (cudaMalloc(&out_buf, (size_t) total) != cudaSuccess) {
        cudaSetDevice(0);
        err = "tp2_shard_arena_weights: cudaMalloc failed (" + std::to_string(total) + " B)";
        return false;
    }
    uint8_t* base = static_cast<uint8_t*>(out_buf);
    for (const SliceJob& j : jobs) {
        uint8_t* dst = base + j.dst_off;
        const uint8_t* src = static_cast<const uint8_t*>(j.ref->data);
        uint64_t off = 0;
        for (const basalt::core::GdnRun& run : *j.runs) {
            const size_t n = (size_t) run.len * j.row_bytes;
            if (cudaMemcpy(dst + off, src + (size_t) run.start * j.row_bytes, n, cudaMemcpyDeviceToDevice) != cudaSuccess) {
                cudaFree(out_buf);
                out_buf = nullptr;
                cudaSetDevice(0);
                err = "tp2_shard_arena_weights: D2D memcpy failed for " + j.name;
                return false;
            }
            off += n;
        }
        wt.set_shape(j.name, j.new_ne0, j.new_ne1, dst, j.dst_bytes);
    }
    cudaDeviceSynchronize();
    cudaSetDevice(0);
    return true;
}

}  // namespace basalt::models::qwen4exp
