// src/models/qwen35/tensor_load.cpp - two-card tensor-parallel weight sharding for dense qwen35 (NVFP4_PLANES row/col slicing).
#include "models/qwen35/loaded.hpp"
#include "models/qwen35/sizing.hpp"
#include "basalt/kernels/nvfp4_planes.hpp"

#include <cstring>

namespace basalt::models::qwen35 {

void Loaded::queue_range(const GgufFile& gg, uint64_t rel_off, uint64_t bytes, void* dst) {
    core::LoadItem it;
    it.file = plan_file_;
    it.off = gg.data_start() + rel_off;
    it.bytes = bytes;
    it.dev = dst;
    cudaGetDevice(&it.device);
    queue_to_->add(it);
}

bool Loaded::tp_linear_row_blocks(const GgufFile& gg, const std::string& base, int64_t full_rows, int64_t cols,
                                  const std::vector<std::pair<int64_t, int64_t>>& blocks, dense::Linear& out, std::string& err) {
    const std::string wn = base + ".weight";
    const auto it = tensors_.find(wn);
    if (it == tensors_.end()) { err = "qwen35 tp: missing " + wn; return false; }
    const TensorInfo& t = it->second;
    if ((int) t.type != kTypeNvfp4Planes || (int64_t) t.elements() != full_rows * cols) {
        err = "qwen35 tp: " + wn + " must be NVFP4_PLANES of expected shape";
        return false;
    }
    int64_t out_rows = 0;
    for (const auto& b : blocks) out_rows += b.second;
    if (!kernels::nvfp4p::fits(out_rows, cols)) {
        err = "qwen35 tp: " + wn + " sliced shape does not fit NVFP4_PLANES";
        return false;
    }
    const uint64_t dst_bytes = kernels::nvfp4p::bytes(out_rows, cols);
    void* d = take(dst_bytes, wn, err);
    if (!d) return false;
    const uint64_t src_scale_off = kernels::nvfp4p::scale_offset(full_rows, cols);
    const uint64_t dst_scale_off = kernels::nvfp4p::scale_offset(out_rows, cols);
    const uint64_t row_code_bytes = (uint64_t) cols / 2;
    const uint64_t rb_scale_bytes = (uint64_t) (cols / 64) * 512ull;

    uint64_t c_at = 0, s_at = 0;
    for (const auto& [r0, nr] : blocks) {
        const uint64_t cb = (uint64_t) nr * row_code_bytes;
        const uint64_t sb = (uint64_t) (nr / 128) * rb_scale_bytes;
        queue_range(gg, t.offset + (uint64_t) r0 * row_code_bytes, cb, (char*) d + c_at);
        queue_range(gg, t.offset + src_scale_off + (uint64_t) (r0 / 128) * rb_scale_bytes, sb,
                    (char*) d + dst_scale_off + s_at);
        c_at += cb;
        s_at += sb;
    }
    dev_bytes_ += dst_bytes;
    out.type = kTypeNvfp4Planes;
    out.w = d;
    out.rows = out_rows;
    out.cols = cols;
    out.scale = nullptr;
    out.row_scales = nullptr;
    if (tensors_.count(base + ".scale")) {
        out.scale = floats(gg, base + ".scale", 1, err);
        if (!out.scale) return false;
    }
    return true;
}

bool Loaded::tp_linear_col_pair(const GgufFile& gg, const std::string& base, int64_t rows, int64_t full_cols,
                                bool gdn_v_groups, dense::Linear& out0, dense::Linear& out1, std::string& err) {
    const std::string wn = base + ".weight";
    const auto it = tensors_.find(wn);
    if (it == tensors_.end()) { err = "qwen35 tp: missing " + wn; return false; }
    const TensorInfo& t = it->second;
    if ((int) t.type != kTypeNvfp4Planes || (int64_t) t.elements() != rows * full_cols) {
        err = "qwen35 tp: " + wn + " must be NVFP4_PLANES of expected shape";
        return false;
    }
    const int64_t half_cols = full_cols / 2;
    const uint64_t half_bytes = kernels::nvfp4p::bytes(rows, half_cols);

    void* d0 = nullptr;
    void* d1 = nullptr;
    {
        const core::OnDevice on(tp_dev0_);
        cur_block_ = tp_blk0_;
        d0 = take(half_bytes, wn, err);
        if (!d0) return false;
        tp_bytes0_ += half_bytes;
        out0 = {kTypeNvfp4Planes, d0, rows, half_cols, nullptr, nullptr};
        if (tensors_.count(base + ".scale")) {
            out0.scale = floats(gg, base + ".scale", 1, err);
            if (!out0.scale) return false;
        }
    }
    {
        const core::OnDevice on(tp_dev1_);
        cur_block_ = tp_blk1_;
        const uint64_t before = dev_bytes_;
        d1 = take(half_bytes, wn, err);
        if (!d1) return false;
        tp_bytes1_ += half_bytes;
        out1 = {kTypeNvfp4Planes, d1, rows, half_cols, nullptr, nullptr};
        if (tensors_.count(base + ".scale")) {
            out1.scale = floats(gg, base + ".scale", 1, err);
            if (!out1.scale) return false;
        }
        tp_bytes1_ += (dev_bytes_ - before);
        dev_bytes_ = before;
    }
    tp_col_jobs_.push_back({gg.data_start() + t.offset, rows, full_cols, d0, d1, gdn_v_groups});
    return true;
}

const void* Loaded::tp_slice_elems(const GgufFile& gg, const std::string& name, int type, int64_t full_elems, size_t es,
                                   const std::vector<std::pair<int64_t, int64_t>>& ranges, std::string& err) {
    const TensorInfo* t = need(gg, name, type, full_elems, err);
    if (!t) return nullptr;
    uint64_t tot_elems = 0;
    for (const auto& r : ranges) tot_elems += (uint64_t) r.second;
    const uint64_t bytes = tot_elems * es;
    void* d = take(bytes, name, err);
    if (!d) return nullptr;
    uint64_t at = 0;
    for (const auto& [e0, ne] : ranges) {
        const uint64_t nb = (uint64_t) ne * es;
        queue_range(gg, t->offset + (uint64_t) e0 * es, nb, (char*) d + at);
        at += nb;
    }
    dev_bytes_ += bytes;
    return d;
}

bool Loaded::tp_exec_col_slices(std::string& err) {
    if (tp_col_jobs_.empty()) return true;
    std::FILE* fp = platform::open_file_utf8(tp_pack_path_, "rb");
    if (!fp) { err = "qwen35 tp: cannot reopen pack " + tp_pack_path_; return false; }
    std::vector<uint8_t> src, dst0, dst1;
    for (const TpColSliceJob& j : tp_col_jobs_) {
        const int64_t R = j.rows, K = j.full_cols, KH = K / 2;
        const size_t full_b = kernels::nvfp4p::bytes(R, K);
        const size_t half_b = kernels::nvfp4p::bytes(R, KH);
        src.resize(full_b);
        dst0.resize(half_b);
        dst1.resize(half_b);
        if (platform::fseek64(fp, (int64_t) j.file_off, SEEK_SET) != 0 || std::fread(src.data(), 1, full_b, fp) != full_b) {
            std::fclose(fp);
            err = "qwen35 tp: failed reading col-sliced NVFP4 tensor";
            return false;
        }
        const uint8_t* sc_src = src.data() + kernels::nvfp4p::scale_offset(R, K);
        uint8_t* sc_d0 = dst0.data() + kernels::nvfp4p::scale_offset(R, KH);
        uint8_t* sc_d1 = dst1.data() + kernels::nvfp4p::scale_offset(R, KH);
        const size_t row_full = (size_t) K / 2;
        const size_t row_half = (size_t) KH / 2;
        const int64_t nrb = R / 128;
        const int64_t tiles_full = K / 64;
        const int64_t tiles_half = KH / 64;

        if (!j.gdn_v_groups) {
            for (int64_t r = 0; r < R; ++r) {
                std::memcpy(dst0.data() + (size_t) r * row_half, src.data() + (size_t) r * row_full, row_half);
                std::memcpy(dst1.data() + (size_t) r * row_half, src.data() + (size_t) r * row_full + row_half, row_half);
            }
            const size_t rb_half_b = (size_t) tiles_half * 512ull;
            for (int64_t rb = 0; rb < nrb; ++rb) {
                const uint8_t* base = sc_src + (size_t) rb * (size_t) tiles_full * 512ull;
                std::memcpy(sc_d0 + (size_t) rb * rb_half_b, base, rb_half_b);
                std::memcpy(sc_d1 + (size_t) rb * rb_half_b, base + rb_half_b, rb_half_b);
            }
        } else {
            // GDN ssm_out: 3 value groups x 2 ranks, strided across key-head halves
            const int64_t grp_cols = K / 6;
            const size_t grp_code_b = (size_t) grp_cols / 2;
            const size_t grp_tiles = (size_t) (grp_cols / 64);
            const size_t grp_sc_b = grp_tiles * 512ull;
            for (int64_t r = 0; r < R; ++r) {
                const uint8_t* sr = src.data() + (size_t) r * row_full;
                uint8_t* d0r = dst0.data() + (size_t) r * row_half;
                uint8_t* d1r = dst1.data() + (size_t) r * row_half;
                for (int g = 0; g < 3; ++g) {
                    std::memcpy(d0r + (size_t) g * grp_code_b, sr + (size_t) (2 * g) * grp_code_b, grp_code_b);
                    std::memcpy(d1r + (size_t) g * grp_code_b, sr + (size_t) (2 * g + 1) * grp_code_b, grp_code_b);
                }
            }
            const size_t rb_half_b = (size_t) tiles_half * 512ull;
            for (int64_t rb = 0; rb < nrb; ++rb) {
                const uint8_t* base = sc_src + (size_t) rb * (size_t) tiles_full * 512ull;
                uint8_t* s0 = sc_d0 + (size_t) rb * rb_half_b;
                uint8_t* s1 = sc_d1 + (size_t) rb * rb_half_b;
                for (int g = 0; g < 3; ++g) {
                    std::memcpy(s0 + (size_t) g * grp_sc_b, base + (size_t) (2 * g) * grp_sc_b, grp_sc_b);
                    std::memcpy(s1 + (size_t) g * grp_sc_b, base + (size_t) (2 * g + 1) * grp_sc_b, grp_sc_b);
                }
            }
        }
        {
            const core::OnDevice on(tp_dev0_);
            if (cudaMemcpy(j.d0, dst0.data(), half_b, cudaMemcpyHostToDevice) != cudaSuccess) {
                std::fclose(fp);
                err = "qwen35 tp: cudaMemcpy H2D rank 0 failed";
                return false;
            }
        }
        {
            const core::OnDevice on(tp_dev1_);
            if (cudaMemcpy(j.d1, dst1.data(), half_b, cudaMemcpyHostToDevice) != cudaSuccess) {
                std::fclose(fp);
                err = "qwen35 tp: cudaMemcpy H2D rank 1 failed";
                return false;
            }
        }
    }
    std::fclose(fp);
    tp_col_jobs_.clear();
    return true;
}

bool Loaded::plan_tensor_load(const GgufFile& gg, const std::string& path, const dense::Geometry& g, dense::Options& o,
                              const dense::BlockDrafter& bd_meta, const model::LoadRequest& req, dense::Weights& w0,
                              uint64_t embd_bytes, std::string& err) {
    if (moe_) { err = "qwen35moe: gpu-mode tensor is supported for dense qwen35 only"; return false; }
    if (req.gpus.cards.size() != 2) { err = "qwen35: gpu-mode tensor requires exactly 2 GPUs"; return false; }
    if (o.kv_fp4 || o.kv_k8v5) { err = "qwen35: gpu-mode tensor requires --kv int8 or --kv fp16"; return false; }
    if (g.n_head % 2 || g.n_kv % 2 || g.gdn_k_heads != 16 || g.gdn_v_heads != 48 || g.n_ff % 2) {
        err = "qwen35: model geometry not divisible for 2-GPU tensor parallel";
        return false;
    }
    tensor_mode_ = true;
    tp_dev0_ = req.gpus.cards[0].device;
    tp_dev1_ = req.gpus.cards[1].device;
    tp_pack_path_ = path;

    dense::Geometry g_tp = g;
    g_tp.n_head = g.n_head / 2;
    g_tp.n_kv = g.n_kv / 2;
    g_tp.gdn_k_heads = g.gdn_k_heads / 2;
    g_tp.gdn_v_heads = g.gdn_v_heads / 2;
    g_tp.n_ff = g.n_ff / 2;
    if (std::string gerr = g_tp.check(); !gerr.empty()) { err = "qwen35 tp: " + gerr; return false; }

    uint64_t layer_tot = 0, fixed0_tot = 0;
    for (const TensorInfo& t : gg.tensors()) {
        if (t.name.starts_with("blk.")) layer_tot += weight_bytes(t);
        else if (on_card(t.name, o, 0, g.n_layers)) fixed0_tot += weight_bytes(t);
    }
    const uint64_t r0_block = (layer_tot / 2) + fixed0_tot + (10ull << 20);
    const uint64_t r1_block = (layer_tot / 2) + (10ull << 20);

    auto alloc_block = [&](int dev, uint64_t bytes) -> size_t {
        const core::OnDevice on(dev);
        Block b;
        b.dev = dev;
        b.size = bytes;
        if (cudaMalloc((void**) &b.base, bytes) != cudaSuccess) {
            (void) cudaGetLastError();
            err = "qwen35 tp: out of VRAM for " + std::to_string((unsigned long long) (bytes >> 20)) + " MiB on CUDA" + std::to_string(dev);
            return kNoBlock;
        }
        blocks_.push_back(b);
        return blocks_.size() - 1;
    };
    tp_blk0_ = alloc_block(tp_dev0_, r0_block);
    if (tp_blk0_ == kNoBlock) return false;
    tp_blk1_ = alloc_block(tp_dev1_, r1_block);
    if (tp_blk1_ == kNoBlock) return false;

    {
        const core::OnDevice on(tp_dev0_);
        cur_block_ = tp_blk0_;
        w0.out_norm = floats(gg, "output_norm.weight", g.n_embd, err);
        if (!w0.out_norm || !linear(gg, "output", g.n_vocab, g.n_embd, w0.head, err)) return false;
    }

    const int H = g.n_embd;
    const int AQ = g.n_head * g.head_dim;
    const int KV = g.n_kv * g.head_dim;
    const int C = g.conv_channels();
    const int VD = g.value_width();
    const int HV = g.gdn_v_heads;
    const int HK = g.gdn_k_heads;
    const int S = g.gdn_state;
    const int HK_H = HK / 2;
    const int G = HV / HK;

    std::vector<std::pair<int64_t, int64_t>> qkv_b0 = {{0, HK_H * S}, {HK * S, HK_H * S}};
    std::vector<std::pair<int64_t, int64_t>> qkv_b1 = {{HK_H * S, HK_H * S}, {(HK + HK_H) * S, HK_H * S}};
    std::vector<std::pair<int64_t, int64_t>> z_b0, z_b1, hv_b0, hv_b1, wab_b0, wab_b1;
    for (int gi = 0; gi < G; ++gi) {
        const int64_t v0 = (int64_t) (gi * HK) * S;
        const int64_t v1 = (int64_t) (gi * HK + HK_H) * S;
        qkv_b0.push_back({(int64_t) 2 * HK * S + v0, (int64_t) HK_H * S});
        qkv_b1.push_back({(int64_t) 2 * HK * S + v1, (int64_t) HK_H * S});
        z_b0.push_back({v0, (int64_t) HK_H * S});
        z_b1.push_back({v1, (int64_t) HK_H * S});
        hv_b0.push_back({(int64_t) gi * HK, HK_H});
        hv_b1.push_back({(int64_t) gi * HK + HK_H, HK_H});
        wab_b0.push_back({(int64_t) gi * HK * H, (int64_t) HK_H * H});
        wab_b1.push_back({(int64_t) (gi * HK + HK_H) * H, (int64_t) HK_H * H});
    }
    std::vector<std::pair<int64_t, int64_t>> conv_b0, conv_b1;
    for (const auto& [r0, nr] : qkv_b0) conv_b0.push_back({r0 * g.gdn_conv, nr * g.gdn_conv});
    for (const auto& [r0, nr] : qkv_b1) conv_b1.push_back({r0 * g.gdn_conv, nr * g.gdn_conv});

    dense::Weights w1;
    if (embd_) {
        const core::OnDevice on(tp_dev1_);
        void* d_emb1 = nullptr;
        if (cudaHostGetDevicePointer(&d_emb1, embd_, 0) != cudaSuccess) {
            err = "qwen35 tp: cudaHostGetDevicePointer failed for rank 1 embedding";
            return false;
        }
        w1.embd = static_cast<const uint16_t*>(d_emb1);
    } else {
        w1.embd = w0.embd;
    }

    for (int il = 0; il < g.n_layers; ++il) {
        dense::Layer L0, L1;
        L0.kind = L1.kind = g.kinds[(size_t) il];
        const std::string p = "blk." + std::to_string(il) + ".";

        {
            const core::OnDevice on(tp_dev0_);
            cur_block_ = tp_blk0_;
            L0.attn_norm = floats(gg, p + "attn_norm.weight", H, err);
            L0.ffn_norm = floats(gg, p + "post_attention_norm.weight", H, err);
            if (!L0.attn_norm || !L0.ffn_norm) return false;
        }
        {
            const core::OnDevice on(tp_dev1_);
            cur_block_ = tp_blk1_;
            const uint64_t before = dev_bytes_;
            L1.attn_norm = floats(gg, p + "attn_norm.weight", H, err);
            L1.ffn_norm = floats(gg, p + "post_attention_norm.weight", H, err);
            if (!L1.attn_norm || !L1.ffn_norm) return false;
            tp_bytes1_ += dev_bytes_ - before;
            dev_bytes_ = before;
        }

        if (L0.kind == dense::Mixer::Gdn) {
            {
                const core::OnDevice on(tp_dev0_);
                cur_block_ = tp_blk0_;
                if (!tp_linear_row_blocks(gg, p + "attn_qkv", C, H, qkv_b0, L0.qkv, err) ||
                    !tp_linear_row_blocks(gg, p + "attn_gate", VD, H, z_b0, L0.z, err)) return false;
                const uint64_t ab_half = (uint64_t) (HV / 2) * (uint64_t) H * 2ull;
                void* dab = take(2 * ab_half, p + "ssm_ab", err);
                if (!dab) return false;
                const TensorInfo* ta = need(gg, p + "ssm_alpha.weight", kTypeBf16, (int64_t) HV * H, err);
                const TensorInfo* tb = ta ? need(gg, p + "ssm_beta.weight", kTypeBf16, (int64_t) HV * H, err) : nullptr;
                if (!tb) return false;
                uint64_t at = 0;
                for (const auto& [e0, ne] : wab_b0) { queue_range(gg, ta->offset + (uint64_t) e0 * 2, (uint64_t) ne * 2, (char*) dab + at); at += (uint64_t) ne * 2; }
                for (const auto& [e0, ne] : wab_b0) { queue_range(gg, tb->offset + (uint64_t) e0 * 2, (uint64_t) ne * 2, (char*) dab + at); at += (uint64_t) ne * 2; }
                dev_bytes_ += 2 * ab_half;
                L0.w_ab = (const uint16_t*) dab;
                L0.dt = (const float*) tp_slice_elems(gg, p + "ssm_dt.bias", kTypeF32, HV, 4, hv_b0, err);
                L0.ssm_a = (const float*) tp_slice_elems(gg, p + "ssm_a", kTypeF32, HV, 4, hv_b0, err);
                L0.conv = (const float*) tp_slice_elems(gg, p + "ssm_conv1d.weight", kTypeF32, (int64_t) C * g.gdn_conv, 4, conv_b0, err);
                L0.gamma = floats(gg, p + "ssm_norm.weight", S, err);
                if (!L0.dt || !L0.ssm_a || !L0.conv || !L0.gamma) return false;
            }
            {
                const core::OnDevice on(tp_dev1_);
                cur_block_ = tp_blk1_;
                const uint64_t before = dev_bytes_;
                if (!tp_linear_row_blocks(gg, p + "attn_qkv", C, H, qkv_b1, L1.qkv, err) ||
                    !tp_linear_row_blocks(gg, p + "attn_gate", VD, H, z_b1, L1.z, err)) return false;
                const uint64_t ab_half = (uint64_t) (HV / 2) * (uint64_t) H * 2ull;
                void* dab = take(2 * ab_half, p + "ssm_ab", err);
                if (!dab) return false;
                const TensorInfo* ta = need(gg, p + "ssm_alpha.weight", kTypeBf16, (int64_t) HV * H, err);
                const TensorInfo* tb = ta ? need(gg, p + "ssm_beta.weight", kTypeBf16, (int64_t) HV * H, err) : nullptr;
                if (!tb) return false;
                uint64_t at = 0;
                for (const auto& [e0, ne] : wab_b1) { queue_range(gg, ta->offset + (uint64_t) e0 * 2, (uint64_t) ne * 2, (char*) dab + at); at += (uint64_t) ne * 2; }
                for (const auto& [e0, ne] : wab_b1) { queue_range(gg, tb->offset + (uint64_t) e0 * 2, (uint64_t) ne * 2, (char*) dab + at); at += (uint64_t) ne * 2; }
                dev_bytes_ += 2 * ab_half;
                L1.w_ab = (const uint16_t*) dab;
                L1.dt = (const float*) tp_slice_elems(gg, p + "ssm_dt.bias", kTypeF32, HV, 4, hv_b1, err);
                L1.ssm_a = (const float*) tp_slice_elems(gg, p + "ssm_a", kTypeF32, HV, 4, hv_b1, err);
                L1.conv = (const float*) tp_slice_elems(gg, p + "ssm_conv1d.weight", kTypeF32, (int64_t) C * g.gdn_conv, 4, conv_b1, err);
                L1.gamma = floats(gg, p + "ssm_norm.weight", S, err);
                if (!L1.dt || !L1.ssm_a || !L1.conv || !L1.gamma) return false;
                tp_bytes1_ += dev_bytes_ - before;
                dev_bytes_ = before;
            }
            if (!tp_linear_col_pair(gg, p + "ssm_out", H, VD, true, L0.out, L1.out, err)) return false;
        } else {
            {
                const core::OnDevice on(tp_dev0_);
                cur_block_ = tp_blk0_;
                if (!tp_linear_row_blocks(gg, p + "attn_q", 2 * AQ, H, {{0, AQ}}, L0.q, err) ||
                    !tp_linear_row_blocks(gg, p + "attn_k", KV, H, {{0, KV / 2}}, L0.k, err) ||
                    !tp_linear_row_blocks(gg, p + "attn_v", KV, H, {{0, KV / 2}}, L0.v, err)) return false;
                L0.q_norm = floats(gg, p + "attn_q_norm.weight", g.head_dim, err);
                L0.k_norm = floats(gg, p + "attn_k_norm.weight", g.head_dim, err);
                if (!L0.q_norm || !L0.k_norm) return false;
            }
            {
                const core::OnDevice on(tp_dev1_);
                cur_block_ = tp_blk1_;
                const uint64_t before = dev_bytes_;
                if (!tp_linear_row_blocks(gg, p + "attn_q", 2 * AQ, H, {{AQ, AQ}}, L1.q, err) ||
                    !tp_linear_row_blocks(gg, p + "attn_k", KV, H, {{KV / 2, KV / 2}}, L1.k, err) ||
                    !tp_linear_row_blocks(gg, p + "attn_v", KV, H, {{KV / 2, KV / 2}}, L1.v, err)) return false;
                L1.q_norm = floats(gg, p + "attn_q_norm.weight", g.head_dim, err);
                L1.k_norm = floats(gg, p + "attn_k_norm.weight", g.head_dim, err);
                if (!L1.q_norm || !L1.k_norm) return false;
                tp_bytes1_ += dev_bytes_ - before;
                dev_bytes_ = before;
            }
            if (!tp_linear_col_pair(gg, p + "attn_output", H, AQ, false, L0.o, L1.o, err)) return false;
        }

        {
            const core::OnDevice on(tp_dev0_);
            cur_block_ = tp_blk0_;
            if (!tp_linear_row_blocks(gg, p + "ffn_gate", g.n_ff, H, {{0, g.n_ff / 2}}, L0.gate, err) ||
                !tp_linear_row_blocks(gg, p + "ffn_up", g.n_ff, H, {{0, g.n_ff / 2}}, L0.up, err)) return false;
        }
        {
            const core::OnDevice on(tp_dev1_);
            cur_block_ = tp_blk1_;
            const uint64_t before = dev_bytes_;
            if (!tp_linear_row_blocks(gg, p + "ffn_gate", g.n_ff, H, {{g.n_ff / 2, g.n_ff / 2}}, L1.gate, err) ||
                !tp_linear_row_blocks(gg, p + "ffn_up", g.n_ff, H, {{g.n_ff / 2, g.n_ff / 2}}, L1.up, err)) return false;
            tp_bytes1_ += dev_bytes_ - before;
            dev_bytes_ = before;
        }
        if (!tp_linear_col_pair(gg, p + "ffn_down", H, g.n_ff, false, L0.down, L1.down, err)) return false;

        w0.layers.push_back(L0);
        w1.layers.push_back(L1);
    }

    {
        const core::OnDevice on(tp_dev0_);
        cur_block_ = tp_blk0_;
        if (o.drafter == dense::Drafter::Block) {
            if (!block_drafter(gg, w0.dflash, H, g.n_layers, err)) return false;
            w0.dflash.window = (int) std::min<int64_t>(w0.dflash.window, req.max_context);
        }
    }
    (void) bd_meta;

    tp_bytes0_ += dev_bytes_;
    o.host_embedding_bytes = embd_ ? embd_bytes : 0;
    o.gpu_weight_bytes = tp_bytes0_ + tp_bytes1_ + (embd_dev_ ? embd_bytes : 0);
    o.layer_end = 0;
    o.kv_pool = false;

    basalt::log::info("basalt qwen35", "tensor parallel: CUDA%d (rank 0, %.2f GiB weights) + CUDA%d (rank 1, %.2f GiB weights); "
                      "%.2f GiB embedding in %s",
                      tp_dev0_, (double) tp_bytes0_ / 1073741824.0,
                      tp_dev1_, (double) tp_bytes1_ / 1073741824.0,
                      (double) embd_bytes / 1073741824.0, embd_ ? "page-locked RAM" : "VRAM");

    {
        const core::OnDevice on(tp_dev0_);
        model_ = dense::make_model(g_tp, w0, o, err);
        if (!model_) return false;
        if (!dense::attach_tensor(*model_, tp_dev1_, w1, err)) return false;
    }
    return true;
}

}  // namespace basalt::models::qwen35
