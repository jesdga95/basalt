#include "model.hpp"
#include "pack.hpp"

#include <algorithm>
#include <cmath>
#include <cstring>
#include <queue>
#include <stdexcept>
#include <unordered_map>
#include <chrono>

namespace gl {
namespace {
inline void ck(cudaError_t e, const char* what) {
    if (e != cudaSuccess) throw std::runtime_error(std::string(what) + ": " + cudaGetErrorString(e));
}
inline void ckb(cublasStatus_t s, const char* what) {
    if (s != CUBLAS_STATUS_SUCCESS) throw std::runtime_error(std::string(what) + ": cublas " + std::to_string((int) s));
}
float half_bits_to_float(uint16_t h) {
    __half x;
    std::memcpy(&x, &h, 2);
    return __half2float(x);
}
// one row of Q4_0 weights (n multiple of 32) to float
void dequant_q4_0_row_host(const uint8_t* row, int n, float* out) {
    const int nb = n / 32;
    for (int b = 0; b < nb; ++b) {
        const uint8_t* blk = row + (size_t) b * 18;
        uint16_t dbits;
        std::memcpy(&dbits, blk, 2);
        const float d = half_bits_to_float(dbits);
        const uint8_t* qs = blk + 2;
        for (int j = 0; j < 16; ++j) {
            out[b * 32 + j] = d * (float) ((qs[j] & 0xF) - 8);
            out[b * 32 + 16 + j] = d * (float) ((qs[j] >> 4) - 8);
        }
    }
}
void dequant_q4_k_row_host(const uint8_t* row, int n, float* out) {
    const int nb = n / 256;
    for (int b = 0; b < nb; ++b) {
        const uint8_t* blk = row + (size_t) b * 144;
        uint16_t dbits, mbits;
        std::memcpy(&dbits, blk, 2);
        std::memcpy(&mbits, blk + 2, 2);
        const float d = half_bits_to_float(dbits);
        const float dmin = half_bits_to_float(mbits);
        const uint8_t* sc = blk + 4;
        const uint8_t* qs = blk + 16;
        int is = 0;
        for (int j = 0; j < 256; j += 64) {
            auto sm = [&](int idx, uint8_t& s, uint8_t& m) {
                if (idx < 4) { s = sc[idx] & 63; m = sc[idx + 4] & 63; }
                else { s = (sc[idx + 4] & 0xF) | ((sc[idx - 4] >> 6) << 4); m = (sc[idx + 4] >> 4) | ((sc[idx] >> 6) << 4); }
            };
            uint8_t s1, m1, s2, m2;
            sm(is, s1, m1);
            sm(is + 1, s2, m2);
            const float d1 = d * (float) s1, min1 = dmin * (float) m1;
            const float d2 = d * (float) s2, min2 = dmin * (float) m2;
            for (int l = 0; l < 32; ++l) out[b * 256 + j + l] = d1 * (float) (qs[l] & 0xF) - min1;
            for (int l = 0; l < 32; ++l) out[b * 256 + j + 32 + l] = d2 * (float) (qs[l] >> 4) - min2;
            qs += 32;
            is += 2;
        }
    }
}
void dequant_selector_row_host(uint32_t type, const uint8_t* row, int n, float* out) {
    if (type == T_Q4_0) dequant_q4_0_row_host(row, n, out);
    else if (type == T_Q4_K) dequant_q4_k_row_host(row, n, out);
    else if (type == T_BF16) {
        const uint16_t* src = (const uint16_t*) row;
        for (int i = 0; i < n; ++i) {
            uint32_t u = (uint32_t) src[i] << 16;
            std::memcpy(&out[i], &u, 4);
        }
    } else if (type == T_F32) {
        std::memcpy(out, row, (size_t) n * 4);
    } else throw std::runtime_error("drafter: unsupported selector table type " + std::to_string(type));
}
struct Cand { float logit; uint32_t id; };
struct CandCmp {   // min-heap by logit (top is the smallest kept)
    bool operator()(const Cand& a, const Cand& b) const { return a.logit > b.logit; }
};
__global__ void k_pack_q_all(const float* __restrict__ q, float* __restrict__ qpack, int rows, int nhead, int nkv, int hd) {
    const int m = blockIdx.x, d = threadIdx.x;
    const int t = m / nhead, h = m % nhead;
    const int group = nhead / nkv, kh = h / group, j = h % group;
    qpack[((size_t) kh * rows * group + (size_t) t * group + j) * hd + d] = q[(size_t) m * hd + d];
}
__global__ void k_unpack_o_all(const float* __restrict__ opack, float* __restrict__ o, int rows, int nhead, int nkv,
                               int hd) {
    const int m = blockIdx.x, d = threadIdx.x;
    const int t = m / nhead, h = m % nhead;
    const int group = nhead / nkv, kh = h / group, j = h % group;
    o[(size_t) m * hd + d] = opack[((size_t) kh * rows * group + (size_t) t * group + j) * hd + d];
}
}  // namespace

void Engine::load_drafter(const std::string& path) {
    // The drafter's weights come either from the release's plain dflash GGUF or (as Muse-Glimmer 1.5 ships) from the
    // same .basalt pack as the model: its `museglimmer.dflash.*` metadata and `dflash.*` tensors.
    const bool is_pack = Pack::is_pack_file(path);
    if (is_pack) draft_gguf_.reset(new Pack(path));
    else draft_gguf_ = std::make_unique<Gguf>(path);
    const Gguf& d = *draft_gguf_;
    if (!is_pack && d.get_s("general.architecture") != "dflash")
        throw std::runtime_error("draft file is not a dflash GGUF");
    const std::string mk = is_pack ? "museglimmer.dflash." : "dflash.";
    d_nlayer_ = (int) d.need_i(mk + "block_count");
    d_nhead_ = (int) d.need_i(mk + "attention.head_count");
    d_nkv_ = (int) d.need_i(mk + "attention.head_count_kv");
    d_hd_ = (int) d.need_i(mk + "attention.key_length");
    d_ff_ = (int) d.need_i(mk + "feed_forward_length");
    d_block_ = (int) d.need_i(mk + "block_size");
    d_group_ = (int) d.need_i(mk + (is_pack ? "conv_group" : "conv_group_size"));
    d_rank_ = (int) d.need_i(mk + "selector_rank");
    d_topk_ = (int) d.need_i(mk + "selector_top_k");
    d_window_ = (int) d.need_i(mk + (is_pack ? "sliding_window" : "attention.sliding_window"));
    d_eps_ = (float) d.get_f(mk + "attention.layer_norm_rms_epsilon", 1e-5);
    const float drope = (float) d.get_f(mk + "rope.freq_base", 500000.0);
    d_targets_.clear();
    for (int64_t v : d.get_ia(mk + "target_layers")) d_targets_.push_back((int) v - 1);   // file is 1-based
    if ((int) d_targets_.size() != 5) throw std::runtime_error("dflash.target_layers must have 5 entries");
    d_mask_id_ = (int) d.get_i(mk + "mask_token_id", d.get_i("tokenizer.ggml.mask_token_id", 201818));
    if (d_hd_ != HD_ || d_nhead_ % d_nkv_ != 0 || d_ff_ != F_ || E_ % d_group_ != 0)
        throw std::runtime_error("drafter geometry is incompatible with the main model");
    d_groups_ = E_ / d_group_;
    if (d_block_ < 2 || d_block_ > kMaxT) throw std::runtime_error("unsupported dflash block size");
    d_cap_ = d_window_ + 64;

    auto full_qw = [&](const Tensor& t, int nrows, int ncols) -> QWeight {
        if ((int) t.ne[0] != ncols || (int) t.ne[1] != nrows)
            throw std::runtime_error(t.name + ": unexpected shape");
        QWeight w;
        w.type = t.type; w.nrows = nrows; w.ncols = ncols; w.row_stride = t.row_bytes();
        upload(0, t.data, t.nbytes, (void**) &w.data);
        return w;
    };
    auto scale_of = [&](const std::string& name) -> float {
        const Tensor& t = d.t(name);
        if (t.type != T_F32 || t.nbytes < 4) throw std::runtime_error(name + ": expected an F32 scalar");
        float v;
        std::memcpy(&v, t.data, 4);
        return v;
    };
    auto nv_w = [&](const std::string& tname, const std::string& sname, int nrows, int ncols,
                    int dev = 0, int row0 = 0, int rows_loc = -1, int col0 = 0, int cols_loc = -1) -> QWeight {
        if (rows_loc < 0) rows_loc = nrows;
        if (cols_loc < 0) cols_loc = ncols;
        const Tensor& t = d.t(tname);
        if (t.type != T_NVFP4) throw std::runtime_error(tname + ": expected NVFP4 planes");
        if ((int) t.ne[0] != ncols || (int) t.ne[1] != nrows)
            throw std::runtime_error(tname + ": unexpected shape");
        QWeight w;
        w.type = T_NVFP4; w.nrows = rows_loc; w.ncols = cols_loc;
        ck(cudaSetDevice(dev), "set device");
        nvf4_load(t.data, (int) t.ne[1], (int) t.ne[0], row0, col0, rows_loc, cols_loc, scale_of(sname), w.nv, 0);
        allocs_.push_back({dev, (void*) w.nv.codes});
        allocs_.push_back({dev, (void*) w.nv.sc});
        return w;
    };
    auto to_q4s = [&](const QWeight& w) -> Q4S {
        if (w.type != T_Q4_0) return Q4S{};
        Q4S s;
        alloc_dev(0, (size_t) w.nrows * (size_t) (w.ncols / 32) * sizeof(uint4), (void**) &s.q);
        alloc_dev(0, (size_t) w.nrows * (size_t) (w.ncols / 32) * sizeof(uint16_t), (void**) &s.d);
        q4s_convert(w.data, w.row_stride, w.nrows, w.ncols, s.q, s.d, 0);
        return s;
    };
    auto prep_w = [&](QWeight& w) -> Q4S {
        if (w.type == T_Q4_0) return to_q4s(w);
        if (w.type == T_Q4_K) convert_q4ks(0, w);
        else if (w.type == T_Q6_K) convert_q6s(0, w);
        return Q4S{};
    };
    std::vector<float> inv(d_hd_ / 2);
    for (int i = 0; i < d_hd_ / 2; ++i) inv[i] = (float) std::pow((double) drope, -(double) (2 * i) / (double) d_hd_);
    upload(0, inv.data(), inv.size() * 4, (void**) &d_inv_freq_);
    upload_vec(d.t(is_pack ? "dflash.hidden_norm.weight" : "enc.output_norm.weight"), 0, &d_hidden_norm_);
    upload_vec(d.t(is_pack ? "dflash.norm.weight" : "output_norm.weight"), 0, &d_output_norm_);
    d_sel_hidden_ = full_qw(d.t(is_pack ? "dflash.selector.hidden.weight" : "selector_hidden.weight"), d_rank_, E_);
    sel_q4s_ = prep_w(d_sel_hidden_);
    d_pred_t_ = &d.t(is_pack ? "dflash.selector.pred" : "selector_predecessor.weight");
    d_succ_t_ = &d.t(is_pack ? "dflash.selector.succ" : "selector_successor.weight");

    if (is_pack) {
        for (int j = 0; j < 5; ++j) {
            const std::string b = "dflash.fc." + std::to_string(j);
            dfc_[j] = nv_w(b + ".weight", b + ".scale", E_, E_);
            dfc_contig_[j] = dfc_[j];
            dfc_q4s_[j] = Q4S{};
            if (p2p_ && (E_ % 64 == 0)) {
                const int half = E_ / 2;
                dfc_tp2_[j][0] = nv_w(b + ".weight", b + ".scale", E_, E_, 0, 0, half);
                dfc_tp2_[j][1] = nv_w(b + ".weight", b + ".scale", E_, E_, 1, half, half);
            }
        }
    } else {
        const Tensor& fct = d.t("fc.weight");
        if ((int) fct.ne[0] != 5 * E_ || (int) fct.ne[1] != E_) throw std::runtime_error("fc.weight: unexpected shape");
        QWeight fc;
        fc.type = fct.type; fc.nrows = E_; fc.ncols = 5 * E_; fc.row_stride = fct.row_bytes();
        upload(0, fct.data, fct.nbytes, (void**) &fc.data);
        const TypeInfo ti = type_info(fct.type);
        const size_t slice_bytes = (size_t) (E_ / ti.block) * (size_t) ti.bytes;
        for (int j = 0; j < 5; ++j) {
            dfc_[j] = fc;
            dfc_[j].ncols = E_;
            dfc_[j].data = (const uint8_t*) fc.data + (size_t) j * slice_bytes;
            // contiguous copy of slice j for the prefill f16 GEMM path (rows gathered from the interleaved layout)
            std::vector<uint8_t> contiguous((size_t) E_ * slice_bytes);
            for (int r = 0; r < E_; ++r)
                std::memcpy(contiguous.data() + (size_t) r * slice_bytes,
                            fct.data + (size_t) r * fct.row_bytes() + (size_t) j * slice_bytes, slice_bytes);
            QWeight c;
            c.type = fct.type; c.nrows = E_; c.ncols = E_; c.row_stride = slice_bytes;
            upload(0, contiguous.data(), contiguous.size(), (void**) &c.data);
            dfc_q4s_[j] = prep_w(c);
            dfc_contig_[j] = c;
        }
    }

    dl_.resize((size_t) d_nlayer_);
    const int qd = d_nhead_ * d_hd_, kd = d_nkv_ * d_hd_, dyn = 4 * d_groups_;
    const bool split_mlp = is_pack && p2p_ && st_[0] && st_[1] && (d_ff_ % 64 == 0) &&
                           std::getenv("GL_DFLASH_NO_TP2") == nullptr;
    d_mlp_tp2_ = split_mlp;
    for (int l = 0; l < d_nlayer_; ++l) {
        const std::string b = is_pack ? ("dflash.blk." + std::to_string(l) + ".") : ("blk." + std::to_string(l) + ".");
        auto mat = [&](const std::string& name, int nrows, int ncols) -> QWeight {
            if (is_pack) return nv_w(b + name + ".weight", b + name + ".scale", nrows, ncols);
            return full_qw(d.t(b + name + ".weight"), nrows, ncols);
        };
        DrafLayer& L = dl_[(size_t) l];
        L.q = mat("attn_q", qd, E_);
        L.k = mat("attn_k", kd, E_);
        L.v = mat("attn_v", kd, E_);
        L.o = mat("attn_output", E_, qd);
        if (split_mlp) {
            const int half = d_ff_ / 2;
            L.gate = nv_w(b + "ffn_gate.weight", b + "ffn_gate.scale", d_ff_, E_, 0, 0, half);
            L.up = nv_w(b + "ffn_up.weight", b + "ffn_up.scale", d_ff_, E_, 0, 0, half);
            L.gate_h1 = nv_w(b + "ffn_gate.weight", b + "ffn_gate.scale", d_ff_, E_, 1, half, half);
            L.up_h1 = nv_w(b + "ffn_up.weight", b + "ffn_up.scale", d_ff_, E_, 1, half, half);
            L.down = nv_w(b + "ffn_down.weight", b + "ffn_down.scale", E_, d_ff_, 0, 0, E_, 0, half);
            L.down_h1 = nv_w(b + "ffn_down.weight", b + "ffn_down.scale", E_, d_ff_, 1, 0, E_, half, half);
        } else {
            L.gate = mat("ffn_gate", d_ff_, E_);
            L.up = mat("ffn_up", d_ff_, E_);
            L.down = mat("ffn_down", E_, d_ff_);
        }
        if (is_pack) {
            L.conv_a = full_qw(d.t(b + "attn_conv.weight"), dyn, E_);
            L.conv_f = full_qw(d.t(b + "ffn_conv.weight"), dyn, E_);
        } else {
            L.conv_a = full_qw(d.t(b + "attn_conv_proj.weight"), dyn, E_);
            L.conv_f = full_qw(d.t(b + "ffn_conv_proj.weight"), dyn, E_);
        }
        if (std::getenv("GL_DFLASH_BF16_CONV") == nullptr) {
            if (L.conv_a.type == T_BF16) convert_q8s(0, L.conv_a);
            if (L.conv_f.type == T_BF16) convert_q8s(0, L.conv_f);
        }
        L.qs_q = prep_w(L.q); L.qs_k = prep_w(L.k); L.qs_v = prep_w(L.v);
        L.qs_o = prep_w(L.o); L.qs_gate = prep_w(L.gate); L.qs_up = prep_w(L.up);
        L.qs_down = prep_w(L.down); L.qs_conv_a = prep_w(L.conv_a); L.qs_conv_f = prep_w(L.conv_f);
        upload_vec(d.t(b + "attn_q_norm.weight"), 0, (float**) &L.q_norm);
        upload_vec(d.t(b + "attn_k_norm.weight"), 0, (float**) &L.k_norm);
        upload_vec(d.t(b + "attn_norm.weight"), 0, (float**) &L.attn_norm);
        upload_vec(d.t(is_pack ? (b + "post_attention_norm.weight") : (b + "ffn_norm.weight")), 0, (float**) &L.ffn_norm);
        upload_vec(d.t(is_pack ? (b + "attn_conv.base") : (b + "attn_conv_base")), 0, (float**) &L.base_a);
        upload_vec(d.t(is_pack ? (b + "ffn_conv.base") : (b + "ffn_conv_base")), 0, (float**) &L.base_f);
    }

    const size_t ring = (size_t) d_nlayer_ * (size_t) d_cap_ * (size_t) kd * 4;
    alloc_dev(0, ring, (void**) &d_kv_k_);
    alloc_dev(0, ring, (void**) &d_kv_v_);
    const size_t kv_row = (size_t) kd;
    alloc_dev(0, (size_t) (d_window_ + d_block_ + 8) * kv_row * 4, (void**) &d_kv_scratch_k_);
    alloc_dev(0, (size_t) (d_window_ + d_block_ + 8) * kv_row * 4, (void**) &d_kv_scratch_v_);
    const size_t T = (size_t) kMaxT;
    alloc_dev(0, T * E_ * 4, (void**) &d_x_);
    alloc_dev(0, T * E_ * 4, (void**) &d_xn_);
    alloc_dev(0, T * E_ * 4, (void**) &d_xt_);
    alloc_dev(0, T * E_ * 4, (void**) &d_tmp_);
    alloc_dev(0, T * E_ * 4, (void**) &d_r_);
    alloc_dev(0, T * E_ * 4, (void**) &d_dacc_);
    alloc_dev(0, T * E_ * 4, (void**) &d_fc_tmp_);
    alloc_dev(0, T * (size_t) dyn * 4, (void**) &d_dyn_);
    alloc_dev(0, T * (size_t) qd * 4, (void**) &d_q_);
    alloc_dev(0, T * (size_t) kd * 4, (void**) &d_k_);
    alloc_dev(0, T * (size_t) kd * 4, (void**) &d_v_);
    alloc_dev(0, T * (size_t) qd * 4, (void**) &d_o_);
    alloc_dev(0, T * (size_t) d_ff_ * 4, (void**) &d_gate_);
    alloc_dev(0, T * (size_t) d_ff_ * 4, (void**) &d_up_);
    alloc_dev(0, T * (size_t) d_ff_ * 4, (void**) &d_h_);
    alloc_dev(0, T * (size_t) d_rank_ * 4, (void**) &d_hsel_);
    ck(cudaSetDevice(0), "set device");
    ck(cudaHostAlloc((void**) &d_hsel_pin_, T * (size_t) d_rank_ * 4, cudaHostAllocDefault), "hsel pin alloc");
    if (split_mlp) {
        const int half = d_ff_ / 2;
        alloc_dev(1, T * (size_t) half * 4, (void**) &d_gate1_);
        alloc_dev(1, T * (size_t) half * 4, (void**) &d_up1_);
        alloc_dev(1, T * (size_t) E_ * 4, (void**) &d_tmp1_);
        alloc_dev(1, T * (size_t) (std::max(E_, half) / 32) * 36, &d_q8_peer_);
    }
    {
        const size_t M = T * (size_t) (d_nhead_ / d_nkv_);
        const size_t maxnkeys = (size_t) (d_window_ + d_block_ + 8);
        alloc_dev(0, (size_t) d_nkv_ * M * maxnkeys * 4, (void**) &d_scores_);
        alloc_dev(0, (size_t) d_nkv_ * M * (size_t) d_hd_ * 4, (void**) &d_attn_o_);
        alloc_dev(0, (size_t) d_nkv_ * M * (size_t) d_hd_ * 4, (void**) &d_qpack_);
        alloc_dev(0, T * (size_t) d_nhead_ * 32 * (size_t) d_hd_ * 4, (void**) &d_part_o_);
        alloc_dev(0, T * (size_t) d_nhead_ * 32 * 2 * 4, (void**) &d_part_ml_);
    }
    const size_t maxncols = (size_t) std::max({E_, d_ff_, qd, d_nhead_});
    alloc_dev(0, T * maxncols / 32 * 36, &d_q8_);
    for (int r = 0; r < 2; ++r) {
        alloc_dev(r, T * (size_t) d_topk_ * 4, (void**) &d_tk_ids_[r]);
        alloc_dev(r, T * (size_t) d_topk_ * 4, (void**) &d_tk_vals_[r]);
        alloc_dev(r, T * 4, (void**) &d_tk_logz_[r]);
    }
    alloc_dev(0, (size_t) E_ * 4, (void**) &d_mask_emb_);
    {
        const uint32_t mid = (uint32_t) d_mask_id_;
        drafter_embed_raw(&mid, 1);
        ck(cudaSetDevice(0), "set device");
        ck(cudaMemcpy(d_mask_emb_, sc_[0].x, (size_t) E_ * 4, cudaMemcpyDeviceToDevice), "mask emb");
    }
    has_draft_ = true;
    // Persistent host buffers + startup warm-up for the drafter's wide speculative widths so the first wide
    // request after startup pays no lazy graph capture or selector page-fault spikes.
    tk_ids_buf_.resize((size_t) kMaxT * (size_t) d_topk_);
    tk_lps_buf_.resize((size_t) kMaxT * (size_t) d_topk_);
    d_pred_buf_.resize((size_t) d_rank_);
    d_succ_buf_.resize((size_t) d_rank_);
    if (std::getenv("GL_NO_DRAFT_WARMUP") == nullptr) {
        const int warm_spec = std::min(spec_ > 0 ? spec_ : 7, d_block_ - 1);
        if (warm_spec > 0) {
            std::vector<uint32_t> wd((size_t) warm_spec);
            // Touch selector pred/succ pages cleanly and warm graph capture + head_topk at wide rows.
            if (d_pred_t_ && d_succ_t_) {
                const size_t pb = d_pred_t_->nbytes, sb = d_succ_t_->nbytes;
                volatile uint8_t sink = 0;
                for (size_t off = 0; off < pb; off += 4096) sink ^= ((const uint8_t*) d_pred_t_->data)[off];
                for (size_t off = 0; off < sb; off += 4096) sink ^= ((const uint8_t*) d_succ_t_->data)[off];
                (void) sink;
            }
            const int ws_list[3] = {std::min(3, warm_spec), std::min(5, warm_spec), warm_spec};
            int prev_w = 0;
            for (int w : ws_list) {
                if (w > 0 && w != prev_w) {
                    drafter_draft(0, 0, wd.data(), w, 0.f);
                    prev_w = w;
                }
            }
            // Reset drafter KV scratch/state cleanly (pos=0 will be overwritten by first prefill).
            ck(cudaSetDevice(0), "set device");
            ck(cudaMemset(d_kv_k_, 0, ring), "warmup zero kv_k");
            ck(cudaMemset(d_kv_v_, 0, ring), "warmup zero kv_v");
        }
    }
}

void Engine::drafter_embed_raw(const uint32_t* ids, int rows) { embed_text(ids, nullptr, rows, true); }

unsigned Engine::drafter_commit(int pos, int rows) {
    if (!has_draft_ || rows <= 0) return 0;
    if (rows > kMaxT) throw std::runtime_error("drafter_commit: rows > 16");
    ck(cudaSetDevice(0), "set device");
    const bool use_st0 = st_[0] != nullptr && std::getenv("GL_NO_GRAPH") == nullptr;
    cudaStream_t st = use_st0 ? st_[0] : 0;
    if (use_st0) {
        // Wait for forward_layers' d_dacc_ writes on stream 0 (when running eager; if forward_chunk used a graph
        // that ended on st_[0], waiting on stream 0 also orders after it via forward_chunk's ev0 graph done).
        ck(cudaEventRecord(peer_ev_[0], 0), "ev commit dacc");
        ck(cudaStreamWaitEvent(st, peer_ev_[0], 0), "wait commit dacc");
    }
    const int kd = d_nkv_ * d_hd_;
    ck(cudaMemcpyAsync(d_xn_, d_dacc_, (size_t) rows * E_ * 4, cudaMemcpyDeviceToDevice, st), "dacc copy");
    rmsnorm_rows(d_xn_, rows, E_, d_hidden_norm_, d_eps_, false, st);
    quantize_q8_1(d_xn_, d_q8_, E_, rows, st);
    const bool interleaved = std::getenv("GL_DFLASH_INTERLEAVED") == nullptr;
    for (int l = 0; l < d_nlayer_; ++l) {
        const DrafLayer& L = dl_[(size_t) l];
        if (L.qs_k.q && L.qs_v.q) {
            const Q4S ws[2] = {L.qs_k, L.qs_v};
            const int rs[2] = {kd, kd};
            float* const os[2] = {d_k_, d_v_};
            q4s_gemv_segs(ws, rs, os, rs, 2, E_, d_q8_, rows, st);
        } else if (L.k.nv.codes && L.v.nv.codes) {
            Nvf4Segs segs;
            segs.codes[0] = L.k.nv.codes; segs.sc[0] = L.k.nv.sc; segs.S[0] = L.k.nv.S; segs.out[0] = d_k_; segs.out_stride[0] = kd; segs.cum[0] = kd;
            segs.codes[1] = L.v.nv.codes; segs.sc[1] = L.v.nv.sc; segs.S[1] = L.v.nv.S; segs.out[1] = d_v_; segs.out_stride[1] = kd; segs.cum[1] = 2 * kd;
            segs.nsegs = 2;
            nvf4_gemv_segs(segs, E_, d_q8_, rows, st);
        } else {
            if (L.qs_k.q) q4s_gemv(L.qs_k, L.k.nrows, L.k.ncols, d_q8_, d_k_, kd, rows, st);
            else mmvq_dense(L.k, d_q8_, E_ / 32, rows, d_k_, kd, st);
            if (L.qs_v.q) q4s_gemv(L.qs_v, L.v.nrows, L.v.ncols, d_q8_, d_v_, kd, rows, st);
            else mmvq_dense(L.v, d_q8_, E_ / 32, rows, d_v_, kd, st);
        }
        rmsnorm_heads(d_k_, rows, d_nkv_, d_hd_, L.k_norm, 1.0f, d_eps_, st);
        rope_rows(d_k_, rows, d_nkv_, d_hd_, d_inv_freq_, pos, st, interleaved);
        store_ring_rows(d_kv_k_ + (size_t) l * d_cap_ * kd, d_k_, rows, pos, d_cap_, kd, st);
        store_ring_rows(d_kv_v_ + (size_t) l * d_cap_ * kd, d_v_, rows, pos, d_cap_, kd, st);
    }
    if (!use_st0) ck(cudaStreamSynchronize(0), "sync drafter commit");
    else if (st != st_[0]) ck(cudaStreamSynchronize(st), "sync drafter commit st");
    return (unsigned) rows;
}

int Engine::drafter_draft(uint32_t anchor, int pos, uint32_t* drafts, int max_drafts, float min_joint_p) {
    if (!has_draft_) return 0;
    const int nout = std::min(max_drafts, d_block_ - 1);
    if (nout <= 0) return 0;
    // Only the first nout+1 block positions (anchor + nout masks) can affect the nout drafts we emit.
    // Full block (16) remains available via GL_DRAFT_FULL=1 for comparison.
    const int rows = std::getenv("GL_DRAFT_FULL") != nullptr ? d_block_ : std::min(d_block_, nout + 1);
    const int qd = d_nhead_ * d_hd_, kd = d_nkv_ * d_hd_, dyn = 4 * d_groups_;
    const bool prof = std::getenv("GL_PROFILE") != nullptr;
    auto pnow = []() { return std::chrono::steady_clock::now(); };
    double t_layers = 0, t_head = 0, t_sel = 0;
    auto t_embed0 = pnow();
    const int group = d_nhead_ / d_nkv_;
    static const bool dflash_neox = std::getenv("GL_DFLASH_INTERLEAVED") == nullptr;
    const bool use_graph = st_[0] != nullptr && std::getenv("GL_NO_GRAPH") == nullptr;
    cudaStream_t st = use_graph ? st_[0] : 0;

    // Fast single-anchor lookup + cached mask embedding directly into d_x_ on st (no allreduce2)
    if ((int) anchor < local_vocab_) {
        ck(cudaSetDevice(0), "set device");
        const int lid = (int) anchor;
        ck(cudaMemcpyAsync(sc_[0].ids, &lid, 4, cudaMemcpyHostToDevice, st), "anchor id0");
        if (emb_[0].nv.codes) nvf4_rows(emb_[0].nv, E_, (const int*) sc_[0].ids, 1, d_x_, st);
        else dequant_rows(emb_[0].data, emb_[0].type, emb_[0].row_stride, E_, sc_[0].ids, 1, d_x_, st);
    } else if (p2p_) {
        ck(cudaSetDevice(1), "set device");
        const int lid = (int) anchor - local_vocab_;
        ck(cudaMemcpyAsync(sc_[1].ids, &lid, 4, cudaMemcpyHostToDevice, st_[1]), "anchor id1");
        if (emb_[1].nv.codes) nvf4_rows(emb_[1].nv, E_, (const int*) sc_[1].ids, 1, sc_[1].tmp_embed, st_[1]);
        else dequant_rows(emb_[1].data, emb_[1].type, emb_[1].row_stride, E_, sc_[1].ids, 1, sc_[1].tmp_embed, st_[1]);
        ck(cudaEventRecord(peer_ev_[1], st_[1]), "ev1 anchor");
        ck(cudaSetDevice(0), "set device");
        ck(cudaStreamWaitEvent(st, peer_ev_[1], 0), "wait0 anchor");
        ck(cudaMemcpyPeerAsync(d_x_, 0, sc_[1].tmp_embed, 1, (size_t) E_ * 4, st), "anchor p2p");
    } else {
        std::vector<uint32_t> ids((size_t) rows, (uint32_t) d_mask_id_);
        ids[0] = anchor;
        drafter_embed_raw(ids.data(), rows);
        ck(cudaSetDevice(0), "set device");
        ck(cudaMemcpyAsync(d_x_, sc_[0].x, (size_t) rows * E_ * 4, cudaMemcpyDeviceToDevice, st), "block emb copy");
    }
    if ((int) anchor < local_vocab_ || p2p_) {
        ck(cudaSetDevice(0), "set device");
        for (int i = 1; i < rows; ++i)
            ck(cudaMemcpyAsync(d_x_ + (size_t) i * E_, d_mask_emb_, (size_t) E_ * 4, cudaMemcpyDeviceToDevice, st),
               "mask emb copy");
    }
    if (use_graph) ck(cudaMemcpyAsync(d_pos0_[0], &pos, sizeof(int), cudaMemcpyHostToDevice, st), "draft pos0 h2d");
    if (prof) t_layers -= std::chrono::duration<double, std::milli>(pnow() - t_embed0).count();

    auto run_draft_layers = [&](cudaStream_t s, const int* pos0p) {
        auto dgemv = [&](const QWeight& w, const Q4S& qs, float* out, int out_stride) {
            if (qs.q) q4s_gemv(qs, w.nrows, w.ncols, d_q8_, out, out_stride, rows, s);
            else mmvq_dense(w, d_q8_, w.ncols / 32, rows, out, out_stride, s);
        };
        for (int l = 0; l < d_nlayer_; ++l) {
            const DrafLayer& L = dl_[(size_t) l];
            rmsnorm_to_quant_q8_1(d_x_, d_xn_, rows, E_, L.attn_norm, d_eps_, d_q8_, s);
            dgemv(L.conv_a, L.qs_conv_a, d_dyn_, dyn);
            dyn_conv2_pre_quant_q8_1(d_xn_, d_dyn_, dyn, L.base_a, nullptr, d_q8_, rows, E_, d_group_, s);
            if (L.qs_q.q && L.qs_k.q && L.qs_v.q) {
                const Q4S ws[3] = {L.qs_q, L.qs_k, L.qs_v};
                const int rs[3] = {qd, kd, kd};
                float* const os[3] = {d_q_, d_k_, d_v_};
                q4s_gemv_segs(ws, rs, os, rs, 3, E_, d_q8_, rows, s);
            } else if (rows <= 8 && L.q.ks.q && L.k.ks.q && L.v.ks.q) {
                const Q4KS ws[3] = {L.q.ks, L.k.ks, L.v.ks};
                const int rs[3] = {qd, kd, kd};
                float* const os[3] = {d_q_, d_k_, d_v_};
                q4ks_gemv_segs(ws, rs, os, rs, 3, E_, d_q8_, rows, s);
            } else if (L.q.nv.codes && L.k.nv.codes && L.v.nv.codes) {
                Nvf4Segs segs;
                segs.codes[0] = L.q.nv.codes; segs.sc[0] = L.q.nv.sc; segs.S[0] = L.q.nv.S; segs.out[0] = d_q_; segs.out_stride[0] = qd; segs.cum[0] = qd;
                segs.codes[1] = L.k.nv.codes; segs.sc[1] = L.k.nv.sc; segs.S[1] = L.k.nv.S; segs.out[1] = d_k_; segs.out_stride[1] = kd; segs.cum[1] = qd + kd;
                segs.codes[2] = L.v.nv.codes; segs.sc[2] = L.v.nv.sc; segs.S[2] = L.v.nv.S; segs.out[2] = d_v_; segs.out_stride[2] = kd; segs.cum[2] = qd + 2 * kd;
                segs.nsegs = 3;
                nvf4_gemv_segs(segs, E_, d_q8_, rows, s);
            } else {
                dgemv(L.q, L.qs_q, d_q_, qd);
                dgemv(L.k, L.qs_k, d_k_, kd);
                dgemv(L.v, L.qs_v, d_v_, kd);
            }
            drafter_qk_prep_store(d_q_, d_k_, d_v_, d_kv_k_ + (size_t) l * d_cap_ * kd,
                                  d_kv_v_ + (size_t) l * d_cap_ * kd, d_cap_, rows, d_nhead_, d_nkv_, d_hd_,
                                  L.q_norm, L.k_norm, d_inv_freq_, pos, pos0p, dflash_neox,
                                  1.0f / std::sqrt((float) d_hd_), d_eps_, s);
            const char* attn_mode = std::getenv("GL_DRAFT_ATTN");   // tc (default) | scalar | cmp
            const bool use_tc = rows <= 8 && d_nhead_ == 32 && d_nkv_ == 8 &&
                                (!attn_mode || std::strcmp(attn_mode, "scalar") != 0);
            if (use_tc) {
                drafter_attn_tc_swa(d_q_, d_kv_k_ + (size_t) l * d_cap_ * kd, d_kv_v_ + (size_t) l * d_cap_ * kd,
                                    d_cap_, rows, d_nhead_, d_nkv_, pos, pos0p, d_window_, 24, d_part_o_, d_part_ml_,
                                    d_o_, s);
            } else {
                drafter_attn_f32_ring(d_q_, d_kv_k_ + (size_t) l * d_cap_ * kd, d_kv_v_ + (size_t) l * d_cap_ * kd,
                                      d_cap_, rows, d_nhead_, d_nkv_, pos, pos0p, d_window_, 4, d_part_o_, d_part_ml_,
                                      d_o_, s);
            }
            if (attn_mode && std::strcmp(attn_mode, "cmp") == 0 && use_tc) {
                static std::vector<float> ref_a, ref_b;
                const size_t nel = (size_t) rows * d_nhead_ * d_hd_;
                ref_a.resize(nel);
                ref_b.resize(nel);
                ck(cudaMemcpy(ref_a.data(), d_o_, nel * 4, cudaMemcpyDeviceToHost), "attn cmp a");
                drafter_attn_f32_ring(d_q_, d_kv_k_ + (size_t) l * d_cap_ * kd, d_kv_v_ + (size_t) l * d_cap_ * kd,
                                      d_cap_, rows, d_nhead_, d_nkv_, pos, pos0p, d_window_, 4, d_part_o_, d_part_ml_,
                                      d_o_, s);
                ck(cudaMemcpy(ref_b.data(), d_o_, nel * 4, cudaMemcpyDeviceToHost), "attn cmp b");
                double amax = 0.0, bmax = 0.0, asum = 0.0;
                for (size_t i = 0; i < nel; ++i) {
                    const double d = fabs((double) ref_a[i] - (double) ref_b[i]);
                    amax = fmax(amax, d);
                    bmax = fmax(bmax, fabs((double) ref_b[i]));
                    asum += d;
                }
                std::fprintf(stderr, "[attn-cmp] layer=%d rows=%d max|tc-scalar|=%.3e rel=%.3e mean=%.3e\n", l, rows,
                             amax, bmax > 0 ? amax / bmax : 0.0, asum / nel);
            }
            quantize_q8_1(d_o_, d_q8_, qd, rows, s);
            dgemv(L.o, L.qs_o, d_tmp_, E_);
            dyn_conv2_add_post(d_x_, d_tmp_, d_dyn_, dyn, L.base_a + 2 * E_, rows, E_, d_group_, s);

            rmsnorm_to_quant_q8_1(d_x_, d_xn_, rows, E_, L.ffn_norm, d_eps_, d_q8_, s);
            dgemv(L.conv_f, L.qs_conv_f, d_dyn_, dyn);
            dyn_conv2_pre_quant_q8_1(d_xn_, d_dyn_, dyn, L.base_f, d_xt_, d_q8_, rows, E_, d_group_, s);
            if (L.qs_gate.q && L.qs_up.q) {
                const Q4S ws[2] = {L.qs_gate, L.qs_up};
                const int rs[2] = {d_ff_, d_ff_};
                float* const os[2] = {d_gate_, d_up_};
                q4s_gemv_segs(ws, rs, os, rs, 2, E_, d_q8_, rows, s);
                swiglu_quant_q8_1(d_gate_, d_up_, rows, d_ff_, d_q8_, s);
            } else if (rows <= 8 && L.gate.ks.q && L.up.ks.q) {
                const Q4KS ws[2] = {L.gate.ks, L.up.ks};
                const int rs[2] = {d_ff_, d_ff_};
                float* const os[2] = {d_gate_, d_up_};
                q4ks_gemv_segs(ws, rs, os, rs, 2, E_, d_q8_, rows, s);
                swiglu_quant_q8_1(d_gate_, d_up_, rows, d_ff_, d_q8_, s);
            } else if (d_mlp_tp2_ && L.gate.nv.codes && L.up.nv.codes && L.gate_h1.nv.codes && L.up_h1.nv.codes &&
                       L.down.nv.codes && L.down_h1.nv.codes) {
                const int half = d_ff_ / 2;
                cudaStream_t s1 = st_[1];
                // Rank 1 reads d_xt_ directly over P2P, computes its half of gate/up + swiglu + down into d_tmp1_,
                // and rank 0's dyn_conv2_add_post reduces d_tmp_ + d_tmp1_ in one pass.
                ck(cudaEventRecord(peer_ev_[0], s), "draft ev0 mlp");
                {
                    Nvf4Segs segs0;
                    segs0.codes[0] = L.gate.nv.codes; segs0.sc[0] = L.gate.nv.sc; segs0.S[0] = L.gate.nv.S; segs0.out[0] = d_gate_; segs0.out_stride[0] = half; segs0.cum[0] = half;
                    segs0.codes[1] = L.up.nv.codes;   segs0.sc[1] = L.up.nv.sc;   segs0.S[1] = L.up.nv.S;   segs0.out[1] = d_up_;   segs0.out_stride[1] = half; segs0.cum[1] = d_ff_;
                    segs0.nsegs = 2;
                    nvf4_gemv_segs(segs0, E_, d_q8_, rows, s);
                    swiglu_quant_q8_1(d_gate_, d_up_, rows, half, d_q8_, s);
                    nvf4_gemv(L.down.nv, E_, half, d_q8_, d_tmp_, E_, rows, s);
                }
                {
                    ck(cudaSetDevice(1), "set device");
                    ck(cudaStreamWaitEvent(s1, peer_ev_[0], 0), "draft wait1 mlp");
                    quantize_q8_1(d_xt_, d_q8_peer_, E_, rows, s1);
                    Nvf4Segs segs1;
                    segs1.codes[0] = L.gate_h1.nv.codes; segs1.sc[0] = L.gate_h1.nv.sc; segs1.S[0] = L.gate_h1.nv.S; segs1.out[0] = d_gate1_; segs1.out_stride[0] = half; segs1.cum[0] = half;
                    segs1.codes[1] = L.up_h1.nv.codes;   segs1.sc[1] = L.up_h1.nv.sc;   segs1.S[1] = L.up_h1.nv.S;   segs1.out[1] = d_up1_;   segs1.out_stride[1] = half; segs1.cum[1] = d_ff_;
                    segs1.nsegs = 2;
                    nvf4_gemv_segs(segs1, E_, d_q8_peer_, rows, s1);
                    swiglu_quant_q8_1(d_gate1_, d_up1_, rows, half, d_q8_peer_, s1);
                    nvf4_gemv(L.down_h1.nv, E_, half, d_q8_peer_, d_tmp1_, E_, rows, s1);
                    ck(cudaEventRecord(peer_ev_[1], s1), "draft ev1 mlp");
                    ck(cudaSetDevice(0), "set device");
                    ck(cudaStreamWaitEvent(s, peer_ev_[1], 0), "draft wait0 mlp");
                }
                dyn_conv2_add_post(d_x_, d_tmp_, d_dyn_, dyn, L.base_f + 2 * E_, rows, E_, d_group_, s, d_tmp1_);
            } else if (L.gate.nv.codes && L.up.nv.codes) {
                Nvf4Segs segs;
                segs.codes[0] = L.gate.nv.codes; segs.sc[0] = L.gate.nv.sc; segs.S[0] = L.gate.nv.S; segs.out[0] = d_gate_; segs.out_stride[0] = d_ff_; segs.cum[0] = d_ff_;
                segs.codes[1] = L.up.nv.codes;   segs.sc[1] = L.up.nv.sc;   segs.S[1] = L.up.nv.S;   segs.out[1] = d_up_;   segs.out_stride[1] = d_ff_; segs.cum[1] = 2 * d_ff_;
                segs.nsegs = 2;
                nvf4_gemv_segs(segs, E_, d_q8_, rows, s);
                swiglu_quant_q8_1(d_gate_, d_up_, rows, d_ff_, d_q8_, s);
                dgemv(L.down, L.qs_down, d_tmp_, E_);
                dyn_conv2_add_post(d_x_, d_tmp_, d_dyn_, dyn, L.base_f + 2 * E_, rows, E_, d_group_, s);
            } else {
                dgemv(L.gate, L.qs_gate, d_gate_, d_ff_);
                dgemv(L.up, L.qs_up, d_up_, d_ff_);
                swiglu_quant_q8_1(d_gate_, d_up_, rows, d_ff_, d_q8_, s);
                dgemv(L.down, L.qs_down, d_tmp_, E_);
                dyn_conv2_add_post(d_x_, d_tmp_, d_dyn_, dyn, L.base_f + 2 * E_, rows, E_, d_group_, s);
            }
        }
        rmsnorm_to_quant_q8_1(d_x_ + E_, d_r_, nout, E_, d_output_norm_, d_eps_, d_q8_, s);
        dgemv(d_sel_hidden_, sel_q4s_, d_hsel_, d_rank_);
    };

    if (use_graph) {
        if (!draft_graphs_[nout]) {
            cudaGraph_t g = nullptr;
            if (d_mlp_tp2_) {
                ck(cudaSetDevice(0), "set device"); ck(cudaStreamSynchronize(st), "sync draft st0");
                ck(cudaSetDevice(1), "set device"); ck(cudaStreamSynchronize(st_[1]), "sync draft st1");
                ck(cudaSetDevice(0), "set device");
            }
            ck(cudaStreamBeginCapture(st, cudaStreamCaptureModeThreadLocal), "draft graph capture begin");
            run_draft_layers(st, d_pos0_[0]);
            ck(cudaStreamEndCapture(st, &g), "draft graph capture end");
            ck(cudaGraphInstantiate(&draft_graphs_[nout], g, nullptr, nullptr, 0), "draft graph instantiate");
            ck(cudaGraphDestroy(g), "draft graph destroy");
        }
        ck(cudaGraphLaunch(draft_graphs_[nout], st), "draft graph launch");
    } else {
        run_draft_layers(0, nullptr);
    }
    if (prof) {
        ck(cudaSetDevice(0), "set device");
        ck(cudaStreamSynchronize(use_graph ? st : 0), "sync draft layers");
        t_layers += std::chrono::duration<double, std::milli>(pnow() - t_embed0).count();
    }
    auto t_head0 = pnow();
    cudaStream_t head_src_st = use_graph ? st : 0;
    if (p2p_) {
        ck(cudaSetDevice(0), "set device");
        ck(cudaMemcpyPeerAsync(sc_[1].xn, 1, d_r_, 0, (size_t) nout * E_ * 4, head_src_st), "r p2p to rank1");
        // Rank 1's head stream (st_[1]) waits directly on head_src_st's peer event without round-tripping through stream 0.
        ck(cudaEventRecord(peer_ev_[0], head_src_st), "ev0 r copy");
        if (head_src_st != st_[0] && st_[0]) ck(cudaStreamWaitEvent(st_[0], peer_ev_[0], 0), "wait0 r ready");
        ck(cudaSetDevice(1), "set device");
        ck(cudaStreamWaitEvent(st_[1], peer_ev_[0], 0), "wait1 r copy");
        ck(cudaSetDevice(0), "set device");
    } else {
        if (use_graph) ck(cudaStreamSynchronize(st), "sync draft for host r");
        std::vector<float> r_host((size_t) nout * E_);
        ck(cudaMemcpy(r_host.data(), d_r_, r_host.size() * 4, cudaMemcpyDeviceToHost), "r d2h");
        ck(cudaSetDevice(1), "set device");
        ck(cudaMemcpy(sc_[1].xn, r_host.data(), r_host.size() * 4, cudaMemcpyHostToDevice), "r to rank1");
    }
    ck(cudaSetDevice(0), "set device");
    ck(cudaMemcpyAsync(d_hsel_pin_, d_hsel_, (size_t) nout * d_rank_ * 4, cudaMemcpyDeviceToHost, head_src_st), "hsel d2h");
    compute_head_topk(d_r_, sc_[1].xn, nout, d_topk_, tk_ids_buf_, tk_lps_buf_);
    if (use_graph) {
        // Ensure d_hsel_pin_ D2H on st has finished before host selector reads it.
        ck(cudaSetDevice(0), "set device");
        ck(cudaStreamSynchronize(head_src_st), "sync hsel d2h");
    }
    if (prof) {
        t_head = std::chrono::duration<double, std::milli>(pnow() - t_head0).count();
    }
    auto t_sel0 = pnow();
    float* pred = d_pred_buf_.data();
    float* succ = d_succ_buf_.data();
    float joint_p = 1.0f;
    int emit_n = nout;
    const int min_keep = std::min(nout, 3);
    for (int i = 0; i < nout; ++i) {
        const uint32_t prev = i == 0 ? anchor : drafts[i - 1];
        const uint8_t* prow = (const uint8_t*) d_pred_t_->data + (size_t) prev * d_pred_t_->row_bytes();
        dequant_selector_row_host(d_pred_t_->type, prow, d_rank_, pred);
        const float* h = d_hsel_pin_ + (size_t) i * d_rank_;
        float best_score = -INFINITY;
        uint32_t best_id = (uint32_t) tk_ids_buf_[(size_t) i * d_topk_];
        float best_lp = tk_lps_buf_[(size_t) i * d_topk_];
        for (int k = 0; k < d_topk_; ++k) {
            const uint32_t cid = (uint32_t) tk_ids_buf_[(size_t) i * d_topk_ + k];
            const float lp = tk_lps_buf_[(size_t) i * d_topk_ + k];
            const uint8_t* srow = (const uint8_t*) d_succ_t_->data + (size_t) cid * d_succ_t_->row_bytes();
            dequant_selector_row_host(d_succ_t_->type, srow, d_rank_, succ);
            float dot = 0.f;
            for (int r = 0; r < d_rank_; ++r) dot += pred[(size_t) r] * h[r] * succ[(size_t) r];
            const float score = lp + dot;
            if (score > best_score) { best_score = score; best_id = cid; best_lp = lp; }
        }
        drafts[i] = best_id;
        if (min_joint_p > 0.f) {
            joint_p *= std::exp(best_lp);
            if (i + 1 > min_keep && joint_p < min_joint_p) {
                emit_n = i;
                break;
            }
        }
    }
    if (prof) {
        t_sel = std::chrono::duration<double, std::milli>(pnow() - t_sel0).count();
        std::fprintf(stderr, "[drafter-profile] layers=%.1fms head=%.1fms sel=%.1fms\n", t_layers, t_head, t_sel);
    }
    return emit_n;
}

}  // namespace gl
