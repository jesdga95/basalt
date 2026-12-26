// src/models/hy4flash/session_ops.cpp - Session device allocation and puts, the q8 products, gemm, the heads product and the wide scratch.
#include "models/hy4flash/session_internal.hpp"

#include "basalt/core/device_take.hpp"

namespace basalt::models::hy4flash {

void* Session::alloc(size_t bytes, bool& ok) { return core::device_take(*alloc_to_, bytes, ok); }

bool Session::adapts(int l, At at) const {
    if (!adapted_ || !m_.adapters()) return false;
    const int place = place_of(l, at);
    if (bsegs_.empty()) return adapter_ >= 0 && m_.adapters()->host(place, adapter_) != nullptr;
    return m_.adapters()->touches(place);
}

void Session::stage_batch_adapters(int R) {
    if (!m_.adapters() || bsegs_.empty()) return;
    int32_t ad[kBatchRows];
    std::fill_n(ad, kBatchRows, adapter::Bank::kBase);
    for (const Seg& sg : bsegs_) std::fill_n(ad + sg.row0, sg.rows, sg.s->adapter_);
    adapted_ = std::any_of(ad, ad + R, [](int32_t a) { return a >= 0; });
    if (adapted_ && sc_->ad_rows) put_i32(sc_->ad_rows, ad, (size_t) R);
}

void Session::adapt(int l, std::initializer_list<std::pair<At, float*>> to, const float* x, int rows) {
    if (!adapted_ || !m_.adapters() || rows <= 0) return;
    const adapter::Bank& bank = *m_.adapters();
    const int dev = m_.card_device(card_);
    std::vector<adapter::Step> steps;
    steps.reserve(to.size());
    for (const auto& [at, y] : to) {
        const int place = place_of(l, at);
        steps.push_back({place, y, bank.places().list[(size_t) place].out});
    }
    if (!bsegs_.empty()) {
        adapter::window(bank, dev, steps, x, adapter::Num::F32, adapter::Num::F32, rows, sc_->ad_rows, sc_->ad_z, stream_, 1);
        return;
    }
    if (adapter_ < 0) return;
    constexpr int kAdChunkRows = 512;
    const int in = bank.places().list[(size_t) steps[0].place].in;
    for (int t = 0; t < rows; t += kAdChunkRows) {
        const int nc = std::min(kAdChunkRows, rows - t);
        std::vector<adapter::Step> sub = steps;
        for (adapter::Step& s : sub) s.y = static_cast<float*>(s.y) + (int64_t) t * s.ld;
        adapter::chunk(bank, dev, adapter_, sub, x + (int64_t) t * in, adapter::Num::F32, adapter::Num::F32, nc, sc_->ad_z, stream_);
    }
}

void Session::adapt_stream(int l, float* x, int rows) {
    if (!adapts(l, At::Stream) || rows <= 0) return;
    const adapter::Bank& bank = *m_.adapters();
    const int dev = m_.card_device(card_);
    const int place = place_of(l, At::Stream);
    const int E = g_.n_embd, S = g_.hc_mult;
    if (!bsegs_.empty()) {
        const adapter::Step s{place, x, E};
        adapter::window(bank, dev, {&s, 1}, x, adapter::Num::F32, adapter::Num::F32, rows * S, sc_->ad_rows, sc_->ad_z, stream_, S);
        return;
    }
    if (adapter_ < 0) return;
    constexpr int kAdChunkRows = 512;
    for (int t = 0; t < rows; t += kAdChunkRows) {
        const int nc = std::min(kAdChunkRows, rows - t);
        float* const p = x + (int64_t) t * S * E;
        const adapter::Step s{place, p, E};
        adapter::chunk(bank, dev, adapter_, {&s, 1}, p, adapter::Num::F32, adapter::Num::F32, (int64_t) nc * S, sc_->ad_z, stream_);
    }
}

// A prompt chunk's small inputs from the host: staged in mapped memory and copied by a kernel, so they do not wait on a copy
// engine behind the expert ring's copies (one piece queued there holds every later copy). A window copies as before.
void Session::put_i32(int32_t* dst, const int32_t* src, size_t n) {
    if (n == 0) return;
    if (rows_ <= kMaxWindow || !big_bufs_) {
        cudaMemcpyAsync(dst, src, n * 4, cudaMemcpyHostToDevice, stream_);
        return;
    }
    size_t off = 0;
    while (off < n) {
        const size_t take = std::min(kStageInts, n - off);
        if (sc_->stage_at + take > kStageInts) {   // full: wait until the kernels queued so far have read their rows
            cudaStreamSynchronize(stream_);
            sc_->stage_at = 0;
        }
        std::memcpy(stage_h_ + sc_->stage_at, src + off, take * 4);
        bk::copy_i32x3_from_mapped(dst + off, stage_d_ + sc_->stage_at, (int64_t) take, nullptr, nullptr, 0, nullptr, nullptr, 0, stream_);
        sc_->stage_at += (take + 3) & ~(size_t) 3;
        off += take;
    }
}

// n floats from mapped pinned host memory the caller keeps until the stream has read it
void Session::put_f32(float* dst, const float* host_src, const float* dev_src, int64_t n) {
    if (n <= 0) return;
    if (rows_ <= kMaxWindow || !big_bufs_) {
        cudaMemcpyAsync(dst, host_src, (size_t) n * 4, cudaMemcpyHostToDevice, stream_);
        return;
    }
    if (n % 4 || (uintptr_t) dev_src % 16 || (uintptr_t) dst % 16)
        bk::copy_i32x3_from_mapped((int32_t*) dst, (const int32_t*) dev_src, n, nullptr, nullptr, 0, nullptr, nullptr, 0, stream_);
    else
        bk::copy_from_mapped(dst, dev_src, n, stream_);
}

void Session::q8_sc_reset() {
    q8_sc_n_ = 0;
    q8_sc_at_ = 0;
}

bool Session::q8_ok(const DevTensor* w, int n_in, int n_out, int R) const {
    return w && w->q8_planes && mmq_xq_ && q8_sc_t_ && R > kMaxWindow &&
           (n_in % 64) == 0 && (n_out % 2) == 0 &&
           basalt::prefill::q8::scale_plane_bytes(n_out, n_in) <= q8_sc_cap_ &&
           basalt::prefill::q8::act_bytes(std::min(R, arows_), n_in) <= q8_act_bytes_;
}

int Session::q8_max_rows(int n_in) const {
    const size_t per_row = (size_t) n_in + (size_t) (n_in >> 5) * sizeof(float);
    const size_t overhead = 16u + (size_t) (n_in >> 5) * 128u * sizeof(float);
    if (per_row == 0 || q8_act_bytes_ <= overhead) return arows_;
    int64_t r = ((int64_t) ((q8_act_bytes_ - overhead) / per_row) / 128) * 128;
    r = std::max<int64_t>(r, arows_);
    while (r > arows_ && basalt::prefill::q8::act_bytes(r, n_in) > q8_act_bytes_) r -= 128;
    return (int) std::min<int64_t>(r, rows_);
}

uint16_t* Session::q8_sc_get(const DevTensor* w, int n_in, int n_out) {
    for (int i = 0; i < q8_sc_n_; ++i)
        if (q8_sc_cache_[i].w == w) return q8_sc_cache_[i].sc_t;
    const size_t need = (basalt::prefill::q8::scale_plane_bytes(n_out, n_in) + 255u) & ~size_t(255);
    if (q8_sc_n_ == kQ8ScCache || q8_sc_at_ + need > q8_sc_cap_) q8_sc_reset();
    uint16_t* dst = reinterpret_cast<uint16_t*>(reinterpret_cast<uint8_t*>(q8_sc_t_) + q8_sc_at_);
    const uint16_t* row_sc = w->q8_planes_scales
        ? w->q8_planes_scales
        : reinterpret_cast<const uint16_t*>(static_cast<const uint8_t*>(w->ptr) + (size_t) n_out * (size_t) n_in);
    basalt::prefill::q8::transpose_scales(row_sc, n_out, n_in, dst, stream_);
    q8_sc_at_ += need;
    q8_sc_cache_[q8_sc_n_++] = {w, dst};
    return dst;
}

void Session::q8p_mmvq(const DevTensor* w, const void* x_q8_1, float* y, int n_in, int n_out, int ncols) {
    if (w->q8_planes_total > 0) {
        bk::Q80Segments seg{};
        seg.n = 1;
        seg.row0[0] = w->q8_planes_row0;
        seg.n_out[0] = n_out;
        seg.x[0] = x_q8_1;
        seg.y[0] = y;
        bk::native_q8_planes_mmvq_segments(w->q8_planes_base, w->q8_planes_total, seg, n_in, ncols, stream_);
    } else {
        bk::native_q8_planes_mmvq(w->ptr, x_q8_1, y, n_in, n_out, ncols, stream_);
    }
}

void Session::q8p_mmvq_pair(const DevTensor* a, const DevTensor* b, const void* x_q8_1,
                   float* ya, int na, float* yb, int nb, int n_in, int ncols) {
    bk::Q80Segments seg{};
    seg.n = 2;
    seg.row0[0] = a->q8_planes_row0; seg.n_out[0] = na; seg.x[0] = x_q8_1; seg.y[0] = ya;
    seg.row0[1] = b->q8_planes_row0; seg.n_out[1] = nb; seg.x[1] = x_q8_1; seg.y[1] = yb;
    bk::native_q8_planes_mmvq_segments(a->q8_planes_base, a->q8_planes_total, seg, n_in, ncols, stream_);
}

// A dense EXL3 (mul1) projection of a hybrid pack (DevTensor::exl3_k2), any R.
// Prompt-sized calls (R >= kExl3Q8Rows): the matrix is dequantized once to Q8 planes in scratch and the product runs
// through the INT8 tensor-core prefill::q8 gemm. Window / small calls: the blob's trellis, suh and svh are decoded on
// the tensor cores in blocks of at most kDenseMul1Rows rows (kernels/dense_mul1.cu).
void Session::gemm_exl3(const DevTensor* w, const float* x, float* y, int n_in, int n_out, int R) {
    namespace q8 = basalt::prefill::q8;
    if (R >= kExl3Q8Rows && mmq_xq_ && exl3_q8_ && (n_in % 64) == 0 && (n_out % 2) == 0) {
        bk::dense_mul1_to_q8(w->ptr, exl3_q8_, exl3_q8_bytes_, n_in, n_out, w->exl3_k2, stream_);
        const int8_t* codes = (const int8_t*) exl3_q8_;
        const uint16_t* scales = (const uint16_t*) ((const char*) exl3_q8_ +
                                                    bk::dense_q8_scales_offset((int64_t) n_out, (int64_t) n_in));
        const int max_r = std::max(1, q8_max_rows(n_in));
        for (int r0 = 0; r0 < R; r0 += max_r) {
            const int nb = std::min(max_r, R - r0);
            q8::quantize(x + (size_t) r0 * n_in, nb, n_in, n_in, mmq_xq_, stream_);
            q8::gemm(codes, scales, n_out, n_in, mmq_xq_, nb, y + (size_t) r0 * n_out, n_out, q8::Epilogue::Store,
                     stream_);
        }
        return;
    }
    for (int r0 = 0; r0 < R; r0 += bk::kDenseMul1Rows) {
        const int g = std::min(R - r0, bk::kDenseMul1Rows);
        bk::dense_mul1_gemm(w->ptr, x + (size_t) r0 * n_in, y + (size_t) r0 * n_out, n_in, n_out, g, w->exl3_k2,
                            exl3_scratch_, exl3_scratch_bytes_, stream_);
    }
}

// y[r] = W x[r] for R rows, 8 at a time: a row's product does not depend on the rows beside it
void Session::gemm(const DevTensor* w, const float* x, float* y, int n_in, int n_out, int R) {
    namespace mmq = basalt::prefill::mmq;
    namespace q8 = basalt::prefill::q8;
    if (w->exl3_k2) { gemm_exl3(w, x, y, n_in, n_out, R); return; }
    if (!win(R) && q8_ok(w, n_in, n_out, R)) {
        const int max_r = q8_max_rows(n_in);
        uint16_t* sc_t = q8_sc_get(w, n_in, n_out);
        for (int r0 = 0; r0 < R; r0 += max_r) {
            const int nb = std::min(max_r, R - r0);
            q8::quantize(x + (size_t) r0 * n_in, nb, n_in, n_in, mmq_xq_, stream_);
            q8::gemm(static_cast<const int8_t*>(w->ptr), sc_t, n_out, n_in, mmq_xq_, nb,
                     y + (size_t) r0 * n_out, n_out, q8::Epilogue::Store, stream_);
        }
        return;
    }
    if (!win(R) && !w->q8_planes && mmq::built() && mmq::fits(w->type, n_out)) {   // a chunk: the tensor-core MMQ product, arows_ rows a time
        if (loaded_.insert({(int) w->type + 100 * card_, n_out}).second) mmq::load(w->type, n_out);
        for (int r0 = 0; r0 < R; r0 += arows_) {
            const int nb = std::min(arows_, R - r0);
            mmq::quantize(x + (size_t) r0 * n_in, nullptr, mmq_xq_, w->type, n_in, n_in, nb, stream_);
            mmq::Product p;
            p.w = w->ptr;
            p.type = w->type;
            p.w_rows = n_out;
            p.w_cols = n_in;
            p.expert_bytes = mmq::matrix_bytes(w->type, n_out, n_in);
            p.n = 1;
            p.xq = mmq_xq_;
            p.bounds = bounds_tab_ + 2 * nb;
            p.ids = mmq_ident_;
            p.total_rows = nb;
            p.max_rows = nb;
            p.dst = y + (size_t) r0 * n_out;
            p.ld_dst = n_out;
            mmq_->run(p, stream_);
        }
        return;
    }
    for (int c0 = 0; c0 < R; c0 += kMaxWindow) {
        const int nc = std::min(kMaxWindow, R - c0);
        bk::native_quantize_q8_1(x + (size_t) c0 * n_in, q8_, n_in, nc, stream_);
        if (w->q8_planes) q8p_mmvq(w, q8_, y + (size_t) c0 * n_out, n_in, n_out, nc);
        else bk::native_mmvq(w->type, w->ptr, q8_, y + (size_t) c0 * n_out, n_in, n_out, nc, stream_);
    }
}

// The per-head products of the absorbed attention (k_b: 192 -> 512, v_b: 512 -> 256 per head): a chunk takes MMQ, a head at a time
// over the rows of the step; a window keeps the kernel that rounds like the other single-row products.
void Session::heads_product(const DevTensor* w, const float* x, int x_head_stride, int x_tok_stride, int H, int rows, int k, int R, float* y) {
    namespace mmq = basalt::prefill::mmq;
    if (!win(R) && R <= arows_ && mmq::built() && mmq::fits(w->type, rows)) {
        if (loaded_.insert({(int) w->type + 100 * card_, rows}).second) mmq::load(w->type, rows);
        // every head is an "expert" of the product with the R rows of the step: one quantisation and one launch for all heads
        head_major_ids(heads_ids_, heads_bounds_, H, R, stream_);
        const size_t mat = mmq::matrix_bytes(w->type, rows, k);
        mmq::quantize(x, heads_ids_, mmq_xq_, w->type, k, x_head_stride, (int64_t) H * R, stream_);
        mmq::Product p;
        p.w = (const uint8_t*) w->ptr;
        p.type = w->type;
        p.w_rows = rows;
        p.w_cols = k;
        p.expert_bytes = mat;
        p.n = H;
        p.xq = mmq_xq_;
        p.bounds = heads_bounds_;
        p.ids = heads_ids_;
        p.total_rows = (int64_t) H * R;
        p.max_rows = R;
        p.dst = y;
        p.ld_dst = rows;
        mmq_->run(p, stream_);
        return;
    }
    q8_0_heads_gemv(w->ptr, x, x_head_stride, x_tok_stride, H, rows, k, R, y, stream_);
}

// Single pre-quantized MMQ product of `nb` rows (nb <= arows_) against weight `w`.
void Session::gemm_mmq_q8(const DevTensor* w, const void* xq, float* y, int n_in, int n_out, int nb) {
    namespace mmq = basalt::prefill::mmq;
    mmq::Product p;
    p.w = w->ptr;
    p.type = w->type;
    p.w_rows = n_out;
    p.w_cols = n_in;
    p.expert_bytes = mmq::matrix_bytes(w->type, n_out, n_in);
    p.n = 1;
    p.xq = xq;
    p.bounds = bounds_tab_ + 2 * nb;
    p.ids = mmq_ident_;
    p.total_rows = nb;
    p.max_rows = nb;
    p.dst = y;
    p.ld_dst = n_out;
    mmq_->run(p, stream_);
}

// A window's normed input xn_ quantized once for the products that read it (gemm quantizes per call): the same kernels and
// bits, fewer launches. A chunk step (R <= arows_) caches the MMQ q8_1 activations in xq_xn_ across projections of the same
// weight type (q_a, kv_a_mqa, indexer.attn_k, attn_gate; dense ffn_gate/up).
void Session::quant_n(int R) {
    xq_n_type_ = -1;
    xq_n_q8p_ = false;
    if (win(R)) bk::native_quantize_q8_1(xn_, xq_n_, g_.n_embd, R, stream_);
}

void Session::gemm_n(const DevTensor* w, float* y, int n_out, int R) {
    namespace mmq = basalt::prefill::mmq;
    namespace q8 = basalt::prefill::q8;
    if (w->exl3_k2) { gemm_exl3(w, xn_, y, g_.n_embd, n_out, R); return; }
    if (!win(R)) {
        if (R <= arows_ && xq_xn_ && q8_ok(w, g_.n_embd, n_out, R)) {
            if (!xq_n_q8p_) {
                q8::quantize(xn_, R, g_.n_embd, g_.n_embd, xq_xn_, stream_);
                xq_n_q8p_ = true;
                xq_n_type_ = -1;
            }
            q8::gemm(static_cast<const int8_t*>(w->ptr), q8_sc_get(w, g_.n_embd, n_out),
                     n_out, g_.n_embd, xq_xn_, R, y, n_out, q8::Epilogue::Store, stream_);
            return;
        }
        if (R <= arows_ && xq_xn_ && !w->q8_planes && mmq::built() && mmq::fits(w->type, n_out)) {
            if (loaded_.insert({(int) w->type + 100 * card_, n_out}).second) mmq::load(w->type, n_out);
            if (xq_n_type_ != w->type) {
                mmq::quantize(xn_, nullptr, xq_xn_, w->type, g_.n_embd, g_.n_embd, R, stream_);
                xq_n_type_ = w->type;
                xq_n_q8p_ = false;
            }
            gemm_mmq_q8(w, xq_xn_, y, g_.n_embd, n_out, R);
            return;
        }
        return gemm(w, xn_, y, g_.n_embd, n_out, R);
    }
    if (w->q8_planes) q8p_mmvq(w, xq_n_, y, g_.n_embd, n_out, R);
    else bk::native_mmvq(w->type, w->ptr, xq_n_, y, g_.n_embd, n_out, R, stream_);   // a batch window's in tiles of 8 columns
}

MlaArgs Session::mla_args(int heads, float base) const {
    MlaArgs a;
    a.heads = heads;
    a.nope = g_.qk_dim - g_.rope_dim;
    a.rope = g_.rope_dim;
    a.rank = g_.kv_lora;
    a.rope_base = base;
    a.scale = 1.0f / std::sqrt((float) g_.qk_dim);
    a.rms_eps = g_.rms_eps;
    a.cell_rope = rope_on_ ? rope_dev_ : nullptr;   // [vision]
    a.sec_h = kMropeH;
    a.sec_w = kMropeW;
    return a;
}

// A batch window of `rows` rows: past a session's own window, the cards' wide buffers (made at the first such window, out
// of the expert tier's room when the card is full).
bool Session::use_wide(int rows, std::string& err) {
    if (rows <= kMaxWindow) return true;
    struct EndCall { Session& s; int was; ~EndCall() { s.set_card(was); } } end_call{*this, card_};
    for (int c = 0; c < (split_ ? 2 : 1); ++c) {
        set_card(c);
        if (!sc_->wide.rows && !make_wide(c, err)) return false;
    }
    wide_bufs_ = true;
    for (int c = 0; c < (split_ ? 2 : 1); ++c) {
        set_card(c);
        use(sc_->wide);
    }
    return true;
}

bool Session::make_wide(int card, std::string& err) {
    Scratch& sc = *sc_;
    const int64_t E = g_.n_embd;
    const int B = m_.batch_rows();
    bool lent = false;
    for (int attempt = 0;; ++attempt) {
        std::string e;
        bool ok = make_bufs(sc.wide, B, e);
        if (ok && card == m_.head_card()) {
            void *f = nullptr, *lg = nullptr;
            ok = cudaMalloc(&f, (size_t) B * E * 4) == cudaSuccess &&
                 cudaMalloc(&lg, (size_t) B * g_.n_vocab * 4) == cudaSuccess;
            if (f) sc.wide.dev.push_back(f);
            if (lg) sc.wide.dev.push_back(lg);
            sc.wide_fin = (float*) f;
            sc.wide_logits = (float*) lg;
            if (!ok) {
                cudaGetLastError();
                sc.wide.release();
                e = "out of device memory for a batch window's logits";
            }
        }
        if (ok) {
            // the rows past a window's own run the graphs' row-wise kernels: they start as zeros, never as stray bits
            cudaMemset(sc.wide.X, 0, (size_t) B * 4 * E * 4);
            cudaMemset(sc.wide.Xn, 0, (size_t) B * 4 * E * 4);
            cudaMemset(sc.wide.lat_out, 0, (size_t) B * g_.n_latent * 4);
            cudaMemset(sc.wide.olat, 0, (size_t) B * max_heads_ * g_.kv_lora * 4);
            cudaDeviceSynchronize();
            if (lent && tier_) {
                std::string r;
                if (!tier_->reclaim(r)) basalt::log::warn("basalt hy4flash", "the batch window's buffers took expert slots: %s", r.c_str());
            }
            return true;
        }
        if (!tier_ || attempt == 2) {
            if (lent && tier_) { std::string r; tier_->reclaim(r); }
            err = e;
            return false;
        }
        cudaStreamSynchronize(stream_);
        if (attempt == 0) tier_->shrink();
        else { tier_->lend_all(); lent = true; }
    }
}

}  // namespace basalt::models::hy4flash
