// src/models/hy4flash/session_engram.cpp - Session Engram: the layer step, the prefetch, the early rows and the step.
#include "models/hy4flash/session_internal.hpp"

namespace basalt::models::hy4flash {

// The Engram step of layer `l` on the streams of R rows, arows_ rows a step.
bool Session::engram(int l, int64_t pos0, int R, const int32_t* tokens, std::string& err) {
    float* x0 = X_;
    bool ok = true;
    for (int off = 0; ok && off < R; off += arows_) {
        X_ = x0 + (size_t) off * 4 * g_.n_embd;
        ok = engram_step(l, pos0 + off, std::min(arows_, R - off), tokens + off, err, off);
    }
    X_ = x0;
    if (ok && !win(R) && !pf_.empty()) {
        const EngramInfo& en = m_.pack().engram;
        for (size_t e = 0; e < en.layers.size(); ++e) {
            if (en.layers[e] != l) continue;
            if (e + 1 < en.layers.size() && !pf_[e + 1].issued) issue_engram_layer(e + 1);
            else if (e + 1 == en.layers.size() && next_chunk_R_ > 0 && next_chunk_toks_ && !next_pf_.issued)
                prefetch_next_chunk_engram();
            break;
        }
    }
    return ok;
}

void Session::issue_engram_layer(size_t e) {
    const EngramInfo& en = m_.pack().engram;
    const int n_cols = en.n_cols(), W = en.row_values;
    Prefetch& p = pf_[e];
    p.valid.assign((size_t) pf_R_, 1.f);
    p.at.assign((size_t) pf_R_, -1);
    for (int t = 0; t < pf_R_; ++t)
        if (early_of_[(size_t) t] >= 0) p.valid[(size_t) t] = early_[(size_t) early_of_[(size_t) t]].valid;
    std::vector<uint32_t> ids(pf_own_.size() * n_cols);
    for (size_t i = 0; i < pf_own_.size(); ++i) {
        const int t = pf_own_[i];
        const int64_t pos = pf_pos0_ + t;
        const int32_t p1 = pos >= 1 ? hist_[(size_t) pos - 1] : -1, p2 = pos >= 2 ? hist_[(size_t) pos - 2] : -1;
        engram_ids(en, (int) e, hist_[(size_t) pos], p1, p2, pos, false, ids.data() + i * n_cols, p.valid[(size_t) t]);
        p.at[(size_t) t] = (int) i;
    }
    if (pf_own_.empty()) return;
    p.raw.resize(pf_own_.size() * n_cols * W);
    p.tk = m_.engram_reader().issue(ids.data(), ids.size(), p.raw.data());
    p.issued = true;
}

void Session::prefetch_next_chunk_engram() {
    const EngramInfo& en = m_.pack().engram;
    if (en.layers.empty() || next_chunk_R_ <= 0 || !next_chunk_toks_) return;
    const int n_cols = en.n_cols(), W = en.row_values, R = next_chunk_R_;
    const int64_t pos0 = next_chunk_pos0_;
    const int32_t* toks = next_chunk_toks_;
    Prefetch& p = next_pf_;
    p = Prefetch{};
    p.valid.assign((size_t) R, 1.f);
    p.at.resize((size_t) R);
    std::vector<uint32_t> ids((size_t) R * n_cols);
    for (int t = 0; t < R; ++t) {
        const int64_t pos = pos0 + t;
        const int32_t p1 = t >= 1 ? toks[t - 1] : (pos >= 1 && (size_t) (pos - 1) < hist_.size() ? hist_[(size_t) pos - 1] : -1);
        const int32_t p2 = t >= 2 ? toks[t - 2] : (pos >= 2 && (size_t) (pos - 2) < hist_.size() ? hist_[(size_t) pos - 2] : -1);
        engram_ids(en, 0, toks[t], p1, p2, pos, false, ids.data() + (size_t) t * n_cols, p.valid[(size_t) t]);
        p.at[(size_t) t] = t;
    }
    p.raw.resize((size_t) R * n_cols * W);
    p.tk = m_.engram_reader().issue(ids.data(), ids.size(), p.raw.data());
    p.issued = true;
    next_pf_pos0_ = pos0;
    next_pf_R_ = R;
}

void Session::drain_next_engram() {
    std::string ignore;
    if (next_pf_.issued && !next_pf_.collected) m_.engram_reader().collect(next_pf_.tk, ignore);
    next_pf_ = Prefetch{};
    next_pf_pos0_ = 0;
    next_pf_R_ = 0;
}

void Session::prefetch_engram(int64_t pos0, int R) {
    const EngramInfo& en = m_.pack().engram;
    early_of_.assign((size_t) R, -1);
    pf_own_.clear();
    pf_own_.reserve((size_t) R);
    for (int t = 0; t < R; ++t) {
        const int64_t pos = pos0 + t;
        const int32_t tok = hist_[(size_t) pos], p1 = pos >= 1 ? hist_[(size_t) pos - 1] : -1, p2 = pos >= 2 ? hist_[(size_t) pos - 2] : -1;
        for (size_t k = 0; k < early_.size() && early_of_[(size_t) t] < 0; ++k) {
            const EarlyRow& er = early_[k];
            if (er.pos == pos && er.tok == tok && er.p1 == p1 && er.p2 == p2) early_of_[(size_t) t] = (int) k;
        }
        if (early_of_[(size_t) t] < 0) pf_own_.push_back(t);
    }
    pf_pos0_ = pos0;
    pf_R_ = R;
    pf_.assign(en.layers.size(), Prefetch());
    if (en.layers.empty()) return;
    if (R > kMaxWindow) {
        // For prompt chunks, issue only the first Engram layer (layer 1) before layer 0 so layer 0 launches on the GPU
        // immediately; later Engram layers (11, 21, 31) are staggered after the preceding Engram layer completes.
        if (next_pf_.issued && next_pf_pos0_ == pos0 && next_pf_R_ == R && pf_own_.size() == (size_t) R) {
            pf_[0] = std::move(next_pf_);
            next_pf_ = Prefetch{};
            next_pf_pos0_ = 0;
            next_pf_R_ = 0;
        } else {
            if (next_pf_.issued) drain_next_engram();
            issue_engram_layer(0);
        }
        return;
    }
    for (size_t e = 0; e < en.layers.size(); ++e) issue_engram_layer(e);
}

// Waits for the reads still in flight (their buffers are ours).
void Session::drain_prefetch() {
    std::string ignore;
    for (Prefetch& p : pf_)
        if (p.issued && !p.collected) m_.engram_reader().collect(p.tk, ignore);
    pf_.clear();
    settle_early();
}

// Every Engram layer's rows of window row (pos, tok) after p1 and p2, in one ticket.
void Session::issue_early(int64_t pos, int32_t tok, int32_t p1, int32_t p2) {
    const EngramInfo& en = m_.pack().engram;
    if (en.layers.empty() || early_.size() >= (size_t) kMaxWindow) return;
    const int n_cols = en.n_cols(), W = en.row_values, ne = (int) en.layers.size();
    EarlyRow r;
    r.pos = pos;
    r.tok = tok;
    r.p1 = p1;
    r.p2 = p2;
    std::vector<uint32_t> ids((size_t) ne * n_cols);
    for (int e = 0; e < ne; ++e) engram_ids(en, e, tok, p1, p2, pos, false, ids.data() + (size_t) e * n_cols, r.valid);
    r.raw.resize((size_t) ne * n_cols * W);
    r.tk = m_.engram_reader().issue(ids.data(), ids.size(), r.raw.data());
    early_.push_back(std::move(r));
}

// The drafter starts the window at `pos`: its first row, the anchor, has all it needs.
void Session::early_window(int32_t anchor, int64_t pos) {
    settle_early();
    if (pos > (int64_t) hist_.size()) return;
    early_pos_ = pos;
    early_tok_[0] = anchor;
    issue_early(pos, anchor, pos >= 1 ? hist_[(size_t) pos - 1] : -1, pos >= 2 ? hist_[(size_t) pos - 2] : -1);
}

// The heads made draft j - 1, window row j's token (DflyRunner::finish's on_row: the card runs the next head meanwhile).
void Session::early_draft_row(int j, int32_t tok) {
    if (early_pos_ < 0 || j < 1 || j >= kMaxWindow) return;
    early_tok_[j] = tok;
    const int64_t pos = early_pos_ + j;
    const int32_t p2 = j >= 2 ? early_tok_[j - 2] : early_pos_ >= 1 ? hist_[(size_t) early_pos_ - 1] : -1;
    issue_early(pos, tok, early_tok_[j - 1], p2);
}

// The early rows' reads land (their buffers are ours) and are dropped.
void Session::settle_early() {
    std::string ignore;
    for (EarlyRow& r : early_)
        if (!r.collected) m_.engram_reader().collect(r.tk, ignore);
    early_.clear();
    early_pos_ = -1;
}

bool Session::engram_step(int l, int64_t pos0, int R, const int32_t* tokens, std::string& err, int off) {
    const EngramInfo& en = m_.pack().engram;
    int e = -1;
    for (size_t k = 0; k < en.layers.size(); ++k)
        if (en.layers[k] == l) e = (int) k;
    if (e < 0) return true;
    // The prompt line reports a prompt, so a decode that follows one adds nothing to it.
    const bool time_prompt = big_.rows != 0;
    struct Lap {
        double* acc;
        double start;
        ~Lap() { if (acc) *acc += now_ms() - start; }
    } lap{time_prompt ? &t_eng_ms_ : nullptr, time_prompt ? now_ms() : 0};
    const auto collect = [&](ngram::PleReader::Ticket ticket) {
        Lap wait{time_prompt ? &t_eng_read_ms_ : nullptr, time_prompt ? now_ms() : 0};
        return m_.engram_reader().collect(ticket, err);
    };
    const int n_cols = en.n_cols(), W = en.row_values;
    const size_t row_bytes = (size_t) n_cols * W;
    // Each step writes its own slice of h_eraw_ / h_evalid_, so only the first step of an Engram layer waits on the
    // previous Engram layer's upload (which ran several layers earlier and has already landed).
    if (off == 0 && eng_ev_) core::window_sync::host_sync(eng_ev_);
    Prefetch* pf = (size_t) e < pf_.size() ? &pf_[(size_t) e] : nullptr;
    std::vector<uint8_t> own_raw;
    const uint8_t* raw = nullptr;
    float* h_val = h_evalid_ + off;
    const float* d_val = d_evalid_ + off;
    uint8_t* h_dst = h_eraw_ + (size_t) off * row_bytes;
    const uint8_t* d_dst = d_eraw_ + (size_t) off * row_bytes;
    bool all_pf = pf != nullptr;
    if (pf) {
        if (pf->issued && !pf->collected) {
            if (!collect(pf->tk)) return false;
            pf->collected = true;
        }
        for (int t = 0; t < R; ++t) {
            const int k = early_of_[(size_t) (off + t)];
            if (k >= 0) {
                all_pf = false;
                if (!early_[(size_t) k].collected) {
                    if (!collect(early_[(size_t) k].tk)) return false;
                    early_[(size_t) k].collected = true;
                }
            }
            h_val[t] = pf->valid[(size_t) (off + t)];
        }
    } else {
        std::vector<uint32_t> ids((size_t) R * n_cols);
        for (int t = 0; t < R; ++t) {
            const int64_t pos = row_pos(pos0 - off, off + t);
            const std::vector<int32_t>& hist = row_hist(off + t);
            const int32_t p1 = pos >= 1 ? hist[(size_t) pos - 1] : -1, p2 = pos >= 2 ? hist[(size_t) pos - 2] : -1;
            float valid = 1.f;
            engram_ids(en, e, tokens[t], p1, p2, pos, false, ids.data() + (size_t) t * n_cols, valid);
            h_val[t] = valid;
        }
        own_raw.resize((size_t) R * row_bytes);
        ngram::PleReader& rd = m_.engram_reader();
        const ngram::PleReader::Ticket tk = rd.issue(ids.data(), ids.size(), own_raw.data());
        if (!collect(tk)) return false;
        raw = own_raw.data();
    }
    // Pack the raw E4M3 rows into pinned staging (1/4 the bytes of fp32) and run E4M3 dequant + RMSNorm on the GPU.
    const double norm_start = time_prompt ? now_ms() : 0;
    if (!pf) {
        std::memcpy(h_dst, raw, (size_t) R * row_bytes);
    } else if (all_pf && R > 0) {
        std::memcpy(h_dst, pf->raw.data() + (size_t) pf->at[(size_t) off] * row_bytes, (size_t) R * row_bytes);
    } else {
        for (int t = 0; t < R; ++t) {
            const int k = early_of_[(size_t) (off + t)];
            const uint8_t* src = k >= 0 ? early_[(size_t) k].raw.data() + (size_t) e * row_bytes
                                        : pf->raw.data() + (size_t) pf->at[(size_t) (off + t)] * row_bytes;
            std::memcpy(h_dst + (size_t) t * row_bytes, src, row_bytes);
        }
    }
    if (time_prompt) t_eng_norm_ms_ += now_ms() - norm_start;
    const size_t copy_bytes = (size_t) R * row_bytes;
    if (copy_bytes % 4 == 0) put_f32((float*) eraw_, (const float*) h_dst, (const float*) d_dst, (int64_t) (copy_bytes / 4));
    else cudaMemcpyAsync(eraw_, h_dst, copy_bytes, cudaMemcpyHostToDevice, stream_);
    put_f32(evalid_, h_val, d_val, R);
    if (!eng_ev_) cudaEventCreateWithFlags(&eng_ev_, cudaEventDisableTiming);
    cudaEventRecord(eng_ev_, stream_);
    engram_norm_e4m3(eraw_, F(l, "engram_lookup_norm.weight"), evalid_, R, n_cols, W, erows_, stream_);
    if (off == 0) q8_sc_reset();
    gemm(T(l, "engram_kv.weight"), erows_, ekv_, n_cols * W, 5 * g_.n_embd, R);
    EngramArgs a;
    a.n_embd = g_.n_embd;
    engram_apply(ekv_, F(l, "engram_kv_b.weight"), F(l, "engram_gate.weight"), F(l, "engram_pre_gamma.weight"),
                 F(l, "engram_hc_scale.weight"), evalid_, R, a, X_, stream_);
    return true;
}

}  // namespace basalt::models::hy4flash
