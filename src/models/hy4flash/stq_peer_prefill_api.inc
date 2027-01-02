// src/models/hy4flash/stq_peer_prefill_api.inc - StqPeerPrefill public wrapper methods extracted from stq_peer_prefill.cpp.
#pragma once

bool StqPeerPrefill::is_open() const { return m_ && m_->open_; }

bool StqPeerPrefill::has_p2p() const { return m_ && m_->open_ && m_->has_p2p_; }

bool StqPeerPrefill::reduces_on_peer() const { return m_ && m_->open_ && m_->reduce_on_peer_; }

int64_t StqPeerPrefill::chunk_rows() const { return m_ && m_->open_ ? m_->chunk_rows_ : 0; }

int StqPeerPrefill::peer_device() const { return m_ && m_->open_ ? m_->peer_device : -1; }

double StqPeerPrefill::peer_scale() const { return m_ ? m_->tuner_.scale() : 1.0; }

bool StqPeerPrefill::direct_link(int main, int peer) {
    return core::can_access_peer(peer, main) && core::can_access_peer(main, peer);
}

bool StqPeerPrefill::open(const Dims& d, std::string& err) { return m_->open(d, err); }

void StqPeerPrefill::close() { m_->close(); }

bool StqPeerPrefill::run(const float* x_main, int n_tokens, float swiglu_limit,
                         const std::vector<Expert>& experts, float* dst_main, void* main_stream, std::string& err,
                         const uint16_t* x_f16_main, const float* rw_main) {
    Impl* const m = m_;
    if (!m->open_) {
        err = "hy4flash: stq peer prefill: not open";
        return false;
    }
    if (experts.empty()) return true;
    if (n_tokens <= 0 || (int64_t) n_tokens > m->d.max_tokens) {
        err = "hy4flash: stq peer prefill: token count outside the chunk cap";
        return false;
    }
    int64_t total = 0;
    for (const Expert& e : experts) {
        if (e.n <= 0 || e.blob == nullptr || e.tok == nullptr || e.out_off < 0 || e.out_off > m->d.max_rows - e.n) {
            err = "hy4flash: stq peer prefill: invalid expert";
            return false;
        }
        total += e.n;
    }
    if (total > m->d.max_rows) {
        err = "hy4flash: stq peer prefill: layer rows exceed the peer's row budget";
        return false;
    }
    std::unique_lock<std::mutex> lk(m->mu);
    m->cv.wait(lk, [&] { return !m->in_flight_ || m->stop_; });
    if (m->stop_) {
        err = "hy4flash: stq peer prefill: closed while a layer was queued";
        return false;
    }
    if (!m->worker_err_.empty()) {
        err = m->worker_err_;
        return false;
    }
    const int slot = (int) (m->tok_seq_++ & 1);
    // Harvest completed timing from this parity's previous layer (non-blocking) before overwriting its events.
    m->poll_timing(slot);
    m->timed_[slot] = false;
    m->last_slot_ = slot;
    {
        OnDevice od(m->main_device);
        if (cudaEventRecord(m->x_ready_ev_, (cudaStream_t) main_stream) != cudaSuccess) {
            err = "hy4flash: stq peer prefill: recording x_ready failed";
            return false;
        }
        if (m->d.tune && cudaEventRecord(m->main_t0_ev_[slot], (cudaStream_t) main_stream) != cudaSuccess) {
            err = "hy4flash: stq peer prefill: recording main_t0 failed";
            return false;
        }
    }
    if (m->tok_used_[slot] && cudaEventSynchronize(m->tok_safe_ev_[slot]) != cudaSuccess) {
        err = "hy4flash: stq peer prefill: waiting for the token slot failed";
        return false;
    }
    m->tok_used_[slot] = true;
    int32_t* const ht = m->h_tok_[slot];
    int32_t* const hp = m->reduce_on_peer_ ? m->h_pair_[slot] : nullptr;
    int64_t off = 0;
    for (const Expert& e : experts) {
        if (m->reduce_on_peer_ && e.pair == nullptr) {
            err = "hy4flash: stq peer prefill: missing pair indices for peer reduction";
            return false;
        }
        for (int i = 0; i < e.n; ++i) {
            const int32_t t = e.tok[i];
            if (t < 0 || t >= n_tokens) {
                err = "hy4flash: stq peer prefill: token index outside the chunk";
                return false;
            }
            ht[off + (size_t) i] = t;
            if (hp) hp[off + (size_t) i] = e.pair[i];
        }
        off += e.n;
    }
    bool any_fused = false;
    if (m->d_x_f16_ == nullptr) {
        for (const Expert& e : experts) {
            const bool p1 = m->stq_cap_rows_ > 0 &&
                            basalt::kernels::cpu::stq_pair_supported(e.L.gu_type) &&
                            basalt::kernels::cpu::stq_pair_supported(e.L.d_type);
            if (e.n <= kFusedRows || p1) {
                any_fused = true;
                break;
            }
        }
    }
    m->job_.x_main = x_main;
    m->job_.x_f16_main = x_f16_main;
    m->job_.rw_main = rw_main;
    m->job_.use_f16_x = (x_f16_main != nullptr && !any_fused);
    m->job_.dst_main = dst_main;
    m->job_.main_stream = main_stream;
    m->job_.n_tokens = n_tokens;
    m->job_.swiglu_limit = swiglu_limit;
    m->job_.tok_slot = slot;
    m->job_.tok_rows = total;
    m->job_.experts = experts;
    m->in_flight_ = true;
    lk.unlock();
    m->cv.notify_one();
    return true;
}

bool StqPeerPrefill::join(void* main_stream, std::string& err) {
    Impl* const m = m_;
    if (!m->open_) {
        err = "hy4flash: stq peer prefill: not open";
        return false;
    }
    {
        std::unique_lock<std::mutex> lk(m->mu);
        m->cv.wait(lk, [&] { return !m->in_flight_; });
        if (!m->worker_err_.empty()) {
            err = m->worker_err_;
            return false;
        }
    }
    OnDevice od(m->main_device);
    if (m->d.tune) {
        if (cudaEventRecord(m->main_t1_ev_[m->last_slot_], (cudaStream_t) main_stream) == cudaSuccess)
            m->timed_[m->last_slot_] = true;
        else
            cudaGetLastError();
    }
    const cudaEvent_t done_ev = m->has_p2p_ ? m->layer_done_ev_ : m->main_layer_done_ev_;
    const cudaError_t e = cudaStreamWaitEvent((cudaStream_t) main_stream, done_ev, 0);
    if (e != cudaSuccess) {
        err = std::string("hy4flash: stq peer prefill: ordering the main stream failed: ") + cudaGetErrorString(e);
        return false;
    }
    return true;
}

