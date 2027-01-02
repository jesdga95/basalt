// src/models/hy4flash/session_moe_prompt_ahead.inc - publish, await_ids, read_ahead, warm_experts, moe_group extracted from session_moe_prompt.cpp.
#pragma once

// Rows g0..g0+G of the latent, their ids, to the mapped staging, behind the sequence word the host waits on; and the rows
// quantised for the card's experts.
void Session::publish(int g0, int G) {
    const int K = g_.n_used, L = g_.n_latent;
    bk::doorbell_publish(xlat_ + (size_t) g0 * L, ids_ + (size_t) g0 * K, nullptr, (int64_t) G * L, (int64_t) G * K, d_x_, d_ids_,
                         nullptr, d_words_, stream_);
    ++sc_->seq_want;
    bk::native_quantize_q8_1(xlat_ + (size_t) g0 * L, ex_xq_, L, G, stream_);
}

// The published ids have landed (the stream goes on meanwhile); a launch that failed never writes them.
bool Session::await_ids(std::string& err) {
    std::atomic_ref<uint32_t> seq(*h_words_);
    if (seq.load(std::memory_order_acquire) == sc_->seq_want) {
        return true;
    }
    (void) cudaStreamQuery(stream_);   // flush the driver queue before spinning
    {   // the spin counts as the window's gpu_wait; the fallback sync below times itself
        core::window_sync::HostSpin spin;
        for (int s = 0; s < (1 << 22); ++s) {
            if (seq.load(std::memory_order_acquire) == sc_->seq_want) {
                return true;
            }
            platform::cpu_relax();
        }
    }
    const cudaError_t ended = core::window_sync::host_sync(stream_);
    if (seq.load(std::memory_order_acquire) == sc_->seq_want) return true;
    err = "the router's ids did not arrive";
    if (ended != cudaSuccess) err += std::string(": ") + cudaGetErrorString(ended);
    sc_->seq_want = seq.load(std::memory_order_acquire);
    return false;
}

void Session::read_ahead(int l, uint32_t word, cudaStream_t st) {
    if (ra_.empty()) {   // every layer's ranges, once
        // Leave room for the active KV and expert traffic alongside the projections.
        int l2 = 0;
        uint64_t cap = kReadAheadBytes;
        if (cudaDeviceGetAttribute(&l2, cudaDevAttrL2CacheSize, m_.card_device(card_)) == cudaSuccess && l2 > 0)
            cap = std::min<uint64_t>(kReadAheadBytes, ((uint64_t) l2 * 5 / 6) & ~15ull);
        ra_.resize((size_t) g_.n_layers);
        for (int k = 0; k < g_.n_layers; ++k) {
            L2Ranges& r = ra_[(size_t) k];
            uint64_t left = cap;
            int n = 0;
            const auto add = [&](const DevTensor* t) {
                if (t == nullptr || n == kL2Ranges || ((uintptr_t) t->ptr & 15) != 0) return;
                r.p[n] = t->ptr;
                r.n[n] = std::min<uint64_t>(t->bytes, left) & ~15ull;
                left -= r.n[n];
                n += r.n[n] > 0;
            };
            if (k + 1 < g_.n_layers) {
                if (m_.card_of(k + 1) == m_.card_of(k)) {
                    add(T(k + 1, "attn_gate.weight"));
                    add(T(k + 1, "attn_q_b.weight"));
                    add(T(k + 1, "attn_output.weight"));
                }
            } else if (m_.card_of(k) == m_.head_card()) {
                add(m_.tensor("output.weight"));
            }
        }
    }
    if (ra_[(size_t) l].n[0] == 0) return;
    cudaEventRecord(ra_ev_, st);
    cudaStreamWaitEvent(ra_st_, ra_ev_, 0);
    l2_read_ahead(ra_[(size_t) l], ra_mark_, word, ra_st_);
}

// Only the read order is speculative. The tier and the weighted sum see the regular router's picks.
bool Session::warm_experts(int tl, int rows, std::string& err) {
    if (cudaEventSynchronize(hint_event(tl)) != cudaSuccess) {
        err = "the expert read-ahead failed";
        return false;
    }
    constexpr size_t count = 2;
    warm_ids_.clear();
    auto* pool = tier_->pool();
    pool->warm_clear();
    for (int j = 0; j < g_.n_used && warm_ids_.size() < count; ++j) {
        for (int r = 0; r < rows && warm_ids_.size() < count; ++r) {
            const int e = h_ids_[hint_offset(tl) + r * g_.n_used + j];
            if (e < 0 || e >= g_.n_expert || std::find(warm_ids_.begin(), warm_ids_.end(), e) != warm_ids_.end()) continue;
            if (const auto* p = tier_->locate(tl, e).pinned) {
                pool->warm_expert(tier_->fmt(tl), p);
                warm_ids_.push_back(e);
            }
        }
    }
    if (!warm_ids_.empty()) pool->warm_start();
    return true;
}

// The routed experts of rows g0..g0+G of a layer, as DeepSeek's decode places them: the tier is asked once per distinct
// expert of the group; the second card's share is raised first, then the CPU pool starts on the RAM experts, the card
// runs its slot hits and then the bus fetches, and the weighted sum is queued behind a word the host writes once the
// CPU's and the second card's rows landed. The host does not wait here: join_moe, called once the next layer's work is
// queued, finishes the CPU share and writes the word.
// A session's own window (up to 8 rows) plans its group as DeepSeek's decode does; a batch window's group of more rows
// asks the tier once for all of them, so each expert's weights are read once for every row that routed to it.
bool Session::moe_group(int l, int tl, const kernels::NativeExpertLayout& lay, int g0, int G, std::string& err) {
    if (G > kMaxWindow) return moe_rows<WidePut>(l, tl, lay, g0, G, err);
    return moe_rows<WindowPut>(l, tl, lay, g0, G, err);
}

