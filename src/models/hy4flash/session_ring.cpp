// src/models/hy4flash/session_ring.cpp - Session expert ring and file reads, the CPU share and plan, share layers and the away staging, and the zero-copy checks.
#include "models/hy4flash/session_internal.hpp"

namespace basalt::models::hy4flash {

// The bytes the prompt products read past the last expert of a buffer of blobs: the last row of a matrix whose rows are not a
// multiple of 256 values is read on to the next multiple (zeros there, as a stray scale could be a NaN)
bool Session::layer_zero_copy(const ExpertLayer& el) const {
    namespace mmq = basalt::prefill::mmq;
    return mmq::built() && mmq::supported(el.gu_type) && mmq::supported(el.d_type) &&
           mmq::read_past_bytes(el.gu_type, g_.n_latent) == 0 && mmq::read_past_bytes(el.d_type, g_.n_ff_exp) == 0;
}

bool Session::all_layers_zero_copy() const {
    if (tier_n_c_ <= 0) return false;
    for (int l = tier_lo_c_; l < tier_lo_c_ + tier_n_c_; ++l)
        if (!layer_zero_copy(m_.pack().experts[(size_t) l])) return false;
    return true;
}

bool Session::all_card_layers_exl3() const {
    if (tier_n_c_ <= 0) return false;
    for (int l = tier_lo_c_; l < tier_lo_c_ + tier_n_c_; ++l)
        if (!layer_is_exl3(m_.pack().experts[(size_t) l])) return false;
    return true;
}

size_t Session::expert_past() const {
    namespace mmq = basalt::prefill::mmq;
    size_t past = 16;
    for (const ExpertLayer& el : m_.pack().experts) {
        if (mmq::supported(el.gu_type)) past = std::max(past, mmq::read_past_bytes(el.gu_type, g_.n_latent));
        if (mmq::supported(el.d_type)) past = std::max(past, mmq::read_past_bytes(el.d_type, g_.n_ff_exp));
    }
    return past;
}

int Session::ring_target_cap(int R) const {
    if (!tier_ || !tier_->share_for(0)) return g_.n_expert;
    const std::vector<uint8_t> away = away_of(0, std::vector<int64_t>((size_t) g_.n_expert, std::max<int64_t>(1, (int64_t) R * g_.n_used / g_.n_expert)), R);
    int local = 0;
    for (uint8_t a : away) local += !a;
    return std::clamp(local + kStageExperts, kRingMinExperts, g_.n_expert);
}

bool Session::ring_open(int want_cap, bool allow_shrink) {
    const size_t past = expert_past();
    int cap = std::clamp(want_cap > 0 ? want_cap : g_.n_expert, kRingMinExperts, g_.n_expert);
    // a paging driver grants a ring the card cannot hold, so its room is read first (vram_fits)
    if (!vram_fits(expert_ring_bytes(cap)) || cudaMalloc((void**) &ring_, expert_ring_bytes(cap)) != cudaSuccess) {
        cudaGetLastError();
        ring_ = nullptr;
        if (!allow_shrink) return false;
        size_t free_b = 0, total_b = 0;
        if (basalt::core::gpu_mem_info(&free_b, &total_b) != cudaSuccess) return false;
        const uint64_t floor = (tier_ ? tier_->free_floor() : 0) + (64ull << 20);
        if (free_b <= floor + past || stride_ == 0) return false;
        int fit = (int) ((free_b - floor - past) / (2 * stride_));
        fit = std::min(fit, cap) / kStageExperts * kStageExperts;
        while (fit >= kRingMinExperts) {
            if (vram_fits(expert_ring_bytes(fit)) && cudaMalloc((void**) &ring_, expert_ring_bytes(fit)) == cudaSuccess) {
                cap = fit;
                break;
            }
            cudaGetLastError();
            ring_ = nullptr;
            fit -= kStageExperts;
        }
        if (!ring_) return false;
    }
    if (cudaMemset((uint8_t*) ring_ + 2 * (size_t) cap * stride_, 0, past) != cudaSuccess) {
        cudaGetLastError();
        cudaFree(ring_);
        ring_ = nullptr;
        return false;
    }
    ring_cap_ = cap;
    for (int i = 0; i < 2; ++i) {
        if (cudaEventCreateWithFlags(&ring_copied_[i], cudaEventDisableTiming) != cudaSuccess ||
            cudaEventCreateWithFlags(&ring_done_[i], cudaEventDisableTiming) != cudaSuccess ||
            cudaEventRecord(ring_done_[i], stream_) != cudaSuccess) {
            cudaGetLastError();
            ring_close();
            return false;
        }
    }
    ring_layer_[0] = ring_layer_[1] = -1;
    ring_done_flag_[0] = ring_done_flag_[1] = true;
    ring_ok_[0] = ring_ok_[1] = false;
    away_.assign((size_t) (g_.n_layers - g_.n_dense), {});
    if (ring_cap_ < g_.n_expert)
        basalt::log::info("basalt hy4flash", "expert ring: %d of %d experts per layer (%.2f GiB)",
                          ring_cap_, g_.n_expert, (double) expert_ring_bytes(ring_cap_) / 1073741824.0);
    return true;
}

void Session::ring_worker(int dev) {
    int cur_dev = dev;
    cudaSetDevice(cur_dev);
    for (;;) {
        int tl = -1, job_dev = cur_dev;
        {
            std::unique_lock<std::mutex> lk(ring_m_);
            ring_cv_.wait(lk, [this] { return !ring_q_.empty() || ring_stop_; });
            if (ring_q_.empty() && ring_stop_) return;
            tl = ring_q_.front().first;
            job_dev = ring_q_.front().second;
            ring_q_.pop_front();
            ring_busy_ = true;
        }
        if (job_dev != cur_dev) {
            cudaSetDevice(job_dev);
            cur_dev = job_dev;
        }
        const int slot = tl & 1;
        const double t0 = now_ms();
        const bool ok = ring_copy(tl);
        t_ring_ms_ += now_ms() - t0;
        {
            std::lock_guard<std::mutex> lk(ring_m_);
            ring_ok_[slot] = ok;
            ring_done_flag_[slot] = true;
            ring_busy_ = false;
        }
        ring_cv_.notify_all();
    }
}

void Session::ring_wait_idle() {
    if (!ring_thr_.joinable()) return;
    std::unique_lock<std::mutex> lk(ring_m_);
    ring_cv_.wait(lk, [this] { return ring_q_.empty() && !ring_busy_; });
}

void Session::ring_join() {
    if (!ring_thr_.joinable()) return;
    {
        std::lock_guard<std::mutex> lk(ring_m_);
        ring_stop_ = true;
    }
    ring_cv_.notify_all();
    ring_thr_.join();
    ring_q_.clear();
    ring_stop_ = false;
    ring_busy_ = false;
    ring_done_flag_[0] = ring_done_flag_[1] = true;
}

void Session::ring_close() {
    ring_join();
    if (!ring_) return;
    if (copy_) cudaStreamSynchronize(copy_);
    if (stream_) cudaStreamSynchronize(stream_);
    cudaFree(ring_);
    ring_ = nullptr;
    ring_cap_ = 0;
    ring_pos_[0].clear();
    ring_pos_[1].clear();
    for (int i = 0; i < 2; ++i) {
        if (ring_copied_[i]) cudaEventDestroy(ring_copied_[i]);
        if (ring_done_[i]) cudaEventDestroy(ring_done_[i]);
        ring_copied_[i] = ring_done_[i] = nullptr;
        ring_layer_[i] = -1;
    }
}

// The main card's experts of tier layer `tl` packed into its slot, on the copy stream once the layer that used the slot is done.
bool Session::ring_copy(int tl) {
    // an EXL3/STQ layer's experts run staged or fused on their own path (moe_prompt_stq): the ring never copies them
    if (layer_is_exl3(m_.pack().experts[(size_t) (tl + tier_lo_c_)])) return true;
    const int slot = tl & 1;
    const ExpertLayer& el = m_.pack().experts[(size_t) (tl + tier_lo_c_)];
    uint8_t* base = ring_ + (size_t) slot * (size_t) ring_cap_ * stride_;
    std::vector<int32_t>& pos = ring_pos_[slot];
    pos.assign((size_t) g_.n_expert, -1);
    cudaStreamWaitEvent(copy_, ring_done_[slot], 0);
    // runs of experts in RAM at an even spacing go in one strided copy
    const std::vector<uint8_t>* away = (size_t) tl < away_.size() && !away_[(size_t) tl].empty() ? &away_[(size_t) tl] : nullptr;
    auto gone = [&](int x) { return away && (*away)[(size_t) x]; };   // the second card computes it
    std::vector<std::pair<int, uint8_t*>> file;   // only the pack holds them
    const bool zc = prompt_pinned_ && layer_zero_copy(el);   // only the pinned staging reads the VRAM pointers
    int e = 0, p = 0;
    while (e < g_.n_expert && p < ring_cap_) {
        if (gone(e)) {
            ++e;
            continue;
        }
        const core::ExpertTier::Source src = tier_->locate(tl, e);
        if (zc && src.dev) {   // VRAM-resident expert is read zero-copy via w_ptrs: never D2D-copy into the ring
            ++e;
            continue;
        }
        uint8_t* dst = base + stride_ * (size_t) p;
        if (src.pinned) {
            int n = 1;
            ptrdiff_t gap = 0;
            while (e + n < g_.n_expert && p + n < ring_cap_) {
                if (gone(e + n)) break;
                const core::ExpertTier::Source nx = tier_->locate(tl, e + n);
                if (!nx.pinned) break;
                const ptrdiff_t d = (const uint8_t*) nx.pinned - (const uint8_t*) src.pinned - (ptrdiff_t) (n - 1) * gap;
                if (n == 1) gap = (const uint8_t*) nx.pinned - (const uint8_t*) src.pinned;
                else if (d != gap) break;
                if (gap < (ptrdiff_t) el.blob_bytes) break;
                ++n;
            }
            if (n > 1) {
                cudaMemcpy2DAsync(dst, stride_, src.pinned, (size_t) gap, el.blob_bytes, (size_t) n, cudaMemcpyHostToDevice, copy_);
            } else {
                cudaMemcpyAsync(dst, src.pinned, el.blob_bytes, cudaMemcpyHostToDevice, copy_);
            }
            for (int j = 0; j < n; ++j) pos[(size_t) (e + j)] = p + j;
            e += n;
            p += n;
            continue;
        }
        if (src.dev) cudaMemcpyAsync(dst, src.dev, el.blob_bytes, cudaMemcpyDeviceToDevice, copy_);
        else if (src.peer) cudaMemcpyPeerAsync(dst, m_.device(), src.peer, tier_->peer_for(tl)->device(), el.blob_bytes, copy_);
        else file.emplace_back(e, dst);
        pos[(size_t) e] = p;
        ++e;
        ++p;
    }
    if (!file.empty()) {
        std::string err;
        if (!copy_from_file(tl, file, copy_, err)) {
            basalt::log::error("basalt hy4flash", "%s", err.c_str());
            return false;
        }
    }
    cudaEventRecord(ring_copied_[slot], copy_);
    return true;
}

bool Session::file_open(std::string& err) {
    if (file_host_[0] && file_host_[1]) return true;
    for (int i = 0; i < 2; ++i) {
        if (file_host_[i]) continue;
        if (cudaMallocHost((void**) &file_host_[i], (size_t) kStageExperts * stride_) != cudaSuccess) {
            cudaGetLastError();
            file_close();
            err = "cannot allocate the pinned buffers for experts read from the pack";
            return false;
        }
    }
    // The pack is also opened through the file cache on m_.fd() and in the expert tier.
    // --expert-mirror: the session's file experts stream through both disks' queues, piece by piece
    if (!file_reads_.is_open() && !file_reads_.open(m_.path(), m_.fd(), err, platform::FileCache::BypassOnLinux,
                                                    m_.flags().expert_mirror, m_.pack().experts_range.offset,
                                                    m_.pack().experts_range.offset + m_.pack().experts_range.bytes)) {
        file_close();
        return false;
    }
    return true;
}

void Session::file_close() {
    for (int c = 0; c < 2; ++c) {
        if (!file_copied_[c][0] && !file_copied_[c][1]) continue;
        const core::OnDevice on_c(split_ ? m_.card_device(c) : m_.device());
        for (int i = 0; i < 2; ++i) {
            if (!file_copied_[c][i]) continue;
            cudaEventSynchronize(file_copied_[c][i]);
            cudaEventDestroy(file_copied_[c][i]);
            file_copied_[c][i] = nullptr;
        }
    }
    for (int i = 0; i < 2; ++i) {
        if (file_host_[i]) cudaFreeHost(file_host_[i]);
        file_host_[i] = nullptr;
    }
}

// The card whose device is current on this thread (the ring's thread and the main one may be on different cards).
int Session::file_card() const {
    int dev = m_.device();
    cudaGetDevice(&dev);
    return split_ && dev == m_.card_device(1) ? 1 : 0;
}

// The buffer the next batch is read into, once its prior copies have landed, with `card`'s event for the new ones made; -1
// with `err`. The caller holds file_mu_ from here until the batch's copies are fenced (file_fence).
int Session::file_buffer(int card, std::string& err) {
    const int h = file_next_;
    file_next_ ^= 1;
    for (int c = 0; c < 2; ++c) {   // the buffer's prior copies have landed on either card
        if (!file_copied_[c][h]) continue;
        const cudaError_t se = cudaEventSynchronize(file_copied_[c][h]);
        if (se != cudaSuccess) {
            cudaGetLastError();
            err = std::string("waiting for pack-read copy event failed: ") + cudaGetErrorString(se);
            return -1;
        }
    }
    if (!file_copied_[card][h] &&
        cudaEventCreateWithFlags(&file_copied_[card][h], cudaEventDisableTiming) != cudaSuccess) {
        cudaGetLastError();
        err = "cannot create the event for experts read from the pack";
        return -1;
    }
    return h;
}

// Buffer `h` is free again once the copies queued on `s` so far have landed.
bool Session::file_fence(int card, int h, cudaStream_t s, std::string& err) {
    const cudaError_t re = cudaEventRecord(file_copied_[card][h], s);
    if (re == cudaSuccess) return true;
    cudaGetLastError();
    err = std::string("recording pack-read copy event failed: ") + cudaGetErrorString(re);
    return false;
}

// `to` holds (expert, device destination) pairs of tier layer tl.
bool Session::copy_from_file(int tl, const std::vector<std::pair<int, uint8_t*>>& to, cudaStream_t s, std::string& err) {
    std::lock_guard<std::mutex> g(file_mu_);
    if (!file_open(err)) return false;
    const double t0 = now_ms();
    const int card = file_card();
    const int l = tl + tier_lo_c_;
    const ExpertLayer& el = m_.pack().experts[(size_t) l];
    const uint64_t base = m_.pack().experts_range.offset + el.offset;
    std::vector<core::FileReads::Blob> blobs;
    for (size_t b0 = 0; b0 < to.size(); b0 += kStageExperts) {
        const size_t n = std::min<size_t>(kStageExperts, to.size() - b0);
        const int h = file_buffer(card, err);
        if (h < 0) return false;
        blobs.clear();
        for (size_t i = 0; i < n; ++i)
            blobs.push_back({base + (uint64_t) to[b0 + i].first * el.blob_bytes, el.blob_bytes, file_host_[h] + stride_ * i});
        file_reads_.start(blobs);
        if (!file_reads_.wait(err)) {
            err = "reading experts of layer " + std::to_string(l) + " from the pack failed: " + err;
            return false;
        }
        for (size_t i = 0; i < n; ++i) {
            const cudaError_t ce = cudaMemcpyAsync(to[b0 + i].second, file_host_[h] + stride_ * i, el.blob_bytes, cudaMemcpyHostToDevice, s);
            if (ce != cudaSuccess) {
                cudaGetLastError();
                err = std::string("copying pack experts of layer ") + std::to_string(l) + " failed: " + cudaGetErrorString(ce);
                return false;
            }
        }
        if (!file_fence(card, h, s, err)) return false;
    }
    n_stage_file_ += (int64_t) to.size();
    t_file_ms_ = t_file_ms_ + (now_ms() - t0);
    return true;
}

// The copy is issued from one worker thread in layer order: hundreds of copy calls can hold the caller until the bus has taken most of them.
void Session::ring_start(int tl, int R) {
    const int slot = tl & 1;
    const int dev = m_.card_device(card_);   // bound to the card whose tier this ring copies onto
    if (!ring_thr_.joinable()) {
        ring_stop_ = false;
        ring_thr_ = std::thread([this, dev] { ring_worker(dev); });
    }
    {
        std::unique_lock<std::mutex> lk(ring_m_);
        ring_cv_.wait(lk, [this, slot] { return ring_done_flag_[slot]; });
    }
    ring_layer_[slot] = tl;
    prepare_away(tl, R);
    {
        std::lock_guard<std::mutex> lk(ring_m_);
        ring_ok_[slot] = false;
        ring_done_flag_[slot] = false;
        ring_q_.emplace_back(tl, dev);
    }
    ring_cv_.notify_all();
}

// Layer `tl`'s experts are in their slot (waits for the worker thread that issued the copy); false when they could not be.
bool Session::ring_ready(int tl, int R) {
    // an EXL3/STQ layer's experts run staged or fused on their own path: the ring's slot layout (one stride per expert)
    // does not fit their per-expert sizes
    if (!ring_ || !tier_ || R < kRingRows || tl >= tier_n_c_ ||
        layer_is_exl3(m_.pack().experts[(size_t) (tl + tier_lo_c_)]))
        return false;
    const int slot = tl & 1;
    if (ring_layer_[slot] != tl) ring_start(tl, R);
    std::unique_lock<std::mutex> lk(ring_m_);
    ring_cv_.wait(lk, [this, slot] { return ring_done_flag_[slot]; });
    return ring_ok_[slot];
}

// At the start of layer `l`: the next layer with routed experts starts its copy.
void Session::ring_ahead(int l, int R) {
    if (!ring_ || !tier_ || R < kRingRows) return;
    const int target = l < tier_lo_c_ ? 0 : l - tier_lo_c_ + 1;
    if (target >= tier_n_c_) return;
    if (layer_is_exl3(m_.pack().experts[(size_t) (target + tier_lo_c_)])) return;   // STQ layers do not ring (ring_ready)
    if (ring_layer_[target & 1] != target) ring_start(target, R);
}

prefill::CpuBusRates Session::cpu_rates() {
    if (link_bytes_ < 0) link_bytes_ = core::device_rates(m_.device()).link_bytes;
    prefill::CpuBusRates r;
    r.cpu_bytes_per_ms = kCpuWorkerBytesPerMs * tier_->pool()->workers();
    r.cpu_ms_per_row = kCpuMsPerRow;
    r.card_bytes_per_ms = link_bytes_ / 1000.0 * kCardLinkShare;
    return r;
}

// Takes out of `used` the RAM experts of tier layer tl the CPU computes, fewest rows first, while the bus would still carry as many
// experts as the CPU has rows, and starts them.
bool Session::plan_cpu(int tl, int R, const std::vector<int32_t>& by_off, const std::vector<int32_t>& by_pairs, std::vector<int>& used, CpuShare& s, std::string& err) {
    const int K = g_.n_used, L = g_.n_latent;
    if (!tier_ || !tier_->pool() || R > kRingRows) return true;
    if (layer_is_exl3(m_.pack().experts[(size_t) (tl + tier_lo_c_)])) return true;   // an STQ layer's rows run on the card (moe_prompt_stq)
    int bus = 0;
    for (int e : used) {
        const core::ExpertTier::Source src = tier_->locate(tl, e);
        bus += src.pinned && !src.dev;
    }
    if (bus == 0) return true;
    if (!cpu_rows_) {
        constexpr unsigned kMapped = cudaHostAllocPortable | cudaHostAllocMapped;
        float *rows = nullptr, *d_rows = nullptr, *x = nullptr;
        uint8_t* act = nullptr;
        if (cudaHostAlloc((void**) &rows, (size_t) kCpuMaxRows * L * 4, kMapped) != cudaSuccess ||
            cudaHostGetDevicePointer((void**) &d_rows, rows, 0) != cudaSuccess ||
            cudaMallocHost((void**) &x, (size_t) kRingRows * L * 4) != cudaSuccess ||
            !(act = (uint8_t*) platform::alloc_aligned((size_t) kRingRows * kernels::cpu::kNativeActBytes, 64))) {
            cudaGetLastError();
            if (rows) cudaFreeHost(rows);
            if (x) cudaFreeHost(x);
            if (act) platform::free_aligned(act);
            err = "cannot allocate the CPU share's rows";
            return false;
        }
        cpu_rows_ = rows;
        d_cpu_rows_ = d_rows;
        cpu_x_ = x;
        cpu_act_ = act;
        pinned_.push_back(cpu_rows_);
        pinned_.push_back(cpu_x_);
    }
    // the candidates, fewest rows first, and how many of them the priced times give the CPU
    std::vector<int> cand, cand_rows;
    int crow = 0;
    for (int c = 1; c <= kCpuRows; ++c)
        for (int e : used) {
            const core::ExpertTier::Source src = tier_->locate(tl, e);
            const int cnt = by_off[(size_t) e + 1] - by_off[(size_t) e];
            if (!src.pinned || src.dev || cnt != c || crow + c > kCpuMaxRows) continue;
            cand.push_back(e);
            cand_rows.push_back(c);
            crow += c;
        }
    // one card: the priced split; with a second card reading its share from the same memory, DeepSeek's rule (the CPU's rows stay
    // below the experts the bus still carries), which the priced split did not beat there
    int take = 0;
    if (tier_->peer_share()) {
        int r = 0;
        while (take < (int) cand.size() && r + cand_rows[(size_t) take] <= bus - take - 1) r += cand_rows[(size_t) take++];
    } else {
        take = prefill::cpu_take(cpu_rates(), (double) m_.pack().experts[(size_t) (tl + tier_lo_c_)].blob_bytes, bus, cand_rows);
    }
    std::vector<uint8_t> takes((size_t) g_.n_expert, 0);
    std::vector<int32_t> tok_row((size_t) R, -1);
    int rows = 0;
    for (int ci = 0; ci < take; ++ci) {
        const int e = cand[(size_t) ci], c = cand_rows[(size_t) ci];
        const core::ExpertTier::Source src = tier_->locate(tl, e);
        kernels::cpu::ExpertJobMulti j;
        j.blob = src.pinned;
        j.nt = c;
        const int32_t off0 = by_off[(size_t) e];
        for (int i = 0; i < c; ++i) {
            const int32_t p = by_pairs[(size_t) (off0 + i)], t = p / K;
            if (tok_row[(size_t) t] < 0) {
                tok_row[(size_t) t] = (int32_t) s.act_tokens.size();
                s.act_tokens.push_back(t);
            }
            j.nact[i] = cpu_act_ + (size_t) tok_row[(size_t) t] * kernels::cpu::kNativeActBytes;
            j.out[i] = cpu_rows_ + (size_t) rows * L;
            s.pair.push_back(p);
            ++rows;
        }
        s.jobs.push_back(j);
        takes[(size_t) e] = 1;
    }
    if (s.jobs.empty()) return true;
    used.erase(std::remove_if(used.begin(), used.end(), [&](int e) { return takes[(size_t) e] != 0; }), used.end());
    cudaStreamSynchronize(stream_);
    if (basalt::core::device_copy(cpu_x_, xlat_, (size_t) R * L * 4, cudaMemcpyDeviceToHost) != cudaSuccess) {
        err = "reading the chunk's latent rows for the CPU failed";
        return false;
    }
    n_cpu_exp_ += (int64_t) s.jobs.size();
    s.th = std::thread([this, tl, &s, L, tc = now_ms()] {
        const kernels::cpu::NativeFmt& f = tier_->fmt(tl);
        for (size_t i = 0; i < s.act_tokens.size(); ++i)
            kernels::cpu::native_quant_act(f, cpu_x_ + (size_t) s.act_tokens[i] * L, cpu_act_ + i * kernels::cpu::kNativeActBytes);
        tier_->pool()->run_split_multi_native(f, s.jobs.data(), (int) s.jobs.size());
        s.ms = now_ms() - tc;
        t_cpu_run_ms_ += s.ms;
    });
    return true;
}

// The second card's share of tier layer `tl` (prefill::PeerShare): its formats and the clamped SwiGLU with an NVFP4 blob's scales.
prefill::PeerShare::Layer Session::share_layer(int tl) const {
    const int l = tl + tier_lo_c_;
    const ExpertLayer& el = m_.pack().experts[(size_t) l];
    const kernels::NativeExpertLayout lay = kernels::native_expert_layout(el.gu_type, el.d_type, g_.n_latent, g_.n_ff_exp);
    prefill::PeerShare::Layer sl;
    sl.gu_type = el.gu_type;
    sl.d_type = el.d_type;
    sl.blob_bytes = el.blob_bytes;
    sl.stride = sl.gu_stride = sl.d_stride = stride_;
    sl.down_off = lay.down_off;
    const int F = g_.n_ff_exp;
    const float limit = g_.clamp_exp[(size_t) l];
    const bool fp4 = el.gu_type == kTypeNvfp4;
    const size_t stride = stride_, tail = (size_t) el.blob_bytes - 16;
    sl.act = [=](const float* gu, float* h, const prefill::PeerShare::Launch& x, void* stream) {
        const ExpertTails t{x.stage + stride * (size_t) x.q0, stride, tail, x.bounds, x.n};
        swiglu_split_clamped(gu, h, x.rows, F, limit, stream, fp4 ? &t : nullptr);
    };
    return sl;
}

std::vector<uint8_t> Session::away_of(int tl, const std::vector<int64_t>& rows, int tokens) const {
    const int NE = g_.n_expert;
    std::vector<uint8_t> away((size_t) NE, 0);
    const ExpertLayer& el = m_.pack().experts[(size_t) (tl + tier_lo_c_)];
    std::vector<int> ram;
    std::vector<int64_t> ram_rows;
    int64_t main_rows = 0, peer_rows = 0;
    double main_bytes = 0;
    for (int e = NE - 1; e >= 0; --e) {
        if (rows[(size_t) e] == 0) continue;
        const core::ExpertTier::Source src = tier_->locate(tl, e);
        if (src.peer) {
            away[(size_t) e] = 1;
            peer_rows += rows[(size_t) e];
        } else if (src.pinned) {
            ram.push_back(e);
            ram_rows.push_back(rows[(size_t) e]);
        } else {
            main_rows += rows[(size_t) e];
            if (!src.dev) main_bytes += (double) el.blob_bytes;
        }
    }
    const int take = tier_->peer_take(tl, ram_rows, main_rows, main_bytes, peer_rows, tokens, kPreRouteCycles);
    for (int i = 0; i < take; ++i) away[(size_t) ram[(size_t) i]] = 1;
    return away;
}

// A short chunk: from its routing.
std::vector<uint8_t> Session::plan_away(int tl, const std::vector<int32_t>& by_off) const {
    std::vector<int64_t> rows((size_t) g_.n_expert);
    for (int e = 0; e < g_.n_expert; ++e) rows[(size_t) e] = (int64_t) (by_off[(size_t) e + 1] - by_off[(size_t) e]);
    return away_of(tl, rows);
}

// A ringed chunk of R rows routes to every expert: the plan takes an even share of the rows each, before the routing, so the ring
// copy leaves the second card's experts out.
void Session::prepare_away(int tl, int R) {
    if (away_.size() != (size_t) tier_n_c_) away_.assign((size_t) tier_n_c_, {});
    away_[(size_t) tl].clear();
    if (layer_is_exl3(m_.pack().experts[(size_t) (tl + tier_lo_c_)])) return;   // an STQ layer does not ring (ring_ready)
    prefill::PeerShare* share = tier_ ? tier_->share_for(tl) : nullptr;
    if (!share) return;
    away_[(size_t) tl] = away_of(tl, std::vector<int64_t>((size_t) g_.n_expert, std::max<int64_t>(1, (int64_t) R * g_.n_used / g_.n_expert)), R);
}

// The second card starts staging tier layer tl's planned experts (after the layer before it has run its share).
void Session::stage_away(int tl) {
    prefill::PeerShare* share = tier_ ? tier_->share_for(tl) : nullptr;
    if (!share || (size_t) tl >= away_.size() || away_[(size_t) tl].empty()) return;
    std::vector<prefill::PeerShare::Expert> ex;
    for (int e = 0; e < g_.n_expert; ++e) {
        if (!away_[(size_t) tl][(size_t) e]) continue;
        const core::ExpertTier::Source src = tier_->locate(tl, e);
        prefill::PeerShare::Expert x1;
        x1.blob = src.peer ? src.peer : src.pinned;
        x1.on_peer = src.peer != nullptr;
        ex.push_back(x1);
    }
    if (!ex.empty()) share->prepare(share_layer(tl), ex);
}

}  // namespace basalt::models::hy4flash
