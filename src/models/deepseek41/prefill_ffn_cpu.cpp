// src/models/deepseek41/prefill_ffn_cpu.cpp - PrefillFfnImpl hardware-priced CPU prefill calibration and async
// dispatch for pinned RAM experts.
#include "models/deepseek41/prefill_ffn_internal.hpp"

namespace basalt::models::deepseek41 {

// Combines per-device driver PCIe/SM rates with per-format CPU pool throughput calibrated once per model instance
// (per format and active worker count) on PromptHost across non-zero activations and distinct pinned RAM experts to
// avoid quantizer short-circuits and L3 residency bias.
bool PrefillFfnImpl::ensure_cpu_rates(int il, prefillp::CpuPrefillRates& out) {
    PromptHost& host = m_.prompt_host();
    if (!tier_ || !tier_->pool()) return false;
    const int cur_workers = tier_->pool()->active_workers();
    if (cur_workers < 2) return false;
    if (m_.tiers().reproducible || core::any_integrated_device()) return false;

    double gpu_link0 = 0.0;
    double gpu_rows0 = 0.0;
    bool found_gpu = false;
    for (const PromptHost::GpuDeviceRates& g : host.gpu_rates) {
        if (g.device == device_) {
            gpu_link0 = g.link0;
            gpu_rows0 = g.rows0;
            found_gpu = true;
            break;
        }
    }
    if (!found_gpu) {
        const core::DeviceRates dr = core::device_rates(device_);
        double sm_hz = dr.sm_hz;
        if (sm_hz <= 0.0) {
            int sms = 0;
            if (cudaDeviceGetAttribute(&sms, cudaDevAttrMultiProcessorCount, device_) == cudaSuccess && sms > 0)
                sm_hz = (double) sms * 2.0e9;
            else
                cudaGetLastError();
        }
        // Effective pinned H2D/D2H bandwidth (~90% of wire PCIe rate after TLP overhead, matching qwen4exp).
        gpu_link0 = 0.90 * dr.link_bytes;
        gpu_rows0 = sm_hz * prefill::kMmqMacsPerSmCycle / (3.0 * (double) g_.n_embd * (double) g_.n_ff_exp);
        host.gpu_rates.push_back({device_, gpu_link0, gpu_rows0});
    }
    if (gpu_link0 <= 0.0 || gpu_rows0 <= 0.0) return false;

    const ExpertLayer& el = m_.pack().experts[(size_t) il];
    const uint32_t fmt_key = ((uint32_t) el.gu_type << 16) | ((uint32_t) el.d_type & 0xffffu);
    auto fill_out = [&](const PromptHost::CpuFormatRates& cf) -> bool {
        if (!cf.valid) return false;
        out.link0 = gpu_link0;
        out.rows0 = gpu_rows0;
        out.batch_base_s = cf.batch_base_s;
        out.batch_row_s = cf.batch_row_s;
        out.quant_tok_s = cf.quant_tok_s;
        out.max_t = kernels::cpu::MAXT;
        return true;
    };
    for (const PromptHost::CpuFormatRates& e : host.cpu_rates) {
        if (e.fmt_key == fmt_key && e.active_workers == cur_workers) return fill_out(e);
    }

    std::string ignored;
    if (!share_buffers(ignored) || !hx_ || !hrows_ || !act_ || host.share_rows <= 0 ||
        host.hrows_cap < prefillp::kShareRows)
        return false;

    const int tl0 = il - tier_lo_;
    const kernels::cpu::NativeFmt& fmt = tier_->fmt(tl0);
    constexpr int kProbeMax = 64;
    constexpr int kMinBlobs = 8;
    std::vector<const uint8_t*> blobs;
    blobs.reserve(kProbeMax);
    const int n_scan = run_layers_ > 0 ? run_layers_ : 1;
    for (int step = 0; step < n_scan && (int) blobs.size() < kProbeMax; ++step) {
        const int l = run_layers_ > 0 ? (tl0 + step) % run_layers_ : tl0;
        const ExpertLayer& lel = m_.pack().experts[(size_t) (tier_lo_ + l)];
        if (lel.gu_type != el.gu_type || lel.d_type != el.d_type) continue;
        for (int e = 0; e < g_.n_expert && (int) blobs.size() < kProbeMax; ++e) {
            // pinned_blob() sees every RAM-backed expert regardless of transient VRAM residency.
            if (const uint8_t* p = tier_->pinned_blob(l, e)) blobs.push_back(p);
        }
    }
    const int n_probe = std::min<int>((int) blobs.size(), host.hrows_cap / kernels::cpu::MAXT);
    if (n_probe < kMinBlobs) {
        PromptHost::CpuFormatRates cf;
        cf.fmt_key = fmt_key;
        cf.active_workers = cur_workers;
        cf.valid = false;
        host.cpu_rates.push_back(cf);
        return false;
    }

    if (cpu_hrows_pending_) {
        cudaEventSynchronize(cpu_hrows_done_ev_);
        cpu_hrows_pending_ = false;
    }
    const int n_q = std::min<int>(256, host.share_rows);
    // Deterministic non-zero activations so every 256-element block has amax > 0 and exercises real SIMD quantization
    // and SwiGLU paths (zero inputs short-circuit Q8_K quantizers).
    const size_t n_vals = (size_t) n_q * (size_t) g_.n_embd;
    for (size_t i = 0; i < n_vals; ++i) hx_[i] = (float) ((int) (i % 257) - 128) * 0.01f + 0.005f;
    auto run_quant = [&] {
        static constexpr int kTokChunk = 16;
        const int n_chunks = (n_q + kTokChunk - 1) / kTokChunk;
        struct QCtx {
            const kernels::cpu::NativeFmt* f;
            const float* hx;
            uint8_t* act;
            int n_embd;
            int n_q;
        } qctx{&fmt, hx_, act_, g_.n_embd, n_q};
        tier_->pool()->parallel_for(
            n_chunks,
            [](void* p, int c) {
                const auto* q = (const QCtx*) p;
                const int i0 = c * kTokChunk;
                const int i1 = std::min(q->n_q, i0 + kTokChunk);
                for (int i = i0; i < i1; ++i) {
                    kernels::cpu::native_quant_act(*q->f, q->hx + (size_t) i * (size_t) q->n_embd,
                                                   q->act + (size_t) i * kernels::cpu::kNativeActBytes);
                }
            },
            &qctx);
    };
    run_quant();
    double q_s[3] = {};
    for (int r = 0; r < 3; ++r) {
        const auto t0 = std::chrono::steady_clock::now();
        run_quant();
        q_s[r] = std::chrono::duration<double>(std::chrono::steady_clock::now() - t0).count();
    }
    std::sort(q_s, q_s + 3);

    auto measure_nt = [&](int nt) -> double {
        std::vector<kernels::cpu::ExpertJobMulti> jobs((size_t) n_probe);
        const size_t n = (size_t) g_.n_embd;
        for (int i = 0; i < n_probe; ++i) {
            kernels::cpu::ExpertJobMulti& j = jobs[(size_t) i];
            j.blob = blobs[(size_t) i];
            j.nt = nt;
            for (int r = 0; r < nt; ++r) {
                j.nact[r] = act_ + (size_t) (r % n_q) * kernels::cpu::kNativeActBytes;
                j.out[r] = hrows_ + (size_t) (i * nt + r) * n;
            }
        }
        tier_->pool()->run_split_multi_native(fmt, jobs.data(), n_probe);
        double s[3] = {};
        for (int r = 0; r < 3; ++r) {
            const auto t0 = std::chrono::steady_clock::now();
            tier_->pool()->run_split_multi_native(fmt, jobs.data(), n_probe);
            s[r] = std::chrono::duration<double>(std::chrono::steady_clock::now() - t0).count();
        }
        std::sort(s, s + 3);
        return s[1] / (double) n_probe;
    };
    const double t1 = measure_nt(1);
    const double t8 = measure_nt(kernels::cpu::MAXT);
    const double row_s = std::max(0.0, (t8 - t1) / (double) (kernels::cpu::MAXT - 1));
    const double base_s = std::max(0.0, t1 - row_s);

    PromptHost::CpuFormatRates cf;
    cf.fmt_key = fmt_key;
    cf.active_workers = cur_workers;
    cf.valid = (base_s > 0.0 || row_s > 0.0);
    cf.batch_base_s = base_s;
    cf.batch_row_s = row_s;
    cf.quant_tok_s = q_s[1] / (double) n_q;
    host.cpu_rates.push_back(cf);
    basalt::log::info("basalt deepseek41",
                      "prefill cpu calibration (fmt %d/%d, %d workers, %d blobs): link %.1f GB/s, cpu %.1f us/batch + "
                      "%.1f us/row, quant %.2f us/tok",
                      el.gu_type, el.d_type, cur_workers, n_probe, gpu_link0 * 1e-9, cf.batch_base_s * 1e6,
                      cf.batch_row_s * 1e6, cf.quant_tok_s * 1e6);
    return fill_out(cf);
}

// Dispatches `experts` of tier layer `tl` asynchronously onto the CPU pool using pre-allocated PromptHost buffers.
// `x` is already complete in device memory at routed() entry, so the D2H copy starts immediately on `ids_st_`.
bool PrefillFfnImpl::launch_cpu_share(int tl, int T, const float* x, const std::vector<std::vector<int32_t>>& by,
                                      const std::vector<int>& experts, int64_t at, int32_t* map_h, Share& s,
                                      std::string& err) {
    int need_rows = 0;
    for (int e : experts) need_rows += (int) by[(size_t) e].size();
    if (need_rows == 0) return true;
    if (!share_buffers(err)) return false;
    const PromptHost& host = m_.prompt_host();
    if (T > host.share_rows || need_rows > host.hrows_cap || !hx_ || !act_ || !hrows_) {
        err = "deepseek41: CPU prefill share exceeds pre-allocated PromptHost buffers";
        return false;
    }
    if (cpu_hrows_pending_) {
        cudaEventSynchronize(cpu_hrows_done_ev_);
        cpu_hrows_pending_ = false;
    }
    const size_t n = (size_t) g_.n_embd;
    const int K = g_.n_used;
    std::vector<int32_t> tok_row((size_t) T, -1);
    s.jobs.clear();
    s.act_tokens.clear();
    int rows = 0;
    int32_t max_tok = -1;
    for (int e : experts) {
        const std::vector<int32_t>& pairs = by[(size_t) e];
        if (pairs.empty()) continue;
        const core::ExpertTier::Source src = tier_->locate(tl, e);
        for (size_t off = 0; off < pairs.size(); off += (size_t) kernels::cpu::MAXT) {
            const int nt = (int) std::min<size_t>((size_t) kernels::cpu::MAXT, pairs.size() - off);
            kernels::cpu::ExpertJobMulti j;
            j.blob = src.pinned;
            j.nt = nt;
            for (int i = 0; i < nt; ++i) {
                const int32_t p = pairs[off + (size_t) i];
                const int32_t t = p / K;
                if (t > max_tok) max_tok = t;
                if (tok_row[(size_t) t] < 0) {
                    tok_row[(size_t) t] = (int32_t) s.act_tokens.size();
                    s.act_tokens.push_back(t);
                }
                j.nact[i] = act_ + (size_t) tok_row[(size_t) t] * kernels::cpu::kNativeActBytes;
                j.out[i] = hrows_ + (size_t) rows * n;
                map_h[(size_t) p] = (int32_t) (at + (int64_t) rows);
                ++rows;
            }
            s.jobs.push_back(j);
        }
    }
    s.cpu_rows = rows;
    s.cpu_at = at;
    s.cpu_err = false;
    const size_t copy_tokens = (size_t) (max_tok + 1);
    if (cudaMemcpyAsync(hx_, x, copy_tokens * n * sizeof(float), cudaMemcpyDeviceToHost, ids_st_) != cudaSuccess ||
        cudaEventRecord(cpu_x_ev_, ids_st_) != cudaSuccess) {
        cudaStreamSynchronize(ids_st_);
        err = "deepseek41: reading CPU prefill activations failed";
        return false;
    }
    s.cpu_thread = std::thread([this, tl, &s] {
        core::OnDevice here(device_);
        if (cudaEventSynchronize(cpu_x_ev_) != cudaSuccess) {
            s.cpu_err = true;
            return;
        }
        const kernels::cpu::NativeFmt& fmt = tier_->fmt(tl);
        const int n_tok = (int) s.act_tokens.size();
        if (n_tok < kParallelQuantMinTokens) {
            for (int i = 0; i < n_tok; ++i) {
                kernels::cpu::native_quant_act(fmt, hx_ + (size_t) s.act_tokens[(size_t) i] * (size_t) g_.n_embd,
                                               act_ + (size_t) i * kernels::cpu::kNativeActBytes);
            }
        } else {
            static constexpr int kTokChunk = 16;
            const int n_chunks = (n_tok + kTokChunk - 1) / kTokChunk;
            struct QuantCtx {
                const kernels::cpu::NativeFmt* f;
                const float* hx;
                uint8_t* act;
                int n_embd;
                const int32_t* tokens;
                int n_tok;
            } qctx{&fmt, hx_, act_, g_.n_embd, s.act_tokens.data(), n_tok};
            tier_->pool()->parallel_for(
                n_chunks,
                [](void* p, int c) {
                    const auto* q = (const QuantCtx*) p;
                    const int i0 = c * kTokChunk;
                    const int i1 = std::min(q->n_tok, i0 + kTokChunk);
                    for (int i = i0; i < i1; ++i) {
                        kernels::cpu::native_quant_act(*q->f, q->hx + (size_t) q->tokens[i] * (size_t) q->n_embd,
                                                       q->act + (size_t) i * kernels::cpu::kNativeActBytes);
                    }
                },
                &qctx);
        }
        tier_->pool()->run_split_multi_native(fmt, s.jobs.data(), (int) s.jobs.size());
    });
    return true;
}

}  // namespace basalt::models::deepseek41
