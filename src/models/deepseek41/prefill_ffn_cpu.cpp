// src/models/deepseek41/prefill_ffn_cpu.cpp - PrefillFfnImpl hardware-priced CPU prefill calibration and async
// dispatch for pinned RAM experts.
#include "models/deepseek41/prefill_ffn_internal.hpp"
#include "basalt/core/device.hpp"

#include "basalt/platform/clock.hpp"

namespace basalt::models::deepseek41 {

namespace {

void quant_cpu_inputs(const PromptHost& host, const kernels::cpu::NativeFmt& fmt, kernels::cpu::ExpertPool& pool,
                      int count, bool parallel) {
    struct Inputs {
        const PromptHost& host;
        const kernels::cpu::NativeFmt& fmt;
        int count;
    } inputs{host, fmt, count};
    constexpr int chunk = 16;
    auto quant = [](void* ctx, int block) {
        const auto& q = *static_cast<const Inputs*>(ctx);
        const int end = std::min(q.count, (block + 1) * chunk);
        for (int i = block * chunk; i < end; ++i)
            kernels::cpu::native_quant_act(q.fmt, q.host.hrows + (size_t) i * q.fmt.n_embd,
                                           q.host.act + (size_t) i * q.host.act_stride);
    };
    const int blocks = (count + chunk - 1) / chunk;
    if (parallel && count >= 128)
        pool.parallel_for(blocks, quant, &inputs);
    else
        for (int i = 0; i < blocks; ++i) quant(&inputs, i);
}

}  // namespace

void prefill_ffn_detail::CpuRows::run(const PromptHost& host, const kernels::cpu::NativeFmt& fmt,
                                     kernels::cpu::ExpertPool& pool, bool parallel_quant) {
    quant_cpu_inputs(host, fmt, pool, (int) act_tokens.size(), parallel_quant);
    pool.run_split_multi_native(fmt, jobs.data(), (int) jobs.size());
}

bool PrefillFfnImpl::wait_cpu_rows(std::string& err) {
    if (!cpu_hrows_pending_) return true;
    if (cudaEventSynchronize(cpu_hrows_done_ev_) != cudaSuccess) {
        err = "deepseek41: waiting for the CPU expert output copy failed";
        return false;
    }
    cpu_hrows_pending_ = false;
    return true;
}

// Combines per-device driver PCIe/SM rates with per-format CPU pool throughput calibrated once per model instance
// (per format and active worker count) on PromptHost across non-zero activations and distinct pinned RAM experts to
// avoid quantizer short-circuits and L3 residency bias.
static bool calibrate_cpu_rates(const DsModel& m, core::ExpertTier& tier, int device, int tier_lo, int run_layers,
                                int il, prefillp::CpuPrefillRates* out) {
    PromptHost& host = m.prompt_host();
    if (!tier.pool()) return false;
    const int cur_workers = tier.pool()->active_workers();
    if (cur_workers < 2) return false;

    const Geometry& g = m.geo();
    double gpu_link0 = 0.0;
    double gpu_rows0 = 0.0;
    bool found_gpu = false;
    for (const PromptHost::GpuDeviceRates& gr : host.gpu_rates) {
        if (gr.device == device) {
            gpu_link0 = gr.link0;
            gpu_rows0 = gr.rows0;
            found_gpu = true;
            break;
        }
    }
    if (!found_gpu) {
        const core::DeviceRates dr = core::device_rates(device);
        double sm_hz = dr.sm_hz;
        if (sm_hz <= 0.0) {
            int sms = 0;
            if (cudaDeviceGetAttribute(&sms, cudaDevAttrMultiProcessorCount, device) == cudaSuccess && sms > 0)
                sm_hz = (double) sms * 2.0e9;
            else
                cudaGetLastError();
        }
        // Effective pinned H2D/D2H bandwidth (~90% of wire PCIe rate after TLP overhead, matching qwen4exp).
        gpu_link0 = 0.90 * dr.link_bytes;
        gpu_rows0 = sm_hz * prefill::kMmqMacsPerSmCycle / (3.0 * (double) g.n_embd * (double) g.n_ff_exp);
        host.gpu_rates.push_back({device, gpu_link0, gpu_rows0});
    }
    if (gpu_link0 <= 0.0 || gpu_rows0 <= 0.0) return false;

    const ExpertLayer& el = m.pack().experts[(size_t) il];
    const uint32_t fmt_key = ((uint32_t) el.gu_type << 16) | ((uint32_t) el.d_type & 0xffffu);
    auto fill_out = [&](const PromptHost::CpuFormatRates& cf) -> bool {
        if (!cf.valid) return false;
        if (out) {
            out->link0 = gpu_link0;
            out->rows0 = gpu_rows0;
            out->batch_base_s = cf.batch_base_s;
            out->batch_row_s = cf.batch_row_s;
            out->quant_tok_s = cf.quant_tok_s;
            out->max_t = kernels::cpu::MAXT;
        }
        return true;
    };
    for (const PromptHost::CpuFormatRates& e : host.cpu_rates) {
        if (e.fmt_key == fmt_key && e.active_workers == cur_workers) return fill_out(e);
    }

    const auto probe_start = std::chrono::steady_clock::now();
    const int tl0 = il - tier_lo;
    const kernels::cpu::NativeFmt& fmt = tier.fmt(tl0, 0);
    constexpr int kProbeMax = 64;
    constexpr int kMinBlobs = 8;
    struct ProbeBlob { const uint8_t* blob; const kernels::cpu::NativeFmt* fmt; };
    std::vector<ProbeBlob> blobs;
    blobs.reserve(kProbeMax);
    const int n_scan = run_layers > 0 ? run_layers : 1;
    for (int step = 0; step < n_scan && (int) blobs.size() < kProbeMax; ++step) {
        const int l = run_layers > 0 ? (tl0 + step) % run_layers : tl0;
        const ExpertLayer& lel = m.pack().experts[(size_t) (tier_lo + l)];
        if (lel.gu_type != el.gu_type || lel.d_type != el.d_type) continue;
        for (int e = 0; e < g.n_expert && (int) blobs.size() < kProbeMax; ++e) {
            // pinned_blob() sees every RAM-backed expert regardless of transient VRAM residency.
            if (const uint8_t* p = tier.pinned_blob(l, e)) blobs.push_back({p, &tier.fmt(l, e)});
        }
    }
    const int n_probe = std::min<int>((int) blobs.size(), host.share_rows / kernels::cpu::MAXT);
    if (n_probe < kMinBlobs) {
        PromptHost::CpuFormatRates cf;
        cf.fmt_key = fmt_key;
        cf.active_workers = cur_workers;
        cf.valid = false;
        host.cpu_rates.push_back(cf);
        return false;
    }

    const int n_q = std::min<int>(256, host.share_rows);
    // Deterministic non-zero activations so every 256-element block has amax > 0 and exercises real SIMD quantization
    // and SwiGLU paths (zero inputs short-circuit Q8_K quantizers).
    const size_t n_vals = (size_t) n_q * (size_t) g.n_embd;
    for (size_t i = 0; i < n_vals; ++i) host.hrows[i] = (float) ((int) (i % 257) - 128) * 0.01f + 0.005f;
    auto run_quant = [&] { quant_cpu_inputs(host, fmt, *tier.pool(), n_q, true); };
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
        const size_t n = (size_t) g.n_embd;
        for (int i = 0; i < n_probe; ++i) {
            kernels::cpu::ExpertJobMulti& j = jobs[(size_t) i];
            j.blob = blobs[(size_t) i].blob;
            j.fmt = blobs[(size_t) i].fmt;
            j.nt = nt;
            for (int r = 0; r < nt; ++r) {
                j.nact[r] = host.act + (size_t) (r % n_q) * host.act_stride;
                j.out[r] = host.hrows + (size_t) (i * nt + r) * n;
            }
        }
        tier.pool()->run_split_multi_native(fmt, jobs.data(), n_probe);
        double s[3] = {};
        for (int r = 0; r < 3; ++r) {
            const auto t0 = std::chrono::steady_clock::now();
            tier.pool()->run_split_multi_native(fmt, jobs.data(), n_probe);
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
    const double probe_ms = std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - probe_start).count();
    basalt::log::info("basalt deepseek41",
                      "prefill cpu calibration (fmt %d/%d, %d workers, %d blobs): link %.1f GB/s, cpu %.1f us/batch + "
                      "%.1f us/row, quant %.2f us/tok, probe %.2f ms",
                      el.gu_type, el.d_type, cur_workers, n_probe, gpu_link0 * 1e-9, cf.batch_base_s * 1e6,
                      cf.batch_row_s * 1e6, cf.quant_tok_s * 1e6, probe_ms);
    return fill_out(cf);
}

bool PrefillFfnImpl::ensure_cpu_rates(int il, prefillp::CpuPrefillRates& out) {
    if (!tier_) return false;
    return calibrate_cpu_rates(m_, *tier_, device_, tier_lo_, run_layers_, il, &out);
}

void warm_cpu_prefill_rates(const DsModel& m, core::ExpertTier& tier, int device, int tier_lo, int run_layers) {
    if (run_layers <= 0 || m.prompt_host().share_rows != prefillp::kCpuShareRows) return;
    if (!tier.pool() || tier.pool()->active_workers() < 2) return;
    bool has_stq = false;
    for (const ExpertLayer& e : m.pack().experts) {
        if (layer_is_exl3(e)) {
            has_stq = true;
            break;
        }
    }
    if (!prefillp::adaptive_cpu_allowed(m.cards(), tier.peer() != nullptr, has_stq, m.tiers().reproducible,
                                        m.tiers().pool_workers) &&
        !prefillp::stq_cpu_share_allowed(m.cards(), tier.peer() != nullptr, m.tiers().reproducible,
                                         m.tiers().pool_workers))
        return;
    core::OnDevice here(device);
    for (int l = 0; l < run_layers; ++l) {
        const int il = tier_lo + l;
        if ((size_t) il >= m.pack().experts.size()) break;
        if (m.pack().experts[(size_t) il].blob_bytes == 0) continue;
        calibrate_cpu_rates(m, tier, device, tier_lo, run_layers, il, nullptr);
    }
}

}  // namespace basalt::models::deepseek41
