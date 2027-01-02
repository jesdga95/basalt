// src/models/qwen4exp/serve/verify.cpp - verify operations for the persistent engine.
#include "basalt/core/gpu_mem_info.hpp"
#include "basalt/core/diag_names.hpp"
#include "basalt/models/qwen4exp/adapters.hpp"
#include "basalt/models/qwen4exp/shared_names.hpp"
#include "session.hpp"
#include "pool_floor_room.hpp"
#include "../cli/kv_batch.hpp"
#include "../load/late_bytes.hpp"
#include "basalt/core/load_progress.hpp"
#include "basalt/log.hpp"
#include "basalt/platform/process.hpp"

namespace basalt::models::qwen4exp::serve {

bool Session::prepare_series(bool plain) {
    if (!e_.o.elastic_series_rows) return true;
    if (!plain || e_.series_declined_) return false;
    if (e_.series_borrowed_) return true;
    const auto start = Clock::now();
    std::string why;
    e_.ba_join();
    if (!e_.kv_drain(why)) {
        basalt::log::warn("basalt serve", "series drain: %s", why.c_str());
        e_.series_declined_ = true;
        return false;
    }
    e_.series_restore_ = std::max(e_.series_restore_, e_.xcache.mapped_bytes());
    e_.series_borrowed_ = true;
    const int64_t reserve = (int64_t) e_.o.vram_reserve_mib << 20;
    if (e_.ver.back_series(reserve, why) && e_.read_kv_vram_room(0, reserve) >= 0) {
        basalt::log::info("basalt serve", "series ready in %.2f ms, %lld slots",
                          std::chrono::duration<double, std::milli>(Clock::now() - start).count(), (long long) e_.xcache.slots());
        return true;
    }
    (void) cudaGetLastError();
    basalt::log::warn("basalt serve", "using ordinary windows: %s", why.empty() ? "series exceeded reserve" : why.c_str());
    e_.kv_short = false;
    e_.return_series(true);
    return false;
}

void Engine::return_series(bool declined) {
    series_declined_ = declined;
    if (!series_borrowed_) return;
    const auto start = Clock::now();
    std::string why;
    ba_join();
    if (!kv_drain(why) || !ver.release_series(why)) {
        series_declined_ = true;
        basalt::log::warn("basalt serve", "series release: %s", why.c_str());
        return;
    }
    series_borrowed_ = false;
    regrow_due_ = true;
    room_take();
    basalt::log::info("basalt serve", "series release and refill in %.2f ms, %lld slots",
                      std::chrono::duration<double, std::milli>(Clock::now() - start).count(), (long long) xcache.slots());
}

basalt::core::Verifier & Engine::stage_ver(int st) {
    return st == 0 ? ver : split_same ? ver_same : stages[(size_t) st - 1]->ver;
}

void Engine::tp_recover(bool prompt) {
    if (!tp.active || !tp.sync_ready) return;
    constexpr int kDrainMs = 5000;
    std::string e;
    if (prompt ? basalt::kernels::tp_sync_recover(tp.pf_sync, kDrainMs, e) : basalt::kernels::tp_sync_recover(tp.dec_sync, kDrainMs, e))
        return;
    basalt::log::error("basalt tensor", "%s; exiting", e.c_str());
    basalt::platform::hard_exit(1);
}

int Engine::pcie_num_of(double f) { return std::max(0, std::min(256, (int) (f * 256.0 + 0.5))); }

// --diag-fixed-experts: a window's residency on `dev` says no expert is in VRAM (the CPU pool computes every row)
bool Engine::fixed_experts(basalt::core::VerifyHits& h, int dev) {
    if (!o.diag_fixed_experts) return true;
    const size_t le = (size_t) (g.n_layers * g.n_expert);
    if (fixed_res.empty()) fixed_res.assign(le, -1);
    h.h_res = fixed_res.data();
    for (const auto& [d, p] : fixed_res_d)
        if (d == dev) { h.d_res = p; return true; }
    const basalt::core::OnDevice on(dev);
    int32_t* p = nullptr;
    if (cudaMalloc((void**) &p, le * 4) != cudaSuccess || cudaMemset(p, 0xff, le * 4) != cudaSuccess) {
        if (p != nullptr) cudaFree(p);
        basalt::log::error("basalt serve", "--diag-fixed-experts: the residency table on CUDA%d", dev);
        return false;
    }
    fixed_res_d.emplace_back(dev, p);
    h.d_res = p;
    return true;
}

basalt::core::Verifier & Engine::stage_verb(int st) { return st == 0 ? ver_b : stages[(size_t) st - 1]->ver_b; }

int Engine::init_verify() {

    d_hist = nullptr;
    hist_stage = std::vector<int32_t>(kHistSlots, -1);
    hist_dev = last_st ? last_st->dev : -1;   // with the head: the last stage's device
    if (const basalt::core::OnDevice on_h(hist_dev); cudaMalloc(&d_hist, kHistSlots * sizeof(int32_t)) != cudaSuccess) {
        basalt::log::error("basalt serve", "the penalty-history allocation failed");
        return 1;
    }

    vh.d_res = thits.d_res;
    vh.h_res = host_res.empty() ? nullptr : host_res.data();
    vh.cache_base = thits.cache_base;
    vh.blob = thits.blob;
    vh.slot_off = xcache.slot_offsets();   // the device plan's pointers
    vh.n_slots = xcache.slots();
    if (!fixed_experts(vh, 0)) return 1;

    n_stages = split_devs.empty() ? 1 : (int) split_at.size() + 1;
    // two stages, the drafter and one conversation at a time: windows are pipelined over two chains of verifiers
    pipe_batch_on = pipe_batch_want && n_stages == 2;
    pipe_reserve_held_ = pipe_batch_on;
    // serve alternates the chains (job k on chain k%2), and so does the batch check
    stage_alt_ = pipe_batch_on;
    d_hist_b = nullptr;
    if (pipe_batch_on) {
        const basalt::core::OnDevice on_h(hist_dev);
        if (cudaMalloc(&d_hist_b, kHistSlots * sizeof(int32_t)) != cudaSuccess) {
            basalt::log::error("basalt serve", "the penalty-history allocation failed");
            return 1;
        }
    }

    if (n_stages > 1) {
        const size_t hb = (size_t) basalt::kernels::kVerifyMaxT *
                          (size_t) basalt::core::Verifier::handoff_floats(g) * sizeof(float);
        std::vector<float*> hand((size_t) n_stages - 1, nullptr);
        for (float*& h : hand) {
            float* hh = nullptr;
            if (cudaHostAlloc((void**) &hh, hb, cudaHostAllocMapped | cudaHostAllocPortable) != cudaSuccess) {
                basalt::log::error("basalt serve", "the layer-split hand-off allocation failed");
                return 1;
            }
            hand_hosts.push_back(hh);
            if (cudaHostGetDevicePointer((void**) &h, hh, 0) != cudaSuccess) {
                basalt::log::error("basalt serve", "the layer-split hand-off allocation failed");
                return 1;
            }
            std::memset(hh, 0, hb);
        }
        split_drive.base = &drive;
        split_drive.n = n_stages;
        for (int st = 0; st < n_stages; ++st) {
            stage_ver(st).set_route_tail_skip(o.route.tail_skip);
            stage_ver(st).set_route_prior(o.route.prior);
            stage_ver(st).set_stage(st == 0 ? 0 : split_at[(size_t) st - 1], st + 1 < n_stages ? split_at[(size_t) st] : -1,
                                    st == 0 ? nullptr : hand[(size_t) st - 1], st + 1 < n_stages ? hand[(size_t) st] : nullptr);
            split_drive.end[st] = st + 1 < n_stages ? split_at[(size_t) st] : g.n_layers;
            split_drive.cache_base[st] = drive.d.cache_base;
            split_drive.cache_slot_off[st] = drive.d.cache_slot_off;
            split_drive.pcie_num[st] = pcie_num_of(o.pcie_frac);
        }
        for (int st = 1; st < n_stages; ++st) {
            bool ok_s = false;
            if (split_same) {
                ok_s = ver_same.init(wt, g, ss, vh, native_head.loaded() ? &native_head : nullptr, basalt::models::qwen4exp::window_rows(o), err, std::min(o.spec, (int) basalt::kernels::kSegMaxT), basalt::kernels::solo_window_rows(o.batch, o.spec));
            } else {
                GpuStage& gs = *stages[(size_t) st - 1];
                const basalt::core::OnDevice on(gs.dev);
                basalt::core::VerifyHits vs;
                vs.d_res = gs.d_res;
                vs.h_res = host_res.empty() ? nullptr : host_res.data();
                vs.cache_base = gs.cache.device_slot(0);
                vs.blob = thits.blob;
                vs.slot_off = gs.cache.slot_offsets();
                vs.n_slots = gs.cache.slots();
                if (!fixed_experts(vs, gs.dev)) return 1;
                ok_s = gs.ver.init(gs.wt, g, gs.ss, vs, gs.head.loaded() ? &gs.head : nullptr, basalt::models::qwen4exp::window_rows(o), err, std::min(o.spec, (int) basalt::kernels::kSegMaxT), basalt::kernels::solo_window_rows(o.batch, o.spec));
                if (ok_s && gs.window_arena_planned != 0 && gs.ver.arena_held() != gs.window_arena_planned)
                    basalt::log::warn("basalt serve", "layer split, CUDA%d verify window arena %.1f MiB, the expert cache was sized for %.1f MiB",
                                      gs.dev, (double) gs.ver.arena_held() / 1048576.0, (double) gs.window_arena_planned / 1048576.0);
                split_drive.cache_base[st] = gs.cache.device_slot(0);
                split_drive.cache_slot_off[st] = gs.cache.slot_offsets();
                split_drive.pcie_num[st] = pcie_num_of(gs.pcie_frac);
            }
            if (!ok_s) {
                basalt::log::error("basalt serve", "layer split, stage %d: %s", st + 1, err.c_str());
                return 1;
            }
        }
        for (int st = 0; st + 1 < n_stages; ++st) stage_ver(st).set_next(&stage_ver(st + 1), &split_drive);
        if (pipe_batch_on) {
            GpuStage& gs = *stages[0];
            float* hand_b = nullptr;
            if (cudaHostAlloc((void**) &hb_host, hb, cudaHostAllocMapped | cudaHostAllocPortable) != cudaSuccess ||
                cudaHostGetDevicePointer((void**) &hand_b, hb_host, 0) != cudaSuccess) {
                basalt::log::error("basalt serve", "the pipelined windows' buffers failed");
                return 1;
            }
            std::memset(hb_host, 0, hb);
            ver_b.set_route_tail_skip(o.route.tail_skip);
            gs.ver_b.set_route_tail_skip(o.route.tail_skip);
            ver_b.set_route_prior(o.route.prior);
            gs.ver_b.set_route_prior(o.route.prior);
            ver_b.set_stage(0, split_at[0], nullptr, hand_b);
            gs.ver_b.set_stage(split_at[0], -1, hand_b, nullptr);
            const basalt::core::OnDevice on(gs.dev);
            basalt::core::VerifyHits vs;
            vs.d_res = gs.d_res;
            vs.h_res = host_res.empty() ? nullptr : host_res.data();
            vs.cache_base = gs.cache.device_slot(0);
            vs.blob = thits.blob;
            vs.slot_off = gs.cache.slot_offsets();
            vs.n_slots = gs.cache.slots();
            if (!fixed_experts(vs, gs.dev)) return 1;
            if (!gs.ver_b.init(gs.wt, g, gs.ss, vs, gs.head.loaded() ? &gs.head : nullptr, basalt::models::qwen4exp::window_rows(o), err, std::min(o.spec, (int) basalt::kernels::kSegMaxT), basalt::kernels::solo_window_rows(o.batch, o.spec))) {
                basalt::log::error("basalt serve", "pipelined windows, stage 2: %s", err.c_str());
                return 1;
            }
            ver_b.set_next(&gs.ver_b, &split_drive_b);
            split_drive_b = split_drive;
            basalt::log::info("basalt serve", "pipelined windows: on");
        }
        std::string plan_s = "0-" + std::to_string(split_at[0] - 1) + " (CUDA0)";
        for (int st = 1; st < n_stages; ++st)
            plan_s += ", " + std::to_string(split_at[(size_t) st - 1]) + "-" + std::to_string(split_drive.end[st] - 1) +
                      " (CUDA" + std::to_string(split_same ? 0 : stages[(size_t) st - 1]->dev) + ")";
        basalt::log::info("basalt serve", "layer split: layers %s, one hand-off per window", plan_s.c_str());
    }
    // A lone active slot can bind the solo graphs even on a multi-slot server. Batched commits
    // still use the segmented kernels, whose per-slot bound is independent of the solo width.
    const int segment = std::min(o.spec, basalt::kernels::kSegMaxT);
    const int single = o.batch > 1 && !wide_lookup() ? segment : std::min(o.spec, basalt::kernels::kVerifySegMaxT);
    ver.set_route_tail_skip(o.route.tail_skip);
    ver.set_route_prior(o.route.prior);
    if (tp.active) {
        const basalt::core::OnDevice on1(tp.dev);
        basalt::core::VerifyHits vh1;
        vh1.d_res = tp.d_res;
        vh1.h_res = tp.host_res.empty() ? nullptr : tp.host_res.data();
        vh1.cache_base = tp.cache.device_slot(0);
        vh1.blob = thits.blob;
        vh1.slot_off = tp.cache.slot_offsets();
        vh1.n_slots = tp.cache.slots();
        tp.ver.set_route_tail_skip(o.route.tail_skip);
        tp.ver.set_route_prior(o.route.prior);
        tp.ver.set_tp_rank1(&tp.dec_sync[1], tp.head_w, tp.head_logits, tp.head_r0, tp.head_r1);
        if (!tp.ver.init(tp.wt, g, tp.ss, vh1, nullptr, basalt::models::qwen4exp::window_rows(o), err, segment, single)) {
            basalt::log::error("basalt serve", "TP=2 rank 1 verify init: %s", err.c_str());
            return 1;
        }
        ver.set_tp_rank0(&tp.ver, &tp.dec_sync[0], tp.head_r0, tp.head_r1);
    }
    if (peer.valid()) {
        const uint64_t growth = xcache.segmented() ? basalt::core::session_kv_grow_bytes(ss, ss.max_cells) : 0;
        ver.set_peer(&peer, growth > 0 && growth > (uint64_t) room_above_reserve());
    }
    for (const auto& xpe : xpeers)
        if (xpe->valid()) ver.add_peer(xpe.get());
    ver.set_cpu_warm(drive.d.pool, drive.d.src);
    // Borrow rows already provisioned for batch decode. Keep the MTP buffers and ordinary windows at --spec.
    using basalt::program::GpuMode;
    if (o.serve && o.batch > 1 && mtp_on && !dm_on && !df_on && o.suffix_draft > 0 &&
        o.spec == basalt::kernels::kGlueMaxT && (o.mtp_max_t == 0 || o.mtp_max_t == o.spec) &&
        (o.gpus.mode == GpuMode::One || o.gpus.mode == GpuMode::Peer) && o.kv_disk.empty() && !o.kv_resident)
        ver.enable_series();
    if (o.elastic_series_rows && xcache.segmented() && kv_floor > 0) ver.enable_elastic_series(o.elastic_series_rows);
    if (!ver.init(wt, g, ss, vh, native_head.loaded() ? &native_head : nullptr, basalt::models::qwen4exp::window_rows(o),
                  err, segment, single, df_on ? &dflash2 : nullptr, generate::solo_verify(o)) ||
        (mtp_on && !mtp.bind(wt, multi_gpu ? &mtp_head : &native_head, ver.final_R_all(), err)) ||
        (df_on && !dflash2.bind(multi_gpu ? &mtp_head : &native_head, n_vocab, err)) ||
        (dm_on && !dmtp.bind(&native_head, n_vocab, err))) {
        basalt::log::error("basalt serve", "%s", err.c_str());
        return 1;
    }
    if (tp.active) {
        if (tp.link == basalt::kernels::TpLink::Host) {   // rank 1's rows go through mapped host rows
            tp.ver.set_tp_peer_logits(tp.head_xfer, tp.head_r1);
            ver.set_tp_r1_rows(tp.head_xfer);
        } else {
            tp.ver.set_tp_peer_logits(ver.head_logits_ptr() + tp.head_r0, (int) n_vocab);
        }
        basalt::log::info("basalt serve", "TP=2 verifiers ready on CUDA0 + CUDA%d (zero-doorbell=%d/%d)",
                          tp.dev, (int) ver.zero_doorbell(), (int) tp.ver.zero_doorbell());
    }
    if (df_on && o.batch == 1 && o.window_rows > o.spec) ver.enable_dflash_series();
    if (o.elastic_series_rows && !ver.series_rows())
        basalt::log::warn("basalt serve", "series disabled: needs a partial segmented cache and a full device plan");
    if (df_on && ver.max_t() > dflash2.tap_rows(0)) {
        basalt::log::error("basalt serve", "dflash2: windows of %d rows, the drafter's taps hold %d", ver.max_t(),
                           dflash2.tap_rows(0));
        return 1;
    }
    if (window_arena_planned != 0 && ver.arena_held() != window_arena_planned)
        basalt::log::warn("basalt serve", "verify window arena %.1f MiB, the expert cache was sized for %.1f MiB",
                          (double) ver.arena_held() / 1048576.0, (double) window_arena_planned / 1048576.0);
    if (df_on) {   // the windows and the prompt chunks write the block drafter's taps
        if (!multi_gpu) {
            for (int st = 0; st < n_stages; ++st)
                stage_ver(st).set_dflash2_taps(dflash2.taps(0), dflash2.tap_ld(), dflash2.config().targets, dflash2.config().hc_mean);
            sp.set_dflash2_taps(dflash2.taps(1), dflash2.tap_ld(), basalt::core::Dflash2Drafter::kTapRows, dflash2.config().targets,
                                dflash2.config().hc_mean);
        } else {
            auto alloc_mapped_taps = [&](size_t bytes, uint16_t*& dev_out) -> bool {
                uint16_t* host = nullptr;
                if (cudaHostAlloc((void**) &host, bytes, cudaHostAllocMapped | cudaHostAllocPortable) != cudaSuccess) {
                    basalt::log::error("basalt serve", "dflash2: layer-split tap allocation failed");
                    return false;
                }
                if (cudaHostGetDevicePointer((void**) &dev_out, host, 0) != cudaSuccess) {
                    cudaFreeHost(host);
                    basalt::log::error("basalt serve", "dflash2: layer-split tap mapping failed");
                    return false;
                }
                std::memset(host, 0, bytes);
                df_tap_hosts.push_back(host);
                return true;
            };
            const size_t dec_bytes = (size_t) ver.max_t() * (size_t) dflash2.tap_ld() * sizeof(uint16_t);
            if (!alloc_mapped_taps(dec_bytes, df_tap_dev[0])) return 1;
            if (pipe_batch_on && !alloc_mapped_taps(dec_bytes, df_tap_dev[1])) return 1;
            for (int st = 0; st < n_stages; ++st) {
                const basalt::core::OnDevice on(st == 0 ? 0 : stages[(size_t) st - 1]->dev);
                stage_ver(st).set_dflash2_taps(df_tap_dev[0], dflash2.tap_ld(), dflash2.config().targets, dflash2.config().hc_mean);
            }
            const size_t pf_bytes = (size_t) basalt::core::Dflash2Drafter::kTapRows * (size_t) dflash2.tap_ld() * sizeof(uint16_t);
            df_pf_tap_dev.assign((size_t) n_stages, nullptr);
            for (int st = 0; st < n_stages; ++st)
                if (!alloc_mapped_taps(pf_bytes, df_pf_tap_dev[(size_t) st])) return 1;
            sp.set_dflash2_taps_ring(df_pf_tap_dev, dflash2.tap_ld(), basalt::core::Dflash2Drafter::kTapRows,
                                     dflash2.config().targets, dflash2.config().hc_mean);
            for (int st = 1; st < n_stages; ++st) {
                const basalt::core::OnDevice on(stages[(size_t) st - 1]->dev);
                stages[(size_t) st - 1]->sp.set_dflash2_taps(nullptr, dflash2.tap_ld(), basalt::core::Dflash2Drafter::kTapRows,
                                                       dflash2.config().targets, dflash2.config().hc_mean);
            }
        }
    }
    if (dm_on) {   // the DMTP drafter's taps take the same wiring (the two block drafters never load together)
        ver.set_dmtp_taps(dmtp.taps(0), dmtp.tap_ld(), dmtp.config().targets);
        sp.set_dmtp_taps(dmtp.taps(1), dmtp.tap_ld(), basalt::core::DmtpDrafter::kTapRows, dmtp.config().targets);
        if (!basalt::core::diagnostic_names().exp_case.empty()) dmtp.set_case_dump(basalt::core::diagnostic_names().exp_case);
        basalt::log::info("basalt serve", "dmtp drafter: MTP first token + DFlash2 block, %d proposals, windows of %d rows",
                          1 + dmtp.drafts(), o.spec);
    }
    if (pipe_batch_on && !ver_b.init(wt, g, ss, vh, native_head.loaded() ? &native_head : nullptr, basalt::models::qwen4exp::window_rows(o), err, std::min(o.spec, (int) basalt::kernels::kSegMaxT), basalt::kernels::solo_window_rows(o.batch, o.spec))) {
        basalt::log::error("basalt serve", "pipelined windows: %s", err.c_str());
        return 1;
    }
    if (pipe_batch_on && df_on && multi_gpu) {
        ver_b.set_dflash2_taps(df_tap_dev[1], dflash2.tap_ld(), dflash2.config().targets, dflash2.config().hc_mean);
        const basalt::core::OnDevice on(stages[0]->dev);
        stage_verb(1).set_dflash2_taps(df_tap_dev[1], dflash2.tap_ld(), dflash2.config().targets, dflash2.config().hc_mean);
    }
    // the window chains: chain A is ver with its stage partner; chain B is ver_b with stages[0]->ver_b (pipe_batch_on only)
    chains_[0] = Chain{&ver, n_stages > 1 ? &stage_ver(1) : nullptr};
    if (pipe_batch_on) chains_[1] = Chain{&ver_b, &stages[0]->ver_b};
    // each stage's verifier gets its stage's slot sessions (a K/V without batch kernels has none: the slots take turns)
    turns = o.batch > 0 && !cli::kv_has_batch_kernels(o.kv, (int) o.kv_resident);
    if (g.adapters != nullptr && (o.batch <= 0 || turns)) {
        basalt::log::error("basalt serve", "--adapter: no slot fits beside the model, and an adapter needs one (a smaller --max-context)");
        return 1;
    }
    if (g.adapters != nullptr) {
        const basalt::core::NativeHead& head = n_stages > 1 ? stages.back()->head : native_head;
        if (g.adapters->touches(head_place(g)) && (!head.loaded() || n_vocab < kVocabRows)) {
            basalt::log::error("basalt serve", "--adapter: an adapter on the output head needs the model file's own head over its whole vocabulary");
            return 1;
        }
        slot_adapter.assign((size_t) o.batch, -1);
        peer_adapted_ = models::qwen4exp::touches_peer(*g.adapters, g.n_layers);
    }
    if (turns && o.batch >= 2)
        basalt::log::warn("basalt serve", "--kv %s with %d slots: the slots take turns (no batch kernels for this K/V)",
                          o.kv.c_str(), o.batch);
    if (o.batch > 0 && !turns) {
        for (size_t k = 0; k < bslot_ss.size(); ++k) {
            std::vector<basalt::core::SessionState*> ptrs;
            for (auto& u : bslot_ss[k]) ptrs.push_back(u.get());
            basalt::core::Verifier& vk = k == 0 ? ver : stages[k - 1]->ver;
            const basalt::core::OnDevice on_k(k == 0 ? 0 : stages[k - 1]->dev);
            if (!vk.init_slots(ptrs, err)) {
                basalt::log::error("basalt serve", "slots, stage %zu: %s", k + 1, err.c_str());
                return 1;
            }
        }
        if (tp.active) {
            std::vector<basalt::core::SessionState*> ptrs1;
            for (auto& u : tp.bslot_ss) ptrs1.push_back(u.get());
            const basalt::core::OnDevice on1(tp.dev);
            if (!tp.ver.init_slots(ptrs1, err)) {
                basalt::log::error("basalt serve", "TP=2 rank 1 slots: %s", err.c_str());
                return 1;
            }
        }
    }
    // the GDN fold on every batch window where its rule holds (Verifier::fold_rule, which the start's budget counted);
#ifdef BASALT_MTP_SLOT_CHECKS
    const bool check = o.diag_batch_check;
#else
    constexpr bool check = false;
#endif
    if (basalt::core::Verifier::fold_rule(g, o.serve, o.batch, o.gpus.mode == GpuMode::One, o.batch > 0 && !turns,
                                          mtp_on && !df_on && !dm_on, !mrope_host.empty(), o.spec)) {
        std::string why;
        if (ver.fold_fits(why) && !ver.fold_init(check ? 2 : 1, err)) {
            if (check) {
                basalt::log::error("basalt serve", "%s", err.c_str());
                return 1;
            }
            (void) cudaGetLastError();   // a failed allocation leaves the fold off, nothing else
            basalt::log::warn("basalt serve", "gdn fold: off: %s", err.c_str());
            err.clear();
        }
        if (!why.empty()) basalt::log::info("basalt serve", "gdn fold: off with %s", why.c_str());
    }
    if (pipe_batch_on && o.batch > 0 && !turns) {   // chain B's slot windows: the same slot sessions on each stage
        for (size_t k = 0; k < 2; ++k) {
            std::vector<basalt::core::SessionState*> ptrs;
            for (auto& u : bslot_ss[k]) ptrs.push_back(u.get());
            basalt::core::Verifier& vk = stage_verb((int) k);
            const basalt::core::OnDevice on_k(k == 0 ? 0 : stages[k - 1]->dev);
            if (!vk.init_slots(ptrs, err)) {
                basalt::log::error("basalt serve", "slots, chain B stage %zu: %s", k + 1, err.c_str());
                return 1;
            }
        }
    }
    for (int st = 0; st < n_stages && n_stages > 1; ++st) {
        split_drive.plan[st] = stage_ver(st).plan_sink();
        if (pipe_batch_on) split_drive_b.plan[st] = stage_verb(st).plan_sink();
    }
    // each stage's verifier takes its own side's graph room (side st = stage st, its card's cache); kv_side() hands out
    // pointers into stage_evicted, so it is sized here before the lambdas can call it
    stage_evicted.assign(stages.size(), {});
    for (int st = 1; st < n_stages; ++st) {
        const int side = split_same ? 0 : st;   // (one card: both stages in its cache)
        stage_ver(st).graph_room = [this, side](uint64_t bytes, std::string& e) { return graph_room_side(kv_side(side), bytes, e); };
        if (pipe_batch_on)
            stage_verb(st).graph_room = [this, side](uint64_t bytes, std::string& e) {
                return graph_room_side(kv_side(side), bytes, e, "batch window graphs", nullptr, 0, -1, false);
            };
    }
    // the pool the verify windows call: with a layer split, the wrapper that routes each layer to its stage
    win_pool_fn = n_stages > 1 ? &drive_pool_split : &drive_pool_multi;
    win_pool_user = n_stages > 1 ? (void*) &split_drive : (void*) &drive;
    return 0;
}

int Engine::capture_windows() {

    ver.graph_room = [this](uint64_t bytes, std::string& e) { return graph_room(bytes, e); };
    ver_b.graph_room = [this](uint64_t bytes, std::string& e) {
        return graph_room(bytes, e, "batch window graphs", nullptr, false);
    };
    // A single DFlash series slot always runs on its bound view (solo_enter) or a batch
    // window, never on the home session. warm_solo_graphs captures that view before READY.
    const bool bound_only = df_on && o.batch == 1 && !solo() && o.window_rows > o.spec;
    if (o.serve && stages.empty() && !bound_only && !ver.warm_graphs(err)) {
        basalt::log::error("basalt serve", "capturing the verify windows failed: %s", err.c_str());
        return 1;
    }
    S = o.spec;
    // the MTP's windows: the chain (kMtpChainMax) bounds them and suffixes go up to S; a wide --spec leaves the
    // rows above the chain's window to the lookup
    S_mtp = std::min(o.mtp_max_t > 0 ? o.mtp_max_t : S, std::min(S, basalt::core::kMtpChainMax));
    if (mtp_on && S_mtp < S) mtp.set_max_drafts(S_mtp - 1);
    if (dm_on) {   // one MTP draft per round, its pre-head hidden captured for the block: in the graphs before prewarm
        mtp.set_max_drafts(1);
        mtp.set_capture_hidden(true);
    }
    if (mtp_on && !mtp.prewarm(err)) {
        basalt::log::error("basalt serve", "capturing the draft graphs failed: %s", err.c_str());
        return 1;
    }
    if (dm_on) {   // the block's draft graphs: one per session's rings, the MTP's T1 outputs beside them
        dmtp.set_draft_sources(mtp.draft_tok_dev(), mtp.draft_prob_dev(), mtp.draft_hidden());
        if (!dmtp.prewarm(err)) {
            basalt::log::error("basalt serve", "capturing the dmtp draft graphs failed: %s", err.c_str());
            return 1;
        }
    }
    ple_table.rearm_keepalive();   // a long load must not lapse the SSD keep-alive window before the first request
    std::printf("INFO %s\n", basalt::program::spill_words(tier_spill).c_str());   // experts only the file holds
    basalt::core::LoadProgress::complete();   // the weights bar ends before the engine says ready

    rounds = 0;
    // The vision path (--vision): GENI <max_new> <embeddings file> <id,id,...> carries images and videos.  The
    // file is one or more basalt-vision records (int32 'SVE1', n, nx, ny, n_embd, then n x n_embd floats) in prompt
    // order, one per picture and one per two-frame video group; each record's rows go to its run of <|image_pad|> or
    // <|video_pad|> tokens, whose M-RoPE positions are Qwen3-VL's (mrope_positions.hpp): t = p, h = p + y,
    // w = p + x, and the text after the run continues at p + max(nx, ny).
    mrope_identity = true;

    // ---- VRAM <reserve_mib>, between requests, only with --vram-elastic.  It shrinks the expert cache until that
    // much VRAM is free for other programs, or grows it back towards its full size when more than that is free.
    // Never on its own: only this command (the server's POST /v1/vram) moves it.  A shrink gives back the cache's
    // last segments: the experts in their slots become CPU misses, as any expert outside the cache is (no output
    // changes beyond what a smaller cache decodes; in the resident RAM mode each is first copied to a RAM home),
    // the prompt path's loan moves down to the end of what is left
    // (a smaller chunk when it no longer fits).  A grow maps them again and puts each slot's expert back (or, when
    // the adaptive tier already brought that one back, the most-routed missing expert of the same layer); the
    // adaptive tier carries on from there.
    chunk_full = o.prefill_chunk;              // the loan's chunk with the whole cache

    // ---- the elastic KV (core::kElasticKvBase): a session's K/V pools back their cells on demand, out of the expert
    // cache's tail.  `kv_fit` backs `cells` of a session before anything writes them: the work in flight lands,
    // the cache gives back its last segments (their experts become CPU misses, read from their RAM copies), and the
    // pools map that VRAM, zeroed.  `kv_release` gives a session's cells past `cells` back and the cache maps its
    // tail again, each returned slot refilled from RAM.  Both run between windows, never inside one.
    // a request's room past its prompt, and each later step (batch slots: a smaller step, as their base)
    kKvGrowCells = kv_grow_cells(o.batch);
    kv_moves = 0;

    kv_short = false;   // the last kv_fit refused: the cells would take the cache below its floor
    kv_keep_routed = false;
    return 0;
}

}  // namespace basalt::models::qwen4exp::serve
