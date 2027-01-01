// src/models/ernie55/session_prompt.cpp - ERNIE-5.5-Flash session: the prompt file reader, the prompt buffers and the opening and release of a prompt on each card.
#include "models/ernie55/session_internal.hpp"

namespace basalt::models::ernie55 {

void PromptFileReader::ensure_started() {
    if (!workers.empty()) return;
    workers.reserve(kWorkers);
    for (int i = 0; i < kWorkers; ++i) {
        workers.emplace_back([this]() {
            uint64_t my_gen = 0;
            for (;;) {
                int local_n = 0;
                {
                    std::unique_lock<std::mutex> lk(mu);
                    cv_work.wait(lk, [&]() { return stop || gen != my_gen; });
                    if (stop) return;
                    my_gen = gen;
                    local_n = n_jobs;
                }
                for (;;) {
                    const int idx = next_job.fetch_add(1, std::memory_order_relaxed);
                    if (idx >= local_n) break;
                    const Job j = jobs[idx];
                    const uint64_t off = base_off + (uint64_t) j.e * (uint64_t) blob_bytes;
                    // --expert-mirror: half the working window is one extent, so the 8-deep job stream keeps
                    // both disks busy; a read that fails on the copy retries on the pack, bytes agreeing
                    const uint64_t ext = std::max<uint64_t>(blob_bytes * (size_t) kWorkers / 2, 4ull << 20);
                    const int use_fd = mir && mir->serves(off, blob_bytes, ext) ? mir->fd() : fd;
                    if (!platform::pread_all(use_fd, dst_base + (size_t) j.q * stride, blob_bytes, off) &&
                        (use_fd == fd ||
                         !platform::pread_all(fd, dst_base + (size_t) j.q * stride, blob_bytes, off))) {
                        fail_e.store(j.e, std::memory_order_relaxed);
                    }
                }
                {
                    std::lock_guard<std::mutex> lk(mu);
                    if (--active_workers == 0) cv_done.notify_one();
                }
            }
        });
    }
}

void PromptFileReader::start(int fd_, uint64_t base_off_, size_t blob_bytes_, size_t stride_, uint8_t* dst_,
           const Job* job_list, int count, const core::MirrorFile* mir_) {
    if (count <= 0) return;
    ensure_started();
    {
        std::unique_lock<std::mutex> lk(mu);
        cv_done.wait(lk, [&]() { return active_workers == 0; });
        fd = fd_;
        base_off = base_off_;
        mir = mir_;
        blob_bytes = blob_bytes_;
        stride = stride_;
        dst_base = dst_;
        n_jobs = count;
        for (int i = 0; i < count; ++i) jobs[i] = job_list[i];
        next_job.store(0, std::memory_order_relaxed);
        fail_e.store(-1, std::memory_order_relaxed);
        active_workers = kWorkers;
        ++gen;
    }
    cv_work.notify_all();
}

bool PromptFileReader::wait(std::string& err) {
    int fe = -1;
    {
        std::unique_lock<std::mutex> lk(mu);
        cv_done.wait(lk, [&]() { return active_workers == 0; });
        if (n_jobs == 0) return true;
        fe = fail_e.load(std::memory_order_relaxed);
        n_jobs = 0;
    }
    if (fe >= 0) {
        err = "ernie55: cannot read expert " + std::to_string(fe) + " from the pack";
        return false;
    }
    return true;
}

void PromptFileReader::shutdown() {
    if (workers.empty()) return;
    {
        std::unique_lock<std::mutex> lk(mu);
        cv_done.wait(lk, [&]() { return active_workers == 0; });
        stop = true;
    }
    cv_work.notify_all();
    for (auto& w : workers)
        if (w.joinable()) w.join();
    workers.clear();
    stop = false;
}

// ---- Temporary Prompt Buffer Lifecycle (lends VRAM from ExpertTier and returns it cleanly) ----
bool ErnieSession::make_prompt_bufs(PromptBufs& b, int R, std::string& err, uint64_t* count_only) {
    namespace mmq = prefill::mmq;
    b.release();
    bool ok = true;
    auto alloc_bytes = [&](size_t bytes) -> void* {
        const size_t n = std::max<size_t>(bytes, 16);
        if (count_only) {
            *count_only += (n + (2ull << 20) - 1) / (2ull << 20) * (2ull << 20);
            return (void*) 1;
        }
        if (!ok) return nullptr;
        void* p = nullptr;
        if (cudaMalloc(&p, n) != cudaSuccess) { ok = false; return nullptr; }
        b.dev_owned.push_back(p);
        return p;
    };
    auto alloc_f = [&](size_t n) { return (float*) alloc_bytes(n * sizeof(float)); };
    auto alloc_i = [&](size_t n) { return (int32_t*) alloc_bytes(n * sizeof(int32_t)); };
    auto pin_i = [&](size_t n) -> int32_t* {
        if (count_only) return (int32_t*) 1;
        if (!ok) return nullptr;
        void* p = nullptr;
        if (cudaMallocHost(&p, std::max<size_t>(n * sizeof(int32_t), 16)) != cudaSuccess) { ok = false; return nullptr; }
        b.host_owned.push_back(p);
        return (int32_t*) p;
    };

    const int H = g_.n_embd, K = g_.n_used, L = g_.n_latent, F = g_.n_ff_exp;
    b.rows = R;
    if (R > kAttRows) {
        b.own_row_bufs = true;
        b.pos = alloc_i(R);
        b.res_a = alloc_f((size_t) R * kHcMult * H);
        b.res_b = b.res_a;   // mhc_post_kernel is in-place safe (loads all 4 streams into registers before write)
        b.x_in = alloc_f((size_t) R * H);
        b.x_norm = alloc_f((size_t) R * H);
        b.sub_out = alloc_f((size_t) R * H);
        b.mhc_ws = alloc_f(mhc_workspace_bytes(R) / sizeof(float));
        b.mhc_coef = alloc_f((size_t) R * kHcCoef);
        b.ff_g = alloc_f((size_t) R * std::max(F, 2 * g_.n_expert));
        b.ff_u = alloc_f((size_t) R * std::max(F, L));
        // Disjoint-lifetime aliases (strictly serialized on stream_, cuts VRAM ~40% so R=4096/8192 fit in partial lend)
        b.ff_h = b.ff_g;        // situ_glu_f32 is in-place safe
        b.rlogits = b.ff_g;     // router completes before sg writes ff_g
        b.x_lat = b.x_in;       // x_in dead after rms_norm_rows (H >= L); x_lat dead after moe_prompt
        b.lat_sum = b.ff_g;     // ff_g/ff_h dead after sd; lat_sum written at end of moe_prompt
        b.lat_norm = b.ff_u;    // ff_u dead after situ_glu; lat_norm written after moe_prompt
        b.routed_out = b.x_in;  // x_lat dead after moe_prompt; routed_out written by lu
        b.exp_ids = alloc_i((size_t) R * K);
        b.exp_w = alloc_f((size_t) R * K);
    } else {
        b.own_row_bufs = false;
        b.pos = d_pos_; b.res_a = d_res_a_; b.res_b = d_res_b_; b.x_in = d_x_in_;
        b.x_norm = d_x_norm_; b.sub_out = d_sub_out_; b.mhc_ws = d_mhc_ws_; b.mhc_coef = d_mhc_coef_;
        b.ff_g = d_ff_g_; b.ff_u = d_ff_u_; b.ff_h = d_ff_h_;
        b.rlogits = d_rlogits_; b.exp_ids = d_exp_ids_; b.exp_w = d_exp_w_;
        b.x_lat = d_x_lat_; b.lat_sum = d_lat_sum_; b.lat_norm = d_lat_norm_; b.routed_out = d_routed_out_;
    }

    if (R > kMaxDecodeWindow) b.router_w = alloc_f((size_t) 2 * g_.n_expert * H);
    b.pair_rows = alloc_f((size_t) R * K * L);
    b.pair_map = alloc_i((size_t) R * K);
    b.pair_ident = alloc_i((size_t) R * K + kMmqTile);
    b.h_pair_map = pin_i((size_t) R * K);
    b.h_ids = pin_i((size_t) R * K);
    b.h_launch_tok = pin_i((size_t) R * K);
    // The provable worst case for the pre-packed bounds tables, which the ringed and the staged launch path share:
    // a path's launches walk <= n_expert expert slices plus one slice per kLaunchRows of its rows (<= R * K /
    // kLaunchRows extra), and each launch writes 1 + (the slices it covers) entries, so <= 2 * (n_expert +
    // R * K / kLaunchRows + 1) per path.  Twice that, plus slack (a few KiB of pinned memory), holds both at once.
    b.h_launch_bounds_cap = 4 * (size_t) g_.n_expert + 4 * ((size_t) R * K / kLaunchRows + 1) + 16;
    b.h_launch_bounds = pin_i(b.h_launch_bounds_cap);
    const bool all_stq = m_.all_stq_layers();
    const bool has_pair1 = m_.has_stq_pair1();
    const bool all_pair1 = m_.all_stq_pair1();
    const bool need_exl3_dq = m_.has_stq_layers() && !all_pair1;
    const core::ExpertTier* tier_cur = m_.shared_tier(card_).tier.get();
    const bool has_peer =
        !split_ && (tier_cur ? (tier_cur->peer() != nullptr)
                             : (m_.flags().gpus.cards.size() > 1 && !m_.flags().gpus.diag_same));
    b.gu = (all_stq && !need_exl3_dq)
               ? nullptr
               : alloc_f((size_t) (all_stq ? kStqChunkRows : kLaunchRows) * 2 * F);
    b.h = all_stq ? nullptr : alloc_f((size_t) kLaunchRows * F);
    const size_t stq_x_b = need_exl3_dq ? (size_t) kStqChunkRows * (size_t) L * sizeof(uint16_t) : 0;
    const size_t stq_h_b = need_exl3_dq ? (size_t) kStqChunkRows * (size_t) F * sizeof(uint16_t) : 0;
    b.xq1 = alloc_bytes(std::max(mmq::q8_bytes(std::max(kLaunchRows, R), std::max(L, H)), stq_x_b));
    b.xq2 = alloc_bytes(std::max(mmq::q8_bytes(std::max(kLaunchRows, R), std::max(F, L)), stq_h_b));
    b.xq_lat = all_stq ? nullptr : alloc_bytes(mmq::q8_bytes(R, L));

    b.kvb_f16 = (uint16_t*) alloc_bytes((size_t) g_.mla_heads * (size_t) (g_.mla_qk_nope + g_.mla_v_dim) *
                                        (size_t) g_.mla_kv_lora * sizeof(uint16_t));
    b.q_nope_f16 = (uint16_t*) alloc_bytes((size_t) g_.mla_heads * (size_t) kAttRows *
                                           (size_t) g_.mla_qk_nope * sizeof(uint16_t));
    b.o_lat_f16 = (uint16_t*) alloc_bytes((size_t) g_.mla_heads * (size_t) kAttRows *
                                          (size_t) g_.mla_kv_lora * sizeof(uint16_t));
    b.idx_q_bf16 = (uint16_t*) alloc_bytes((size_t) kAttRows * (size_t) g_.idx_heads * (size_t) g_.idx_dim *
                                           sizeof(uint16_t));
    b.idx_k_bf16 = (uint16_t*) alloc_bytes((size_t) kIdxKeyTile * (size_t) g_.idx_dim * sizeof(uint16_t));
    b.idx_dots = alloc_f((size_t) kMaxDecodeWindow * (size_t) g_.idx_heads * (size_t) kIdxKeyTile);
    b.oa_bounds = alloc_i((size_t) g_.hca_o_groups + 1);
    b.oa_ids = alloc_i((size_t) g_.hca_o_groups * (size_t) kAttRows);
    b.oa_cached_A = -1;

    const size_t stage_cap = all_stq ? 1u : (size_t) kStageExperts;
    for (int i = 0; i < 2; ++i) {
        b.stage[i].blobs = (uint8_t*) alloc_bytes(stage_cap * stride_);
        b.stage[i].tok = alloc_i(kLaunchRows);
        b.stage[i].bounds = alloc_i(kStageExperts + 1);
    }

    if (m_.has_stq_layers()) {
        auto pin_bytes = [&](size_t bytes) -> void* {
            if (count_only) return (void*) 1;
            if (!ok) return nullptr;
            void* p = nullptr;
            if (cudaMallocHost(&p, std::max<size_t>(bytes, 16)) != cudaSuccess) { ok = false; return nullptr; }
            b.host_owned.push_back(p);
            return p;
        };
        for (int i = 0; i < 2; ++i) b.stq_stage_host[i] = (uint8_t*) pin_bytes(stride_);
        if (need_exl3_dq || has_peer)
            b.stq_x_f16 = (uint16_t*) alloc_bytes((size_t) R * (size_t) L * sizeof(uint16_t));
        if (has_pair1) {
            b.stq_pair1_cap_rows = 1024;
            b.stq_pair1_max_group = prefill::stq::kMaxGroup;
            b.stq_pair1_scr =
                alloc_bytes(prefill::stq::scratch_bytes(b.stq_pair1_cap_rows, b.stq_pair1_max_group, L, F));
        }
        if (need_exl3_dq) {
            const size_t dq_gu_b = (size_t) 2 * (size_t) F * (size_t) L * sizeof(uint16_t);
            const size_t dq_dn_b = (size_t) L * (size_t) F * sizeof(uint16_t);
            for (int i = 0; i < 2; ++i) {
                b.stq_dq_gu[i] = (uint16_t*) alloc_bytes(dq_gu_b);
                b.stq_dq_dn[i] = (uint16_t*) alloc_bytes(dq_dn_b);
            }
            b.stq_fused_scr = alloc_bytes(kernels::exl3_expert_scratch_bytes(kStqFusedRows, L, F));
            const size_t fplan_b = (size_t) 2 * (size_t) g_.n_expert * sizeof(StqFusedPlan);
            b.stq_fused_plan = (StqFusedPlan*) alloc_bytes(fplan_b);
            b.h_stq_fused_plan = (StqFusedPlan*) pin_bytes(fplan_b);
        }
    }

    if (count_only) {
        b.dev_owned.clear();
        b.host_owned.clear();
        b.ready = false;
        return true;
    }
    if (ok) {
        for (int i = 0; i < 2; ++i) {
            if (cudaEventCreateWithFlags(&b.stage[i].copied, cudaEventDisableTiming) != cudaSuccess ||
                cudaEventCreateWithFlags(&b.stage[i].done, cudaEventDisableTiming) != cudaSuccess) {
                ok = false;
                break;
            }
            cudaEventRecord(b.stage[i].copied, copy_stream_);
            cudaEventRecord(b.stage[i].done, stream_);
        }
        if (ok && need_exl3_dq) {
            if (cudaStreamCreateWithFlags(&b.stq_dq_stream, cudaStreamNonBlocking) != cudaSuccess) ok = false;
            for (int i = 0; ok && i < 2; ++i) {
                if (cudaEventCreateWithFlags(&b.stq_dq_done[i], cudaEventDisableTiming) != cudaSuccess ||
                    cudaEventCreateWithFlags(&b.stq_dq_free[i], cudaEventDisableTiming) != cudaSuccess ||
                    cudaEventCreateWithFlags(&b.stq_h_done[i], cudaEventDisableTiming) != cudaSuccess) {
                    ok = false;
                    break;
                }
                cudaEventRecord(b.stq_dq_free[i], stream_);
                cudaEventRecord(b.stq_h_done[i], stream_);
            }
        }
        if (ok && (cudaEventCreateWithFlags(&b.ev_route, cudaEventDisableTiming) != cudaSuccess ||
                   cudaEventCreateWithFlags(&b.ev_ids, cudaEventDisableTiming) != cudaSuccess ||
                   cudaEventCreateWithFlags(&b.ev_xlat, cudaEventDisableTiming) != cudaSuccess ||
                   cudaEventCreateWithFlags(&b.ev_map, cudaEventDisableTiming) != cudaSuccess)) {
            ok = false;
        }
        if (ok) cudaEventRecord(b.ev_map, stream_);
    }
    if (!ok) {
        b.release();
        cudaGetLastError();
        err = "out of device memory for prompt chunk R=" + std::to_string(R);
        return false;
    }
    mmq::iota(b.pair_ident, (int64_t) R * K + kMmqTile, stream_);
    b.ready = true;
    return true;
}

// The provable capacity of the pinned launch-bounds table (see make_prompt_bufs): one launch writes 1 + nb
// entries at bnd_cur, and exceeding that bound would overrun the table, so the chunk fails instead of it.
bool ErnieSession::bounds_fit(const PromptBufs& b, int32_t bnd_cur, int nb, std::string& err) {
    if ((size_t) bnd_cur + (size_t) (nb + 1) <= b.h_launch_bounds_cap) return true;
    assert(false);
    err = "ernie55: prompt launch bounds overflow (" + std::to_string((long long) bnd_cur) + " + " +
          std::to_string(nb + 1) + " of " + std::to_string((long long) b.h_launch_bounds_cap) + ")";
    return false;
}

// Temporary PeerShare helpers borrowing the idle partner card during --gpu-mode split prompts (closed in
// release_prompt before tier->reclaim so decode keeps 100% of VRAM).
prefill::PeerShare* ErnieSession::active_share(int moe_l, core::ExpertTier* tier) const {
    if (tier)
        if (prefill::PeerShare* s = tier->share_for(moe_l)) return s;
    return split_ ? split_share_[(size_t) card_].get() : nullptr;
}

int ErnieSession::share_peer_take(int moe_l, core::ExpertTier* tier, const std::vector<int64_t>& ram_rows,
                    int64_t main_rows, double main_bytes, int64_t peer_rows) const {
    if (tier && tier->share_for(moe_l))
        return tier->peer_take(moe_l, ram_rows, main_rows, main_bytes, peer_rows, /*tokens=*/0, 0.0);
    if (!split_ || !split_share_[(size_t) card_]) return 0;
    const ExpertLayer& el = m_.pack().experts[(size_t) (moe_l + m_.tier_lo(card_))];
    const prefill::ShareRates& r = split_share_rates_[(size_t) card_];
    const double in_row = (double) (prefill::mmq::q8_bytes(2, g_.n_latent) - prefill::mmq::q8_bytes(1, g_.n_latent));
    const double out_row = 4.0 * (double) g_.n_latent;
    return prefill::peer_take(r, ram_rows, main_rows, main_bytes, peer_rows, (double) el.blob_bytes, in_row, out_row, 0.0);
}

void ErnieSession::open_split_shares(int total) {
    if (m_.all_stq_layers() || !split_ || same_dev_ || total < kMinSplitShareTokens) return;
    const double macs = 3.0 * (double) g_.n_latent * (double) g_.n_ff_exp;
    const core::DeviceRates r[2] = {core::device_rates(m_.card_device(0)), core::device_rates(m_.card_device(1))};
    for (int c = 0; c < 2; ++c) {
        const core::DeviceRates &rm = r[c], &rp = r[1 - c];
        split_share_rates_[c].link0 = rm.link_bytes;
        split_share_rates_[c].link1 = rp.link_bytes;
        split_share_rates_[c].rows0 = rm.sm_hz * prefill::kMmqMacsPerSmCycle / macs;
        split_share_rates_[c].rows1 = rp.sm_hz * prefill::kMmqMacsPerSmCycle / macs;
        split_share_rates_[c].sm_hz0 = rm.sm_hz;
    }
    const int cap_tok = std::min(std::max(total, kMaxDecodeWindow), prompt_rows_ > 0 ? prompt_rows_ : kMaxPromptChunk);
    const auto try_open = [&](int c, int lrows, int bufs) -> bool {
        prefill::PeerShare::Dims d;
        d.n_embd = g_.n_latent;
        d.n_ff = g_.n_ff_exp;
        d.launch_experts = 6;
        d.launch_rows = lrows;
        d.stage_bufs = bufs;
        d.bufs = bufs;
        d.group_bytes = stride_ * (size_t) d.launch_experts;
        d.act_bytes = prefill::mmq::q8_bytes(cap_tok, g_.n_latent);
        d.max_tokens = cap_tok;
        d.max_rows = (int64_t) cap_tok * g_.n_used;
        d.n_expert = g_.n_expert;
        auto sh = std::make_unique<prefill::PeerShare>();
        std::string ignore;
        if (!sh->open(m_.card_device(c), m_.card_device(1 - c), d, ignore)) return false;
        split_share_[(size_t) c] = std::move(sh);
        return true;
    };
    for (int c = 0; c < 2; ++c) {
        if (!try_open(c, 2048, 3)) (void) try_open(c, 1024, 2);
    }
    if (split_share_[0] || split_share_[1])
        basalt::log::info("basalt ernie55", "split prompt PeerShare: card 0->1 %s, card 1->0 %s (up to %d tokens)",
                          split_share_[0] ? "active" : "off", split_share_[1] ? "active" : "off", cap_tok);
}

void ErnieSession::close_split_shares() {
    split_share_[0].reset();
    split_share_[1].reset();
}

StqPeerPrefill* ErnieSession::stq_peer_for(int moe_l) const {
    if (split_ || stq_peers_.empty()) return nullptr;
    core::ExpertTier* tier = m_.shared_tier(0).tier.get();
    if (!tier) return nullptr;
    core::PeerExperts* p = tier->peer_for(moe_l);
    if (!p) return nullptr;
    const auto& peers = tier->peers();
    for (size_t c = 0; c < peers.size() && c < stq_peers_.size(); ++c)
        if (peers[c].get() == p) return stq_peers_[c].get();
    return nullptr;
}

void ErnieSession::open_stq_peers(int total) {
    (void) total;
    if (!m_.has_stq_layers() || split_ || prompt_rows_ < 64) return;
    core::ExpertTier* tier = m_.shared_tier(0).tier.get();
    if (!tier || !tier->peer() || !stq_peers_.empty()) return;
    const int cap_tok = prompt_rows_;
    uint64_t max_blob = 0;
    for (const ExpertLayer& e : m_.pack().experts) {
        if (!e.present || !layer_is_exl3(e)) continue;
        for (int i = 0; i < g_.n_expert; ++i) max_blob = std::max<uint64_t>(max_blob, e.blob_size(i));
    }
    stq_peers_.resize(tier->peers().size());
    for (size_t c = 0; c < tier->peers().size(); ++c) {
        StqPeerPrefill::Dims dims;
        dims.main_device = m_.card_device(0);
        dims.peer_device = tier->peers()[c]->device();
        dims.n_embd = g_.n_latent;
        dims.n_ff = g_.n_ff_exp;
        dims.max_tokens = cap_tok;
        dims.max_rows = (int64_t) cap_tok * g_.n_used;
        dims.max_blob_bytes = max_blob;
        dims.peer_reserve_bytes = tier->peer_reserve_bytes(c);
        dims.pair1_only = m_.all_stq_pair1();
        auto sp = std::make_unique<StqPeerPrefill>();
        std::string pe;
        if (!sp->open(dims, pe)) {
            basalt::log::warn("basalt ernie55",
                              "peer STQ prefill unavailable on card %d (%s): the main card stages those experts",
                              dims.peer_device, pe.c_str());
            continue;
        }
        stq_peers_[c] = std::move(sp);
    }
}

void ErnieSession::close_stq_peers() {
    for (auto& p : stq_peers_)
        if (p) p->close();
    stq_peers_.clear();
}

// A prompt chunk every card of the split can run: each opens its own buffers beside its tier, or none runs the
// MMQ path at all. prompt_rows_ is the width all of them hold (the same doubling plan usually gives them all one).
bool ErnieSession::open_prompt(int total, std::string& err) {
    int rows = 0;
    bool share_room_ok = !m_.all_stq_layers() && split_ && !same_dev_ && total >= kMinSplitShareTokens;
    for (int c = 0; c < nc_; ++c) {
        ToCard there{*this, c};
        if (!big_.ready && !open_prompt_card(total, err)) {
            release_prompt();
            return false;
        }
        rows = rows == 0 ? big_.rows : std::min(rows, big_.rows);
        if (share_room_ok) {
            size_t free_b = 0, total_b = 0;
            if (basalt::core::gpu_mem_info(&free_b, &total_b) != cudaSuccess || free_b < kMmqHeadroom + kSplitShareRoom)
                share_room_ok = false;
        }
    }
    prompt_rows_ = rows;
    if (share_room_ok && !split_share_[0] && !split_share_[1]) open_split_shares(total);
    if (m_.has_stq_layers() && !split_) open_stq_peers(total);
    return true;
}

bool ErnieSession::open_prompt_card(int total, std::string& err) {
    if (big_.ready) return true;
    cudaStreamSynchronize(stream_);
    core::ExpertTier* tier = m_.shared_tier(card_).tier.get();

    // Pre-load MMQ MXFP4 (when used) & Q8_0 modules before any async copy stream starts
    if (!m_.all_stq_layers()) {
        if (loaded_mmq_.insert({kTypeMXFP4, 2 * g_.n_ff_exp}).second) prefill::mmq::load(kTypeMXFP4, 2 * g_.n_ff_exp);
        if (loaded_mmq_.insert({kTypeMXFP4, g_.n_latent}).second) prefill::mmq::load(kTypeMXFP4, g_.n_latent);
    }
    if (loaded_mmq_.insert({kTypeQ8_0, g_.n_ff_exp}).second) prefill::mmq::load(kTypeQ8_0, g_.n_ff_exp);
    if (loaded_mmq_.insert({kTypeQ8_0, g_.n_latent}).second) prefill::mmq::load(kTypeQ8_0, g_.n_latent);
    if (loaded_mmq_.insert({kTypeQ8_0, g_.n_embd}).second) prefill::mmq::load(kTypeQ8_0, g_.n_embd);
    if (loaded_mmq_.insert({kTypeQ8_0, g_.hca_o_lora}).second) prefill::mmq::load(kTypeQ8_0, g_.hca_o_lora);
    if (loaded_mmq_.insert({kTypeQ8_0, g_.hca_head_dim}).second) prefill::mmq::load(kTypeQ8_0, g_.hca_head_dim);
    if (loaded_mmq_.insert({kTypeQ8_0, g_.hca_o_groups * g_.hca_o_lora}).second)
        prefill::mmq::load(kTypeQ8_0, g_.hca_o_groups * g_.hca_o_lora);

    // the promotions queued by the decode windows land first: until then an evicted home has neither its slot nor
    // its RAM place, and the prompt reads the places
    if (tier) tier->settle();

    int want = kMaxDecodeWindow * 2;
    if (m_.flags().diag_rows > 0) {
        want = std::clamp(m_.flags().diag_rows, kMaxDecodeWindow * 2, kMaxPromptChunk);
    } else {
        while (want < total && want < kMaxPromptChunk) want *= 2;
        want = std::min(want, kMaxPromptChunk);
        // Cap `want` to what fits in free VRAM plus this card's lendable tier slots so a wide prompt on a tight
        // card stays in partial lend at the largest width that fits instead of falling through to lend_all().
        // Never halve `want` (e.g. 32K -> 16K) just to fit optional split PeerShare staging: one 32K expert sweep
        // beats two 16K sweeps with PeerShare.
        size_t free_b = 0, total_b = 0;
        if (basalt::core::gpu_mem_info(&free_b, &total_b) == cudaSuccess) {
            const uint64_t floor_b = tier ? tier->free_floor() : 0;
            uint64_t room = (uint64_t) free_b > floor_b ? (uint64_t) free_b - floor_b : 0;
            const int cur_dev = m_.card_device(card_);
            if (tier)
                for (const core::ExpertTier::CardSlots& cs : tier->slots_by_card())
                    if (cs.device == cur_dev) room += cs.bytes;
            while (want > kMaxDecodeWindow * 2) {
                PromptBufs probe;
                uint64_t need = 0;
                std::string pe;
                make_prompt_bufs(probe, want, pe, &need);
                if (need + kMmqHeadroom <= room) break;
                want /= 2;
            }
        }
    }

    t_prompt_moe_ms_ = 0;
    t_prompt_peer_wait_ms_ = 0;
    t_ring_ms_ = 0.0;
    n_prompt_dev_ = n_prompt_bus_ = n_prompt_peer_ = n_prompt_cpu_ = n_prompt_file_ = n_prompt_ring_ = 0;
    n_prompt_peer_rows_ = n_prompt_cpu_rows_ = 0;

    // First try bounded partial lend, which leaves GPU 0's hottest decode experts on the card. A chunk wide enough
    // to route to (almost) every expert asks for its ring first and for `want` without the ring second: the ring
    // only pays off at that width (its bytes are 2 * cap expert blobs, and a narrower chunk reloads each layer's
    // experts either way), so a long prompt that does not fit goes to lend_all() whole rather than to a chunk
    // whose MoE PCIe reloads are no longer amortized. A shorter chunk keeps its halving shrink instead.
    if (tier && tier->partial_lend()) {
        struct Try {
            int r;
            uint64_t ring;    ///< ring bytes to leave room for beside the chunk
            uint64_t share;   ///< optional split PeerShare headroom beside the chunk
        };
        std::vector<Try> tries;
        const bool use_ring = !m_.all_stq_layers() && !split_ && total >= kRingRows && want >= kRingRows;
        uint64_t want_need = 0;
        if (use_ring) {
            PromptBufs probe;
            std::string pe;
            make_prompt_bufs(probe, want, pe, &want_need);
        }
        const int rcap = use_ring ? ring_target_cap(want_need + kMmqHeadroom) : 0;
        const uint64_t ring_need = rcap > 0 ? expert_ring_bytes(rcap) : 0;
        const uint64_t share_room =
            (!m_.all_stq_layers() && split_ && !same_dev_ && total >= kMinSplitShareTokens) ? kSplitShareRoom : 0;
        if (share_room > 0) {
            // Prefer full `want` with PeerShare, then full `want` without PeerShare before ever halving `want`.
            tries.push_back({want, 0, share_room});
            tries.push_back({want, 0, 0});
            for (int R = want / 2; R >= kMaxDecodeWindow * 2; R /= 2) {
                tries.push_back({R, 0, share_room});
                tries.push_back({R, 0, 0});
            }
        } else {
            tries.push_back({want, ring_need, 0});
            if (ring_need > 0) tries.push_back({want, 0, 0});   // the ring is what a long chunk pays for, R is not
            else
                for (int R = want / 2; R >= kMaxDecodeWindow * 2; R /= 2) tries.push_back({R, 0, 0});
        }
        for (const Try& t : tries) {
            PromptBufs probe;
            uint64_t need = 0;
            std::string pe;
            make_prompt_bufs(probe, t.r, pe, &need);
            if (!tier->lend(need + t.ring + kMmqHeadroom + t.share)) {
                if (m_.flags().diag_rows > 0 && t.ring == 0 && t.share == 0) break;   // --diag-rows tests exactly the width it asked for
                continue;
            }
            // From the byte lend() gives up, `lent_` says the tier owns VRAM again: every way out of this function
            // (and release_prompt) then runs tier->reclaim(), so nothing a lend took can stay unmapped.
            lent_ = true;
            if (make_prompt_bufs(big_, t.r, pe)) {
                // MMQ allocates its stream-k buffers on its first launches: a chunk that left the card no room
                // for them ended the engine
                size_t free_b = 0, total_b = 0;
                if (basalt::core::gpu_mem_info(&free_b, &total_b) == cudaSuccess && free_b >= kMmqHeadroom) {
                    open_prompt_ring(total, t.r);
                    return true;
                }
                big_.release();
            }
            break;   // a partial lend has given all it may give: only lend_all() below can top that up
        }
    }
    if (tier) {
        tier->lend_all();
        lent_ = true;
    }
    for (int R = want; R >= kMaxDecodeWindow * 2; R /= 2) {
        if (make_prompt_bufs(big_, R, err)) {
            // MMQ allocates its stream-k buffers on its first launches: a chunk that left the card no room for
            // them ended the engine
            size_t free_b = 0, total_b = 0;
            if (basalt::core::gpu_mem_info(&free_b, &total_b) == cudaSuccess && free_b >= kMmqHeadroom) {
                open_prompt_ring(total, R);
                return true;
            }
            big_.release();
            err = "no room for MMQ beside the prompt chunk R=" + std::to_string(R);
        }
        if (m_.flags().diag_rows > 0) break;
    }
    if (tier && lent_) {
        std::string e;
        tier->reclaim(e, true);
        tier->grow();
        lent_ = false;
    }
    return false;
}

// The packed prefill expert ring beside the chunk's own buffers (long chunks only). Non-fatal: with no room for
// it every layer's experts keep staging through stage_[2] as before.
void ErnieSession::open_prompt_ring(int total, int R) {
    if (m_.all_stq_layers() || split_ || ring_ || total < kRingRows || R < kRingRows || !m_.shared_tier(card_).tier)
        return;
    const int cap = ring_target_cap();
    if (cap <= 0) return;
    if (!ring_open(cap, /*allow_shrink=*/true)) cudaGetLastError();
}

void ErnieSession::release_prompt() {
    const int rows = prompt_rows_;
    prompt_rows_ = 0;
    for (int c = 0; c < nc_; ++c) {
        ToCard there{*this, c};
        if (stream_) cudaStreamSynchronize(stream_);
    }
    close_split_shares();   // free partner-card PeerShare buffers before tier->reclaim() so decode gets 100% VRAM
    close_stq_peers();
    for (int c = 0; c < nc_; ++c) {
        ToCard there{*this, c};
        release_prompt_card();
    }
    if (rows > 0 && t_prompt_moe_ms_ > 0.0) {
        const std::string ring_w =
            n_prompt_ring_ > 0 || t_ring_ms_.load() > 0.0
                ? " ring=" + std::to_string((long long) n_prompt_ring_) + "(" +
                      std::to_string((long long) t_ring_ms_.load()) + "ms)"
                : "";
        basalt::log::info("basalt ernie55",
                          "prompt MMQ (R=%d): moe=%.0fms (peer_wait=%.0fms), experts dev=%lld bus=%lld file=%lld "
                          "peer=%lld(%lld rows) cpu=%lld(%lld rows)%s",
                          rows, t_prompt_moe_ms_, t_prompt_peer_wait_ms_,
                          (long long) n_prompt_dev_, (long long) n_prompt_bus_, (long long) n_prompt_file_,
                          (long long) n_prompt_peer_, (long long) n_prompt_peer_rows_,
                          (long long) n_prompt_cpu_, (long long) n_prompt_cpu_rows_, ring_w.c_str());
    }
}

// One card's prompt buffers, its ring and its tier's lend.
void ErnieSession::release_prompt_card() {
    if (!big_.ready) {
        ring_close();   // belt and braces: a ring only ever opens beside a ready prompt chunk
        return;
    }
    cudaStreamSynchronize(stream_);
    cudaStreamSynchronize(copy_stream_);
    if (big_.stq_dq_stream) cudaStreamSynchronize(big_.stq_dq_stream);
    ring_close();
    big_.release();
    if (core::ExpertTier* tier = m_.shared_tier(card_).tier.get(); tier && lent_) {
        std::string e;
        if (!tier->reclaim(e, /*restore_lent=*/true))
            basalt::log::warn("basalt ernie55", "expert tier reclaim: %s", e.c_str());
        tier->grow();
    }
    lent_ = false;
}

}  // namespace basalt::models::ernie55
