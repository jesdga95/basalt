// src/models/deepseek41/prefill_ffn_stq.cpp - PrefillFfnImpl routed_stq, the STQ/EXL3 routed path.
#include "models/deepseek41/prefill_ffn_internal.hpp"

#include <cstdlib>

namespace basalt::models::deepseek41 {

bool PrefillFfnImpl::acquire_bank(size_t bank, std::string& err) {
    auto& fence = file_free_[bank];
    const auto rc = fence ? cudaEventSynchronize(fence) : cudaEventCreateWithFlags(&fence, cudaEventDisableTiming);
    if (rc == cudaSuccess) return true;
    err = std::string("deepseek41: STQ prompt staging: ") + cudaGetErrorString(rc);
    return false;
}

const uint8_t* PrefillFfnImpl::file_request(int il, int expert, size_t index, std::vector<core::FileReads::Blob>& reads) {
    const auto& range = m_.pack().experts_range;
    const auto& el = m_.pack().experts[(size_t) il];
    const auto span = prefillp::file_span(range.offset, range.bytes, range.offset + el.blob_offset(expert),
                                        el.blob_size(expert), platform::DirectFile::alignment());
    auto* dst = m_.prompt_host().ring + index * file_stride_;
    reads.push_back({span.offset, span.bytes, dst});
    return dst + span.skip;
}

bool PrefillFfnImpl::prime_files(int il, int rows, std::string& err) {
    if (rows < prefillp::kShortPrompt) return true;
    if (!file_stride_) return prime_iq_files(il, rows, err);
    constexpr size_t batch = prefillp::kFileBatch;
    const int tl = il - tier_lo_;
    std::vector<core::FileReads::Blob> reads;
    primed_.assign(g_.n_expert, nullptr);
    for (int r = 0; r < g_.n_expert && reads.size() < batch * (prefillp::kFileBanks - 2); ++r) {
        const int e = tier_->ranked(tl, r);
        const auto src = tier_->locate(tl, e);
        if (src.dev || src.pinned || src.peer) continue;
        if (reads.size() % batch == 0 && !acquire_bank(reads.size() / batch, err)) return false;
        primed_[e] = file_request(il, e, reads.size(), reads);
    }
    if (reads.empty()) return true;
    if (!open_reads(stq_reads_, err)) return false;
    stq_reads_.start(reads);
    return true;
}

void PrefillFfnImpl::sample_share_span(int buf) {
    if (buf < 0 || buf > 1 || !share_span_armed_[buf] || !share_start_ev_[buf] || !share_end_ev_[buf]) return;
    share_span_armed_[buf] = false;
    float ms = 0.f;
    if (cudaEventElapsedTime(&ms, share_start_ev_[buf], share_end_ev_[buf]) != cudaSuccess) {
        (void) cudaGetLastError();
        return;
    }
    if (!(ms > 0.0f)) return;
    const double s = (double) ms * 1e-3;
    share_gpu_s_ = share_gpu_s_ > 0.0 ? 0.4 * share_gpu_s_ + 0.6 * s : s;
}

// STQ / EXL3 routed experts over a prompt chunk: each active expert is dequantized to FP16 in a double-buffered
// ring on `dq_st_` (overlapping H2D copy on `copy_` and cuBLAS FP16 GEMMs + clamped SwiGLU on `st`).
bool PrefillFfnImpl::routed_stq(int il, int T, const float* x, bool x_pre_staged, const float* w, float* out,
                               cudaStream_t st, std::string& err) {
    if (!nx_tried_ && T >= prefillp::kStqAheadFrom) take_ahead();
    const int K = g_.n_used, NE = g_.n_expert, n = g_.n_embd, ff = g_.n_ff_exp;
    struct DrainReads {
        core::FileReads& io;
        ~DrainReads() { if (io.busy()) { std::string ignored; io.wait(ignored); } }
    } drain{stq_reads_};
    const ExpertLayer& el = m_.pack().experts[(size_t) il];
    const int tl = il - tier_lo_;
    const bool ed = ops_ && ops_->adapts_chunk(il, At::ExpertDown);
    // --gpu-mode peer / split: a long chunk hands the second card its own experts and/or a priced share of RAM or
    // offloadable experts; under ~64 tokens the per-layer x-copy and return cost more than parallel products save
    StqPeerPrefill* sp = (!ed && T >= 64) ? stq_peer_for(tl) : nullptr;
    if (sp && T > sp->max_tokens()) sp = nullptr;
    const bool is_split_peer = (sp != nullptr && sp == split_stq_);
    const bool can_reduce = (sp != nullptr && sp->has_reduce());
    const int buf = il & 1;
    share_span_armed_[buf] = false;
    bool share_span_started = false;
    if (share_start_ev_[buf] && share_end_ev_[buf]) {
        share_span_started = cudaEventRecord(share_start_ev_[buf], st) == cudaSuccess;
        if (!share_span_started) (void) cudaGetLastError();
    }
    int32_t* const map_h = h_map_[buf];
    int32_t* const tok_h = h_tok_[buf];
    std::vector<std::vector<int32_t>> by((size_t) NE);   // pair = t * K + slot
    bool unique_tok = true;
    for (int p = 0; p < T * K; ++p) {
        if (h_ids_[p] < 0 || h_ids_[p] >= NE) {
            err = "deepseek41: router returned a bad expert id";
            return false;
        }
        auto& v = by[(size_t) h_ids_[p]];
        if (!v.empty() && v.back() / K == p / K) unique_tok = false;
        v.push_back(p);
    }
    struct ActiveExp {
        int e = 0;
        int64_t pos = 0;
        int64_t ne = 0;
        uint64_t ebytes = 0;
        kernels::NativeExpertLayout L{};
        core::ExpertTier::Source src{};
        const uint8_t* peer_blob = nullptr;
        const uint8_t* file_blob = nullptr;
        bool early = false;
        bool peer_on_main = false;
        bool from_ram = true;
    };
    const auto is_pair1 = [&](const kernels::NativeExpertLayout& L) {
        return !ed && stq_scr_ != nullptr && stq_cap_rows_ > 0 && (n % 128 == 0) && (ff % 128 == 0) &&
               kernels::cpu::stq_pair_supported(L.gu_type) && kernels::cpu::stq_pair_supported(L.d_type);
    };
    bool any_nx = false;
    std::vector<ActiveExp> res_pair1, res_small, other, peer_list, ram_list;
    double main_bytes = 0;
    for (int e = 0; e < NE; ++e) {
        if (by[(size_t) e].empty()) continue;
        ActiveExp ae;
        ae.e = e;
        ae.ne = (int64_t) by[(size_t) e].size();
        ae.L = kernels::exl3_expert_layout(el.gu_type_of(e), el.d_type_of(e), n, ff);
        ae.ebytes = el.blob_size(e);
        if (ae.L.bytes != ae.ebytes) {
            err = "deepseek41: layer " + std::to_string(il) + " expert " + std::to_string(e) +
                  " blob size does not match STQ layout";
            return false;
        }
        if (tier_) ae.src = tier_->locate(tl, e);
        bool nx = false;   // copied ahead: read where it landed, as a staged expert is (a small one by a launch of its own)
        if (nx_layer_ == il && !ae.src.dev && nx_slot_[(size_t) e] >= 0) {
            ae.src.dev = nx_buf_ + slot_ * (size_t) nx_slot_[(size_t) e];
            any_nx = nx = true;
        }
        const bool p1 = is_pair1(ae.L);
        if (sp) {
            if (ae.src.peer) {   // the second card's own experts
                peer_list.push_back(ae);
                continue;
            }
            if (!ae.src.dev && ae.src.pinned) {   // RAM-only experts: the second card may take a priced share
                ae.from_ram = true;
                ram_list.push_back(ae);
                continue;
            }
            if (is_split_peer && ae.src.dev && ae.ne > kStqFusedRows) {
                // Split mode: main VRAM experts can also be offloaded to the idle partner GPU; prefer the pinned RAM
                // copy (uses partner's own PCIe RX without contending with main) and fall back to P2P from main VRAM.
                const uint8_t* pb = tier_ ? tier_->pinned_blob(tl, e) : nullptr;
                ae.peer_blob = pb ? pb : ae.src.dev;
                ae.peer_on_main = (pb == nullptr);
                ae.from_ram = false;
                ram_list.push_back(ae);
                continue;
            }
            if (ae.src.dev && p1) {
                res_pair1.push_back(ae);
                continue;
            }
            if (ae.src.dev && ae.ne <= kStqFusedRows && stq_v8_max_rows_ >= kStqFusedRows) {
                res_small.push_back(ae);
                continue;
            }
            if (!ae.src.dev) main_bytes += (double) ae.ebytes;   // the main card's link reads them from the file
            other.push_back(ae);
            continue;
        }
        if (ae.src.dev && !nx && p1)
            res_pair1.push_back(ae);
        else if (!ed && ae.src.dev && !nx && ae.ne <= kStqFusedRows && stq_v8_max_rows_ >= kStqFusedRows)
            res_small.push_back(ae);
        else
            other.push_back(ae);
    }
    if (nx_buf_) {
        for (int e = 0; e < NE; ++e) rows_seen_[(size_t) tl][(size_t) e] = (uint32_t) by[(size_t) e].size();
        if (AheadTimes& t = nx_times_[(il + 1) & 1]; nx_layer_ == il && t.layer == il)   // here the layer needs its copies ahead
            t.needed = cudaEventRecord(t.need, st) == cudaSuccess;
        if (any_nx) {   // the copies ahead have landed before anything reads them
            cudaStreamWaitEvent(st, nx_ready_, 0);
            if (dq_st_) cudaStreamWaitEvent(dq_st_, nx_ready_, 0);
        }
        nx_layer_ = -1;
    }
    // STQ CPU expert share: pinned-RAM active experts with few pair rows are computed by the CPU pool
    // beside Phase 2 instead of copied, dequantized and multiplied on the card. One card, no peer/split plan.
    CpuRows cpu;
    bool cpu_on = false, cpu_err = false;
    int64_t cpu_at = 0;
    std::thread cpu_thread;
    struct CpuJoin { std::thread* t = nullptr; ~CpuJoin() { if (t && t->joinable()) t->join(); } } cpu_guard;
    if (tier_ && !sp && T >= 128 && m_.prompt_host().share_rows == prefillp::kCpuShareRows &&
        prefillp::stq_cpu_share_allowed(m_.cards(), tier_->peer() != nullptr, m_.tiers().reproducible,
                                        m_.tiers().pool_workers)) {
        if (!wait_cpu_rows(err)) return false;
        prefillp::CpuPrefillRates rates;
        if (ensure_cpu_rates(il, rates)) {
            std::vector<prefillp::StqShareExpert> active;
            active.reserve(res_small.size() + other.size());
            for (const std::vector<ActiveExp>* list : {&res_small, &other})
                for (const ActiveExp& ae : *list)
                    active.push_back({ae.e, ae.ne, ae.ebytes, ae.src.dev != nullptr, ae.src.pinned != nullptr,
                                      ae.src.peer != nullptr});
            const prefillp::StqSharePlan plan = prefillp::plan_stq_cpu_share(active, by, K, T);
            if (!plan.order.empty()) {
                const PromptHost& host = m_.prompt_host();
                const double row_bytes = (double) n * sizeof(float);
                const size_t max_k = plan.order.size() == active.size() ? plan.order.size() - 1 : plan.order.size();
                const double budget_s = prefillp::stq_cpu_share_budget(share_gpu_s_);
                const int take = prefillp::stq_cpu_share_take(rates, plan.work, row_bytes, host.share_rows,
                                                              budget_s, max_k);
                if (take > 0) {
                    std::vector<int32_t> tok_row((size_t) T, -1);
                    std::vector<uint8_t> taken((size_t) NE, 0);
                    for (int i = 0; i < take; ++i) {
                        const int e = plan.order[(size_t) i];
                        cpu.add(g_, host, tier_->locate(tl, e).pinned, by[(size_t) e], tok_row, &tier_->fmt(tl, e));
                        taken[(size_t) e] = 1;
                    }
                    other.erase(std::remove_if(other.begin(), other.end(),
                                               [&](const ActiveExp& a) { return taken[(size_t) a.e] != 0; }),
                                other.end());
                    // Per-layer trace, quiet by default (diagnostics.md: BASALT_STQ_CPU_SHARE_LOG).
                    static const bool share_log = std::getenv("BASALT_STQ_CPU_SHARE_LOG") != nullptr;
                    if (share_log)
                        basalt::log::info("basalt deepseek41",
                                          "stq cpu share layer %d T=%d: take %d/%zu pinned (%zu pairs), main_rows %lld, "
                                          "main_bytes %.1f MiB, blob %.2f MiB, cpu_est %.1f ms, budget %.1f ms",
                                          il, T, take, plan.order.size(), cpu.pair.size(), (long long) plan.main_rows,
                                          plan.main_bytes / 1048576.0, plan.blob / 1048576.0,
                                          prefillp::stq_cpu_share_cost_s(rates, plan.work, take, row_bytes) * 1e3,
                                          budget_s * 1e3);
                    const PromptHost* hp = &host;
                    cpu_on = true;
                    cpu_thread = std::thread([this, tl, x, n, hp, &cpu, &cpu_err] {
                        core::OnDevice here(device_);
                        cpu_err = !hp->read_cpu_inputs(x, (size_t) n, cpu.act_tokens, ids_st_);
                        if (!cpu_err) cpu.run(*hp, tier_->fmt(tl), *tier_->pool(), /*parallel_quant=*/true);
                    });
                    cpu_guard.t = &cpu_thread;
                }
            }
        }
    }
    int32_t tok_n = 0;
    auto assign_rows = [&](std::vector<ActiveExp>& list) {
        for (ActiveExp& ae : list) {
            ae.pos = tok_n;
            for (int32_t p : by[(size_t) ae.e]) {
                map_h[(size_t) p] = tok_n;
                tok_h[tok_n++] = p / K;
            }
        }
    };
    int64_t peer_pos = 0;
    const bool use_reduce = (sp != nullptr && can_reduce && unique_tok && peer_list.empty());
    if (sp && (!ram_list.empty() || !peer_list.empty())) {
        // Pull tiny fused experts (ne <= kStqFusedRows) out of peer_list to unlock half-size FP16 x_copy
        // only when the peer uses FP16-x cuBLAS (legacy EXL3 or tight-VRAM fp16_x_only) and savings outweigh copies.
        bool peer_f16_ok = false;
        if (x_f16_ != nullptr && (need_exl3_dq_ || sp->fp16_x_only())) {
            uint64_t fused_peer_bytes = 0;
            for (const ActiveExp& ae : peer_list)
                if (ae.ne <= kStqFusedRows) fused_peer_bytes += ae.ebytes;
            const uint64_t x_f16_bytes = (uint64_t) T * (uint64_t) n * sizeof(uint16_t);
            if (fused_peer_bytes == 0) {
                peer_f16_ok = true;
            } else if (sp->fp16_x_only() || fused_peer_bytes * 2 < x_f16_bytes) {
                size_t w = 0;
                for (size_t i = 0; i < peer_list.size(); ++i) {
                    if (peer_list[i].ne <= kStqFusedRows) {
                        main_bytes += (double) peer_list[i].ebytes;
                        other.push_back(peer_list[i]);
                    } else {
                        peer_list[w++] = peer_list[i];
                    }
                }
                peer_list.resize(w);
                peer_f16_ok = true;
            }
        }
        if (const prefill::ShareRates* rates = stq_share_rates_for(tl)) {
            std::vector<ActiveExp> ram_elig;
            ram_elig.reserve(ram_list.size());
            for (const ActiveExp& ae : ram_list) {
                if (peer_f16_ok && ae.ne <= kStqFusedRows) {
                    if (ae.from_ram) main_bytes += (double) ae.ebytes;
                    other.push_back(ae);
                } else {
                    ram_elig.push_back(ae);
                }
            }
            std::sort(peer_list.begin(), peer_list.end(),
                      [](const ActiveExp& a, const ActiveExp& b) { return a.ne > b.ne; });
            if (use_reduce) {
                // With peer-side reduction, output P2P volume is fixed at [T], so offload RAM-only experts first and
                // largest-row experts first to maximize peer compute per transferred blob.
                std::sort(ram_elig.begin(), ram_elig.end(), [](const ActiveExp& a, const ActiveExp& b) {
                    if (a.from_ram != b.from_ram) return a.from_ram > b.from_ram;
                    return a.ne > b.ne;
                });
            } else {
                std::sort(ram_elig.begin(), ram_elig.end(),
                          [](const ActiveExp& a, const ActiveExp& b) { return a.ne < b.ne; });
            }

            auto exp_work = [](int64_t ne) -> double {
                return ne > kStqFusedRows ? (320.0 + 0.70 * (double) ne) : (40.0 + (double) ne);
            };
            double main_work = 0.0;
            for (const ActiveExp& ae : res_pair1) main_work += exp_work(ae.ne);
            for (const ActiveExp& ae : res_small) main_work += exp_work(ae.ne);
            for (const ActiveExp& ae : other) main_work += exp_work(ae.ne);

            std::vector<prefillp::StqPeerItem> p_items, r_items;
            p_items.reserve(peer_list.size());
            r_items.reserve(ram_elig.size());
            for (const ActiveExp& ae : peer_list) p_items.push_back({ae.ne, ae.ebytes, false});
            for (const ActiveExp& ae : ram_elig) r_items.push_back({ae.ne, ae.ebytes, ae.from_ram});

            const prefillp::StqPeerSplit split = prefillp::plan_stq_peer_split(
                rates->link0, rates->link1, rates->rows0, rates->rows1, T, n, kStqFusedRows, peer_f16_ok,
                main_work, main_bytes, p_items, r_items, use_reduce);
            if (split.pull_from_peer > 0) {
                other.insert(other.end(), peer_list.begin(),
                             peer_list.begin() + (ptrdiff_t) split.pull_from_peer);
                peer_list.erase(peer_list.begin(), peer_list.begin() + (ptrdiff_t) split.pull_from_peer);
            }
            peer_list.insert(peer_list.end(), ram_elig.begin(),
                             ram_elig.begin() + (ptrdiff_t) split.give_from_ram);
            other.insert(other.end(), ram_elig.begin() + (ptrdiff_t) split.give_from_ram, ram_elig.end());
        } else {
            other.insert(other.end(), ram_list.begin(), ram_list.end());
        }
    }
    assign_rows(res_pair1);
    assign_rows(res_small);
    assign_rows(other);
    if (cpu_on) {   // the CPU's rows follow every GPU row; the map_ upload below carries the mapping
        cpu_at = tok_n;
        for (size_t i = 0; i < cpu.pair.size(); ++i)
            map_h[(size_t) cpu.pair[i]] = (int32_t) (cpu_at + (int64_t) i);
    }
    int64_t peer_rows = 0;
    for (const ActiveExp& ae : peer_list) peer_rows += ae.ne;
    const bool reduce_out = (use_reduce && !peer_list.empty() && peer_rows > T);
    std::vector<int32_t> peer_tok, peer_pair;
    if (sp) {
        peer_pos = tok_n;
        if (reduce_out) {
            peer_tok.reserve((size_t) peer_rows);
            peer_pair.reserve((size_t) peer_rows);
            for (ActiveExp& ae : peer_list) {
                ae.pos = (int64_t) peer_tok.size();
                for (int32_t p : by[(size_t) ae.e]) {
                    map_h[(size_t) p] = -1;
                    peer_tok.push_back(p / K);
                    peer_pair.push_back(p);
                }
            }
        } else {
            assign_rows(peer_list);
        }
    }
    // Row positions were assigned above. Interleave resident products with file reads
    // without changing the map or the reduction order. Only routed experts are used.
    constexpr size_t batch = prefillp::kFileBatch, banks = prefillp::kFileBanks;
    std::vector<ActiveExp*> disk;
    size_t early = 0, reserved = 0;
    if (file_stride_) {
        auto split = std::stable_partition(other.begin(), other.end(), [](const ActiveExp& a) { return a.src.dev || a.src.pinned; });
        if (stq_reads_.busy()) {
            // Retry on demand if a speculative read failed: it may not be needed.
            std::string ignored;
            if (stq_reads_.wait(ignored)) {
                for (auto it = split; it != other.end(); ++it) {
                    it->file_blob = primed_[it->e];
                    it->early = it->file_blob != nullptr;
                    early += it->early;
                }
                if (early) {
                    reserved = banks - 2;
                    std::stable_partition(split, other.end(), [](const ActiveExp& a) { return a.early; });
                }
            }
        }
        const size_t local = split - other.begin(), files = other.size() - local;
        if (local && files > batch) {
            std::vector<ActiveExp> ordered;
            ordered.reserve(other.size());
            size_t r = 0;
            for (size_t f = 0; f < files; ++f) {
                const size_t to = local * std::min(f + batch, files) / files;
                while (r < to) ordered.push_back(other[r++]);
                ordered.push_back(other[local + f]);
            }
            other.swap(ordered);
        }
        for (auto& a : other) if (!a.src.dev && !a.src.pinned && !a.early) disk.push_back(&a);
        if (!disk.empty() && !open_reads(stq_reads_, err)) return false;
    }
    struct PromptFill {
        core::ExpertTier* tier;
        cudaStream_t stream;
        ~PromptFill() { if (tier) tier->finish_retained(stream, false); }
    } fill{nullptr, copy_};
    std::vector<uint8_t*> retained;
    if (file_stride_ && tier_ && m_.cards() == 1 && m_.sessions() == 1) {
        std::vector<int> counts(NE);
        for (int e = 0; e < NE; ++e) counts[e] = (int) by[e].size();
        fill.tier = tier_;
        const auto& host = m_.prompt_host();
        retained = tier_->retain_prompt(tl, counts, host.ring, host.slot * (size_t) host.ring_pieces, m_.batch_rows() * K);
    }
    size_t issued = 0, ready = 0, consumed = 0;
    std::vector<core::FileReads::Blob> reads;
    auto issue = [&]() {
        const size_t count = std::min(batch, disk.size() - issued);
        if (!count) return true;
        const size_t bank = (reserved + issued / batch) % banks;
        if (!acquire_bank(bank, err)) return false;
        reads.clear();
        for (size_t j = 0; j < count; ++j) {
            auto& a = *disk[issued++];
            a.file_blob = file_request(il, a.e, bank * batch + j, reads);
        }
        stq_reads_.start(reads);
        return true;
    };
    if (!issue()) return false;
    if (tok_n > 0) cudaMemcpyAsync(tok_all_, tok_h, (size_t) tok_n * 4, cudaMemcpyHostToDevice, st);
    if (T * K > 0) cudaMemcpyAsync(map_, map_h, (size_t) T * K * 4, cudaMemcpyHostToDevice, st);
    if (blas_ && cublasSetStream(blas_, st) != CUBLAS_STATUS_SUCCESS) {
        err = "deepseek41: cublasSetStream failed in STQ prefill";
        return false;
    }
    const float one = 1.0f, zero = 0.0f;
    const float limit = g_.clamp_exp[(size_t) il];
    auto* const x_f16 = (uint16_t*) xq1_;
    auto* const h_f16 = (uint16_t*) xq2_;
    const bool peer_needs_f16 = (sp != nullptr && !peer_list.empty() && (need_exl3_dq_ || sp->fp16_x_only()));
    if (x_f16_ && !x_pre_staged && ((need_exl3_dq_ && !other.empty()) || peer_needs_f16))
        cast_f32_to_f16(x, x_f16_, (int64_t) T * (int64_t) n, st);

    // The second card starts on its experts before the main card's phases queue, so its copies and products run
    // beside them; when x_f16_ was pre-staged before shared(), pass x_f16_ev_ so the peer starts during shared().
    StqPeerGuard pj;
    float* const peer_acc_dev = reduce_out ? (rows_ + (size_t) peer_pos * (size_t) n) : nullptr;
    if (sp && !peer_list.empty()) {
        std::vector<StqPeerPrefill::Expert> peer_ex;
        peer_ex.reserve(peer_list.size());
        for (const ActiveExp& ae : peer_list) {
            StqPeerPrefill::Expert pe;
            if (ae.src.peer) {
                pe.blob = ae.src.peer;
                pe.on_peer = true;
            } else if (ae.src.pinned) {
                pe.blob = ae.src.pinned;
            } else {
                pe.blob = ae.peer_blob;
                pe.on_main = ae.peer_on_main;
            }
            pe.L = ae.L;
            pe.ebytes = ae.ebytes;
            pe.tok = reduce_out ? (peer_tok.data() + ae.pos) : (tok_h + ae.pos);
            pe.pair = reduce_out ? (peer_pair.data() + ae.pos) : nullptr;
            pe.n = (int) ae.ne;
            pe.out_off = reduce_out ? 0 : (ae.pos - peer_pos);
            peer_ex.push_back(pe);
        }
        if (!sp->run(x, T, limit, peer_ex, rows_ + (size_t) peer_pos * (size_t) n, st, err,
                     peer_needs_f16 ? x_f16_ : nullptr, reduce_out ? w : nullptr, reduce_out ? T * K : 0,
                     x_pre_staged ? (void*) x_f16_ev_ : nullptr))
            return false;
        pj.sp = sp;
        pj.stream = st;
        pj.armed = true;
    }

    // Phase 1a: VRAM-resident STQ-PAIR1 experts (all row counts) via fused on-the-fly FP16 block-MMA without
    // rate-bucket splitting or FP16 weight materialization.
    basalt::prefill::stq::RunArgs stq_args;
    stq_args.n_embd = n;
    stq_args.n_ff = ff;
    stq_args.cap_rows = stq_cap_rows_;
    stq_args.max_group = stq_max_group_;
    stq_args.x = x;
    stq_args.src_ids = tok_all_;
    stq_args.dm = rows_;
    stq_args.scratch = stq_scr_;
    stq_args.swiglu_limit = limit;
    if (!res_pair1.empty()) {
        basalt::prefill::stq::Batch b;
        int64_t b_rows = 0;
        auto flush_pair1 = [&]() {
            if (b.n <= 0) return;
            basalt::prefill::stq::run(b, stq_args, st);
            b.n = 0;
            b_rows = 0;
        };
        for (const ActiveExp& ae : res_pair1) {
            const auto desc = basalt::prefill::stq::make_expert(ae.L.gu_type, ae.L.gu_type, ae.L.d_type, n, ff,
                                                                (const uint8_t*) ae.src.dev);
            for (int64_t r0 = 0; r0 < ae.ne;) {
                if (b.n >= stq_max_group_ || b_rows >= stq_cap_rows_) flush_pair1();
                const int64_t take = std::min<int64_t>(ae.ne - r0, stq_cap_rows_ - b_rows);
                b.ex[b.n] = desc;
                b.row0[b.n] = (int32_t) (ae.pos + r0);
                b.n_rows[b.n] = (int32_t) take;
                ++b.n;
                b_rows += take;
                r0 += take;
            }
        }
        flush_pair1();
    }

    // Phase 1b: batch all VRAM-resident legacy EXL3 small experts (ne <= kStqFusedRows) into chunked
    // exl3_expert_grouped_v8 launches using `gu_` as zero-extra-VRAM scratch (strictly ordered on `st` before Phase 2).
    if (!res_small.empty()) {
        const size_t vec_bytes = kernels::cpu::exl3_vec_bytes(n, ff);
        uint32_t* const h_base = h_v8_plan_ + (size_t) buf * stq_v8_plan_words_;
        uint32_t* const d_base = stq_v8_plan_ + (size_t) buf * stq_v8_plan_words_;
        size_t plan_off = 0;
        for (size_t b0 = 0; b0 < res_small.size();) {
            size_t b1 = b0;
            int64_t batch_rows = 0;
            while (b1 < res_small.size() && batch_rows + res_small[b1].ne <= stq_v8_max_rows_) {
                batch_rows += res_small[b1].ne;
                ++b1;
            }
            const int ng = (int) (b1 - b0);
            const int64_t batch_pos = res_small[b0].pos;
            std::vector<unsigned long long> ptr((size_t) ng);
            std::vector<int32_t> gstart((size_t) ng + 1);
            std::vector<uint32_t> vec_off((size_t) ng), dn_off((size_t) ng);
            std::vector<int32_t> gu_idx((size_t) ng), d_idx((size_t) ng);
            std::vector<uint8_t> gdone((size_t) ng, 0), ddone((size_t) ng, 0);
            int32_t row_cur = 0;
            for (int g = 0; g < ng; ++g) {
                const ActiveExp& ae = res_small[b0 + (size_t) g];
                ptr[(size_t) g] = (unsigned long long) ae.src.dev;
                gstart[(size_t) g] = row_cur;
                row_cur += (int32_t) ae.ne;
                vec_off[(size_t) g] = (uint32_t) (ae.L.bytes - vec_bytes);
                dn_off[(size_t) g] = (uint32_t) ae.L.down_off;
            }
            gstart[(size_t) ng] = row_cur;
            constexpr int kMaxRateBuckets = kernels::cpu::kExl3MaxRateBuckets;
            kernels::Exl3RateBucket gu_b[kMaxRateBuckets], d_b[kMaxRateBuckets];
            int n_gu = 0, n_d = 0, gpos = 0, dpos = 0;
            for (int g0 = 0; g0 < ng; ++g0) {
                if (!gdone[(size_t) g0]) {
                    if (n_gu >= kMaxRateBuckets) {
                        err = "deepseek41: too many distinct STQ gate/up rates in prefill batch";
                        return false;
                    }
                    const int t = res_small[b0 + (size_t) g0].L.gu_type;
                    const int off = gpos;
                    for (int g = g0; g < ng; ++g)
                        if (!gdone[(size_t) g] && res_small[b0 + (size_t) g].L.gu_type == t) {
                            gdone[(size_t) g] = 1;
                            gu_idx[(size_t) gpos++] = g;
                        }
                    gu_b[n_gu++] = {t, off, gpos - off, res_small[b0 + (size_t) g0].L.up_off};
                }
                if (!ddone[(size_t) g0]) {
                    if (n_d >= kMaxRateBuckets) {
                        err = "deepseek41: too many distinct STQ down rates in prefill batch";
                        return false;
                    }
                    const int t = res_small[b0 + (size_t) g0].L.d_type;
                    const int off = dpos;
                    for (int g = g0; g < ng; ++g)
                        if (!ddone[(size_t) g] && res_small[b0 + (size_t) g].L.d_type == t) {
                            ddone[(size_t) g] = 1;
                            d_idx[(size_t) dpos++] = g;
                        }
                    d_b[n_d++] = {t, off, dpos - off, 0};
                }
            }
            // Layout: [ptr(2*ng) | gstart(ng+1) | ng(1) | vec_off(ng) | dn_off(ng) | gu_idx(ng) | d_idx(ng)]
            const size_t off_start = 2 * (size_t) ng;
            const size_t off_ng = off_start + (size_t) ng + 1;
            const size_t off_vec = off_ng + 1;
            const size_t off_dn = off_vec + (size_t) ng;
            const size_t off_gui = off_dn + (size_t) ng;
            const size_t off_di = off_gui + (size_t) ng;
            const size_t total_words = off_di + (size_t) ng;
            uint32_t* const hp = h_base + plan_off;
            uint32_t* const dp = d_base + plan_off;
            std::memcpy(hp, ptr.data(), (size_t) ng * sizeof(unsigned long long));
            std::memcpy(hp + off_start, gstart.data(), ((size_t) ng + 1) * sizeof(int32_t));
            hp[off_ng] = (uint32_t) ng;
            std::memcpy(hp + off_vec, vec_off.data(), (size_t) ng * sizeof(uint32_t));
            std::memcpy(hp + off_dn, dn_off.data(), (size_t) ng * sizeof(uint32_t));
            std::memcpy(hp + off_gui, gu_idx.data(), (size_t) ng * sizeof(int32_t));
            std::memcpy(hp + off_di, d_idx.data(), (size_t) ng * sizeof(int32_t));
            cudaMemcpyAsync(dp, hp, total_words * sizeof(uint32_t), cudaMemcpyHostToDevice, st);
            kernels::exl3_expert_grouped_v8(n, ff, (const unsigned long long*) dp,
                                            (const int32_t*) (dp + off_start), (const int32_t*) (dp + off_ng),
                                            ident_ + batch_pos, tok_all_ + batch_pos, dp + off_vec, dp + off_dn,
                                            (const int32_t*) (dp + off_gui), gu_b, n_gu,
                                            (const int32_t*) (dp + off_di), d_b, n_d, batch_rows, x, gu_, rows_, st,
                                            limit);
            plan_off = (plan_off + total_words + 1) & ~size_t(1);
            b0 = b1;
        }
    }

    // Phase 2: non-resident small experts (staged fused) and all large experts (double-buffered FP16 dequant + GEMM).
    for (size_t i = 0; i < other.size(); ++i) {
        const ActiveExp& ae = other[i];
        const int e = ae.e;
        const int64_t pos = ae.pos;
        const int64_t ne = ae.ne;
        const kernels::NativeExpertLayout& L = ae.L;
        const uint64_t ebytes = ae.ebytes;
        const core::ExpertTier::Source& src = ae.src;
        const void* blob_dev = nullptr;
        Stage* staged = nullptr;
        if (src.dev) {
            blob_dev = src.dev;
        } else {
            if (!retained.empty() && retained[e] && !ae.file_blob) {
                err = "deepseek41: retained expert has no file input";
                return false;
            }
            Stage& B = stage_[stq_stage_seq_++ & 1];
            staged = &B;
            cudaStreamWaitEvent(copy_, B.done, 0);
            if (src.pinned) {
                cudaMemcpyAsync(B.blobs, src.pinned, (size_t) ebytes, cudaMemcpyHostToDevice, copy_);
            } else if (src.peer && tier_ && tier_->peer_for(tl)) {
                int main_dev = 0;
                cudaGetDevice(&main_dev);
                const cudaError_t pe =
                    cudaMemcpyPeerAsync(B.blobs, main_dev, src.peer, tier_->peer_for(tl)->device(), (size_t) ebytes, copy_);
                if (pe != cudaSuccess) {
                    err = std::string("deepseek41: peer copy of an STQ expert blob failed: ") + cudaGetErrorString(pe);
                    return false;
                }
            } else if (ae.file_blob) {
                if (!ae.early && consumed == ready) {
                    if (!stq_reads_.wait(err)) return false;
                    ready = issued;
                    if (!issue()) return false;
                }
                auto* destination = !retained.empty() && retained[e] ? retained[e] : B.blobs;
                cudaError_t rc = cudaMemcpyAsync(destination, ae.file_blob, (size_t) ebytes, cudaMemcpyHostToDevice, copy_);
                blob_dev = destination;
                if (ae.early) {
                    if (--early == 0) for (size_t b = 0; b < reserved && rc == cudaSuccess; ++b)
                        if (file_free_[b]) rc = cudaEventRecord(file_free_[b], copy_);
                } else if (++consumed == ready && rc == cudaSuccess) {
                    rc = cudaEventRecord(file_free_[(reserved + (consumed - 1) / batch) % banks], copy_);
                }
                if (rc != cudaSuccess) {
                    err = std::string("deepseek41: STQ prompt copy: ") + cudaGetErrorString(rc);
                    return false;
                }
            } else {
                cudaEventSynchronize(B.copied);
                const uint64_t off = m_.pack().experts_range.offset + el.blob_offset(e);
                if (!platform::pread_all(m_.experts_fd(), B.host, (size_t) ebytes, off)) {
                    err = "deepseek41: short read of an STQ expert blob";
                    return false;
                }
                cudaMemcpyAsync(B.blobs, B.host, (size_t) ebytes, cudaMemcpyHostToDevice, copy_);
            }
            cudaEventRecord(B.copied, copy_);
            if (!blob_dev) blob_dev = B.blobs;
        }
        // Fused on-the-fly STQ-PAIR1 path for staged/non-resident PAIR1 experts (all row counts, zero FP16 dequant).
        if (is_pair1(L)) {
            if (staged) cudaStreamWaitEvent(st, staged->copied, 0);
            const auto desc =
                basalt::prefill::stq::make_expert(L.gu_type, L.gu_type, L.d_type, n, ff, (const uint8_t*) blob_dev);
            for (int64_t r0 = 0; r0 < ne; r0 += stq_cap_rows_) {
                basalt::prefill::stq::Batch b;
                b.n = 1;
                b.ex[0] = desc;
                b.row0[0] = (int32_t) (pos + r0);
                b.n_rows[0] = (int32_t) std::min<int64_t>(stq_cap_rows_, ne - r0);
                basalt::prefill::stq::run(b, stq_args, st);
            }
            if (staged) cudaEventRecord(staged->done, st);
            continue;
        }
        // Small-row fast path (legacy EXL3): run fused exl3_expert_grouped directly on the compressed blob
        // instead of writing and re-reading 70.8 MiB of FP16 weights for a handful of tokens.
        if (ne <= kStqFusedRows) {
            if (staged) cudaStreamWaitEvent(st, staged->copied, 0);
            const size_t pslot = (size_t) buf * (size_t) NE + i;
            StqFusedPlan& hp = h_fused_plan_[pslot];
            hp.ptr = (unsigned long long) blob_dev;
            hp.start[0] = 0;
            hp.start[1] = (int32_t) ne;
            hp.ng = 1;
            StqFusedPlan* dp = stq_fused_plan_ + pslot;
            cudaMemcpyAsync(dp, &hp, sizeof(StqFusedPlan), cudaMemcpyHostToDevice, st);
            kernels::exl3_expert_grouped(L, &dp->ptr, dp->start, &dp->ng, ident_ + pos, tok_all_ + pos, 1, ne, x,
                                         stq_fused_scr_, rows_, st, 1, limit);
            if (ed) {
                const float* h = kernels::exl3_expert_hidden(L, &dp->ptr, dp->start, &dp->ng, ne, stq_fused_scr_, st, limit);
                const int32_t eid = e;
                ops_->adapt_chunk_experts(il, &eid, 1, ne, nullptr, h, adapter::Num::F32,
                                          rows_ + (size_t) pos * (size_t) n, nullptr, st);
            }
            if (staged) cudaEventRecord(staged->done, st);
            continue;
        }
        const int d = (int) (stq_dq_seq_++ & 1);
        if (staged) cudaStreamWaitEvent(dq_st_, staged->copied, 0);
        cudaStreamWaitEvent(dq_st_, dq_free_[d], 0);
        kernels::exl3_dequant_gu_f16(L, blob_dev, dq_gu_[d], dq_st_);
        kernels::exl3_dequant_down_f16(L, blob_dev, dq_dn_[d], dq_st_);
        cudaEventRecord(dq_done_[d], dq_st_);
        if (staged) cudaEventRecord(staged->done, dq_st_);

        cudaStreamWaitEvent(st, dq_done_[d], 0);
        const int64_t chunk_rows = std::min<int64_t>(kStqChunkRows, max_rows_);
        for (int64_t r0 = 0; r0 < ne; r0 += chunk_rows) {
            const int nc = (int) std::min<int64_t>(chunk_rows, ne - r0);
            if (x_f16_)
                gather_f16(x_f16_, tok_all_ + pos + r0, x_f16, nc, n, st);
            else
                gather_f32_to_f16(x, tok_all_ + pos + r0, x_f16, nc, n, st);
            if (cublasGemmEx(blas_, CUBLAS_OP_T, CUBLAS_OP_N, 2 * ff, nc, n, &one, dq_gu_[d], CUDA_R_16F, n,
                             x_f16, CUDA_R_16F, n, &zero, gu_, CUDA_R_32F, 2 * ff, CUBLAS_COMPUTE_32F,
                             CUBLAS_GEMM_DEFAULT_TENSOR_OP) != CUBLAS_STATUS_SUCCESS) {
                err = "deepseek41: STQ prefill gate/up GEMM failed";
                return false;
            }
            swiglu_interleaved_clamped_f16(gu_, h_f16, nc, ff, limit, st);
            if (cublasGemmEx(blas_, CUBLAS_OP_T, CUBLAS_OP_N, n, nc, ff, &one, dq_dn_[d], CUDA_R_16F, ff,
                             h_f16, CUDA_R_16F, ff, &zero, rows_ + (size_t) (pos + r0) * (size_t) n, CUDA_R_32F, n,
                             CUBLAS_COMPUTE_32F, CUBLAS_GEMM_DEFAULT_TENSOR_OP) != CUBLAS_STATUS_SUCCESS) {
                err = "deepseek41: STQ prefill down GEMM failed";
                return false;
            }
            if (ed) {
                const int32_t eid = e;
                ops_->adapt_chunk_experts(il, &eid, 1, nc, nullptr, h_f16, adapter::Num::F16,
                                          rows_ + (size_t) (pos + r0) * (size_t) n, nullptr, st);
            }
        }
        cudaEventRecord(dq_free_[d], st);
    }
    if (share_span_started && cudaEventRecord(share_end_ev_[buf], st) == cudaSuccess) share_span_armed_[buf] = true;
    else if (share_span_started) (void) cudaGetLastError();
    if (pj.armed) {
        // the peer's rows must land before the weighted sum reads them
        if (!sp->join(st, err)) return false;
        pj.disarm();
    }
    if (fill.tier) {
        const bool ok = tier_->finish_retained(copy_, true);
        fill.tier = nullptr;
        if (!ok) { err = "deepseek41: prompt expert transfer failed"; return false; }
    }
    if (cpu_on) {
        cpu_thread.join();
        if (cpu_err) {
            err = "deepseek41: reading CPU expert inputs failed";
            return false;
        }
        const size_t rows = cpu.pair.size();
        if (rows > 0) {
            if (cudaMemcpyAsync(rows_ + (size_t) cpu_at * n, m_.prompt_host().hrows,
                                rows * (size_t) n * sizeof(float), cudaMemcpyHostToDevice, st) != cudaSuccess) {
                err = "deepseek41: copying CPU expert outputs to the GPU failed";
                return false;
            }
            if (cudaEventRecord(cpu_hrows_done_ev_, st) != cudaSuccess) {
                cudaStreamSynchronize(st);
                err = "deepseek41: recording CPU expert output completion failed";
                return false;
            }
            cpu_hrows_pending_ = true;
        }
    }
    cudaEventRecord(h_done_[buf], st);
    if (nx_buf_ && T >= prefillp::kStqAheadFrom) stq_copy_ahead(il, st);
    if (m_.cards() > 1 && il == tier_lo_ + run_layers_ - 1) {
        cudaStreamSynchronize(copy_);
        if (dq_st_) cudaStreamSynchronize(dq_st_);
    }
    weighted_sum_tokens(rows_, map_, w, T, K, n, out, st, peer_acc_dev);
    return true;
}

// Queues, behind this layer's own copies, the experts of layer il + 1 that only RAM holds: those the last chunk routed
// there, most rows first, then the tier's order of use, up to the buffer's slots. They cross the bus while the next
// layer's attention runs, and that layer reads them where they landed.
void PrefillFfnImpl::stq_copy_ahead(int il, cudaStream_t st) {
    const int tl = il + 1 - tier_lo_;
    if (!tier_ || tl >= run_layers_ || (size_t) il + 1 >= m_.pack().experts.size()) return;
    const std::vector<uint32_t>& seen = rows_seen_[(size_t) tl];
    const bool history = std::any_of(seen.begin(), seen.end(), [](uint32_t r) { return r != 0; });
    const int rows = (size_t) tl < layer_tokens_.size() ? layer_tokens_[(size_t) tl] : 0;
    AheadTimes& times = nx_times_[il & 1];
    read_ahead_times(times);   // of two layers ago
    const int most = prefillp::stq_ahead_count(rows, history);
    const std::vector<int> want = prefillp::stq_ahead_pick(
        seen, prefillp::stq_ahead_fit(most, rows, nx_window_row_ms_, nx_copy_ms_),
        [&](int e) {
            const core::ExpertTier::Source s = tier_->locate(tl, e);
            return !s.dev && !s.peer && s.pinned;
        },
        [&](int r) { return tier_->ranked(tl, r); });
    std::fill(nx_slot_.begin(), nx_slot_.end(), (int16_t) -1);
    if (want.empty()) return;
    // A call that fails leaves the layer without copies ahead: it stages its experts itself, as before.
    // this layer's products have read the buffer
    bool ok = cudaEventRecord(nx_free_, st) == cudaSuccess && cudaStreamWaitEvent(copy_, nx_free_, 0) == cudaSuccess;
    // not where the next layer runs fewer rows than this one: the work between is then partly of the rows that end here
    const bool timed = ok && rows == layer_tokens_[(size_t) tl - 1] && cudaEventRecord(times.start, copy_) == cudaSuccess;
    const ExpertLayer& next = m_.pack().experts[(size_t) il + 1];
    for (size_t i = 0; ok && i < want.size(); ++i) {
        const int e = want[i];
        ok = cudaMemcpyAsync(nx_buf_ + slot_ * i, tier_->locate(tl, e).pinned, (size_t) next.blob_size(e), cudaMemcpyHostToDevice,
                             copy_) == cudaSuccess;
        nx_slot_[(size_t) e] = (int16_t) i;
    }
    if (!ok || cudaEventRecord(nx_ready_, copy_) != cudaSuccess) {
        cudaGetLastError();
        std::fill(nx_slot_.begin(), nx_slot_.end(), (int16_t) -1);
        return;
    }
    nx_layer_ = il + 1;
    if (timed && cudaEventRecord(times.end, copy_) == cudaSuccess) {
        times.layer = il + 1;
        times.copies = (int) want.size();
        times.rows = rows;
    }
}

// Takes a set's times into the running means and frees the set. Times not in yet, or a failed call, leave the means.
void PrefillFfnImpl::read_ahead_times(AheadTimes& t) {
    float copies = 0, window = 0;
    if (t.layer >= 0 && t.needed && t.rows > 0 && t.copies > 0) {
        if (cudaEventQuery(t.end) == cudaSuccess && cudaEventQuery(t.need) == cudaSuccess &&
            cudaEventElapsedTime(&copies, t.start, t.end) == cudaSuccess &&
            cudaEventElapsedTime(&window, t.start, t.need) == cudaSuccess && copies > 0) {
            const auto mean = [](double& m, double v) { m = m > 0 ? 0.5 * (m + v) : v; };
            mean(nx_copy_ms_, copies / t.copies);
            // a layer that waited for its Engram rows had more time than the next one will have
            const double row_ms = std::max(0.0f, window) / t.rows;
            mean(nx_window_row_ms_, nx_window_row_ms_ > 0 ? std::min(row_ms, 2 * nx_window_row_ms_) : row_ms);
        } else {
            cudaGetLastError();
        }
    }
    t.layer = -1;
    t.needed = false;
}

}  // namespace basalt::models::deepseek41
