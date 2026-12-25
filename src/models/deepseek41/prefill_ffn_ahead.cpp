// src/models/deepseek41/prefill_ffn_ahead.cpp - PrefillFfnImpl peer share, expert read-ahead and the prefetch loop.
#include "models/deepseek41/prefill_ffn_internal.hpp"
#include "basalt/core/lab_clock.hpp"
#include "basalt/core/device.hpp"
#include "basalt/ggml/ggml.h"

#include <algorithm>
#include <cstdlib>

namespace basalt::models::deepseek41 {

// The second card that computes layer `tl`'s peer experts in --gpu-mode peer or --gpu-mode split, or null without one.
StqPeerPrefill* PrefillFfnImpl::stq_peer_for(int tl) const {
    if (!stq_peers_.empty() && tier_) {
        if (tl < 0 || (size_t) tl >= (size_t) g_.n_layers) return nullptr;
        const int idx = tier_->peer_card_index(tl);
        if (idx >= 0 && (size_t) idx < stq_peers_.size() && stq_peers_[(size_t) idx])
            return stq_peers_[(size_t) idx].get();
    }
    return split_stq_;
}

const prefill::ShareRates* PrefillFfnImpl::stq_share_rates_for(int tl) const {
    if (tier_)
        if (const prefill::ShareRates* r = tier_->share_rates_for(tl)) return r;
    return split_stq_ ? &split_stq_rates_ : nullptr;
}

prefill::PeerShare* PrefillFfnImpl::active_share(int tl) const {
    if (tier_)
        if (prefill::PeerShare* s = tier_->share_for(tl)) return s;
    return split_share_;
}

// A layer's formats and its clamped SwiGLU, for the second card.
prefill::PeerShare::Layer PrefillFfnImpl::share_layer(int il) const {
    const ExpertLayer& el = m_.pack().experts[(size_t) il];
    const kernels::NativeExpertLayout L = kernels::native_expert_layout(el.gu_type, el.d_type, g_.n_embd, g_.n_ff_exp);
    prefill::PeerShare::Layer sl;
    sl.gu_type = el.gu_type;
    sl.d_type = el.d_type;
    sl.blob_bytes = el.blob_bytes;
    sl.stride = staged_stride(el);
    sl.gu_stride = sl.stride;
    sl.down_off = L.down_off;
    sl.d_stride = sl.stride;
    sl.zero_copy = el.gu_type != GGML_TYPE_NVFP4 && el.d_type != GGML_TYPE_NVFP4 && direct_weights(el, g_);
    const int n_ff = g_.n_ff_exp;
    const float limit = g_.clamp_exp[(size_t) il];
    if ((n_ff % 4) == 0) {
        sl.act_quant = [n_ff, limit, el](const float* gu, void* hq, const prefill::PeerShare::Launch& l, void* stream) {
            const prefill::mmq::ClampedTails tails =
                clamped_tails_of(el, nullptr, l.stage + staged_stride(el) * (size_t) l.q0, l.bounds, l.n);
            prefill::mmq::swiglu_clamped_quantize(gu, nullptr, hq, el.d_type, l.rows, n_ff, limit, stream, &tails);
        };
    } else {
        sl.act = [n_ff, limit, el](const float* gu, float* h, const prefill::PeerShare::Launch& l, void* stream) {
            const ExpertTails tails = tails_of(el, l.stage + staged_stride(el) * (size_t) l.q0, l.bounds, l.n);
            swiglu_split_clamped(gu, h, l.rows, n_ff, limit, stream, &tails);
        };
    }
    return sl;
}

// Starts the second card on `peer` experts of layer `il` (its homes and the RAM ones it takes), rows by `by`; its rows
// fill the layer's rows from `at` on (or reduce into `rows_ + at * n_embd`, setting `peer_acc`). Returns end in `end`.
bool PrefillFfnImpl::start_peer(int il, int T, const float* x, const float* w, const std::vector<std::vector<int32_t>>& by,
                                const std::vector<int>& peer, int64_t at, int64_t& end, int32_t* map_h,
                                const float*& peer_acc, void* stream, std::string& err, void* input_ready_event) {
    peer_acc = nullptr;
    const int K = g_.n_used;
    const int tl = il - tier_lo_;   // the card's tier knows its layers from 0
    prefill::PeerShare* sh = active_share(tl);
    if (!sh) {
        err = "deepseek41: missing peer share";
        return false;
    }
    std::vector<std::vector<int32_t>> tok(peer.size()), pair_idx(peer.size());
    std::vector<prefill::PeerShare::Expert> ex;
    end = at;
    for (size_t i = 0; i < peer.size(); ++i) {
        const int e = peer[i];
        const core::ExpertTier::Source src = tier_->locate(tl, e);
        for (int32_t p : by[(size_t) e]) {
            tok[i].push_back(p / K);
            pair_idx[i].push_back(p);
            map_h[(size_t) p] = (int32_t) end++;
        }
        prefill::PeerShare::Expert x1;
        x1.blob = src.peer ? src.peer : src.pinned;
        x1.on_peer = src.peer != nullptr;
        x1.tok = tok[i].data();
        x1.pair = pair_idx[i].data();
        x1.n = (int) tok[i].size();
        ex.push_back(x1);
    }
    float* const dst = rows_ + (size_t) at * (size_t) g_.n_embd;
    prefill::PeerShare::Reduce red;
    red.w_main = w;
    red.w_count = (int64_t) T * K;
    red.acc_dst = dst;
    if (!sh->run(share_layer(il), x, T, ex, dst, stream, err, w ? &red : nullptr, input_ready_event)) return false;
    if (red.active) {
        peer_acc = dst;
        for (size_t i = 0; i < peer.size(); ++i)
            for (int32_t p : by[(size_t) peer[i]]) map_h[(size_t) p] = -1;
    }
    return true;
}

// Orders layer `tl`'s peer experts identically for `prepare_peer` and `routed_ahead`: up to `stage_capacity()` RAM
// experts lead so `prepare_peer` hides their host-to-device transfer during pre-route attention, and the remaining RAM
// experts interleave evenly among zero-copy peer-resident experts so staging overlaps compute without stalling `s_prod`.
std::vector<int> PrefillFfnImpl::peer_order(int tl) const {
    std::vector<int> ram, home;
    for (int e = g_.n_expert - 1; e >= 0; --e) {
        if (!on_peer_[(size_t) tl][(size_t) e]) continue;
        if (tier_->locate(tl, e).peer) home.push_back(e);
        else ram.push_back(e);
    }
    const prefill::PeerShare* sh = active_share(tl);
    const size_t pre_stage = sh && sh->stage_capacity() > 0 ? (size_t) sh->stage_capacity() : 12u;
    std::vector<int> out;
    out.reserve(ram.size() + home.size());
    const size_t lead = std::min(ram.size(), pre_stage);
    for (size_t i = 0; i < lead; ++i) out.push_back(ram[i]);
    const size_t rem_ram = ram.size() - lead;
    const size_t nh = home.size();
    if (rem_ram == 0) {
        out.insert(out.end(), home.begin(), home.end());
    } else if (nh == 0) {
        out.insert(out.end(), ram.begin() + (ptrdiff_t) lead, ram.end());
    } else {
        size_t ri = 0, hi = 0;
        while (ri < rem_ram || hi < nh) {
            // Emit whichever list is further behind its proportional share.
            if (hi == nh || (ri < rem_ram && (ri + 1) * nh <= (hi + 1) * rem_ram)) out.push_back(ram[lead + ri++]);
            else out.push_back(home[hi++]);
        }
    }
    return out;
}

// The second card's experts of layer `il` in a long chunk start their staging before its routing.
void PrefillFfnImpl::prepare_peer(int il) {
    const int tl = il - tier_lo_;   // the tier's and this card's own layer index
    prefill::PeerShare* sh = active_share(tl);
    if (!sh) return;
    const std::vector<int> order = peer_order(tl);
    std::vector<prefill::PeerShare::Expert> ex;
    ex.reserve(order.size());
    for (int e : order) {
        const core::ExpertTier::Source src = tier_->locate(tl, e);
        prefill::PeerShare::Expert x1;
        x1.blob = src.peer ? src.peer : src.pinned;
        x1.on_peer = src.peer != nullptr;
        ex.push_back(x1);
    }
    if (!ex.empty()) sh->prepare(share_layer(il), ex);
}

// Of the RAM experts `ram` (highest ids first, `rows` each), how many the second card takes beside its own experts. In a
// long chunk (`use_lead` true) the main card's link reads ahead while the layer's attention runs. `layer` is the tier's.
int PrefillFfnImpl::peer_count(int layer, const std::vector<int64_t>& ram_rows, int64_t main_rows, double main_bytes, int64_t peer_rows,
               int tokens, bool use_lead) const {
    const DevTensor* qb = m_.tensor(tier_lo_ + layer, "attn_q_b.weight");
    const double pre_cycles = use_lead ? ((qb && qb->type == GGML_TYPE_MXFP8) ? prefillp::kPreRouteCyclesMxfp8
                                                                               : prefillp::kPreRouteCycles)
                                       : 0.0;
    if (tier_ && tier_->share_for(layer))
        return tier_->peer_take(layer, ram_rows, main_rows, main_bytes, peer_rows, tokens, pre_cycles);
    if (!split_share_) return 0;
    const ExpertLayer& el = m_.pack().experts[(size_t) (tier_lo_ + layer)];
    const double lead = split_rates_.sm_hz0 > 0 ? (double) tokens * pre_cycles / split_rates_.sm_hz0 : 0.0;
    const double in_row =
        (double) (basalt::prefill::mmq::q8_bytes(2, g_.n_embd) - basalt::prefill::mmq::q8_bytes(1, g_.n_embd));
    const double out_row = 4.0 * (double) g_.n_embd;
    const double act_bytes = tokens > 0 ? (double) tokens * in_row : -1.0;
    const double out_cap = (tokens > 0 && split_share_->can_reduce(tokens)) ? (double) tokens * out_row : -1.0;
    const double blob = (double) el.blob_bytes;
    const double cap_s =
        split_rates_.link1 > 0 ? (double) split_share_->stage_capacity() * blob / split_rates_.link1 : 0.0;
    const double peer_lead = (lead > 0.0 && cap_s > 0.0) ? std::min(lead, cap_s) : 0.0;
    return prefill::peer_take(split_rates_, ram_rows, main_rows, main_bytes, peer_rows, blob, in_row, out_row, lead,
                              -1.0, act_bytes, out_cap, peer_lead);
}

void prefill_ffn_detail::CpuRows::add(const Geometry& g, const PromptHost& host, const uint8_t* blob,
                                     const std::vector<int32_t>& pairs, std::vector<int32_t>& tok_row) {
    int left = 0;
    for (int32_t p : pairs) {
        if (left == 0) {
            jobs.emplace_back().blob = blob;
            left = kernels::cpu::MAXT;
        }
        --left;
        auto& j = jobs.back();
        const int32_t token = p / g.n_used;
        int32_t& row = tok_row[(size_t) token];
        if (row < 0) {
            row = (int32_t) act_tokens.size();
            act_tokens.push_back(token);
        }
        j.nact[j.nt] = host.act + (size_t) row * kernels::cpu::kNativeActBytes;
        j.out[j.nt] = host.hrows + pair.size() * (size_t) g.n_embd;
        ++j.nt;
        pair.push_back(p);
    }
}

// Takes out of `used` what the second card and the CPU compute, and starts them; the main card's bus carries the rest.
bool PrefillFfnImpl::plan_share(int il, int T, const float* x, const float* w, const std::vector<std::vector<int32_t>>& by,
                std::vector<int>& used, Share& s, int32_t* map_h, void* stream, std::string& err, void* input_ready_event) {
    const int K = g_.n_used;
    const int tl = il - tier_lo_;   // the card's tier knows its layers from 0
    if ((int64_t) T * K >= prefillp::kAheadPairs) return true;
    int pinned = 0;
    for (int e : used) pinned += tier_->locate(tl, e).pinned != nullptr;
    if (pinned == 0 && !tier_->peer()) return true;
    const PromptHost& host = m_.prompt_host();
    const size_t n = (size_t) g_.n_embd;
    std::vector<uint8_t> stays((size_t) g_.n_expert, 0);
    CpuRows& cpu = s.cpu;
    std::vector<int32_t> tok_row((size_t) T, -1);
    // Calibration and the next batch both write the rows used by the previous H2D copy.
    if (!wait_cpu_rows(err)) return false;
    // lab: LAB_CPU_SHARE=MS: a RAM expert of c rows costs the processor 0.2 ms (its bytes out of RAM) and MS ms a row, the card's bus its bytes: the processor takes the smallest jobs until both are done at the same time.
    // (As it was: never more rows than experts left on the bus, 15 experts a layer at most. A PCIe 4.0 x4 link needs 1.1 ms for each expert, and with fewer reads from the drive it was what short prompts waited for.)
    static const double cpu_row_ms = [] { const char* v = std::getenv("LAB_CPU_SHARE"); return v != nullptr ? std::atof(v) : 0.0; }();
    if (cpu_row_ms > 0.0 && !(split_share_ != nullptr && T >= 512)) {
        const double link = link_rate();
        const double blob_ms = 1e3 * (double) m_.pack().experts[(size_t) il].blob_bytes / link;
        double bus = 0.0, busy = 0.0;
        std::vector<std::pair<int, int>> jobs;   // rows, expert
        for (int e : used) {
            const core::ExpertTier::Source src = tier_->locate(tl, e);
            if (src.dev || src.peer || crossed(il, e) != nullptr) continue;   // (what has crossed already costs the bus nothing)
            bus += blob_ms;
            if (src.pinned) jobs.push_back({(int) by[(size_t) e].size(), e});
        }
        std::sort(jobs.begin(), jobs.end());
        // lab: LAB_CPU_MANY=MS: whole experts through a kernel for many rows (ManyRows), MS ms a row (0.009 measured) beside the 0.2 ms its bytes take out of RAM. Before that the chunk's inputs come over,
        // behind it the rows go back: a row a pair, or summed by token where that is less
        static const double many_ms = [] { const char* v = std::getenv("LAB_CPU_MANY"); return v != nullptr ? std::atof(v) : 0.0; }();
        const kernels::cpu::NativeFmt& fmt = tier_->fmt(tl);
        if (many_ms > 0.0 && T <= 3072 && !active_share(tl) && kernels::cpu::ManyRows::fits(fmt)) {
            const double row_ms = 1e3 * (double) n * 4.0 / link;
            busy = (double) T * row_ms + 0.1;
            int rows = 0;
            for (const auto& [c, e] : jobs) {
                const double cost = 0.2 + many_ms * c, home = (double) std::min(T, rows + c) * row_ms;
                if (busy + cost + home > bus - blob_ms) break;
                s.many.push_back({tier_->locate(tl, e).pinned, by[(size_t) e]});
                stays[(size_t) e] = 1;
                rows += c, busy += cost, bus -= blob_ms;
            }
            float* const room = s.many.empty() ? nullptr : host.many((size_t) T, n);
            if (!room) {
                for (const auto& x1 : s.many)
                    for (int e : used)
                        if (tier_->locate(tl, e).pinned == x1.blob) stays[(size_t) e] = 0;
                s.many.clear();
            } else {
                s.many_sum = rows >= T;
                s.many_rows = (size_t) (s.many_sum ? T : rows);
                if (s.many_sum) {
                    s.many_w = many_hw_;
                    if (s.many_w.size() != (size_t) T * K) {
                        s.many_w.resize((size_t) T * K);
                        if (cudaMemcpy(s.many_w.data(), w, s.many_w.size() * 4, cudaMemcpyDeviceToHost) != cudaSuccess) {
                            err = "deepseek41: the experts' weights did not reach the host";
                            return false;
                        }
                    }
                }
            }
            jobs.clear();
        }
        for (const auto& [c, e] : jobs) {
            const double cost = 0.2 + cpu_row_ms * c;
            if (busy + cost > bus - blob_ms || (int) cpu.pair.size() + c > host.share_rows) break;
            const std::vector<int32_t>& pairs = by[(size_t) e];
            for (int i = 0; i < c; i += kCpuRows)   // a job of the pool holds that many rows
                cpu.add(g_, host, tier_->locate(tl, e).pinned, std::vector<int32_t>(pairs.begin() + i, pairs.begin() + std::min(c, i + kCpuRows)), tok_row);
            stays[(size_t) e] = 1;
            busy += cost, bus -= blob_ms;
        }
    }
    prefillp::CpuPrefillRates rates;
    const bool adaptive = cpu_row_ms <= 0.0 && T >= 128 && pinned > 0 && host.share_rows == prefillp::kCpuShareRows &&
                          prefillp::adaptive_cpu_allowed(m_.cards(), tier_->peer() != nullptr, has_stq_,
                                                        m_.tiers().reproducible, m_.tiers().pool_workers) &&
                          !active_share(tl) && ensure_cpu_rates(il, rates);
    if (adaptive) {
        int first_nb = 0;
        int64_t first_rows = 0;
        while ((size_t) first_nb < used.size() && first_nb < kStageExperts) {
            const int64_t c = (int64_t) by[(size_t) used[(size_t) first_nb]].size();
            if (first_nb > 0 && first_rows + c > max_rows_) break;
            first_rows += c;
            ++first_nb;
        }
        const size_t early_win = prefillp::EarlyExperts::window(used.size(), first_nb);
        std::vector<int> ram;
        int64_t main_rows = 0;
        double main_bytes = 0;
        const double blob = (double) m_.pack().experts[(size_t) il].blob_bytes;
        const bool has_early = il == early_layer_;
        for (size_t idx = 0; idx < used.size(); ++idx) {
            const int e = used[idx];
            const auto src = tier_->locate(tl, e);
            // early_.match() only keeps slots whose expert falls in the first two launch groups.
            const bool is_early = has_early && idx < early_win && early_.staged(e, src.pinned);
            if (src.pinned && !is_early) ram.push_back(e);
            else {
                main_rows += (int64_t) by[(size_t) e].size();
                if (!src.dev && !src.pinned) main_bytes += blob;
            }
        }
        std::sort(ram.begin(), ram.end(), [&](int a, int b) {
            const size_t na = by[(size_t) a].size(), nb = by[(size_t) b].size();
            return na != nb ? na < nb : a < b;
        });
        std::vector<prefillp::CpuExpertRows> work;
        work.reserve(ram.size());
        std::vector<uint8_t> seen((size_t) T);
        for (int e : ram) {
            const auto& pairs = by[(size_t) e];
            int inputs = 0;
            for (int32_t p : pairs) {
                auto& hit = seen[(size_t) (p / K)];
                if (!hit) ++inputs;
                hit = 1;
            }
            work.push_back({(int64_t) pairs.size(), inputs});
        }
        const double row_bytes = (double) n * sizeof(float);
        const int take = prefillp::cpu_prefill_take(rates, work, main_rows, main_bytes, blob, row_bytes, row_bytes,
                                                    host.share_rows, ram.size() == used.size(), kCpuRows);
        for (int i = 0; i < take; ++i) {
            const int e = ram[(size_t) i];
            cpu.add(g_, host, tier_->locate(tl, e).pinned, by[(size_t) e], tok_row);
            stays[(size_t) e] = 1;
        }
    } else if (cpu_row_ms <= 0.0 && tier_->pool()) {
        // Take the smallest jobs first, keeping at least as many pinned experts on the bus as the CPU has rows.
        // When a split-mode PeerShare helper GPU is already running in parallel on its own PCIe link, skip the slower CPU
        // fallback once T >= 512 so neither GPU stalls waiting on cpu_thread.join().
        const bool skip_cpu = split_share_ != nullptr && T >= 512;
        for (int c = 1; !skip_cpu && c <= kCpuRows; ++c) {
            for (int e : used) {
                const core::ExpertTier::Source src = tier_->locate(tl, e);
                if (!src.pinned || (int) by[(size_t) e].size() != c || stays[(size_t) e]) continue;
                const int rows = (int) cpu.pair.size();
                if (rows + c > pinned - (int) cpu.jobs.size() - 1 || rows + c > host.share_rows) break;
                cpu.add(g_, host, src.pinned, by[(size_t) e], tok_row);
                stays[(size_t) e] = 1;
            }
        }
    }
    // the second card's: its own experts, and the RAM ones it reads over its own link where that prices lower
    std::vector<int> peer;
    if (active_share(tl)) {
        const ExpertLayer& el = m_.pack().experts[(size_t) il];
        std::vector<int> ram;
        int64_t main_rows = 0, peer_rows = 0;
        double main_bytes = 0;
        for (int e : used) {
            if (stays[(size_t) e]) continue;
            const core::ExpertTier::Source src = tier_->locate(tl, e);
            const int64_t c = (int64_t) by[(size_t) e].size();
            if (src.peer) {
                peer.push_back(e);
                peer_rows += c;
            } else if (src.pinned) {
                ram.push_back(e);
            } else {
                main_rows += c;
                if (!src.dev) main_bytes += (double) el.blob_bytes;
            }
        }
        std::reverse(ram.begin(), ram.end());   // the main card walks ids upward, the second card takes from the top
        std::vector<int64_t> ram_rows;
        for (int e : ram) ram_rows.push_back((int64_t) by[(size_t) e].size());
        const int take = peer_count(tl, ram_rows, main_rows, main_bytes, peer_rows, T, /*use_lead=*/false);
        peer.insert(peer.end(), ram.begin(), ram.begin() + take);
        for (int e : peer) stays[(size_t) e] = 1;
    }
    if (cpu.pair.empty() && peer.empty() && s.many.empty()) return true;
    used.erase(std::remove_if(used.begin(), used.end(), [&](int e) { return stays[(size_t) e] != 0; }), used.end());
    int64_t at = 0;
    for (int e : used) at += (int64_t) by[(size_t) e].size();
    if (!peer.empty()) {
        if (!start_peer(il, T, x, w, by, peer, at, at, map_h, s.peer_acc, stream, err, input_ready_event)) return false;
        s.peer = true;
        s.layer = tl;
        s.peer_share = active_share(tl);
        s.peer_stream = stream;
    }
    s.cpu_at = at;
    if (!s.many.empty()) {
        int64_t i = at;
        for (const auto& x1 : s.many)
            for (int32_t p : x1.pairs) map_h[(size_t) p] = s.many_sum ? -1 : (int32_t) i++;
        s.cpu_thread = std::thread([this, tl, T, K, n, x, &s, &host] {
            core::OnDevice here(device_);
            float* const room = host.many((size_t) T, n);
            auto t = lab::PromptClock::C::now();
            // the ids came after these rows on the layers' stream: they are whole
            s.many_ok = cudaMemcpyAsync(room, x, (size_t) T * n * sizeof(float), cudaMemcpyDeviceToHost, ids_st_) == cudaSuccess && cudaStreamSynchronize(ids_st_) == cudaSuccess;
            lab::PromptClock::lap(s.many_in, t);
            if (s.many_ok) many_.run(tier_->fmt(tl), s.many, K, room, T, s.many_w.data(), s.many_sum, room, *tier_->pool());
            lab::PromptClock::lap(s.many_run, t);
        });
        return true;
    }
    for (size_t i = 0; i < cpu.pair.size(); ++i) map_h[(size_t) cpu.pair[i]] = (int32_t) (at + (int64_t) i);
    if (cpu.pair.empty()) return true;
    if (adaptive) {
        s.cpu_thread = std::thread([this, tl, x, n, &s, &host] {
            core::OnDevice here(device_);
            s.cpu_err = !host.read_cpu_inputs(x, n, s.cpu.act_tokens, ids_st_);
            if (!s.cpu_err) s.cpu.run(host, tier_->fmt(tl), *tier_->pool(), /*parallel_quant=*/true);
        });
        return true;
    }
    if (!host.read_cpu_inputs(x, n, cpu.act_tokens, ids_st_)) {
        err = "deepseek41: reading a short read's activations failed";
        return false;
    }
    s.cpu_thread = std::thread([this, tl, &s, &host] {
        s.cpu.run(host, tier_->fmt(tl), *tier_->pool());
    });
    return true;
}

// The rows of the CPU and the second card join the others'.
double PrefillFfnImpl::link_rate() const {
    static double links[8] = {};
    double& link = links[device_ & 7];
    if (link == 0.0) link = std::max(1e9, 0.85 * (double) core::device_rates(device_).link_bytes);   // what a copy of an expert reaches: 27 of 31.5, 6.4 of 7.9 GB/s
    return link;
}

bool PrefillFfnImpl::finish_share(Share& s, void* stream, std::string& err, void* rows_over) {
    if (rows_over == nullptr) rows_over = stream;   // the stream that carries the processor's rows
    auto& pc = lab::PromptClock::get();
    auto lap = lab::PromptClock::C::now();
    s.join();
    pc.lap(pc.join, lap);
    pc.cpu_in += s.many_in, pc.cpu_run += s.many_run, pc.cpu_experts += (long) (s.many.empty() ? s.cpu.jobs.size() : s.many.size());
    for (const auto& x : s.many) pc.cpu_rows += (long) x.pairs.size();
    pc.cpu_rows += (long) s.cpu.pair.size();
    if (s.cpu_err) {
        err = "deepseek41: reading CPU expert inputs failed";
        return false;
    }
    if (s.peer) {
        s.peer = false;
        if (!active_share(s.layer)->join(stream, err)) return false;
    }
    if (!s.many.empty()) {
        float* const to = rows_ + (size_t) s.cpu_at * (size_t) g_.n_embd;
        if (!s.many_ok || cudaMemcpyAsync(to, m_.prompt_host().many(s.many_rows, (size_t) g_.n_embd), s.many_rows * (size_t) g_.n_embd * sizeof(float), cudaMemcpyHostToDevice, (cudaStream_t) rows_over) != cudaSuccess) {
            err = "deepseek41: the processor's rows of a prompt did not cross";
            return false;
        }
        if (s.many_sum) s.peer_acc = to;
        return true;
    }
    if (s.cpu.pair.empty()) return true;
    const size_t rows = s.cpu.pair.size(), n = (size_t) g_.n_embd;
    if (cudaMemcpyAsync(rows_ + (size_t) s.cpu_at * n, m_.prompt_host().hrows, rows * n * sizeof(float),
                        cudaMemcpyHostToDevice, (cudaStream_t) rows_over) != cudaSuccess) {
        err = "deepseek41: copying CPU expert outputs to the GPU failed";
        return false;
    }
    if (cudaEventRecord(cpu_hrows_done_ev_, (cudaStream_t) rows_over) != cudaSuccess) {
        cudaStreamSynchronize((cudaStream_t) rows_over);
        err = "deepseek41: recording CPU expert output completion failed";
        return false;
    }
    cpu_hrows_pending_ = true;
    return true;
}

// Which experts of each layer the second card computes in a long chunk: its own, and the RAM ones it reads over its
// own link where that prices lower, at the layer's tokens with every expert taking an even share of the rows (the
// groups are staged before the routing is known). The card's layers, in its order: l is the tier's index too.
void PrefillFfnImpl::plan_peer() {
    const int nl = run_layers_, K = g_.n_used, NE = g_.n_expert;
    on_peer_.assign((size_t) nl, std::vector<uint8_t>((size_t) NE, 0));
    if (!has_share()) return;
    for (int l = 0; l < run_layers_; ++l) {
        const int64_t each = (int64_t) layer_tokens_[(size_t) l] * K / NE;
        std::vector<int> ram;
        int64_t main_rows = 0, peer_rows = 0;
        double main_bytes = 0;
        for (int e = NE - 1; e >= 0; --e) {
            const core::ExpertTier::Source src = tier_->locate(l, e);
            if (src.peer) {
                on_peer_[(size_t) l][(size_t) e] = 1;
                peer_rows += each;
            } else if (src.pinned) {
                ram.push_back(e);
            } else {
                main_rows += each;
                if (!src.dev) main_bytes += (double) m_.pack().experts[(size_t) (tier_lo_ + l)].blob_bytes;
            }
        }
        const int take = peer_count(l, std::vector<int64_t>(ram.size(), each), main_rows, main_bytes, peer_rows,
                                    layer_tokens_[(size_t) l], /*use_lead=*/true);
        for (int i = 0; i < take; ++i) on_peer_[(size_t) l][(size_t) ram[(size_t) i]] = 1;
    }
}

// Brings the experts only the file holds, in the order the products take them, a ring's worth ahead of them into
// the pinned ring. Piece `seq` of that order sits in ring slot seq % ring_pieces_; a slot is read again once the copy
// out of it is done. The card's layers, in its order: l is the tier's index too.
bool PrefillFfnImpl::start_ahead() {
    const int nl = run_layers_;
    plan_peer();
    pf_idx_.assign((size_t) nl, std::vector<int32_t>((size_t) g_.n_expert, -1));
    pf_list_.assign((size_t) nl, {});
    pf_base_.assign((size_t) nl + 1, 0);
    for (int l = 0; l < nl; ++l) {
        for (int e = 0; e < g_.n_expert; ++e) {
            const core::ExpertTier::Source src = tier_->locate(l, e);
            if (src.dev || src.pinned || src.peer) continue;
            pf_idx_[(size_t) l][(size_t) e] = (int32_t) pf_list_[(size_t) l].size();
            pf_list_[(size_t) l].push_back(e);
        }
        pf_base_[(size_t) l + 1] = pf_base_[(size_t) l] + (int64_t) pf_list_[(size_t) l].size();
    }
    pf_on_ = false;
    const PromptHost& host = m_.prompt_host();
    ring_ = host.ring;
    ring_pieces_ = host.ring_pieces;
    if (pf_base_.back() > 0 && ring_pieces_ < kStageExperts) return false;   // a launch's pieces must fit at once
    if (!ahead_buffers()) return false;
    cudaStreamSynchronize(copy_);
    for (const auto& o : pf_out_) pf_events_.push_back(o.first);
    pf_out_.clear();
    pf_ready_ = 0;
    pf_released_ = 0;
    pf_failed_ = false;
    pf_stop_ = false;
    issued_ = consumed_ = 0;
    ahead_blob_issued_ = 0;
    std::fill(std::begin(ahead_slot_owner_), std::end(ahead_slot_owner_), -1);
    if (pf_base_.back() > 0) {
        pf_on_ = true;
        pf_th_ = std::thread([this] { prefetch_loop(run_layers_); });
    }
    prepare_peer(tier_lo_);
    return true;
}

// Hands the reader the slots whose copies are done: those already done, or with `wait_oldest` the oldest one too.
void PrefillFfnImpl::release_done(bool wait_oldest) {
    int64_t upto = -1;
    while (!pf_out_.empty()) {
        const auto [ev, end] = pf_out_.front();
        if (wait_oldest) {
            cudaEventSynchronize(ev);
            wait_oldest = false;
        } else if (cudaEventQuery(ev) != cudaSuccess) {
            break;
        }
        upto = end;
        pf_events_.push_back(ev);
        pf_out_.pop_front();
    }
    if (upto < 0) return;
    std::lock_guard<std::mutex> lk(pf_mu_);
    pf_released_ = upto;
    pf_cv_.notify_all();
}

// Waits until ring piece `seq` is read. While it waits, the slots of finished copies go back to the reader, which may
// be waiting for one.
bool PrefillFfnImpl::wait_ready(int64_t seq, std::string& err) {
    for (;;) {
        release_done(false);
        {
            std::unique_lock<std::mutex> lk(pf_mu_);
            if (!pf_failed_ && pf_ready_ <= seq && pf_out_.empty())
                pf_cv_.wait(lk, [&] { return pf_ready_ > seq || pf_failed_; });
            if (pf_failed_) {
                err = "deepseek41: short read of an expert blob";
                return false;
            }
            if (pf_ready_ > seq) return true;
        }
        release_done(true);
    }
}

bool PrefillFfnImpl::ahead_buffers() {
    if (ahead_ready_) return true;
    const size_t E = (size_t) cap_ * g_.n_used;
    if (!tok_all_ && !dev(tok_all_, E * 4)) return false;
    if (!ahead_pool_ && !dev(ahead_pool_, slot_ * ahead_blobs())) return false;
    for (Stage& b : dstage_) {
        if ((!b.w_gu && !dev(b.w_gu, kStageExperts * sizeof(void*))) ||
            (!b.w_dn && !dev(b.w_dn, kStageExperts * sizeof(void*))) ||
            (!b.h_w_gu && !pin(b.h_w_gu, kStageExperts * sizeof(void*))) ||
            (!b.h_w_dn && !pin(b.h_w_dn, kStageExperts * sizeof(void*))) ||
            (!b.copied && cudaEventCreateWithFlags(&b.copied, cudaEventDisableTiming) != cudaSuccess) ||
            (!b.done && cudaEventCreateWithFlags(&b.done, cudaEventDisableTiming) != cudaSuccess))
            return false;
    }
    ahead_ready_ = true;
    return true;
}

int PrefillFfnImpl::group_copy_blobs(int64_t seq) const {
    const int G = (g_.n_expert + kStageExperts - 1) / kStageExperts;
    const int l = (int) (seq / G), g = (int) (seq % G);
    const ExpertLayer& el = m_.pack().experts[(size_t) (tier_lo_ + l)];
    if (!direct_weights(el, g_)) {
        const int off = (int) (ahead_blob_issued_ % ahead_blobs());
        const int pad = (off + kStageExperts > ahead_blobs()) ? (ahead_blobs() - off) : 0;
        return pad + kStageExperts;
    }
    int need = 0;
    for (int q = 0; q < kStageExperts; ++q) {
        const int e = g * kStageExperts + q;
        if (e >= g_.n_expert) break;
        if (on_peer_[(size_t) l][(size_t) e]) continue;
        if (tier_->locate(l, e).dev) continue;
        ++need;
    }
    return need;
}

bool PrefillFfnImpl::can_issue_next(int max_layer) const {
    const int G = (g_.n_expert + kStageExperts - 1) / kStageExperts;
    if (issued_ >= (int64_t) run_layers_ * G) return false;
    if (max_layer >= 0 && (int) (issued_ / G) > max_layer) return false;
    if (issued_ - consumed_ >= kAheadDesc) return false;
    const int need = group_copy_blobs(issued_);
    const int64_t in_use = issued_ > consumed_ ? (ahead_blob_issued_ - dstage_[consumed_ % kAheadDesc].blob_lo) : 0;
    return in_use + need <= ahead_blobs();
}

// Starts the copies of the next group of experts (in layer order) into the shared ahead pool; VRAM and peer experts
// consume zero pool slots in zero-copy mode so the copy stream stays busy across attention without extra VRAM.
bool PrefillFfnImpl::issue_next(std::string& err) {
    const int G = (g_.n_expert + kStageExperts - 1) / kStageExperts;
    const int64_t seq = issued_;
    const int l = (int) (seq / G), g = (int) (seq % G);   // the card's layer, in its order
    Stage& D = dstage_[seq % kAheadDesc];
    const ExpertLayer& el = m_.pack().experts[(size_t) (tier_lo_ + l)];
    const kernels::NativeExpertLayout L = kernels::native_expert_layout(el.gu_type, el.d_type, g_.n_embd, g_.n_ff_exp);
    const bool zero_copy = direct_weights(el, g_);
    int64_t last = -1;   // the group's last ring piece
    if (pf_on_)
        for (int q = 0; q < kStageExperts && g * kStageExperts + q < g_.n_expert; ++q)
            if (const int32_t i = pf_idx_[(size_t) l][(size_t) (g * kStageExperts + q)]; i >= 0) last = pf_base_[(size_t) l] + i;
    if (last >= 0 && !wait_ready(last, err)) return false;
    const int need = group_copy_blobs(seq);
    if (seq >= kAheadDesc) {
        cudaEventSynchronize(D.copied);
        cudaStreamWaitEvent(copy_, D.done, 0);
    }
    int64_t wait_seq = -1;
    for (int k = 0; k < need; ++k) {
        const int64_t owner = ahead_slot_owner_[(ahead_blob_issued_ + k) % ahead_blobs()];
        if (owner > wait_seq) wait_seq = owner;
    }
    if (wait_seq >= 0 && seq - wait_seq < kAheadDesc)
        cudaStreamWaitEvent(copy_, dstage_[wait_seq % kAheadDesc].done, 0);
    D.blob_lo = ahead_blob_issued_;
    D.blob_hi = ahead_blob_issued_ + need;
    int64_t cursor = D.blob_lo;
    if (!zero_copy) {
        const int off = (int) (D.blob_lo % ahead_blobs());
        const int base = (off + kStageExperts > ahead_blobs()) ? 0 : off;
        D.blobs = ahead_pool_ + (size_t) base * slot_;
        for (int k = 0; k < kStageExperts; ++k) ahead_slot_owner_[base + k] = seq;
    } else {
        D.blobs = nullptr;
    }
    int nq = 0;
    for (int q = 0; q < kStageExperts; ++q) {
        const int e = g * kStageExperts + q;
        if (e >= g_.n_expert) break;
        nq = q + 1;
        if (on_peer_[(size_t) l][(size_t) e]) {
            D.h_w_gu[q] = nullptr;
            D.h_w_dn[q] = nullptr;
            continue;
        }
        const core::ExpertTier::Source src = tier_->locate(l, e);
        if (src.dev && zero_copy) {
            D.h_w_gu[q] = src.dev;
            D.h_w_dn[q] = (const uint8_t*) src.dev + L.down_off;
            continue;
        }
        uint8_t* dst = nullptr;
        if (zero_copy) {
            const int s_idx = (int) (cursor++ % ahead_blobs());
            dst = ahead_pool_ + (size_t) s_idx * slot_;
            ahead_slot_owner_[s_idx] = seq;
        } else {
            dst = D.blobs + staged_stride(el) * (size_t) q;
        }
        if (src.dev) {
            cudaMemcpyAsync(dst, src.dev, el.blob_bytes, cudaMemcpyDeviceToDevice, copy_);
        } else if (src.pinned) {
            cudaMemcpyAsync(dst, src.pinned, el.blob_bytes, cudaMemcpyHostToDevice, copy_);
        } else {
            const int64_t pf_seq = pf_base_[(size_t) l] + pf_idx_[(size_t) l][(size_t) e];
            cudaMemcpyAsync(dst, ring_ + (size_t) (pf_seq % ring_pieces_) * slot_, el.blob_bytes, cudaMemcpyHostToDevice, copy_);
        }
        D.h_w_gu[q] = dst;
        D.h_w_dn[q] = dst + L.down_off;
    }
    ahead_blob_issued_ = D.blob_hi;
    if (zero_copy && nq > 0) {
        cudaMemcpyAsync(D.w_gu, D.h_w_gu, (size_t) nq * sizeof(void*), cudaMemcpyHostToDevice, copy_);
        cudaMemcpyAsync(D.w_dn, D.h_w_dn, (size_t) nq * sizeof(void*), cudaMemcpyHostToDevice, copy_);
    }
    cudaEventRecord(D.copied, copy_);
    if (last >= 0) {
        cudaEvent_t ev = nullptr;
        if (!pf_events_.empty()) {
            ev = pf_events_.back();
            pf_events_.pop_back();
        } else if (cudaEventCreateWithFlags(&ev, cudaEventDisableTiming) != cudaSuccess) {
            err = "deepseek41: cannot create a ring event";
            return false;
        }
        cudaEventRecord(ev, copy_);
        pf_out_.emplace_back(ev, last + 1);
    }
    ++issued_;
    return true;
}

// The routed experts of one layer for a long chunk: every group of experts is staged ahead of its products, across
// layer boundaries, so the bus copies overlap the attention and the products of the layers before. The second card
// computes its share beside them.
bool PrefillFfnImpl::routed_ahead(int il, int T, const float* x, const float* w, float* out, cudaStream_t st,
                                  std::string& err, cudaEvent_t input_ready) {
    namespace mmq = basalt::prefill::mmq;
    const int K = g_.n_used, NE = g_.n_expert;
    const int G = (NE + kStageExperts - 1) / kStageExperts;
    const ExpertLayer& el = m_.pack().experts[(size_t) il];
    const kernels::NativeExpertLayout L = kernels::native_expert_layout(el.gu_type, el.d_type, g_.n_embd, g_.n_ff_exp);
    if (L.bytes != el.blob_bytes) {
        err = "deepseek41: layer " + std::to_string(il) + " expert blob size does not match the layout";
        return false;
    }
    const int buf = il & 1;
    int32_t* const map_h = h_map_[buf];
    int32_t* const tok_h = h_tok_[buf];
    std::vector<std::vector<int32_t>> by((size_t) NE);   // pair = t * K + slot
    for (int e = 0; e < T * K; ++e) {
        if (h_ids_[e] < 0 || h_ids_[e] >= NE) {
            err = "deepseek41: router returned a bad expert id";
            return false;
        }
        by[(size_t) h_ids_[e]].push_back(e);
    }
    // lab: LAB_PROMPT_HEAT: the prompt's hottest file experts go from the card's stage back into RAM, into places of RAM experts
    // whose own copy to the card is queued already (the same stream keeps the order)
    const int tl = il - tier_lo_;
    const bool heat = core::ExpertTier::prompt_heat() > 0.0;
    std::vector<int32_t> heat_in, heat_out, card_in, card_out;
    if (heat) {
        tier_->heat_add(tl, h_ids_, T, K);
        tier_->heat_plan_card(tl, card_in, card_out);
    }
    // the main card's rows first, expert by expert (the second card's experts take none here); the second card's block
    // after them
    const std::vector<uint8_t>& away = on_peer_[(size_t) (il - tier_lo_)];
    auto here = [&](int e) { return away[(size_t) e] ? (int64_t) 0 : (int64_t) by[(size_t) e].size(); };
    int32_t tok_n = 0;
    std::vector<int64_t> start((size_t) NE + 1, 0);
    for (int e = 0; e < NE; ++e) {
        if (!away[(size_t) e]) {
            for (int32_t p : by[(size_t) e]) {
                map_h[(size_t) p] = tok_n;
                tok_h[tok_n++] = p / K;
            }
        }
        start[(size_t) e + 1] = (int64_t) tok_n;
    }
    const std::vector<int> peer = peer_order(il - tier_lo_);
    int64_t end = 0;
    const float* peer_acc = nullptr;
    if (!peer.empty() &&
        !start_peer(il, T, x, w, by, peer, (int64_t) tok_n, end, map_h, peer_acc, st, err, input_ready))
        return false;
    if (il + 1 - tier_lo_ < run_layers_) prepare_peer(il + 1);

    // Precompute every group's sub-range bounds and upload tok_all_, map_ and bnd_all_ together before the loop so the
    // compute stream never stalls behind copy_'s H2D prefetches mid-layer or right before weighted_sum_tokens.
    struct Range {
        int q0 = 0, q1 = 0;
        int64_t rows = 0, max_rows = 0;
        size_t bnd_off = 0;
    };
    std::vector<std::vector<Range>> granges((size_t) G);
    size_t bnd_total = 0;
    for (int g = 0; g < G; ++g) {
        const int e0 = g * kStageExperts, e1 = std::min(NE, e0 + kStageExperts);
        for (int q0 = e0; q0 < e1;) {
            if (here(q0) == 0) {
                ++q0;
                continue;
            }
            int q1 = q0, last = q0;
            int64_t rows = 0, max_rows = 0;
            while (q1 < e1 && (q1 == q0 || rows + here(q1) <= max_rows_)) {
                rows += here(q1);
                max_rows = std::max<int64_t>(max_rows, here(q1));
                if (here(q1) > 0) last = q1;
                ++q1;
            }
            q1 = last + 1;
            int32_t* const bnd_h = h_bnd_[buf] + bnd_total;
            for (int q = q0; q <= q1; ++q) bnd_h[q - q0] = (int32_t) (start[(size_t) q] - start[(size_t) q0]);
            granges[(size_t) g].push_back({q0, q1, rows, max_rows, bnd_total});
            bnd_total += (size_t) (q1 - q0 + 1);
            q0 = q1;
        }
    }
    if (tok_n > 0) cudaMemcpyAsync(tok_all_, tok_h, (size_t) tok_n * 4, cudaMemcpyHostToDevice, st);
    cudaMemcpyAsync(map_, map_h, (size_t) T * K * 4, cudaMemcpyHostToDevice, st);
    if (bnd_total > 0) cudaMemcpyAsync(bnd_all_, h_bnd_[buf], bnd_total * 4, cudaMemcpyHostToDevice, st);
    cudaEventRecord(h_done_[buf], st);

    const bool zero_copy = direct_weights(el, g_);
    const bool defer_next = !peer.empty() && peer_acc != nullptr && (int64_t) T * (int64_t) g_.n_embd * 4 >= (128ll << 20);
    const int tl_cur = il - tier_lo_;
    // On large-token layers where copy_ has slack, hold the next layer's H2D copies behind PeerShare::done_event() so
    // the reduced return transfer into main-card memory gets uncontested PCIe RX bandwidth.
    const int lim_layer = defer_next ? tl_cur : -1;
    if (tok_n > 0) mmq::quantize(x, nullptr, xq_tok_, el.gu_type, g_.n_embd, g_.n_embd, T, st);

    for (int g = 0; g < G; ++g) {
        while (issued_ <= consumed_)
            if (!issue_next(err)) return false;
        Stage& D = dstage_[consumed_ % kAheadDesc];
        const int e0 = g * kStageExperts;
        cudaStreamWaitEvent(st, D.copied, 0);
        for (const Range& rg : granges[(size_t) g]) {
            const int q0 = rg.q0, q1 = rg.q1;
            const int64_t rows = rg.rows, max_rows = rg.max_rows;
            const int32_t* const bnd_d = bnd_all_ + rg.bnd_off;
            const int32_t* tk = tok_all_ + start[(size_t) q0];
            const int32_t* pr = ident_ + start[(size_t) q0];
            uint8_t* blobs = zero_copy ? nullptr : (D.blobs + staged_stride(el) * (size_t) (q0 - e0));
            const void* const* w_gu = zero_copy ? (D.w_gu + (q0 - e0)) : nullptr;
            const void* const* w_dn = zero_copy ? (D.w_dn + (q0 - e0)) : nullptr;
            mmq::gather_q8(xq_tok_, T, tk, xq1_, rows, g_.n_embd, st);
            mmq::Product p;
            p.w = zero_copy ? nullptr : blobs;
            p.w_ptrs = w_gu;
            p.type = el.gu_type;
            p.w_rows = 2 * (int64_t) g_.n_ff_exp;
            p.w_cols = g_.n_embd;
            p.expert_bytes = staged_stride(el);
            p.n = q1 - q0;
            p.xq = xq1_;
            p.bounds = bnd_d;
            p.ids = ident_;
            p.total_rows = rows;
            p.max_rows = max_rows;
            p.dst = gu_;
            p.ld_dst = p.w_rows;
            ctx_.run(p, st);
            const mmq::ClampedTails tails = clamped_tails_of(el, w_gu, blobs, bnd_d, q1 - q0);
            mmq::swiglu_clamped_quantize(gu_, nullptr, xq2_, el.d_type, rows, g_.n_ff_exp, g_.clamp_exp[(size_t) il], st, &tails);
            mmq::Product d;
            d.w = zero_copy ? nullptr : (blobs + L.down_off);
            d.w_ptrs = w_dn;
            d.type = el.d_type;
            d.w_rows = g_.n_embd;
            d.w_cols = g_.n_ff_exp;
            d.expert_bytes = staged_stride(el);
            d.n = q1 - q0;
            d.xq = xq2_;
            d.bounds = bnd_d;
            d.ids = pr;
            d.total_rows = rows;
            d.max_rows = max_rows;
            d.dst = rows_;
            d.ld_dst = g_.n_embd;
            ctx_.run(d, st);
        }
        if (heat) {   // as in routed(): first the card's slots, then places in RAM
            const int here_end = e0 + kStageExperts;   // products queued up to here
            const int gone = (int) std::min<int64_t>(issued_ - (int64_t) tl * G, G) * kStageExperts;   // copies to the card queued up to here
            const auto staged = [&](int e) { return e >= e0 && e < here_end && D.h_w_gu[e - e0] != nullptr; };   // (where the group's launch read it)
            for (const int32_t e : card_in) {
                if (!staged(e)) continue;
                const auto o = std::find_if(card_out.begin(), card_out.end(), [&](int32_t v) { return v >= 0 && v < here_end; });
                if (o == card_out.end()) break;
                uint8_t* const to = tier_->heat_take_card(tl, e, *o);
                *o = -1;
                cudaMemcpyAsync(to, D.h_w_gu[e - e0], el.blob_bytes, cudaMemcpyDeviceToDevice, st);
            }
            tier_->heat_plan(tl, heat_in, heat_out);
            for (const int32_t e : heat_in) {
                if (!staged(e)) continue;
                const auto o = std::find_if(heat_out.begin(), heat_out.end(), [&](int32_t v) { return v >= 0 && v < gone && !away[(size_t) v]; });   // (the other card reads its own from RAM)
                if (o == heat_out.end()) break;
                uint8_t* const to = tier_->heat_take(tl, e, *o);
                *o = -1;
                cudaMemcpyAsync(to, D.h_w_gu[e - e0], el.blob_bytes, cudaMemcpyDeviceToHost, copy_);
            }
        }
        cudaEventRecord(D.done, st);
        ++consumed_;
        while (can_issue_next(lim_layer))
            if (!issue_next(err)) return false;
    }
    if (!peer.empty() && !active_share(tl_cur)->join(st, err)) return false;
    if (defer_next) {
        if (void* ev = active_share(tl_cur)->done_event())
            cudaStreamWaitEvent(copy_, (cudaEvent_t) ev, 0);
        const int next_lim =
            (tl_cur + 1 < run_layers_ &&
             (int64_t) layer_tokens_[(size_t) (tl_cur + 1)] * (int64_t) g_.n_embd * 4 >= (128ll << 20))
                ? (tl_cur + 1)
                : -1;
        while (can_issue_next(next_lim))
            if (!issue_next(err)) return false;
    }
    weighted_sum_tokens(rows_, map_, w, T, K, g_.n_embd, out, st, peer_acc);
    if (heat) tier_->heat_stamp(tl);
    if (m_.cards() > 1 && il == tier_lo_ + run_layers_ - 1) {   // the pinned ring is shared: this card leaves no
        stop_prefetch();                                       // read of it queued for the other card's turn
        cudaStreamSynchronize(copy_);
    }
    return true;
}

void PrefillFfnImpl::stop_prefetch() {
    if (next_reads_) {   // lab: reads that nobody waited for must not write into a ring that has another use
        if (copy_) (void) cudaStreamSynchronize(copy_);
        next_end();
    }
    if (pf_th_.joinable()) {
        {
            std::lock_guard<std::mutex> lk(pf_mu_);
            pf_stop_ = true;
        }
        pf_cv_.notify_all();
        pf_th_.join();
    }
    pf_on_ = false;
}

bool PrefillFfnImpl::read_blobs(const std::vector<core::FileReads::Blob>& blobs, std::string& err) {
    static const bool cached = std::getenv("LAB_CACHED_READS") != nullptr;   // lab: as before, for comparisons
    if (cached) {
        std::atomic<bool> ok{true};
        std::atomic<size_t> next{0};
        auto worker = [&] {
            for (size_t i; (i = next.fetch_add(1)) < blobs.size();)
                if (!platform::pread_all(m_.experts_fd(), blobs[i].dst, blobs[i].bytes, blobs[i].off)) ok = false;
        };
        std::vector<std::thread> th;
        for (int i = 1; i < std::min<int>(kReadThreads, (int) blobs.size()); ++i) th.emplace_back(worker);
        worker();
        for (std::thread& t : th) t.join();
        return ok;
    }
    if (!blob_reads_.is_open() && !blob_reads_.open(m_.pack().experts_range.path, m_.experts_fd(), err)) return false;
    blob_reads_.start(blobs);
    return blob_reads_.wait(err);
}

void PrefillFfnImpl::prefetch_loop(int nl) {
    for (int l = 0; l < nl; ++l) {
        const ExpertLayer& el = m_.pack().experts[(size_t) (tier_lo_ + l)];
        const std::vector<int>& list = pf_list_[(size_t) l];
        for (size_t i0 = 0; i0 < list.size();) {
            const int64_t s0 = pf_base_[(size_t) l] + (int64_t) i0;
            int64_t room = 0;
            {
                std::unique_lock<std::mutex> lk(pf_mu_);
                pf_cv_.wait(lk, [&] { return pf_stop_ || s0 < pf_released_ + ring_pieces_; });
                if (pf_stop_) return;
                room = pf_released_ + ring_pieces_ - s0;
            }
            const size_t i1 = std::min(list.size(), i0 + (size_t) room);
            auto at = [&](size_t i) { return ring_ + (size_t) ((pf_base_[(size_t) l] + (int64_t) i) % ring_pieces_) * slot_; };
            std::vector<core::FileReads::Blob> blobs;
            for (size_t i = i0; i < i1; ++i)
                blobs.push_back({m_.pack().experts_range.offset + el.offset + (uint64_t) list[i] * el.blob_bytes, el.blob_bytes, at(i)});
            std::string why;
            const bool ok = read_blobs(blobs, why);
            if (!ok) basalt::log::error("basalt", "deepseek41: a prompt's experts: %s", why.c_str());
            std::lock_guard<std::mutex> lk(pf_mu_);
            if (!ok) pf_failed_ = true;
            pf_ready_ = pf_base_[(size_t) l] + (int64_t) i1;
            pf_cv_.notify_all();
            i0 = i1;
        }
    }
}

}  // namespace basalt::models::deepseek41
