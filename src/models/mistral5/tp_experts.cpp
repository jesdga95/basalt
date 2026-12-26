// src/models/mistral5/tp_experts.cpp - Dual-GPU TP=2 routed-expert store public lifecycle & tier methods.
#include "models/mistral5/tp_experts_impl.hpp"

#include "basalt/core/ram_load.hpp"
#include "basalt/platform/memory.hpp"
#include "basalt/program/expert_spill.hpp"
#include <iterator>

namespace basalt::models::mistral5 {

std::vector<float> tp_layer_slot_weights(int n_layers) {
    const int n = (int) std::size(kLayerSlotWeights);
    if (n_layers != n && n_layers != n - 1) return {};
    return std::vector<float>(std::begin(kLayerSlotWeights), std::begin(kLayerSlotWeights) + n_layers);
}

uint64_t tp_cache_side_bytes(uint64_t floor, uint64_t ram_total, int n_layers, int n_expert, int pairs) {
    return floor + core::pin_mapping_bytes(ram_total) + (uint64_t) n_layers * (uint64_t) n_expert * 10 +
           (uint64_t) n_layers * (uint64_t) pairs * 4;
}

TpSlotSplit tp_split_slots(const int64_t avail[2], int n_moe, int n_expert, int top_k, bool mtp, int fixed,
                           const std::vector<float>& weights) {
    TpSlotSplit sp;
    const int64_t NE = n_expert;
    // the drafter's layer: every expert, half on each card (in proportion to what they hold when they hold less)
    if (mtp && avail[0] + avail[1] > 0) {
        const int64_t all = std::min<int64_t>(NE, avail[0] + avail[1]), half = NE / 2;
        int64_t* m = sp.mtp_n;
        m[0] = avail[0] >= half && avail[1] >= NE - half ? half : std::min(avail[0], all * avail[0] / (avail[0] + avail[1]));
        m[1] = std::min(avail[1], all - m[0]);
        m[0] = std::min(avail[0], all - m[1]);
    }
    // the main layers: each card's room spread by the layer weights (a fixed count a layer split 50/50 when asked)
    std::vector<float> wts;
    if ((int) weights.size() >= n_moe) wts.assign(weights.begin(), weights.begin() + n_moe);
    const int64_t nm = std::max(n_moe, 1);
    for (int r = 0; r < 2; ++r) {
        const int64_t room = std::max<int64_t>(0, avail[r] - sp.mtp_n[r]);
        int64_t per = fixed >= 0 ? (r == 0 ? (fixed + 1) / 2 : fixed / 2) : room / nm;
        if (fixed >= 0 && per * nm > room) {
            sp.short_of[r] = room / nm;
            per = room / nm;
        }
        per = std::min<int64_t>(per, NE);
        sp.counts[r] = (wts.empty() || fixed >= 0) ? std::vector<int64_t>((size_t) n_moe, per)
                                                   : core::policy::layer_slots(per, wts, std::min<int64_t>(per, top_k), NE);
    }
    for (size_t l = 0; l < (size_t) n_moe; ++l)   // NE experts a layer across both cards at most
        while (sp.counts[0][l] + sp.counts[1][l] > NE) --sp.counts[sp.counts[0][l] > sp.counts[1][l] ? 0 : 1][l];
    return sp;
}

TpExpertStore::TpExpertStore() : impl_(std::make_unique<Impl>()) {}
TpExpertStore::~TpExpertStore() = default;

bool TpExpertStore::open(const Config& cfg, TpWorker& worker, core::LoadPlan& reads, std::string& err) {
    Impl& p = *impl_;
    p.cfg = cfg;
    p.NL = cfg.n_layers, p.NM = cfg.n_moe, p.NE = cfg.n_expert, p.k = cfg.top_k, p.width = cfg.n_latent;
    p.rows_cap = cfg.window_rows;
    p.pairs = p.rows_cap * p.k;
    p.mtp = p.NL == p.NM + 1;
    p.dev[0] = cfg.dev0, p.dev[1] = cfg.dev1;
    p.floor_bytes = (uint64_t) std::max(cfg.vram_reserve_mib, 0) << 20;
    uint64_t max_blob = 0;
    for (const ExpertLayer& el : cfg.layers) max_blob = std::max(max_blob, el.blob_bytes);
    if (p.NL <= 0 || p.NL > 64 || (p.NL != p.NM && !p.mtp) || (int) cfg.layers.size() != p.NL || p.NE <= 0 ||
        p.k <= 0 || p.k > 16 || p.rows_cap < kRows || p.rows_cap > kBatchCap || cfg.slot_bytes < max_blob ||
        !worker.active())
        return refuse(err, "the geometry or the worker does not fit the store");
    // the hotness order: the profile's ranking (its slice when the drafter's layer is left out), else natural order
    if (!cfg.expert_profile.empty()) {
        uint64_t bytes = 0;
        if (!platform::file_size(cfg.expert_profile, bytes))
            return refuse(err, "cannot read the expert profile " + cfg.expert_profile);
        const int total = cfg.profile_layers > 0 ? cfg.profile_layers : p.NL;
        std::vector<std::pair<int32_t, int32_t>> ranked;
        int64_t slots = 0;
        if (!core::read_expert_profile(core::FileRange{cfg.expert_profile, 0, bytes}, total, p.NE, ranked, slots, err) ||
            !core::build_expert_rank(ranked, total, cfg.profile_layers > 0 ? cfg.profile_layer_lo : 0, p.NL, p.NE, p.rank, err))
            return false;
    }
    // the CPU pool and its formats
    p.act_stride = cpu::native_act_stride();
    for (const ExpertLayer& el : cfg.layers) {
        cpu::NativeFmt f;
        if (!cpu::native_fmt(el.gu_type, el.d_type, p.width, cfg.n_ff_exp, f, err)) return false;
        if (cfg.clamp > 0) cpu::native_fmt_gateless(f, cfg.clamp);
        p.act_stride = std::max(p.act_stride, f.act_bytes);
        p.fmt.push_back(f);
    }
    p.act_stride = (p.act_stride + 63) / 64 * 64;
    const cpu::PoolAffinity aff = cfg.pool_affinity_given ? cfg.pool_affinity : cpu::PoolAffinity::All;
    p.pool = std::make_unique<cpu::ExpertPool>(cpu::start_pool_workers(cfg.pool_workers, cfg.pool_affinity_given, aff), aff);
    // the RAM tier: every expert of every layer, one span a layer, read in the start's one pass
    for (int l = 0; l < p.NL; ++l) p.ram_total += core::ram_padded(p.blob_bytes(l) * (uint64_t) p.NE);
    if (!tp_ram_fits(p.ram_total, cfg.resident_budget, platform::pinnable_memory(), cfg.host_staging,
                     platform::ram_reserve(), err)) return false;
    const bool huge = !core::pin_reaches_cma(p.ram_total);
    p.ram.resize((size_t) p.NL);
    const int file = reads.file_fd(cfg.fd);
    for (int l = 0; l < p.NL; ++l) {
        const uint64_t span = p.blob_bytes(l) * (uint64_t) p.NE;
        if (!p.ram[(size_t) l].allocate(span, true, huge, /*all_devices=*/true))
            return refuse(err, "cannot allocate the RAM expert tier (" + std::to_string(p.ram_total >> 20) + " MiB)");
        core::LoadItem it;
        it.file = file;
        it.off = cfg.experts_range.offset + cfg.layers[(size_t) l].offset;
        it.bytes = span;
        it.host = p.ram[(size_t) l].data();
        reads.add(it);
    }
    reads.planned_ram_bytes += p.ram_total;
    const size_t tn = p.tab_n();
    p.owner.assign(tn, kCpu), p.on_gpu.assign(tn, 0), p.slot.assign(tn, -1);
    p.looks.assign(tn, 0), p.uses.assign(tn, 0), p.stamp.assign(tn, 0);
    for (int b = 0; b < 2; ++b) p.kept[b].assign((size_t) p.rows_cap, 0);
    p.quant.assign((size_t) p.rows_cap, 0);
    p.ids_snap.assign((size_t) p.pairs, -1);
    p.jobs.resize((size_t) p.pairs);
    p.job_of.assign((size_t) p.NE, -1);
    return p.size_caches(worker, err);
}

bool TpExpertStore::attach(TpWorker& worker, std::string& err) {
    Impl& p = *impl_;
    p.pins = core::pin_ram_spans(p.ram, /*mapped=*/false);
    p.pinned.assign((size_t) p.NL, 0);
    int unpinned = 0;
    for (size_t l = 0; l < (size_t) p.NL; ++l) {
        p.pinned[l] = l < p.pins.size() && (p.pins[l].registered_bytes > 0 || p.ram[l].allocation_pinned());
        unpinned += !p.pinned[l];
    }
    if (unpinned)
        basalt::log::warn("basalt mistral5", "tensor-mode experts: %d of %d RAM layers not pinned (never promoted)", unpinned, p.NL);
    p.acts = (uint8_t*) platform::alloc_aligned(p.act_stride * (size_t) p.rows_cap, 64);
    if (!p.acts) return refuse(err, "cannot allocate the CPU activations");
    if (!p.alloc_tables(worker, err)) return false;
    std::vector<int32_t> filled[2];
    for (int l = 0; l < p.NL; ++l) {
        size_t used[2] = {0, 0};
        for (int rr = 0; rr < p.NE; ++rr)
            for (const int r : {snake(rr), 1 - snake(rr)}) {
                const std::vector<int32_t>& ls = p.lslots[r][(size_t) l];
                if (used[r] >= ls.size()) continue;
                p.assign(l, p.ranked(l, rr), r, ls[used[r]]); filled[r].push_back(ls[used[r]++]); break;
            }
    }
    std::vector<uint64_t> bbs((size_t) p.NL);
    for (int l = 0; l < p.NL; ++l) bbs[(size_t) l] = p.blob_bytes(l);
    p.sparse_down_on = tp_ex_sparse::enable_sparse_down(p.NL, p.NE, p.width, p.cfg.n_ff_exp, bbs, p.ram, p.fmt,
                                                        p.down_off, p.down_bytes);
    if (!p.fill(worker, filled, err)) return false;
    const uint64_t all = p.all_layers_mask();
    p.place(worker, all);
    if (!p.upload(nullptr, nullptr, worker, err, all)) return false;
    bool synced[2] = {true, true};
    for (int r = 0; r < 2; ++r) p.on_rank(r, worker, [&] { synced[r] = cudaStreamSynchronize(nullptr) == cudaSuccess; });
    if (!synced[0] || !synced[1]) return refuse(err, "the tables did not upload");
    if (!p.cfg.peer_devs.empty()) {
        core::PeerExperts::set_capacity(p.rows_cap * p.k);
        p.peer_L = kernels::native_expert_layout(39, 39, p.width, p.cfg.n_ff_exp);
        kernels::native_expert_gateless(p.peer_L, p.cfg.clamp);
        p.peer_L.colmajor_down = p.sparse_down_on;
        p.layer_peer.assign((size_t) p.NL, -1);
        const int np = (int) p.cfg.peer_devs.size();
        p.peers.resize((size_t) np);
        int64_t total_peer_ex = 0;
        for (int pi = 0; pi < np; ++pi) {
            const int pdev = p.cfg.peer_devs[(size_t) pi];
            p.peers[(size_t) pi] = std::make_unique<core::PeerExperts>();
            core::PeerExperts& pr = *p.peers[(size_t) pi];
            if (!pr.open_plain(pdev, p.NL, p.NE, p.width, p.cfg.n_ff_exp, p.out_m, err))
                return refuse(err, "tp2 peer open_plain GPU " + std::to_string(pdev) + ": " + err);
            pr.set_lead_quantizer(true);
            std::vector<std::pair<int, int>> picks;
            std::vector<int64_t> sbytes;
            const uint64_t room = pr.room();
            uint64_t used_b = 0;
            for (int l = 0; l < p.NM; ++l) {
                const uint64_t bb = p.blob_bytes(l);
                const uint64_t sb = (bb + 255ull) & ~255ull;
                int cold_i = 0;
                for (int e = 0; e < p.NE; ++e) {
                    if (p.owner[(size_t) l * p.NE + e] != kCpu) continue;
                    if ((cold_i++ % np) != pi) continue;
                    if (used_b + sb + (256ull << 20) > room) continue;
                    picks.emplace_back(l, e);
                    sbytes.push_back((int64_t) sb);
                    used_b += sb;
                }
            }
            // Shadow-cache the coldest main-GPU experts (first evicted by KV growth / prompt lend()) in spare peer VRAM.
            constexpr uint64_t kShadowMargin = 768ull << 20;
            size_t shadow_n = 0;
            if (used_b + kShadowMargin < room) {
                std::vector<std::pair<int, int>> main_ex;
                main_ex.reserve((size_t) p.NM * p.NE / 2);
                for (int l = 0; l < p.NM; ++l)
                    for (int e = 0; e < p.NE; ++e)
                        if (p.owner[(size_t) l * p.NE + e] != kCpu) main_ex.emplace_back(l, e);
                std::sort(main_ex.begin(), main_ex.end(), [&](auto a, auto b) {
                    const size_t ia = (size_t) a.first * p.NE + a.second, ib = (size_t) b.first * p.NE + b.second;
                    const uint32_t ra = ia < p.rank.size() ? p.rank[ia] : (uint32_t) p.slot[ia];
                    const uint32_t rb = ib < p.rank.size() ? p.rank[ib] : (uint32_t) p.slot[ib];
                    return ra > rb;
                });
                int sh_i = 0;
                for (const auto& [l, e] : main_ex) {
                    if ((sh_i++ % np) != pi) continue;
                    const uint64_t sb = (p.blob_bytes(l) + 255ull) & ~255ull;
                    if (used_b + sb + kShadowMargin > room) break;
                    picks.emplace_back(l, e);
                    sbytes.push_back((int64_t) sb);
                    used_b += sb;
                    ++shadow_n;
                }
            }
            if (!picks.empty()) {
                if (!pr.open_slots(sbytes, err))
                    return refuse(err, "tp2 peer open_slots GPU " + std::to_string(pdev) + ": " + err);
                const core::OnDevice on(pdev);
                for (size_t idx = 0; idx < picks.size(); ++idx) {
                    const int l = picks[idx].first, e = picks[idx].second;
                    if (cudaMemcpy(pr.slot_ptr((int32_t) idx), p.host_blob(l, e), p.blob_bytes(l),
                                   cudaMemcpyHostToDevice) != cudaSuccess)
                        return refuse(err, "tp2 peer upload failed on GPU " + std::to_string(pdev));
                    pr.admit(l, e, (int32_t) idx);
                }
                if (!pr.preload_kernels(err))
                    return refuse(err, "tp2 peer preload_kernels GPU " + std::to_string(pdev) + ": " + err);
            }
            total_peer_ex += (int64_t) picks.size();
            basalt::log::info("basalt mistral5", "tp2 peer GPU %d: %zu experts resident (%zu shadow, %.2f GiB)",
                              pdev, picks.size(), shadow_n, (double) used_b / 1073741824.0);
        }
        basalt::log::info("basalt mistral5", "tp2 peer offload active: %lld experts on %d peer cards (lru-frozen, kv-elastic)",
                          (long long) total_peer_ex, np);
    }
    p.server = std::thread([&p] { p.serve(); });
    int64_t n[3] = {0, 0, 0};
    for (const uint8_t o : p.owner) ++n[o];
    basalt::log::info("basalt mistral5", "tensor-mode experts: %lld on GPU %d, %lld on GPU %d, %lld through rank 0's doorbell "
                      "(%d pool workers, RAM tier %.1f GiB)", (long long) n[0], p.dev[0], (long long) n[1], p.dev[1],
                      (long long) n[2], p.pool->workers(), (double) p.ram_total / 1073741824.0);
    return true;
}

const unsigned long long* TpExpertStore::tab(int rank, int layer) const { return impl_->d_tab[rank & 1] + (size_t) layer * impl_->NE; }
const unsigned long long* TpExpertStore::ring_tab_r0(int layer) const { return impl_->d_ring + (size_t) layer * impl_->NE; }
const uint8_t* TpExpertStore::own_mask(int rank, int layer) const { return impl_->d_mask[rank & 1] + (size_t) layer * impl_->NE; }
const uint8_t* TpExpertStore::resident_dev(int rank, int l, int e) const {
    const Impl& p = *impl_;
    const size_t idx = (size_t) l * p.NE + e;
    return rank >= 0 && rank <= 1 && p.owner[idx] == rank ? p.slot_ptr(rank, p.slot[idx]) : nullptr;
}
const std::vector<int>& TpExpertStore::peer_devs() const { return impl_->cfg.peer_devs; }
int TpExpertStore::peer_card_index(int l) const {
    return (l >= 0 && l < (int) impl_->layer_peer.size()) ? impl_->layer_peer[(size_t) l] : -1;
}
const uint8_t* TpExpertStore::peer_resident_dev(int ci, int l, int e) const {
    if (ci < 0 || ci >= (int) impl_->peers.size() || !impl_->peers[(size_t) ci]) return nullptr;
    return impl_->peers[(size_t) ci]->slot_ptr(l, e);
}
const uint8_t* TpExpertStore::peer_resident_dev(int l, int e) const {
    for (size_t ci = 0; ci < impl_->peers.size(); ++ci)
        if (const uint8_t* p = peer_resident_dev((int) ci, l, e)) return p;
    return nullptr;
}
const uint8_t* TpExpertStore::host_blob(int l, int e) const { return impl_->host_blob(l, e); }
bool TpExpertStore::host_pinned(int l, int) const { return (size_t) l < impl_->pinned.size() && impl_->pinned[(size_t) l]; }

bool TpExpertStore::begin_window(cudaStream_t st0, cudaStream_t st1, TpWorker& worker, std::string& err) {
    Impl& p = *impl_;
    if (failed(err)) return false;
    p.wake();
    p.close_logs();   // the windows before have run: their logs may be learned
    return p.ready(st0, st1, worker, err, false);
}

void TpExpertStore::ring_r0(int l, int rows, const float* x, const int32_t* ids, cudaStream_t st0) {
    Impl& p = *impl_;
    moe_ring(ids, rows, p.k, ring_tab_r0(l), x, p.width, l, p.x_dev, p.ids_dev, p.bell_dev, p.seq, st0);
}

void TpExpertStore::log_ids_r0(int l, int rows, const int32_t* ids, cudaStream_t side0) {
    Impl& p = *impl_;
    const cudaError_t ce = cudaMemcpyAsync(p.d_log + (size_t) l * p.pairs, ids, (size_t) rows * p.k * sizeof(int32_t), cudaMemcpyDeviceToDevice, side0);
    if (ce != cudaSuccess) p.fail(std::string("choice log copy: ") + cudaGetErrorString(ce));
}

void TpExpertStore::mark_done(int rank, int l, cudaStream_t side) {
    Impl& p = *impl_;
    if (l < 0 || l >= p.NM || ((l + 1) % 4 != 0 && l + 1 < p.NM)) return;
    if (const cudaError_t ce = record(p.done_ev[rank & 1][(size_t) (l / 4)], side); ce != cudaSuccess)
        p.fail(std::string("rank ") + std::to_string(rank & 1) + " layer event: " + cudaGetErrorString(ce));
}

TpExpertStore::DoorbellR0 TpExpertStore::doorbell_r0() const { return {impl_->out_dev, impl_->bell_dev, impl_->seq}; }

void TpExpertStore::issue_copies(TpWorker& worker) { impl_->learn(); impl_->issue(worker); }

bool TpExpertStore::prepare_behind_draft(TpWorker& worker, std::string& err) {
    Impl& p = *impl_;
    if (failed(err)) return false;
    const uint64_t main_mask = p.NM < 64 ? ((1ull << p.NM) - 1ull) : ~0ull;
    const uint64_t mask = p.dirty_mask & main_mask;
    if (mask == 0) return true;
    p.place(worker, mask);
    return p.upload(nullptr, nullptr, worker, err, mask, /*bg_copy=*/true);
}

void TpExpertStore::end_window_r0(int rows, cudaStream_t st0) {
    Impl& p = *impl_;
    // a free buffer, else the older one (its window's choices are dropped)
    const int b = p.log_rows[0] <= 0 ? 0 : p.log_rows[1] <= 0 ? 1 : (p.log_seq[0] < p.log_seq[1] ? 0 : 1);
    p.log_rows[b] = std::min(rows, p.rows_cap);
    p.log_closed[b] = false;
    p.log_seq[b] = ++p.log_next;
    p.log_last = b;
    std::fill(p.kept[b].begin(), p.kept[b].end(), (uint8_t) 0);
    p.log_on[b] = p.on_gpu;
    cudaError_t ce = cudaMemcpyAsync(p.h_log[b], p.d_log, (size_t) p.NL * p.pairs * sizeof(int32_t), cudaMemcpyDeviceToHost, st0);
    if (ce == cudaSuccess) ce = record(p.log_ev[b], st0);
    if (ce == cudaSuccess) ce = record(p.win_ev, st0);
    if (ce == cudaSuccess) p.win_armed = true;
    if (ce != cudaSuccess) p.fail(std::string("choice log read-back: ") + cudaGetErrorString(ce));
}

void TpExpertStore::settle_rows(int row0, int kept) {
    Impl& p = *impl_;
    const int b = p.log_last;
    if (b < 0 || p.log_rows[b] <= 0) return;
    for (int r = std::max(row0, 0); r < row0 + kept && r < p.log_rows[b]; ++r) p.kept[b][(size_t) r] = 1;
}

bool TpExpertStore::prompt_begin(cudaStream_t st0, cudaStream_t st1, TpWorker& worker, std::string& err) {
    Impl& p = *impl_;
    if (failed(err)) return false;
    p.settle(worker); p.close_logs(); p.learn(); p.issue(worker); p.settle(worker);
    return !failed(err) && p.ready(st0, st1, worker, err, true);
}

bool TpExpertStore::lend(uint64_t need_r0, uint64_t need_r1, TpWorker& worker, bool allow_mtp) {
    Impl& p = *impl_;
    p.settle(worker);
    uint64_t fr[2];
    if (!p.free_bytes(worker, fr)) return false;
    const uint64_t need[2] = {need_r0, need_r1};
    int64_t keep_main[2] = {-1, -1}, keep_mtp[2] = {-1, -1};
    for (int r = 0; r < 2; ++r) {   // decided for both cards before either gives anything back
        const uint64_t want = need[r] + p.floor_bytes;
        if (need[r] == 0 || fr[r] >= want) continue;
        int64_t short_b = (int64_t) (want - fr[r]);
        if (allow_mtp && p.mtp_cache[r].valid() && p.mtp_cache[r].segmented() && p.mtp_cache[r].mapped_bytes() > 0) {
            const int64_t mm = p.mtp_cache[r].mapped_bytes();
            if (short_b <= mm) {
                keep_mtp[r] = p.mtp_cache[r].seg_start_below(mm - short_b + 1);
                if (keep_mtp[r] < 0) keep_mtp[r] = 0;
                short_b = 0;
            } else {
                keep_mtp[r] = 0;
                short_b -= mm;
            }
        }
        if (short_b > 0) {
            if (!p.cache[r].valid() || !p.cache[r].segmented() || short_b > p.cache[r].mapped_bytes()) return false;
            keep_main[r] = p.cache[r].seg_start_below(p.cache[r].mapped_bytes() - short_b + 1);
            if (keep_main[r] < 0) return false;
        }
    }
    std::vector<std::pair<int32_t, int32_t>> moves[2];
    for (int r = 0; r < 2; ++r) {
        if (keep_main[r] >= 0 || keep_mtp[r] >= 0) {
            const int64_t km = keep_main[r] >= 0 ? p.cache[r].slots_after_shrink(keep_main[r]) : -1;
            const int64_t kt = keep_mtp[r] >= 0 ? p.mtp_cache[r].slots_after_shrink(keep_mtp[r]) : -1;
            p.plan_compact(r, km, kt, moves[r]);
        }
    }
    bool ok0 = true, ok1 = true;
    worker.run_pair(
        [&] { const core::OnDevice on(p.dev[0]); if (keep_main[0] >= 0 || keep_mtp[0] >= 0) ok0 = p.exec_compact_shrink(0, keep_main[0], keep_mtp[0], moves[0]); },
        [&] { if (keep_main[1] >= 0 || keep_mtp[1] >= 0) ok1 = p.exec_compact_shrink(1, keep_main[1], keep_mtp[1], moves[1]); });
    p.dirty_mask = p.all_layers_mask();
    ++p.gen;
    return ok0 && ok1;
}

void TpExpertStore::lend_all(TpWorker& worker) {
    Impl& p = *impl_;
    p.settle(worker);
    for (size_t idx = 0; idx < p.tab_n(); ++idx) {
        if (const uint8_t o = p.owner[idx]; o != kCpu) {
            p.evicted[o].emplace_back((int) (idx / p.NE), (int) (idx % p.NE));
            p.evict((int) (idx / p.NE), (int) (idx % p.NE));
        }
    }
    for (int r = 0; r < 2; ++r) {
        if ((p.cache[r].valid() && p.cache[r].segmented()) || (p.mtp_cache[r].valid() && p.mtp_cache[r].segmented()))
            p.shrink_cache(r, 0, worker);
    }
    p.dirty_mask = p.all_layers_mask();
    ++p.gen;
}

bool TpExpertStore::reclaim(TpWorker& worker, std::string& err, bool restore) {
    Impl& p = *impl_;
    p.settle(worker);
    uint64_t fr[2];
    if (!p.free_bytes(worker, fr)) return refuse(err, "cannot query free device memory for reclaim");
    int64_t gained[2] = {0, 0};
    auto grow_r = [&](int r) {
        const bool hm = p.mtp_cache[r].valid() && p.mtp_cache[r].segmented();
        const bool hc = p.cache[r].valid() && p.cache[r].segmented();
        if (!hm && !hc) return;
        const int64_t mm = hm ? p.mtp_cache[r].mapped_bytes() : 0, fm = hm ? p.mtp_cache[r].full_bytes() : 0;
        const int64_t mc = hc ? p.cache[r].mapped_bytes() : 0, fc = hc ? p.cache[r].full_bytes() : 0;
        const int64_t lent = (fm - mm) + (fc - mc);
        if (lent <= 0) { p.shrunk[r] = false; return; }
        int64_t room = fr[r] > p.floor_bytes ? (int64_t) (fr[r] - p.floor_bytes) : 0;
        std::string e;
        bool ok = true;
        if (hm && mm < fm && room > 0) {
            const bool all_m = room >= fm - mm;
            ok = p.mtp_cache[r].grow(all_m ? INT64_MAX : mm + room, e);
            const int64_t gm = p.mtp_cache[r].mapped_bytes() - mm;
            gained[r] += gm;
            room = std::max<int64_t>(0, room - gm);
        }
        if (ok && hc && mc < fc && room > 0) {
            const bool all_c = room >= fc - mc;
            ok = p.cache[r].grow(all_c ? INT64_MAX : mc + room, e);
            gained[r] += p.cache[r].mapped_bytes() - mc;
        }
        const bool all = (!hm || p.mtp_cache[r].mapped_bytes() >= fm) && (!hc || p.cache[r].mapped_bytes() >= fc);
        p.shrunk[r] = !all;
        // A grow that succeeds stops short only where the room ends (the KV cache keeps the rest): expected, not a warning.
        if (!ok || (gained[r] > 0 && !all))
            (ok ? basalt::log::info : basalt::log::warn)(
                "basalt mistral5", "GPU %d expert tier takes back %.2f of %.2f GiB lent (%lld MiB free)%s%s", p.dev[r],
                (double) gained[r] / 1073741824.0, (double) lent / 1073741824.0, (long long) (fr[r] >> 20),
                ok ? "" : ": ", e.c_str());
    };
    worker.run_pair([&] { const core::OnDevice on(p.dev[0]); grow_r(0); }, [&] { grow_r(1); });
    bool has_empty = false;
    if (restore && gained[0] + gained[1] == 0) {
        for (int r = 0; r < 2 && !has_empty; ++r)
            for (int l = 0; l < p.NL && !has_empty; ++l)
                if (p.empty_slot(r, l) >= 0) has_empty = true;
    }
    if (gained[0] + gained[1] == 0 && !has_empty) {
        if (!restore) { p.evicted[0].clear(); p.evicted[1].clear(); }
        return true;
    }
    p.dirty_mask = p.all_layers_mask();
    ++p.gen;
    if (restore) return p.refill(worker, err);
    p.evicted[0].clear();
    p.evicted[1].clear();
    return true;
}

void TpExpertStore::shrink(TpWorker& worker) { lend_all(worker); }

void TpExpertStore::grow(TpWorker& worker) {
    if (closed_wanted(0, 0) > 0) {
        if (std::string e; !reclaim(worker, e, true))
            basalt::log::error("basalt mistral5", "tensor-mode experts: %s", e.c_str());
    }
}

uint64_t TpExpertStore::closed_wanted(uint64_t free0, uint64_t free1) const {
    const Impl& p = *impl_;
    const uint64_t fr[2] = {free0, free1};
    uint64_t need = 0;
    for (int r = 0; r < 2; ++r) {
        int64_t gap = 0;
        if (p.cache[r].valid() && p.cache[r].segmented()) gap += p.cache[r].full_bytes() - p.cache[r].mapped_bytes();
        if (p.mtp_cache[r].valid() && p.mtp_cache[r].segmented()) gap += p.mtp_cache[r].full_bytes() - p.mtp_cache[r].mapped_bytes();
        if (gap > 0 && (uint64_t) gap + p.floor_bytes > fr[r])
            need = std::max(need, (uint64_t) gap + p.floor_bytes - fr[r]);
    }
    return need;
}

uint64_t TpExpertStore::generation() const { return impl_->gen; }
bool TpExpertStore::sparse_down() const { return impl_->sparse_down_on; }
size_t TpExpertStore::down_off() const { return impl_->down_off; }
bool TpExpertStore::off_card() const { return impl_->server.joinable(); }
bool TpExpertStore::frozen() const { return impl_->cfg.diag_tier_frozen; }
uint64_t TpExpertStore::free_floor() const { return impl_->floor_bytes; }

bool TpExpertStore::failed(std::string& err) const {
    std::lock_guard<std::mutex> lk(impl_->err_mu);
    if (impl_->error.empty()) return false;
    err = "mistral5: tensor-mode experts: " + impl_->error;
    return true;
}
int64_t TpExpertStore::gpu_slots(int rank) const {
    if (rank < 0) return gpu_slots(0) + gpu_slots(1);
    const Impl& p = *impl_;
    const int r = rank & 1;
    return (p.cache[r].valid() ? p.cache[r].slots() : 0) + (p.mtp_cache[r].valid() ? p.mtp_cache[r].slots() : 0);
}
uint64_t TpExpertStore::gpu_bytes(int rank) const {
    if (rank < 0) return gpu_bytes(0) + gpu_bytes(1);
    const Impl& p = *impl_;
    const int r = rank & 1;
    return (p.cache[r].valid() ? (uint64_t) p.cache[r].bytes() : 0) +
           (p.mtp_cache[r].valid() ? (uint64_t) p.mtp_cache[r].bytes() : 0);
}
uint64_t TpExpertStore::ram_bytes() const { return impl_->ram_total; }
int64_t TpExpertStore::hits() const { return impl_->hits.load(std::memory_order_relaxed); }
int64_t TpExpertStore::lookups() const { return impl_->lookups.load(std::memory_order_relaxed); }
int64_t TpExpertStore::offloaded() const { return impl_->offloaded.load(std::memory_order_relaxed); }
std::string TpExpertStore::info_words(const char* kv_str) const {
    // every routed expert lives in the shared RAM tier (or a card cache): nothing stays on the SSD
    const program::ExpertSpill spill{0, (int64_t) impl_->NL * impl_->NE, 0};
    std::string s = "expert_slots=" + std::to_string(gpu_slots(-1)) + " expert_slots_primary=" + std::to_string(gpu_slots(0)) +
                    " ram_experts_mib=" + std::to_string(ram_bytes() >> 20) + " " + program::spill_words(spill);
    return kv_str && *kv_str ? s + " " + kv_str : s;
}
std::vector<model::ModelSession::CardExperts> TpExpertStore::experts_by_card() const { return {{impl_->dev[0], gpu_slots(0), gpu_bytes(0)}, {impl_->dev[1], gpu_slots(1), gpu_bytes(1)}}; }

}  // namespace basalt::models::mistral5
