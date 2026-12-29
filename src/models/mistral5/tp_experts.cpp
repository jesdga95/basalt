// src/models/mistral5/tp_experts.cpp - Dual-GPU TP=2 routed-expert store public lifecycle & tier methods.
#include "models/mistral5/tp_experts_impl.hpp"
#include "models/mistral5/tp_refill.hpp"

#include "basalt/core/ram_load.hpp"
#include "basalt/platform/memory.hpp"
#include "basalt/program/expert_spill.hpp"
#include <iterator>
#if defined(BASALT_ARCH_X86)
#include <immintrin.h>
#endif

namespace basalt::models::mistral5 {

namespace tp_ex_homes {

void stream_copy(void* dst, const void* src, size_t bytes) {
#if defined(BASALT_ARCH_X86)
    auto* d = static_cast<uint8_t*>(dst);
    const auto* s = static_cast<const uint8_t*>(src);
    const size_t head = (16u - (reinterpret_cast<uintptr_t>(d) & 15u)) & 15u;
    if (bytes >= 64 && head < bytes) {
        if (head > 0) {
            std::memcpy(d, s, head);
            d += head; s += head; bytes -= head;
        }
        const size_t vec = bytes & ~size_t{63};
        for (size_t i = 0; i < vec; i += 64) {
            const __m128i v0 = _mm_loadu_si128(reinterpret_cast<const __m128i*>(s + i));
            const __m128i v1 = _mm_loadu_si128(reinterpret_cast<const __m128i*>(s + i + 16));
            const __m128i v2 = _mm_loadu_si128(reinterpret_cast<const __m128i*>(s + i + 32));
            const __m128i v3 = _mm_loadu_si128(reinterpret_cast<const __m128i*>(s + i + 48));
            _mm_stream_si128(reinterpret_cast<__m128i*>(d + i), v0);
            _mm_stream_si128(reinterpret_cast<__m128i*>(d + i + 16), v1);
            _mm_stream_si128(reinterpret_cast<__m128i*>(d + i + 32), v2);
            _mm_stream_si128(reinterpret_cast<__m128i*>(d + i + 48), v3);
        }
        d += vec; s += vec; bytes -= vec;
        platform::store_fence();
    }
    if (bytes > 0) std::memcpy(d, s, bytes);
#else
    std::memcpy(dst, src, bytes);
#endif
}

}  // namespace tp_ex_homes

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
    // Size RAM tier (full-RAM when it fits, else unbacked VRAM homes with off-card experts + swap spares in RAM).
    uint64_t full_ram = 0;
    for (int l = 0; l < p.NL; ++l) full_ram += core::ram_padded(p.blob_bytes(l) * (uint64_t) p.NE);
    const uint64_t pinnable = platform::pinnable_memory(), reserve = platform::ram_reserve();
    std::string full_err;
    const bool full_fits = tp_ram_fits(full_ram, cfg.resident_budget, pinnable, cfg.host_staging, reserve, full_err);
    const int file = reads.file_fd(cfg.fd);
    auto plan_for_ram = [&](const uint64_t fr[2], uint64_t ram_est, TpSlotSplit& out, int64_t stage_out[2],
                            int64_t short_out[2], std::string& e) -> bool {
        const uint64_t side = tp_cache_side_bytes(p.floor_bytes, ram_est, p.NL, p.NE, p.pairs);
        int64_t avail[2], plan_avail[2];
        const uint64_t need[2] = {cfg.need_r0, cfg.need_r1};
        for (int r = 0; r < 2; ++r)
            avail[r] = fr[r] > need[r] + side ? (int64_t) ((fr[r] - need[r] - side) / cfg.slot_bytes) : 0;
        tp_reserve_stage_slots(avail, p.NM, p.NE, p.mtp, !cfg.diag_tier_frozen, cfg.expert_cache, plan_avail, stage_out);
        return tp_plan_split(out, plan_avail, p.NM, p.NE, cfg.top_k, p.mtp, cfg.expert_cache, cfg.diag_tier_vram,
                             cfg.layer_weights, fr[0] + fr[1], cfg.vram_reserve_mib, e, short_out);
    };
    auto init_tables = [&] {
        const size_t tn = p.tab_n();
        p.owner.assign(tn, kCpu), p.on_gpu.assign(tn, 0), p.slot.assign(tn, -1);
        p.looks.assign(tn, 0), p.uses.assign(tn, 0), p.stamp.assign(tn, 0), p.promo_busy.assign(tn, 0);
        for (int b = 0; b < 2; ++b) p.kept[b].assign((size_t) p.rows_cap, 0);
        p.quant.assign((size_t) p.rows_cap, 0);
        p.ids_snap.assign((size_t) p.pairs, -1);
        p.jobs.resize((size_t) p.pairs);
        p.job_of.assign((size_t) p.NE, -1);
    };
    auto warn_short = [&](const int64_t short_of[2]) {
        for (int r = 0; r < 2; ++r)
            if (short_of[r] >= 0)
                basalt::log::warn("basalt mistral5", "gpu-mode tensor experts: GPU %d holds %lld of the %lld asked a layer",
                                  p.dev[r], (long long) short_of[r], (long long) (r == 0 ? (cfg.diag_tier_vram + 1) / 2 : cfg.diag_tier_vram / 2));
    };
    if (full_fits) {
        p.homes_mode = false;
        p.ram_total = full_ram;
        p.ram_used.assign((size_t) p.NL, p.NE);
        p.ram_cap.assign((size_t) p.NL, p.NE);
        p.has_spare.assign((size_t) p.NL, 0);
        const bool huge = !core::pin_reaches_cma(p.ram_total);
        p.ram.resize((size_t) p.NL);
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
        init_tables();
        uint64_t fr[2];
        if (!p.free_bytes(worker, fr)) return refuse(err, "cannot read the cards' free memory");
        TpSlotSplit sp;
        int64_t stage_n[2] = {0, 0}, short_of[2] = {-1, -1};
        if (!plan_for_ram(fr, p.ram_total, sp, stage_n, short_of, err)) return false;
        warn_short(short_of);
        return p.open_caches(sp, stage_n, worker, err);
    }
    p.homes_mode = true;
    uint64_t fr[2];
    if (!p.free_bytes(worker, fr)) return refuse(err, "cannot read the cards' free memory");
    TpSlotSplit sp0, sp;
    int64_t stage0[2] = {0, 0}, stage_n[2] = {0, 0}, short_of[2] = {-1, -1};
    if (!plan_for_ram(fr, full_ram, sp0, stage0, short_of, err)) return false;
    const uint64_t est_ram = tp_homes_ram_bytes(cfg.layers, p.NE, sp0, !cfg.diag_tier_frozen, core::ram_padded);
    if (!plan_for_ram(fr, est_ram, sp, stage_n, short_of, err)) return false;
    p.ram_total = tp_homes_ram_bytes(cfg.layers, p.NE, sp, !cfg.diag_tier_frozen, core::ram_padded, &p.ram_used,
                                     &p.ram_cap, &p.has_spare);
    if (!tp_ram_fits(p.ram_total, cfg.resident_budget, pinnable, cfg.host_staging, reserve, err, /*homes=*/true))
        return false;
    warn_short(short_of);
    init_tables();
    p.lent.init(p.tab_n());
    if (!p.open_caches(sp, stage_n, worker, err)) return false;
    const bool huge = !core::pin_reaches_cma(p.ram_total);
    p.ram.resize((size_t) p.NL);
    for (int l = 0; l < p.NL; ++l) {
        if (p.ram_cap[(size_t) l] <= 0) continue;
        const uint64_t span = p.blob_bytes(l) * (uint64_t) p.ram_cap[(size_t) l];
        if (!p.ram[(size_t) l].allocate(span, true, huge, /*all_devices=*/true))
            return refuse(err, "cannot allocate the RAM expert tier (" + std::to_string(p.ram_total >> 20) + " MiB)");
    }
    p.assign_initial(nullptr);
    p.init_filled_main[0] = p.init_filled_main[1] = p.init_filled_mtp[0] = p.init_filled_mtp[1] = 0;
    for (int l = 0; l < p.NL; ++l) {
        const uint64_t layer_off = cfg.experts_range.offset + cfg.layers[(size_t) l].offset;
        const uint64_t bb = p.blob_bytes(l);
        for (int e = 0; e < p.NE; ++e) {
            const size_t idx = (size_t) l * p.NE + e;
            core::LoadItem it;
            it.file = file;
            it.off = layer_off + (uint64_t) e * bb;
            it.bytes = bb;
            if (const int32_t rs = p.ram_idx[idx]; rs >= 0) {
                it.host = p.ram_slot_ptr(l, rs);
            } else {
                const int r = p.owner[idx];
                const int32_t s = p.slot[idx];
                it.dev = p.slot_ptr(r, s);
                it.device = p.dev[r];
                ++(p.is_mtp_slot(r, s) ? p.init_filled_mtp[r] : p.init_filled_main[r]);
            }
            reads.add(it);
        }
    }
    reads.planned_ram_bytes += p.ram_total;
    return true;
}

bool TpExpertStore::attach(TpWorker& worker, std::string& err) {
    Impl& p = *impl_;
    p.pins = core::pin_ram_spans(p.ram, /*mapped=*/false);
    p.pinned.assign((size_t) p.NL, 0);
    int unpinned = 0;
    for (size_t l = 0; l < (size_t) p.NL; ++l) {
        if (p.ram_cap[l] <= 0) { p.pinned[l] = 1; continue; }
        p.pinned[l] = l < p.pins.size() && (p.pins[l].registered_bytes > 0 || p.ram[l].allocation_pinned());
        unpinned += !p.pinned[l];
    }
    if (unpinned)
        basalt::log::warn("basalt mistral5", "tensor-mode experts: %d of %d RAM layers not pinned (never promoted)", unpinned, p.NL);
    p.acts = (uint8_t*) platform::alloc_aligned(p.act_stride * (size_t) p.rows_cap, 64);
    if (!p.acts) return refuse(err, "cannot allocate the CPU activations");
    if (!p.alloc_tables(worker, err)) return false;
    std::vector<uint64_t> bbs((size_t) p.NL);
    for (int l = 0; l < p.NL; ++l) bbs[(size_t) l] = p.blob_bytes(l);
    if (!p.homes_mode) {
        std::vector<int32_t> filled[2];
        p.assign_initial(filled);
        p.sparse_down_on = tp_ex_sparse::enable_sparse_down(p.NL, p.NE, p.width, p.cfg.n_ff_exp, bbs, p.ram, p.fmt,
                                                            p.down_off, p.down_bytes);
        if (!p.fill(worker, filled, err)) return false;
    } else {
        p.sparse_down_on = tp_ex_sparse::enable_sparse_down(p.NL, p.NE, p.width, p.cfg.n_ff_exp, bbs, p.ram, p.fmt,
                                                            p.down_off, p.down_bytes, &p.ram_used);
        if (p.sparse_down_on) {
            bool ok[2] = {true, true};
            double ms_pb[2] = {0.0, 0.0};
            std::string e[2];
            worker.run_pair(
                [&] {
                    const core::OnDevice on(p.dev[0]);
                    ok[0] = tp_ex_homes::permute_device_downs(p.dev[0], p.total_slots[0], p.slot_exp[0],
                                                              [&](int32_t s) { return p.slot_ptr(0, s); },
                                                              p.down_off, p.down_bytes, p.width, p.cfg.n_ff_exp,
                                                              p.copy_st[0], e[0], &ms_pb[0]);
                },
                [&] {
                    ok[1] = tp_ex_homes::permute_device_downs(p.dev[1], p.total_slots[1], p.slot_exp[1],
                                                              [&](int32_t s) { return p.slot_ptr(1, s); },
                                                              p.down_off, p.down_bytes, p.width, p.cfg.n_ff_exp,
                                                              p.copy_st[1], e[1], &ms_pb[1]);
                });
            if (!ok[0] || !ok[1]) return refuse(err, ok[0] ? e[1] : e[0]);
            for (int r = 0; r < 2; ++r)
                if (ms_pb[r] > 0.0) {
                    p.h2d_ms_per_blob[r] = ms_pb[r] * (double) p.cfg.slot_bytes;
                    if (p.async[r].dma_ms_per_item <= 0.0) p.async[r].dma_ms_per_item = p.h2d_ms_per_blob[r];
                }
        }
        for (int r = 0; r < 2; ++r) {
            if (p.init_filled_main[r] > 0) p.cache[r].note_filled(p.init_filled_main[r]);
            if (p.init_filled_mtp[r] > 0) p.mtp_cache[r].note_filled(p.init_filled_mtp[r]);
        }
    }
    const uint64_t all = p.all_layers_mask();
    if (!p.place(worker, all, err)) return false;
    if (!p.upload(nullptr, nullptr, worker, err, all)) return false;
    bool synced[2] = {true, true};
    for (int r = 0; r < 2; ++r) p.on_rank(r, worker, [&] { synced[r] = cudaStreamSynchronize(nullptr) == cudaSuccess; });
    if (!synced[0] || !synced[1]) return refuse(err, "the tables did not upload");
    p.server = std::thread([&p] { p.serve(); });
    const uint64_t dc_blob = p.cfg.layers.empty() ? 0 : p.cfg.layers.back().blob_bytes;
    const bool dc_uniform = std::all_of(p.cfg.layers.begin(), p.cfg.layers.end(),
                                        [&](const ExpertLayer& el) { return el.blob_bytes == dc_blob; });
    p.copies.set_devices(p.dev[0], p.dev[1]);
    const TpDecodeCopiesConfig dc_cfg{p.cfg.decode_copies, p.mtp, p.NL, p.NM, p.NE, dc_blob, dc_uniform};
    if (tp_decode_copies_eligible(dc_cfg)) p.copies.enable(p.NM, p.NE, dc_blob, p.cfg.is_sdsa_moe);
    int64_t n[3] = {0, 0, 0};
    for (const uint8_t o : p.owner) ++n[o];
    basalt::log::info("basalt mistral5", "tensor-mode experts%s: %lld on GPU %d, %lld on GPU %d, %lld through rank 0's doorbell "
                      "(%d pool workers, RAM tier %.1f GiB)", p.homes_mode ? " (homes)" : "",
                      (long long) n[0], p.dev[0], (long long) n[1], p.dev[1],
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
const uint8_t* TpExpertStore::host_blob(int l, int e) const { return impl_->host_blob(l, e); }
bool TpExpertStore::host_pinned(int l, int e) const {
    const Impl& p = *impl_;
    if (p.homes_mode) {
        const size_t idx = (size_t) l * p.NE + e;
        return p.ram_idx[idx] >= 0 ? ((size_t) l < p.pinned.size() && p.pinned[(size_t) l]) : p.lent.is_pinned(idx);
    }
    return (size_t) l < p.pinned.size() && p.pinned[(size_t) l];
}

bool TpExpertStore::begin_window(cudaStream_t st0, cudaStream_t st1, TpWorker& worker, std::string& err) {
    Impl& p = *impl_;
    if (failed(err)) return false;
    if (p.homes_mode && platform::ram_guard_level() != platform::RamLevel::Ok) p.lent.trim_idle(/*force=*/true);
    p.wake();
    p.close_logs();   // the windows before have run: their logs may be learned
    p.poll_promotions(worker);
    if (failed(err)) return false;
    uint64_t dc_ready = 0;
    if (!p.copies.advance(
            worker, [&] { (void) p.settle(worker); }, [&] { return closed_wanted(0, 0); },
            [&] { return p.floor_bytes; }, [&](int r) { return h2d_ms_per_blob(r); },
            [&](int l, int e) {
                const bool res = p.owner[(size_t) l * p.NE + e] != kCpu;
                return TpDecodePlan::Source{res, (!res && host_pinned(l, e)) ? host_blob(l, e) : nullptr};
            },
            dc_ready, err))
        return false;
    if (dc_ready != 0) p.dirty_mask |= dc_ready;
    return p.ready(st0, st1, worker, err, false);
}

void TpExpertStore::ring_r0(int l, int rows, const float* x, const int32_t* ids, cudaStream_t st0) {
    Impl& p = *impl_;
    moe_ring(ids, rows, p.k, ring_tab_r0(l), x, p.width, l, p.x_dev, p.ids_dev, p.bell_dev, p.seq, st0);
}

int32_t* TpExpertStore::choices_r0(int l) const { return impl_->d_log + (size_t) l * impl_->pairs; }

void TpExpertStore::mark_done(int rank, int l, cudaStream_t side) {
    Impl& p = *impl_;
    if (l < 0 || l >= p.NM || ((l + 1) % 4 != 0 && l + 1 < p.NM)) return;
    if (const cudaError_t ce = record(p.done_ev[rank & 1][(size_t) (l / 4)], side); ce != cudaSuccess)
        p.fail(std::string("rank ") + std::to_string(rank & 1) + " layer event: " + cudaGetErrorString(ce));
}

TpExpertStore::DoorbellR0 TpExpertStore::doorbell_r0() const { return {impl_->out_dev, impl_->bell_dev, impl_->seq}; }

void TpExpertStore::issue_copies(TpWorker& worker) {
    Impl& p = *impl_;
    p.learn();
    p.issue(worker);
    std::string e;
    if (!p.copies.submit(worker, [&](int r) { return h2d_ms_per_blob(r); }, e)) p.fail(e);
}

bool TpExpertStore::prepare_behind_draft(TpWorker& worker, std::string& err) {
    Impl& p = *impl_;
    if (failed(err)) return false;
    p.poll_promotions(worker);
    if (failed(err)) return false;
    if (p.async[0].busy || p.async[1].busy) return true;
    const uint64_t main_mask = p.NM < 64 ? ((1ull << p.NM) - 1ull) : ~0ull;
    const uint64_t mask = p.dirty_mask & main_mask;
    if (mask == 0) return true;
    if (!p.place(worker, mask, err)) return false;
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
    if (ce == cudaSuccess) p.win_armed = true, p.win_armed_r1 = true;
    if (ce != cudaSuccess) p.fail(std::string("choice log read-back: ") + cudaGetErrorString(ce));
}

uint64_t TpExpertStore::last_window_seq() const {
    const Impl& p = *impl_;
    return p.log_last >= 0 ? p.log_seq[p.log_last] : 0;
}

void TpExpertStore::settle_rows(int row0, int kept, uint64_t win_seq) {
    Impl& p = *impl_;
    int b = p.log_last;
    if (win_seq != 0) {
        b = -1;
        for (int i = 0; i < 2; ++i)
            if (p.log_rows[i] > 0 && p.log_seq[i] == win_seq) { b = i; break; }
    }
    if (b < 0 || p.log_rows[b] <= 0) return;
    for (int r = std::max(row0, 0); r < row0 + kept && r < p.log_rows[b]; ++r) p.kept[b][(size_t) r] = 1;
}

bool TpExpertStore::prompt_begin(cudaStream_t st0, cudaStream_t st1, TpWorker& worker, std::string& err) {
    Impl& p = *impl_;
    if (failed(err)) return false;
    if (!p.settle(worker)) { failed(err); return false; }
    if (p.copies.active() || p.copies.ready() != 0) {
        uint64_t rel = 0;
        if (!p.copies.release(worker, rel, err)) return false;
        p.dirty_mask |= rel;
    }
    p.close_logs();
    p.learn();
    p.issue(worker);
    if (failed(err)) return false;
    if (!p.settle(worker)) { failed(err); return false; }
    return !failed(err) && p.ready(st0, st1, worker, err, true);
}

bool TpExpertStore::lend(uint64_t need_r0, uint64_t need_r1, TpWorker& worker, bool allow_mtp) {
    Impl& p = *impl_;
    if (!p.settle(worker)) return false;
    if (std::string re; (p.copies.active() || p.copies.ready() != 0) &&
                        !release_copies(p.copy_st[0], p.copy_st[1], worker, re))
        return false;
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
    std::vector<tp_ex_homes::EvictSrc> ev[2];
    uint8_t* lent_buf[2] = {nullptr, nullptr};
    uint32_t lent_ci[2] = {0, 0};
    bool lent_pinned[2] = {false, false};
    std::vector<uint64_t> lent_offs[2];
    for (int r = 0; r < 2; ++r) {
        if (keep_main[r] >= 0 || keep_mtp[r] >= 0) {
            const int64_t km = keep_main[r] >= 0 ? p.cache[r].slots_after_shrink(keep_main[r]) : -1;
            const int64_t kt = keep_mtp[r] >= 0 ? p.mtp_cache[r].slots_after_shrink(keep_mtp[r]) : -1;
            p.plan_compact(r, km, kt, moves[r], ev[r]);
        }
    }
    auto reserve_lent_pair = [&]() -> bool {
        if (p.win_armed && p.win_ev) {
            const core::OnDevice on(p.dev[0]);
            (void) cudaEventSynchronize(p.win_ev);
            p.win_armed = false;
        }
        p.lent.compact_sparse();
        const uint64_t need[2] = {tp_ex_homes::LentStore::evict_bytes(ev[0]), tp_ex_homes::LentStore::evict_bytes(ev[1])};
        TpLentRankPlan pl[2];
        p.lent.plan_and_prune_pair(need, pl);
        worker.run_pair(
            [&] {
                const core::OnDevice on(p.dev[0]);
                if (!ev[0].empty())
                    lent_buf[0] = p.lent.reserve(0, ev[0], p.NE, lent_ci[0], lent_offs[0], lent_pinned[0],
                                                 pl[0].want_pin, pl[0].use_slack, pl[0].allow_alloc, false);
            },
            [&] {
                if (!ev[1].empty())
                    lent_buf[1] = p.lent.reserve(1, ev[1], p.NE, lent_ci[1], lent_offs[1], lent_pinned[1],
                                                 pl[1].want_pin, pl[1].use_slack, pl[1].allow_alloc, false);
            });
        for (int r = 0; r < 2; ++r) {
            if (!ev[r].empty() && !lent_buf[r])
                lent_buf[r] = p.lent.reserve(r, ev[r], p.NE, lent_ci[r], lent_offs[r], lent_pinned[r],
                                             pl[r].want_pin, pl[r].use_slack, pl[r].allow_alloc, true);
        }
        p.lent.record_peaks();
        if ((!ev[0].empty() && !lent_buf[0]) || (!ev[1].empty() && !lent_buf[1])) {
            for (int r = 0; r < 2; ++r) if (lent_buf[r]) p.lent.cancel(r, lent_ci[r]);
            return false;
        }
        return true;
    };
    if (p.homes_mode && !reserve_lent_pair()) {
        basalt::log::warn("basalt mistral5", "tensor-mode experts (homes): out of host RAM backing lent experts");
        return false;
    }
    for (int r = 0; r < 2; ++r)
        if (keep_main[r] >= 0 || keep_mtp[r] >= 0) p.apply_compact(r, moves[r], ev[r]);
    bool ok0 = true, ok1 = true;
    worker.run_pair(
        [&] { const core::OnDevice on(p.dev[0]); if (keep_main[0] >= 0 || keep_mtp[0] >= 0) ok0 = p.exec_compact_shrink(0, keep_main[0], keep_mtp[0], moves[0], ev[0], lent_buf[0], lent_offs[0], lent_pinned[0]); },
        [&] { if (keep_main[1] >= 0 || keep_mtp[1] >= 0) ok1 = p.exec_compact_shrink(1, keep_main[1], keep_mtp[1], moves[1], ev[1], lent_buf[1], lent_offs[1], lent_pinned[1]); });
    if (p.homes_mode) {
        for (int r = 0; r < 2; ++r)
            if (lent_buf[r]) p.lent.commit(r, lent_ci[r], ev[r], lent_offs[r], p.NE);
    }
    for (int r = 0; r < 2; ++r)
        if (keep_main[r] >= 0 || keep_mtp[r] >= 0) p.async[r].park_unmapped([&](int32_t s) { return p.live(r, s); });
    p.dirty_mask = p.all_layers_mask();
    ++p.gen;
    return ok0 && ok1;
}

void TpExpertStore::lend_all(TpWorker& worker) {
    Impl& p = *impl_;
    if (!p.settle(worker)) return;
    if (std::string re; (p.copies.active() || p.copies.ready() != 0) &&
                        !release_copies(p.copy_st[0], p.copy_st[1], worker, re)) {
        p.fail(re);
        return;
    }
    std::vector<tp_ex_homes::EvictSrc> ev[2];
    for (size_t idx = 0; idx < p.tab_n(); ++idx) {
        if (const uint8_t o = p.owner[idx]; o != kCpu) {
            const int l = (int) (idx / p.NE), e = (int) (idx % p.NE);
            ev[o].push_back(tp_ex_homes::EvictSrc{p.slot[idx], l, e, p.blob_bytes(l)});
        }
    }
    uint8_t* lent_buf[2] = {nullptr, nullptr};
    uint32_t lent_ci[2] = {0, 0};
    bool lent_pinned[2] = {false, false};
    std::vector<uint64_t> lent_offs[2];
    if (p.homes_mode) {
        if (p.win_armed && p.win_ev) {
            const core::OnDevice on(p.dev[0]);
            (void) cudaEventSynchronize(p.win_ev);
            p.win_armed = false;
        }
        p.lent.compact_sparse();
        const uint64_t need[2] = {tp_ex_homes::LentStore::evict_bytes(ev[0]), tp_ex_homes::LentStore::evict_bytes(ev[1])};
        TpLentRankPlan pl[2];
        p.lent.plan_and_prune_pair(need, pl);
        worker.run_pair(
            [&] {
                const core::OnDevice on(p.dev[0]);
                if (!ev[0].empty())
                    lent_buf[0] = p.lent.reserve(0, ev[0], p.NE, lent_ci[0], lent_offs[0], lent_pinned[0],
                                                 pl[0].want_pin, pl[0].use_slack, pl[0].allow_alloc, false);
            },
            [&] {
                if (!ev[1].empty())
                    lent_buf[1] = p.lent.reserve(1, ev[1], p.NE, lent_ci[1], lent_offs[1], lent_pinned[1],
                                                 pl[1].want_pin, pl[1].use_slack, pl[1].allow_alloc, false);
            });
        for (int r = 0; r < 2; ++r)
            if (!ev[r].empty() && !lent_buf[r])
                lent_buf[r] = p.lent.reserve(r, ev[r], p.NE, lent_ci[r], lent_offs[r], lent_pinned[r],
                                             pl[r].want_pin, pl[r].use_slack, pl[r].allow_alloc, true);
        p.lent.record_peaks();
        if ((!ev[0].empty() && !lent_buf[0]) || (!ev[1].empty() && !lent_buf[1])) {
            for (int r = 0; r < 2; ++r) if (lent_buf[r]) p.lent.cancel(r, lent_ci[r]);
            p.fail("out of host RAM backing experts for lend_all (needs " +
                   std::to_string((need[0] + need[1]) >> 20) + " MiB above reserve)");
            return;
        }
        bool ok[2] = {true, true};
        auto save_r = [&](int r) {
            bool need_sync = false;
            ok[r] = tp_ex_homes::save_evicted(
                ev[r], [&](int32_t s) { return p.slot_ptr(r, s); }, lent_buf[r], lent_offs[r], lent_pinned[r],
                (size_t) p.cfg.slot_bytes, p.bounce[r], p.copy_st[r], need_sync);
            if (ok[r] && need_sync) ok[r] = cudaStreamSynchronize(p.copy_st[r]) == cudaSuccess;
        };
        worker.run_pair([&] { const core::OnDevice on(p.dev[0]); save_r(0); }, [&] { save_r(1); });
        if (!ok[0] || !ok[1]) {
            for (int r = 0; r < 2; ++r) if (lent_buf[r]) p.lent.cancel(r, lent_ci[r]);
            p.fail("saving evicted experts before lend_all");
            return;
        }
        for (int r = 0; r < 2; ++r)
            if (lent_buf[r]) p.lent.commit(r, lent_ci[r], ev[r], lent_offs[r], p.NE);
    }
    for (int r = 0; r < 2; ++r)
        for (const auto& s : ev[r]) p.evicted[r].emplace_back(s.layer, s.expert), p.evict(s.layer, s.expert);
    for (int r = 0; r < 2; ++r) {
        if ((p.cache[r].valid() && p.cache[r].segmented()) || (p.mtp_cache[r].valid() && p.mtp_cache[r].segmented())) {
            p.shrink_cache(r, 0, worker);
            p.async[r].park_unmapped([&](int32_t s) { return p.live(r, s); });
        }
    }
    p.dirty_mask = p.all_layers_mask();
    ++p.gen;
}

void TpExpertStore::Impl::refill_from_picks(const int32_t* picks, std::vector<int32_t> (&filled)[2]) {
    uint64_t settled = 0;
    for (int l = 0; l < NM; ++l) {
        const int32_t* lp = picks + (size_t) l * NE;
        const int64_t rows = refill_rows(lp, NE, k);
        if (rows <= 0) continue;
        const size_t base = (size_t) l * NE;
        RefillLayer in{NE, owner.data() + base, lp, looks.data() + base, rank.empty() ? nullptr : rank.data() + base};
        for (int r = 0; r < 2; ++r)
            for (const int32_t s : lslots[r][(size_t) l]) in.empty[r] += live(r, s) && slot_exp[r][(size_t) s] < 0;
        if (in.empty[0] + in.empty[1] > 0) {
            for (const RefillMove& m : plan_refill(in, rows, kAdmitMargin, kVictimHalfLife, snake)) {
                if (m.victim >= 0) break;   // empty borrowed slots only: avoid synchronous victim H2D copies on TTFT
                const int32_t s = empty_slot(m.card, l);
                assign(l, m.expert, m.card, s);
                filled[m.card].push_back(s);
            }
        }
        for (int e = 0; e < NE; ++e) looks[base + e] = refill_looks(looks[base + e], lp[e], rows, kVictimHalfLife);
        settled |= 1ull << l;
    }
    for (auto& ev : evicted)
        std::erase_if(ev, [&](const std::pair<int, int>& x) { return ((settled >> x.first) & 1ull) != 0; });
}

bool TpExpertStore::reclaim(TpWorker& worker, std::string& err, bool restore, const int32_t* picks) {
    Impl& p = *impl_;
    const int32_t* looks_picks = (!p.cfg.diag_tier_frozen && p.homes_mode && restore) ? picks : nullptr;
    if (p.cfg.diag_tier_frozen || p.homes_mode) picks = nullptr;
    if (!p.settle(worker)) { failed(err); return false; }
    if (looks_picks) {
        for (int l = 0; l < p.NM; ++l) {
            const int32_t* lp = looks_picks + (size_t) l * p.NE;
            const int64_t rows = refill_rows(lp, p.NE, p.k);
            if (rows <= 0) continue;
            const size_t base = (size_t) l * p.NE;
            for (int e = 0; e < p.NE; ++e) p.looks[base + e] = refill_looks(p.looks[base + e], lp[e], rows, kVictimHalfLife);
        }
    }
    uint64_t fr[2];
    if (!p.free_bytes(worker, fr)) return refuse(err, "cannot query free device memory for reclaim");
    int64_t gained[2] = {0, 0};
    auto grow_r = [&](int r) {
        const bool hm = p.mtp_cache[r].valid() && p.mtp_cache[r].segmented();
        const bool hc = p.cache[r].valid() && p.cache[r].segmented();
        if (!hm && !hc) return;
        const int64_t mm = hm ? p.mtp_cache[r].mapped_bytes() : 0, fm = hm ? p.mtp_cache[r].full_mapped_bytes() : 0;
        const int64_t mc = hc ? p.cache[r].mapped_bytes() : 0, fc = hc ? p.cache[r].full_mapped_bytes() : 0;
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
    for (int r = 0; r < 2; ++r) p.async[r].restore_live([&](int32_t s) { return p.live(r, s); });
    bool has_empty = false;
    if (restore && gained[0] + gained[1] == 0) {
        for (int r = 0; r < 2 && !has_empty; ++r)
            for (int l = 0; l < p.NL && !has_empty; ++l)
                if (p.empty_slot(r, l) >= 0) has_empty = true;
    }
    if (gained[0] + gained[1] == 0 && !has_empty && !(restore && picks)) {
        if (!restore && !p.homes_mode) { p.evicted[0].clear(); p.evicted[1].clear(); }
        return true;
    }
    p.dirty_mask = p.all_layers_mask();
    ++p.gen;
    if (restore) {
        if (!p.refill(worker, err, picks)) return false;
        if (p.homes_mode) {
            if (p.win_armed && p.win_ev) {
                const core::OnDevice on(p.dev[0]);
                (void) cudaEventSynchronize(p.win_ev);
                p.win_armed = false;
            }
            p.lent.compact_sparse();
        }
        return true;
    }
    if (!p.homes_mode) { p.evicted[0].clear(); p.evicted[1].clear(); }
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
        if (p.cache[r].valid() && p.cache[r].segmented()) gap += p.cache[r].full_mapped_bytes() - p.cache[r].mapped_bytes();
        if (p.mtp_cache[r].valid() && p.mtp_cache[r].segmented()) gap += p.mtp_cache[r].full_mapped_bytes() - p.mtp_cache[r].mapped_bytes();
        if (gap > 0 && (uint64_t) gap + p.floor_bytes > fr[r])
            need = std::max(need, (uint64_t) gap + p.floor_bytes - fr[r]);
    }
    return need;
}

uint64_t TpExpertStore::generation() const { return impl_->gen; }
bool TpExpertStore::sparse_down() const { return impl_->sparse_down_on; }
size_t TpExpertStore::down_off() const { return impl_->down_off; }
bool TpExpertStore::off_card() const { return impl_->server.joinable(); }
bool TpExpertStore::homes_mode() const { return impl_->homes_mode; }
bool TpExpertStore::frozen() const { return impl_->cfg.diag_tier_frozen; }
uint64_t TpExpertStore::free_floor() const { return impl_->floor_bytes; }
uint64_t TpExpertStore::copy_bytes(int rank) const { return impl_->copies.size(rank); }
void TpExpertStore::new_request() { impl_->copies.new_request(); }
void TpExpertStore::rearm_copies() { impl_->copies.rearm(); }

bool TpExpertStore::release_copies(cudaStream_t st0, cudaStream_t st1, TpWorker& worker, std::string& err) {
    Impl& p = *impl_;
    if (!p.copies.active() && p.copies.ready() == 0 && p.copies.reserved() == 0) return true;
    if (failed(err)) return false;
    uint64_t rel = 0;
    if (!p.copies.release(worker, rel, err)) return false;
    p.dirty_mask |= rel;
    if (!p.ready(st0, st1, worker, err, true)) return false;
    bool ok0 = false, ok1 = false;
    worker.run_pair(
        [&] { const core::OnDevice on(p.dev[0]); ok0 = cudaStreamSynchronize(st0) == cudaSuccess; },
        [&] { ok1 = cudaStreamSynchronize(st1) == cudaSuccess; });
    if (!ok0 || !ok1) {
        (void) cudaGetLastError();
        err = "cannot synchronize after releasing tensor-mode decode copies";
        return false;
    }
    return true;
}
uint64_t TpExpertStore::mtp_mapped_bytes(int rank) const {
    const Impl& p = *impl_;
    const int r = rank & 1;
    return p.mtp_cache[r].valid() && p.mtp_cache[r].segmented() ? (uint64_t) p.mtp_cache[r].mapped_bytes() : 0;
}
double TpExpertStore::h2d_ms_per_blob(int rank) const {
    const Impl& p = *impl_;
    const int r = rank & 1;
    return p.h2d_ms_per_blob[r] > 0.0 ? p.h2d_ms_per_blob[r] : p.async[r].dma_ms_per_item;
}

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
std::vector<model::ModelSession::CardExperts> TpExpertStore::experts_by_card() const {
    const Impl& p = *impl_;
    return {{p.dev[0], gpu_slots(0) + p.copies.ready_experts(0), gpu_bytes(0) + p.copies.size(0)},
            {p.dev[1], gpu_slots(1) + p.copies.ready_experts(1), gpu_bytes(1) + p.copies.size(1)}};
}

}  // namespace basalt::models::mistral5
