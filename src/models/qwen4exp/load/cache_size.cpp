#include "basalt/core/diag.hpp"
#include "basalt/core/gpu_mem_info.hpp"
#include "basalt/core/vmm.hpp"
#include "basalt/kernels/cpu/exl3_cpu.hpp"
#include "basalt/kernels/sampler.hpp"
#include "basalt/platform/clock.hpp"
#include "basalt/program/image_loan.hpp"
#include "models/qwen4exp/cli/kv_batch.hpp"
#include "basalt/core/ram_load.hpp"
#include "basalt/platform/memory.hpp"
#include "basalt/models/vram_reserve.hpp"
#include "basalt/models/qwen4exp/shared_names.hpp"
#include "basalt/models/qwen4exp/kernels/verify_kernels.hpp"
#include "basalt/models/qwen4exp/loop_hooks.hpp"
#include "window_rows.hpp"
#include "late_bytes.hpp"
#include "context.hpp"
#include "pin_plan.hpp"
#include "split_budget.hpp"
#include "tensor_budget.hpp"
#include <thread>

namespace basalt::models::qwen4exp::generate {

int64_t loop_late_bytes(const Options& o, const basalt::core::ModelGeometry& g, const basalt::model::loop::Config& c, int rank,
                        bool one_card) {
    const int64_t T = basalt::models::qwen4exp::window_rows(o);   // the verifier's rows, a batch window's with slots
    const int64_t nG = basalt::core::loop_extra_gdn(g, c, 0, g.n_layers);
    const int64_t nQ = basalt::core::loop_extra_qsa(g, c, 0, g.n_layers);
    int64_t b = T * (2 * nG * g.ssm_conv_channels + 2 * nG * g.ssm_v_heads + nQ * g.idx_key_dim + 4 * g.hc_dim() + g.hc +
                     (1 + basalt::core::kLoopTargets) * rank) * (int64_t) sizeof(float);
    if (o.prompt_cache > 0 && one_card)
        b += nG * ((g.ssm_state_size * g.ssm_v_heads * g.ssm_state_size) + g.ssm_conv_channels * (g.ssm_d_conv - 1)) *
             (int64_t) sizeof(float);
    return b;
}

void chain_b_off(Context& context, int dev) {
    auto& o = *context.o;
    *context.pipe_batch_want = false;
    o.vram_reserve_mib -= *context.kPairMib0;
    basalt::log::info("basalt generate", "pipe batch: off: experts would leave VRAM (CUDA%d)", dev);

}

int cache_size(Context& context) {
    auto& o = *context.o;
    auto& multi_gpu = *context.multi_gpu;
    auto& err = *context.err;
    auto& g = *context.g;
    auto& K = *context.K;
    auto& profile = *context.profile;
    auto& pf_borrow = *context.pf_borrow;
    auto& expert_total_bytes = *context.expert_total_bytes;
    auto& wt = *context.wt;
    auto& ss = *context.ss;
    auto& stages = *context.stages;
    auto& kv_floor = *context.kv_floor;
    auto& bslot_ss = *context.bslot_ss;
    auto& slot_kv_cuda0 = *context.slot_kv_cuda0;
    auto& slot0_is_solo = *context.slot0_is_solo;
    auto& n_vocab = *context.n_vocab;
    auto& native_head = *context.native_head;
    auto& mtp_head = *context.mtp_head;

    if (g.dense()) {
        // A dense model has no expert cache, and so none of what lives in its tail (elastic KV, the prompt path's and the image
        // encoder's loans): they have VRAM of their own.  Only the hyper-connection copies are made before the late allocations.
        if (!basalt::core::Verifier::prepare_hc8(wt, g, *context.reads, err)) {
            basalt::log::error("basalt generate", "%s", err.c_str());
            return 1;
        }
        basalt::core::ExpertCache no_cache;
        const int64_t no_tail = 0;
        context.peer_prompt_bytes = []() -> uint64_t { return 0; };
        context.xcache = &no_cache;
        context.kv_tail_slots = &no_tail;
        return cache_fill(context);
    }
    o.lent_backed = lent_slots_backed(basalt::core::current_device_integrated(), o.gpus.mode == basalt::program::GpuMode::One,
                                      o.resident_budget_given);
    // ---- R4's slot storage.  Allocated AFTER the weights and the session, so `cudaMemGetInfo` inside `open`
    // sees the memory this process actually has left rather than the card's idle figure - and refuses with both
    // numbers if the slots do not fit, instead of handing back a cache smaller than it was asked for.
    if (!basalt::core::Verifier::prepare_hc8(wt, g, *context.reads, err)) {   // before the cache sizes itself
        basalt::log::error("basalt generate", "%s", err.c_str());
        return 1;
    }
    const bool tp_on = context.tp != nullptr && context.tp->active;
    if (tp_on) {
        auto& tp = *context.tp;
        // every expert is split in two along its ff rows, each card keeping its half of all of them
        if (!basalt::kernels::cpu::expert_layout_halve_ff(err))
            return fatal_start_error("gpu-mode tensor: " + err);
        g.n_ff = tp.g_full.n_ff / 2;
        expert_total_bytes = basalt::kernels::cpu::expert_layout().total;
        std::vector<std::pair<int32_t, int32_t>> all_pairs;
        all_pairs.reserve((size_t) (g.n_layers * g.n_expert));
        for (int64_t l = 0; l < g.n_layers; ++l)
            for (int64_t e = 0; e < g.n_expert; ++e)
                all_pairs.emplace_back((int32_t) l, (int32_t) e);
        profile = all_pairs;
        tp.profile = std::move(all_pairs);
        basalt::log::info("basalt generate", "TP=2 MoE tensor-parallel: n_ff %lld -> %lld/GPU, %zu half-experts/GPU (%.2f GiB/GPU)",
                          (long long) tp.g_full.n_ff, (long long) g.n_ff, profile.size(),
                          (double) expert_total_bytes / 1073741824.0);
    }
    // what the peer's prompt buffers take on its card: they are allocated after its tier is filled, so the tier leaves them
    // free.  A peer computes a balanced share of routed-only chunks (below kStreamAllMinPeer), no streamed chunk.
    const auto peer_prompt = o.serve && o.peer_device >= 1
        ? basalt::prefill::Prefill::peer_memory(g, o.prefill_chunk)
        : basalt::prefill::Prefill::PeerMemory{};
    auto peer_prompt_bytes = [&]() -> uint64_t { return peer_prompt.peer; };
    // the GDN mixer split is priced once, before either card sizes its experts: its peer reserve displaces experts
    // only when the cards cannot hold them all
    int64_t peer_room_bytes = 0;   // what the peer's expert tier may hold
    // CUDA0's share of the split, and the re-pricing the auto-sized cache triggers when it keeps fewer rows than
    // --spec: gs_init arms the split for the rows the verifier runs, so its price follows the same rows
    int64_t gs_b = 0;
    int64_t gs_budget = 0;
    int d0 = 0;
    if (o.peer_device >= 1) {
        int count = 0;
        size_t f0 = 0, t0 = 0, f1 = 0, t1 = 0;
        cudaGetDevice(&d0);
        basalt::core::gpu_mem_info(&f0, &t0);
        if (cudaGetDeviceCount(&count) == cudaSuccess && o.peer_device < count && cudaSetDevice(o.peer_device) == cudaSuccess) {
            basalt::core::gpu_mem_info(&f1, &t1);
            (void) cudaSetDevice(d0);
        }
        (void) cudaGetLastError();
        // the peer's splits hold one window's rows, not the batch window's total: segments for a slot run, the
        // whole width for a solo one - what hs_init and gs_init price against at the decode stage
        const int max_t = basalt::kernels::solo_window_rows(o.batch, o.spec);
        // the head and GDN mixer splits load with the device-planned MoE tail: a pack whose formats keep that tail
        // off (EXL3/STQ beside a peer) never loads them, so no card reserves room for them
        const bool tail = peer_moe_tail_ok();
        const int64_t hs = (tail && native_head.loaded())
            ? basalt::core::Verifier::hs_peer_bytes(native_head.row_bytes(), native_head.type(), n_vocab, g.n_embd, max_t,
                                                    d0, o.peer_device) : 0;
        const int64_t peer_room = (int64_t) f1 - (((int64_t) std::max(o.peer_reserve_for(0), 128) << 20) +
                                                  (int64_t) basalt::core::PeerExperts::device_overhead_bytes(g.n_embd, g.n_ff) + hs +
                                                  (int64_t) peer_prompt_bytes());
        // CUDA0's cache: its free memory less the reserve and what loads after the cache
        const int64_t cache0 = std::max<int64_t>(0, (int64_t) f0 - (((int64_t) o.vram_reserve_mib + 1024) << 20));
        const int64_t outside = std::max<int64_t>(0, (int64_t) expert_total_bytes - cache0 - std::max<int64_t>(peer_room, 0));
        peer_room_bytes = std::max<int64_t>(peer_room, 0);
        const int64_t split = tail ? basalt::core::Verifier::gs_peer_bytes(wt, g, d0, o.peer_device) : 0;
        gs_budget = std::min(split, outside);
        if (tail) basalt::core::Verifier::gs_decide(wt, g, d0, o.peer_device, max_t, gs_budget);
    }
    basalt::core::ExpertCache xcache;
    // the sessions' unbacked KV, what their cells beyond the floor would take: the KV's part of the cache's elastic tail
    uint64_t kv_unbacked = 0;
    if (kv_floor > 0) {
        auto add = [&](const basalt::core::SessionState& s) {
            kv_unbacked += basalt::core::session_kv_grow_bytes(s, s.max_cells);
        };
        add(ss);
        if (!bslot_ss.empty())
            for (const auto& u : bslot_ss[0])
                if (u.get() != &ss) add(*u);
    }
    // THE HEAD BEFORE THE CACHE: the native head and the logits are allocated above, before the expert arena
    // Profiled slots are padded; sizing and allocation must charge the same stride.
    const uint64_t max_cache_blob = basalt::kernels::cpu::expert_layout().max_blob;
    const uint64_t cache_slot_bytes = profile.empty() ? max_cache_blob : (max_cache_blob + 255) / 256 * 256;
    const bool auto_cache = o.expert_cache < 0;
    // The split path below can reduce the byte budget in units of the largest blob. Keep the original count cap.
    const int64_t max_profile_slots = auto_cache ? INT64_MAX : o.expert_cache;
    const auto& ex_lay_all = basalt::kernels::cpu::expert_layout();
    std::vector<int64_t> profile_blobs;
    profile_blobs.reserve(profile.size());
    for (const auto& pr : profile) profile_blobs.push_back((int64_t) ex_lay_all.blob_size(pr.first, pr.second));
    int64_t auto_cache_budget_bytes = -1;
    if (o.expert_cache < 0) {
        // the prompt path's cuBLAS handle is made now, so the free figure below already has its device memory out
        if (o.serve && o.prefill_chunk > 0 && !basalt::prefill::Gemm::prepare_handle(err)) return fatal_start_error(err);
        if (o.serve) basalt::core::Verifier::prepare_device();   // and the verify windows' kernel tables on this card
        const int64_t reserve_b = (int64_t) o.vram_reserve_mib << 20;
        size_t avail_b = 0, total_b = 0;
        if (basalt::core::gpu_mem_info_after_reserve((size_t) reserve_b, &avail_b, &total_b) != cudaSuccess)
            return fatal_start_error("cannot read free VRAM for the expert cache");
        size_t free_b = avail_b + (size_t) reserve_b;
        // The batched prompt path's chunk buffers are allocated later, so they are reserved here - an over-subscribed
        // allocation can page to system memory and crawl.  With borrowing - the default with a profile - the prompt
        // path lends cache slots instead (`pf_borrow`, hoisted above so both cache-size branches read the same one).
        // Under TP=2, experts are permanently VRAM-resident (no borrowing) and init_prompt picks the largest chunk that
        // fits beside the reserve and post-prompt allocations; reserve at least the smallest chunk and TP sync here.
        const int64_t prefill_b = (o.prefill_chunk > 0 && !pf_borrow)
            ? (tp_on
                   ? (int64_t) basalt::core::cuda_malloc_bytes(basalt::prefill::Prefill::bytes_needed(
                         g, ss, std::min<int64_t>(o.prefill_chunk, kTensorMinPromptChunk), true)) +
                     (int64_t) tensor_sync_vram_bytes(std::min<int64_t>(o.prefill_chunk, kTensorMinPromptChunk),
                                                      g.n_embd, g.n_expert_used,
                                                      basalt::kernels::verify_window_rows(o.batch, o.spec),
                                                      context.tp->link == basalt::kernels::TpLink::Host,
                                                      basalt::kernels::TpSync::kSlots)
                   : ((int64_t) (160 + (o.prefill_chunk * 680) / 1024) << 20))
            : 0;
        // What loads after the cache is sized (late_bytes.hpp), from the pack's geometry and the flags: the reserve is the
        // VRAM this card keeps free while the engine serves, so everything the card still allocates is counted here,
        // beside the reserve: what the rest of the start allocates, and what the first requests add (`first_b` of it).
        const basalt::core::NativeHead::Form head_form = native_head.loaded() ? native_head.form() : basalt::core::NativeHead::Form{};
        const basalt::core::NativeHead::Form draft_form =
            multi_gpu ? (mtp_head.loaded() ? mtp_head.form() : basalt::core::NativeHead::Form{}) : head_form;
        // the draft layer's head and logits, and the block drafter's head buffers, are allocated when they bind, after
        // this
        const int64_t draft_bind =
            ((!o.mtp.empty() && (multi_gpu ? mtp_head : native_head).loaded())
                 ? (int64_t) basalt::core::MtpDrafter::bind_bytes(basalt::core::MtpFiles::from(*context.srcs), g.n_embd, o.spec,
                                                                  draft_form, n_vocab) : 0) +
            ((o.serve && *context.df_on && (multi_gpu ? mtp_head : native_head).loaded())
                 ? (int64_t) basalt::core::Dflash2Drafter::bind_bytes(context.dflash2->config(), context.srcs->mtp_draft_vocab,
                                                                      g.n_embd, std::max(o.batch, 1), draft_form, n_vocab) : 0) +
            ((o.serve && *context.dm_on && native_head.loaded())
                 ? (int64_t) basalt::core::DmtpDrafter::bind_bytes(*context.dmtp_config, context.srcs->mtp_draft_vocab, g.n_embd,
                                                                   head_form, n_vocab) : 0);
        const bool batch_windows = o.serve && o.batch >= 2 && slot0_is_solo;
        const bool slot_windows = !bslot_ss.empty() && cli::kv_has_batch_kernels(o.kv, (int) o.kv_resident);
        LateAsk la;
        la.g = &g;
        la.head = native_head.loaded() ? &head_form : nullptr;
        la.n_vocab = n_vocab;
        la.k = ss.k;
        la.max_cells = ss.qsa_states[ss.qsa_primary()].max_cells;
        la.serve = o.serve;
        la.solo = solo_verify(o);
        la.one_card = stages.empty();
        la.slot0_is_solo = slot0_is_solo;
        la.mtp = *context.mtp_on;
        la.prompt_reads = o.prefill_chunk > 0;
        la.window_slots = slot_windows ? (int) bslot_ss[0].size() : 0;
        la.gdn_fold = basalt::core::Verifier::fold_rule(g, o.serve, o.batch, o.gpus.mode == basalt::program::GpuMode::One, slot_windows,
                                                        *context.mtp_on && !*context.df_on && !*context.dm_on, o.vision, o.spec);
        // the batch arena init_slots allocates is indexed by n_qsa_layers + the adapter's extra
        // passes, so the room check must size it with them too (cache_size.cpp:25-26 pattern)
        la.qsa_extra = context.loop != nullptr ? basalt::core::loop_extra_qsa(g, context.loop->config(), 0, g.n_layers) : 0;
        // the deferred checkpoint copy's spare device buffer: one running state of the first card's layers, its head
        // included (on a layer split too)
        la.checkpoint_layers = o.serve && o.prompt_cache > 0 ? (multi_gpu ? (*context.split_at)[0] : g.n_layers) : 0;
        la.draft_bind = (uint64_t) draft_bind;
        la.peer_prompt = peer_prompt.main;
        // the GDN mixer split by key head loads CUDA0's share of the GDN layers after the cache is sized
        if (o.peer_device >= 1 && peer_moe_tail_ok()) gs_b = basalt::core::Verifier::gs_cuda0_bytes(wt, g, d0, o.peer_device);
        // the batch windows' rows: every slot's whole draft window when every expert still fits beside them, else the
        // most rows that leave them all resident, else up to the device-planned MoE tail's cap on partial-resident cards
        const auto window_b = [&](int rows) -> int64_t { return (int64_t) window_bytes(la, rows); };
        const LateBytes bare = late_bytes(la, 0, 0, false);   // all but the windows and their graphs
        // The looped adapter's extra passes add device rows the cache sizing did not see: the prompt chunk keeps
        // R's anchors per pass, and a server's verify windows add the adapter's anchors, its row-kernel scratch
        // and its LoRA temporaries after the cache is sized, so they come out of the reserve like everything
        // else.  late_bytes() prices the shapes it allocates itself; the loop's shapes are ours, so they are
        // added beside its result, not inside it.
        int64_t loop_b = 0;
        if (basalt::core::loop_runs(context.loop, 0, g.n_layers)) {
            if (prefill_b > 0)
                loop_b += 2 * o.prefill_chunk * g.hc_dim() * (int64_t) sizeof(float);
            if (o.serve)
                loop_b += loop_late_bytes(o, g, context.loop->config(), context.loop->max_rank(), !multi_gpu);
        }
        const int64_t fixed = reserve_b + prefill_b + (int64_t) (bare.held() + bare.first) + gs_b + loop_b;
        const int want = basalt::kernels::verify_window_rows(o.batch, o.spec);
        const int rows = auto_window_rows(o.batch, o.spec, K, batch_windows, multi_gpu, (int64_t) free_b - fixed,
                                          (int64_t) expert_total_bytes, window_b, (int64_t) peer_room_bytes);
        o.window_rows = rows;
        // a solo/single-slot window narrowed for VRAM keeps the sessions and drafters in step with the verifier: the
        // window width becomes the planned rows (the --spec cap main applied when the wide rows would displace experts)
        if (o.batch <= 1 && rows < want) {
            o.spec = rows;
            // the drafter loaded at the wider --spec: its draft row buffers follow the window, not the flag
            if (context.mtp != nullptr) context.mtp->narrow_rows(rows);
            // the peer split's price follows the narrowed window, so CUDA0 and the peer keep only what these rows use
            if (o.peer_device >= 1 && peer_moe_tail_ok()) {
                basalt::core::Verifier::gs_decide(wt, g, d0, o.peer_device, rows, gs_budget);
                gs_b = basalt::core::Verifier::gs_cuda0_bytes(wt, g, d0, o.peer_device);
            }
        }
        context.window_arena_planned =
            o.serve ? basalt::core::Verifier::arena_bytes(g, la.head, n_vocab, la.k, la.max_cells, rows, la.solo) : 0;
        // the start's graphs of the batch windows' bucketed row counts: what is left beside every expert, never a slot of
        // the expert cache
        o.window_graph_bytes =
            (int64_t) batch_graph_budget(rows, (int64_t) free_b - fixed - window_b(rows) - (int64_t) expert_total_bytes, batch_windows);
        LateBytes lb = late_bytes(la, rows, (uint64_t) o.window_graph_bytes, false);
        int64_t first_b = (int64_t) lb.first;
        int64_t graph_floor = 0;   // the graph room the slots' first use needs whatever the start captures
        // A cache with the elastic KV's tail gives a later allocation its room (Engine::graph_room).  Any other cannot
        // shrink, so the room is left now for what the slots' first use allocates: the graphs of the row counts the start
        // did not capture, and the other slots' drafter rings
        if (o.serve && kv_floor <= 0) {
            if (tp_on && o.batch >= 2 && slot_windows)
                graph_floor = basalt::core::Verifier::batch_graph_count(rows) * kBatchGraphReservePerCount;
            first_b += (int64_t) batch_first_bytes(slot_windows, rows, (uint64_t) o.window_graph_bytes, o.batch,
                                                   batch_windows && *context.df_on ? context.dflash2->ring_set_bytes() : 0,
                                                   basalt::core::vmm::granularity());
        }
        if (rows < want)
            basalt::log::info("basalt generate", "batch windows: %d rows (%d would leave experts out of VRAM)", rows, want);
        const int64_t base_b = reserve_b + prefill_b + (int64_t) lb.held() + gs_b + first_b + loop_b;
        // page-locked host memory takes device memory for its mapping (pin_mapping_bytes), for what a server locks after
        // this (pin_plan.hpp): the RAM copy of the experts and the checkpoint pool
        int64_t extra_pin_b = 0;
        if (o.serve) {
            const bool integrated = basalt::core::current_device_integrated();
            PinFacts pf;
            pf.integrated = integrated;
            pf.lent_backed = o.lent_backed;
            pf.experts_in_ram = !tp_on && o.resident_cpu_experts;
            pf.pin = o.resident_pin;
            pf.expert_bytes = expert_total_bytes;
            pf.cache_room = (uint64_t) std::max<int64_t>((int64_t) free_b - base_b, 0);
            pf.profile_blobs = profile_blobs;
            pf.prompt_lends = o.prefill_chunk > 0 && pf_borrow;
            pf.lend_auto = o.prefill_auto;
            if (integrated && pf.prompt_lends && pf.lend_auto && cache_slot_bytes > 0) {
                const auto& ex_lay = basalt::kernels::cpu::expert_layout();
                bool stq_dequant = false;
                if (ex_lay.native) {
                    for (const auto& lf : ex_lay.fmt)
                        if (basalt::kernels::cpu::stq_pair_supported(lf.gu_type)) { stq_dequant = true; break; }
                }
                const size_t fit = ranked_fill(pf.profile_blobs, 0, pf.cache_room);
                const bool experts_fit = !pf.profile_blobs.empty() && blob_sum(pf.profile_blobs, 0, fit) >= expert_total_bytes;
                const int64_t max_chunk = max_auto_prefill_chunk(o.gpus.cards.size(), experts_fit, stq_dequant, ex_lay.max_blob);
                const int64_t ceiling = std::max<int64_t>(8192, std::min<int64_t>(o.prefill_auto_max, o.max_context));
                const int64_t cap_chunk = std::min<int64_t>(ceiling, max_chunk);
                const uint64_t need = basalt::prefill::Prefill::bytes_needed(g, ss, cap_chunk);
                if (!profile_blobs.empty()) {
                    const size_t n = std::min(fit, profile_blobs.size());
                    uint64_t covered = 0;
                    int64_t k = 0;
                    while (k < (int64_t) n && covered < need) {
                        covered += aligned_blob_bytes(profile_blobs[n - 1 - (size_t) k]);
                        ++k;
                    }
                    pf.loan_slot_cap = covered >= need ? k : (int64_t) n;
                } else {
                    pf.loan_slot_cap = (int64_t) ((need + cache_slot_bytes - 1) / cache_slot_bytes);
                }
            }
            pf.kv_tail_bytes = kv_unbacked;
            pf.peer_exclusive = o.peer_exclusive;
            pf.peer_room = (uint64_t) peer_room_bytes;
            pf.resident_budget = o.resident_budget;
            basalt::platform::HostMemory hm;
            pf.ram_known = basalt::platform::host_available_memory(hm);
            const uint64_t ram_res = basalt::platform::ram_reserve();
            const uint64_t plan_res = basalt::core::plan_reserve(ram_res);
            pf.pinnable = pf.ram_known ? basalt::platform::ram_usable(hm, ram_res, true) : 0;
            pf.ram_reserve = plan_res > ram_res ? plan_res - ram_res : 0;
            if (o.prompt_cache > 0) {
                uint64_t bytes = 0;
                std::vector<uint64_t> parts;
                checkpoint_parts(g, ss, stages, tp_on ? &context.tp->ss : nullptr, bytes, parts);
                // the load reserves the solo chain's whole running-state blocks before the RAM copy plans; the serve
                // start tops the pool up to the slots' count after it, and those blocks are mapped too
                const uint64_t limit = (uint64_t) o.checkpoint_pool_mib << 20;
                const CheckpointBlocks cb = checkpoint_blocks(bytes, parts, limit, o.prompt_cache, 0);
                pf.checkpoints = cb.pinned;
                pf.checkpoint_topup = checkpoint_topup(parts, cb.keep, bytes, limit, o.prompt_cache, o.batch);
            }
            const PinBytes pb_plan = pinned_after_cache(pf);
            la.pinned = pb_plan.total();
            lb = late_bytes(la, rows, (uint64_t) o.window_graph_bytes, false);
            context.pin_map_bytes = lb.pin_map;
            if (integrated) {
                const uint64_t uma_pin = late_pin_charge(pf, pb_plan, 0, 0);
                if (uma_pin > lb.pin_map) extra_pin_b = (int64_t) (uma_pin - lb.pin_map);
            }
        }
        // the log's figures: the draft head on its own, what the rest of the start loads, what the first requests add
        o.first_request_bytes = first_b;
        int64_t late_b = (int64_t) (lb.held() - lb.draft_bind) + gs_b + first_b + extra_pin_b + loop_b;
        int64_t reserve = reserve_b + prefill_b + draft_bind + late_b;
        const int64_t blob = (int64_t) cache_slot_bytes;
        if (context.prepare_dmtp) {
            // Never trade resident experts for the drafter's conservative peak estimate.
            // On a tight card allocate it now and size from the actual remaining VRAM.
            if ((int64_t) free_b - reserve -
                    (int64_t) bytes_for_slot_count(profile_blobs, (int64_t) g.n_layers * g.n_expert, cache_slot_bytes) >=
                (int64_t) context.dmtp_bytes) {
                free_b -= context.dmtp_bytes;
            } else {
                if (!context.prepare_dmtp(err)) return fatal_start_error(err);
                context.prepare_dmtp = {};
                if (basalt::core::gpu_mem_info_after_reserve((size_t) reserve_b, &avail_b, &total_b) != cudaSuccess)
                    return fatal_start_error("cannot read free VRAM after loading DMTP");
                free_b = avail_b + (size_t) reserve_b;
            }
        }
        int64_t slots = slots_within_budget(profile_blobs, (int64_t) free_b - reserve, cache_slot_bytes);
        auto_cache_budget_bytes = std::max<int64_t>((int64_t) free_b - reserve, 0);
        // chain B needs every expert of the card's layers to have a slot; without them it goes off and its reserve goes back
        if (multi_gpu && *context.pipe_batch_want && slots < (int64_t) (*context.split_at)[0] * g.n_expert) {
            chain_b_off(context, 0);
            reserve -= (int64_t) *context.kPairMib0 << 20;
            // A smaller physical reserve need not buy any more room in the runtime budget.
            const size_t reduced = (size_t) o.vram_reserve_mib << 20;
            if (basalt::core::gpu_mem_info_after_reserve(reduced, &avail_b, &total_b) != cudaSuccess)
                return fatal_start_error("cannot read free VRAM after releasing the pipe reserve");
            free_b = avail_b + reduced;
            slots = slots_within_budget(profile_blobs, (int64_t) free_b - reserve, cache_slot_bytes);
            auto_cache_budget_bytes = std::max<int64_t>((int64_t) free_b - reserve, 0);
        }
        // tensor mode holds every expert: the batch windows' graphs took what was left beside them before the first
        // requests' rings and the page-locked mapping were counted, so they give back what the experts are short, down
        // to the room the slots' first use needs anyway
        if (tp_on && !profile.empty() && o.window_graph_bytes > graph_floor) {
            const int64_t short_b = (int64_t) tensor_cache_bytes(cache_slot_bytes, profile.size()) - ((int64_t) free_b - reserve);
            const int64_t give = tensor_graph_refund(o.window_graph_bytes, graph_floor, short_b);
            o.window_graph_bytes -= give;
            late_b -= give;
            reserve -= give;
            slots = slots_within_budget(profile_blobs, (int64_t) free_b - reserve, cache_slot_bytes);
            auto_cache_budget_bytes = std::max<int64_t>((int64_t) free_b - reserve, 0);
        }
        if (tp_on && o.serve) {
            const LateBytes lb_taken = late_bytes(la, rows, (uint64_t) o.window_graph_bytes, true);
            o.post_prompt_bytes = (int64_t) lb_taken.held() + gs_b + first_b + extra_pin_b;
        }
        if (!profile.empty()) slots = std::min<int64_t>(slots, (int64_t) profile.size());
        o.expert_cache = (int) std::max<int64_t>(slots, 0);
        basalt::log::info("basalt generate", "expert cache auto: %.2f GiB free, %d MiB reserved (+%lld MiB for the "
                             "draft head, +%lld MiB for what the start loads after, +%lld MiB for the first requests) -> "
                             "%d slots",
                     (double) free_b / 1073741824.0, o.vram_reserve_mib, (long long) (draft_bind >> 20),
                     (long long) ((late_b - first_b) >> 20), (long long) (first_b >> 20), o.expert_cache);
        // The batch slots' sessions came out of the same VRAM: say when that leaves the cache short of the expert set
        // (experts then swap in and out per token) or of half of what it would hold without them.
        if (slot_kv_cuda0 > 0) {
            int64_t without = slots_within_budget(profile_blobs, (int64_t) free_b + (int64_t) slot_kv_cuda0 - reserve,
                                                  cache_slot_bytes);
            if (!profile.empty()) without = std::min<int64_t>(without, (int64_t) profile.size());
            const bool swaps = !profile.empty() && o.expert_cache < (int64_t) profile.size() && without >= (int64_t) profile.size();
            if (without > 0 && (swaps || o.expert_cache * 2 < without))
                basalt::log::warn("basalt", "the %d batch slots' sessions (the first is the solo one) take %.1f GiB of CUDA0 beyond it, leaving an "
                                     "expert cache of %d slots (%.1f GiB) where %lld would fit without them%s. Lower "
                                     "--max-context or --max-running",
                             o.batch, (double) slot_kv_cuda0 / 1073741824.0, o.expert_cache,
                             (double) bytes_for_slot_count(profile_blobs, o.expert_cache, cache_slot_bytes) / 1073741824.0,
                             (long long) without,
                             swaps ? "; the configured expert set no longer fits, so experts swap per token" : "");
        }
        // The verify window cannot start without a cache, and a cache too small to lend the prompt path a 256-token
        // chunk's buffers (plus the 128 slots a loan leaves; one slot without --prefill) makes it allocate its own on
        // top - more than the reserve.  When the default reserve leaves less than that (a small card), the reserve
        // shrinks to what leaves exactly that cache, down to kSmallReserveMib, so the cache gets no more than it needs.
        // A reserve given on the command line is kept.  No slot at all: the start stops, saying what is short and what
        // makes room.  A card the default reserve leaves that much is sized as before.
        constexpr int kSmallReserveMib = basalt::models::kQwen4expSmallCardReserveMib;
        const int64_t min_chunk = o.prefill_auto ? 256 : explicit_loan_floor(o.prefill_chunk);
        const uint64_t min_pf_bytes = (o.prefill_chunk > 0 && pf_borrow)
            ? basalt::prefill::Prefill::bytes_needed(g, ss, min_chunk) : 0;
        int64_t min_slots = 1;
        int64_t min_cache_bytes = blob;
        if (!profile_blobs.empty()) {
            const MinCache mc = min_working_cache(profile_blobs, min_pf_bytes, o.prefill_auto, kMinLendPct);
            min_slots = mc.slots;
            min_cache_bytes = (int64_t) mc.bytes;
        } else {
            min_slots = (o.prefill_chunk > 0 && pf_borrow)
                ? ((int64_t) min_pf_bytes + blob - 1) / blob + 128 : 1;
            min_cache_bytes = min_slots * blob;
        }
        if (o.expert_cache < min_slots && !o.vram_reserve_given && o.vram_reserve_mib > kSmallReserveMib) {
            // the largest reserve (in MiB) that still leaves min_slots
            const int64_t fit_mib = ((int64_t) free_b - prefill_b - draft_bind - late_b - min_cache_bytes) / (1 << 20);
            if (fit_mib >= kSmallReserveMib) {
                const int r = (int) std::min<int64_t>(fit_mib, o.vram_reserve_mib);
                size_t avail_r = 0;
                if (basalt::core::gpu_mem_info_after_reserve((size_t) r << 20, &avail_r, nullptr) != cudaSuccess)
                    return fatal_start_error("cannot read free VRAM for the smaller reserve");
                int64_t s2 = slots_within_budget(profile_blobs,
                                                 (int64_t) avail_r - (prefill_b + draft_bind + late_b),
                                                 cache_slot_bytes);
                if (!profile.empty()) s2 = std::min<int64_t>(s2, (int64_t) profile.size());
                if (s2 >= min_slots) {
                    basalt::log::warn("basalt generate", "expert cache auto: the %d MiB reserve leaves too few slots on "
                                     "this card (a working cache needs %lld): a %d MiB reserve instead -> %lld slots",
                             o.vram_reserve_mib, (long long) min_slots, r, (long long) s2);
                    o.vram_reserve_mib = r;
                    o.expert_cache = (int) s2;
                    auto_cache_budget_bytes = std::max<int64_t>(
                        (int64_t) avail_r - (prefill_b + draft_bind + late_b), 0);
                }
            }
        }
        if (o.expert_cache == 0) {
            // what is short, and what makes room: the numbers a small card picks from
            const int64_t at_reserve = o.vram_reserve_given ? o.vram_reserve_mib
                                                            : std::min(o.vram_reserve_mib, kSmallReserveMib);
            const int64_t need_b = (at_reserve << 20) + prefill_b + draft_bind + late_b + min_cache_bytes;
            const int64_t short_mib = std::max<int64_t>(1, (need_b - (int64_t) free_b + (1 << 20) - 1) >> 20);
            const int64_t session_mib =
                (int64_t) (basalt::core::session_bytes(g, o.max_context, K, 0, multi_gpu ? (*context.split_at)[0] : g.n_layers) >> 20);
            const std::string reserve_tip =
                o.vram_reserve_given && o.vram_reserve_mib > kSmallReserveMib
                    ? ", a smaller --vram-reserve-mib (" + std::to_string(o.vram_reserve_mib) + " now; " +
                          std::to_string(kSmallReserveMib) + " is enough on a small card)"
                    : std::string();
            basalt::log::error("basalt generate", "no VRAM is left for the expert cache: it needs at least %lld slots "
                                 "(%lld MiB), about %lld MiB more than this card has free. To make room: a smaller "
                                 "--max-context (the session, mostly its KV cache, takes %lld MiB at %lld tokens), "
                                 "--kv nvfp4, a smaller draft vocabulary (the draft head takes "
                                 "%lld MiB now)%s, images on the CPU, or close other programs that use the GPU%s",
                         (long long) min_slots, (long long) (min_cache_bytes >> 20), (long long) short_mib,
                         (long long) session_mib, (long long) o.max_context, (long long) (draft_bind >> 20),
                         reserve_tip.c_str(),
                         slot_kv_cuda0 == 0 ? "" : (", or a lower --max-running (the slot sessions take " +
                                                    std::to_string(slot_kv_cuda0 >> 20) + " MiB)").c_str());
            if (o.serve) return 1;
        }
    } else if (multi_gpu && o.expert_cache > 0) {
        // an explicit cache size leaves room for the prompt path's buffers and the reserve, or the first prompt
        // fails with "device buffers ... do not fit" (with borrowing - the default with a profile - the path lends
        // slots instead and `prefill_mib` is 0, so only the reserve is checked)
        size_t avail_b = 0;
        if (basalt::core::gpu_mem_info_after_reserve((size_t) o.vram_reserve_mib << 20, &avail_b, nullptr) != cudaSuccess)
            return fatal_start_error("cannot read free VRAM for the split cache");
        // Under tensor mode the experts stay resident (no borrowing) and init_prompt picks the prompt chunk that fits in what
        // is left on both ranks, so the pre-auto ceiling is not charged here.
        const int64_t prefill_mib = (!tp_on && o.prefill_chunk > 0 && !pf_borrow) ? 160 + (o.prefill_chunk * 680) / 1024 : 0;
        const auto slots_that_fit = [&] {
            return slots_within_budget(profile_blobs, (int64_t) avail_b - (prefill_mib << 20), cache_slot_bytes);
        };
        int64_t fit = slots_that_fit();
        if (*context.pipe_batch_want && std::min<int64_t>(o.expert_cache, fit) < (int64_t) (*context.split_at)[0] * g.n_expert) {
            chain_b_off(context, 0);   // o.vram_reserve_mib has just lost kPairMib0: the reserve and the fit follow it
            if (basalt::core::gpu_mem_info_after_reserve((size_t) o.vram_reserve_mib << 20, &avail_b, nullptr) != cudaSuccess)
                return fatal_start_error("cannot read free VRAM after releasing the pipe reserve");
            fit = slots_that_fit();
        }
        if (o.expert_cache > fit) {
            // a WARNING that names the knob: the user asked for this size, and gets fewer slots
            basalt::log::warn("basalt generate", "layer split: --expert-cache %d leaves no room for the "
                                 "prompt path's buffers (%lld MiB) and the %d MiB reserve on CUDA0: %lld slots instead "
                                 "(a smaller --vram-reserve-mib leaves more of them)", o.expert_cache,
                         (long long) prefill_mib, o.vram_reserve_mib, (long long) fit);
            o.expert_cache = (int) fit;
        }
    }
    // An explicit partial cache on one card: some expert is always out of VRAM, so no window packs more than
    // kVerifyHostMaxT rows and the verifier takes no more (explicit_partial_window_rows, the memory plan's rows too).
    // Decided here, as the automatic rows are: what is already sized was sized at the whole windows' rows, never fewer.
    if (!auto_cache && !multi_gpu && !tp_on && o.peer_device < 1 && !o.gpus.diag_same) {
        const int rows =
            explicit_partial_window_rows(o.serve, true, o.batch, o.spec, o.expert_cache, g.n_layers * g.n_expert);
        if (rows > 0) {
            basalt::log::info("basalt generate", "verify windows: %d rows (of %d): --expert-cache %d of %lld experts",
                              rows, basalt::kernels::verify_window_rows(o.batch, o.spec), o.expert_cache,
                              (long long) (g.n_layers * g.n_expert));
            o.window_rows = rows;
        }
    }
    // A native pack's blobs differ per layer, so with a profile its slots are sized per pair: the same VRAM holds more
    // IQ3_XXS experts than slots of the largest blob would.
    std::vector<int64_t> sized_slots;
    if (o.expert_cache > 0 && !profile.empty()) {
        const int64_t reserve_b = (int64_t) o.vram_reserve_mib << 20;
        size_t avail_b = 0, total_b = 0;
        if (basalt::core::gpu_mem_info_after_reserve((size_t) reserve_b, &avail_b, &total_b) != cudaSuccess)
            return fatal_start_error("cannot read free VRAM for the expert cache");
        const size_t free_b = avail_b + (size_t) reserve_b;
        const size_t free_room = free_b > ((size_t) o.vram_reserve_mib << 20) ? free_b - ((size_t) o.vram_reserve_mib << 20) : 0;
        // An exact count is never trimmed to the room: it is honoured, or the start stops. (A count above the
        // profile's size is clamped to it.)
        const int64_t asked = std::min<int64_t>(o.expert_cache, (int64_t) profile_blobs.size());
        const uint64_t budget = auto_cache
            ? (auto_cache_budget_bytes >= 0 ? std::min<uint64_t>((uint64_t) auto_cache_budget_bytes, (uint64_t) free_room)
                                            : (uint64_t) free_room)
            : (uint64_t) free_room;
        const int64_t n_sized = basalt::core::blobs_within(profile_blobs, budget, max_profile_slots);
        if (!auto_cache && n_sized < asked) {
            return fatal_start_error(basalt::core::exact_slots_refusal(
                o.expert_cache, basalt::core::blobs_within(profile_blobs, (uint64_t) free_room), "", free_b, o.vram_reserve_mib));
        }
        sized_slots.assign(profile_blobs.begin(), profile_blobs.begin() + n_sized);
        o.expert_cache = (int) sized_slots.size();
    }
    // --vram-elastic: the cache in physical segments (the VRAM command resizes it between requests).  One GPU, serve
    // mode: anything else keeps the one cudaMalloc, said once.
    if (o.vram_elastic) {
        const char* why = !o.serve ? "it works between requests of --serve"
                        : multi_gpu ? "a layer split has a cache per GPU"
                        : o.vram_segment_mib < 64 ? "--vram-segment-mib is below 64" : nullptr;
        if (why != nullptr) {
            basalt::log::warn("basalt generate", "--vram-elastic is off: %s", why);
            o.vram_elastic = false;
        } else {
            xcache.set_segment_bytes(o.vram_segment_mib << 20);
        }
    }
    // the elastic KV: what the sessions' unbacked cells would take is the cache's tail, lent back to them on demand,
    // with the reserve and the window graphs' headroom a grow keeps free (what loads after the cache may take them)
    if (kv_floor > 0) {
        const bool windows = !bslot_ss.empty() && cli::kv_has_batch_kernels(o.kv, (int) o.kv_resident);
        xcache.set_elastic_tail(basalt::program::kv_tail_bytes(
            (int64_t) kv_unbacked, (int64_t) o.vram_reserve_mib << 20, windows ? (int64_t) serve::kGraphHeadroom : 0,
            (int64_t) std::max<uint64_t>(basalt::core::vmm::granularity(), 1)));
    }
    if (o.expert_cache > 0) {
        // keep the first `keep_bytes` of the cache (the profile's hottest experts first); false when nothing is left
        auto shrink_to = [&](int64_t keep_bytes) -> bool {
            if (keep_bytes <= 0) { o.expert_cache = 0; sized_slots.clear(); return false; }
            if (!sized_slots.empty()) {
                int64_t used = 0;
                size_t keep = 0;
                while (keep < sized_slots.size() && used + (sized_slots[keep] + 255) / 256 * 256 <= keep_bytes)
                    used += (sized_slots[keep++] + 255) / 256 * 256;
                sized_slots.resize(keep);
                o.expert_cache = (int) keep;
            } else {
                o.expert_cache = (int) (keep_bytes / (int64_t) cache_slot_bytes);
            }
            if (o.expert_cache <= 0) { o.expert_cache = 0; sized_slots.clear(); return false; }
            return true;
        };
        auto cache_bytes = [&]() -> int64_t {
            if (sized_slots.empty()) return (int64_t) o.expert_cache * (int64_t) cache_slot_bytes;
            int64_t b = 0;
            for (const int64_t s : sized_slots) b += (s + 255) / 256 * 256;
            return b;
        };
        // With `--expert-cache auto` the reserve must still be free once the slots are WRITTEN: an allocation may not
        // be resident until it is touched, and the free figure read before it can be too high.  A cache sized from it
        // could fill the card, the driver would then page, and a request that needed a page back while the verify
        // graph spun on a host flag would never finish.  So the slots are zeroed and the free figure read again; while
        // it is short of the reserve the cache is reopened smaller.
        int failed = 0;
        int zero_reads = 0;
        for (int attempt = 0;; ++attempt) {
            bool ok = false;
            {
                ok = sized_slots.empty()
                    ? xcache.open(o.expert_cache, g.n_layers, g.n_expert, (int64_t) basalt::kernels::cpu::expert_layout().max_blob, err)
                    : xcache.open_sized(sized_slots, g.n_layers, g.n_expert, err);
            }
            if (!ok) {
                // A device allocation can also be charged to the system commit (RAM + page file), so with a small page
                // file the cache's one big cudaMalloc fails while the VRAM is free.  An auto cache then tries three
                // quarters of the size, a few times, instead of stopping the engine.
                char commit[96] = "";
                if (auto_cache && failed < 8 && shrink_to(cache_bytes() / 4 * 3)) {
                    ++failed;
                    basalt::log::warn("basalt generate", "%s%s; trying a smaller expert cache: %d slots", err.c_str(),
                                 commit, o.expert_cache);
                    continue;
                }
                return fatal_start_error(err);
            }
            if (!auto_cache || attempt - failed >= 6) break;
            cudaMemset(xcache.device_slot(0), 0, (size_t) xcache.bytes());
            cudaDeviceSynchronize();
            const int64_t want = (int64_t) o.vram_reserve_mib << 20;
            const size_t rt_floor = std::min((size_t) want, basalt::core::kPagedRuntimeFloor);
            const auto read_free = [&]() -> size_t {
                size_t avail = 0, rt = 0, tb = 0;
                if (basalt::core::gpu_mem_info_after_reserve((size_t) want, &avail, &tb) != cudaSuccess) return 0;
                if (basalt::core::gpu_mem_info(&rt, &tb) == cudaSuccess && rt < rt_floor) return rt;
                return avail > 0 ? avail + (size_t) want : rt;
            };
            size_t free_b = read_free();
            // Give free-memory accounting time to settle before giving back resident expert slots.
            for (int settle = 0; settle < 3 && (int64_t) free_b < want - (64ll << 20); ++settle) {
                std::this_thread::sleep_for(std::chrono::milliseconds(150));
                const size_t fb2 = read_free();
                if (fb2 > free_b) free_b = fb2;
                else if (settle > 0) break;
            }
            if ((int64_t) free_b >= want - (64ll << 20)) break;
            // short by (want - free); a figure of 0 only says "at least": the first two such reads give back 1 GiB
            // each (the free figure read before the allocation can run high), later ones a quarter
            int64_t give = want - (int64_t) free_b + (64ll << 20);
            if (free_b < ((size_t) 16 << 20))
                give = std::max<int64_t>(give, ++zero_reads <= 2 ? 1ll << 30 : xcache.bytes() / 4);
            const int64_t keep_bytes = xcache.bytes() - give;
            basalt::log::warn("basalt generate", "only %lld MiB free once the slots are written (reserve %d MiB); "
                                 "shrinking the expert cache", (long long) (free_b >> 20), o.vram_reserve_mib);
            xcache.close();
            cudaDeviceSynchronize();
            std::this_thread::sleep_for(std::chrono::milliseconds(200));
            if (!shrink_to(keep_bytes)) break;
        }
        if (failed > 0 && o.expert_cache > 0)
            basalt::log::warn("basalt generate", "expert cache: %d slots (%.2f GiB) after %d smaller tries - a bigger "
                                 "page file lets it use more of the free VRAM",
                         o.expert_cache, (double) xcache.bytes() / 1073741824.0, failed);
    }
    // the slots wholly or partly under the KV's part of the elastic tail: the ones a full context takes back (the rest
    // of the tail pays for the reserve and headroom only when VRAM is short, so its experts are planned as held)
    const int64_t tail_gran = (int64_t) std::max<uint64_t>(basalt::core::vmm::granularity(), 1);
    const int64_t kv_part = std::min<int64_t>(xcache.elastic_bytes(), (int64_t) kv_unbacked / tail_gran * tail_gran);
    const int64_t kv_tail_slots = xcache.valid() && kv_part > 0
        ? xcache.full_slots() - xcache.slots_within(xcache.full_bytes() - kv_part) : 0;
    if (kv_tail_slots > 0)
        basalt::log::info("basalt generate", "elastic KV: %lld cells backed per session, the other %.2f GiB of KV are "
                             "the expert cache's last %lld slots until a request needs them",
                     (long long) kv_floor, (double) kv_unbacked / 1073741824.0, (long long) kv_tail_slots);
    if (o.expert_cache > 0) {
        const char* policy = profile.empty()
            ? "compulsory-miss (fills with whatever the run routes first)."
            : "PROFILE, ranked by routing frequency, no eviction.";
        basalt::log::info("basalt generate", "expert cache %lld slots, %.2f GiB of VRAM; policy is %s",
                     (long long) xcache.slots(), xcache.gib(), policy);
        xcache.set_per_layer_admission(false);
        // A GPU expert and the CPU's compute the same quantized expert with different float order, so a near-tie can
        // flip against a cache-off run; neither output is more correct than the other.  (native_expert_parity,
        // expert_parity and the grouped kernels' tests check the kernels themselves.)
        basalt::log::info("basalt generate", "the GPU computes the experts in the cache; it rounds differently from the CPU, "
                     "so a reply can differ slightly from a run without the cache (same quality).");
    }

    context.peer_prompt_bytes = peer_prompt_bytes;
    context.xcache = &xcache;
    context.kv_tail_slots = &kv_tail_slots;
    return cache_fill(context);
}

}
