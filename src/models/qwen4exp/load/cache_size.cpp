#include "basalt/core/diag.hpp"
#include "basalt/core/gpu_mem_info.hpp"
#include "basalt/core/vmm.hpp"
#include "basalt/kernels/sampler.hpp"
#include "basalt/program/image_loan.hpp"
#include "models/qwen4exp/cli/kv_batch.hpp"
#include "basalt/core/ram_load.hpp"
#include "basalt/platform/memory.hpp"
#include "basalt/models/vram_reserve.hpp"
#include "basalt/models/qwen4exp/shared_names.hpp"
#include "basalt/models/qwen4exp/kernels/verify_kernels.hpp"
#include "window_rows.hpp"
#include "context.hpp"
#include "pin_plan.hpp"
#include "split_budget.hpp"
#include <chrono>
#include <thread>

namespace basalt::models::qwen4exp::generate {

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
    auto& mtp = *context.mtp;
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
        const bool want_moe_tp = basalt::kernels::cpu::expert_layout_can_tp2_moe() &&
                                 basalt::core::exp_flag("tp_moe_ep", 0.0) == 0.0;
        if (want_moe_tp) {
            if (!basalt::kernels::cpu::expert_layout_halve_ff(err)) return fatal_start_error(err);
            tp.moe_tp = true;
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
        } else {
            // EP=2 expert partition: per-layer snake-interleave (0,3 -> rank 0; 1,2 -> rank 1) in profile frequency order
            // so both ranks hold 50% of experts per layer (5,120 each = 8.44 GiB/GPU) with balanced hotness and zero overlap.
            std::vector<std::vector<int32_t>> by_layer((size_t) g.n_layers);
            std::vector<uint8_t> seen((size_t) (g.n_layers * g.n_expert), 0);
            for (const auto& pr : profile) {
                if (pr.first >= 0 && pr.first < g.n_layers && pr.second >= 0 && pr.second < g.n_expert) {
                    const size_t idx = (size_t) (pr.first * g.n_expert + pr.second);
                    if (!seen[idx]) {
                        seen[idx] = 1;
                        by_layer[(size_t) pr.first].push_back(pr.second);
                    }
                }
            }
            for (int64_t l = 0; l < g.n_layers; ++l)
                for (int64_t e = 0; e < g.n_expert; ++e)
                    if (!seen[(size_t) (l * g.n_expert + e)]) by_layer[(size_t) l].push_back((int32_t) e);
            std::vector<std::pair<int32_t, int32_t>> p0, p1;
            p0.reserve((size_t) (g.n_layers * g.n_expert / 2));
            p1.reserve((size_t) (g.n_layers * g.n_expert / 2));
            for (int64_t l = 0; l < g.n_layers; ++l) {
                const auto& vec = by_layer[(size_t) l];
                for (size_t i = 0; i < vec.size(); ++i) {
                    const int m = (int) (i & 3);
                    if (m == 0 || m == 3) p0.emplace_back((int32_t) l, vec[i]);
                    else p1.emplace_back((int32_t) l, vec[i]);
                }
            }
            profile.swap(p0);
            tp.profile.swap(p1);
            basalt::log::info("basalt generate", "TP=2 EP=2 partition: rank 0 %zu experts, rank 1 %zu experts (snake-interleaved per layer)",
                              profile.size(), tp.profile.size());
        }
    }
    // what the peer's prompt buffers take on its card: they are allocated after its tier is filled, so the tier leaves them
    // free.  A peer takes the rows of the routed-only chunks up to kPeerSlowRows (kPeerNoFp4Rows for an NVFP4 pack on a
    // card without FP4 tensor cores), no streamed chunk.
    auto peer_prompt_bytes = [&]() -> uint64_t {
        return o.serve && o.peer_device >= 1 ? basalt::prefill::Prefill::peer_bytes(o.prefill_chunk, o.peer_device) : 0;
    };
    // the GDN mixer split is priced once, before either card sizes its experts: its peer reserve displaces experts
    // only when the cards cannot hold them all
    int64_t peer_room_bytes = 0;   // what the peer's expert tier may hold
    if (o.peer_device >= 1) {
        int d0 = 0, count = 0;
        size_t f0 = 0, t0 = 0, f1 = 0, t1 = 0;
        cudaGetDevice(&d0);
        basalt::core::gpu_mem_info(&f0, &t0);
        if (cudaGetDeviceCount(&count) == cudaSuccess && o.peer_device < count && cudaSetDevice(o.peer_device) == cudaSuccess) {
            basalt::core::gpu_mem_info(&f1, &t1);
            (void) cudaSetDevice(d0);
        }
        (void) cudaGetLastError();
        const int max_t = basalt::kernels::verify_window_rows(o.batch, o.spec);
        const int64_t hs = native_head.loaded()
            ? basalt::core::Verifier::hs_peer_bytes(native_head.row_bytes(), native_head.type(), n_vocab, g.n_embd, max_t,
                                                    d0, o.peer_device) : 0;
        const int64_t peer_room = (int64_t) f1 - (((int64_t) std::max(o.peer_reserve_mib, 128) << 20) +
                                                  (int64_t) basalt::core::PeerExperts::device_overhead_bytes(g.n_embd, g.n_ff) + hs +
                                                  (int64_t) peer_prompt_bytes());
        // CUDA0's cache: its free memory less the reserve and what loads after the cache
        const int64_t cache0 = std::max<int64_t>(0, (int64_t) f0 - (((int64_t) o.vram_reserve_mib + 1024) << 20));
        const int64_t outside = std::max<int64_t>(0, (int64_t) expert_total_bytes - cache0 - std::max<int64_t>(peer_room, 0));
        peer_room_bytes = std::max<int64_t>(peer_room, 0);
        const int64_t split = basalt::core::Verifier::gs_peer_bytes(wt, g, d0, o.peer_device);
        basalt::core::Verifier::gs_decide(wt, g, d0, o.peer_device, max_t, std::min(split, outside));
    }
    basalt::core::ExpertCache xcache;
    // the sessions' unbacked KV, what their cells beyond the floor would take: the KV's part of the cache's elastic tail
    uint64_t kv_unbacked = 0;
    if (kv_floor > 0) {
        auto add = [&](const basalt::core::SessionState& s) {
            kv_unbacked += basalt::core::session_kv_bytes_for(s, s.max_cells) - basalt::core::session_kv_bytes_for(s, kv_floor);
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
    if (o.expert_cache < 0) {
        // the prompt path's cuBLAS handle is made now, so the free figure below already has its device memory out
        if (o.serve && o.prefill_chunk > 0 && !basalt::prefill::Gemm::prepare_handle(err)) return fatal_start_error(err);
        if (o.serve) basalt::core::Verifier::prepare_device();   // and the verify windows' kernel tables on this card
        size_t free_b = 0, total_b = 0;
        basalt::core::gpu_mem_info(&free_b, &total_b);
        // The batched prompt path's chunk buffers are allocated later, so they are reserved here - an over-subscribed
        // allocation can page to system memory and crawl.  With borrowing - the default with a profile - the prompt
        // path lends cache slots instead (`pf_borrow`, hoisted above so both cache-size branches read the same one).
        // Under TP=2, experts are permanently VRAM-resident (no borrowing) and init_prompt picks the exact prefill chunk
        // that fits in the remaining free VRAM on both ranks, so do not charge the pre-auto ceiling (65536) here.
        const int64_t prefill_mib = (!tp_on && o.prefill_chunk > 0 && !pf_borrow) ? 160 + (o.prefill_chunk * 680) / 1024 : 0;
        // the draft layer's head and logits, and the block drafter's head buffers, are allocated when they bind, after
        // this
        const basalt::core::NativeHead& draft_head = multi_gpu ? mtp_head : native_head;
        const int64_t draft_bind =
            ((!o.mtp.empty() && draft_head.loaded())
                 ? (int64_t) mtp.bind_bytes(draft_head.row_bytes(), draft_head.type(), n_vocab) : 0) +
            ((o.serve && *context.df_on && native_head.loaded())
                 ? (int64_t) context.dflash2->bind_bytes(native_head, n_vocab) : 0) +
            ((o.serve && *context.dm_on && native_head.loaded())
                 ? (int64_t) context.dmtp->bind_bytes(native_head, n_vocab) : 0);
        // What loads after the cache is sized.  The reserve is the VRAM this card keeps free while the engine serves, so
        // everything the card still allocates is counted here, beside the reserve: what the rest of the start
        // allocates, and what the first requests add (`first_b` of it).  A buffer is counted from its shape by the code
        // that allocates it; the CUDA runtime's own memory (graphs, streams, kernel modules) has no shape and is
        // counted as measured (runtime_figures.hpp).
        int64_t late_b = 0, first_b = 0;
        const bool batch_windows = o.serve && o.batch >= 2 && slot0_is_solo;
        const bool slot_windows = !bslot_ss.empty() && cli::kv_has_batch_kernels(o.kv, (int) o.kv_resident);
        // the verify window's arena as init lays it out for windows of `rows` rows
        const auto arena_b = [&](int rows) -> int64_t {
            return o.serve ? (int64_t) basalt::core::Verifier::arena_bytes(wt, g, ss, native_head.loaded() ? &native_head : nullptr,
                                                                           rows)
                           : 0;
        };
        // and with it the device buffers of the slots' sessions under those windows (init_slots)
        const auto window_b = [&](int rows) -> int64_t {
            if (!o.serve) return 0;
            const int slots = slot_windows ? (int) bslot_ss[0].size() : 0;
            return arena_b(rows) + (int64_t) basalt::core::Verifier::slots_arena_bytes(g, ss, slots, rows);
        };
        if (o.serve) {
            late_b += (int64_t) serve::kStartRuntimeBytes;
            if (o.prefill_chunk > 0) first_b += (int64_t) serve::kPromptLateBytes;
            if (stages.empty()) {   // one card: it holds the head, and its start captures the solo windows' graphs
                late_b += (int64_t) (serve::kHistSlots * sizeof(int32_t));   // the penalty history (Engine::init_verify)
                // the home session's set (Verifier::warm_graphs) and the first slot's (Engine::warm_solo_graphs)
                late_b += (int64_t) serve::kSoloGraphBytes * (slot0_is_solo ? 2 : 1);
                // the sampler's sorted rows, which the first request with a long list takes
                first_b += (int64_t) basalt::kernels::sampler_wide_bytes((int) n_vocab);
            }
            if (*context.mtp_on) late_b += (int64_t) serve::kDraftGraphBytes;   // MtpDrafter::prewarm
        }
        const int64_t reserve_b = (int64_t) o.vram_reserve_mib << 20;
        // the GDN mixer split by key head loads CUDA0's share of the GDN layers after the cache is sized
        if (o.peer_device >= 1) {
            int d0 = 0;
            cudaGetDevice(&d0);
            late_b += basalt::core::Verifier::gs_cuda0_bytes(wt, g, d0, o.peer_device);
        }
        // the deferred checkpoint copy's spare device buffer (one running state, its head included) is allocated after the
        // cache (the first card's running state, on a layer split too)
        if (o.serve && o.prompt_cache > 0) {
            late_b += (int64_t) (basalt::core::conversation_checkpoint_bytes(ss, g) + basalt::core::kRunningHeadBytes);
        }
        // the batch windows' rows: every slot's whole draft window when every expert still fits beside them, else the
        // most rows that leave them all resident, else up to the device-planned MoE tail's cap on partial-resident cards
        int64_t graph_floor = 0;   // the graph room the slots' first use needs whatever the start captures
        {
            const uint64_t card0_experts = tp_on ? (context.tp->moe_tp ? expert_total_bytes : (expert_total_bytes + 1) / 2) : expert_total_bytes;
            const int want = basalt::kernels::verify_window_rows(o.batch, o.spec);
            const int64_t fixed = reserve_b + ((int64_t) prefill_mib << 20) + draft_bind + late_b + first_b;
            const int rows = auto_window_rows(o.batch, o.spec, K, batch_windows, multi_gpu,
                                              (int64_t) free_b - fixed, (int64_t) card0_experts, window_b);
            o.window_rows = rows;
            context.window_arena_planned = (uint64_t) arena_b(rows);
            late_b += window_b(rows);
            // the start's graphs of the batch windows' bucketed row counts (1..32, step 8 to 64, step 16 past 64): what
            // is left beside every expert, up to ~22 MiB a count; never a slot of the expert cache
            constexpr int64_t kGraphBytesPerCount = 22ll << 20;
            const int64_t counts = basalt::core::Verifier::batch_graph_count(rows);
            const int64_t left = (int64_t) free_b - fixed - window_b(rows) - (int64_t) card0_experts;
            o.window_graph_bytes = batch_windows ? std::max<int64_t>(0, std::min<int64_t>(left, counts * kGraphBytesPerCount)) : 0;
            late_b += o.window_graph_bytes;
            // A cache with the elastic KV's tail gives a later allocation its room (Engine::graph_room).  Any other
            // cannot shrink, so the room is left now for what the slots' first use allocates: the graphs of the row
            // counts the start did not capture, and the other slots' drafter rings
            if (o.serve && o.batch >= 2 && kv_floor <= 0) {
                const int64_t reserve = counts * kBatchGraphReservePerCount;
                if (slot_windows) graph_floor = reserve;
                if (slot_windows && reserve > o.window_graph_bytes) first_b += reserve - o.window_graph_bytes;
                if (batch_windows && *context.df_on) {
                    const uint64_t gran = std::max<uint64_t>(basalt::core::vmm::granularity(), 1);
                    first_b += (int64_t) ((context.dflash2->ring_set_bytes() + gran - 1) / gran * gran) * (o.batch - 1);
                }
            }
            if (rows < want)
                basalt::log::info("basalt generate", "batch windows: %d rows (%d would leave experts out of VRAM)", rows, want);
        }
        const int64_t base_b = reserve_b + ((int64_t) prefill_mib << 20) + draft_bind + late_b + first_b;
        // page-locked host memory takes device memory per GiB mapped: a 1 GiB probe gives the rate, applied to what a
        // server locks after this (pin_plan.hpp): the RAM copy of the experts and the checkpoint pool
        if (o.serve) {
            PinFacts pf;
            pf.experts_in_ram = !tp_on && o.resident_cpu_experts;
            pf.pin = o.resident_pin;
            pf.expert_bytes = expert_total_bytes;
            pf.cache_room = (uint64_t) std::max<int64_t>((int64_t) free_b - base_b, 0);
            pf.profile_blobs.reserve(profile.size());
            for (const auto& pr : profile)
                pf.profile_blobs.push_back((int64_t) basalt::kernels::cpu::expert_layout().blob_size(pr.first, pr.second));
            pf.prompt_lends = o.prefill_chunk > 0 && pf_borrow;
            pf.lend_auto = o.prefill_auto;
            pf.kv_tail_bytes = kv_unbacked;
            pf.peer_exclusive = o.peer_exclusive;
            pf.peer_room = (uint64_t) peer_room_bytes;
            pf.resident_budget = o.resident_budget;
            basalt::platform::HostMemory hm;
            pf.ram_known = basalt::platform::host_available_memory(hm);
            pf.pinnable = hm.pinnable;
            pf.ram_reserve = basalt::core::plan_reserve(basalt::platform::ram_reserve());
            if (o.prompt_cache > 0) {
                uint64_t bytes = 0;
                std::vector<uint64_t> parts;
                checkpoint_parts(g, ss, stages, bytes, parts);
                if (tp_on) {
                    bytes += basalt::core::conversation_checkpoint_bytes(context.tp->ss, g);
                    basalt::core::ConversationStateSizes z;
                    std::string ze;
                    const bool known = basalt::core::conversation_session_sizes(g, context.tp->ss, z, ze);
                    parts.push_back(known && z.gdn >= basalt::core::CheckpointBytes::allocator_type::kMinBytes
                                        ? (uint64_t) z.gdn
                                        : 0);
                }
                // the load reserves the solo chain's blocks before the RAM copy plans; the serve start tops the pool up to the
                // slots' count after it, in running states of its own size (the first card's session with its head, on a
                // layer split too), and those blocks are mapped too
                const uint64_t limit = (uint64_t) o.checkpoint_pool_mib << 20;
                pf.checkpoints = checkpoint_blocks(bytes, parts, limit, o.prompt_cache, 0).pinned;
                pf.checkpoint_topup = checkpoint_topup(pf.checkpoints,
                                                       basalt::core::conversation_checkpoint_bytes(ss, g) +
                                                           basalt::core::kRunningHeadBytes,
                                                       limit, o.prompt_cache, o.batch);
            }
            const uint64_t pinned = pinned_after_cache(pf).total();
            if (pinned > 0) {
                uint64_t probed_map = 0;
                void* probe = nullptr;
                const size_t pb = (size_t) 1 << 30;
                cudaDeviceSynchronize();
                size_t f0 = 0, f1 = 0, t0 = 0;
                basalt::core::gpu_mem_info(&f0, &t0);
                if (cudaHostAlloc(&probe, pb, cudaHostAllocMapped | cudaHostAllocPortable) == cudaSuccess) {
                    basalt::core::gpu_mem_info(&f1, &t0);
                    cudaFreeHost(probe);
                    const double per_gib = f0 > f1 ? (double) (f0 - f1) : 0.0;
                    probed_map = (uint64_t) (per_gib * (double) pinned / (double) pb);
                    late_b += (int64_t) probed_map;
                }
                cudaGetLastError();
                context.pin_map_bytes = std::max(probed_map, basalt::core::pin_mapping_bytes(pinned));
            }
        }
        o.first_request_bytes = first_b;
        late_b += first_b;
        int64_t reserve = reserve_b + ((int64_t) prefill_mib << 20) + draft_bind + late_b;
        const int64_t blob = (int64_t) cache_slot_bytes;
        int64_t slots = ((int64_t) free_b - reserve) / blob;
        // chain B needs every expert of the card's layers to have a slot; without them it goes off and its reserve goes back
        if (multi_gpu && *context.pipe_batch_want && slots < (int64_t) (*context.split_at)[0] * g.n_expert) {
            chain_b_off(context, 0);
            reserve -= (int64_t) *context.kPairMib0 << 20;
            slots = ((int64_t) free_b - reserve) / blob;
        }
        // tensor mode holds every expert: the batch windows' graphs took what was left beside them before the first
        // requests' rings and the page-locked mapping were counted, so they give back what the experts are short, down
        // to the room the slots' first use needs anyway
        if (tp_on && !profile.empty() && slots < (int64_t) profile.size() && o.window_graph_bytes > graph_floor) {
            const int64_t short_b = (int64_t) profile.size() * blob - ((int64_t) free_b - reserve);
            const int64_t give = std::min<int64_t>(short_b, o.window_graph_bytes - graph_floor);
            o.window_graph_bytes -= give;
            late_b -= give;
            reserve -= give;
            slots = ((int64_t) free_b - reserve) / blob;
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
            int64_t without = ((int64_t) free_b + (int64_t) slot_kv_cuda0 - reserve) / blob;
            if (!profile.empty()) without = std::min<int64_t>(without, (int64_t) profile.size());
            const bool swaps = !profile.empty() && o.expert_cache < (int64_t) profile.size() && without >= (int64_t) profile.size();
            if (without > 0 && (swaps || o.expert_cache * 2 < without))
                basalt::log::warn("basalt", "the %d batch slots' sessions (the first is the solo one) take %.1f GiB of CUDA0 beyond it, leaving an "
                                     "expert cache of %d slots (%.1f GiB) where %lld would fit without them%s. Lower "
                                     "--max-context or --max-running",
                             o.batch, (double) slot_kv_cuda0 / 1073741824.0, o.expert_cache,
                             (double) o.expert_cache * (double) blob / 1073741824.0, (long long) without,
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
        const int64_t min_slots = (o.prefill_chunk > 0 && pf_borrow)
            ? ((int64_t) basalt::prefill::Prefill::bytes_needed(g, ss, min_chunk) + blob - 1) / blob + 128 : 1;
        if (o.expert_cache < min_slots && !o.vram_reserve_given && o.vram_reserve_mib > kSmallReserveMib) {
            // the largest reserve (in MiB) that still leaves min_slots
            const int64_t fit_mib = ((int64_t) free_b - draft_bind - late_b - min_slots * blob) / (1 << 20) - prefill_mib;
            if (fit_mib >= kSmallReserveMib) {
                const int r = (int) std::min<int64_t>(fit_mib, o.vram_reserve_mib);
                int64_t s2 = ((int64_t) free_b - (((int64_t) (r + prefill_mib) << 20) + draft_bind + late_b)) / blob;
                if (!profile.empty()) s2 = std::min<int64_t>(s2, (int64_t) profile.size());
                basalt::log::warn("basalt generate", "expert cache auto: the %d MiB reserve leaves too few slots on "
                                     "this card (a working cache needs %lld): a %d MiB reserve instead -> %lld slots",
                             o.vram_reserve_mib, (long long) min_slots, r, (long long) s2);
                o.vram_reserve_mib = r;
                o.expert_cache = (int) s2;
            }
        }
        if (o.expert_cache == 0) {
            // what is short, and what makes room: the numbers a small card picks from
            const int64_t at_reserve = o.vram_reserve_given ? o.vram_reserve_mib
                                                            : std::min(o.vram_reserve_mib, kSmallReserveMib);
            const int64_t need_b = ((at_reserve + prefill_mib) << 20) + draft_bind + late_b + min_slots * blob;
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
                         (long long) min_slots, (long long) ((min_slots * blob) >> 20), (long long) short_mib,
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
        size_t free_b = 0, total_b = 0;
        basalt::core::gpu_mem_info(&free_b, &total_b);
        // Under TP=2, experts are permanently VRAM-resident (no borrowing) and init_prompt picks the exact prefill chunk
        // that fits in the remaining free VRAM on both ranks, so do not charge the pre-auto ceiling (65536) here.
        const int64_t prefill_mib = (!tp_on && o.prefill_chunk > 0 && !pf_borrow) ? 160 + (o.prefill_chunk * 680) / 1024 : 0;
        int64_t reserve = ((int64_t) o.vram_reserve_mib + prefill_mib) << 20;
        int64_t fit = std::max<int64_t>(((int64_t) free_b - reserve) / (int64_t) cache_slot_bytes, 0);
        if (*context.pipe_batch_want && std::min<int64_t>(o.expert_cache, fit) < (int64_t) (*context.split_at)[0] * g.n_expert) {
            chain_b_off(context, 0);   // o.vram_reserve_mib has just lost kPairMib0: the reserve and the fit follow it
            reserve = ((int64_t) o.vram_reserve_mib + prefill_mib) << 20;
            fit = std::max<int64_t>(((int64_t) free_b - reserve) / (int64_t) cache_slot_bytes, 0);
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
    // A native pack's blobs differ per layer, so with a profile its slots are sized per pair: the same VRAM holds more
    // IQ3_XXS experts than slots of the largest blob would.
    std::vector<int64_t> sized_slots;
    if (o.expert_cache > 0 && !profile.empty()) {
        size_t free_b = 0, total_b = 0;
        basalt::core::gpu_mem_info(&free_b, &total_b);
        const auto& lay = basalt::kernels::cpu::expert_layout();
        const uint64_t budget = (uint64_t) o.expert_cache * cache_slot_bytes;   // what the uniform sizing granted
        const size_t free_room = free_b > ((size_t) o.vram_reserve_mib << 20) ? free_b - ((size_t) o.vram_reserve_mib << 20) : 0;
        std::vector<int64_t> blobs;
        blobs.reserve(profile.size());
        for (const auto& pr : profile) blobs.push_back((int64_t) lay.blob_size(pr.first, pr.second));
        const int64_t n_sized = basalt::core::blobs_within(blobs, std::min<uint64_t>(budget, (uint64_t) free_room));
        // An exact count is never trimmed to the room: it is honoured, or the start stops. (A count above the
        // profile's size is clamped to it.)
        const int64_t asked = std::min<int64_t>(o.expert_cache, (int64_t) profile.size());
        if (!auto_cache && n_sized < asked) {
            return fatal_start_error(basalt::core::exact_slots_refusal(
                o.expert_cache, basalt::core::blobs_within(blobs, (uint64_t) free_room), "", free_b, o.vram_reserve_mib));
        }
        sized_slots.assign(blobs.begin(), blobs.begin() + n_sized);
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
            size_t free_b = 0, total_b = 0;
            basalt::core::gpu_mem_info(&free_b, &total_b);
            const int64_t want = (int64_t) o.vram_reserve_mib << 20;
            // Give free-memory accounting time to settle before giving back resident expert slots.
            for (int settle = 0; settle < 3 && (int64_t) free_b < want - (64ll << 20); ++settle) {
                std::this_thread::sleep_for(std::chrono::milliseconds(150));
                size_t fb2 = 0, tb2 = 0;
                basalt::core::gpu_mem_info(&fb2, &tb2);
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
        basalt::log::info("basalt generate", "expert cache %lld slots, %.2f GiB of VRAM; policy is",
                     (long long) xcache.slots(), xcache.gib());
        xcache.set_per_layer_admission(false);
        // A GPU expert and the CPU's compute the same quantized expert with different float order, so a near-tie can
        // flip against a cache-off run; neither output is more correct than the other.  (native_expert_parity,
        // expert_parity and the grouped kernels' tests check the kernels themselves.)
        basalt::log::info("basalt generate", "the GPU computes the experts in the cache; it rounds differently from the CPU,\n"
                     "                 so a reply can differ slightly from a run without the cache (same quality).");
        if (profile.empty()) {
            basalt::log::raw("                 compulsory-miss (fills with whatever the run routes first).\n");
        } else {
            basalt::log::raw("                 PROFILE, ranked by routing frequency, no eviction.\n");
        }
    }

    context.peer_prompt_bytes = peer_prompt_bytes;
    context.xcache = &xcache;
    context.kv_tail_slots = &kv_tail_slots;
    return cache_fill(context);
}

}
