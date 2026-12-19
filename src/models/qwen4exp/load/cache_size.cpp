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
#include "late_bytes.hpp"
#include "context.hpp"
#include "pin_plan.hpp"
#include "split_budget.hpp"
#include <chrono>
#include <thread>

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
    // what the peer's prompt buffers take on its card: they are allocated after its tier is filled, so the tier leaves them
    // free.  A peer takes the rows of the routed-only chunks up to kPeerSlowRows (kPeerNoFp4Rows for an NVFP4 pack on a
    // card without FP4 tensor cores), no streamed chunk.
    const auto peer_prompt = o.serve && o.peer_device >= 1
        ? basalt::prefill::Prefill::peer_memory(g, o.prefill_chunk, o.peer_device)
        : basalt::prefill::Prefill::PeerMemory{};
    auto peer_prompt_bytes = [&]() -> uint64_t { return peer_prompt.peer; };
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
        const int64_t peer_room = (int64_t) f1 - (((int64_t) std::max(o.peer_reserve_for(0), 128) << 20) +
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
        const int64_t reserve_b = (int64_t) o.vram_reserve_mib << 20;
        size_t avail_b = 0, total_b = 0;
        if (basalt::core::gpu_mem_info_after_reserve((size_t) reserve_b, &avail_b, &total_b) != cudaSuccess)
            return fatal_start_error("cannot read free VRAM for the expert cache");
        size_t free_b = avail_b + (size_t) reserve_b;
        // The batched prompt path's chunk buffers are allocated later, so they are reserved here - an over-subscribed
        // allocation can page to system memory and crawl.  With borrowing - the default with a profile - the prompt
        // path lends cache slots instead (`pf_borrow`, hoisted above so both cache-size branches read the same one).
        const int64_t prefill_mib = (o.prefill_chunk > 0 && !pf_borrow) ? 160 + (o.prefill_chunk * 680) / 1024 : 0;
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
                 ? (int64_t) basalt::core::DmtpDrafter::bind_bytes(context.dmtp->config(), context.srcs->mtp_draft_vocab, g.n_embd,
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
        la.one_card = stages.empty();
        la.slot0_is_solo = slot0_is_solo;
        la.mtp = *context.mtp_on;
        la.prompt_reads = o.prefill_chunk > 0;
        la.window_slots = slot_windows ? (int) bslot_ss[0].size() : 0;
        // the deferred checkpoint copy's spare device buffer: one running state of the first card's layers, its head
        // included (on a layer split too)
        la.checkpoint_layers = o.serve && o.prompt_cache > 0 ? (multi_gpu ? (*context.split_at)[0] : g.n_layers) : 0;
        la.draft_bind = (uint64_t) draft_bind;
        la.peer_prompt = peer_prompt.main;
        // the GDN mixer split by key head loads CUDA0's share of the GDN layers after the cache is sized
        int64_t gs_b = 0;
        if (o.peer_device >= 1) {
            int d0 = 0;
            cudaGetDevice(&d0);
            gs_b = basalt::core::Verifier::gs_cuda0_bytes(wt, g, d0, o.peer_device);
        }
        // the batch windows' rows: every slot's whole draft window when every expert still fits beside them, else the
        // most rows that leave them all resident, else up to the device-planned MoE tail's cap on partial-resident cards
        const auto window_b = [&](int rows) -> int64_t { return (int64_t) window_bytes(la, rows); };
        const LateBytes bare = late_bytes(la, 0, 0, false);   // all but the windows and their graphs
        const int64_t fixed = reserve_b + ((int64_t) prefill_mib << 20) + (int64_t) (bare.held() + bare.first) + gs_b;
        const int want = basalt::kernels::verify_window_rows(o.batch, o.spec);
        const int rows = auto_window_rows(o.batch, o.spec, K, batch_windows, multi_gpu, (int64_t) free_b - fixed,
                                          (int64_t) expert_total_bytes, window_b);
        o.window_rows = rows;
        context.window_arena_planned =
            o.serve ? basalt::core::Verifier::arena_bytes(g, la.head, n_vocab, la.k, la.max_cells, rows) : 0;
        // the start's graphs of the batch windows' bucketed row counts: what is left beside every expert, never a slot of
        // the expert cache
        o.window_graph_bytes =
            (int64_t) batch_graph_budget(rows, (int64_t) free_b - fixed - window_b(rows) - (int64_t) expert_total_bytes, batch_windows);
        LateBytes lb = late_bytes(la, rows, (uint64_t) o.window_graph_bytes, false);
        int64_t first_b = (int64_t) lb.first;
        // A cache with the elastic KV's tail gives a later allocation its room (Engine::graph_room).  Any other cannot
        // shrink, so the room is left now for what the slots' first use allocates: the graphs of the row counts the start
        // did not capture, and the other slots' drafter rings
        if (o.serve && kv_floor <= 0)
            first_b += (int64_t) batch_first_bytes(slot_windows, rows, (uint64_t) o.window_graph_bytes, o.batch,
                                                   batch_windows && *context.df_on ? context.dflash2->ring_set_bytes() : 0,
                                                   basalt::core::vmm::granularity());
        if (rows < want)
            basalt::log::info("basalt generate", "batch windows: %d rows (%d would leave experts out of VRAM)", rows, want);
        const int64_t base_b = reserve_b + ((int64_t) prefill_mib << 20) + (int64_t) lb.held() + gs_b + first_b;
        // page-locked host memory takes device memory for its mapping (pin_mapping_bytes), for what a server locks after
        // this (pin_plan.hpp): the RAM copy of the experts and the checkpoint pool
        if (o.serve) {
            PinFacts pf;
            pf.experts_in_ram = o.resident_cpu_experts;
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
                // the load reserves the solo chain's blocks before the RAM copy plans; the serve start tops the pool up to the
                // slots' count after it, in running states of its own size (the first card's session with its head, on a
                // layer split too), and those blocks are mapped too
                const uint64_t limit = (uint64_t) o.checkpoint_pool_mib << 20;
                pf.checkpoints = checkpoint_blocks(bytes, parts, limit, o.prompt_cache, 0).pinned;
                pf.checkpoint_topup = checkpoint_topup(pf.checkpoints, lb.checkpoint, limit, o.prompt_cache, o.batch);
            }
            la.pinned = pinned_after_cache(pf).total();
            lb = late_bytes(la, rows, (uint64_t) o.window_graph_bytes, false);
            context.pin_map_bytes = lb.pin_map;
        }
        // the log's figures: the draft head on its own, what the rest of the start loads, what the first requests add
        o.first_request_bytes = first_b;
        int64_t late_b = (int64_t) (lb.held() - lb.draft_bind) + gs_b + first_b;
        int64_t reserve = reserve_b + ((int64_t) prefill_mib << 20) + draft_bind + late_b;
        const int64_t blob = (int64_t) cache_slot_bytes;
        int64_t slots = ((int64_t) free_b - reserve) / blob;
        // chain B needs every expert of the card's layers to have a slot; without them it goes off and its reserve goes back
        if (multi_gpu && *context.pipe_batch_want && slots < (int64_t) (*context.split_at)[0] * g.n_expert) {
            chain_b_off(context, 0);
            reserve -= (int64_t) *context.kPairMib0 << 20;
            // A smaller physical reserve need not buy any more room in the runtime budget.
            const size_t reduced = (size_t) o.vram_reserve_mib << 20;
            if (basalt::core::gpu_mem_info_after_reserve(reduced, &avail_b, &total_b) != cudaSuccess)
                return fatal_start_error("cannot read free VRAM after releasing the pipe reserve");
            free_b = avail_b + reduced;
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
                size_t avail_r = 0;
                if (basalt::core::gpu_mem_info_after_reserve((size_t) r << 20, &avail_r, nullptr) != cudaSuccess)
                    return fatal_start_error("cannot read free VRAM for the smaller reserve");
                int64_t s2 = ((int64_t) avail_r - (((int64_t) prefill_mib << 20) + draft_bind + late_b)) / blob;
                if (!profile.empty()) s2 = std::min<int64_t>(s2, (int64_t) profile.size());
                if (s2 >= min_slots) {
                    basalt::log::warn("basalt generate", "expert cache auto: the %d MiB reserve leaves too few slots on "
                                     "this card (a working cache needs %lld): a %d MiB reserve instead -> %lld slots",
                             o.vram_reserve_mib, (long long) min_slots, r, (long long) s2);
                    o.vram_reserve_mib = r;
                    o.expert_cache = (int) s2;
                }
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
        size_t avail_b = 0;
        if (basalt::core::gpu_mem_info_after_reserve((size_t) o.vram_reserve_mib << 20, &avail_b, nullptr) != cudaSuccess)
            return fatal_start_error("cannot read free VRAM for the split cache");
        const int64_t prefill_mib = (o.prefill_chunk > 0 && !pf_borrow) ? 160 + (o.prefill_chunk * 680) / 1024 : 0;
        const auto slots_that_fit = [&] {
            return std::max<int64_t>(((int64_t) avail_b - (prefill_mib << 20)) / (int64_t) cache_slot_bytes, 0);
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
    // A native pack's blobs differ per layer, so with a profile its slots are sized per pair: the same VRAM holds more
    // IQ3_XXS experts than slots of the largest blob would.
    std::vector<int64_t> sized_slots;
    if (o.expert_cache > 0 && !profile.empty()) {
        const int64_t reserve_b = (int64_t) o.vram_reserve_mib << 20;
        size_t avail_b = 0, total_b = 0;
        if (basalt::core::gpu_mem_info_after_reserve((size_t) reserve_b, &avail_b, &total_b) != cudaSuccess)
            return fatal_start_error("cannot read free VRAM for the expert cache");
        const size_t free_b = avail_b + (size_t) reserve_b;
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
        //
        // Another process loading a model takes VRAM for a while and gives part of it back, so a figure read in the
        // middle of that is not the room this cache has.  While the figure is short it is read again every second
        // until it is enough, or has stopped moving (three reads within 32 MiB), or 45 s have passed.
        auto settled_free = [](size_t free_b, int64_t want, const auto& read_free) -> size_t {
            constexpr int kSettleSeconds = 45;
            constexpr int64_t kCalm = 32ll << 20;
            int calm = 0;
            for (int s = 0; s < kSettleSeconds && (int64_t) free_b < want - (64ll << 20) && calm < 3; ++s) {
                std::this_thread::sleep_for(std::chrono::seconds(1));
                const size_t now = read_free();
                const int64_t moved = (int64_t) now - (int64_t) free_b;
                calm = (moved < 0 ? -moved : moved) <= kCalm ? calm + 1 : 0;
                free_b = now;
            }
            return free_b;
        };
        int failed = 0;
        bool opened = false;          // the cache is open and kept as it is: its tail was unmapped, not reopened smaller
        bool tail_unmapped = false;
        for (int attempt = 0;; ++attempt) {
            bool ok = opened;
            if (!opened) {
                ok = sized_slots.empty()
                    ? xcache.open(o.expert_cache, g.n_layers, g.n_expert, (int64_t) basalt::kernels::cpu::expert_layout().max_blob, err)
                    : xcache.open_sized(sized_slots, g.n_layers, g.n_expert, err);
                opened = ok;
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
            if (!auto_cache || attempt - failed >= 24) break;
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
            const size_t first_read = free_b;
            if ((int64_t) free_b < want - (64ll << 20)) free_b = settled_free(free_b, want, read_free);
            if (free_b != first_read)
                basalt::log::info("basalt generate", "free VRAM %lld MiB once the slots are written, %lld MiB after it settled",
                             (long long) (first_read >> 20), (long long) (free_b >> 20));
            if ((int64_t) free_b >= want - (64ll << 20)) break;
            // short by (want - free); a figure of 0 only says "at least" that much, so the step is that much and the
            // next read says how much more
            const int64_t give = want - (int64_t) free_b + (64ll << 20);
            const int64_t keep_bytes = xcache.bytes() - give;
            basalt::log::warn("basalt generate", "only %lld MiB free once the slots are written (reserve %d MiB); "
                                 "shrinking the expert cache by %lld MiB", (long long) (free_b >> 20), o.vram_reserve_mib,
                         (long long) (give >> 20));
            // An elastic (segmented) cache keeps its arena: the tail is unmapped, not reopened smaller, so the VRAM
            // that frees later (another program's model unloaded) can be mapped back between requests.  Nothing is
            // resident in the slots yet, so the tail holds no expert and no loan.  The cache keeps at least the
            // prompt path's 128 slots; below that, or without segments, it is reopened smaller.
            if (!multi_gpu && xcache.segmented()) {
                int64_t keep = 0;
                for (const int64_t end : xcache.segment_ends())
                    if (end <= xcache.mapped_bytes() - give) keep = end;    // the largest boundary at or below what may stay
                std::string shrink_err;
                if (keep >= xcache.bytes_of(128) && keep < xcache.mapped_bytes() && xcache.shrink(keep, shrink_err)) {
                    tail_unmapped = true;
                    continue;
                }
            }
            xcache.close();
            opened = false;
            cudaDeviceSynchronize();
            std::this_thread::sleep_for(std::chrono::milliseconds(200));
            if (!shrink_to(keep_bytes)) break;
        }
        if (tail_unmapped && xcache.valid()) {
            o.expert_cache = (int) xcache.slots();
            basalt::log::info("basalt generate", "expert cache: %lld of %lld slots backed; the other %.2f GiB of the arena stay "
                                 "unmapped until VRAM frees",
                         (long long) xcache.slots(), (long long) xcache.full_slots(),
                         (double) (xcache.full_bytes() - xcache.bytes()) / 1073741824.0);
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
