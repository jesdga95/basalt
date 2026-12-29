// src/models/qwen4exp/load/tensor_cards.inc - the two cards a tensor start plans for (included only by
// memory_plan.cpp).
// TP keeps a complete, different half of the routed weights on each rank. There is no
// elastic KV tail or loan from the expert cache. Size the requested slots, never fewer.
void tensor_cards(const model::MemoryAsk& ask, const Options& o, const PlanPack& k, model::MemoryPlan& p,
                  bool compact = false) {
    using core::cuda_malloc_bytes;
    const auto session_g = tp2_geometry(k.g);   // the sessions are sized before the feed-forward rows are halved
    auto g = session_g;
    g.n_ff = k.g.n_ff / 2;
    const int sessions = std::max(1, o.batch);
    const int rows = kernels::verify_window_rows(o.batch, o.spec);
    int window_rows = rows;
    const int64_t want = p.context;
    const auto& layout = kernels::cpu::expert_layout();
    const uint64_t half = layout.max_blob;
    const uint64_t stride = generate::tensor_stride(half);
    const auto* tensors = k.mf.meta().get("tensors");
    const uint64_t embd = tensor_bytes(tensors, "token_embd.weight");
    const uint64_t hot = embd / k.n_vocab * std::min<int64_t>(core::NativeEmbed::kHotRows, k.n_vocab);
    const uint64_t dense = k.i8.bytes_tp2(k.g);
    // The small GDN projections are sliced into a second slab after the dense arena lands.
    uint64_t slices = 0;
    for (int64_t l = 0; l < k.g.n_layers; ++l) {
        if (core::is_qsa_layer(k.g, l)) continue;
        const std::string prefix = "blk." + std::to_string(l) + ".";
        for (const char* key : {"ssm_conv1d.weight", "ssm_alpha.weight", "ssm_beta.weight", "ssm_a", "ssm_dt.bias"})
            slices += ((tensor_bytes(tensors, prefix + key) / 2 + 255) / 256) * 256;
    }
    const uint64_t loaded = cuda_malloc_bytes(k.arena) + cuda_malloc_bytes(k.native) + cuda_malloc_bytes(dense) +
                            cuda_malloc_bytes(core::hc_fp8_bytes(0, k.g.n_layers));
    const bool mtp = k.has_mtp && o.spec >= 2;
    const bool windows = o.batch > 0 && cli::kv_has_batch_kernels(ask.kv, (int) o.kv_resident);
    const bool a3b = shape_of(k.g) == kA3bShape && !platform::gpu_memory_pages();
    const int mib = program::resolve_vram_reserve(o.vram_reserve_given, o.vram_reserve_mib,
        a3b ? kQwen4A3bReserve.mib : kQwen4expReserve.mib, program::serve::vram_floor_mib()).mib;
    const int r1 = (int) (k.n_vocab - k.n_vocab / 2 / 128 * 128);
    const uint64_t taps = k.dflash2 ? core::Dflash2Drafter::prompt_taps().device_bytes(
        (int64_t) k.dc.targets.size() * g.n_embd) : 0;
    const uint64_t host_index = compact ? 2ull * (sessions - 1) * core::tensor_host_index_bytes(session_g, want) : 0;
    p.host.pinned = host_index + embd + 2 * k.dflash2_book + taps +
                    2 * (uint64_t) sessions * core::session_host_bytes(session_g, want);
    if (mtp) p.host.pinned += core::MtpDrafter::host_bytes(k.draft, want, o.spec, o.mtp_window, o.batch);
    if (ask.req.ple_io == "ram") p.host.ple = tensor_bytes(tensors, "per_layer_token_embd.weight");
    if (!o.mmap_experts) p.host.expert_bytes = p.experts_total_bytes;
    const uint64_t mapped = core::pin_mapping_bytes(p.host.pinned + p.host.ple);
    const uint64_t mapped_early = core::pin_mapping_bytes(host_index + embd + p.host.ple +
        2 * (uint64_t) sessions * core::session_host_bytes(session_g, want));
    for (int rank = 0; rank < 2; ++rank) {
        const auto& room = ask.cards[(size_t) rank];
        model::CardMemory c;
        c.device = room.device;
        c.free = room.free;
        c.reserve = (uint64_t) (rank ? std::max(0, o.peer_reserve_for(0)) : mib) * kMiB;
        const uint64_t head_bytes = rank ? kernels::w8a8_plane_bytes(r1, (int) g.n_embd) : k.head_form.bytes();
        c.weights = loaded + (rank ? 0 : cuda_malloc_bytes(hot));
        // By slot admission the dense slabs, embedding, mRoPE and session mappings are already live.
        // The GDN slices are deferred until place_start, the head and drafter until after the slots.
        c.workspace = mapped_early + cuda_malloc_bytes(kernels::native_q8_1_bytes(8192)) +
                      cuda_malloc_bytes(kernels::hc_fp8_mix_scratch_bytes());
        if (o.vision)
            c.vision = cuda_malloc_bytes((want + 64) * (1 + std::min(sessions, kernels::kMropeSlots)) * 3 * sizeof(int32_t));
        const uint64_t early = c.used();
        c.weights += cuda_malloc_bytes(slices) + cuda_malloc_bytes(head_bytes);
        c.workspace += mapped - mapped_early + serve::kTensorHandleBytes;
        if (rank) {
            c.workspace += cuda_malloc_bytes((uint64_t) std::max(rows, 64) * r1 * sizeof(float));
        } else {
            c.workspace += cuda_malloc_bytes((uint64_t) k.n_vocab * sizeof(float));
            if (k.dflash2) {
                c.weights += cuda_malloc_bytes(k.srcs.dflash2.bytes - 2 * k.dflash2_book);
                // plan_bytes includes the device fallback for the normally mapped prompt taps.
                const uint64_t draft = core::Dflash2Drafter::plan_bytes(k.dc, k.g, sessions, rows, k.srcs.dflash2.bytes,
                                                                         k.head_form.bytes());
                c.workspace += draft - k.srcs.dflash2.bytes - taps;
            }
            if (mtp) {
                c.weights += k.mtp_layer;
                c.workspace += core::MtpDrafter::working_bytes(k.draft, g.n_expert_used, want, o.spec, o.mtp_window, o.batch) +
                               core::MtpDrafter::stores_bytes(k.draft, want, want, o.batch, o.spec, o.mtp_window);
            }
        }
        generate::size_sessions(c, o, session_g, nullptr, o.spec, want, 0, sessions - 1);   // no elastic KV: no floor
        uint64_t slot_bytes = core::slot_state_bytes(session_g, want, 0, -1);
        const uint64_t session_bytes = c.kv - (uint64_t) (sessions - 1) * slot_bytes;
        if (compact) {
            slot_bytes = core::tensor_compact_bytes(session_g, want);
            c.kv = c.kv_full = session_bytes + (sessions - 1) * slot_bytes;
            c.kv_per_token -= (sessions - 1) * session_g.n_qsa_layers() * (512 - kernels::kIndex12Bytes) / 4;
        }
        c.sessions = sessions;
        c.workspace += cuda_malloc_bytes(session_bytes) - session_bytes +
                       (sessions - 1) * (cuda_malloc_bytes(slot_bytes) - slot_bytes);
        const uint64_t fixed = c.used();
        const uint64_t before_experts = fixed < room.free ? room.free - fixed : 0;
        // Tensor mode never borrows expert slots for the prompt path: reserve at least the smallest chunk's prompt
        // and TP sync buffers on each rank so slot admission and init_prompt leave the VRAM reserve intact.
        uint64_t prompt_min = 0;
        if (o.prefill_chunk > 0) {
            const int64_t min_chunk = std::min<int64_t>(o.prefill_chunk, generate::kTensorMinPromptChunk);
            core::SessionState pss;
            core::prompt_session_carve(session_g, want, g.n_expert_used, reinterpret_cast<void*>(uint64_t{1} << 20), pss, 0, -1);
            const uint64_t pf_b = cuda_malloc_bytes(prefill::Prefill::bytes_needed(g, pss, min_chunk, true));
            delete[] pss.qsa_states;
            const uint64_t sync_b = generate::tensor_sync_vram_bytes(min_chunk, g.n_embd, g.n_expert_used, rows, false);
            prompt_min = pf_b + sync_b;
        }
        generate::LateAsk a;
        a.g = &g;
        a.head = rank ? nullptr : &k.head_form;
        a.n_vocab = rank ? 0 : k.n_vocab; // the second rank's logits are in its head allocation
        a.k = g.n_expert_used;
        a.max_cells = want;
        a.serve = true;
        a.slot0_is_solo = o.batch > 0;
        a.mtp = !rank && mtp;
        a.prompt_reads = o.prefill_chunk > 0;
        a.window_slots = windows ? sessions : 0;
        a.checkpoint_layers = !rank && o.prompt_cache > 0 ? g.n_layers : 0;
        if (!rank)
            a.draft_bind = k.dflash2 ? core::Dflash2Drafter::bind_bytes(k.dc, k.srcs.mtp_draft_vocab, g.n_embd, sessions,
                                                                         k.head_form, k.n_vocab) : k.draft_bind;
        if (!rank && o.prompt_cache > 0) {
            const uint64_t running = generate::late_bytes(a, 0, 0, false).checkpoint;
            a.pinned = std::min<uint64_t>((uint64_t) o.checkpoint_pool_mib * kMiB, (o.prompt_cache + 1ull) * running * 2);
            p.host.pinned += a.pinned;
        }
        // CUDA0 picks the shared window and budgets captures before charging the
        // checkpoint mapping, the other slots' rings and per-expert padding.
        const bool batch_windows = !rank && o.batch >= 2 && a.slot0_is_solo;
        const int64_t available = (int64_t) before_experts - (int64_t) c.reserve;
        uint64_t graphs = 0;
        if (!rank && o.expert_cache <= 0) {   // 0 is auto too
            auto sizing = a;
            sizing.pinned = 0;
            const auto bare = generate::late_bytes(sizing, 0, 0, false);
            const int64_t left = available - (int64_t) (bare.held() + bare.first) - (int64_t) prompt_min;
            const auto window = [&](int n) { return (int64_t) generate::window_bytes(sizing, n); };
            window_rows = generate::auto_window_rows(o.batch, o.spec, a.k, batch_windows, false, left,
                                                      (int64_t) layout.total, window);
            graphs = generate::batch_graph_budget(window_rows, left - window(window_rows) - (int64_t) layout.total,
                                                   batch_windows);
        }
        const uint64_t rings = batch_windows && k.dflash2 ? core::Dflash2Drafter::ring_set_bytes(k.dc) : 0;
        c.runtime = prompt_min + generate::tensor_runtime_bytes(
            a, window_rows, graphs, o.batch, rings, core::vmm::granularity(),
            available - (int64_t) prompt_min - (int64_t) generate::tensor_cache_bytes(stride, (uint64_t) p.experts_total));
        const uint64_t sessions_b = cuda_malloc_bytes(session_bytes) + (sessions - 1) * cuda_malloc_bytes(slot_bytes);
        const generate::TensorBudget budget{early, sessions_b, fixed - early - sessions_b, c.reserve, c.runtime,
                                            half, p.experts_total};
        c.experts = budget.halves(c.free);
        // The admission prepares the prompt handle and the kernel tables before it reads the free memory, so what it
        // keeps leaves them out. It leaves out the graphs too, down to their floor: the cache sizing gives those back.
        const uint64_t least = !graphs ? c.runtime : std::min(c.runtime,
            prompt_min + generate::tensor_runtime_bytes(a, window_rows, 0, o.batch, rings, core::vmm::granularity(), 0));
        c.tensor_keep = budget.keep() - serve::kTensorHandleBytes - (c.runtime - least);
        if (o.expert_cache > 0) c.experts = std::min<int64_t>(c.experts, o.expert_cache);
        c.experts_full = c.experts;
        p.cards.push_back(c);
        if (c.experts < p.experts_total && p.why.empty())
            p.why = "CUDA" + std::to_string(c.device) + " fits " + std::to_string(c.experts) + "/" +
                    std::to_string(p.experts_total) + " required expert halves";
    }
    if (p.why.empty() && ask.host_available && p.host.total() > ask.host_available)
        p.why = "not enough RAM for tensor host buffers";
    if (p.why.empty() && ask.host_pinnable && p.host.pinned > *ask.host_pinnable)
        p.why = "not enough lockable RAM for tensor host buffers";
}
