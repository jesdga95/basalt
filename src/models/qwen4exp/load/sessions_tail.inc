// src/models/qwen4exp/load/sessions_tail.inc - tail of sessions() extracted from sessions.cpp.

    const bool df_on = dflash2.on();
    // the DMTP drafter (the pack's dmtp section): the MTP's T1 plus a block for T2..T7; one ring set per slot
    basalt::core::DmtpDrafter dmtp;
    const bool dm_on = !o.dmtp.empty() && o.spec >= 2;
    basalt::core::DmtpConfig dm_config;
    if (dm_on) {
        const int slots = std::max(o.batch, 1);
        const int64_t cells = std::min(o.max_context, (int64_t) 262144);
        const auto format = basalt::core::dmtp_weights_of(o.dmtp_weights);
        auto prepare = [&, slots, cells, format](std::string& why) {
            const bool loaded = dmtp.load(srcs.dmtp, srcs.mtp_draft_vocab, model_file.meta(), g, slots, cells, format, why);
            srcs.dmtp.held.reset();
            return loaded;
        };
        // Only the automatic, single-card cache can reserve the draft weights before
        // they are allocated. Its sizing still needs the head's binding geometry.
        if (!g.dense() && !multi_gpu && o.peer_device < 1 && o.expert_cache < 0 && slots == 1) {
            if (!basalt::core::DmtpConfig::from_meta(model_file.meta(), g, srcs.dmtp.bytes, dm_config, err))
                return fatal_start_error(err);
            context.dmtp_config = &dm_config;
            context.dmtp_bytes = basalt::core::DmtpDrafter::plan_bytes(dm_config, g, slots, srcs.dmtp.bytes, 0, cells, format);
            context.prepare_dmtp = prepare;
        } else {
            if (!prepare(err)) return fatal_start_error(err + vram_free_note());
            context.dmtp_config = &dmtp.config();
        }
    }
    kv_elastic_guard.reset();   // every later state: whole
    const bool mtp_on = !o.mtp.empty();
    const basalt::core::QsaState* const mtp_kv = mtp_on ? &mtp.kv_state() : nullptr;   // the draft layer's K/V, if any
    // THE HEAD BEFORE THE CACHE, AND BEFORE THE ARENA.  The expert cache takes what is free minus the reserve, so
    // everything allocated after it comes out of the reserve.  Loaded first, the cache is sized around the native
    // head, and the head is not refused after the expert arena has registered tens of GiB of host pages, like the
    // drafter above.
    const basalt::core::WeightRef* wo = wt.find("output.weight");
    if (wo == nullptr) { basalt::log::error("basalt generate", "output.weight is missing"); return 1; }
    const int64_t n_vocab = wo->ne1;
    // --grammar on: the token texts the grammar walks, read from the pack's tokenizer files
    std::optional<basalt::program::grammar::PackVocab> grammar_vocab;
    if (o.serve && o.grammar) {
        std::vector<uint8_t> vj, tj;
        std::string gerr;
        basalt::program::grammar::PackVocab pv;
        if (!basalt::core::read_range(model_file.range("tokenizer/vocab.json"), vj, gerr) ||
            !basalt::core::read_range(model_file.range("tokenizer/token_type.json"), tj, gerr))
            return fatal_start_error("--grammar on: the pack has no tokenizer files: " + gerr);
        std::vector<int32_t> ends;
        for (int64_t e : o.eos_ids) ends.push_back((int32_t) e);
        if (!basalt::program::grammar::vocab_from_pack(std::string_view((const char*) vj.data(), vj.size()),
                                                       std::string_view((const char*) tj.data(), tj.size()),
                                                       (size_t) n_vocab, ends, pv, gerr))
            return fatal_start_error("--grammar on: " + gerr);
        grammar_vocab = std::move(pv);
    }
    basalt::core::NativeHead native_head;
    basalt::core::NativeHead mtp_head;   // a layer split: the drafter's copy of the head on CUDA0
    if (multi_gpu && (mtp_on || df_on)) {
        if (!mtp_head.load(o.native_shards, *context.model_file, g.n_embd, n_vocab, *context.reads, err)) {
            basalt::log::error("basalt generate", "%s%s", err.c_str(), vram_free_note().c_str());
            return 1;
        }
        context.after->push_back([&mtp_head](std::string& e) {
            const basalt::core::OnDevice on(0);
            return mtp_head.finish(e);
        });
    }
    if (!multi_gpu) {   // a layer split's head is on its last stage
        const auto head_t0 = std::chrono::steady_clock::now();
        if (!native_head.load(o.native_shards, *context.model_file, g.n_embd, n_vocab, *context.reads, err)) {
            basalt::log::error("basalt generate", "%s%s", err.c_str(), vram_free_note().c_str());
            return 1;
        }
        context.after->push_back([&native_head](std::string& e) {
            const basalt::core::OnDevice on(0);
            return native_head.finish(e);
        });
        basalt::log::info("basalt generate", "native head: %s, %llu bytes, in %.1f s",
                     native_head.i8p() != nullptr ? "int8 rows (bit planes)" : basalt::ggml_type_name((uint32_t) native_head.type()),
                     (unsigned long long) native_head.weight_bytes(),
                     std::chrono::duration<double>(std::chrono::steady_clock::now() - head_t0).count());
        if (tp_on) {
            auto& tp = *context.tp;
            const basalt::core::Json* rec = model_file.meta().get("head_i8");
            const basalt::core::FileRange hr = model_file.range("head_i8");
            if (native_head.i8p() == nullptr || rec == nullptr || hr.empty() || rec->get("scales_offset") == nullptr) {
                basalt::log::error("basalt generate", "TP=2 requires an int8 LM head (head_i8)");
                return 1;
            }
            // the vocab split in two halves on a 128-row boundary: rank 0 keeps the full head_i8 (for DFlash 2) and
            // computes [0, r0), rank 1 loads [r0, n_vocab)
            tp.head_r0 = (int) (((n_vocab / 2) / 128) * 128);
            tp.head_r1 = (int) n_vocab - tp.head_r0;
            const uint64_t slice_bytes = basalt::kernels::w8a8_plane_bytes(tp.head_r1, (int) g.n_embd);
            const int max_t = std::max(basalt::kernels::verify_window_rows(o.batch, o.spec), 64);
            const basalt::core::OnDevice on1(tp.dev);
            if (cudaMalloc(&tp.head_w, slice_bytes) != cudaSuccess ||
                cudaMalloc((void**) &tp.head_logits, (size_t) max_t * (size_t) tp.head_r1 * sizeof(float)) != cudaSuccess ||
                (tp.link == basalt::kernels::TpLink::Host &&
                 cudaHostAlloc((void**) &tp.head_xfer, (size_t) max_t * (size_t) tp.head_r1 * sizeof(float),
                               cudaHostAllocMapped | cudaHostAllocPortable) != cudaSuccess)) {
                basalt::log::error("basalt generate", "TP=2 rank 1: no room for head_i8 slice (%.1f MiB)",
                                   (double) slice_bytes / 1048576.0);
                return 1;
            }
            const int file = context.reads->file(hr);
            const uint64_t codes_bytes = (uint64_t) tp.head_r1 * (uint64_t) g.n_embd;
            basalt::core::LoadItem c;
            c.file = file;
            c.off = hr.offset + (uint64_t) tp.head_r0 * (uint64_t) g.n_embd;
            c.bytes = codes_bytes;
            c.dev = tp.head_w;
            c.device = tp.dev;
            context.reads->add(c);
            basalt::core::LoadItem sc = c;
            sc.off = hr.offset + rec->get("scales_offset")->u64() + (uint64_t) tp.head_r0 * 4;
            sc.bytes = (uint64_t) tp.head_r1 * 4;
            sc.dev = static_cast<uint8_t*>(tp.head_w) + ((codes_bytes + 15) & ~15ull);
            context.reads->add(sc);
            context.after->push_back([&tp, n_embd = (int) g.n_embd](std::string& e) {
                const basalt::core::OnDevice on(tp.dev);
                basalt::kernels::i8p_pack(tp.head_w, n_embd, tp.head_r1, nullptr);
                if (cudaDeviceSynchronize() != cudaSuccess) {
                    e = "TP=2 rank 1: the int8 head's bit planes failed";
                    return false;
                }
                return true;
            });
            basalt::log::info("basalt generate", "TP=2 LM head split: rank 0 [0, %d), rank 1 [%d, %lld) (%.1f MiB on CUDA%d)",
                              tp.head_r0, tp.head_r0, (long long) n_vocab, (double) slice_bytes / 1048576.0, tp.dev);
        }
    }
    std::vector<float> logits((size_t) n_vocab);
    float* d_logits = nullptr;
    if (cudaMalloc(&d_logits, (size_t) n_vocab * 4) != cudaSuccess) {
        (void) cudaGetLastError();
        basalt::log::error("basalt generate", "the logits buffer failed%s", vram_free_note().c_str());
        return 1;
    }


    context.stages = &stages;
    context.last_st = &last_st;
    context.stage_of = stage_of;
    context.profile_all = &profile_all;
    context.kv_floor = &kv_floor;
    context.bslot_ss = &bslot_ss;
    context.slot_cap = &slot_cap;
    context.slot_kv_cuda0 = &slot_kv_cuda0;
    context.slot0_is_solo = &slot0_is_solo;
    context.mtp = &mtp;
    context.mtp_on = &mtp_on;
    context.mtp_kv = &mtp_kv;
    context.n_vocab = &n_vocab;
    context.grammar_vocab = &grammar_vocab;
    context.native_head = &native_head;
    context.mtp_head = &mtp_head;
    context.dflash2 = &dflash2;
    context.df_on = &df_on;
    context.dmtp = &dmtp;
    context.dm_on = &dm_on;
    context.d_logits = &d_logits;
    return sources(context);
