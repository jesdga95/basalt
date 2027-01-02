void check_stq_sizing(const basalt::model::GpuCards& c) {
    // STQ dense split & scratch sizing checks (CPU only).
    {
        Pack ps;
        ps.has_stq = true;
        ps.geo.n_layers = 4;
        ps.geo.n_embd = 6656;
        ps.geo.n_ff = 19968;
        ps.geo.n_head = 32;
        ps.geo.n_kv = 2;
        ps.geo.hd = 128;
        ps.geo.window = 2048;
        ps.geo.n_vocab = 202048;
        ps.geo.swa = {true, true, true, false};
        for (int l = 0; l < 4; ++l) {
            auto add = [&](const char* proj, int64_t rows, int64_t K, int n) {
                TensorRef t;
                t.name = "blk." + std::to_string(l) + "." + proj + ".weight";
                t.section = "stq";
                t.type = 192 + (n - 24) / 2;
                t.rate_n = n;
                t.bytes = stq_pair_blob_bytes(rows, K, n);
                ps.tensors[t.name] = t;
            };
            add("attn_qgkv", 8704, 6656, 56);
            add("attn_output", 6656, 4096, 56);
            add("ffn_gate", 19968, 6656, 48);
            add("ffn_up", 19968, 6656, 48);
            add("ffn_down", 6656, 19968, 48);
        }
        const uint64_t unpacked_layer = basalt::core::cuda_malloc_bytes(stq_pair_blob_bytes(8704, 6656, 56)) +
                                        basalt::core::cuda_malloc_bytes(stq_pair_blob_bytes(6656, 4096, 56)) +
                                        2 * basalt::core::cuda_malloc_bytes(stq_pair_blob_bytes(19968, 6656, 48)) +
                                        basalt::core::cuda_malloc_bytes(stq_pair_blob_bytes(6656, 19968, 48));
        LayerSlab stq_slab;
        check(make_layer_slab(ps, 3, stq_slab), "STQ global layer packs into one device slab");
        const uint64_t expected_layer = basalt::core::cuda_malloc_bytes(stq_slab.slab_bytes);
        check(expected_layer < unpacked_layer, "STQ layer slab saves 2 MiB cudaMalloc rounding over 5 separate blobs");
        const basalt::model::SplitSpec ss = split_spec_of(ps, 8192, KvType::I8, c, 0, 0, kSplitMargin);
        const uint64_t gcell = ((uint64_t) kv_cell_bytes(KvType::I8, 2, 128) + 15) & ~(uint64_t) 15;
        check(ss.layer[3] == expected_layer + 2 * gcell * 8192, "STQ global layer bytes match packed STQ slab + KV");
        const uint64_t pp_nv = PromptPath::bytes(ps.geo, false, false), pp_stq = PromptPath::bytes(ps.geo, false, true);
        check(pp_stq > pp_nv && (pp_stq - pp_nv) < (uint64_t) kChunk * 20 * 1024,
              "PromptPath::bytes aliases STQ activation scratch (< 20 KiB a row beside NVFP4)");
        check(PromptPath::bytes(ps.geo, false, true, 106496) == pp_stq,
              "the existing projection buffers cover 106496 INT8 cells");
        check(PromptPath::bytes(ps.geo, false, true, 262144) == pp_stq + 2 * ((128ull << 20) - (uint64_t) kChunk * 6656 * 4),
              "host staging reserves the excess of both FP16 planes at 256K");
        // plan_split_memory queries window-GEMM residency, so run this check only when a CUDA device is present.
        int ndev = 0;
        if (cudaGetDeviceCount(&ndev) == cudaSuccess && ndev > 0) {
            for (const auto kv : {KvType::I8, KvType::N4, KvType::F8}) {
                const auto workspace = [&](int64_t context) { return attach_bytes(ps, context, kv, 4, false); };
                const auto base = workspace(106496);
                check(workspace(262144) == base && workspace(1048576) == base,
                      "single-card device KV stages inside the projection buffers at every context");
            }
            check(attach_bytes(ps, 262144, KvType::I8, 1, false, kRows, true, 0) ==
                      attach_bytes(ps, 262144, KvType::I8, 1, false) + 2 * ((136ull << 20) - (uint64_t) kChunk * 6656 * 4),
                  "host INT8 still fits both decode slots in the prompt planes");
            const auto staging = [&](int sessions, int buffers) {
                return attach_bytes(ps, 196608, KvType::N4, sessions, false, kRows, true, buffers) -
                       attach_bytes(ps, 196608, KvType::N4, sessions, false, kRows, true, 0);
            };
            // Each N4 plane takes 27 MiB per window, rounded once per allocation to 2 MiB pages.
            check(staging(2, 2) == 4 * (54ull << 20), "each ping-pong buffer holds both 192K windows");
            check(staging(1, 2) == 4 * (28ull << 20), "a single session needs one window per buffer");
            check(staging(2, 1) == 2 * (28ull << 20), "the low-memory path keeps its one-window footprint");
            basalt::model::MemoryAsk ask;
            ask.req.gpus = c;
            ask.req.draft = false;
            ask.req.sessions = 1;
            ask.cards.resize(2);
            for (auto& card : ask.cards) card.free = card.total = 16ull << 30;
            ps.geo.context_length = 262144;
            for (const auto kv : {KvType::I8, KvType::N4, KvType::F8}) {
                basalt::model::MemoryPlan plan;
                plan_split_memory(ask, ps, 262144, kv, plan);
                const uint64_t expected = attach_bytes(ps, 0, kv, 1, false, kRows, false, 0, false, true);
                check(plan.cards.size() == 2 && plan.cards[0].workspace == expected,
                      "split workspace also stays bounded at 256K");
            }

            // Hold the layer cut fixed. Losing even one byte of the wider fit on either side
            // must keep the same layers and restore the original scratch and pooled logits.
            Pack nv;
            Geometry& g = nv.geo;
            g.n_layers = 52, g.n_embd = 6656, g.n_vocab = 202048, g.n_ff = 19968;
            g.n_head = 32, g.n_kv = 2, g.hd = 128, g.window = 2048;
            g.draft.layers = 5, g.draft.block = 16, g.draft.n_head = 32, g.draft.n_kv = 2, g.draft.hd = 128;
            g.draft.n_ff = 19968, g.draft.window = 2048, g.draft.conv_group = 64, g.draft.rank = 64, g.draft.top_k = 16;
            g.swa.assign(52, true);
            for (int l = 3; l < 52; l += 4) g.swa[(size_t) l] = false;
            ask.req.gpus.cards[0].device = 0, ask.req.gpus.cards[1].device = 1;
            ask.req.gpus.diag_cut = 24;
            ask.req.draft = true, ask.req.spec = 16;
            const auto plan = [&] {
                basalt::model::MemoryPlan p;
                plan_split_memory(ask, nv, 8192, KvType::I8, p);
                return p;
            };
            const auto wide = plan();
            const uint64_t full = attach_bytes(nv, 0, KvType::I8, 1, true, 64, false, 0, false, true);
            const uint64_t text = full - basalt::core::cuda_malloc_bytes(64 * g.vocab_rows() * sizeof(float));
            check(wide.cards.size() == 2 && wide.cards[0].workspace == text &&
                      wide.cards[1].workspace == later_card_bytes(g, 1, true, false, false, 64),
                  "a roomy cut counts the wide scratch on both cards");
            ask.req.vision = true;
            const auto vision = plan();
            check(vision.cards.size() == 2 && vision.cards[0].workspace == full,
                  "the image encoder can borrow the prompt plane, so the head stays separate");
            ask.req.vision = false;
            const auto scratch = [](const Geometry& geo, int sessions, int rows, bool split) {
                return shared_bytes(geo, 0, KvType::I8, sessions, true, false, false, rows, false, -1, split, true);
            };
            Geometry big = g;
            big.n_vocab = kChunk * g.n_embd / 64 + 1;
            check(scratch(big, 1, 64, true) == scratch(big, 1, 64, false) &&
                      scratch(g, 2, 64, true) == scratch(g, 2, 64, false) &&
                      scratch(g, 1, 16, true) == scratch(g, 1, 16, false),
                  "an oversized, batched or ordinary head keeps its own scratch");
            // Choose the share that places exactly 24 layers with ordinary scratch. Widening
            // the verification must leave the same layers (and hence the same later card KV).
            ask.req.spec = 8;
            const auto base = plan();
            ask.req.spec = 16;
            check(base.cards.size() == 2, "the ordinary split fits at the reference cut");
            if (base.cards.size() == 2 && wide.cards.size() == 2) {
                const double share = (double) base.cards[0].used() / (double) (base.cards[0].used() + base.cards[1].used());
                ask.req.gpus.diag_cut = 0;
                ask.req.gpus.given = {share, 1.0 - share};
                const auto by_share = plan();
                check(by_share.cards.size() == 2 && by_share.cards[0].workspace == wide.cards[0].workspace &&
                          by_share.cards[1].kv == wide.cards[1].kv,
                      "wider scratch keeps the original share's cut when both cards have room");
                ask.req.gpus.given.clear();
                ask.req.gpus.diag_cut = 24;
            }
            for (size_t i = 0; i < wide.cards.size(); ++i) {
                const auto& w = wide.cards[i];
                ask.cards[i].free = w.used() + w.reserve - 1;
                const auto narrow = plan();
                check(narrow.cards.size() == 2 && narrow.cards[0].workspace == attach_bytes(nv, 0, KvType::I8, 1, true, kRows, false, 0, false, true) &&
                          narrow.cards[1].workspace == later_card_bytes(g, 1, true) &&
                          wide.cards[0].kv - narrow.cards[0].kv == (uint64_t) 48 * g.n_vocab * 4,
                      "one tight card retains the original cut with 16-row scratch and logits");
                if (!i) {
                    auto cards = ask.req.gpus;
                    cards.diag_cut = 0, cards.main_first = true;
                    cards.cards[0].free = ask.cards[0].free, cards.cards[1].free = ask.cards[1].free;
                    check(split_verify_rows(nv, ask.req, 8192, KvType::I8, cards) == kRows,
                          "a wider main-first split must not take a layer away from the main card");
                }
                ask.cards[i].free = ask.cards[i].total;
            }
        } else {
            cudaGetLastError();
        }
        check(stq_decode_scratch_bytes(64, 19968, 19968) > stq_decode_scratch_bytes(16, 19968, 19968),
              "stq_decode_scratch_bytes scales with batch window rows");
    }

    check_split_pipeline(check);
}

void check_mx8_sizing(const basalt::model::GpuCards& c) {
    // An MXFP8 pack without a drafter needs no window GEMM occupancy query for its workspace.
    {
        Pack p8;
        p8.geo.n_layers = 4;
        p8.geo.n_embd = 6656;
        p8.geo.n_ff = 19968;
        p8.geo.n_head = 32;
        p8.geo.n_kv = 2;
        p8.geo.hd = 128;
        p8.geo.window = 2048;
        p8.geo.n_vocab = 202048;
        p8.geo.swa = {true, true, true, false};
        const auto add = [&](const std::string& name, int64_t rows, int64_t K) {
            TensorRef t;
            t.name = name + ".weight";
            t.type = kTypeMxfp8;
            t.shape = {(uint64_t) K, (uint64_t) rows};
            t.bytes = mx8_bytes(rows, K);
            p8.tensors[t.name] = t;
        };
        add("token_embd", p8.geo.vocab_rows(), p8.geo.n_embd);
        add("output", p8.geo.vocab_rows(), p8.geo.n_embd);
        for (int l = 0; l < p8.geo.n_layers; ++l) {
            const std::string b = "blk." + std::to_string(l) + ".";
            add(b + "attn_qgkv", 8704, 6656);
            add(b + "attn_output", 6656, 4096);
            add(b + "ffn_gate_up", 2 * 19968, 6656);
            add(b + "ffn_down", 6656, 19968);
        }
        std::string err;
        check(text_table(p8, err) && p8.mx8, "the MXFP8 embedding selects the 8-bit text layout");
        LayerSlab slab;
        check(make_layer_slab(p8, 3, slab), "an MXFP8 layer packs four projections");
        const auto aligned = [](uint64_t n) { return (n + 4095) & ~4095ull; };
        const uint64_t o = aligned(mx8_bytes(8704, 6656));
        const uint64_t gate = o + aligned(mx8_bytes(6656, 4096));
        const uint64_t down = gate + aligned(mx8_bytes(2 * 19968, 6656));
        const uint64_t bytes = down + aligned(mx8_bytes(6656, 19968));
        check(slab.off_qgkv == 0 && slab.off_o == o && slab.off_gate == gate && slab.off_up == down &&
                  slab.off_down == down && slab.slab_bytes == bytes, "stacked gate and up occupy one aligned slice");
        const uint64_t expected_layer = basalt::core::cuda_malloc_bytes(bytes);
        check(packed_layer_weight_bytes(p8)[3] == expected_layer, "the plan rounds the entire MXFP8 layer once");
        const basalt::model::SplitSpec s8 = split_spec_of(p8, 8192, KvType::I8, c, 0, 0, kSplitMargin);
        const uint64_t gcell = ((uint64_t) kv_cell_bytes(KvType::I8, 2, 128) + 15) & ~(uint64_t) 15;
        check(s8.layer[3] == expected_layer + 2 * gcell * 8192, "an 8-bit global layer: its four MXFP8 matrices and its cells");
        const auto mx_prompt = [](const Geometry& g, bool split) {
            return PromptPath::bytes(g, false, false, 0, true, 0, split);
        };
        check(mx_prompt(p8.geo, true) - mx_prompt(p8.geo, false) == (uint64_t) kChunk * 19968 * sizeof(uint16_t),
              "the MXFP8 SwiGLU rows borrow attention storage on one card");
        // The three attention buffers hold 4096 + 8704 + 4096 floats per row, or twice as many FP16 values.
        Geometry edge = p8.geo;
        edge.n_ff = 33792;
        check(mx_prompt(edge, true) - mx_prompt(edge, false) == (uint64_t) edge.chunk * edge.n_ff * sizeof(uint16_t),
              "MXFP8 SwiGLU reuses the attention pool on an exact fit");
        edge.n_ff += 256;
        check(mx_prompt(edge, true) == mx_prompt(edge, false),
              "MXFP8 SwiGLU keeps separate storage one width step past the pool");
        Geometry g_wide_ff = p8.geo;
        g_wide_ff.n_ff *= 2;
        check(mx_prompt(g_wide_ff, true) == mx_prompt(g_wide_ff, false),
              "SwiGLU rows too large for the attention storage keep a separate buffer");
        check(split_pipe_bytes(p8.geo, 4, false, true) == split_pipe_bytes(g_wide_ff, 4, false, true),
              "MXFP8 head_mx_q sizes for E rather than n_ff");

        // With a fixed cut each card needs exactly its reported use plus reserve.
        basalt::model::MemoryAsk pair;
        pair.req.gpus = c;
        pair.req.gpus.diag_cut = 2;
        pair.req.gpus.cards[1].device = 1;
        pair.req.draft = false;
        pair.req.sessions = 1;
        pair.cards.resize(2);
        for (auto& card : pair.cards) card.free = card.total = 16 * kGiB;
        const auto pair_plan = [&] {
            basalt::model::MemoryPlan p;
            plan_split_memory(pair, p8, 8192, KvType::I8, p);
            return p;
        };
        const auto roomy_pair = pair_plan();
        check(roomy_pair.cards.size() == 2, "MXFP8 split fits on both cards");
        for (size_t i = 0; i < roomy_pair.cards.size(); ++i) {
            const auto& card = roomy_pair.cards[i];
            pair.cards[i].free = card.used() + card.reserve;
            check(card.runtime == 256 * kMiB + kSessionGraphs && pair_plan().why.empty(), "split runtime fits inside the reported total");
            --pair.cards[i].free;
            check(!pair_plan().why.empty(), "one byte below a split card's reported total is refused");
            pair.cards[i].free = pair.cards[i].total;
        }

        constexpr int64_t ctx = 8192;
        constexpr KvType kv = KvType::I8;
        basalt::model::MemoryAsk ask;
        ask.context = ctx;
        ask.kv = "int8";
        ask.cards.resize(1);
        ask.cards[0].total = 64 * kGiB;
        ask.reads->get<PackRead>([&](PackRead& r) { r.pack = p8; r.ok = true; });
        const uint64_t te_bytes = mx8_bytes(p8.geo.vocab_rows(), p8.geo.n_embd);
        const uint64_t embd_vram = basalt::core::cuda_malloc_bytes(te_bytes);
        const uint64_t all_weights = packed_card_weight_bytes(p8, ask.req, ctx);
        const uint64_t rope = basalt::core::cuda_malloc_bytes(rope_lo_floats(p8.geo.hd) * 4) +
                              basalt::core::cuda_malloc_bytes(rope_hi_floats(p8.geo.hd, ctx) * 4);
        check(all_weights == 4 * expected_layer + 2 * embd_vram + rope, "MXFP8 counts no separate tensor scales");
        const auto place = [&](uint64_t free, uint64_t pins) {
            return plan_single_card_placement(p8, ask.req, ctx, kv, free, true, pins);
        };
        const auto roomy = place(ask.cards[0].total, te_bytes);
        const uint64_t one_conv = roomy.workspace + roomy.reserve + roomy.conv;
        const uint64_t full = all_weights + one_conv;
        const auto fit = place(full, te_bytes);
        check(!fit.map_embd_host && !fit.host_embedding && fit.gpu_weights == all_weights,
              "MXFP8 keeps the embedding on the card at exact fit");
        const auto tight = place(full - 1, te_bytes);
        check(tight.map_embd_host && tight.host_embedding == te_bytes && tight.gpu_weights == all_weights - embd_vram,
              "MXFP8 maps the stored bytes and frees the rounded allocation one byte below fit");
        const auto limited = place(full - 1, te_bytes - 1);
        check(!limited.map_embd_host && !limited.host_embedding && limited.gpu_weights == all_weights,
              "MXFP8 keeps the embedding on the card one byte below the pin budget needed");

        const auto spill = [&](uint64_t free) { return embedding_spill_fits(te_bytes, one_conv, free, /*has_scale=*/false); };
        check(!spill(one_conv - 1) && spill(one_conv), "a deferred MXFP8 spill needs no device scale");
        check(spill(one_conv + embd_vram - 1) && !spill(one_conv + embd_vram), "deferred MXFP8 placement honors exact device fit");
        auto late = fit;
        const auto& table = p8.tensors.at("token_embd.weight");
        late.try_map_embedding(table, te_bytes - 1);
        check(!late.map_embd_host && late.gpu_weights == all_weights, "the late MXFP8 check respects the pin budget");
        late.try_map_embedding(table, te_bytes);
        check(late.map_embd_host && late.host_embedding == tight.host_embedding && late.gpu_weights == tight.gpu_weights,
              "the late MXFP8 check moves the same bytes as initial placement");

        // With device KV the embedding is the only pinned memory in the dry run.
        const auto agrees = [&](uint64_t free, const SingleCardPlacement& expected) {
            ask.cards[0].free = free;
            ask.host_pinnable = te_bytes;
            basalt::model::MemoryPlan plan;
            plan_memory(ask, plan);
            return plan.reason.empty() && plan.why.empty() && plan.cards.size() == 1 &&
                   plan.cards[0].weights == expected.gpu_weights && plan.host.pinned == expected.host_embedding &&
                   plan.cards[0].kv_per_token == 2 * gcell;
        };
        // plan_memory places against the post-placement free, so the pre-start free is kRuntimeBytes higher.
        check(agrees(full + kRuntimeBytes, fit) && agrees(full - 1 + kRuntimeBytes, tight),
              "--gpu-plan agrees with both MXFP8 embedding placements");

        ask.req.kv_host_vmm = ask.req.kv_host_vmm_auto = true;
        check(agrees(ask.cards[0].total, fit), "auto keeps the embedding on a roomy card");
        const uint64_t free = full;   // the window graphs still need room
        const auto automatic = plan_auto_placement(p8, ask.req, ctx, kv, free, true, te_bytes, 0);
        const uint64_t gran = basalt::core::vmm::supported() ? basalt::core::vmm::granularity() : 0;
        const auto dev = kv_floor_shape(p8, kv, ctx, 1, false, kRows, gran);
        const auto fits = [&](uint64_t weights) {
            return device_kv_fits(dev, 0, automatic.workspace, automatic.reserve, automatic.conv, free - weights);
        };
        check(automatic.map_embd_host && automatic.host_embedding == te_bytes && !fits(all_weights) && fits(automatic.gpu_weights),
              "auto moves the MXFP8 embedding before spilling global KV");
        check(agrees(full - 1 + kRuntimeBytes, tight),
              "--gpu-plan keeps all global KV on the card after mapping the MXFP8 embedding");
        // The host layout reserves pins for its global KV before considering the embedding.
        ask.req.kv_host_vmm_auto = false;
        check(host_kv_bytes(p8.geo, 1, kv, 2, 3, 2 * kMiB) == 24 * kMiB,
              "two slots with three host layers round twelve separate arrays even without a GPU");
        const uint64_t host_gran = basalt::core::vmm::host_granularity();
        const bool host = host_gran > 0;
        const auto host_array = [&](int64_t cells) {
            const uint64_t bytes = cell_bytes(p8.geo, kv, false) * cells;
            return host ? (bytes + host_gran - 1) / host_gran * host_gran : 0;
        };
        const uint64_t runtime = host ? kRuntimeKvHostBytes : kRuntimeBytes;
        const uint64_t pins = te_bytes + 2 * host_array(ctx);
        const auto layout = place(ask.cards[0].total, pins);
        const uint64_t limit = all_weights + layout.workspace + layout.reserve + layout.conv + runtime;
        const auto host_agrees = [&](uint64_t free, uint64_t budget, bool mapped) {
            ask.cards[0].free = free;
            ask.host_pinnable = budget;
            basalt::model::MemoryPlan plan;
            plan_memory(ask, plan);
            return plan.why.empty() && plan.cards.size() == 1 && plan.cards[0].runtime == runtime &&
                   plan.cards[0].weights == all_weights - (mapped ? embd_vram : 0) &&
                   plan.host.pinned == pins - (mapped ? 0 : te_bytes);
        };
        check(!layout.map_embd_host && host_agrees(ask.cards[0].total, pins, false),
              "spare pins alone leave the embedding on the card");
        check(host_agrees(limit, pins, false) && host_agrees(limit - 1, pins, true),
              "one conversation keeps the embedding at exact fit and spills one byte below");
        if (host) for (int slots : {2, 4}) {
            auto multi = ask;
            multi.req.sessions = slots;
            multi.req.kv_floor = -1;
            multi.context = ctx - 1;
            const uint64_t kv_pins = 2 * slots * host_array(multi.context);
            const auto dry = [&](uint64_t free, uint64_t budget) {
                multi.cards[0].free = free + runtime;
                multi.host_pinnable = budget;
                basalt::model::MemoryPlan plan;
                plan_memory(multi, plan);
                return plan;
            };
            // Find the full pool boundary independently, with no pins left for the embedding.
            const uint64_t fit_pool = least_room([&](uint64_t f) { return dry(f, kv_pins).why.empty(); });
            const auto agrees_pool = [&](uint64_t free, uint64_t budget, bool spill, bool fits) {
                auto loaded = plan_single_card_placement(p8, multi.req, multi.context, kv, free, true, budget);
                if (!loaded.map_embd_host)
                    place_host_embedding(loaded, p8, multi.req, multi.context, kv, free - all_weights + embd_vram, loaded.reserve, budget, 0);
                const auto plan = dry(free, budget);
                return loaded.map_embd_host == spill && plan.why.empty() == fits && plan.cards.size() == 1 &&
                       plan.cards[0].weights == loaded.gpu_weights && plan.host.pinned == kv_pins + (spill ? te_bytes : 0);
            };
            const auto measured = [&](uint64_t free) {
                auto pl = plan_single_card_placement(p8, multi.req, multi.context, kv, free, true, kv_pins + te_bytes);
                place_host_embedding(pl, p8, multi.req, multi.context, kv, free - all_weights + embd_vram,
                                     pl.reserve, kv_pins + te_bytes, kAutoUncounted);
                return pl.map_embd_host;
            };
            const uint64_t measured_fit = least_room([&](uint64_t extra) { return !measured(fit_pool - 1 + extra); }) + fit_pool - 1;
            check(measured_fit > fit_pool && measured_fit <= fit_pool + kAutoUncounted &&
                      !measured(measured_fit) && measured(measured_fit - 1),
                  "loader counts pending multi-slot resources at the pool boundary");
            check(agrees_pool(fit_pool, kv_pins + te_bytes, false, true), "full pool boundary keeps the embedding on device");
            check(agrees_pool(fit_pool - 1, kv_pins + te_bytes, true, true), "one byte below the full pool boundary spills");
            check(agrees_pool(fit_pool - embd_vram - 1, kv_pins + te_bytes, false, false),
                  "a pool still short after moving the table is refused");
            check(agrees_pool(fit_pool - 1, kv_pins + te_bytes - 1, false, false),
                  "unaligned slots reserve each rounded K and V array before spilling");
        }
        ask.req.kv_host_vmm_auto = true;

        if (host) {
            // One byte short of the larger prompt chunk beside the embedding: the embedding leaves for it, and where the pin budget
            // keeps the embedding on the card, the smaller chunk still holds every global layer there.
            ask.cards[0].free = all_weights - 1 + kRuntimeBytes + least_room([&](uint64_t f) {
                return device_kv_fits(dev, 0, automatic.workspace, automatic.reserve, automatic.conv, f);
            });
            Pack small = p8;
            small.geo.chunk = kSmallChunk;
            const auto dry = [&](uint64_t pins, uint64_t pinned, const Pack& p) {
                ask.host_pinnable = pins;
                basalt::model::MemoryPlan plan;
                plan_memory(ask, plan);
                return plan.why.empty() && plan.host.pinned == pinned && plan.cards[0].kv_per_token == 2 * gcell &&
                       plan.cards[0].workspace == shared_bytes(p.geo, ctx, kv, 1, false, false, true, kRows, false, 0);
            };
            check(dry(te_bytes - 1, 0, small), "an embedding that cannot leave the card costs the larger prompt chunk, not a global layer");
            check(dry(te_bytes, te_bytes, p8), "the embedding leaves the card before the larger prompt chunk does");
        }

        // Uncounted runtime slack in shared_bytes: 96 MiB for a lone single-card session, 256 MiB for multi-slot or split.
        const auto slack = [&](int sessions, bool split) {
            return shared_bytes(p8.geo, ctx, kv, sessions, false, false, true, kRows, false, -1, false, split) -
                   attach_bytes(p8, ctx, kv, sessions, false, kRows, false, -1, false, split);
        };
        check(slack(1, false) == 96 * kMiB, "a lone single-card session reserves 96 MiB of uncounted runtime slack");
        check(slack(2, false) == 256 * kMiB && slack(4, false) == 256 * kMiB,
              "multi-slot sessions keep 256 MiB of uncounted runtime slack");
        check(slack(1, true) == 256 * kMiB && slack(2, true) == 256 * kMiB,
              "multi-card splits keep 256 MiB of uncounted runtime slack");

        // DFlash selector tables stay on device when VRAM fits (or when token_embd alone suffices), and move to mapped
        // pinned host RAM when VRAM is still tight after attempting token_embd (not required to fit) and remaining
        // host_pinnable covers both selectors.
        Pack ps = p8;
        ps.geo.draft.layers = 1;
        ps.geo.draft.rank = 256;
        ps.has_stq = ps.has_stq_drafter = true;
        const uint64_t sel_bytes = 202048 * 256 * 2;
        ps.tensors["dflash.selector.pred"] = TensorRef{"dflash.selector.pred", kTypeBF16, {256, 202048}, 0, sel_bytes};
        ps.tensors["dflash.selector.succ"] = TensorRef{"dflash.selector.succ", kTypeBF16, {256, 202048}, 0, sel_bytes};
        const std::string hidden = "dflash.selector.hidden.weight";
        ps.tensors[hidden] = TensorRef{hidden, 192 + (48 - 24) / 2, {6656, 256}, 0, stq_pair_blob_bytes(256, 6656, 48), "stq", 48};
        DraftSlab draft_slab;
        check(make_draft_slab(ps, draft_slab) && draft_slab.offsets.size() == 1 && draft_slab.offsets.contains(hidden),
              "the STQ hidden projection stays in the device slab, separate from both BF16 selector tables");
        const uint64_t sel_vram = 2 * basalt::core::cuda_malloc_bytes(sel_bytes);
        auto draft_req = ask.req;
        draft_req.draft = true;
        const uint64_t w_ps = packed_card_weight_bytes(ps, draft_req, ctx);
        check(w_ps == all_weights + basalt::core::cuda_malloc_bytes(draft_slab.slab_bytes) + sel_vram,
              "drafter placement starts with the STQ slab and both selector tables in VRAM");
        const uint64_t need_ps = one_conv;
        const auto sel_fit = decide_single_card_placement(ps, w_ps, 0, 0, need_ps, w_ps + need_ps, true, te_bytes + 2 * sel_bytes, true);
        check(!sel_fit.map_embd_host && !sel_fit.map_draft_selectors_host && sel_fit.host_draft_selectors == 0 &&
                  sel_fit.gpu_weights == w_ps,
              "DFlash selectors stay on the card when VRAM fits");
        const auto sel_embd_only = decide_single_card_placement(ps, w_ps, 0, 0, need_ps, w_ps + need_ps - 1, true, te_bytes + 2 * sel_bytes, true);
        check(sel_embd_only.map_embd_host && !sel_embd_only.map_draft_selectors_host && sel_embd_only.gpu_weights == w_ps - embd_vram,
              "DFlash selectors stay on the card when offloading token_embd already fits");
        const auto sel_tight = decide_single_card_placement(ps, w_ps, 0, 0, need_ps, w_ps - embd_vram + need_ps - 1, true, te_bytes + 2 * sel_bytes, true);
        check(sel_tight.map_embd_host && sel_tight.map_draft_selectors_host &&
                  sel_tight.host_draft_selectors == 2 * sel_bytes &&
                  sel_tight.gpu_weights == w_ps - embd_vram - sel_vram,
              "DFlash selectors move to mapped pinned host RAM when still tight after token_embd");
        const auto sel_pin_short = decide_single_card_placement(ps, w_ps, 0, 0, need_ps, w_ps - embd_vram + need_ps - 1, true, te_bytes + 2 * sel_bytes - 1, true);
        check(sel_pin_short.map_embd_host && !sel_pin_short.map_draft_selectors_host &&
                  sel_pin_short.host_draft_selectors == 0 &&
                  sel_pin_short.gpu_weights == w_ps - embd_vram,
              "DFlash selectors stay on the card when remaining pin budget is 1 byte short");
        const auto sel_only_fit = decide_single_card_placement(ps, w_ps, 0, 0, need_ps, w_ps + need_ps - 1, true, 2 * sel_bytes, true);
        check(!sel_only_fit.map_embd_host && sel_only_fit.map_draft_selectors_host &&
                  sel_only_fit.host_embedding == 0 && sel_only_fit.host_draft_selectors == 2 * sel_bytes &&
                  sel_only_fit.gpu_weights == w_ps - sel_vram,
              "DFlash selectors move to mapped pinned host RAM when pin budget fits selectors but not token_embd");
        // Reuse the same one-byte deficit for each policy. Full workspace planning queries CUDA occupancy.
        const auto selector_placement = [&](bool host, bool automatic) {
            draft_req.kv_host_vmm = host;
            draft_req.kv_host_vmm_auto = automatic;
            return decide_single_card_placement(ps, w_ps, 0, 0, need_ps, w_ps - embd_vram + need_ps - 1,
                                                true, te_bytes + 2 * sel_bytes, allow_selector_offload(draft_req));
        };
        check(selector_placement(false, false).map_draft_selectors_host, "fixed KV can recover a start that is one byte short");
        const auto auto_draft = selector_placement(true, true);
        check(auto_draft.map_embd_host && !auto_draft.map_draft_selectors_host && !auto_draft.host_draft_selectors &&
                  auto_draft.gpu_weights == w_ps - embd_vram,
              "auto KV keeps selectors resident when only the planning margin is tight");
        check(!selector_placement(false, true).map_draft_selectors_host, "auto KV keeps selectors resident on its device pass");
        check(!selector_placement(true, false).map_draft_selectors_host, "host KV keeps selectors resident while sizing staging");
        draft_req.draft = false;
        const auto sel_no_draft = selector_placement(false, false);
        check(!sel_no_draft.map_draft_selectors_host && sel_no_draft.host_draft_selectors == 0,
              "DFlash selectors are not offloaded when draft is disabled");
    }
}
