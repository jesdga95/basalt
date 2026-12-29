    // Offload sizing on the CPU: the main card keeps the tap projection and the selector input projection; the
    // drafter card gets the rest of the weights, the scratch, the prompt commit and one ring per slot. The same
    // geometry is checked against cards of several capacities (2, 4, 8, 16 and 32 GiB) so a card too small is known
    // before any allocation.
    {
        Pack pd;
        Geometry& g = pd.geo;
        g.n_layers = 52;
        g.n_embd = 6656;
        g.n_ff = 19968;
        g.n_head = 32;
        g.n_kv = 2;
        g.hd = 128;
        g.window = 2048;
        g.n_vocab = 202048;
        g.context_length = 1048576;
        g.swa.assign((size_t) g.n_layers, true);
        g.draft.layers = 5;
        g.draft.block = 16;
        g.draft.mask_id = 201818;
        g.draft.n_head = 32;
        g.draft.n_kv = 8;
        g.draft.hd = 128;
        g.draft.n_ff = 19968;
        g.draft.window = 2048;
        g.draft.conv_group = 16;
        g.draft.rank = 256;
        g.draft.top_k = 16;
        g.draft.targets = {1, 13, 25, 37, 49};
        auto tensor = [&](const char* name, int type, uint64_t bytes, std::vector<uint64_t> shape = {}) {
            TensorRef t;
            t.name = name;
            t.type = type;
            t.bytes = bytes;
            t.shape = std::move(shape);
            pd.tensors[name] = t;
        };
        constexpr uint64_t MiB = 1ull << 20, GiB = 1ull << 30;
        for (int j = 0; j < kTaps; ++j) {
            tensor(("dflash.fc." + std::to_string(j) + ".weight").c_str(), 45, 22 * MiB, {6656, 6656});
            tensor(("dflash.fc." + std::to_string(j) + ".scale").c_str(), 0, 4, {1});
        }
        tensor("dflash.selector.hidden.weight", 30, 3 * MiB, {6656, 256});
        tensor("dflash.selector.pred", 30, 100 * MiB, {256, 202048});
        tensor("dflash.selector.succ", 30, 100 * MiB, {256, 202048});
        tensor("dflash.hidden_norm.weight", 30, (uint64_t) g.n_embd * 2, {6656});
        tensor("dflash.norm.weight", 30, (uint64_t) g.n_embd * 2, {6656});
        tensor("dflash.blk.0.attn_q.weight", 45, 320 * MiB, {6656, 4096});
        tensor("dflash.blk.0.ffn_gate.weight", 45, 1280 * MiB, {6656, 19968});
        const uint64_t total_w = drafter_card_bytes(pd), main_w = drafter_main_card_bytes(pd);
        check(main_w > 0 && main_w < total_w, "extractions: fc + selector input are the main card's part of the drafter");
        check(total_w - main_w > 1500 * MiB, "the block layers, codebooks and norms stay on the drafter's card");
        Pack pd2 = pd;
        pd2.tensors["dflash.blk.0.ffn_gate.weight"].bytes += 256 * MiB;
        check(drafter_main_card_bytes(pd2) == main_w && drafter_card_bytes(pd2) > total_w,
              "growing a block tensor changes only the drafter card's bytes");
        Pack pd3 = pd;
        pd3.tensors["dflash.fc.0.weight"].bytes += 1024 * MiB;
        check(drafter_main_card_bytes(pd3) == main_w + 1024 * MiB, "growing an fc tensor moves bytes only on the main card");
        // The device-bytes helper sizes the window-GEMM scratch from the planning device's residency, so run these
        // checks only when a CUDA device is present.
        int ndev = 0;
        if (cudaGetDeviceCount(&ndev) == cudaSuccess && ndev > 0) {
            check(drafter_offload_device_bytes(pd3, 8, 64) == drafter_offload_device_bytes(pd, 8, 64),
                  "an fc tensor's extra bytes are not counted on the drafter card");
            const uint64_t need1 = drafter_offload_device_bytes(pd, 1, 64);
            const uint64_t need8 = drafter_offload_device_bytes(pd, 8, 64);
            const uint64_t need16 = drafter_offload_device_bytes(pd, 16, 64);
            check(drafter_offload_device_bytes(pd, 8, 64) > drafter_offload_device_bytes(pd, 8, 16),
                  "the drafter card's scratch grows with the window rows");
            check(need8 > need1 + 7 * draft_ring_bytes(g.draft), "each extra slot keeps its own ring on the drafter's card");
            check(need8 - need1 <= 7 * (draft_ring_bytes(g.draft) + (64u << 10)), "an extra slot costs its ring plus only its tiny state");
            check(need8 > 2 * GiB && need8 < 3 * GiB, "eight slots need more than a 2 GiB card and fit a 4 GiB one");
            check(need16 > need8 && need16 < 4 * GiB, "sixteen slots still fit a 4 GiB card");
            check(need8 < 16 * GiB && need16 < 32 * GiB, "the 16 and 32 GiB cards hold every tested slot count");
            Pack nodraft = pd;
            nodraft.geo.draft.layers = 0;
            check(drafter_offload_device_bytes(nodraft, 8, 64) == 0, "a pack without a drafter needs nothing on the second card");
            const uint64_t fixed_main = pool_fixed_bytes(g, true, 16), fixed_no_rings = pool_fixed_bytes(g, false, 16);
            check(fixed_main > fixed_no_rings && fixed_main - fixed_no_rings == draft_ring_bytes(g.draft),
                  "the ring cells leave the main card's fixed region when the drafter is offloaded");
            const auto f_on = kv_floor_shape(pd, KvType::I8, 4096, 8, true, 16, 0);
            const auto f_off = kv_floor_shape(pd, KvType::I8, 4096, 8, false, 16, 0);
            check(f_on.plan.slots == 8 && f_off.plan.slots == 8 && f_on.plan.conv(4096) > f_off.plan.conv(4096),
                  "the KV floor's fixed pages follow the rings' card");
        } else {
            cudaGetLastError();
        }
    }
