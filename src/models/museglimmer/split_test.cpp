// src/models/museglimmer/split_test.cpp - the split's sizing on the CPU: each layer's bytes from the pack's blk.N tensors and
// its cells (a global layer's at the context, a window layer's ring), the main card's fixed part, the rooms past the
// reserve and margin, the cut model::split_cut takes from them, KV pool budget/position caps, and which card runs a layer.
#include "models/museglimmer/model.hpp"
#include "models/museglimmer/split.hpp"
#include "models/museglimmer/split_run.hpp"

#include "basalt/core/alloc_granule.hpp"
#include "basalt/core/vmm.hpp"
#include "basalt/kernels/cpu/exl3_cpu.hpp"
#include "basalt/kernels/f16_bits.hpp"
#include "models/museglimmer/prompt.hpp"
#include "models/museglimmer/session_internal.hpp"

#include <cuda_runtime.h>

#include <cmath>
#include <cstdio>
#include <cstring>
#include <functional>
#include <limits>
#include <random>
#include <vector>

using namespace basalt::models::museglimmer;

namespace {
int fail = 0;
void check(bool ok, const char* what) {
    std::printf("%s %s\n", ok ? "ok" : "FAIL", what);
    std::fflush(stdout);   // a crash keeps the lines before it
    fail += !ok;
}
}  // namespace

void check_split_pipeline(void (*check)(bool, const char*));
void check_prompt_chunk(void (*check)(bool, const char*), const Pack& pack, KvType kv, int64_t ctx, uint64_t gran, int rows);
uint64_t least_room(const std::function<bool(uint64_t)>& fits);

namespace {
#include "split_quant_sizing.inc"
}  // namespace

int main() {
    constexpr uint64_t kCardSlack = 256 * kMiB;

    {
        Pack pack;
        pack.geo.draft.block = kRows;
        basalt::model::LoadRequest req;
        req.draft = true, req.spec = kRows, req.sessions = 1;
        req.gpus.cards.resize(2);
        req.gpus.cards[0].device = 0, req.gpus.cards[1].device = 1;
        const auto rows = [&] { return verify_rows(pack, req, true); };
        check(rows() == kLookupRows, "a lone slot on a pair can use wide lookup");
        req.sessions = 2;
        check(rows() == kRows, "batch slots keep the neural width");
        req.sessions = 1, req.spec = 8;
        check(rows() == kRows, "short speculation keeps the neural width");
        req.spec = 0;
        check(rows() == kRows, "plain decoding stays narrow");
        req.spec = kRows, req.gpus.diag_same = true;
        check(rows() == kRows, "a simulated pair stays narrow");
        req.gpus.diag_same = false, pack.mx8 = true;
        check(rows() == kRows, "MXFP8 stays narrow");
        pack.mx8 = false, pack.has_stq = true;
        check(rows() == kLookupRows, "STQ uses wide lookup on a pair");
        pack.has_stq = false;
        req.gpus.cards.resize(3);
        check(rows() == kRows, "a longer split stays narrow");

        struct Pool {
            int64_t page;
            uint64_t growth(int64_t end) const { return (end + page - 1) / page; }
        };
        const std::vector<Pool> pools{{1024}, {256}};
        check(lookup_limit(pools, 192) == 0 && lookup_limit(pools, 193) == 32 && lookup_limit(pools, 225) == 16,
              "a boundary on the second card alone caps lookup");
        check(lookup_limit(pools, 241) == 0, "a new page for the neural block also admits a full lookup");
    }

    // Fail each hand-off in turn. No consumer may run after a failed launch or wait.
    for (int n = 2; n <= kSplitCards; ++n) {
        bool ordered = true;
        for (int stop = 0; stop <= 2 * n + 1; ++stop) {
            int step = 0;
            auto launch = [&](int c) {
                ordered &= step == 2 * c;
                return step++ != stop;
            };
            auto wait = [&](int from, int to) {
                ordered &= step == 2 * from + 1 && to == (from + 1) % n;
                return step++ != stop;
            };
            const bool ok = launch_split(n, launch, wait);
            ordered &= ok == (stop == 2 * n + 1) && step == stop + !ok;
        }
        check(ordered, "only wait on submitted producers, including the return to the main card");
    }
    {
        constexpr int64_t p = 65536;
        check(!share_head_window(8, p, 0, 0) && !share_head_window(8, p, 0, 256) &&
                  !share_head_window(8, p, 0, 511) && share_head_window(8, p, 0, 512),
              "a short or unknown reply does not seed a cold mirror");
        check(!share_head_window(8, p, p / 2 - 1, 256) && share_head_window(8, p, p / 2, 256) &&
                  share_head_window(8, p, p, 0),
              "only the missing prefix counts against the reply budget");
        check(!share_head_window(8, p - 1, 0, 1200) && !share_head_window(1, 4 * p, 4 * p, 1200) &&
                  !share_head_window(4, 4 * p - 1, 0, 1200) && share_head_window(4, 4 * p, 0, 1200),
              "sharing keeps the position and width limits");
        int64_t through = p + 16;
        through = std::min(through, p + 3);   // rejected tail, then two ordinary rows
        check(!share_head_window(2, p + 3, through, 8) && share_head_window(6, p + 5, through, 6),
              "a rewind and a narrow window leave the warm prefix usable");
        // PeerHeads::init pack and session guard: NVFP4 trunk + STQ drafter stays eligible; STQ/MXFP8 trunks do not.
        CardCut pair;
        pair.first = {0, 30}, pair.devices = {0, 1}, pair.n_layers = 52;
        Pack pack;
        check(peer_heads_eligible(pack, pair, 1, false, KvType::I8), "NVFP4 trunk allows split-head global attention");
        pack.has_stq = true, pack.has_stq_drafter = true, pack.has_stq_trunk = false;
        check(peer_heads_eligible(pack, pair, 1, false, KvType::I8),
              "NVFP4 trunk with STQ drafter keeps split-head global attention");
        pack.has_stq_trunk = true;
        check(!peer_heads_eligible(pack, pair, 1, false, KvType::I8), "STQ trunk disables split-head global attention");
        pack.has_stq_drafter = false, pack.has_stq_trunk = false;
        check(!peer_heads_eligible(pack, pair, 1, false, KvType::I8),
              "legacy STQ pack disables split-head global attention");
        pack = Pack{}, pack.mx8 = true;
        check(!peer_heads_eligible(pack, pair, 1, false, KvType::I8), "MXFP8 trunk disables split-head global attention");
        pack.mx8 = false;
        check(!peer_heads_eligible(pack, pair, 2, false, KvType::I8) &&
                  !peer_heads_eligible(pack, pair, 1, true, KvType::I8) &&
                  !peer_heads_eligible(pack, pair, 1, false, KvType::F16),
              "split-head global attention requires a lone VRAM INT8 session");
        pair.devices = {0, 0};
        check(!peer_heads_eligible(pack, pair, 1, false, KvType::I8), "split-head global attention requires distinct cards");
    }

    split_check(cudaSuccess, "copy");
    try {
        split_check(cudaErrorInvalidValue, "peer copy");
        check(false, "peer copy error was lost");
    } catch (const std::runtime_error& e) {
        std::printf("   %s\n", e.what());
        check(std::strstr(e.what(), "peer copy: ") != nullptr && std::strlen(e.what()) > std::strlen("peer copy: "),
              "peer copy error identifies the operation and the error");
    }
    {
        Pack weights;
        CardCut pair;
        pair.first = {0, 30};
        pair.devices = {0, 1};
        pair.n_layers = 52;
        const auto stages = [&](KvType kv, SplitStage first, SplitStage second) {
            return split_stage(weights, pair, 0, kv) == first && split_stage(weights, pair, 30, kv) == second;
        };
        check(stages(KvType::I8, SplitStage::Slabs, SplitStage::Slabs), "both cards can stage long INT8 reads");
        pair.devices = {1, 0};
        check(stages(KvType::I8, SplitStage::Slabs, SplitStage::Slabs), "staging follows the split in either order");
        for (KvType kv : {KvType::F16, KvType::F8, KvType::N4})
            check(stages(kv, SplitStage::None, SplitStage::None), "split staging is limited to INT8 cells");
        weights.has_stq = true;
        check(stages(KvType::I8, SplitStage::Slabs, SplitStage::Slabs), "STQ stages long INT8 reads on two devices");
        weights.has_stq = false;
        weights.mx8 = true;
        check(stages(KvType::I8, SplitStage::None, SplitStage::Whole), "MXFP8 has no packed NVFP4 down input");
        weights.mx8 = false;
        pair.devices = {0, 0};
        check(stages(KvType::I8, SplitStage::None, SplitStage::Whole), "a repeated device cannot lend the down input");
        weights.has_stq = true;
        check(stages(KvType::I8, SplitStage::None, SplitStage::Whole), "STQ stages whole reads on a repeated device");
        weights.has_stq = false;
        pair.first.push_back(44);
        pair.devices = {0, 1, 2};
        check(stages(KvType::I8, SplitStage::None, SplitStage::None), "other split widths keep their existing attention");
    }
    Pack p;
    p.geo.n_layers = 4;
    p.geo.n_kv = 2;
    p.geo.hd = 64;
    p.geo.window = 128;
    p.geo.swa = {true, true, true, false};
    for (int l = 0; l < 4; ++l) {
        TensorRef t;
        t.name = "blk." + std::to_string(l) + ".ffn_up";
        t.bytes = 1000;
        p.tensors[t.name] = t;
        t.name = "blk." + std::to_string(l) + ".attn_qgkv";
        t.bytes = 500;
        p.tensors[t.name] = t;
    }
    TensorRef head;
    head.name = "output";
    head.bytes = 7777;
    p.tensors[head.name] = head;

    const uint64_t reserve = 1024 * kMiB;
    basalt::model::GpuCards c;
    c.mode = basalt::program::GpuMode::Split;
    c.cards.resize(2);
    c.cards[0].label = "GPU 0";
    c.cards[1].label = "GPU 1";
    c.cards[0].free = reserve + 100000;
    c.cards[1].free = kSplitMargin + 50000;
    const uint64_t cell = ((uint64_t) kv_cell_bytes(KvType::F16, 2, 64) + 15) & ~(uint64_t) 15;
    const uint64_t layer_alloc = basalt::core::cuda_malloc_bytes(1000) + basalt::core::cuda_malloc_bytes(500);
    const basalt::model::SplitSpec s = split_spec_of(p, 4096, KvType::F16, c, 3000, 200, reserve);
    check(s.layer.size() == 4 && s.layer[0] == layer_alloc + 2 * cell * ((128 + kChunk + 95) / 96 * 96),
          "a window layer: its allocated tensors and its ring (128 + a chunk, whole 96s)");
    check(s.layer[3] == layer_alloc + 2 * cell * 4096, "a global layer: its allocated tensors and its cells at the context");
    const basalt::model::SplitSpec sh = split_spec_of(p, 4096, KvType::F16, c, 3000, 200, reserve, /*kv_host_vmm=*/true);
    check(sh.layer[0] == s.layer[0] && sh.layer[3] == layer_alloc, "host-VMM split excludes global KV from VRAM layer bytes while keeping SWA rings");
    check(s.fixed.size() == 2 && s.fixed[0] == 3200 && s.fixed[1] == 200, "the main card's fixed part and each card's own");
    check(s.room[0] == 100000 && s.room[1] == 50000, "card 0 keeps reserve only (no extra kSplitMargin) and card 1 keeps kSplitMargin");

    // BF16 layer norms widen to fp32 and ffn_up.input_scale is skipped.
    {
        Pack np = p;
        TensorRef norm_t;
        norm_t.name = "blk.0.attn_norm.weight";
        norm_t.type = 30;
        norm_t.bytes = 6656 * 2;
        np.tensors[norm_t.name] = norm_t;
        TensorRef up_scale;
        up_scale.name = "blk.0.ffn_up.input_scale";
        up_scale.type = 0;
        up_scale.bytes = 4;
        np.tensors[up_scale.name] = up_scale;
        const basalt::model::SplitSpec ns = split_spec_of(np, 4096, KvType::F16, c, 3000, 200, reserve);
        check(ns.layer[0] == s.layer[0] + basalt::core::cuda_malloc_bytes(norm_t.bytes * 2),
              "BF16 norm widens to fp32 and ffn_up.input_scale is skipped");
    }

    // Zero reserve still leaves card 1's kSplitMargin intact and gives card 0 its full free bytes.
    basalt::model::GpuCards c0 = c;
    c0.cards[0].free = 100000;
    const basalt::model::SplitSpec s0 = split_spec_of(p, 4096, KvType::F16, c0, 3000, 200, 0);
    check(s0.room[0] == 100000 && s0.room[1] == 50000, "zero reserve keeps card 0 room exact while card 1 keeps kSplitMargin");

    // 2x 16 GiB cards: verify split_spec_of matches split_fit across growing context and zero reserve,
    // and fits more layers on card 0 than double-reserving kSplitMargin + reserve.
    Pack big;
    big.geo.n_layers = 48;
    big.geo.n_embd = 4096;
    big.geo.n_vocab = 65536;
    big.geo.n_kv = 4;
    big.geo.hd = 128;
    big.geo.window = 1024;
    big.geo.swa.assign(48, true);
    for (int l = 7; l < 48; l += 8) big.geo.swa[(size_t) l] = false;
    constexpr uint64_t kLayerW = 400 * kMiB;
    for (int l = 0; l < 48; ++l) {
        TensorRef t;
        t.name = "blk." + std::to_string(l) + ".weights";
        t.bytes = kLayerW;
        big.tensors[t.name] = t;
    }
    const uint64_t embd_head_w = 512 * kMiB;
    const uint64_t rope_w = 16 * kMiB;
    const uint64_t later_scratch = 256 * kMiB;
    const uint64_t attach_scratch = 384 * kMiB;   // includes per-session lay_own
    const uint64_t pool_fixed = pool_fixed_bytes(big.geo, false);
    const uint64_t card_fixed = later_scratch + rope_w + kCardSlack + kSessionGraphs;
    const uint64_t main_fixed = embd_head_w + (attach_scratch - later_scratch) + pool_fixed;

    basalt::model::GpuCards dual;
    dual.mode = basalt::program::GpuMode::Split;
    dual.main_first = true;
    dual.cards.resize(2);
    dual.cards[0].label = "GPU 0";
    dual.cards[1].label = "GPU 1";
    dual.cards[0].free = 15 * kGiB + 512 * kMiB;
    dual.cards[1].free = 15 * kGiB + 512 * kMiB;

    auto check_fit = [&](int64_t ctx, uint64_t res, const char* label) {
        const basalt::model::SplitSpec sp = split_spec_of(big, ctx, KvType::F8, dual, main_fixed, card_fixed, res);
        const basalt::model::SplitCut cut = basalt::model::split_cut(dual, sp);
        bool ok = cut.error.empty() && cut.first.size() == 2 && cut.first[1] > 0 && cut.first[1] < 48;
        if (ok) {
            const uint64_t w0 = embd_head_w + rope_w + (uint64_t) cut.first[1] * kLayerW;
            const uint64_t w1 = rope_w + (uint64_t) (48 - cut.first[1]) * kLayerW;
            const uint64_t free0 = dual.cards[0].free - w0;
            const uint64_t free1 = dual.cards[1].free - w1;
            const auto sh0 = kv_floor_shape(big, KvType::F8, ctx, 1, false, kRows, 0, 0, cut.first[1], true);
            const auto sh1 = kv_floor_shape(big, KvType::F8, ctx, 1, false, kRows, 0, cut.first[1], 48, false);
            const uint64_t fit_need0 = (attach_scratch + kCardSlack) + res + sh0.plan.conv(ctx);
            const uint64_t fit_need1 = (later_scratch + kCardSlack) + kSplitMargin + sh1.plan.conv(ctx);
            const uint64_t attach_need0 = fit_need0 + kSessionGraphs;
            const uint64_t attach_need1 = fit_need1 + kSessionGraphs;
            ok = fit_need0 <= free0 && fit_need1 <= free1 && attach_need0 <= free0 && attach_need1 <= free1;
        }
        check(ok, label);
        return cut;
    };

    const auto cut_8k = check_fit(8192, reserve, "2x 16 GiB split_spec_of matches split_fit and attach at 8k context");
    const auto cut_128k = check_fit(131072, reserve, "2x 16 GiB split_spec_of matches split_fit and attach at 128k context");
    const auto cut_256k = check_fit(262144, reserve, "2x 16 GiB split_spec_of matches split_fit and attach at 256k context");
    const auto cut_zero_res = check_fit(262144, 0, "2x 16 GiB split_spec_of matches split_fit and attach at reserve 0");
    // Without the extra 512 MiB double margin on card 0, card 0 fits strictly more layers than with reserve + kSplitMargin.
    const auto sp_old = split_spec_of(big, 8192, KvType::F8, dual, main_fixed, card_fixed, reserve + kSplitMargin);
    const auto cut_old = basalt::model::split_cut(dual, sp_old);
    check(cut_old.error.empty() && cut_8k.first[1] > cut_old.first[1], "removing card 0 double margin fits more layers on card 0");
    check(cut_zero_res.first[1] > cut_256k.first[1] && cut_8k.first[1] >= cut_128k.first[1] && cut_128k.first[1] >= cut_256k.first[1],
          "card 0 layer count responds monotonically to reserve and context");

    // Multi-tensor 52-layer NVFP4 split sizing with cudaMalloc rounding, BF16 norm widening and VMM page rounding,
    // plus automatic-cut fallback retry when post-load split_fit hits a runtime shortfall.
    {
        namespace cm = basalt::core;
        constexpr uint64_t kGran = 2 * kMiB;
        constexpr int64_t kCtx = 1048576;
        constexpr int64_t E = 6656, F = 19968, qd = 32 * 128, kd = 2 * 128, Vr = 202112;
        const auto nvfp4_b = [](int64_t rows, int64_t K) -> uint64_t { return (uint64_t) rows * (uint64_t) K / 64 * 36; };

        Pack mp;
        mp.geo.n_layers = 52;
        mp.geo.n_embd = (int) E;
        mp.geo.n_ff = (int) F;
        mp.geo.n_head = 32;
        mp.geo.n_kv = 2;
        mp.geo.hd = 128;
        mp.geo.window = 2048;
        mp.geo.n_vocab = 202048;
        mp.geo.swa.assign(52, true);
        for (int l = 3; l < 52; l += 4) mp.geo.swa[(size_t) l] = false;
        auto add_t = [&](const std::string& name, int type, uint64_t bytes) {
            TensorRef t;
            t.name = name;
            t.type = type;
            t.bytes = bytes;
            mp.tensors[name] = t;
        };
        add_t("token_embd.weight", 45, nvfp4_b(Vr, E));
        add_t("token_embd.scale", 0, 4);
        add_t("output.weight", 45, nvfp4_b(Vr, E));
        add_t("output.scale", 0, 4);
        uint64_t layer_raw_w = 0, layer_alloc_w = 0;
        for (int l = 0; l < 52; ++l) {
            const std::string b = "blk." + std::to_string(l) + ".";
            const std::pair<const char*, uint64_t> projs[] = {
                {"attn_qgkv", nvfp4_b(2 * qd + 2 * kd, E)}, {"attn_output", nvfp4_b(E, qd)},
                {"ffn_gate", nvfp4_b(F, E)},                {"ffn_up", nvfp4_b(F, E)},
                {"ffn_down", nvfp4_b(E, F)},
            };
            for (const auto& [pname, bytes] : projs) {
                add_t(b + pname + ".weight", 45, bytes);
                add_t(b + pname + ".scale", 0, 4);
                if (l == 0) {
                    layer_raw_w += bytes + 4;
                    layer_alloc_w += cm::cuda_malloc_bytes(bytes) + cm::cuda_malloc_bytes(4);
                }
            }
            for (const char* nname : {"attn_norm.weight", "post_attention_norm.weight", "ffn_norm.weight", "post_ffw_norm.weight"}) {
                add_t(b + nname, 30, (uint64_t) E * 2);
                if (l == 0) {
                    layer_raw_w += (uint64_t) E * 2;
                    layer_alloc_w += cm::cuda_malloc_bytes((uint64_t) E * 4);
                }
            }
            add_t(b + "ffn_gate.input_scale", 0, 4);
            add_t(b + "ffn_up.input_scale", 0, 4);
            add_t(b + "ffn_down.input_scale", 0, 4);
            if (l == 0) {
                layer_raw_w += 12;
                layer_alloc_w += 2 * cm::cuda_malloc_bytes(4);
            }
        }
        check(layer_alloc_w > layer_raw_w + 4 * kMiB, "NVFP4 layer cudaMalloc rounding and BF16 norm widening exceed raw bytes");

        const uint64_t main_w = cm::cuda_malloc_bytes(nvfp4_b(Vr, E)) * 2 + 2 * cm::cuda_malloc_bytes(4) +
                                cm::cuda_malloc_bytes((uint64_t) E * 4);
        const uint64_t rope_alloc = cm::cuda_malloc_bytes((uint64_t) rope_lo_floats(128) * 4) +
                                    cm::cuda_malloc_bytes((uint64_t) rope_hi_floats(128, kCtx) * 4);
        const uint64_t later_scr = 256 * kMiB;
        const uint64_t attach_scr = 384 * kMiB;
        const uint64_t mf = main_w + (attach_scr - later_scr) + cm::kv_pages(pool_fixed_bytes(mp.geo, false), kGran);
        const uint64_t cf = later_scr + rope_alloc + kCardSlack + kSessionGraphs + 2 * kGran;

        basalt::model::GpuCards g2;
        g2.mode = basalt::program::GpuMode::Split;
        g2.main_first = true;
        g2.cards.resize(2);
        g2.cards[0].label = "GPU 0";
        g2.cards[1].label = "GPU 1";
        g2.cards[0].free = 15 * kGiB + 512 * kMiB;
        g2.cards[1].free = 15 * kGiB + 512 * kMiB;

        const auto fit_card = [&](int c_idx, int l0, int l1, uint64_t extra_drop, uint64_t& need_out, uint64_t& free_out) {
            const uint64_t fixed_w = (c_idx == 0 ? main_w : 0) + rope_alloc;
            const uint64_t layers_w = (uint64_t) (l1 - l0) * layer_alloc_w;
            const uint64_t taken = fixed_w + layers_w + (c_idx == 0 ? extra_drop : 0);
            free_out = g2.cards[(size_t) c_idx].free > taken ? g2.cards[(size_t) c_idx].free - taken : 0;
            const auto sh = kv_floor_shape(mp, KvType::I8, kCtx, 1, false, kRows, kGran, l0, l1, c_idx == 0);
            const uint64_t floor_need = sh.plan.conv(kCtx);
            const uint64_t floor_floor = c_idx == 0 ? pool_fixed_bytes(mp.geo, false) : 0;
            if (floor_need <= floor_floor) {
                check(false, c_idx == 0 ? "card 0 KV floor exceeds its fixed region" : "card 1 KV floor is positive");
                return false;
            }
            const uint64_t own = (c_idx == 0 ? attach_scr : later_scr) + kCardSlack;
            const uint64_t spare = c_idx == 0 ? reserve : kSplitMargin;
            need_out = own + spare + sh.plan.conv(kCtx);
            return need_out <= free_out;
        };

        const auto sp_nv = split_spec_of(mp, kCtx, KvType::I8, g2, mf, cf, reserve);
        const auto cut_nv = basalt::model::split_cut(g2, sp_nv);
        uint64_t n0 = 0, f0 = 0, n1 = 0, f1 = 0;
        const bool ok_nv = cut_nv.error.empty() && cut_nv.first.size() == 2 &&
                           fit_card(0, 0, cut_nv.first[1], 0, n0, f0) &&
                           fit_card(1, cut_nv.first[1], 52, 0, n1, f1) &&
                           n0 + kSessionGraphs <= f0 && n1 + kSessionGraphs <= f1;
        check(ok_nv, "52-layer NVFP4 1M INT8 auto-split satisfies post-load split_fit and attach on both cards");

        check(split_auto_cut(g2), "split_auto_cut accepts automatic split");
        auto g_share = g2;
        g_share.given = {0.5, 0.5};
        check(!split_auto_cut(g_share), "split_auto_cut rejects explicit gpu-share");
        auto g_diag = g2;
        g_diag.diag_cut = 24;
        check(!split_auto_cut(g_diag), "split_auto_cut rejects --diag-gpu-cut");
        auto g_same = g2;
        g_same.diag_same = true;
        check(!split_auto_cut(g_same), "split_auto_cut rejects --diag-gpu-same");

        // Simulate an unmodeled runtime VRAM drop on card 0 that misses post-load split_fit while card 1 has room.
        const uint64_t drop0 = (f0 > n0 ? f0 - n0 : 0) + 41 * kMiB;
        basalt::model::GpuCards retry_cards = g2;
        basalt::model::SplitCut retry_cut = cut_nv;
        bool retried = false, recovered = false;
        for (int attempt = 0; attempt < 52; ++attempt) {
            uint64_t rn0 = 0, rf0 = 0, rn1 = 0, rf1 = 0;
            const bool c0_ok = fit_card(0, 0, retry_cut.first[1], drop0, rn0, rf0);
            const bool c1_ok = fit_card(1, retry_cut.first[1], 52, drop0, rn1, rf1);
            if (c0_ok && c1_ok) {
                recovered = true;
                break;
            }
            const int miss_c = !c0_ok ? 0 : 1;
            const uint64_t miss_b = !c0_ok ? rn0 - rf0 : rn1 - rf1;
            const auto prev_first = retry_cut.first;
            if (!tighten_split_cards(retry_cards, retry_cut, reserve, miss_c, miss_b)) break;
            const auto next_spec = split_spec_of(mp, kCtx, KvType::I8, retry_cards, mf, cf, reserve);
            retry_cut = basalt::model::split_cut(retry_cards, next_spec);
            if (!retry_cut.error.empty() || retry_cut.first == prev_first) break;
            retried = true;
        }
        check(retried && recovered && retry_cut.first[1] < cut_nv.first[1],
              "auto-split retries nearby cut on post-load floor miss while moving layers off card 0");
        const auto sh0_cap = kv_floor_shape(mp, KvType::I8, kCtx, 1, false, kRows, kGran, 0, retry_cut.first[1], true);
        const uint64_t max_need0 = sh0_cap.plan.conv(kCtx) + kSessionGraphs;
        check(cap_kv_pool_budget(max_need0 + 512 * kMiB, max_need0) == max_need0 &&
                  cap_kv_pool_positions(1652404, 1, kCtx) == kCtx,
              "retried auto-split keeps KV pool budget and logged positions capped to max-context");

        // Impossible shortfall terminates cleanly without looping.
        basalt::model::GpuCards tight_cards = g2;
        tight_cards.cards[0].free = reserve + mf + layer_alloc_w;
        tight_cards.cards[1].free = kSplitMargin + cf + 51 * layer_alloc_w;
        const auto tight_spec = split_spec_of(mp, kCtx, KvType::I8, tight_cards, mf, cf, reserve);
        const auto tight_cut = basalt::model::split_cut(tight_cards, tight_spec);
        bool halted = false;
        if (tight_cut.error.empty()) {
            const bool t_ok = tighten_split_cards(tight_cards, tight_cut, reserve, 0, 500 * kMiB);
            const auto next_tight = basalt::model::split_cut(tight_cards, split_spec_of(mp, kCtx, KvType::I8, tight_cards, mf, cf, reserve));
            halted = !t_ok || !next_tight.error.empty();
        } else {
            halted = true;
        }
        check(halted, "auto-split retry terminates cleanly when no feasible cut exists");
    }
    check(cap_kv_pool_budget(10 * kGiB, 4 * kGiB) == 4 * kGiB, "cap_kv_pool_budget caps room above max_need");
    check(cap_kv_pool_budget(2 * kGiB, 4 * kGiB) == 2 * kGiB, "cap_kv_pool_budget leaves room below max_need untouched");
    check(cap_kv_pool_budget(4 * kGiB, 4 * kGiB) == 4 * kGiB, "cap_kv_pool_budget keeps equal room");
    check(cap_kv_pool_budget(0, 4 * kGiB) == 0, "cap_kv_pool_budget keeps zero room");

    check(cap_kv_pool_positions(752147, 1, 462144) == 462144, "cap_kv_pool_positions caps single-slot positions to max-context");
    check(cap_kv_pool_positions(300000, 1, 462144) == 300000, "cap_kv_pool_positions leaves positions below cap untouched");
    check(cap_kv_pool_positions(1000000, 2, 462144) == 924288, "cap_kv_pool_positions scales cap by active slots");
    check(cap_kv_pool_positions(500000, 0, 462144) == 462144, "cap_kv_pool_positions clamps non-positive sessions to one slot");
    check(cap_kv_pool_positions(0, 1, 462144) == 0 && cap_kv_pool_positions(-1, 1, 462144) == 0 &&
              cap_kv_pool_positions(100, 1, 0) == 0,
          "cap_kv_pool_positions handles zero and negative inputs");
    const int64_t big_pos = std::numeric_limits<int64_t>::max() - 1;
    check(cap_kv_pool_positions(big_pos, 10000000000LL, 10000000000LL) == big_pos, "cap_kv_pool_positions avoids signed overflow");

    CardCut cut;
    cut.first = {0, 3};
    cut.devices = {0, 1};
    cut.n_layers = 4;
    check(cut.split() && cut.card_of(2) == 0 && cut.card_of(3) == 1 && cut.end(0) == 3 && cut.end(1) == 4, "card_of and the ranges");
    check(prompt_grid(0, kChunk) == 4096 && prompt_grid(8192, kChunk) == 4096, "full chunks without a mid-chunk checkpoint");
    check(prompt_grid(2048, kChunk) == 2048 && prompt_grid(6144, kChunk) == 2048, "each checkpoint ends a chunk");
    check(prompt_turn_cut(4096, kChunk) == 4096 && prompt_turn_cut(4097, kChunk) == 4096 &&
              prompt_turn_cut(4112, kChunk) == 4096 && prompt_turn_cut(4113, kChunk) == 4113,
          "a forced turn cut avoids a decode-sized piece, not the first longer piece");
    check(prompt_turn_cut(2057, prompt_grid(2048, kChunk)) == 2048 &&
              prompt_turn_cut(2057, prompt_grid(0, kSmallChunk)) == 2048 &&
              prompt_turn_cut(2057, prompt_grid(0, kChunk)) == 2057 && prompt_turn_cut(9, kChunk) == 0,
          "a turn cut uses the active prompt grid and can leave no reusable prefix");
    CardCut one;
    one.n_layers = 4;
    check(!one.split() && one.card_of(3) == 0 && one.end(0) == 4, "one card runs every layer");

    Pack pack;
    pack.geo.n_embd = 6656;
    cut.n_layers = 52;
    check(split_ahead(pack, cut, true), "four later taps fit");
    // Four taps on the second card: one in the activation buffer, three in the projection matrix.
    pack.geo.n_embd = 3 * kCheckpointGrid;
    check(split_ahead(pack, cut, true), "the last tap row exactly fills the projection matrix");
    --pack.geo.n_embd;
    check(!split_ahead(pack, cut, true) && prompt_grid(pack, cut, 0) == 2048,
          "one row short disables drafted overlap but keeps the plain split grid");
    pack.geo.n_embd = 6656;
    cut.first[1] = 1;
    check(!split_ahead(pack, cut, true) && split_ahead(pack, cut, false), "without projection room only plain reads overlap");
    check(prompt_grid(pack, cut, 0) == 2048 && prompt_grid(pack, cut, 8192) == 2048, "chunks that overlap on two cards are half as long");
    check(prompt_grid(pack, cut, 0, true) == 4096 && prompt_grid(pack, cut, 2048, true) == 2048,
          "an adapted split does not overlap and keeps the full grid");
    check(prompt_turn_cut(2057, prompt_grid(pack, cut, 0, true)) == 2057 &&
              prompt_turn_cut(2057, prompt_grid(pack, cut, 0, false)) == 2048,
          "a turn cut follows the active split grid at a half-chunk boundary");
    check(!prompt_fits_window(prompt_grid(pack, cut, 0, true), 2048, 9) &&
              prompt_fits_window(prompt_grid(pack, cut, 0, false), 2048, 9) &&
              !prompt_fits_window(prompt_grid(pack, cut, 0, true), 2057, 1) &&
              prompt_fits_window(prompt_grid(pack, cut, 0, false), 2057, 1) &&
              prompt_fits_window(prompt_grid(pack, cut, 2048, true), 2057, 1),
          "folding at 2057 needs overlap or a checkpoint at 2048");
    check(prompt_fits_window(prompt_grid(pack, cut, 0), 2048, 8) && prompt_fits_window(prompt_grid(pack, cut, 8192), 2056, 8) &&
              !prompt_fits_window(prompt_grid(pack, cut, 0), 2056, 9) && !prompt_fits_window(prompt_grid(pack, cut, 0), 2047, 2),
          "short text folds only in the split grid's first window");
    check(!prompt_fits_window(prompt_grid(pack, cut, 0), -1, 1) && !prompt_fits_window(prompt_grid(pack, cut, 0), 0, 0) &&
              !prompt_fits_window(prompt_grid(pack, cut, 0), big_pos, 8),
          "invalid and overflowing ranges do not fold");
    check(!prompt_fits_window(prompt_grid(pack, one, 0), 2048, 8) && prompt_fits_window(prompt_grid(pack, one, 2048), 2048, 8) &&
              prompt_fits_window(prompt_grid(pack, one, 0), 4096, kRows),
          "one card keeps full chunks unless checkpoints cut them");
    cut.first[1] = 26;
    check(split_ahead(pack, cut, true), "two later taps fit");
    cut.first[1] = 50;
    check(split_ahead(pack, cut, true), "no later taps");
    pack.has_stq = true;
    check(!split_ahead(pack, cut, true) && split_ahead(pack, cut, false), "STQ overlaps plain reads but keeps its normed inputs for drafted taps");
    check(prompt_grid(pack, cut, 0) == 2048 && prompt_grid(pack, cut, 2048) == 2048, "STQ chunks overlap on two cards");
    pack.has_stq = false;
    pack.mx8 = true;
    check(!split_ahead(pack, cut, true) && !split_ahead(pack, cut, false), "MXFP8 keeps its normed inputs");
    check(prompt_grid(pack, cut, 0) == 4096, "MXFP8 keeps the full grid");
    pack.mx8 = false;
    check(!split_ahead(pack, one, false) && prompt_grid(pack, one, 0) == 4096, "no overlap on one card");
    cut.devices[1] = 0;
    check(!split_ahead(pack, cut, false) && prompt_grid(pack, cut, 0) == 4096, "no overlap on a repeated device");
    cut.devices = {0, 1, 2};
    cut.first = {0, 17, 34};
    check(!split_ahead(pack, cut, true) && prompt_grid(pack, cut, 0) == 4096, "no overlap on three cards");

    check_stq_sizing(c);
    check_mx8_sizing(c);

    // Wide-K (> kExl3MaxN = 8192) CPU PAIR1 reference parity: K = 19968 (ffn_down width), rows = 128, n = 48.
    {
        namespace cpu = basalt::kernels::cpu;
        constexpr int K = 19968, rows = 128, n = 48;
        const int tid = cpu::kStqPairTypeBase + (n - 24) / 2;
        std::mt19937 rng(42);
        std::vector<uint8_t> trellis((size_t) rows * K * n / 128u);
        for (size_t i = 0; i < trellis.size(); i += 4) {
            const uint32_t v = rng();
            std::memcpy(trellis.data() + i, &v, 4);
        }
        std::uniform_real_distribution<float> sd(0.5f, 1.25f);
        std::vector<uint16_t> suh(K), svh(rows);
        for (int i = 0; i < K; ++i) suh[(size_t) i] = basalt::kernels::f16_from_f32((rng() & 1 ? 1.f : -1.f) * sd(rng));
        for (int i = 0; i < rows; ++i) svh[(size_t) i] = basalt::kernels::f16_from_f32((rng() & 1 ? 1.f : -1.f) * sd(rng));
        std::normal_distribution<float> nd(0.f, 1.f);
        std::vector<float> x(2 * K);
        for (float& v : x) v = nd(rng);
        std::vector<float> y_f64(2 * rows), y_cpu(2 * rows);
        cpu::stq_dense_ref_f64(tid, trellis.data(), suh.data(), svh.data(), K, rows, x.data(), K, 2, y_f64.data(), rows);
        cpu::stq_dense_rows_cpu(cpu::exl3_isa(), tid, trellis.data(), suh.data(), svh.data(), K, rows, x.data(), K, 2,
                                y_cpu.data(), rows);
        double e2 = 0.0, r2 = 0.0;
        for (size_t i = 0; i < y_f64.size(); ++i) {
            const double d = (double) y_cpu[i] - (double) y_f64[i];
            e2 += d * d;
            r2 += (double) y_f64[i] * (double) y_f64[i];
        }
        const double rel = r2 > 0.0 ? std::sqrt(e2 / r2) : 0.0;
        const std::string msg = "wide-K (19968) CPU PAIR1 chunked SIMD matches f64 reference (rel=" + std::to_string(rel) + ")";
        check(rel < 5e-4, msg.c_str());
    }
    // Hybrid host-VMM floor: exact endpoints at 0/partial/full residency and 16-slot --kv-pool full budget check.
    {
        Pack mp;
        mp.geo.n_layers = 52;
        mp.geo.n_embd = 3072;
        mp.geo.n_head = 24;
        mp.geo.n_kv = 4;
        mp.geo.hd = 128;
        mp.geo.n_vocab = 200000;
        mp.geo.window = 512;
        mp.geo.swa.assign(52, true);
        int globals = 0;
        for (int l = 3; l < 52; l += 4) { mp.geo.swa[(size_t) l] = false; ++globals; }
        mp.geo.draft.layers = 4;
        mp.geo.draft.n_kv = 4;
        mp.geo.draft.hd = 128;
        mp.geo.draft.block = kRows;

        const uint64_t gran = 2 * kMiB;
        const int64_t ctx = 100003;
        const int sessions = 16;
        const int rows = 16;
        const KvType kv = KvType::F16;
        const auto s_dev = kv_floor_shape(mp, kv, ctx, sessions, true, rows, gran, 0, -1, true, false);
        const auto s_host = kv_floor_shape(mp, kv, ctx, sessions, true, rows, gran, 0, -1, true, true);
        const auto s_0 = kv_floor_shape(mp, kv, ctx, sessions, true, rows, gran, 0, -1, true, true, 0);
        const auto s_all = kv_floor_shape(mp, kv, ctx, sessions, true, rows, gran, 0, -1, true, true, globals);
        bool endpoints_ok = true;
        for (int64_t q : {int64_t(0), int64_t(1), int64_t(127), int64_t(511), int64_t(512), int64_t(2049), ctx}) {
            endpoints_ok &= s_0.plan.conv(q) == s_host.plan.conv(q);
            endpoints_ok &= s_all.plan.conv(q) == s_dev.plan.conv(q);
        }
        check(endpoints_ok, "hybrid kv_floor_shape matches host (0) and device (all) at every q");

        const auto s_8 = kv_floor_shape(mp, kv, ctx, sessions, true, rows, gran, 0, -1, true, true, 8);
        const uint64_t host_c = s_host.plan.conv(ctx);
        const uint64_t delta8 = s_8.plan.conv(ctx) - host_c;
        const uint64_t one_conv = 1 * kGiB;
        const uint64_t keep_free = 128 * kMiB;
        const uint64_t free_after_host = 512 * kMiB + (uint64_t) sessions * delta8;
        const uint64_t free_b = one_conv + free_after_host;
        std::vector<uint8_t> map;
        basalt::core::KvFloorShape fs = s_host;
        std::vector<basalt::core::KvFloorShape> fss = {fs};
        uint64_t extra = 0;
        std::string err;
        const int kept = assign_host_vmm_layers(mp, ctx, kv, true, rows, gran, sessions, free_b, one_conv,
                                                /*spare=*/keep_free, /*kv_floor=*/-1, /*kv_host_vmm=*/true, /*kv_host_vmm_auto=*/true,
                                                map, fs, fss, extra, err);
        const uint64_t mixed_c = fs.plan.conv(ctx);
        const uint64_t actual_room = free_after_host + host_c;
        const uint64_t full_need = (uint64_t) sessions * mixed_c;
        check(err.empty() && kept > 0 && kept < globals && full_need <= actual_room,
              "hybrid auto 16-slot --kv-pool full never double-credits first slot pages");
        std::printf("   16-slot auto: kept=%d/%d, full_need=%llu <= room=%llu\n", kept, globals,
                    (unsigned long long) full_need, (unsigned long long) actual_room);

        // auto keeps every global layer in VRAM exactly when the all-VRAM start fits: plan()'s sum and attach()'s pool budget.
        const uint64_t dev_c = s_dev.plan.conv(ctx);
        const uint64_t scratch = 1 * kGiB;
        const uint64_t conv_raw = kSessionOwn + kv_floor_shape(mp, kv, ctx, 1, true, rows, 0).plan.conv(ctx);
        const auto s_lone = kv_floor_shape(mp, kv, ctx, 1, true, rows, gran);
        const auto fits = [&](const basalt::core::KvFloorShape& shape, int64_t kv_floor, uint64_t free_bytes) {
            return device_kv_fits(shape, kv_floor, scratch, keep_free, conv_raw, free_bytes);
        };
        const uint64_t lone_edge = scratch + keep_free + kSessionOwn + dev_c + kSessionGraphs;
        check(fits(s_lone, 0, lone_edge) && !fits(s_lone, 0, lone_edge - 1) && !fits(s_lone, 0, 0),
              "auto stays all-VRAM down to the last byte of one conversation and its window graphs");
        check(!fits(s_lone, 0, scratch + keep_free + conv_raw), "auto counts the window graphs that attach asks for");
        const auto two_slots = kv_floor_shape(mp, kv, ctx, 2, true, rows, gran);
        const uint64_t shared_edge = lone_edge + kAutoUncounted;
        check(!fits(two_slots, 0, lone_edge) && !fits(two_slots, 0, shared_edge - 1) && fits(two_slots, 0, shared_edge),
              "two slots keep the attach margin beside one full conversation, spilling one byte below");
        check(fits(s_dev, 0, shared_edge), "many slots share one pool and one attach margin");
        const uint64_t full_edge = shared_edge + (uint64_t) (sessions - 1) * (dev_c + kSessionGraphs);
        check(fits(s_dev, -1, full_edge) && !fits(s_dev, -1, full_edge - 1), "auto spills when --kv-pool full does not fit in VRAM");

        check_prompt_chunk(check, mp, kv, ctx, gran, rows);

        // Once it spills, a lone slot keeps the layers that fit past the margin and puts only the rest in host memory.
        const auto lone_kept = [&](uint64_t free_bytes, uint64_t spare) {
            basalt::core::KvFloorShape lone = kv_floor_shape(mp, kv, ctx, 1, true, rows, gran, 0, -1, true, true);
            std::vector<basalt::core::KvFloorShape> lones = {lone};
            const int n = assign_host_vmm_layers(mp, ctx, kv, true, rows, gran, 1, free_bytes, one_conv, spare, 0, true, true, map, lone,
                                                 lones, extra, err);
            int in_host = 0;
            for (const uint8_t h : map) in_host += h;
            return err.empty() && in_host == globals - n ? n : -1;
        };
        // A spare counts towards the 256 MiB the prompt path keeps free, and nothing goes below the 256 MiB for what is not counted.
        const uint64_t planes = prefetch_bytes(mp.geo, kv, ctx);
        for (const auto& [spare, margin] : {std::pair{uint64_t(0), 256 * kMiB + planes}, std::pair{128 * kMiB, 128 * kMiB + planes},
                                            std::pair{1 * kGiB, planes}}) {
            const uint64_t edge8 = one_conv + std::max<uint64_t>(margin, 256 * kMiB) + delta8;
            check(lone_kept(edge8, spare) == 8 && lone_kept(edge8 - 1, spare) == 7, "a spilling auto leaves the prefetch planes' room and no more");
        }
        // --kv-pool full on two slots: whatever auto keeps, attach's budget (every slot's cells and window graphs) takes it.
        bool floors_ok = true;
        const uint64_t host2 = kv_floor_shape(mp, kv, ctx, 2, true, rows, gran, 0, -1, true, true).plan.conv(ctx);
        for (uint64_t x = 0; x <= 2048 * kMiB; x += 16 * kMiB) {
            basalt::core::KvFloorShape two = kv_floor_shape(mp, kv, ctx, 2, true, rows, gran, 0, -1, true, true);
            std::vector<basalt::core::KvFloorShape> twos = {two};
            const int n = assign_host_vmm_layers(mp, ctx, kv, true, rows, gran, 2, one_conv + x, one_conv, keep_free, -1, true, true, map, two,
                                                 twos, extra, err);
            if (n > 0 && 2 * (two.plan.conv(ctx) + kSessionGraphs) + kAutoUncounted + prefetch_room(mp.geo, kv, ctx, keep_free) > x + host2)
                floors_ok = false;
        }
        check(floors_ok, "auto --kv-pool full never keeps a layout attach refuses or one without the prefetch planes' room");
        check(lone_kept(one_conv, keep_free) == 0, "with no room past the host layout every global layer goes to host memory");

        // The model's cells: the planes take one global layer's K and V, and one running slot's whole context leaves the
        // prompt path's gate open (max(kPrefetchKeep, spare) free after the planes) whatever a spilling auto keeps.
        Pack real = mp;
        real.geo.n_kv = real.geo.draft.n_kv = 2;
        check(prefetch_bytes(real.geo, KvType::I8, 131072) == 68 * kMiB && prefetch_bytes(real.geo, KvType::I8, 262144) == 136 * kMiB &&
                  prefetch_bytes(real.geo, KvType::N4, 262144) == 72 * kMiB && prefetch_bytes(real.geo, KvType::F16, 262144) == 256 * kMiB,
              "the prefetch planes' bytes at 128K and 256K");
        check(least_spare(128 * kMiB, false, 0) == 128 * kMiB && least_spare(128 * kMiB, true, 40 * kMiB) == 104 * kMiB,
              "the spare auto counts on: half of what was asked with an image encoder, and the encoder's room");
        bool gate_ok = true;
        int most = 0;
        for (const KvType k : {KvType::I8, KvType::N4, KvType::F16})
            for (const int64_t cells : {int64_t(131072), int64_t(262144), int64_t(1048576)})
                for (const uint64_t spare : {uint64_t(0), 128 * kMiB, 1 * kGiB})
                    for (uint64_t x = 0; x <= 16 * kGiB; x += 64 * kMiB) {   // free beside the host layout and the spare
                        basalt::core::KvFloorShape mix = kv_floor_shape(real, k, cells, 1, true, rows, gran, 0, -1, true, true);
                        std::vector<basalt::core::KvFloorShape> mixes = {mix};
                        const uint64_t host_conv = mix.plan.conv(cells);
                        const int n = assign_host_vmm_layers(real, cells, k, true, rows, gran, 1, one_conv + x, one_conv, spare, 0, true,
                                                             true, map, mix, mixes, extra, err);
                        if (n == 0) continue;
                        most = std::max(most, n);
                        const uint64_t taken = mix.plan.conv(cells) - host_conv;
                        gate_ok &= err.empty() && x + spare >= taken + std::max(kPrefetchKeep, spare) + prefetch_bytes(real.geo, k, cells);
                    }
        check(gate_ok && most == globals, "one slot's prompt can prefetch beside every layout a spilling auto keeps");

        // A KV floor the card cannot hold: the refusal plan() returns and plan_memory() reports (--gpu-plan's `why`).
        const auto refusal = [&](bool spills, uint64_t free_bytes) {
            basalt::core::KvFloorShape two = kv_floor_shape(mp, kv, ctx, 2, true, rows, gran, 0, -1, true, spills);
            std::vector<basalt::core::KvFloorShape> twos = {two};
            const int n = assign_host_vmm_layers(mp, ctx, kv, true, rows, gran, 2, free_bytes, one_conv, keep_free, -1, spills, spills, map, two, twos,
                                                 extra, err);
            return n == 0 ? err : "kept " + std::to_string(n);
        };
        for (const bool spills : {false, true}) {   // the first slot's conversation is in one_conv
            const uint64_t second = spills ? host2 : dev_c;
            check(refusal(spills, one_conv + second).empty() && extra == second, "a KV floor that just fits starts");
            check(refusal(spills, one_conv + second - 1).find("--kv-pool full") != std::string::npos,
                  "a KV floor one byte short is refused by name");
        }
    }

    {   // reconcile_adapter_cuts: a two-card oscillation (boundary 1 -> costs (512, 2560) -> boundary 2 -> costs
        // (1536, 1536) -> boundary 1) must be refused instead of returning a cut charged for a different split.
        basalt::model::GpuCards cards;
        cards.mode = basalt::program::GpuMode::Split;
        cards.cards.resize(2);
        cards.cards[0].device = 0;
        cards.cards[0].label = "CUDA0";
        cards.cards[0].free = 4 * kMiB;
        cards.cards[1].device = 1;
        cards.cards[1].label = "CUDA1";
        cards.cards[1].free = 4 * kMiB;
        cards.given = {0.5, 0.5};
        basalt::model::SplitSpec base;
        base.layer = {1 * kMiB, 1 * kMiB, 1 * kMiB};
        base.fixed = {0, 0};
        base.room = {4 * kMiB, 4 * kMiB};
        const auto oscillating_cost = [&](const std::vector<int>& first, int, std::vector<uint64_t>& out, std::string&) {
            out = first[1] == 1 ? std::vector<uint64_t>{512, 2560} : std::vector<uint64_t>{1536, 1536};
            return true;
        };
        basalt::model::SplitSpec spec = base;
        std::string err;
        check(!reconcile_adapter_cuts(cards, base, spec, oscillating_cost, err) && err.find("oscillates") != std::string::npos,
              "an oscillating adapter cut is refused instead of mixing a cut with another cut's cost");

        // Tightened room on card 0 (2,098,176 B) still refuses the oscillating split rather than undercharging it.
        basalt::model::SplitSpec tight = base;
        tight.room = {2098176, 4 * kMiB};
        basalt::model::SplitSpec tight_spec = tight;
        err.clear();
        check(!reconcile_adapter_cuts(cards, tight, tight_spec, oscillating_cost, err) && !err.empty(),
              "an oscillating adapter cut is refused even when one card's room is tight");

        // Pinning either cut converges in one pass and repricing the final cut matches the charges exactly.
        for (const int pin : {1, 2}) {
            basalt::model::GpuCards pinned = cards;
            pinned.diag_cut = pin;
            basalt::model::SplitSpec pspec = base;
            err.clear();
            const bool ok = reconcile_adapter_cuts(pinned, base, pspec, oscillating_cost, err);
            const auto final_cut = basalt::model::split_cut(pinned, pspec);
            std::vector<uint64_t> repriced;
            oscillating_cost(final_cut.first, 3, repriced, err);
            check(ok && final_cut.error.empty() && final_cut.first[1] == pin && pspec.fixed[0] == base.fixed[0] + repriced[0] &&
                      pspec.fixed[1] == base.fixed[1] + repriced[1],
                  "a pinned adapter cut converges and repricing reproduces its per-card charges");
        }

        // A converging shift (boundary 1 -> costs (1536, 512) -> boundary 1, or 2 -> 1 -> 1) settles with exact charges.
        const auto settling_cost = [&](const std::vector<int>& first, int, std::vector<uint64_t>& out, std::string&) {
            out = first[1] == 1 ? std::vector<uint64_t>{512, 512} : std::vector<uint64_t>{2048, 2048};
            return true;
        };
        basalt::model::SplitSpec settled = base;
        err.clear();
        const bool ok = reconcile_adapter_cuts(cards, base, settled, settling_cost, err);
        const auto final_cut = basalt::model::split_cut(cards, settled);
        std::vector<uint64_t> repriced;
        settling_cost(final_cut.first, 3, repriced, err);
        check(ok && final_cut.error.empty() && settled.fixed[0] == base.fixed[0] + repriced[0] &&
                  settled.fixed[1] == base.fixed[1] + repriced[1],
              "a settling adapter cut keeps charges matching its final layer ranges");
    }
    return fail ? 1 : 0;
}
