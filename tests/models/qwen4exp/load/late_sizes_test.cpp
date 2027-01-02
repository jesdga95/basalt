// tests/models/qwen4exp/load/late_sizes_test.cpp - the sizes the start allocates after its expert cache, and the cache's
// segments, computed from the geometry and the flags alone (late_bytes.hpp, ExpertCache::segments,
// conversation_checkpoint_bytes): each equals what the allocator it stands for lays out (host only, no pack file).
#include "basalt/core/expert_cache.hpp"
#include "basalt/core/ram_load.hpp"
#include "basalt/kernels/cpu/expert_layout.hpp"
#include "basalt/models/qwen4exp/options.hpp"
#include "basalt/models/qwen4exp/decode/conversation_snapshot.hpp"
#include "basalt/models/qwen4exp/decode/kv_arena.hpp"
#include "basalt/models/qwen4exp/decode/layer.hpp"
#include "basalt/models/qwen4exp/decode/mtp.hpp"
#include "basalt/models/qwen4exp/decode/session.hpp"
#include "basalt/models/qwen4exp/decode/verify.hpp"
#include "basalt/models/qwen4exp/kernels/kv_q8.hpp"
#include "models/qwen4exp/cli/options.hpp"
#include "models/qwen4exp/load/elastic_plan.hpp"
#include "models/qwen4exp/load/window_rows.hpp"
#include "models/qwen4exp/load/late_bytes.hpp"
#include "models/qwen4exp/load/split.hpp"
#include "models/qwen4exp/load/tensor_budget.hpp"
#include "models/qwen4exp/meta.hpp"
#include "models/qwen4exp/serve/pool_floor_room.hpp"
#include "models/qwen4exp/serve/runtime_figures.hpp"

#include <cstdio>
#include <map>
#include <string>

using namespace basalt;
using namespace basalt::models::qwen4exp;

static int failures = 0;
static void check(bool ok, const char* what) {
    std::printf("%s   %s\n", ok ? "ok" : "FAIL", what);
    if (!ok) ++failures;
}

struct Meta {
    std::map<std::string, MetaValue> m;
    const MetaValue* get(const char* k) const {
        const auto it = m.find(k);
        return it == m.end() ? nullptr : &it->second;
    }
    Meta& u(const char* k, uint64_t v) {
        MetaValue x;
        x.u = v;
        m[k] = x;
        return *this;
    }
    Meta& arr(const char* k, std::initializer_list<uint64_t> vs) {
        MetaValue x;
        x.type = MetaType::ARRAY;
        for (uint64_t v : vs) {
            MetaValue e;
            e.u = v;
            x.items.push_back(e);
        }
        m[k] = x;
        return *this;
    }
};

// Qwen4-35B-A3B's widths
static Meta a3b() {
    Meta m;
    m.u("qwen4exp.block_count", 40).u("qwen4exp.embedding_length", 2048).u("qwen4exp.attention.head_count", 16)
        .u("qwen4exp.ssm.time_step_rank", 32).u("qwen4exp.attention.indexer.key_length", 128)
        .u("qwen4exp.expert_feed_forward_length", 512).u("qwen4exp.expert_shared_feed_forward_length", 512)
        .u("qwen4exp.expert_count", 256).u("qwen4exp.expert_used_count", 8).u("qwen4exp.hyper_connection.low_rank", 256);
    m.arr("qwen4exp.ple.layers", {1}).u("qwen4exp.embedding_length_per_layer_input", 128);
    return m;
}

// The segments' rules the cache applies to its own lists (seg_start_below, slots_after_shrink), written out by hand.
static int64_t start_below_ref(const core::ExpertCache::Segments& s, int64_t pos, int64_t mapped) {
    int64_t best = -1;
    for (int64_t i = 0; i < mapped && i < (int64_t) s.off.size(); ++i)
        if (s.off[(size_t) i] < pos) best = s.off[(size_t) i];
    return best;
}
static int64_t kept_ref(const core::ExpertCache::Segments& s, int64_t keep_bytes, int64_t mapped) {
    int64_t keep = 0;
    while (keep < (int64_t) s.off.size() && s.off[(size_t) keep] < keep_bytes) ++keep;
    if (s.off.empty() || keep >= mapped) return -1;
    return keep > 0 ? s.off[(size_t) keep - 1] + s.size[(size_t) keep - 1] : 0;
}

int main() {
    constexpr uint64_t gran = 2ull << 20, GiB = 1ull << 30;

    // ---- the segments: 1 GiB ones up to the elastic tail, granules over it, every byte once, in order
    const uint64_t want = 17ull * GiB + (3ull << 20) + 5;
    const core::ExpertCache::Segments sg = core::ExpertCache::segments(want, 0, (int64_t) (5 * GiB + (7ull << 20)), gran);
    check(sg.total == (want + gran - 1) / gran * gran, "the arena is the request in whole granules");
    check(sg.head_end == (int64_t) (sg.total - (5 * GiB + (6ull << 20))), "the tail is whole granules of the elastic bytes");
    bool contiguous = !sg.off.empty() && sg.off[0] == 0, sizes = true;
    for (size_t i = 0; i < sg.off.size(); ++i) {
        if (i + 1 < sg.off.size() && sg.off[i] + sg.size[i] != sg.off[i + 1]) contiguous = false;
        const bool head = sg.off[i] < sg.head_end;
        if (head && sg.size[i] > (int64_t) GiB) sizes = false;
        if (!head && sg.size[i] != (int64_t) gran) sizes = false;
    }
    check(contiguous && sg.off.back() + sg.size.back() == (int64_t) sg.total, "the segments cover the arena once, in order");
    check(sizes && sg.size[0] == (int64_t) GiB, "1 GiB segments before the tail, granules over it");
    const core::ExpertCache::Segments un = core::ExpertCache::segments(want, 64ll << 20, 0, gran);
    check(un.head_end == 0 && un.size[0] == (64ll << 20), "--vram-elastic: uniform segments of the asked size");

    bool rules = true;
    const int64_t n = (int64_t) sg.off.size();
    for (int64_t mapped : {n, n - 3, (int64_t) 1})
        for (int64_t pos = -1; pos < (int64_t) sg.total + (int64_t) GiB; pos += 7919 * 1024 + 13)
            if (sg.start_below(pos, mapped) != start_below_ref(sg, pos, mapped) ||
                sg.kept_after_shrink(pos, mapped) != kept_ref(sg, pos, mapped))
                rules = false;
    check(rules, "start_below and kept_after_shrink follow the cache's own rules");

    // the cut --gpu-plan takes for a loan's floor slots: the lowest start that keeps them, as the start's lowest_cut
    const uint64_t slot = 1855744;   // an NVFP4 A3B blob at its 256-byte stride
    const int64_t slots = (int64_t) (sg.total / slot);
    const models::qwen4exp::serve::CacheTail tail{(int64_t) sg.total, [&](int64_t pos) { return sg.start_below(pos, n); },
                                [&](int64_t keep) {
                                    const int64_t kept = sg.kept_after_shrink(keep, n);
                                    return kept < 0 ? slots : kept / (int64_t) slot;
                                }};
    bool cuts = true;
    for (int64_t floor : {(int64_t) 0, (int64_t) 314, (int64_t) 6000, slots - 3, slots}) {
        int64_t ref = (int64_t) sg.total;
        for (int64_t i = n - 1; i >= 0; --i) {   // the lowest start from which every start above leaves the floor
            if (sg.off[(size_t) i] / (int64_t) slot < floor) break;
            ref = sg.off[(size_t) i];
        }
        if (models::qwen4exp::serve::lowest_cut(tail, floor) != ref) cuts = false;
    }
    check(cuts, "the lowest cut that leaves a loan's slots");

    // ---- the checkpoint spare: the geometry's count equals the one read from a session laid out by the start's carve
    core::ModelGeometry g;
    check(geometry_from_meta(a3b(), g).empty(), "the A3B geometry");
    select_shape(g);
    bool same = true;
    for (const auto& [lo, hi] : std::initializer_list<std::pair<int64_t, int64_t>>{{0, 40}, {0, 22}, {22, 40}, {5, 31}}) {
        core::SessionState s;
        core::prompt_session_carve(g, 32768, g.n_expert_used, reinterpret_cast<void*>(uint64_t{1} << 20), s, lo, hi);
        if (core::conversation_checkpoint_bytes(g, lo, hi) != core::conversation_checkpoint_bytes(s, g) ||
            core::conversation_checkpoint_bytes(g, lo, hi) == 0)
            same = false;
        delete[] s.qsa_states;
    }
    check(same, "conversation_checkpoint_bytes(g, lo, hi) is the carved session's");

    // ---- the late terms: what the start holds at its floor counts the batch graphs as taken, within the budget
    generate::LateAsk la;
    la.g = &g;
    la.n_vocab = 248320;
    la.k = g.n_expert_used;
    la.max_cells = 32768;
    la.serve = true;
    la.slot0_is_solo = true;
    la.prompt_reads = true;
    {
        core::NativeHead::Form head;
        head.i8 = true;
        auto solo = la;
        solo.head = &head;
        solo.solo = true;
        const auto saved = [&](int rows, int64_t cells) {
            solo.max_cells = cells;
            return core::Verifier::arena_bytes(g, &head, la.n_vocab, la.k, cells, rows) -
                   generate::late_bytes(solo, rows, 0, false).windows;
        };
        // A3B: 34 chunks per head, each with a vector, maximum and sum, plus the row pad.
        constexpr uint64_t scratch = (34 * 16 * (256 + 2) + 64) * sizeof(float);
        for (int rows : {8, 12, 16, 24, 32})
            check(saved(rows, 66661) == rows * scratch, "solo int8 logits cover scores and attention");
        const uint64_t scores = (8 * (524288 / 4 + 2) * sizeof(float) + 255) & ~255ull;
        check(saved(8, 524288) == 8 * la.n_vocab * sizeof(float) - scores,
              "scores and attention stay disjoint when their sum exceeds the logits");
        check(saved(8, 1048576) == 0, "scores alone can exceed the logits");
        head.i8 = false;
        head.vproxy_bytes = 1;
        check(saved(8, 66661) == 0, "screened Q6_K keeps separate attention scratch");
    }
    {
        kernels::cpu::NativeFmt f;
        std::string err;
        check(kernels::cpu::native_fmt(GGML_TYPE_NVFP4, GGML_TYPE_NVFP4, g.n_embd, g.n_ff, f, err), "NVFP4 expert layout");
        kernels::cpu::ExpertLayout layout;
        layout.native = true;
        layout.n_layers = g.n_layers;
        layout.n_expert = g.n_expert;
        layout.max_blob = f.bytes;
        layout.fmt.assign((size_t) g.n_layers, f);
        Options o;
        o.serve = true;
        o.batch = 1;
        auto solo = la;
        solo.solo = generate::solo_verify(o);
        o.kv_resident = 4096;
        check(!generate::solo_verify(o), "streamed windows keep host storage");
        o.kv_resident = 0;
        o.batch = 2;
        check(!generate::solo_verify(o), "multiple slots keep host storage");
        o.batch = 1;
        o.gpus.mode = program::GpuMode::Peer;
        check(!generate::solo_verify(o), "peer windows keep host storage");
        const auto bytes = [&](int rows) {
            return core::Verifier::arena_bytes(g, nullptr, la.n_vocab, la.k, la.max_cells, rows, true);
        };
        {
            kernels::cpu::ExpertLayoutScope scope(layout);
            for (int rows : {2, 8, 32, 33, 256}) {
                const uint64_t saved = rows <= 32 ? ((48 * f.bytes + 255) & ~255ull) + rows * la.k * g.n_embd * 4 : 0;
                check(generate::window_bytes(la, rows) == bytes(rows) + saved && bytes(rows) % 256 == 0 &&
                          generate::late_bytes(solo, rows, 0, false).windows == bytes(rows),
                      "only a complete device window drops staging and hit rows");
            }
            check(!generate::late_bytes(solo, 0, 0, false).windows, "no arena for zero rows");
            o.gpus.mode = program::GpuMode::One;
            o.expert_cache = -1;
            check(generate::dflash_series(o, g, 8), "automatic single-slot DFlash can take a full series");
            o.spec_given = true;
            check(!generate::dflash_series(o, g, 8), "explicit width is respected");
            o.dflash2 = "pack";
            const auto sized_window = [&](int spec, uint64_t vram, int block = 8) {
                Options r = o;
                r.spec = spec;
                basalt::models::qwen4exp::cli::normalize_speculation_options(r);
                generate::size_dflash_window(r, g, block, 18 * GiB, vram);
                return r;
            };
            for (int spec : {16, 24, 32}) {
                const auto partial = sized_window(spec, 16 * GiB);
                check(partial.elastic_series_rows == spec && partial.spec == 8 && partial.mtp_max_t == 8,
                      "only the requested series grows beyond a block when experts spill");
                const auto full = sized_window(spec, 32 * GiB);
                check(generate::auto_window_rows(1, full.spec, la.k, false, false, 30 * GiB, 18 * GiB, bytes) ==
                          std::min(spec + 2, 32), "resident windows retain the static lookup bonus");
            }
            for (int spec : {8, 12, 14, 22, 30})
                check(!sized_window(spec, 16 * GiB).elastic_series_rows, "lookup bonus never selects a series");
            check(!sized_window(16, 16 * GiB, 4).elastic_series_rows, "series needs eight-row blocks");
            o.expert_cache = 6000;
            check(!sized_window(24, 16 * GiB).elastic_series_rows, "fixed cache never lends to series");
            o.spec_given = false;
            check(!generate::dflash_series(o, g, 8), "fixed cache keeps its original arena");
            o.expert_cache = -1;
            solo.window_slots = 1;
            const auto narrow = generate::late_bytes(solo, 8, 0, false);
            solo.series_bytes = generate::series_bytes(solo, 8);
            const auto wide = generate::late_bytes(solo, generate::kDflashSeriesRows, 0, false);
            check(wide.windows > narrow.windows && wide.held() == narrow.held() &&
                      wide.solo_graphs >= models::qwen4exp::serve::kSoloGraphBytes + core::Verifier::kBatchGraphBytes,
                  "series preserves the cache budget and leaves room for the new graph");
            check(!generate::series_bytes(solo, 4), "other draft widths stay narrow");
            check(core::Verifier::arena_bytes(g, nullptr, la.n_vocab, 9, la.max_cells, 29, true) ==
                      core::Verifier::arena_bytes(g, nullptr, la.n_vocab, 9, la.max_cells, 29),
                  "a window over the device plan entry limit keeps host storage");
        }
        layout.fmt.back().d_type = GGML_TYPE_Q5_K;
        kernels::cpu::ExpertLayoutScope mixed(layout);
        check(generate::window_bytes(la, 8) == bytes(8), "one non-NVFP4 layer keeps the host path");
        check(!generate::dflash_series(o, g, 8), "mixed layouts keep ordinary windows");
        o.spec_given = true;
        o.spec = 16;
        basalt::models::qwen4exp::cli::normalize_speculation_options(o);
        generate::size_dflash_window(o, g, 8, 18 * GiB, 16 * GiB);
        check(!o.elastic_series_rows && o.spec == 18, "mixed experts keep the upstream lookup width");
    }
    la.window_slots = 4;
    la.checkpoint_layers = g.n_layers;
    la.draft_bind = 3ull << 20;
    la.pinned = 40 * GiB;
    const uint64_t budget = generate::batch_graph_budget(32, 1ll << 40, true);
    const generate::LateBytes sized = generate::late_bytes(la, 32, budget, false), held = generate::late_bytes(la, 32, budget, true);
    check(budget == 32ull * (22ull << 20), "the graph budget: 22 MiB for each of 32 rows' counts");
    check(sized.batch_graphs == budget && held.batch_graphs == 32 * models::qwen4exp::serve::kBatchGraphBytes, "sized at the budget, held as taken");
    check(sized.windows == generate::window_bytes(la, 32) && sized.windows > 0, "the windows' buffers at the rows");
    check(sized.checkpoint == core::conversation_checkpoint_bytes(g, 0, g.n_layers) + core::kRunningHeadBytes, "the spare running state");
    check(sized.pin_map == core::pin_mapping_bytes(la.pinned), "the locked memory's mapping");
    check(generate::batch_graph_budget(32, 1ll << 40, false) == 0, "no batch windows, no graph budget");
    la.peer_prompt = 5ull << 20;
    check(generate::late_bytes(la, 32, budget, false).held() == sized.held() + la.peer_prompt,
          "the peer prompt's main-card allocation is reserved before the cache");
    // ---- the GDN fold's pending rows: counted only where its rule holds
    using V = core::Verifier;
    check(V::fold_rule(g, true, 4, true, true, true, false, 8), "the fold's rule: two or more slots on one card, MTP alone, text");
    check(!V::fold_rule(g, true, 4, true, true, true, false, 9) &&
              !V::fold_rule(g, true, 1, true, true, true, false, 8) && !V::fold_rule(g, true, 4, false, true, true, false, 8) &&
              !V::fold_rule(g, true, 4, true, false, true, false, 8) && !V::fold_rule(g, true, 4, true, true, false, false, 8) &&
              !V::fold_rule(g, true, 4, true, true, true, true, 8) && !V::fold_rule(g, false, 4, true, true, true, false, 8),
          "no fold with one slot, a layer split, slots taking turns, a block drafter, image input or no server");
    la.gdn_fold = true;
    const uint64_t fold_rows = V::slots_arena_bytes(g, la.k, 4, 32, true) - V::slots_arena_bytes(g, la.k, 4, 32, false);
    check(fold_rows > 0 && generate::window_bytes(la, 32) == sized.windows + fold_rows,
          "the fold's pending rows in the windows' bytes");
    la.gdn_fold = false;

    // ---- what a batch start without the elastic KV's tail leaves out of its cache for the slots' first use
    const uint64_t counts = (uint64_t) core::Verifier::batch_graph_count(32), per = 8ull << 20;
    check(generate::batch_first_bytes(true, 32, 0, 1, 10ull << 20, gran) == 0, "one slot: nothing for later slots");
    check(generate::batch_first_bytes(true, 32, 0, 4, 0, gran) == counts * per, "no graph budget: every count's graphs");
    check(generate::batch_first_bytes(true, 32, 5ull << 20, 4, 0, gran) == counts * per - (5ull << 20), "the graphs past the budget");
    check(generate::batch_first_bytes(true, 32, counts * per, 4, 0, gran) == 0, "a budget that covers them leaves nothing");
    check(generate::batch_first_bytes(false, 32, 0, 4, 0, gran) == 0, "no slot windows, no graphs");
    check(generate::batch_first_bytes(false, 32, 0, 4, (10ull << 20) + 1, gran) == 3 * (12ull << 20),
          "the other slots' block-drafter rings, in whole granules");

    // A graph budget below the floor is topped up on first use. Above it only
    // the excess can go back to the expert cache. The extra ring is charged once.
    {
        constexpr uint64_t mib = 1ull << 20;
        auto tp = la;
        tp.window_slots = 2;
        const auto bare = generate::late_bytes(tp, 16, 0, false);
        const uint64_t base = bare.held() + bare.first;
        const auto runtime = [&](uint64_t graphs, int64_t room) {
            return generate::tensor_runtime_bytes(tp, 16, graphs, 2, 10 * mib + 1, gran, room);
        };
        const uint64_t floor = base + (128 + 12) * mib;
        check(runtime(0, 0) == floor && runtime(64 * mib, 0) == floor, "TP: top up graphs and round the ring once");
        constexpr uint64_t raw = 884752ull * 10240, aligned = 884992ull * 10240;
        const uint64_t room = floor + 30 * mib;
        const uint64_t available = aligned + room;
        const uint64_t capture = generate::batch_graph_budget(16, (int64_t) (available - raw - base + bare.pin_map), true);
        check(runtime(capture, room) == room, "TP: refund only the cache shortfall");
        check(runtime(capture, 0) == floor, "TP: keep the graph floor even when the cache does not fit");
        check(runtime(capture, 1ll << 40) == base + capture + 12 * mib, "TP: retain the full capture budget with room");
        check(generate::tensor_slots(available, 0, 0, floor, 884752, 10240) == 10240 &&
              generate::tensor_slots(available, 0, 0, runtime(capture, room), 884752, 10240) == 10239,
              "TP: the refunded graph budget leaves aligned slots but not the last cache page");
        check(generate::tensor_runtime_bytes(tp, 16, 0, 1, 10 * mib, gran, 0) == base, "TP: no extra ring for one slot");
    }

    // ---- KV streaming's page-locked copies and the drafter's stores: the bytes the start's allocators take
    core::qsa_set_kv_int8(true);
    core::qsa_set_kv_resident(65536);
    const int64_t I = std::max<int64_t>(g.qsa_interval, 1);
    check(core::session_host_bytes(g, 262144) == (uint64_t) (g.n_layers / I) * core::qsa_state_host_bytes(g, 262144) &&
              core::qsa_state_host_bytes(g, 262144) > 0, "a streamed session pins every QSA layer's K/V");
    check(core::session_host_bytes(g, 65536) == 0, "a context the resident cells hold pins nothing");
    check(core::session_host_bytes(g, 262144, 0, 22) == (uint64_t) (22 / I) * core::qsa_state_host_bytes(g, 262144),
          "a layer range pins its own QSA layers");
    core::qsa_set_kv_resident(32768);
    const int64_t million = 1048576;
    const uint64_t first = core::session_host_bytes(g, million, 0, 22);
    const uint64_t second = core::session_host_bytes(g, million, 22, g.n_layers);
    check(first && second && 2 * (first + second) == 2 * core::session_host_bytes(g, million),
          "two streamed slots on a layer split pin the same K/V as on one card");
    core::qsa_set_kv_resident(65536);
    const uint64_t mg = core::KvArena::map_granularity();
    bool stores = true;
    for (const int64_t ctx : {(int64_t) 32768, (int64_t) 262144}) {
        const auto whole = [&](int64_t cells) {
            const core::MtpDrafter::StoreLayout l = core::MtpDrafter::store_layout(g, ctx, cells, 8, 32768);
            return (l.page_bytes * (uint64_t) l.pages + mg - 1) / mg * mg;
        };
        const bool view = core::MtpDrafter::view_stores_possible(ctx, 32768, 4);
        const uint64_t slot = view ? core::MtpDrafter::store_floor_bytes(g, ctx, ctx, 8, 32768, mg, ctx, true) : whole(ctx);
        if (core::MtpDrafter::stores_bytes(g, ctx, ctx, 4, 8, 32768) != 4 * slot + whole(-1) || whole(ctx) == 0) stores = false;
        if (core::MtpDrafter::stores_bytes(g, ctx, ctx, 0, 8, 32768) != 0) stores = false;
    }
    check(stores, "the draft stores: every page of each slot's ring and the main sequence's");
    const auto view_l = core::MtpDrafter::store_layout(g, 32768, 32768, 8, 0);
    const uint64_t code = (uint64_t) g.n_head_kv * g.head_dim * view_l.page_cells;
    const uint64_t scale = code / basalt::kernels::KV_Q8_GROUP * 2;
    const auto arr = [&](uint64_t pb, int64_t cells) {
        return core::KvArena::array_bytes(pb, 0, view_l.pages, view_l.page_cells, view_l.ahead, gran, cells);
    };
    for (const int64_t cells : {0, 1, 8192, 32768})
        check(core::MtpDrafter::store_floor_bytes(g, 32768, 32768, 8, 0, gran, cells, true) ==
                  2 * (arr(code, cells) + arr(scale, cells)), "in-place draft slot floor counts each lazy code and scale array");
    check(core::MtpDrafter::host_bytes(g, 262144, 8, 32768, 4) > 0 && core::MtpDrafter::host_bytes(g, 32768, 8, 32768, 4) == 0,
          "the drafter's K/V copy is pinned only when its window is a ring");
    core::qsa_set_kv_resident(0);
    check(core::session_host_bytes(g, 262144) == 0, "without --kv-resident the target pins no K/V");
    for (const int stores : {0, 4}) {
        const uint64_t host = core::MtpDrafter::host_bytes(g, 262144, 8, 8192, stores);
        const uint64_t whole = core::MtpDrafter::working_bytes(g, g.n_expert_used, 262144, 8, 0, stores);
        const uint64_t window = core::MtpDrafter::working_bytes(g, g.n_expert_used, 262144, 8, 8192, stores);
        check(host > 0 && window < whole, "a finite draft window bounds its working K/V independently of the target");
        core::qsa_set_kv_resident(65536);
        check(host == core::MtpDrafter::host_bytes(g, 262144, 8, 8192, stores) &&
                  window == core::MtpDrafter::working_bytes(g, g.n_expert_used, 262144, 8, 8192, stores),
              "a target residency setting does not change the draft ring");
        core::qsa_set_kv_resident(0);
        check(core::MtpDrafter::host_bytes(g, 262144, 8, 0, stores) == 0 &&
                  core::MtpDrafter::host_bytes(g, 262144, 8, 262143, stores) == 0,
              "an unbounded or full-context draft window does not pin a copy");
    }
    check(core::MtpDrafter::working_floor_bytes(g, 262144, 8, 8192, gran, 65536) == 0 &&
              core::MtpDrafter::working_floor_bytes(g, 262144, 8, 0, gran, 65536) > 0 &&
              core::MtpDrafter::working_floor_bytes(g, 262144, 8, 262143, gran, 65536) > 0,
          "the elastic KV floor counts a whole draft state but not a resident ring");
    core::qsa_set_kv_int8(false);
    core::qsa_set_kv_fp4(true);
    check(core::qsa_state_bytes(g, 262144, false, 8192, false) < core::qsa_state_bytes(g, 262144, false, -1, false) &&
              core::MtpDrafter::host_bytes(g, 262144, 8, 8192, 0) > 0,
          "NVFP4 draft K/V allocates a smaller GPU ring without target streaming");
    core::qsa_set_kv_fp4(false);

    // Elastic MTP drafter accounting (elastic_plan.hpp): startup maps only main_store when batch > 0 (slot stores
    // stay 0 until admission), while full-context and unbacked sizing include both main_store and slot stores.
    {
        core::qsa_set_kv_int8(true);
        core::qsa_set_kv_resident(24576);
        const int64_t want = 65536, floor = 4096;
        const int spec = 8;
        const uint64_t gran_mtp = core::KvArena::map_granularity();

        // The cut must see the resident window before assigning the layers, even at a small floor.
        // A stage with no QSA layer still keeps one state. Session sizing rounds the range once.
        for (int end : {1, (int) g.n_layers / 2}) {
            model::GpuCards cards;
            cards.cards.resize(2);
            cards.diag_cut = end;
            model::SplitSpec cut;
            cut.fixed.assign(2, 0);
            cut.layer.assign((size_t) g.n_layers, 0);
            cut.room.assign(2, GiB * 8);
            const auto kv = engine_local::add_split_sessions(cut, cards, g, g.n_expert_used, want, floor);
            const auto fit = model::split_cut(cards, cut);
            const uint64_t start = core::session_bytes(g, want, g.n_expert_used, 0, end, true) +
                                   core::session_kv_floor_bytes(g, want, 0, end, true, gran_mtp, floor);
            check(fit.error.empty() && fit.need[0] + 256 > start && fit.need[0] < start + 256 &&
                      kv.layer == cut.layer && kv.fixed == cut.fixed, "split and startup count the same resident state");
            cut.room[0] = start - gran;
            check(!model::split_cut(cards, cut).error.empty(), "split refuses a stage one page short of the resident window");
        }

        // 3-card split with a short GDN-only stage: add_split_sessions charges each stage's actual
        // QSA state count (1 minimum for a 0-QSA stage, no double-count on stages with QSA layers).
        {
            model::GpuCards cards;
            cards.cards.resize(3);
            cards.main_first = true;
            const uint64_t dense_l = 128ull << 20;
            const uint64_t stage0_start = core::session_bytes(g, want, g.n_expert_used, 0, 2, true) +
                                          core::session_kv_floor_bytes(g, want, 0, 2, true, gran_mtp, floor);
            model::SplitSpec cut;
            cut.fixed.assign(3, 0);
            cut.layer.assign((size_t) g.n_layers, dense_l);
            cut.room = {stage0_start + 2 * dense_l + 4096, GiB * 4, GiB * 8};
            const auto kv = engine_local::add_split_sessions(cut, cards, g, g.n_expert_used, want, floor);
            const auto fit = model::split_cut(cards, cut);
            check(fit.error.empty() && fit.first.size() == 3 && fit.need.size() == 3 &&
                      fit.first[1] / g.qsa_interval == 0 && kv.fixed == cut.fixed,
                  "3-card streamed split with a 0-QSA stage converges cleanly");
            if (fit.error.empty() && fit.need.size() == 3) {
                for (size_t i = 0; i < fit.first.size(); ++i) {
                    const int lo = fit.first[i];
                    const int hi = i + 1 < fit.first.size() ? fit.first[i + 1] : (int) g.n_layers;
                    const uint64_t expect = (uint64_t) (hi - lo) * dense_l +
                                            core::session_bytes(g, want, g.n_expert_used, lo, hi, true) +
                                            core::session_kv_floor_bytes(g, want, lo, hi, true, gran_mtp, floor);
                    check(fit.need[i] + 256 > expect && fit.need[i] < expect + 256,
                          "3-card streamed split matches each stage's startup resident state");
                }
            }
        }

        // An extra slot costs no pages at startup. The entire slot must still fit in the reclaimable tail.
        const uint64_t extra = core::session_kv_floor_bytes(g, want, 0, g.n_layers, false, gran_mtp, want);
        const uint64_t startup = core::session_bytes(g, want, g.n_expert_used, 0, g.n_layers, true) +
                                 core::session_kv_floor_bytes(g, want, 0, g.n_layers, true, gran_mtp, floor);
        for (const int window : {0, 8192}) {
            const uint64_t main_base = core::MtpDrafter::store_floor_bytes(g, want, -1, spec, window, gran_mtp, floor);
            const uint64_t main_full = core::MtpDrafter::store_floor_bytes(g, want, -1, spec, window, gran_mtp, want);
            if (window > 0)
                check(main_full < core::MtpDrafter::store_floor_bytes(g, want, -1, spec, 0, gran_mtp, want),
                      "a finite window bounds the main draft store");
            for (const int batch : {1, 4, 8}) {
                Options o;
                o.serve = true;
                o.batch = batch;
                o.mtp_window = window;
                o.kv_resident = 24576;
                const bool view = core::MtpDrafter::view_stores_possible(want, window, batch);
                if (window > 0 || batch == 1) check(!view, "ringed and single-slot stores cannot use views");
                const uint64_t slot = core::MtpDrafter::store_floor_bytes(g, want, want, spec, window, gran_mtp, want, view);
                model::CardMemory with_mtp, no_mtp;
                const uint64_t u_mtp = generate::size_sessions(with_mtp, o, g, &g, spec, want, floor, batch - 1);
                const uint64_t u_none = generate::size_sessions(no_mtp, o, g, nullptr, spec, want, floor, batch - 1);
                check(no_mtp.kv == startup && no_mtp.kv + u_none == no_mtp.kv_full + (batch - 1) * extra,
                      "idle target slots start empty and can grow to full context");
                const generate::SessionPages pages{o, g, &g, spec, want, 0, g.n_layers};
                const uint64_t target = core::session_kv_floor_bytes(g, want, 0, g.n_layers, true, gran_mtp, floor);
                check(pages.bytes(generate::SessionPages::Startup, floor) == target + main_base &&
                          pages.bytes(generate::SessionPages::Extra, want) == extra + slot,
                      "only the main draft store is mapped before admission");
                check(with_mtp.kv == no_mtp.kv + main_base && with_mtp.kv_full == no_mtp.kv_full + slot + main_full,
                      "one full conversation accounts for the main and first draft stores");
                check(u_mtp - u_none == batch * slot + main_full - main_base,
                      "the draft tail includes every slot and the unmapped part of the main store");
            }
        }

        // batch == 0 (solo elastic MTP working state): unbounded working state omits K/V pools from fixed workspace
        // and prices them in c.kv / c.kv_full without double-counting; a finite window keeps the ring fixed.
        {
            Options o;
            o.serve = true;
            o.batch = 0;
            o.mtp_window = 0;
            o.kv_resident = 24576;
            const uint64_t work_eager = generate::mtp_working_bytes(g, g.n_expert_used, want, spec, 0, 0, 0);
            const uint64_t work_elastic = generate::mtp_working_bytes(g, g.n_expert_used, want, spec, 0, 0, floor);
            const uint64_t wf_base = core::MtpDrafter::working_floor_bytes(g, want, spec, 0, gran_mtp, floor);
            const uint64_t wf_full = core::MtpDrafter::working_floor_bytes(g, want, spec, 0, gran_mtp, want);
            check(work_elastic < work_eager && wf_base > 0 && wf_full > wf_base,
                  "solo elastic unbounded MTP drops working K/V pools from fixed workspace");
            model::CardMemory with_mtp, no_mtp;
            const uint64_t u_mtp = generate::size_sessions(with_mtp, o, g, &g, spec, want, floor, 0);
            const uint64_t u_none = generate::size_sessions(no_mtp, o, g, nullptr, spec, want, floor, 0);
            check(with_mtp.kv == no_mtp.kv + wf_base && with_mtp.kv_full == no_mtp.kv_full + wf_full,
                  "solo elastic unbounded MTP charges working_floor_bytes at startup and full context");
            check(u_mtp - u_none == wf_full - wf_base,
                  "solo elastic unbounded MTP unbacked tail equals working_floor_bytes(want) - working_floor_bytes(base)");

            o.mtp_window = 8192;
            const uint64_t u_ring = generate::size_sessions(with_mtp, o, g, &g, spec, want, floor, 0);
            check(generate::mtp_working_bytes(g, g.n_expert_used, want, spec, 8192, 0, floor) ==
                      generate::mtp_working_bytes(g, g.n_expert_used, want, spec, 8192, 0, 0) &&
                      with_mtp.kv == no_mtp.kv && with_mtp.kv_full == no_mtp.kv_full && u_ring == u_none,
                  "solo elastic ringed MTP keeps its ring in fixed workspace with zero elastic draft bytes");
        }

        // Non-batchable split K/V floor order (K8V4): batching is disabled before choosing kElasticKvBase vs
        // kElasticKvBaseBatch, matching memory_plan and runtime sessions/layer_plan 1-to-1. Streamed FP16 now has
        // batch windows, so split streamed FP16 keeps batching and selects kElasticKvBaseBatch.
        {
            Options o;
            o.serve = true;
            o.batch = 2;
            o.kv = "k8v4";
            o.kv_resident = 0;
            Options planner_o = o;
            if (basalt::models::qwen4exp::cli::batch_slots_off_reason(planner_o.serve, planner_o.batch, false, true, planner_o.kv,
                                                                    (int) planner_o.kv_resident) != nullptr)
                planner_o.batch = 0;
            check(planner_o.batch == 0, "split k8v4 disables batching");
            const int64_t rt_32k = generate::elastic_kv_floor_cells(o, 32768, true, true);
            const int64_t pl_32k = generate::elastic_kv_floor_cells(planner_o, 32768, true, true);
            check(rt_32k == 0 && pl_32k == 0,
                  "split k8v4 at 32768 selects eager floor (0) in both runtime and planner");
            const int64_t rt_64k = generate::elastic_kv_floor_cells(o, 65536, true, true);
            const int64_t pl_64k = generate::elastic_kv_floor_cells(planner_o, 65536, true, true);
            check(rt_64k == core::kElasticKvBase && pl_64k == core::kElasticKvBase,
                  "split k8v4 at 65536 selects solo elastic floor (32768) in both runtime and planner");
            Options fp16_s = o;
            fp16_s.kv = "fp16";
            fp16_s.kv_resident = 24576;
            check(basalt::models::qwen4exp::cli::batch_slots_off_reason(fp16_s.serve, fp16_s.batch, false, true, fp16_s.kv,
                                                                        (int) fp16_s.kv_resident) == nullptr,
                  "split streamed fp16 keeps batching");
            check(generate::elastic_kv_floor_cells(fp16_s, 32768, true, true) == core::kElasticKvBaseBatch,
                  "split streamed fp16 keeps batch elastic floor (4096)");
            check(generate::elastic_kv_floor_cells(fp16_s, 32768, false, true) == core::kElasticKvBaseBatch,
                  "single-GPU streamed fp16 keeps batch elastic floor (4096)");
            Options split_int8 = fp16_s;
            split_int8.kv = "int8";
            check(generate::elastic_kv_floor_cells(split_int8, 32768, true, true) ==
                      core::kElasticKvBaseBatch,
                  "split streamed int8 keeps batch elastic floor (4096)");
            check(generate::elastic_kv_floor_cells(split_int8, 65536, false, false) == 0, "missing VMM forces eager KV");
            split_int8.kv_disk = "cache";
            split_int8.batch = 0;
            check(generate::elastic_kv_floor_cells(split_int8, 32768, false, true) == 0,
                  "solo disk KV at 32768 fits solo floor (0)");
            check(generate::elastic_kv_floor_cells(split_int8, 65536, false, true) == core::kElasticKvBase,
                  "solo disk KV past 32768 uses solo elastic floor (32768)");
            split_int8.batch = 1;
            check(generate::elastic_kv_floor_cells(split_int8, 65536, false, true) == core::kElasticKvBaseBatch,
                  "single-slot disk KV uses batch elastic floor (4096)");
            {
                core::qsa_set_kv_int8(true);
                core::qsa_set_kv_resident(20480);
                core::qsa_set_kv_disk_dir("cache");
                model::CardMemory disk_card{};
                const int64_t disk_ctx = 524288;
                const uint64_t gran_disk = core::KvArena::map_granularity();
                const int64_t disk_floor = generate::elastic_kv_floor_cells(split_int8, disk_ctx, false, true);
                const uint64_t disk_fixed = core::session_bytes(g, disk_ctx, g.n_expert_used, 0, g.n_layers, true);
                const uint64_t disk_floor_b =
                    core::session_kv_floor_bytes(g, disk_ctx, 0, g.n_layers, true, gran_disk, disk_floor);
                const uint64_t disk_full_b =
                    core::session_kv_floor_bytes(g, disk_ctx, 0, g.n_layers, true, gran_disk, disk_ctx);
                const uint64_t disk_tail =
                    generate::size_sessions(disk_card, split_int8, g, nullptr, 8, disk_ctx, disk_floor, 0);
                check(disk_floor == core::kElasticKvBaseBatch && disk_card.kv == disk_fixed + disk_floor_b &&
                          disk_card.kv_full == disk_fixed + disk_full_b && disk_tail == disk_full_b - disk_floor_b &&
                          disk_tail > 0,
                      "512K disk KV elastic size_sessions matches elastic floor/full/tail bytes");
                core::qsa_set_kv_disk_dir("");
            }
            split_int8.vram_elastic = true;
            check(generate::elastic_kv_floor_cells(split_int8, 65536, false, true) == 0,
                  "disk KV with --vram-elastic forces eager KV");
            split_int8.vram_elastic = false;
            split_int8.kv_disk.clear();
            split_int8.gpus.mode = program::GpuMode::Tensor;
            check(generate::elastic_kv_floor_cells(split_int8, 65536, false, true) == 0, "TP forces eager KV");
        }
        core::qsa_set_kv_resident(0);
        core::qsa_set_kv_int8(false);
    }
    if (failures) std::printf("%d failure(s)\n", failures);
    return failures ? 1 : 0;
}
