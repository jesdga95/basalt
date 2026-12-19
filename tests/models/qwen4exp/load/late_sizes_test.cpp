// tests/models/qwen4exp/load/late_sizes_test.cpp - the sizes the start allocates after its expert cache, and the cache's
// segments, computed from the geometry and the flags alone (late_bytes.hpp, ExpertCache::segments,
// conversation_checkpoint_bytes): each equals what the allocator it stands for lays out (host only, no pack file).
#include "basalt/core/expert_cache.hpp"
#include "basalt/core/ram_load.hpp"
#include "basalt/models/qwen4exp/decode/conversation_snapshot.hpp"
#include "basalt/models/qwen4exp/decode/kv_arena.hpp"
#include "basalt/models/qwen4exp/decode/layer.hpp"
#include "basalt/models/qwen4exp/decode/mtp.hpp"
#include "basalt/models/qwen4exp/decode/session.hpp"
#include "basalt/models/qwen4exp/decode/verify.hpp"
#include "basalt/models/qwen4exp/kernels/kv_q8.hpp"
#include "models/qwen4exp/load/late_bytes.hpp"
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
    check(V::fold_rule(g, true, 4, true, true, true, false), "the fold's rule: two or more slots on one card, MTP alone, text");
    check(!V::fold_rule(g, true, 1, true, true, true, false) && !V::fold_rule(g, true, 4, false, true, true, false) &&
              !V::fold_rule(g, true, 4, true, false, true, false) && !V::fold_rule(g, true, 4, true, true, false, false) &&
              !V::fold_rule(g, true, 4, true, true, true, true) && !V::fold_rule(g, false, 4, true, true, true, false),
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
    if (failures) std::printf("%d failure(s)\n", failures);
    return failures ? 1 : 0;
}
