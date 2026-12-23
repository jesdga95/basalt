// tests/models/museglimmer/loop_slots_test.cpp - the looped adapter's per-visit KV slots in Muse Glimmer's layout and
// sizing (basalt/models/museglimmer/loop_hooks.hpp): the extra slots of the core (4 global + 12 window per extra pass),
// their cells in the pool's cell vectors, and the bytes one lane holds (design §6.1, §7).  Host only: no session and no
// device; the adapter holds its configuration alone.
#include "basalt/models/museglimmer/loop_hooks.hpp"

#include <algorithm>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <string>
#include <tuple>
#include <vector>

namespace {

int failures = 0;
void check(bool ok, const std::string& what) {
    if (!ok) {
        std::printf("FAIL %s\n", what.c_str());
        ++failures;
    }
}

// Muse Glimmer 1.5 30B (design §2): 52 layers, globals at l % 4 == 3, 32 query heads, 2 KV heads of 128, window 2048.
basalt::models::museglimmer::Geometry geometry() {
    basalt::models::museglimmer::Geometry g;
    g.n_layers = 52;
    g.n_embd = 6656;
    g.n_ff = 19968;
    g.n_head = 32;
    g.n_kv = 2;
    g.hd = 128;
    g.window = 2048;
    g.n_vocab = 202048;
    g.swa.assign((size_t) g.n_layers, true);
    for (int l = 0; l < g.n_layers; ++l) g.swa[(size_t) l] = l % 4 != 3;
    return g;
}

// A configuration-only adapter for `passes` passes over [lb, le) (no tables: the host-side sizing tests' adapter,
// model/loop/adapter.cpp).
bool adapter_for(int passes, int64_t lb, int64_t le, basalt::models::museglimmer::LoopAdapter& a, std::string& err) {
    basalt::model::loop::Checkpoint ck;
    basalt::model::loop::Config& c = ck.cfg;
    c.passes = passes;
    c.max_trained = passes;
    c.n_layers = 52;
    c.core_lb = lb;
    c.core_le = le;
    c.coda = 0;
    c.n_slots = 7;
    ck.gs.assign((size_t) std::max(passes - 1, 0), {});
    ck.gm.assign((size_t) std::max(passes - 1, 0), {});
    return a.upload(ck, err);
}

}  // namespace

int main() {
    using namespace basalt;
    using namespace basalt::models::museglimmer;
    const Geometry g = geometry();
    // ring_cells(g) (model.hpp): the window and a prompt chunk (kChunk = 2048), rounded to whole 96-cell tiles
    const uint64_t ring = (uint64_t) (((g.window + 2048 + 95) / 96) * 96);
    check(ring == 4128, "a window layer's ring is 4128 positions");
    const uint64_t kMiB = 1ull << 20, kGiB = 1ull << 30;
    const int64_t kContext = 262144;
    const auto cell = [&](KvType kv, bool window) {
        return (uint64_t) kv_cell_bytes(layer_kv(kv, window), g.n_kv, g.hd);
    };
    check(cell(KvType::N4, false) == 144 && cell(KvType::F16, true) == 512, "a global N4 cell is 144 B, a window F16 cell 512 B");

    // the default adapter: core [18, 34), T = 2, 3, 4
    for (int T = 2; T <= 4; ++T) {
        const std::string at = " (T=" + std::to_string(T) + ")";
        LoopAdapter a;
        std::string err;
        check(adapter_for(T, 18, 34, a, err), "the configuration-only adapter" + at + ": " + err);
        const model::loop::Config& c = a.config();
        check(c.passes == T && c.core_lb == 18 && c.core_le == 34 && c.on(), "the adapter's configuration" + at);

        // which stages run the core: any that holds all of [18, 34)
        check(loop_runs(&a, 0, 52) && loop_runs(&a, 18, 34) && loop_runs(&a, 0, 34) && loop_runs(&a, 18, 52),
              "stages holding the whole core run its extra passes" + at);
        check(!loop_runs(&a, 0, 18) && !loop_runs(&a, 34, 52) && !loop_runs(&a, 0, 17) && !loop_runs(&a, 35, 52),
              "stages on either side of the core do not" + at);
        check(!loop_runs(&a, 0, 20) && !loop_runs(&a, 20, 52) && !loop_runs(&a, 18, 30),
              "a stage that holds only part of the core does not" + at);
        check(!loop_runs(nullptr, 0, 52), "no adapter, no looped passes" + at);

        // the extra slots: (T - 1) per core layer, 4 global + 12 window
        const int64_t eg = 4 * (T - 1), ew = 12 * (T - 1);
        check(loop_extra_global(g, &a, 0, 52) == eg && loop_extra_window(g, &a, 0, 52) == ew, "the whole model's extra slots" + at);
        check(loop_extra_global(g, &a, 18, 34) == eg && loop_extra_window(g, &a, 18, 34) == ew, "the core stage's extra slots" + at);
        check(loop_extra_global(g, &a, 0, 34) == eg && loop_extra_window(g, &a, 18, 52) == ew, "a stage that overhangs the core" + at);
        check(loop_extra_global(g, &a, 0, 18) == 0 && loop_extra_window(g, &a, 0, 18) == 0 && loop_extra_global(g, &a, 34, 52) == 0 &&
                  loop_extra_window(g, &a, 34, 52) == 0,
              "stages without the core carry no extra slot" + at);
        check(loop_extra_global(g, &a, 0, 20) == 0 && loop_extra_window(g, &a, 0, 20) == 0,
              "a stage cutting the core carries none" + at);
        check(loop_extra_global(g, &a, 0, 52) == loop_extra_global(g, c, 0, 52) &&
                  loop_extra_window(g, &a, 0, 52) == loop_extra_window(g, c, 0, 52),
              "the config overloads agree" + at);
        check(loop_extra_global(g, nullptr, 0, 52) == 0 && loop_extra_window(g, nullptr, 0, 52) == 0,
              "no adapter: no extra slot" + at);

        // the slot map: base slots are the layers', pass p >= 1 of core layer l is n_layers + (p - 1) * 16 + (l - 18)
        const int64_t CL = c.core_len();
        check(CL == 16, "the core is 16 layers" + at);
        check(loop_slot(g, c, 25, 0) == 25 && loop_slot(g, c, 25, 1) == 52 + 7 && loop_slot(g, c, 25, 2) == 52 + CL + 7 &&
                  loop_slot(g, c, 18, 1) == 52 && loop_slot(g, c, 33, T - 1) == 52 + (int64_t) (T - 2) * CL + 15,
              "the slot formula" + at);
        check(loop_slot(g, c, 17, 1) == -1 && loop_slot(g, c, 34, 1) == -1 && loop_slot(g, c, -1, 0) == -1 &&
                  loop_slot(g, c, 52, 0) == -1 && loop_slot(g, c, 25, -1) == -1,
              "a visit outside the core or the model has no slot of its own" + at);

        const std::vector<LoopStep> steps = loop_steps(g, &a, 0, 52);
        check(steps.size() == (size_t) (52 + 16 * (T - 1)), "visits: 52 base and 16 per extra pass" + at);
        std::vector<int> used((size_t) (52 + 16 * (T - 1)), 0);
        int64_t base = 0, extra = 0;
        bool map_ok = true;
        for (const LoopStep& st : steps) {
            if (st.kv_slot < 0 || st.kv_slot >= (int64_t) used.size()) { map_ok = false; continue; }
            ++used[(size_t) st.kv_slot];
            if (st.pass == 0) {
                ++base;
                if (st.kv_slot != st.layer) map_ok = false;
            } else {
                ++extra;
                if (st.layer < 18 || st.layer >= 34) map_ok = false;
                if (st.kv_slot != 52 + (int64_t) (st.pass - 1) * CL + (st.layer - 18)) map_ok = false;
            }
        }
        check(map_ok && base == 52 && extra == 16 * (T - 1), "every visit's slot is its layer's formula's" + at);
        check(std::all_of(used.begin(), used.end(), [](int u) { return u == 1; }),
              "every slot of the model is written by exactly one visit per token" + at);

        // stages outside the core visit each layer once, on its own slot; a split either side of the core covers every slot
        const std::vector<LoopStep> pre = loop_steps(g, &a, 0, 18), post = loop_steps(g, &a, 34, 52);
        bool plain = pre.size() == 18 && post.size() == 18;
        for (const LoopStep& st : pre) plain = plain && st.pass == 0 && st.kv_slot == st.layer;
        for (const LoopStep& st : post) plain = plain && st.pass == 0 && st.kv_slot == st.layer;
        check(plain, "the stages either side of the core are the stock ones" + at);
        const std::vector<LoopStep> core = loop_steps(g, &a, 18, 34);
        check(core.size() == (size_t) (16 * T) && core.front().kv_slot == 18, "the core stage visits each core layer T times" + at);

        // the pool's cell vectors: the extras follow the base cells in slot order, each a K and a V cell of its layer's size
        std::vector<uint64_t> full, ring_cells_v;
        for (int l = 0; l < 52; ++l) {
            const bool w = g.swa[(size_t) l];
            std::vector<uint64_t>& to = w ? ring_cells_v : full;
            to.push_back(cell(KvType::N4, w));
            to.push_back(cell(KvType::N4, w));
        }
        const size_t full_base = full.size(), ring_base = ring_cells_v.size();
        check(full_base == 26 && ring_base == 78, "the base cells: 26 global and 78 window (13 + 39 layers' K and V)");
        loop_extra_cells(g, KvType::N4, &a, 0, 52, full, ring_cells_v);
        check(full.size() == full_base + (size_t) (2 * eg) && ring_cells_v.size() == ring_base + (size_t) (2 * ew),
              "the extras append a K and a V cell per extra slot" + at);
        size_t fi = full_base, ri = ring_base;
        bool order_ok = true;
        for (const LoopStep& st : steps) {
            if (st.pass == 0) continue;
            const bool w = g.swa[(size_t) st.layer];
            const uint64_t c0 = cell(KvType::N4, w);
            if (w) {
                if (ri + 1 >= ring_cells_v.size() || ring_cells_v[ri] != c0 || ring_cells_v[ri + 1] != c0) order_ok = false;
                ri += 2;
            } else {
                if (fi + 1 >= full.size() || full[fi] != c0 || full[fi + 1] != c0) order_ok = false;
                fi += 2;
            }
        }
        check(order_ok && fi == full.size() && ri == ring_cells_v.size(),
              "the appended cells follow the extra visits' slot order" + at);
        std::vector<uint64_t> f2, r2;
        loop_extra_cells(g, KvType::N4, &a, 0, 18, f2, r2);
        check(f2.empty() && r2.empty(), "a stage without the core appends no cell" + at);

        // the per-lane bytes (§7): (T - 1) * (4 * 288 B * 262144 + 12 * 1024 B * 4128)
        const uint64_t want = (uint64_t) (T - 1) * ((uint64_t) 4 * 288 * (uint64_t) kContext + (uint64_t) 12 * 1024 * ring);
        const uint64_t bytes = loop_extra_bytes(g, KvType::N4, &a, 0, 52, kContext);
        check(bytes == want, "the extra KV bytes of one lane" + at);
        check(bytes == loop_extra_bytes(g, KvType::N4, c, 0, 52, kContext), "the config overload gives the same bytes" + at);
        check(loop_extra_bytes(g, KvType::N4, &a, 0, 18, kContext) == 0, "a stage without the core holds no extra bytes" + at);
        if (T == 2) {
            const uint64_t global_b = 4 * 288 * (uint64_t) kContext, window_b = (uint64_t) 12 * 1024 * ring;
            check(global_b == 288 * kMiB && window_b == 50'724'864 &&
                      std::llround(1000.0 * (double) window_b / (double) kMiB) == 48375,
                  "T=2: 288 MiB of global slots and 50,724,864 B (48.375 MiB, the table's 48.4) of window rings per lane");
            check(bytes == 352'714'752 && bytes == global_b + window_b, "T=2: 336.375 MiB per lane, the table's 336 MiB");
            check(4 * bytes == 1'410'859'008 && std::llround(100.0 * 4.0 * (double) bytes / (double) kGiB) == 131,
                  "T=2, 4 lanes: 1.31 GiB of extra KV");
        }
        if (T == 3) {
            check(bytes == 2 * 352'714'752 && std::llround(100.0 * 4.0 * (double) bytes / (double) kGiB) == 263,
                  "T=3, 4 lanes: 2.63 GiB of extra KV");
        }
    }

    // T = 1 (and no adapter): the stock model, every layer once on its own slot, no extra cells
    {
        LoopAdapter a;
        std::string err;
        check(adapter_for(1, 18, 34, a, err), "a 1-pass configuration-only adapter: " + err);
        check(!loop_runs(&a, 0, 52) && !loop_runs(&a, 18, 34), "1 pass is not on");
        check(loop_extra_global(g, &a, 0, 52) == 0 && loop_extra_window(g, &a, 0, 52) == 0, "1 pass: no extra slot");
        check(loop_extra_bytes(g, KvType::N4, &a, 0, 52, kContext) == 0, "1 pass: no extra bytes");
        const std::vector<LoopStep> steps = loop_steps(g, &a, 0, 52);
        bool ok = steps.size() == 52;
        for (size_t i = 0; i < steps.size(); ++i) ok = ok && steps[i].pass == 0 && steps[i].layer == (int64_t) i &&
                                                      steps[i].kv_slot == (int64_t) i;
        check(ok, "1 pass: 52 visits, each layer on its own slot");
        std::vector<uint64_t> f, r;
        loop_extra_cells(g, KvType::N4, &a, 0, 52, f, r);
        check(f.empty() && r.empty(), "1 pass: no extra cell");
    }

    // the other core placements kept for the training sweep (design §2.1)
    for (const auto& [lb, le, wg, ww] : {std::tuple<int, int, int, int>{14, 40, 7, 19}, std::tuple<int, int, int, int>{20, 32, 3, 9}}) {
        LoopAdapter a;
        std::string err;
        check(adapter_for(2, lb, le, a, err), "adapter for core [" + std::to_string(lb) + ", " + std::to_string(le) + "): " + err);
        int cg = 0, cw = 0;
        for (int l = lb; l < le; ++l) (g.swa[(size_t) l] ? cw : cg) += 1;
        check(cg == wg && cw == ww, "core [" + std::to_string(lb) + ", " + std::to_string(le) + ") holds its global and window layers");
        check(loop_extra_global(g, &a, 0, 52) == wg && loop_extra_window(g, &a, 0, 52) == ww,
              "core [" + std::to_string(lb) + ", " + std::to_string(le) + "): extra slots follow the core");
        const uint64_t bytes = loop_extra_bytes(g, KvType::N4, &a, 0, 52, kContext);
        const uint64_t want = (uint64_t) wg * 288 * (uint64_t) kContext + (uint64_t) ww * 1024 * ring;
        check(bytes == want, "core [" + std::to_string(lb) + ", " + std::to_string(le) + "): extra bytes follow the core");
        if (lb == 14 && le == 40)
            check(std::llround(100.0 * 4.0 * (double) bytes / (double) kGiB) == 227, "core [14, 40), T=2, 4 lanes: 2.27 GiB");
    }

    // the whole model's per-lane KV at T=2 with the core [18, 34): the base (§7 1093.2 MiB) plus the extras is the
    // looped total the budget is built from
    {
        uint64_t base = 0;
        for (int l = 0; l < 52; ++l)
            base += 2 * cell(KvType::N4, g.swa[(size_t) l]) * (g.swa[(size_t) l] ? ring : (uint64_t) kContext);
        check(base == 1'146'322'944 && std::llround(10.0 * (double) base / (double) kMiB) == 10932,
              "the base KV is 1093.2 MiB per lane");
        LoopAdapter a;
        std::string err;
        check(adapter_for(2, 18, 34, a, err), "the T=2 default adapter: " + err);
        const uint64_t extra = loop_extra_bytes(g, KvType::N4, &a, 0, 52, kContext);
        check(extra == 336 * kMiB + 393'216 && std::llround(10.0 * (double) (base + extra) / (double) kMiB) == 14296,
              "base + extras is 1429.6 MiB per lane, the design's 1093.2 + 336.4");
    }

    std::printf("%s\n", failures == 0 ? "loop_slots_test: ok" : "loop_slots_test: FAILED");
    return failures == 0 ? 0 : 1;
}
