// tests/models/qwen4exp/dflash2_plan_bytes_test.cpp - what the block drafter's plan_bytes prices, against the real
// Qwen4-35B pack's geometry: the sum rebuilt from expressions transcribed from load and bind.  Nothing here calls
// load, so it cannot catch load gaining, dropping or resizing an allocation; the load-side guard is the
// planned-vs-placed tripwire in load.  Host only.
#include "basalt/models/qwen4exp/decode/dflash2.hpp"

#include "basalt/kernels/dense_ops.hpp"
#include "basalt/kernels/gqa_attn.hpp"
#include "basalt/kernels/head_topk.hpp"
#include "basalt/kernels/logprobs.hpp"
#include "basalt/kernels/window_gemm.hpp"

#include <algorithm>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <initializer_list>
#include <vector>

namespace {

int checks = 0;
void check(bool ok, const char* what) {
    ++checks;
    if (!ok) {
        std::printf("FAIL: %s\n", what);
        std::exit(1);
    }
}

using Config = basalt::core::Dflash2Config;
using Drafter = basalt::core::Dflash2Drafter;
using Geometry = basalt::core::ModelGeometry;
namespace wg = basalt::kernels::wgemm;

// the real pack's geometry: meta.dflash2 and gguf_kv of models/Qwen4-35B-A3B-NVFP4-DQ6_K.basalt
constexpr int kLayers = 5, kBlock = 8, kMaskId = 248077, kWindow = 2048, kNHead = 16, kNKV = 2, kHeadDim = 128, kFF = 6144,
              kConvGroup = 16, kRank = 256, kTopK = 16;
constexpr int64_t kNEmbd = 2048;   // qwen4exp.embedding_length
constexpr int64_t kNLayers = 40;   // qwen4exp.block_count
constexpr int kTargets[] = {19, 23, 27, 31, 35};
constexpr uint64_t kSectionBytes = 790326352;   // meta.dflash2.bytes
constexpr uint64_t kHeadBytes = 540344320;      // the pack's Q8_0 output.weight: native_mmvq_weight_bytes(8, 2048, 248320)

Config pack_config() {
    Config c;
    c.layers = kLayers;
    c.block = kBlock;
    c.mask_id = kMaskId;
    c.window = kWindow;
    c.n_head = kNHead;
    c.n_kv = kNKV;
    c.head_dim = kHeadDim;
    c.ff = kFF;
    c.conv_group = kConvGroup;
    c.rank = kRank;
    c.top_k = kTopK;
    c.causal = true;
    c.theta = 10000000.0f;
    c.eps = 1e-6f;
    for (int t : kTargets) c.targets.push_back(t);
    return c;
}

Geometry pack_geometry() {
    Geometry g{};
    g.n_embd = kNEmbd;
    g.n_layers = kNLayers;
    return g;
}

// the window gemm's workspace: load's every-call-shape maximum for the most rows a call takes, both lanes, at a residency
uint64_t workspace(const Config& c, const Geometry& g, int sessions, int64_t residency) {
    const int64_t N = g.n_embd, AQ = (int64_t) c.n_head * c.head_dim, KV = (int64_t) c.n_kv * c.head_dim;
    const int64_t groups = N / c.conv_group;
    const int64_t rows = (int64_t) c.block * std::min(std::max(sessions, 1), Drafter::kBatchSlots);
    size_t need_p = 0, need_t = 0;
    auto need = [&](int64_t K, std::initializer_list<int64_t> rs, int T) {
        for (wg::Format f : {wg::Format::Bf16, wg::Format::Q8, wg::Format::Nvfp4}) {
            wg::Call cl;
            cl.fmt = f;
            cl.K = K;
            cl.n = 0;
            for (int64_t r : rs) cl.m[cl.n++].rows = r;
            size_t p = 0, t = 0;
            wg::workspace_need_at(cl, residency, p, t);
            const size_t gr = (size_t) (T + wg::kRows - 1) / wg::kRows;
            need_p = std::max(need_p, p * gr);
            need_t = std::max(need_t, t * gr);
        }
    };
    need(N * (int64_t) c.targets.size(), {N}, Drafter::kTapRows);
    need(N, {KV, KV}, Drafter::kTapRows);
    need(N, {4LL * groups}, (int) rows);
    need(N, {AQ, KV, KV}, (int) rows);
    need(AQ, {N}, (int) rows);
    need(N, {c.ff, c.ff}, (int) rows);
    need(c.ff, {N}, (int) rows);
    need(N, {c.rank}, (int) rows);
    return 2 * ((uint64_t) need_p * 4 + (uint64_t) need_t * 4);
}

// every term, as load's and bind's dev() calls place it
struct Terms {
    uint64_t section = 0, rings = 0, lanes = 0, norms = 0, scratch = 0, small = 0, solo = 0, att = 0, topk = 0, ws = 0;
    static constexpr uint64_t margin = 64ull << 20;
    uint64_t total() const { return section + rings + lanes + norms + scratch + small + solo + att + topk + ws + margin; }
};

// the sum rebuilt from the load-side expressions
Terms price(const Config& c, const Geometry& g, int sessions, int lane_count) {
    Terms t;
    t.section = kSectionBytes;
    const uint64_t cap = (uint64_t) c.window + 64;
    // session 0's ring set; the other sessions' come on their first use (ring_set_bytes)
    t.rings = (uint64_t) c.layers * 2 * cap * c.n_kv * c.head_dim * 2;
    const int64_t rows = (int64_t) c.block * std::min(std::max(sessions, 1), Drafter::kBatchSlots);
    const int64_t N = g.n_embd, AQ = (int64_t) c.n_head * c.head_dim, KV = (int64_t) c.n_kv * c.head_dim;
    const int64_t groups = N / c.conv_group;
    // one lane, as load's lane loop fills it: taps, act, ctx, kb, vb, pos3
    const uint64_t lane = (uint64_t) Drafter::kTapRows * c.targets.size() * N * 4 +
                          (uint64_t) Drafter::kTapRows * c.targets.size() * N * 2 + (uint64_t) Drafter::kTapRows * N * 4 +
                          (uint64_t) Drafter::kTapRows * KV * 4 + (uint64_t) Drafter::kTapRows * KV * 4 +
                          (uint64_t) Drafter::kTapRows * 3 * 4;
    t.lanes = (uint64_t) lane_count * lane;
    // the f32 copies: hidden_norm and norm, then per layer the two norms, the two head norms and the two conv bases
    t.norms = ((uint64_t) 2 * N + (uint64_t) c.layers * (10 * N + 2 * c.head_dim)) * 4;
    const uint64_t per_row =
        (uint64_t) (4 * N + 4 * groups + 3 * AQ + 3 * (int64_t) c.ff + c.rank + basalt::kernels::kLogprobStride) * 4 + 2 * N;
    t.scratch = (uint64_t) rows * per_row;
    // the flat row buffers (pos3_, tok_, picks_, ids_, conf_) and hq_'s 4096-byte tail
    t.small = ((uint64_t) rows * 3 + (uint64_t) (4 * rows + 64) + (uint64_t) (rows + 64) * 3) * 4 + 4096;
    t.solo = (uint64_t) (c.block - 1) * N * 4 + basalt::kernels::candidate_path_pair_floats(c.block - 1, c.top_k) * 4;
    t.att = basalt::kernels::gqa_decode_scratch_floats(cap + 64 + c.block, (int) rows, c.n_head, c.head_dim) * 4;
    t.topk = basalt::kernels::head_topk::scratch_bytes((int64_t) (kHeadBytes / (uint64_t) g.n_embd), (int) rows);
    t.ws = workspace(c, g, sessions, Drafter::kPlanResidentBlocks);
    return t;
}

double mib(uint64_t b) { return (double) b / (1024.0 * 1024.0); }

void print_terms(int sessions, const Terms& t) {
    std::printf("  sessions=%2d  section %8.2f  rings %8.2f  lanes %8.2f  norms %6.2f  scratch %7.2f  small %6.2f  solo %6.2f\n",
                sessions, mib(t.section), mib(t.rings), mib(t.lanes), mib(t.norms), mib(t.scratch), mib(t.small), mib(t.solo));
    std::printf("              att %7.2f  topk %7.2f  ws %8.2f  margin %6.2f  total %9.2f MiB\n", mib(t.att), mib(t.topk),
                mib(t.ws), mib(Terms::margin), mib(t.total()));
}

}  // namespace

int main() {
    const Config c = pack_config();
    const Geometry g = pack_geometry();

    // the real pack's geometry: the plan equals the sum rebuilt from the load-side expressions
    for (int sessions : {1, 4}) {
        const Terms t = price(c, g, sessions, 2);
        const uint64_t plan = Drafter::plan_bytes(c, g, sessions, kSectionBytes, kHeadBytes);
        check(plan == t.total(), "plan_bytes = the sum rebuilt from the load-side expressions");
        // the lane term appears exactly twice: one lane or three is not the plan
        check(plan != price(c, g, sessions, 1).total(), "one lane is not the plan");
        check(plan != price(c, g, sessions, 3).total(), "three lanes are not the plan");
        // rings and att in their load-side forms
        const uint64_t cap = (uint64_t) kWindow + 64;
        const int64_t rows = (int64_t) kBlock * std::min(std::max(sessions, 1), Drafter::kBatchSlots);
        check(t.rings == (uint64_t) kLayers * 2 * cap * kNKV * kHeadDim * 2,
              "rings = session 0's layers x 2 x cap x kv x head_dim x 2");
        check(t.att == basalt::kernels::gqa_decode_scratch_floats(cap + 64 + kBlock, (int) rows, kNHead, kHeadDim) * 4,
              "att = the gqa scratch at cap + 64 + block cells");
        print_terms(sessions, t);
    }

    // the row clamp: rows = block x min(max(sessions, 1), kBatchSlots)
    for (int sessions : {0, 100}) {
        const Terms t = price(c, g, sessions, 2);
        check(Drafter::plan_bytes(c, g, sessions, kSectionBytes, kHeadBytes) == t.total(),
              sessions == 0 ? "the row clamp at sessions=0" : "the row clamp at sessions=100");
    }

    // the residency sweep: the workspace at any residency is within the constant's price plus the margin, and it is
    // unchanged while rows <= kRows (gr stays 1), which holds at sessions 1 and 4 and fails past about 8
    const uint64_t priced = workspace(c, g, 1, Drafter::kPlanResidentBlocks);
    for (int64_t res = 1; res <= 4096; ++res) {
        check(workspace(c, g, 1, res) <= priced + Terms::margin,
              "the workspace at any residency is within the price plus the margin");
        check(workspace(c, g, 1, res) == workspace(c, g, 4, res),
              "the workspace is unchanged by sessions 1 and 4 (rows <= kRows, so gr stays 1)");
    }

    std::printf("dflash2_plan_bytes_test: %d checks ok (ws priced at %lld resident blocks: %.2f MiB)\n", checks,
                (long long) Drafter::kPlanResidentBlocks, mib(priced));
    return 0;
}
