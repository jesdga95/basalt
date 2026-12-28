// src/models/hy4flash/pack_test.cpp - the experts.layout parser (v6, v7 and v8's per-expert lines) and the CPU experts'
// PAIR1 format, with hand-computed blob sizes, and the STQ prompt's peer split and launch order. No GPU.
#include "basalt/ggml/ggml.h"
#include "basalt/kernels/cpu/native_expert.hpp"
#include "basalt/model/memory_plan.hpp"
#include "models/hy4flash/model.hpp"
#include "models/hy4flash/pack.hpp"
#include "models/hy4flash/stq_launches.hpp"
#include "models/hy4flash/stq_peer_prefill.hpp"
#include "model_file_fixture.hpp"

#include <algorithm>
#include <cstdint>
#include <cstdio>
#include <string>
#include <vector>

using namespace basalt::models::hy4flash;

namespace {

int failures = 0;
void check(bool ok, const std::string& what) {
    std::printf("%-64s %s\n", what.c_str(), ok ? "ok" : "FAIL");
    failures += !ok;
}

void test_output_head() {
    namespace fixture = basalt::core::fixture;
    fixture::TempDir dir;
    const std::string prefix = R"({"arch":"hy4flash","geometry":{
        "block_count":1,"embedding_length":256,"vocab_size":2,"expert_count":1,"expert_used_count":1,
        "expert_feed_forward_length":1536,"expert_latent_length":1536,"expert_shared_count":1,
        "attention.q_lora_rank":1024,"attention.kv_lora_rank":512,"attention.key_length_mla":256,
        "attention.value_length_mla":256,"rope.dimension_count":64,"attention.indexer.kpool":4,
        "attention.indexer.key_length":128,"attention.head_count":[8],"attention.sliding_window_pattern":[1],
        "attention.indexer.types":[0]},"tensors":{)";
    auto opens = [&](const std::string& entry) {
        const auto path = fixture::write_model(dir.path / "head.basalt", {
            {"meta", prefix + entry + "}}"}, {"gguf", std::string(1024, 'x')},
            {"experts.layout", "0 8 8 0 16\n"}, {"experts", std::string(16, 'x')}});
        Pack pack;
        std::string err;
        return open_pack(path, pack, err);
    };
    const std::string head = R"("output.weight":{"shape":[256,2],"type_id":23,)";
    check(opens(head + R"("offset":32,"bytes":272})"), "open a pack with an IQ4_XS head");
    check(opens(R"("output.weight":{"shape":[256,2],"type_id":30,"offset":0,"bytes":1024})"), "open a pack with a BF16 head");
    check(opens(R"("output.weight":{"shape":[256,2],"type_id":21,"offset":0,"bytes":220})"), "open a pack with an IQ3_S head");
    check(opens(R"("output.weight":{"shape":[256,2],"type_id":11,"offset":0,"bytes":220})"), "open a pack with a Q3_K head");
    check(opens(R"("output.weight":{"shape":[256,2],"type_id":12,"offset":0,"bytes":288})"), "open a pack with a Q4_K head");
    check(!opens(R"("output.weight":{"shape":[256,2],"type_id":12,"offset":0,"bytes":220})"), "reject a Q4_K head sized as Q3_K");
    check(!opens(R"("output.weight":{"shape":[256,2],"type_id":10,"offset":0,"bytes":168})"), "reject unsupported head formats");
    check(!opens(""), "require an output head even without a drafter");
    check(!opens(head + R"("offset":0,"bytes":271})"), "reject a truncated head at pack open");
    check(!opens(head + R"("offset":768,"bytes":272})"), "reject a head outside its section");
    check(!opens(head + R"("offset":32.0,"bytes":272})"), "reject a floating-point tensor offset");
    check(!opens(head + R"("offset":32,"bytes":272.5})"), "reject a fractional tensor size");

    // The target is usable alone. With drafting on, the dry run must report the misaligned GGUF projection.
    const auto path = fixture::write_model(dir.path / "unaligned.basalt", {
        {"meta", prefix + head + R"("offset":32,"bytes":272}},"dfly2":{
            "format":"gguf-q8_0","layers":5,"logit_correction_rank":128,"vocab_size":120832,"mask_token_id":1,
            "target_kv_layers":[25,29,33,37,41],"target_index_layers":[25,29,33,37,41],
            "tensors":{"0.self_attn.k_b_proj.weight":{"offset":1,"bytes":34,"dtype":"Q8_0","shape":[1,32]}}}})"},
        {"gguf", std::string(1024, 'x')}, {"dfly", std::string(64, 'x')},
        {"experts.layout", "0 8 8 0 16\n"}, {"experts", std::string(16, 'x')}});
    basalt::model::MemoryAsk ask;
    ask.req.paths = {path};
    ask.cards.push_back({0, 0, 16ull << 30, 16ull << 30});
    ask.req.gpus.cards.push_back({});
    ask.kv = "fp16";
    ask.context = 4096;
    basalt::model::MemoryPlan plain, draft;
    Hy4Model::plan_memory(ask, plain);
    check(plain.reason.empty() && !plain.cards.empty(), "ignore an unused drafter when planning");
    ask.req.draft = true;
    Hy4Model::plan_memory(ask, draft);
    check(draft.reason.find("alignment") != std::string::npos, "surface drafter errors in the dry run");
}

// A pack's geometry: 4 dense lead layers and 2 with experts, 4 experts, 1536 wide latent and experts.
Geometry geo() {
    Geometry g;
    g.n_layers = 6;
    g.n_dense = 4;
    g.n_embd = 3072;
    g.n_expert = 4;
    g.n_used = 8;
    g.n_latent = 1536;
    g.n_ff_exp = 1536;
    return g;
}

// PAIR1 at rate 24 (type 192) over 1536 x 1536 per matrix, hand-computed: gate 1536 * 1536 * 24 / 128 = 442368 bytes,
// up the same, down 1536 * 1536 * 24 / 128, and six fp16 vectors 6 * (1536 + 1536) = 18432: 3 * 442368 + 18432.
constexpr uint64_t kBlobRate24 = 1345536;
// rate 28 (194), 32 (196) and 36 (198) at the same geometry: n_in * n_out * n / 128 per matrix plus the same tail.
constexpr uint64_t kBlobRate28 = 1566720;
constexpr uint64_t kBlobRate32 = 1787904;
constexpr uint64_t kBlobRate36 = 2009088;
// rate 40 (200) and rate 64 (212): 1536 * 1536 * n / 128 per matrix, the same tail.
constexpr uint64_t kBlobRate40 = 2230272;
constexpr uint64_t kBlobRate64 = 3557376;
// sub-24 rate 16 (type 213) and W18 rate 56 (type 223): 18432 * (3 * n + 1).
constexpr uint64_t kBlobRate16Sub24 = 903168;
constexpr uint64_t kBlobRate56W18 = 3115008;

}  // namespace

int main(int argc, char** argv) {
    test_output_head();
    const Geometry g = geo();
    const uint64_t section = 1ull << 30;
    std::vector<ExpertLayer> out;
    std::string err;

    {
        Geometry target = g;
        target.n_vocab = 120832;
        TensorRef head{"output.weight", GGML_TYPE_IQ4_XS, {3072, 120832}, 0, 197197824};
        check(head.valid_head(target), "IQ4_XS head has whole blocks and one row per token");
        --head.bytes;
        check(!head.valid_head(target), "reject a truncated IQ4_XS head");
        head.type = kTypeBF16;
        head.bytes = 742391808;
        check(head.valid_head(target), "BF16 head keeps its checkpoint shape");
        std::swap(head.shape[0], head.shape[1]);
        check(!head.valid_head(target), "reject a transposed head with the right byte count");
        head.type = GGML_TYPE_IQ4_XS;
        target.n_embd = 3040;
        head.shape = {3040, 120832};
        check(!head.valid_head(target), "reject partial IQ4_XS blocks");
    }

    // v6: one line per expert layer, `<l> <gu> <d> <off> <bytes>` (the layer's own types).
    if (parse_experts_layout("4 8 8 0 1320960\n5 8 8 1320960 1320960\n", g, section, out, err)) {
        check(out[4].present && out[4].gu_type == 8 && out[4].blob_bytes == 1320960, "v6: both layers parsed");
        check(!out[4].has_per_expert(), "v6: no per-expert lines");
    } else {
        check(false, "v6: parses (" + err + ")");
    }
    // A mix of IQ blocks across layers must not turn a prompt slot into a common multiple of every format.
    {
        Geometry mix = g;
        mix.n_layers = mix.n_dense + 6;
        const std::string layers =
            "4 42 16 0 1935360\n5 16 17 7741440 1898496\n6 22 17 15335424 2193408\n"
            "7 18 22 24109056 2562048\n8 18 21 34357248 2820096\n9 21 21 45637632 3041280\n";
        if (parse_experts_layout(layers, mix, section, out, err)) {
            const size_t expected[] = {1935648, 1914528, 2208752, 2571520, 2845920, 3041280};
            check(out[0].stage_stride() == 0, "dense layers need no staged experts");
            for (int l = mix.n_dense; l < mix.n_layers; ++l)
                check(out[l].stage_stride() == expected[l - mix.n_dense], "mixed IQ stage stride at " + std::to_string(l));
        } else {
            check(false, err);
        }
    }
    // v7 adds the up rows' type, which must equal gate's; a pack that differs is refused.
    check(parse_experts_layout("# experts v7\n4 8 8 0 1320960 8\n5 8 8 1320960 1320960 8\n", g, section, out, err) &&
              out[5].d_type == 8,
          "v7: gate and up agree");
    check(!parse_experts_layout("# experts v7\n4 8 8 0 1320960 10\n5 8 8 1320960 1320960 8\n", g, section, out, err),
          "v7: gate and up differing is refused");

    // v8: per-expert lines `e <l> <expert> <gu> <d> <up> <bytes>`, the layer line's bytes the widest blob; the blobs
    // pack one after another from the layer's offset, in expert order.
    const std::string v8 =
        "# experts v8\n"
        "4 192 192 0 2009088 192\n"
        "5 194 194 10000000 1566720 194\n"
        "e 4 0 192 192 192 1345536\n"
        "e 4 1 194 194 194 1566720\n"
        "e 4 2 196 196 196 1787904\n"
        "e 4 3 198 198 198 2009088\n"
        "e 5 0 194 194 194 1566720\ne 5 1 194 194 194 1566720\n"
        "e 5 2 194 194 194 1566720\ne 5 3 194 194 194 1566720\n";
    if (parse_experts_layout(v8, g, section, out, err)) {
        const ExpertLayer& el = out[4];
        check(el.has_per_expert() && el.blob_bytes == kBlobRate36, "v8: per-expert lines parsed, slot is the widest blob");
        check(el.gu_type_of(2) == 196 && el.d_type_of(3) == 198, "v8: each expert keeps its own rate");
        check(el.stage_stride() == kBlobRate36, "v8: the widest STQ blob sets the staging slot");
        check(el.blob_size(0) == kBlobRate24 && el.blob_size(1) == kBlobRate28 && el.blob_size(2) == kBlobRate32 &&
                  el.blob_size(3) == kBlobRate36,
              "v8: per-expert blob sizes");
        check(el.blob_offset(0) == 0 && el.blob_offset(1) == kBlobRate24 &&
                  el.blob_offset(2) == kBlobRate24 + kBlobRate28 &&
                  el.blob_offset(3) == kBlobRate24 + kBlobRate28 + kBlobRate32,
              "v8: blobs packed one after another from the layer's offset");
        check(el.total_bytes(g.n_expert) == kBlobRate24 + kBlobRate28 + kBlobRate32 + kBlobRate36, "v8: the section's exact bytes");
        check(out[5].blob_offset(3) == 10000000 + 3 * kBlobRate28, "v8: a uniform-rate layer packs at its own rate");
    } else {
        check(false, "v8: parses (" + err + ")");
    }
    // a layer line's slot must be exactly the widest expert's blob, and no expert may exceed it
    check(!parse_experts_layout(
              "# experts v8\n4 192 192 0 1345535 192\n"
              "e 4 0 192 192 192 1345536\ne 4 1 192 192 192 1345536\ne 4 2 192 192 192 1345536\ne 4 3 192 192 192 1345536\n"
              "5 194 194 0 1566720 194\ne 5 0 194 194 194 1566720\ne 5 1 194 194 194 1566720\ne 5 2 194 194 194 1566720\ne 5 3 194 194 194 1566720\n",
              g, section, out, err),
          "v8: a slot smaller than its widest expert is refused");
    // duplicate and missing experts, an expert's gate and up differing, a short layer list, a run past the section
    check(!parse_experts_layout(
              "# experts v8\n4 192 192 0 1345536 192\n"
              "e 4 0 192 192 192 1345536\ne 4 0 194 194 194 1345536\ne 4 1 192 192 192 1345536\ne 4 2 192 192 192 1345536\ne 4 3 192 192 192 1345536\n"
              "5 194 194 0 1566720 194\ne 5 0 194 194 194 1566720\ne 5 1 194 194 194 1566720\ne 5 2 194 194 194 1566720\ne 5 3 194 194 194 1566720\n",
              g, section, out, err),
          "v8: a duplicate expert is refused");
    check(!parse_experts_layout(
              "# experts v8\n4 192 192 0 1345536 192\n"
              "e 4 0 192 192 192 1345536\ne 4 1 192 192 192 1345536\ne 4 2 192 192 192 1345536\n"
              "5 194 194 0 1566720 194\ne 5 0 194 194 194 1566720\ne 5 1 194 194 194 1566720\ne 5 2 194 194 194 1566720\ne 5 3 194 194 194 1566720\n",
              g, section, out, err),
          "v8: a missing expert is refused");
    check(!parse_experts_layout(
              "# experts v8\n4 192 192 0 1345536 192\n"
              "e 4 0 192 192 194 1345536\ne 4 1 192 192 192 1345536\ne 4 2 192 192 192 1345536\ne 4 3 192 192 192 1345536\n"
              "5 194 194 0 1566720 194\ne 5 0 194 194 194 1566720\ne 5 1 194 194 194 1566720\ne 5 2 194 194 194 1566720\ne 5 3 194 194 194 1566720\n",
              g, section, out, err),
          "v8: an expert whose gate and up differ is refused");
    check(!parse_experts_layout("# experts v8\n4 192 192 0 1345536 192\ne 4 0 192 192 192 1345536\n", g, section, out, err),
          "v8: a layer list shorter than the model's is refused");
    check(!parse_experts_layout(
              "# experts v8\n4 192 192 1073741820 1345536 192\n"
              "e 4 0 192 192 192 1345536\ne 4 1 192 192 192 1345536\ne 4 2 192 192 192 1345536\ne 4 3 192 192 192 1345536\n"
              "5 194 194 0 1566720 194\ne 5 0 194 194 194 1566720\ne 5 1 194 194 194 1566720\ne 5 2 194 194 194 1566720\ne 5 3 194 194 194 1566720\n",
              g, section, out, err),
          "v8: a layer running past the experts section is refused");
    check(!parse_experts_layout("# experts v8\n4 x 192 0 1345536 192\n", g, section, out, err), "v8: a malformed line is refused");

    // The CPU experts' PAIR1 format (expert_tier builds one per expert with the layer's SwiGLU limit): the blob's parts
    // at hand-computed places, and the limit arriving as the format's clamp.
    basalt::kernels::cpu::NativeFmt f;
    if (basalt::kernels::cpu::native_fmt(192, 192, 1536, 1536, f, err, 10.0f)) {
        check(f.bytes == kBlobRate24, "PAIR1: the blob's exact bytes match the layout's");
        check(f.up_off == 442368 && f.down_off == 2 * 442368, "PAIR1: gate, up and down at hand-computed places");
        check(f.tail == 6 * (1536 + 1536), "PAIR1: the six fp16 vectors' tail");
        check(f.swiglu_limit == 10.0f, "PAIR1: the layer's SwiGLU limit reaches the format");
    } else {
        check(false, "PAIR1: native_fmt accepts the pair (" + err + ")");
    }
    basalt::kernels::cpu::NativeFmt f2;
    check(!basalt::kernels::cpu::native_fmt(192, 160, 1536, 1536, f2, err, 0.f),
          "PAIR1: gate and down of different trellis families are refused");
    basalt::kernels::cpu::NativeFmt f3;
    check(basalt::kernels::cpu::native_fmt(200, 200, 1536, 1536, f3, err, 0.f) && f3.bytes == kBlobRate40 &&
              f3.swiglu_limit == 0.f,
          "PAIR1: rate 40 at the hand-computed size, no clamp");
    basalt::kernels::cpu::NativeFmt f4;
    check(basalt::kernels::cpu::native_fmt(212, 212, 1536, 1536, f4, err, 10.0f) && f4.bytes == kBlobRate64 &&
              f4.swiglu_limit == 10.0f,
          "PAIR1: rate 64 (4.000 bpw) at the hand-computed size with clamp");
    basalt::kernels::cpu::NativeFmt f5;
    check(basalt::kernels::cpu::native_fmt(213, 213, 1536, 1536, f5, err, 10.0f) && f5.bytes == kBlobRate16Sub24 &&
              f5.swiglu_limit == 10.0f,
          "PAIR1 sub-24: type 213 (n=16, 1.000 bpw) at hand-computed size");
    basalt::kernels::cpu::NativeFmt f6;
    check(basalt::kernels::cpu::native_fmt(223, 223, 1536, 1536, f6, err, 10.0f) && f6.bytes == kBlobRate56W18 &&
              f6.swiglu_limit == 10.0f,
          "PAIR1 W18: type 223 (n=56, 3.500 bpw) at hand-computed size");
    const std::string v8_w18 =
        "# experts v8\n"
        "4 213 213 0 3115008 213\n"
        "5 223 223 10000000 3115008 223\n"
        "e 4 0 213 213 213 903168\n"
        "e 4 1 196 196 196 1787904\n"
        "e 4 2 223 223 223 3115008\n"
        "e 4 3 223 223 223 3115008\n"
        "e 5 0 223 223 223 3115008\ne 5 1 223 223 223 3115008\n"
        "e 5 2 223 223 223 3115008\ne 5 3 223 223 223 3115008\n";
    check(parse_experts_layout(v8_w18, g, section, out, err) && out[4].gu_type_of(0) == 213 &&
              out[4].gu_type_of(2) == 223 && out[4].blob_bytes == kBlobRate56W18,
          "v8: mixed sub-24 (213), W16 (196), and W18 (223) layout parsed");

    // The STQ peer prefill split planner: symmetric dual-GPU rate balancing at Hy4's 1536-wide latent.
    {
        const double link = 40e9, rows = 400000.0;
        std::vector<StqPeerItem> peer_heavy(60, {200, 4000000});
        std::vector<StqPeerItem> ram_empty;
        const StqPeerSplit s_pull =
            plan_stq_peer_split(link, link, rows, rows, 4096, 1536, 24, true, 1000.0, 0.0, peer_heavy, ram_empty);
        check(s_pull.pull_from_peer > 0 && s_pull.pull_from_peer < peer_heavy.size(),
              "split: peer-heavy pulls the largest peer experts to the card");
        check(s_pull.give_from_ram == 0 && s_pull.peer_f16_ok, "split: peer-heavy gives no RAM experts");

        std::vector<StqPeerItem> peer_light(10, {100, 4000000});
        std::vector<StqPeerItem> ram_heavy(120, {100, 4000000});
        const StqPeerSplit s_give =
            plan_stq_peer_split(link, link, rows, rows, 4096, 1536, 24, true, 2000.0, 0.0, peer_light, ram_heavy);
        check(s_give.give_from_ram > 0 && s_give.give_from_ram < ram_heavy.size(),
              "split: main-heavy hands RAM experts to the peer");
        check(s_give.pull_from_peer == 0, "split: main-heavy pulls no peer experts");

        // an asymmetric weak peer (a quarter of the compute) takes strictly fewer RAM experts than a symmetric one
        const StqPeerSplit s_asym =
            plan_stq_peer_split(link, link, rows, rows * 0.25, 4096, 1536, 24, true, 2000.0, 0.0, peer_light,
                                ram_heavy);
        check(s_asym.give_from_ram < s_give.give_from_ram,
              "split: a weak peer takes fewer RAM experts than a symmetric peer");
        // zero or unmeasured rates return a safe no-op split
        const StqPeerSplit s_zero =
            plan_stq_peer_split(0.0, link, rows, rows, 4096, 1536, 24, false, 2000.0, 0.0, peer_light, ram_heavy);
        check(s_zero.pull_from_peer == 0 && s_zero.give_from_ram == 0 && !s_zero.peer_f16_ok,
              "split: a zero rate returns a safe empty split");

        // non-P2P host-staged PHB conservatively assigns fewer RAM experts than direct P2P
        const StqPeerSplit s_f16_p2p =
            plan_stq_peer_split(link, link, rows, rows, 4096, 1536, 24, true, 2000.0, 0.0, peer_light, ram_heavy,
                                /*has_p2p=*/true);
        const StqPeerSplit s_f16_phb =
            plan_stq_peer_split(link, link, rows, rows, 4096, 1536, 24, true, 2000.0, 0.0, peer_light, ram_heavy,
                                /*has_p2p=*/false);
        check(s_f16_phb.give_from_ram > 0 && s_f16_phb.give_from_ram < s_f16_p2p.give_from_ram,
              "split: non-P2P PHB assigns fewer RAM experts than direct P2P");

        // online StqPeerTuner: converges up when main is slower, down when peer is slower, respects deadband & freeze
        StqPeerTuner tuner(true);
        check(tuner.scale() == 1.0, "tuner: starts at 1.0");
        check(!tuner.observe(50.0, 49.0), "tuner: ignores imbalance inside +-6% deadband");
        check(!tuner.observe(0.8, 0.4), "tuner: ignores tiny layers (< 1.5 ms)");
        for (int i = 0; i < 8; ++i) tuner.observe(60.0, 40.0);
        const double s_up = tuner.scale();
        check(s_up > 1.25 && s_up <= 2.50, "tuner: scales up when main is slower than peer");
        const StqPeerSplit sp_lo = plan_stq_peer_split(link, link, rows, rows, 4096, 1536, 24, true, 2000.0, 0.0,
                                                       peer_light, ram_heavy, false, 0.6);
        const StqPeerSplit sp_hi = plan_stq_peer_split(link, link, rows, rows, 4096, 1536, 24, true, 2000.0, 0.0,
                                                       peer_light, ram_heavy, false, 1.5);
        check(sp_hi.give_from_ram > sp_lo.give_from_ram, "split: higher peer_scale hands more RAM experts to peer");
        for (int i = 0; i < 20; ++i) tuner.observe(30.0, 60.0);
        check(tuner.scale() < 0.80 && tuner.scale() >= 0.25, "tuner: scales down when peer is slower than main");
        StqPeerTuner frozen(false);
        check(!frozen.observe(80.0, 20.0) && frozen.scale() == 1.0, "tuner: frozen under --reproducible");

        // stq_gemm_slice_rows: never emits a <16-row tail slice when chunk_rows >= 32 and rem > chunk_rows
        bool all_slices_ok = true;
        for (const int64_t cr : {256, 512, 1024, 2048}) {
            for (const int64_t total : {25, 255, 256, 257, 271, 272, 513, 2048, 2049, 2063, 2064, 4111}) {
                int64_t r0 = 0;
                while (r0 < total) {
                    const int nc = stq_gemm_slice_rows(total - r0, cr);
                    if (nc < 16 || nc > cr) all_slices_ok = false;
                    r0 += nc;
                }
                if (r0 != total) all_slices_ok = false;
            }
        }
        check(all_slices_ok, "slice: every GEMM sub-chunk stays in [16, chunk_rows]");
    }
    // The STQ prompt's staged experts (stq_launches.hpp), walked as moe_prompt_stq walks them: the pack-only ones split
    // off, read in batches of kBatch, each batch launched in runs of at most kRows token rows.
    {
        constexpr size_t kBatch = 16;      // session_bufs.hpp kStageExperts
        constexpr int64_t kRows = 32768;   // session_bufs.hpp kLaunchRows
        struct Src { const uint8_t *dev = nullptr, *peer = nullptr, *pinned = nullptr; };
        struct Exp { int e = 0; int64_t ne = 0; Src src; };
        struct Walk { std::vector<int> ids, batches; std::vector<int64_t> launches; int64_t rows = 0; bool fits = true; };
        static const uint8_t blob = 0;
        // an expert per letter of `homes`: v the card, p the second card, r pinned RAM, f the pack alone
        const auto make = [&](const std::string& homes, int64_t ne) {
            std::vector<Exp> v(homes.size());
            for (size_t i = 0; i < v.size(); ++i) {
                v[i].e = (int) i;
                v[i].ne = ne + (int64_t) i;
                if (homes[i] == 'v') v[i].src.dev = &blob;
                if (homes[i] == 'p') v[i].src.peer = &blob;
                if (homes[i] == 'r') v[i].src.pinned = &blob;
            }
            return v;
        };
        const auto walk = [&](const std::vector<Exp>& list, size_t cap) {
            Walk w;
            for (size_t b0 = 0; b0 < list.size();) {
                const size_t b1 = stq_batch_end(b0, list.size(), cap);
                w.batches.push_back((int) (b1 - b0));
                while (b0 < b1) {
                    const StqLaunch ln = next_stq_launch(list, b0, b1, kRows);
                    int64_t rows = 0;
                    const size_t n = ln.end - b0;
                    for (; b0 < ln.end; ++b0) {
                        w.ids.push_back(list[b0].e);
                        rows += list[b0].ne;
                    }
                    w.fits = w.fits && ln.end <= b1 && rows == ln.rows && ln.solo == (rows > kRows) && (!ln.solo || n == 1);
                    w.launches.push_back(rows);
                    w.rows += rows;
                }
            }
            return w;
        };

        std::vector<Exp> rest = make("vrpv", 100);
        std::vector<Exp> file = split_file_experts(rest);
        check(file.empty() && walk(rest, rest.size()).ids == std::vector<int>{0, 1, 2, 3} && walk(file, kBatch).batches.empty(),
              "stq launches: no pack experts, no read batch");
        rest = make("fffff", 100);
        file = split_file_experts(rest);
        check(rest.empty() && walk(file, kBatch).batches == std::vector<int>{5} && walk(rest, kBatch).ids.empty(),
              "stq launches: a single partial read batch");
        const auto batches_of = [&](size_t n) { return walk(make(std::string(n, 'f'), 1), kBatch).batches; };
        check(batches_of(kBatch) == std::vector<int>{16} && batches_of(kBatch + 1) == std::vector<int>{16, 1} &&
                  batches_of(2 * kBatch) == std::vector<int>{16, 16} && batches_of(2 * kBatch + 1) == std::vector<int>{16, 16, 1},
              "stq launches: batches at the read buffer's boundary");

        std::string homes;
        for (int i = 0; i < 90; ++i) homes += "vfrfpff"[i % 7];
        const std::vector<Exp> all = make(homes, 900);
        rest = all;
        file = split_file_experts(rest);
        const Walk wr = walk(rest, rest.size()), wf = walk(file, kBatch);
        std::vector<int> want_rest, want_file;
        int64_t want_rows = 0;
        for (const Exp& x : all) {
            (homes[(size_t) x.e] == 'f' ? want_file : want_rest).push_back(x.e);
            want_rows += x.ne;
        }
        check(wr.ids == want_rest && wf.ids == want_file, "stq launches: mixed homes keep every expert once, in order");
        check(wr.rows + wf.rows == want_rows && wr.fits && wf.fits, "stq launches: mixed homes keep every row, launches fit");

        file = make("fffff", 0);
        const int64_t hot[5] = {30000, 2768, 1, 40000, 10};
        for (size_t i = 0; i < file.size(); ++i) file[i].ne = hot[i];
        const Walk wh = walk(file, kBatch);
        check(wh.fits && wh.launches == std::vector<int64_t>{32768, 1, 40000, 10},
              "stq launches: a full launch closes, a hot expert runs alone");

        constexpr int64_t kFused = 24;
        // Walk each slice through the token launch limit, including a hot expert in the large tail.
        const auto slices = [&](size_t n, size_t small, const std::vector<size_t>& ends) {
            std::vector<Exp> list(n);
            for (size_t i = 0; i < n; ++i) list[i].ne = i < small ? kFused : (i == small ? kRows + 1 : 900);
            std::vector<int> visits(n);
            size_t u0 = 0;
            for (size_t b = 0; b < ends.size(); ++b) {
                const size_t cut = stq_interleave_other_end(u0, n, small, b, ends.size(), kBatch);
                const size_t end = stq_finish_staged_group(list, u0, cut, small, kBatch, kRows, kFused);
                if (end != ends[b] || end < u0 || end > n || (end < small && end % kBatch)) return false;
                while (u0 < end) {
                    const auto ln = next_stq_launch(list, u0, end, kRows);
                    if (ln.end <= u0 || ln.end > end) return false;
                    while (u0 < ln.end) ++visits[u0++];
                }
            }
            return u0 == n && std::all_of(visits.begin(), visits.end(), [](int v) { return v == 1; });
        };
        check(stq_interleave_other_end(0, 35, 19, 0, 0, kBatch) == 35 && slices(35, 19, {35}),
              "stq interleave: no reads or one read takes the full list");
        check(slices(0, 0, {0, 0, 0}) && slices(3, 0, {1, 1, 2, 2, 3, 3}),
              "stq interleave: empty slices when reads outnumber experts");
        check(slices(240, 160, {48, 96, 144, 192, 240}) && slices(50, 19, {19, 34, 50}),
              "stq interleave: mixed slices keep groups and visit each expert once");
        check(slices(35, 0, {7, 14, 21, 28, 35}) && slices(35, 35, {16, 16, 32, 32, 35}),
              "stq interleave: all large or all small, including the partial group");
        std::vector<Exp> tight(32);
        for (Exp& x : tight) x.ne = 20;
        const size_t cut = stq_interleave_other_end(0, tight.size(), tight.size(), 0, 2, kBatch);
        check(cut == 16 && stq_finish_staged_group(tight, 0, cut, tight.size(), kBatch, 64, kFused) == 18,
              "stq interleave: a scratch-limited group spans the planned cut");

        rest = make("rpvprr", 20);
        const auto run = next_stq_staged_small(rest, 0, rest.size(), kBatch, kRows, kFused);
        const auto through_limit = next_stq_staged_small(rest, 3, rest.size(), kBatch, kRows, kFused);
        check(run.end == 2 && run.rows == 41 && through_limit.end == 5 && through_limit.rows == 47,
              "stq staged: stop at resident or oversized experts, include the fused limit");
        const auto resident = next_stq_staged_small(rest, 2, rest.size(), kBatch, kRows, kFused);
        const auto too_big = next_stq_staged_small(rest, 5, rest.size(), kBatch, kRows, kFused);
        check(resident.end == 2 && resident.rows == 0 && too_big.end == 5 && too_big.rows == 0,
              "stq staged: an ineligible first expert stays on its own path");
        std::stable_partition(rest.begin(), rest.end(), [](const Exp& x) { return stq_staged_small(x, kFused); });
        const auto exact = next_stq_staged_small(rest, 0, rest.size(), kBatch, 64, kFused);
        const auto short_run = next_stq_staged_small(rest, 0, rest.size(), kBatch, 63, kFused);
        check(walk(rest, kBatch).ids == std::vector<int>{0, 1, 3, 4, 2, 5} && exact.end == 3 && exact.rows == 64 &&
                  short_run.end == 2 && short_run.rows == 41,
              "stq staged: partition mixed homes and respect the scratch row cap");
        file = make(std::string(kBatch + 1, 'f'), 1);
        const auto full = next_stq_staged_small(file, 0, file.size(), kBatch, kRows, kFused);
        const auto edge = next_stq_staged_small(file, 14, kBatch, kBatch, kRows, kFused);
        const auto tail = next_stq_staged_small(file, kBatch, file.size(), kBatch, kRows, kFused);
        check(full.end == kBatch && full.rows == 136 && edge.end == kBatch && edge.rows == 31 &&
                  tail.end == file.size() && tail.rows == 17,
              "stq staged: limit experts, stay within the read batch and keep the singleton tail");
    }
    // Persistent scratch sizing: all-STQ cards skip MMQ blob staging and size xq1/xq2 to the FP16 slice alone.
    {
        const size_t stride = kBlobRate64;
        const size_t stq_slice = 2048ull * 1536ull * 2ull;
        const size_t mmq_xq = 32768ull * 1536ull * 144ull / 128ull + 18432ull;
        check(scratch_stage_blob_bytes(true, stride, 16, 16) == 0,
              "stq scratch: all-STQ skips MMQ staging blobs");
        check(scratch_stage_blob_bytes(false, stride, 16, 16) == stride * 16 + 16,
              "stq scratch: mixed/MMQ keeps staging blobs");
        check(scratch_xq_bytes(true, mmq_xq, stq_slice) == stq_slice,
              "stq scratch: all-STQ sizes xq to FP16 slice");
        check(scratch_xq_bytes(false, mmq_xq, stq_slice) == mmq_xq,
              "stq scratch: mixed/MMQ keeps full MMQ xq buffer");
        check(scratch_xq_bytes(false, 1024, stq_slice) == stq_slice,
              "stq scratch: mixed/MMQ respects larger STQ slice");
    }
    // Optional real packs exercise the same offsets and per-expert formats used by the RAM tier.
    for (int i = 1; i < argc; ++i) {
        Pack pack;
        err.clear();
        if (!open_pack(argv[i], pack, err)) {
            check(false, err);
            continue;
        }
        const Geometry& pg = pack.geo;
        int count = 0, stq = 0;
        for (const ExpertLayer& layer : pack.experts) {
            if (!layer.present) continue;
            for (int e = 0; e < pg.n_expert; ++e) {
                basalt::kernels::cpu::NativeFmt fmt;
                const uint64_t off = layer.blob_offset(e);
                if (!basalt::kernels::cpu::native_fmt(layer.gu_type_of(e), layer.d_type_of(e), pg.n_latent,
                                                       pg.n_ff_exp, fmt, err, 0.f) ||
                    fmt.bytes != layer.blob_size(e) || off > pack.experts_range.bytes ||
                    fmt.bytes > pack.experts_range.bytes - off) {
                    std::printf("FAIL: %s expert %d at offset %llu: %s\n", argv[i], e, (unsigned long long) off, err.c_str());
                    return 1;
                }
                ++count;
                if (layer_is_exl3(layer)) ++stq;
            }
        }
        std::printf("%s: %d experts, %d EXL3/STQ\n", argv[i], count, stq);
        check(count == (pg.n_layers - pg.n_dense) * pg.n_expert, "all routed expert layouts match the CPU formats");
    }
    return failures ? 1 : 0;
}
