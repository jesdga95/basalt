// tests/models/museglimmer/adapter_test.cpp - what the Muse Glimmer adapter answers (CPU only): its architecture, its
// caches, its turn and tool tokens, its card modes and its --spec checks; with a pack (argument or
// BASALT_MUSEGLIMMER_PACK), the pack's metadata and geometry. Cases follow PierpaoloPernici's community port.
#include "models/museglimmer/adapter.hpp"
#include "models/museglimmer/meta.hpp"
#include "models/museglimmer/model.hpp"
#include "models/museglimmer/pack.hpp"
#include "models/museglimmer/split.hpp"

#include "basalt/artifact/gguf_reader.hpp"
#include "basalt/core/alloc_granule.hpp"
#include "basalt/core/model_file.hpp"
#include "basalt/kernels/nvfp4_planes.hpp"
#include "basalt/model/memory_plan.hpp"
#include "basalt/program/grammar/reply_form.hpp"
#include "basalt/program/grammar/tool_form.hpp"
#include "basalt/program/options.hpp"

#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <memory>
#include <string>

using namespace basalt;
namespace mg = basalt::models::museglimmer;

namespace {

int g_failures = 0;
void check(bool ok, const char* what) {
    if (!ok) {
        std::printf("FAIL: %s\n", what);
        ++g_failures;
    }
}

}  // namespace

int main(int argc, char** argv) {
    const std::unique_ptr<model::ModelAdapter> a = mg::make_adapter();
    check(a != nullptr, "make_adapter() returns an adapter");
    if (!a) return 1;
    check(std::strcmp(a->arch(), mg::kArch) == 0, "the adapter answers for museglimmer");
    check(std::strcmp(a->pretokenizer().name, "museglimmer") == 0 && a->pretokenizer().ignore_merges,
          "its own split, ignoring merges as the release's tokenizer.json sets it");
    const program::GpuModes m = a->gpu_modes();
    check(m.peer == 0 && m.split == 8 && m.tensor == 0 && m.split_main_first, "a split over up to 8 cards, the main card first");
    const model::KvFormats kf = a->kv_formats();
    check(kf.size() == 4 && std::strcmp(kf[0].name, "fp16") == 0 && std::strcmp(kf[1].name, "fp8") == 0 &&
              std::strcmp(kf[2].name, "int8") == 0 && std::strcmp(kf[3].name, "nvfp4") == 0,
          "fp16 by default, fp8, int8 or nvfp4 on --kv");
    const model::TokenNames n = a->token_names();
    check(n.eos.size() == 2 && n.eos[0] == "<|eot|>" && n.eos[1] == "<|end_of_text|>", "a reply ends on <|eot|>, not <|eom|>");
    check(n.turn == "<|start|>" && n.reply_role == "assistant" && n.system_role == "system", "the Atem turn and roles");
    check(n.image_pad == "<|patch|>" && n.video_pad == "<|video|>", "the media placeholders");
    const program::grammar::ToolForm tf = a->tool_form();
    check(tf.trigger == "<atem:function_calls>" &&
              tf.trigger_pattern == "<\\|message\\|>\\n?(<atem:function_calls>)" &&
              tf.text_end == "</atem:parameter>",
          "the Atem call form names its trigger, anchored trigger pattern and raw-value close");
    check(tf.call_head == " to=" && tf.call_join == "<|eom|><|start|>assistant to=" && tf.call_join_end == "<|message|>",
          "a later call is a message of its own, after <|eom|>");
    check(tf.call_start == "<atem" && tf.call_open.starts_with(tf.call_start) && tf.trigger.starts_with(tf.call_start),
          "a call is held from its opening tag's first characters");
    check(tf.think_to == "self", "a message to self holds the thinking");
    check(a->reply_form().answer_header == " to=user<|message|>", "a JSON answer is held from the answer's message on");
    check(a->max_slots() > 1, "slots");
    {
        program::CommonOptions o;   // no pack: no drafter, so --spec falls back to plain decode
        o.spec = 16, o.spec_given = true;
        check(!a->finish_flags(o).has_value() && o.spec == 0, "--spec 16 without a drafter turns off");
        o.kv = "nvfp4";
        check(!a->finish_flags(o).has_value() && o.kv == "nvfp4", "--kv nvfp4 is taken");
        o.kv = "k8v5";
        check(a->finish_flags(o).has_value(), "an unknown --kv is refused");
        o.kv = "int8", o.spec = 99;
        check(a->finish_flags(o).has_value(), "--spec past the widest window is refused");
    }
    const char* env = std::getenv("BASALT_MUSEGLIMMER_PACK");
    const std::string pack = argc > 1 ? argv[1] : env ? env : "";
    // single-card placement (shared by plan_memory and live load), host-memory cutoff, failed VRAM query, and split slab accounting
    {
        namespace nvfp4p = basalt::kernels::nvfp4p;
        constexpr int kTypeF32 = 0, kTypeBF16 = 30, kTypeNvfp4Planes = 45, kTypeStqMin = 192;
        mg::Pack p;
        mg::Geometry& g = p.geo;
        g.n_layers = 4;
        g.n_embd = 6656;
        g.n_vocab = 202048;
        g.n_ff = 19968;
        g.n_head = 32;
        g.n_kv = 4;
        g.hd = 128;
        g.window = 4096;
        g.context_length = 262144;
        g.swa = {true, true, true, false};

        const int64_t E = g.n_embd, Vr = g.vocab_rows();
        const int64_t qd = (int64_t) g.n_head * g.hd, kd = (int64_t) g.n_kv * g.hd;
        auto add_t = [&](const std::string& name, int type, uint64_t bytes) {
            mg::TensorRef t;
            t.name = name;
            t.type = type;
            t.bytes = bytes;
            p.tensors[name] = t;
        };
        const uint64_t te_bytes = (uint64_t) nvfp4p::bytes(Vr, E);
        add_t("token_embd.weight", kTypeNvfp4Planes, te_bytes);
        add_t("token_embd.scale", kTypeF32, 4);
        add_t("output.weight", kTypeNvfp4Planes, te_bytes);
        add_t("output.scale", kTypeF32, 4);
        add_t("output_norm.weight", kTypeBF16, (uint64_t) E * 2);

        const uint64_t b_qgkv = (uint64_t) nvfp4p::bytes(2 * qd + 2 * kd, E);
        const uint64_t b_o    = (uint64_t) nvfp4p::bytes(E, qd);
        const uint64_t b_gate = (uint64_t) nvfp4p::bytes(g.n_ff, E);
        const uint64_t b_up   = (uint64_t) nvfp4p::bytes(g.n_ff, E);
        const uint64_t b_down = (uint64_t) nvfp4p::bytes(E, g.n_ff);
        for (int l = 0; l < g.n_layers; ++l) {
            const std::string b = "blk." + std::to_string(l) + ".";
            add_t(b + "attn_qgkv.weight", kTypeNvfp4Planes, b_qgkv);
            add_t(b + "attn_qgkv.scale", kTypeF32, 4);
            add_t(b + "attn_output.weight", kTypeNvfp4Planes, b_o);
            add_t(b + "attn_output.scale", kTypeF32, 4);
            add_t(b + "ffn_gate.weight", kTypeNvfp4Planes, b_gate);
            add_t(b + "ffn_gate.scale", kTypeF32, 4);
            add_t(b + "ffn_up.weight", kTypeNvfp4Planes, b_up);
            add_t(b + "ffn_up.scale", kTypeF32, 4);
            add_t(b + "ffn_down.weight", kTypeNvfp4Planes, b_down);
            add_t(b + "ffn_down.scale", kTypeF32, 4);
            add_t(b + "attn_norm.weight", kTypeBF16, (uint64_t) E * 2);
            add_t(b + "post_attention_norm.weight", kTypeBF16, (uint64_t) E * 2);
            add_t(b + "ffn_norm.weight", kTypeBF16, (uint64_t) E * 2);
            add_t(b + "post_ffw_norm.weight", kTypeBF16, (uint64_t) E * 2);
            add_t(b + "ffn_gate.input_scale", kTypeF32, 4);
            add_t(b + "ffn_up.input_scale", kTypeF32, 4);
            add_t(b + "ffn_down.input_scale", kTypeF32, 4);
        }

        mg::LayerSlab slab;
        check(mg::make_layer_slab(p, 0, slab), "all-NVFP4 layer builds a device slab");
        const std::vector<uint64_t> packed_layers = mg::packed_layer_weight_bytes(p);
        check(packed_layers.size() == (size_t) g.n_layers, "packed_layer_weight_bytes has one entry per layer");
        const uint64_t unpacked_proj = core::cuda_malloc_bytes(b_qgkv) + core::cuda_malloc_bytes(b_o) +
                                       core::cuda_malloc_bytes(b_gate) + core::cuda_malloc_bytes(b_up) +
                                       core::cuda_malloc_bytes(b_down);
        const uint64_t packed_proj = core::cuda_malloc_bytes(slab.slab_bytes);
        check(packed_proj < unpacked_proj, "a packed layer slab saves cudaMalloc rounding over five separate matrices");
        const uint64_t layer_misc = 7 * core::cuda_malloc_bytes(4) + 4 * core::cuda_malloc_bytes((uint64_t) E * 4);
        for (int l = 0; l < g.n_layers; ++l) {
            mg::LayerSlab lslab;
            check(mg::make_layer_slab(p, l, lslab) && lslab.slab_bytes == slab.slab_bytes, "all-NVFP4 layer is packable");
            check(packed_layers[(size_t) l] == packed_proj + layer_misc, "packed layer bytes match slab plus scales and norms");
        }

        // split accounting uses packed slab sizes for packable layers
        {
            model::GpuCards cards;
            cards.mode = program::GpuMode::Split;
            for (int c = 0; c < 2; ++c) {
                model::GpuCards::Card card;
                card.device = c;
                card.index = c;
                card.label = "GPU" + std::to_string(c);
                card.free = 16ull << 30;
                cards.cards.push_back(card);
            }
            const int64_t ctx = 8192;
            const model::SplitSpec sp = mg::split_spec_of(p, ctx, mg::KvType::I8, cards, 0, 0, 0);
            check(sp.layer.size() == (size_t) g.n_layers, "split_spec_of sizes every layer");
            for (int l = 0; l < g.n_layers; ++l) {
                const bool ring = g.swa[(size_t) l];
                const uint64_t cell = ((uint64_t) mg::kv_cell_bytes(mg::layer_kv(mg::KvType::I8, ring), g.n_kv, g.hd) + 15) & ~(uint64_t) 15;
                const uint64_t kv_b = 2 * cell * (ring ? (uint64_t) mg::ring_cells(g) : (uint64_t) ctx);
                check(sp.layer[(size_t) l] == packed_layers[(size_t) l] + kv_b,
                      "split_spec_of layer bytes match packed slab weights plus KV cells");
            }
        }

        // single-card placement using precomputed byte budgets (CPU-safe, no CUDA occupancy query):
        // fitting card, tight card on both sides of the pinnable cutoff, known-zero vs unknown pinnable, failed VRAM query
        model::LoadRequest req;
        req.sessions = 1;
        req.draft = false;
        const int64_t want = 8192;
        const uint64_t all_weights = mg::packed_card_weight_bytes(p, req, want);
        const uint64_t embd_vram = core::cuda_malloc_bytes(te_bytes);
        const uint64_t ws_bytes = 512ull << 20;
        const uint64_t res_bytes = 1024ull << 20;
        const uint64_t conv_bytes = 256ull << 20;
        const uint64_t full_need = all_weights + ws_bytes + res_bytes + conv_bytes;

        // The late check measures free VRAM with just the input table and its device scale still to allocate.
        const uint64_t mapped_need = ws_bytes + res_bytes + conv_bytes + core::cuda_malloc_bytes(sizeof(float));
        const uint64_t resident_need = mapped_need + embd_vram;
        const auto spill = [&](uint64_t free) {
            return mg::embedding_spill_fits(te_bytes, ws_bytes + res_bytes + conv_bytes, free, /*has_scale=*/true);
        };
        check(!spill(resident_need) && spill(resident_need - 1), "only spill a table that no longer fits on the card");
        check(spill(mapped_need) && !spill(mapped_need - 1), "a mapped table still needs its device scale");

        const mg::SingleCardPlacement fitting =
            mg::decide_single_card_placement(p, all_weights, ws_bytes, res_bytes, conv_bytes, full_need + (1ull << 30), true, 64ull << 30);
        check(!fitting.map_embd_host && fitting.host_embedding == 0 && fitting.gpu_weights == all_weights,
              "fitting card keeps token_embd on GPU");

        const mg::SingleCardPlacement exact_fit =
            mg::decide_single_card_placement(p, all_weights, ws_bytes, res_bytes, conv_bytes, full_need, true, te_bytes * 2);
        check(!exact_fit.map_embd_host && exact_fit.host_embedding == 0 && exact_fit.gpu_weights == all_weights,
              "card at exact fit keeps token_embd on GPU");

        const uint64_t tight_vram = full_need - 1;
        const mg::SingleCardPlacement host_at_cutoff =
            mg::decide_single_card_placement(p, all_weights, ws_bytes, res_bytes, conv_bytes, tight_vram, true, te_bytes);
        check(host_at_cutoff.map_embd_host && host_at_cutoff.host_embedding == te_bytes &&
                  host_at_cutoff.gpu_weights == all_weights - embd_vram,
              "tight card at exact host-memory cutoff maps token_embd to host");

        const mg::SingleCardPlacement host_above_cutoff =
            mg::decide_single_card_placement(p, all_weights, ws_bytes, res_bytes, conv_bytes, tight_vram, true, te_bytes + (64ull << 20));
        check(host_above_cutoff.map_embd_host && host_above_cutoff.host_embedding == te_bytes &&
                  host_above_cutoff.gpu_weights == all_weights - embd_vram,
              "tight card above host-memory cutoff maps token_embd to host");

        const mg::SingleCardPlacement host_below_cutoff =
            mg::decide_single_card_placement(p, all_weights, ws_bytes, res_bytes, conv_bytes, tight_vram, true, te_bytes - 1);
        check(!host_below_cutoff.map_embd_host && host_below_cutoff.host_embedding == 0 &&
                  host_below_cutoff.gpu_weights == all_weights,
              "tight card below host-memory cutoff keeps token_embd on GPU");

        const mg::SingleCardPlacement host_known_zero =
            mg::decide_single_card_placement(p, all_weights, ws_bytes, res_bytes, conv_bytes, tight_vram, true, uint64_t{0});
        check(!host_known_zero.map_embd_host && host_known_zero.host_embedding == 0 &&
                  host_known_zero.gpu_weights == all_weights,
              "tight card with known zero pinnable RAM (e.g. CMA) keeps token_embd on GPU");

        const mg::SingleCardPlacement host_unknown =
            mg::decide_single_card_placement(p, all_weights, ws_bytes, res_bytes, conv_bytes, tight_vram, true, std::nullopt);
        check(host_unknown.map_embd_host && host_unknown.host_embedding == te_bytes &&
                  host_unknown.gpu_weights == all_weights - embd_vram,
              "tight card with unknown host pinnable budget (nullopt) allows host embedding mapping");

        const mg::SingleCardPlacement vram_failed =
            mg::decide_single_card_placement(p, all_weights, ws_bytes, res_bytes, conv_bytes, 0, false, te_bytes * 4);
        check(!vram_failed.map_embd_host && vram_failed.host_embedding == 0 && vram_failed.gpu_weights == all_weights,
              "failed gpu_mem_info query (vram_known=false) does not spill token_embd to host");

        // malformed STQ tensor (wrong section/size) falls back to unpacked per-tensor accounting
        p.tensors["blk.0.ffn_gate.weight"].type = kTypeStqMin;
        mg::LayerSlab bad_slab;
        check(!mg::make_layer_slab(p, 0, bad_slab) && mg::make_layer_slab(p, 1, bad_slab),
              "malformed STQ tensor (section != stq / mismatched size) refuses slab packing");
        check(mg::packed_layer_weight_bytes(p)[0] == unpacked_proj + layer_misc,
              "non-packable layer falls back to per-tensor cudaMalloc accounting");

        // --adapter's rule for an STQ pack: each layer's MLP in one format, the layers and the attention in any
        check(mg::mlp_formats_mixed(p), "an STQ gate beside NVFP4 up and down is a mixed MLP");
        p.tensors["blk.0.ffn_up.weight"].type = kTypeStqMin;
        check(mg::mlp_formats_mixed(p), "an STQ gate and up beside an NVFP4 down is a mixed MLP");
        p.tensors["blk.0.ffn_down.weight"].type = kTypeStqMin;
        check(!mg::mlp_formats_mixed(p), "an all-STQ MLP is not mixed, other layers' NVFP4 ones notwithstanding");
        p.tensors["blk.1.attn_output.weight"].type = kTypeStqMin;
        check(!mg::mlp_formats_mixed(p), "an STQ attention projection does not mix the MLP");

        // valid STQ and mixed NVFP4+STQ layers (W16 and W18 rates) pack into per-layer 4 KiB-aligned slabs
        auto set_stq = [&](const std::string& name, int type_id, int64_t rows, int64_t K) {
            int rate_n = 0;
            check(mg::stq_pair_type(type_id, rate_n), "valid STQ type id");
            auto& t = p.tensors[name];
            t.type = type_id;
            t.section = "stq";
            t.rate_n = rate_n;
            t.bytes = mg::stq_pair_blob_bytes(rows, K, rate_n);
            return t.bytes;
        };
        // Layer 0: NVFP4 attention + W16 STQ MLP (rate n=48 -> 3.00 bpw, type 204)
        const uint64_t l0_gate = set_stq("blk.0.ffn_gate.weight", 204, g.n_ff, E);
        const uint64_t l0_up   = set_stq("blk.0.ffn_up.weight",   204, g.n_ff, E);
        const uint64_t l0_down = set_stq("blk.0.ffn_down.weight", 204, E, g.n_ff);
        mg::LayerSlab mix_slab;
        check(mg::make_layer_slab(p, 0, mix_slab), "mixed NVFP4 attention + STQ MLP layer is slab-packable");
        check((mix_slab.off_o & 4095) == 0 && (mix_slab.off_gate & 4095) == 0 && (mix_slab.off_up & 4095) == 0 &&
                  (mix_slab.off_down & 4095) == 0 && (mix_slab.slab_bytes & 4095) == 0,
              "mixed STQ layer slab offsets and size are 4 KiB aligned");
        check(mix_slab.off_o >= b_qgkv && mix_slab.off_gate - mix_slab.off_o >= b_o &&
                  mix_slab.off_up - mix_slab.off_gate >= l0_gate && mix_slab.off_down - mix_slab.off_up >= l0_up &&
                  mix_slab.slab_bytes - mix_slab.off_down >= l0_down,
              "mixed STQ layer slab regions do not overlap");
        const uint64_t l0_unpacked = core::cuda_malloc_bytes(b_qgkv) + core::cuda_malloc_bytes(b_o) +
                                     core::cuda_malloc_bytes(l0_gate) + core::cuda_malloc_bytes(l0_up) +
                                     core::cuda_malloc_bytes(l0_down);
        check(core::cuda_malloc_bytes(mix_slab.slab_bytes) < l0_unpacked,
              "mixed STQ layer slab saves 2 MiB cudaMalloc rounding");
        check(mg::packed_layer_weight_bytes(p)[0] == core::cuda_malloc_bytes(mix_slab.slab_bytes) + layer_misc,
              "packed_layer_weight_bytes uses packed slab for mixed STQ layer");

        // Layer 1: all-STQ with mixed W16 (n=48, type 204) and W18 (n=56, type 223) rates
        const uint64_t l1_qgkv = set_stq("blk.1.attn_qgkv.weight",   223, 2 * qd + 2 * kd, E);
        const uint64_t l1_o    = set_stq("blk.1.attn_output.weight", 223, E, qd);
        const uint64_t l1_gate = set_stq("blk.1.ffn_gate.weight",    204, g.n_ff, E);
        const uint64_t l1_up   = set_stq("blk.1.ffn_up.weight",      204, g.n_ff, E);
        const uint64_t l1_down = set_stq("blk.1.ffn_down.weight",    204, E, g.n_ff);
        mg::LayerSlab stq_slab;
        check(mg::make_layer_slab(p, 1, stq_slab), "all-STQ W16/W18 layer is slab-packable");
        const uint64_t l1_unpacked = core::cuda_malloc_bytes(l1_qgkv) + core::cuda_malloc_bytes(l1_o) +
                                     core::cuda_malloc_bytes(l1_gate) + core::cuda_malloc_bytes(l1_up) +
                                     core::cuda_malloc_bytes(l1_down);
        check(core::cuda_malloc_bytes(stq_slab.slab_bytes) < l1_unpacked,
              "all-STQ layer slab saves 2 MiB cudaMalloc rounding");
        check(mg::packed_layer_weight_bytes(p)[1] == core::cuda_malloc_bytes(stq_slab.slab_bytes) + layer_misc,
              "packed_layer_weight_bytes uses packed slab for all-STQ layer");

        p.mx8 = true;
        mg::LayerSlab mx_slab;
        check(!mg::make_layer_slab(p, 1, mx_slab), "MXFP8 pack does not use NVFP4/STQ layer slabs");
        const mg::SingleCardPlacement mx8_tight =
            mg::decide_single_card_placement(p, all_weights, ws_bytes, res_bytes, conv_bytes, 1, true, te_bytes * 4);
        check(!mx8_tight.map_embd_host && mx8_tight.host_embedding == 0,
              "an MXFP8 pack cannot map a mismatched NVFP4 token_embd");

        // Native matrices share a single allocation, including the drafter only when enabled.
        p.mx8 = false;
        g.native = true;
        g.draft.block = mg::kRows;
        g.draft.layers = 5;
        p.tensors.clear();
        add_t("token_embd.weight", 21, 110);
        add_t("blk.0.attn_v.weight", 12, 144);
        add_t("output_norm.weight", kTypeF32, E * 4);
        add_t("dflash.fc.0.weight", 12, 720);
        add_t("dflash.norm.weight", kTypeF32, E * 4);
        const uint64_t fixed = core::cuda_malloc_bytes(mg::rope_lo_floats(g.hd) * 4) +
                               core::cuda_malloc_bytes(mg::rope_hi_floats(g.hd, want) * 4) +
                               core::cuda_malloc_bytes(5ull * mg::kRows * g.n_ff * sizeof(float));
        const uint64_t norm = core::cuda_malloc_bytes(E * 4);
        check(mg::packed_card_weight_bytes(p, req, want) == fixed + norm + core::cuda_malloc_bytes(512),
              "native weights omit the disabled drafter and align each matrix to 256 bytes");
        req.draft = true;
        req.spec = mg::kRows;
        check(mg::packed_card_weight_bytes(p, req, want) == fixed + 2 * norm + core::cuda_malloc_bytes(512 + 768),
              "native DFlash adds its aligned matrix and a separate norm");
        check(mg::verify_rows(p, req, false) == mg::kRows, "native verification stays within projection scratch");
    }
    if (!pack.empty()) {
        mg::Pack real;
        std::string load_error;
        if (!mg::open_pack(pack, real, load_error)) {
            std::printf("FAIL: %s\n", load_error.c_str());
            return 1;
        }
        if (!real.mx8 && !real.geo.native) {
            uint64_t separate = 0, packed = 0;
            for (int l = 0; l < real.geo.n_layers; ++l) {
                mg::LayerSlab slab;
                if (!mg::make_layer_slab(real, l, slab)) {
                    std::printf("FAIL: cannot pack layer %d\n", l);
                    return 1;
                }
                const uint64_t offsets[] = {slab.off_qgkv, slab.off_o, slab.off_gate, slab.off_up, slab.off_down, slab.slab_bytes};
                const char* names[] = {"attn_qgkv", "attn_output", "ffn_gate", "ffn_up", "ffn_down"};
                for (int j = 0; j < 5; ++j) {
                    const auto* t = real.find("blk." + std::to_string(l) + "." + names[j] + ".weight");
                    check(t && offsets[j] % 4096 == 0 && offsets[j] + t->bytes <= offsets[j + 1],
                          "each real projection fits its aligned slab slice");
                    if (t) separate += core::cuda_malloc_bytes(t->bytes);
                }
                packed += core::cuda_malloc_bytes(slab.slab_bytes);
            }
            std::printf("%d layers, rounded projection bytes: %llu separate, %llu packed\n", real.geo.n_layers,
                        (unsigned long long) separate, (unsigned long long) packed);
        }
        core::ModelFile file;
        std::string err;
        if (!file.open(pack, err) || !file.load_meta(err) || !file.register_gguf_view(err)) {
            std::printf("FAIL: %s: %s\n", pack.c_str(), err.c_str());
            ++g_failures;
        } else {
            const GgufFile gg(pack);
            check(mg::validate_meta(gg).empty(), "the pack's metadata validates");
            const model::ModelDesc d = mg::describe_meta(gg);
            check(d.arch == "museglimmer" && d.n_layers == 52 && d.n_embd == 6656 && d.n_vocab == 202048,
                  "the pack's geometry: 52 layers, 6656 wide, 202048 tokens");
            const int block = gg.get("museglimmer.dflash.block_size") ? 16 : 0;
            if (gg.get("museglimmer.gguf_native")) {
                mg::Pack native;
                check(mg::open_pack(pack, native, err) && native.geo.native, "the loader selects the GGUF layout");
                model::MemoryAsk ask;
                ask.cards.resize(1);
                ask.req.paths.push_back(pack);
                ask.req.adapters.emplace_back();
                model::MemoryPlan plan;
                a->plan_memory(ask, plan);
                check(plan.why.find("--adapter: native GGUF") != std::string::npos,
                      "the native path refuses adapters before reading their weights");
                auto matrix = [&](const char* key, int type, uint64_t k, uint64_t n) {
                    const mg::TensorRef* t = native.find(key);
                    check(t && t->type == type && t->shape.size() == 2 && t->shape[0] == k && t->shape[1] == n, key);
                };
                const auto* head = native.find("output.weight");
                const bool mixed = head && head->type == 12;
                matrix("token_embd.weight", mixed ? 12 : 21, 6656, 202048);
                matrix("blk.0.attn_q.weight", mixed ? 12 : 21, 6656, 4096);
                matrix("blk.0.attn_gate.weight", mixed ? 18 : 21, 6656, 4096);
                matrix("blk.0.attn_v.weight", 12, 6656, 256);
                matrix("output.weight", mixed ? 12 : 14, 6656, 202048);
                check(native.geo.draft.block == block, "the drafter is optional");
                if (block) {
                    matrix("dflash.fc.0.weight", 12, 6656, 6656);
                    matrix("dflash.fc.4.weight", 12, 6656, 6656);
                    matrix("dflash.blk.4.attn_k.weight", 12, 6656, 1024);
                }
            }
            program::CommonOptions o;
            o.model = pack;
            check(!a->finish_flags(o).has_value() && o.spec == block && a->planned_spec(o) == block,
                  "a pack with the drafter runs windows of its block (16) by default, one without plain decode");
        }
    }
    std::printf("%s\n", g_failures ? "FAILED" : "all ok");
    return g_failures ? 1 : 0;
}
