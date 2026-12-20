// tests/models/museglimmer/adapter_test.cpp - what the Muse Glimmer adapter answers (CPU only): its architecture, its
// caches, its turn and tool tokens, its card modes and its --spec checks; with a pack (argument or
// BASALT_MUSEGLIMMER_PACK), the pack's metadata and geometry. Cases follow PierpaoloPernici's community port.
#include "models/museglimmer/adapter.hpp"
#include "models/museglimmer/meta.hpp"
#include "models/museglimmer/model.hpp"
#include "models/museglimmer/prompt.hpp"

#include "basalt/artifact/gguf_reader.hpp"
#include "basalt/core/model_file.hpp"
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
    check(tf.trigger == "<atem:function_calls>" && tf.text_end == "</atem:parameter>",
          "the Atem call form names its trigger and raw-value close");
    check(tf.call_join == "<|eom|><|start|>assistant to=" && tf.call_join_end == "<|message|>",
          "a later call is a message of its own, after <|eom|>");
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
    {
        mg::Pack synthetic;
        mg::Geometry& g = synthetic.geo;
        g.n_layers = 52, g.n_embd = 6656, g.n_vocab = 202048, g.n_ff = 19968;
        g.n_head = 32, g.n_kv = 2, g.hd = 256, g.window = 2048;
        g.draft.layers = 5, g.draft.block = 16, g.draft.n_head = 32, g.draft.n_kv = 2, g.draft.hd = 256;
        g.draft.n_ff = 19968, g.draft.window = 2048, g.draft.conv_group = 64, g.draft.rank = 64, g.draft.top_k = 16;
        const uint64_t pp_off = mg::PromptPath::bytes(g, false);
        const uint64_t pp_on = mg::PromptPath::bytes(g, true);
        const uint64_t att_off = mg::attach_bytes(synthetic, 16384, mg::KvType::N4, 1, false);
        const uint64_t att_on = mg::attach_bytes(synthetic, 16384, mg::KvType::N4, 1, true);
        const uint64_t lat_off = mg::later_card_bytes(g, 1, false);
        const uint64_t lat_on = mg::later_card_bytes(g, 1, true);
        check(pp_off < pp_on && (pp_on - pp_off) > (190ull << 20),
              "PromptPath::bytes skips drafter and cuBLAS buffers when drafting is off");
        check(att_off < att_on && (att_on - att_off) > (240ull << 20),
              "attach_bytes skips drafter scratch and session buffers when drafting is off");
        check(lat_off < lat_on, "later_card_bytes skips drafter prompt buffers when drafting is off");
        g.draft.layers = 0;
        check(mg::PromptPath::bytes(g, false) == mg::PromptPath::bytes(g, true) &&
                  mg::attach_bytes(synthetic, 16384, mg::KvType::N4, 1, false) ==
                      mg::attach_bytes(synthetic, 16384, mg::KvType::N4, 1, true),
              "packs without a drafter match regardless of the drafter flag");
    }
    const char* env = std::getenv("BASALT_MUSEGLIMMER_PACK");
    const std::string pack = argc > 1 ? argv[1] : env ? env : "";
    if (!pack.empty()) {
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
            program::CommonOptions o;
            o.model = pack;
            check(!a->finish_flags(o).has_value() && o.spec == block && a->planned_spec(o) == block,
                  "a pack with the drafter runs windows of its block (16) by default, one without plain decode");
        }
    }
    std::printf("%s\n", g_failures ? "FAILED" : "all ok");
    return g_failures ? 1 : 0;
}
