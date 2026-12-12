// tests/models/llama/token_names_test.cpp - the plain-llama adapter's two chat dialects, from the pack's vocabulary:
// a Llama-3 pack names Llama-3's own control tokens, the Metaspace family as Nanbeige4.3-33B names ChatML's. Header
// only (src/models/llama/meta.hpp), so no CUDA runtime and no model.
#include "models/llama/meta.hpp"

#include "basalt/program/qwen_forms.hpp"

#include <cstdio>
#include <string>
#include <string_view>

int main() {
    int failures = 0;
    const auto check = [&](bool ok, const char* what) {
        std::printf("%s %s\n", ok ? "ok  " : "FAIL", what);
        if (!ok) ++failures;
    };
    using namespace basalt;

    // a Llama-3.1 vocabulary: the control tokens Llama-3 alone names, spelled as the pack's vocab.json spells them
    const std::string llama3 = R"({"hello":1,"<|start_header_id|>":128006,"<|end_header_id|>":128007,)"
                               R"("<|eot_id|>":128009,"<|eom_id|>":128008,"<|end_of_text|>":128001,"<|python_tag|>":128010})";
    // the Metaspace family's vocabulary (Nanbeige4.3-33B): ChatML's own names, and no Llama-3 control token
    const std::string chatml =
            R"({"hello":1,"<|im_start|>":166100,"<|im_end|>":166101,"<|endoftext|>":166102,"assistant":9981,"system":419})";
    check(models::llama::vocab_is_llama3(llama3), "a vocabulary naming <|eot_id|> is Llama-3's");
    check(!models::llama::vocab_is_llama3(chatml), "a ChatML vocabulary is not read as Llama-3's");
    check(!models::llama::vocab_is_llama3(std::string_view()), "an unreadable vocabulary is not read as Llama-3's");
    // the rule searches the vocabulary's text: the packs write one JSON object of token text to id, so a control
    // token's name appears only as a key (no pack's vocabulary holds prose), and the search is the whole rule
    check(models::llama::vocab_is_llama3(R"({"note":"tuned on <|eot_id|> data"})"),
          "the rule is a plain search of the vocabulary's text");

    const model::TokenNames n = models::llama::llama3_token_names();
    check(n.eos.size() == 3 && n.eos[0] == "<|eot_id|>" && n.eos[1] == "<|eom_id|>" && n.eos[2] == "<|end_of_text|>",
          "Llama-3 ends a reply at its end-of-turn, end-of-message and base-pack end tokens");
    check(n.turn == "<|start_header_id|>", "a Llama-3 turn opens with <|start_header_id|>");
    check(n.reply_role == "assistant" && n.system_role == "system",
          "the role word right after the turn token opens the reply and the system turn");
    check(n.image_pad.empty() && n.video_pad.empty(), "the text-only model asks for no image or video pad");

    // the ChatML names stay what they were: the pack that names none of the Llama-3 tokens keeps them
    const model::TokenNames q = program::qwen_token_names();
    check(q.turn == "<|im_start|>" && q.eos.size() == 2 && q.eos[1] == "<|im_end|>",
          "the ChatML family keeps its own turn and end tokens");
    check(models::llama::vocab_is_llama3(chatml) == false && q.reply_role == n.reply_role &&
              q.system_role == n.system_role,
          "both dialects open the reply and the system turn with the same role words");
    return failures ? 1 : 0;
}
