#pragma once

#include "basalt/artifact/gguf_reader.hpp"
#include "basalt/program/qwen_forms.hpp"
#include "basalt/program/tokenizer.hpp"

namespace basalt::models::qwen4exp {

inline void load_gguf_tokenizer(const GgufFile& file, program::Tokenizer& tokenizer) {
    const auto* model = file.get("tokenizer.ggml.model");
    const auto* pre = file.get("tokenizer.ggml.pre");
    if (!model || model->s != "gpt2" || !pre || pre->s != "qwen4")
        throw std::runtime_error("expected Qwen4 byte BPE");

    std::vector<std::string> tokens;
    std::vector<int8_t> types;
    std::string merges;
    file.visit_array("tokenizer.ggml.tokens", MetaType::STRING, [&](MetaValue v) {
        tokens.push_back(std::move(v.s));
    });
    file.visit_array("tokenizer.ggml.token_type", MetaType::I32, [&](const MetaValue& v) {
        if (v.u > 6) throw std::runtime_error("invalid Qwen4 token type");
        types.push_back(int8_t(v.u));
    });
    file.visit_array("tokenizer.ggml.merges", MetaType::STRING, [&](const MetaValue& v) {
        if (v.s.find_first_of("\r\n") != std::string::npos) throw std::runtime_error("invalid BPE merge");
        merges += v.s;
        merges += '\n';
    });
    tokenizer.set_pretokenize(program::tokenizer::pretok_qwen35);
    tokenizer.set_ignore_merges(true);
    std::string error;
    if (!tokenizer.load_tables(tokens, merges, types, error)) throw std::runtime_error(error);
}

}  // namespace basalt::models::qwen4exp
