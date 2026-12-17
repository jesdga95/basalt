// src/models/inkling2/pretok_inkling2.cpp - the inkling2 pre-tokenizer: the text split into the pieces BPE merges.
//
// The checkpoint's tokenizer.json splits with OpenAI's o200k expression (llama.cpp's GPT4O pre-type), its alternatives
// tried in order at each position, the first that matches taking its piece:
//   [^\r\n\p{L}\p{N}]?[\p{Lu}\p{Lt}\p{Lm}\p{Lo}\p{M}]*[\p{Ll}\p{Lm}\p{Lo}\p{M}]+(?i:'s|'t|'re|'ve|'m|'ll|'d)?
//   [^\r\n\p{L}\p{N}]?[\p{Lu}\p{Lt}\p{Lm}\p{Lo}\p{M}]+[\p{Ll}\p{Lm}\p{Lo}\p{M}]*(?i:'s|'t|'re|'ve|'m|'ll|'d)?
//   \p{N}{1,3}
//    ?[^\s\p{L}\p{N}]+[\r\n/]*
//   \s*[\r\n]+
//   \s+(?!\S)
//   \s+
// The letters' case classes are the Unicode categories (llama.cpp approximates them with ASCII case); letters, numbers,
// marks and whitespace come from the shared table.
#include "models/inkling2/adapter.hpp"

#include "pretok_cased.hpp"

namespace basalt::models::inkling2 {

void pretok_inkling2(const char* text, size_t size, std::vector<size_t>& ends) {
    namespace cased = program::tokenizer::cased;
    cased::split<cased::Mode::ContractionsLeft3>(text, size, ends);
}

}  // namespace basalt::models::inkling2
