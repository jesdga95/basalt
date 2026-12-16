// src/models/hy4flash/pretok_hy4.cpp - the hy_v4 pre-tokenizer: the text split into the pieces BPE merges.
//
// llama.cpp's HY_V4 pre-type applies three expressions in turn, each to the pieces the previous left:
//   \p{N}{1,3}
//   [CJK ideographs, hiragana, katakana]+
//   [ASCII punctuation][A-Za-z]+ | [^\r\n\p{L}\p{P}\p{S}]?[\p{L}\p{M}]+ | ?[\p{P}\p{S}]+[\r\n]* | \s*[\r\n]+ | \s+(?!\S) | \s+
// Punctuation and symbol flags come directly from the shared Unicode category table (0x20, 0x40).
#include "models/hy4flash/adapter.hpp"

#include "unicode_flags.hpp"

namespace basalt::models::hy4flash {

void pretok_hy4(const char* text, size_t size, std::vector<size_t>& ends) {
    program::tokenizer::pretok_cjk_words(text, size, ends, program::tokenizer::CjkWordMode::Left3Resplit);
}

}  // namespace basalt::models::hy4flash
