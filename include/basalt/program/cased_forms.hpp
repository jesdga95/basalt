// include/basalt/program/cased_forms.hpp - the case-aware pre-tokenizers some byte-level BPE vocabularies split with:
// OpenAI's o200k expression and its tekken variant (src/program/tokenizer/pretok_cased.cpp).
#pragma once

#include <cstddef>
#include <vector>

namespace basalt::program::tokenizer {

/// What the two expressions differ in: the English contraction suffix after a word, and the longest digit run.
struct CasedRules {
    bool contractions;
    int max_digits;
};

/// `ends` gets where each piece of the text ends.
void pretok_cased(const char* text, size_t size, std::vector<size_t>& ends, const CasedRules& rules);
/// o200k (llama.cpp's GPT4O pre-type): contractions kept with their word, digit runs of up to three.
void pretok_o200k(const char* text, size_t size, std::vector<size_t>& ends);
/// tekken (llama.cpp's TEKKEN and PIXTRAL pre-types): no contractions, one digit a piece.
void pretok_tekken(const char* text, size_t size, std::vector<size_t>& ends);

}  // namespace basalt::program::tokenizer
