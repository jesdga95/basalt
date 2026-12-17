// src/models/inkling2/pretok_inkling2.cpp - the inkling2 pre-tokenizer: the text split into the pieces BPE merges.
//
// The checkpoint's tokenizer.json splits with OpenAI's o200k expression (llama.cpp's GPT4O pre-type): the shared cased
// split with its contractions and digits in groups of three from the left (program/tokenizer/pretok_cased.hpp).
#include "models/inkling2/adapter.hpp"

#include "pretok_cased.hpp"

namespace basalt::models::inkling2 {

void pretok_inkling2(const char* text, size_t size, std::vector<size_t>& ends) {
    program::tokenizer::pretok_cased(text, size, ends, {true, false});
}

}  // namespace basalt::models::inkling2
