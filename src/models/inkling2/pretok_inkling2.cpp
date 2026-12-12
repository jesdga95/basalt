// src/models/inkling2/pretok_inkling2.cpp - the inkling2 pre-tokenizer: the checkpoint's tokenizer.json splits with OpenAI's
// o200k expression, the shared case-aware splitter's o200k rules (include/basalt/program/cased_forms.hpp).
#include "models/inkling2/adapter.hpp"

#include "basalt/program/cased_forms.hpp"

namespace basalt::models::inkling2 {

void pretok_inkling2(const char* text, size_t size, std::vector<size_t>& ends) { program::tokenizer::pretok_o200k(text, size, ends); }

}  // namespace basalt::models::inkling2
