#include "tokenizer.hpp"

#include "pretok_cased.hpp"

namespace basalt::models::nemochonk {

void pretok_tekken(const char* text, size_t size, std::vector<size_t>& ends) {
    namespace cased = program::tokenizer::cased;
    cased::split<cased::Mode::PlainRight3>(text, size, ends);
}

}  // namespace basalt::models::nemochonk
