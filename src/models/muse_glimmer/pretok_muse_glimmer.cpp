#include "models/muse_glimmer/adapter.hpp"

#include "pretok_cased.hpp"

namespace basalt::models::muse_glimmer {

void pretok_muse_glimmer(const char* text, size_t size, std::vector<size_t>& ends) {
    program::tokenizer::pretok_cased(text, size, ends, {true, false});
}

}  // namespace basalt::models::muse_glimmer
