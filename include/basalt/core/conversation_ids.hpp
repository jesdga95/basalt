// Token equality for the parked conversations' keys.
#pragma once

#include <cstddef>
#include <cstdint>
#include <cstring>
#include <type_traits>

namespace basalt::core {

/// Element-by-element token equality, any token width.  Every caller only asks "equal or not", so this is the shape
/// the bulk path below has to agree with.
template<class Token>
bool conversation_ids_equal_linear(const int32_t* ids, size_t n, const Token* prompt) {
    for (size_t i = 0; i < n; ++i)
        if (!(ids[i] == prompt[i])) return false;
    return true;
}

/// The same answer as `conversation_ids_equal_linear`.  A key is `int32`, and a prompt is `int32` in the serving path,
/// so that case compares in bulk (`memcmp` over the slice); any other token width falls back to the element-wise loop.
template<class Token>
bool conversation_ids_equal(const int32_t* ids, size_t n, const Token* prompt) {
    if constexpr (std::is_same_v<Token, int32_t>) return n == 0 || std::memcmp(ids, prompt, n * sizeof(int32_t)) == 0;
    else return conversation_ids_equal_linear(ids, n, prompt);
}

}  // namespace basalt::core
