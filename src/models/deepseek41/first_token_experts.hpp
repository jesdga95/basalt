// src/models/deepseek41/first_token_experts.hpp - the experts of DeepSeek-V4.1-Flash-1214 that serve a text's first token.
//
// The checkpoint routes token 0 at the start of a text through a chain of its own experts, which make its hidden state very
// large. In a short text another token can take the same chain, and the reply then breaks off or repeats itself. Barring these
// experts for every text row but the one at position 0 stops that (--short-text-guard). The cause and the table: SGLang PR #58929.
#pragma once
#include <cstdint>
#include <utility>

namespace basalt::models::deepseek41 {

/// The guard acts while the text, prompt and reply, is at most this many tokens.
inline constexpr int64_t kShortText = 128;
/// The checkpoint the table belongs to, as its packs' general.name spells it.
inline constexpr const char* kFirstTokenCheckpoint = "V4.1-Flash-1214";
/// (layer, expert).
inline constexpr std::pair<int, int> kFirstTokenExperts[] = {
    {15, 355}, {16, 3}, {18, 147}, {20, 180}, {21, 320}, {22, 121}, {23, 268}, {24, 339}, {25, 244}, {26, 170}, {27, 223},
    {28, 7}, {29, 18}, {29, 243}, {30, 50}, {31, 370}, {33, 332}, {34, 344}, {35, 282}, {35, 316}, {35, 364}, {37, 290}};

/// Whether rows at `pos`, of a text of `end` tokens so far, keep off these experts: not the first row, not a longer text.
inline constexpr bool bars_first_token_experts(int64_t pos, int64_t end) { return pos > 0 && end <= kShortText; }
static_assert(!bars_first_token_experts(0, 1) && bars_first_token_experts(1, 2) && bars_first_token_experts(1, kShortText) &&
              !bars_first_token_experts(1, kShortText + 1));

}  // namespace basalt::models::deepseek41
