// tests/models/qwen4exp/serve/split_words_test.cpp - the words a conversation on disk carries for a layer split's cut: two cuts
// can hold the same number of bytes in another order, so only the words tell their files apart. No device.
#include "basalt/models/qwen4exp/decode/conversation_snapshot.hpp"
#include "models/qwen4exp/serve/split_words.hpp"

#include <cstdio>
#include <string>
#include <utility>
#include <vector>

using namespace basalt::core;
using basalt::models::qwen4exp::serve::split_words;

namespace {
int failures = 0;
void check(bool ok, const char* what) {
    std::printf("%s %s\n", ok ? "ok  " : "FAIL", what);
    if (!ok) ++failures;
}

// the pieces of a checkpoint in the order Engine::stage_regions() lays them, each with its layer's ordinal: card by card the
// GDN rows, the PLE's history on the main card, then the indexer tails
using Pieces = std::vector<std::pair<std::string, size_t>>;
Pieces pieces(const ModelGeometry& g, const std::vector<int64_t>& first) {
    Pieces out;
    int64_t gdn = 0, qsa = 0;
    std::string error;
    for (size_t k = 0; k <= first.size(); ++k) {
        SessionState u{};
        u.gdn_alloc = u.qsa_alloc = 0;
        u.qsa_ord0 = qsa;
        for (int64_t l = k ? first[k - 1] : 0; l < (k < first.size() ? first[k] : g.n_layers); ++l)
            ++(is_qsa_layer(g, l) ? u.qsa_alloc : u.gdn_alloc);
        ConversationStateSizes z;
        if (!conversation_session_sizes(g, u, z, error)) return {};
        for (int64_t j = 0; j < u.gdn_alloc; ++j) out.emplace_back("gdn " + std::to_string(gdn++), z.gdn / (size_t) u.gdn_alloc);
        if (k == 0) out.emplace_back("ple", z.ple);
        for (int64_t j = 0; j < u.qsa_alloc; ++j) out.emplace_back("qsa " + std::to_string(qsa++), z.tail + z.dead + z.block_pos);
    }
    return out;
}
size_t bytes(const Pieces& p) {
    size_t n = 0;
    for (const auto& piece : p) n += piece.second;
    return n;
}
}  // namespace

int main() {
    const ModelGeometry g;
    const Pieces one = pieces(g, {}), a = pieces(g, {32}), b = pieces(g, {28});
    check(!one.empty() && bytes(one) == bytes(a) && bytes(a) == bytes(b), "one card and two cuts hold the same number of bytes");
    check(one != a && a != b, "in another order");
    check(!split_words({}).empty(), "one card has words");
    check(split_words({}) != split_words({32}) && split_words({32}) != split_words({28}), "and so has each cut, its own");
    check(split_words({16, 32}) != split_words({16, 30}) && split_words({16, 32}) != split_words({32}), "three cards name both cuts");
    check(split_words({32}) == split_words({32}), "the same cut keeps its files");
    return failures ? 1 : 0;
}
