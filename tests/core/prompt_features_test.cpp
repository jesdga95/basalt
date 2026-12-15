#include "basalt/core/prompt_features.hpp"

#include <algorithm>
#include <cmath>
#include <cstdio>
#include <string>
#include <vector>

namespace {

int failures = 0;
void check(bool condition, const char* what) {
    if (!condition) {
        std::fprintf(stderr, "FAIL: %s\n", what);
        ++failures;
    }
}

void compare(const basalt::core::PromptFeatures& features, int64_t position, int32_t current,
             const std::vector<float>& expected) {
    float actual[basalt::core::PromptFeatures::kDimensions];
    check(features.features(position, current, actual), "feature row is valid");
    for (size_t i = 0; i < expected.size(); ++i)
        if (!(std::abs(actual[i] - expected[i]) <= 2e-6f)) {
            std::fprintf(stderr, "FAIL: feature %zu: got %.9g want %.9g\n", i, actual[i], expected[i]);
            ++failures;
            return;
        }
}

}  // namespace

int main() {
    const std::vector<int32_t> prompt = {0, 128803, 21750, 260, 2395, 6545, 3917, 16, 128804, 128822};
    basalt::core::PromptFeatures features;
    std::string err;
    check(features.open(prompt.data(), prompt.size(), 128803, 128804,
                        {128822, 128804, 128803, 2, 1, 0}, err), "prompt opens");
    check(features.valid() && features.prompt_tokens() == 10 && features.turn_index() == 0,
          "prompt geometry and turn");
    const std::vector<float> first = {
        0, 0, -.632455528f, .632455528f, 0, .316227764f, 0, 0, -.316227764f, 0, -.316227764f,
        .632455528f, -.316227764f, 0, 0, 0, -.408248305f, 0, 0, .408248305f, 0, .408248305f, -.408248305f, 0,
        -.408248305f, 0, -.408248305f, 0, 0, 0, 0, 0, 0, .707106769f, -1.06066012f, 1.06066012f,
        0, 0, 0, 0, 0, 0, 0, 0, -1, 0, 0, 0, .199824601f, 0, 1, 1, 1, .112499997f, 1, 1};
    const std::vector<float> second = {
        0, 0, -.632455528f, .632455528f, 0, .316227764f, 0, 0, -.316227764f, 0, -.316227764f,
        .632455528f, -.316227764f, 0, 0, 0, -.408248305f, 0, 0, .408248305f, 0, .408248305f, -.408248305f, 0,
        -.408248305f, 0, -.408248305f, 0, 0, 0, 0, 0, 0, .707106769f, -1.06066012f, 1.06066012f,
        0, 0, 0, 0, 0, 0, 0, 1, 0, 0, 0, 0, .199824601f, 0, 1, 0, 0, .125f, 0, 1};
    compare(features, 9, 128822, first);
    compare(features, 10, 21750, second);
    float row[56];
    check(!features.features(-1, 0, row) && !features.features(0, -1, row), "invalid rows are refused");
    const std::vector<int32_t> ambiguous = {0, 128803, 16};
    check(!features.open(ambiguous.data(), ambiguous.size(), 128803, 128804,
                         {0, 1, 2, 128803, 128804}, err), "missing assistant marker is refused");
    if (failures == 0) std::puts("prompt_features_test: OK");
    return failures != 0;
}
