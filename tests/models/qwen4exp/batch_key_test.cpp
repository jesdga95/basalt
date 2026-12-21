// tests/models/qwen4exp/batch_key_test.cpp - unit test for Qwen4 batch graph key encoding and row decoding.
#include "basalt/models/qwen4exp/decode/batch_key.hpp"

#include <cstdio>

int main() {
    using basalt::core::qwen4_bkey_encode;
    using basalt::core::qwen4_bkey_rows;

    const int row_cases[] = {1, 2, 4, 8, 16, 32, 64, 128};
    for (int r : row_cases) {
        const uint64_t keys[4] = {
            qwen4_bkey_encode(r, false, false),
            qwen4_bkey_encode(r, false, true),
            qwen4_bkey_encode(r, true, false),
            qwen4_bkey_encode(r, true, true),
        };
        for (int i = 0; i < 4; ++i) {
            const int decoded = qwen4_bkey_rows(keys[i]);
            if (decoded != r) {
                std::fprintf(stderr, "qwen4_bkey_rows mismatch: r=%d idx=%d got=%d\n", r, i, decoded);
                return 1;
            }
            for (int j = i + 1; j < 4; ++j) {
                if (keys[i] == keys[j]) {
                    std::fprintf(stderr, "qwen4_bkey_encode collision for r=%d (%d vs %d)\n", r, i, j);
                    return 1;
                }
            }
        }
    }
    return 0;
}
