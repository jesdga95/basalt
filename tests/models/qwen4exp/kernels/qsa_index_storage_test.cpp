#include "basalt/models/qwen4exp/kernels/qsa.hpp"
#include <cstdio>

using namespace basalt::kernels;

int main() {
    if (!qsa_pooled_fp16(128,64) || qsa_pooled_fp16(128,128) ||
        qsa_pooled_fp16(128,256) || qsa_pooled_fp16(256,128)) return 1;
    if (qsa_pooled_row_bytes(128,64) != 256 || qsa_pooled_row_bytes(128,1280) != 512) return 2;
    std::puts("QSA index layout OK");
}
