#include "basalt/models/qwen4exp/kernels/qsa.hpp"
#include <cstdio>

using namespace basalt::kernels;

constexpr QsaPoolLayout fp32{QsaPoolStorage::FP32}, fp16{QsaPoolStorage::FP16}, e4m3{QsaPoolStorage::E4M3};
static_assert(fp32.row_bytes(128) == 512 && fp16.row_bytes(128) == 256 && e4m3.row_bytes(128) == 128);
static_assert(fp32.snapshot_tag() == 0 && fp16.snapshot_tag() == 32 && e4m3.snapshot_tag() == 64);
static_assert(qsa_pool_pitch_bytes(1280) == fp32.pitch_bytes(128, 10));
static_assert(qsa_pool_pitch_bytes(64) == fp16.pitch_bytes(128, 1));
static_assert(e4m3.pitch_bytes(128, 10) == 1280);

int main() {
    if (!qsa_pooled_fp16(128,64) || qsa_pooled_fp16(128,128) ||
        qsa_pooled_fp16(128,256) || qsa_pooled_fp16(256,128)) return 1;
    if (qsa_pooled_row_bytes(128,64) != 256 || qsa_pooled_row_bytes(128,1280) != 512) return 2;
    std::puts("QSA index layout OK");
}
