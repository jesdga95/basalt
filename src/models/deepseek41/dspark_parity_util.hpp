// src/models/deepseek41/dspark_parity_util.hpp - what the DSpark parity program's files share: the failure count, the drafter's geometry, and the two check functions.
#pragma once

#include "basalt/core/device_copy.hpp"
#include "models/deepseek41/kernels/test_util.hpp"

#include <cstdint>
#include <cstring>
#include <random>
#include <vector>

namespace basalt::kernels {
struct NativeExpertLayout;
}

namespace dspark_parity_detail {

extern int failures;

constexpr int kT = 5, kK = 3, kE = 16, kIn = 5120, kFF = 2304, kOut = 5120;

template <class T>
bool same_bits(const std::vector<T>& a, const std::vector<T>& b) {
    return a.size() == b.size() && (a.empty() || std::memcmp(a.data(), b.data(), a.size() * sizeof(T)) == 0);
}

void dspark_iq2_replay(const basalt::kernels::NativeExpertLayout& layout, const dstest::Dev<uint8_t>& dw,
                      const dstest::Dev<uint8_t>& dxq, const dstest::Dev<uint8_t>& dgroup, const dstest::Dev<uint8_t>& scratch,
                      const dstest::Dev<float>& out, dstest::Dev<int32_t>& droutes, const std::vector<int32_t>& ids,
                      const std::vector<int32_t>& live, const std::vector<float>& got, cudaStream_t stream);
void dspark_parity_sampling(std::mt19937& rng, std::normal_distribution<float>& nd, cudaEvent_t e0, cudaEvent_t e1, cudaStream_t qs, int kV);
void dspark_parity_batch(std::mt19937& rng, std::normal_distribution<float>& nd, cudaEvent_t e0, cudaEvent_t e1, const dstest::Dev<uint8_t>& dg, const dstest::Dev<uint8_t>& du, const dstest::Dev<uint8_t>& dd, cudaStream_t qs, int kV, const dstest::Dev<uint16_t>& dw2, const dstest::Dev<float>& dcw);

}  // namespace dspark_parity_detail
using namespace dspark_parity_detail;
