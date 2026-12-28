// tests/cuda/turing_compat_test.cpp
// CPU-runnable unit test verifying:
//   1. Exactness of software E2M1 (FP4) -> IEEE 754 FP16 conversion for all 16 codes.
//   2. Exactness of software E4M3FN (FP8) -> IEEE 754 FP16 conversion for all 256 codes.
//   3. Packed vector helpers (e2m1x8_to_f16x2_bits, e4m3x4_to_f16x2_bits).
//   4. Runtime architecture classification and capability dispatch for sm_75..sm_121.
//   5. Turing cuda_cc.hpp package hint and peer checks.

#include "basalt/backend/cuda/dispatch/arch_dispatch.hpp"
#include "basalt/backend/cuda/turing/turing_arch.cuh"
#include "basalt/backend/cuda/turing/turing_fp_cvt.cuh"
#include "basalt/core/cuda_cc.hpp"

#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstdlib>

static float f16_bits_to_f32(uint16_t h) {
    const uint32_t sign = static_cast<uint32_t>(h & 0x8000u) << 16;
    const uint32_t exp = (h >> 10) & 0x1Fu;
    const uint32_t mant = h & 0x03FFu;
    uint32_t bits = 0;
    if (exp == 0) {
        if (mant == 0) {
            bits = sign;
        } else {
            // subnormal FP16
            uint32_t m = mant;
            int e = -14;
            while ((m & 0x0400u) == 0) {
                m <<= 1;
                --e;
            }
            m &= 0x03FFu;
            bits = sign | (static_cast<uint32_t>(e + 127) << 23) | (m << 13);
        }
    } else if (exp == 31) {
        bits = sign | 0x7F800000u | (mant << 13);
    } else {
        bits = sign | ((exp - 15 + 127) << 23) | (mant << 13);
    }
    float out;
    __builtin_memcpy(&out, &bits, sizeof(out));
    return out;
}

static int g_fails = 0;

static void check(bool cond, const char* msg) {
    if (!cond) {
        std::fprintf(stderr, "FAIL: %s\n", msg);
        ++g_fails;
    }
}

int main() {
    using namespace basalt::backend::cuda;
    using namespace basalt::backend::cuda::turing;

    // 1. Exhaustive E2M1 (FP4) -> FP16 test (all 16 values)
    const float expected_mag[8] = {0.0f, 0.5f, 1.0f, 1.5f, 2.0f, 3.0f, 4.0f, 6.0f};
    for (uint8_t c = 0; c < 16; ++c) {
        const uint16_t h = e2m1_to_f16_bits(c);
        const float got = f16_bits_to_f32(h);
        const float want = (c & 8) ? -expected_mag[c & 7] : expected_mag[c & 7];
        check(got == want && std::signbit(got) == std::signbit(want), "E2M1 exact conversion");
    }

    // 2. Exhaustive E4M3FN (FP8) -> FP16 test (all 256 values)
    for (uint32_t c = 0; c < 256; ++c) {
        const uint8_t code = static_cast<uint8_t>(c);
        const uint16_t h = e4m3_to_f16_bits(code);
        const float got = f16_bits_to_f32(h);
        const int s = (code & 0x80u) ? -1 : 1;
        const int exp = (code >> 3) & 0x0Fu;
        const int mant = code & 0x07u;
        if (exp == 15 && mant == 7) {
            check(std::isnan(got), "E4M3FN NaN maps to FP16 NaN");
        } else if (exp == 0) {
            const float want = s * std::ldexp(static_cast<float>(mant), -9);
            check(got == want && std::signbit(got) == (s < 0), "E4M3FN subnormal/zero exact conversion");
        } else {
            const float want = s * std::ldexp(1.0f + static_cast<float>(mant) / 8.0f, exp - 7);
            check(got == want, "E4M3FN normal exact conversion");
        }
    }

    // 3. Packed helpers
    uint32_t d[4]{};
    // bytes: [0x21 (0.5, 1.0), 0x43 (1.5, 2.0), 0xA9 (-0.5, -1.0), 0x76 (4.0, 6.0)]
    e2m1x8_to_f16x2_bits(0x76A94321u, d);
    check(f16_bits_to_f32(d[0] & 0xFFFFu) == 0.5f && f16_bits_to_f32(d[0] >> 16) == 1.0f, "packed e2m1x8 d[0]");
    check(f16_bits_to_f32(d[1] & 0xFFFFu) == 1.5f && f16_bits_to_f32(d[1] >> 16) == 2.0f, "packed e2m1x8 d[1]");
    check(f16_bits_to_f32(d[2] & 0xFFFFu) == -0.5f && f16_bits_to_f32(d[2] >> 16) == -1.0f, "packed e2m1x8 d[2]");
    check(f16_bits_to_f32(d[3] & 0xFFFFu) == 4.0f && f16_bits_to_f32(d[3] >> 16) == 6.0f, "packed e2m1x8 d[3]");

    uint32_t lo = 0, hi = 0;
    // E4M3FN: 0x38 = 1.0, 0x40 = 2.0, 0xB8 = -1.0, 0x7E = 448.0
    e4m3x4_to_f16x2_bits(0x7EB84038u, lo, hi);
    check(f16_bits_to_f32(lo & 0xFFFFu) == 1.0f && f16_bits_to_f32(lo >> 16) == 2.0f, "packed e4m3x4 lo");
    check(f16_bits_to_f32(hi & 0xFFFFu) == -1.0f && f16_bits_to_f32(hi >> 16) == 448.0f, "packed e4m3x4 hi");

    // 4. Architecture classification & dispatch
    const ArchCapabilities t4 = query_arch_capabilities(7, 5);
    check(t4.arch == GpuArch::Turing && t4.cc == 75, "Turing classification");
    check(t4.max_optin_smem_bytes == 64u * 1024u, "Turing 64 KiB max smem");
    check(t4.has_ldmatrix && t4.has_fp16_mma_1688 && t4.has_int8_mma_8816 && t4.has_cuda_graphs, "Turing supported features");
    check(!t4.has_cp_async && !t4.has_tma && !t4.has_mbarrier && !t4.has_clusters && !t4.has_pdl, "Turing unsupported features");
    check(!t4.has_native_bf16 && !t4.has_native_fp8 && !t4.has_native_fp4, "Turing unsupported precisions");
    check(smem_fits_turing(64u * 1024u) && !smem_fits_turing(99u * 1024u), "Turing smem bounds check");

    const ArchCapabilities ampere = query_arch_capabilities(8, 6);
    check(ampere.arch == GpuArch::Ampere && ampere.has_cp_async && ampere.has_fp16_mma_16816 && !ampere.has_tma, "Ampere caps");
    const ArchCapabilities ada = query_arch_capabilities(8, 9);
    check(ada.arch == GpuArch::Ada && ada.has_native_fp8 && !ada.has_native_fp4, "Ada caps");
    const ArchCapabilities hopper = query_arch_capabilities(9, 0);
    check(hopper.arch == GpuArch::Hopper && hopper.has_tma && hopper.has_pdl && !hopper.has_native_fp4, "Hopper caps");
    const ArchCapabilities bw = query_arch_capabilities(12, 0);
    check(bw.arch == GpuArch::Blackwell && bw.has_native_fp4 && bw.has_tma && bw.has_pdl, "Blackwell caps");

    // 5. cuda_cc.hpp helpers
    check(basalt::core::cuda_cc_package_hint(7, 5, 120).find("sm_75") != std::string::npos, "hint for sm_75 on sm_120 build");
    check(basalt::core::cuda_cc_package_hint(12, 0, 75).find("sm_120") != std::string::npos, "hint for sm_120 on sm_75 build");

    if (g_fails != 0) {
        std::fprintf(stderr, "FAILED with %d errors\n", g_fails);
        return 1;
    }
    std::printf("PASS: all Turing sm_75 conversion, packed helper, and dispatch checks succeeded.\n");
    return 0;
}
