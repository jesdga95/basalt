#pragma once

#include "basalt/artifact/gguf_reader.hpp"
#include "basalt/models/qwen4exp/decode/native_head.hpp"
#include "basalt/kernels/cpu/native_expert.hpp"
#include "basalt/kernels/cpu/expert.hpp"
#include "basalt/kernels/cpu/iq_avx512.hpp"
#include "basalt/kernels/cpu/iq_avx2.hpp"
#include "basalt/kernels/cpu/nvfp4_avx2.hpp"
#include "basalt/kernels/cpu/mxfp4_avx2.hpp"
#include "basalt/kernels/cpu/kq_avx2.hpp"
#include "basalt/kernels/cpu/expert_layout.hpp"
#include "basalt/kernels/iq_kernels.hpp"

#include "basalt/ggml/ggml.h"
#include "basalt/platform/compiler.hpp"

#include <cuda_runtime.h>

#include <algorithm>
#include <cctype>
#include <chrono>
#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <fstream>
#include <random>
#include <string>
#include <vector>

namespace cpu = basalt::kernels::cpu;

namespace native_expert_parity_test {

inline double rel(const std::vector<float>& a, const std::vector<float>& b) {
    double n = 0, d = 0;
    for (size_t i = 0; i < a.size(); ++i) { n += std::fabs((double) a[i] - b[i]); d += std::fabs((double) b[i]); }
    return n / (d + 1e-30);
}

inline double maxabs(const std::vector<float>& a, const std::vector<float>& b) {
    double m = 0;
    for (size_t i = 0; i < a.size(); ++i) m = std::max(m, std::fabs((double) a[i] - b[i]));
    return m;
}

inline double maxrel(const std::vector<float>& a, const std::vector<float>& b) {
    double m = 0;
    for (size_t i = 0; i < a.size(); ++i) {
        const double r = std::fabs((double) a[i] - b[i]) / (std::fabs((double) b[i]) + 1e-30);
        m = std::max(m, r);
    }
    return m;
}


constexpr int NT = 3, E = 7;
constexpr int64_t H = 2560, FF = 640;

// The x86 build's AVX2 or AVX-512 NVFP4 table; an Arm64 build has neither (and returns before asking).
inline const ggml_type_traits_cpu* x86_table(bool avx2, ggml_type t) {
    if constexpr (basalt::platform::kX86) {
        return avx2 ? ggml_get_type_traits_cpu_avx2(t) : ggml_get_type_traits_cpu_avx512(t);
    } else {
        (void) avx2;
        (void) t;
        return nullptr;
    }
}
inline const ggml_type_traits_cpu* x86_nvfp4_table(bool avx2) { return x86_table(avx2, GGML_TYPE_NVFP4); }

// Expert `e` of `layer` from an NVFP4 pack: a native experts.bin (its native_experts.txt beside it) or a .basalt
// (its `experts` section and `experts.layout`).  Blobs are layer-major, `blob` bytes each.
struct PackExpertLayout {   // `# experts v5: layer gu_type d_type offset blob_bytes`: per-layer base and blob size
    struct Layer { uint64_t gu, dn, offset, blob; };
    uint64_t base = 0, n_expert = 512;
    std::map<int, Layer> layers;
    bool find(int layer, Layer& out) const {
        const auto it = layers.find(layer);
        if (it == layers.end()) return false;
        out = it->second;
        return true;
    }
};

int check_blob(const cpu::NativeFmt& f, const std::vector<uint8_t>& blob, int seed, const std::string& label,
               cudaStream_t s);
int type_of(std::string name);
std::vector<uint8_t> synthetic_blob(const cpu::NativeFmt& f, int seed);
std::vector<uint8_t> synthetic_nvfp4_blob(const cpu::NativeFmt& f, int seed);
int check_nvfp4_cpu(const cpu::NativeFmt& f, const std::vector<uint8_t>& blob, int seed, const std::string& label,
                    cudaStream_t s);
bool read_pack_expert_layout(const std::string& path, PackExpertLayout& L);
bool read_pack_expert(const std::string& path, int layer, int e, const cpu::NativeFmt& f, std::vector<uint8_t>& out);
int check_q5_1_min(cudaStream_t s);
int check_bf16_embd(cudaStream_t s);
int check_cpu_pair(int gu, int dn, int seed);
int check_q6k_embd(cudaStream_t s);
int check_q8_embd_hot(cudaStream_t s);
int check_q8k_quant();
int check_mxfp4(int gu, int seed);
int check_gemma4(cudaStream_t s);
int check_gateless(cudaStream_t s);
int check_gateless_precise(cudaStream_t s);

}  // namespace native_expert_parity_test
