// Sparse MLA cache layouts shared by the planner, target and drafter.
#pragma once

#include <initializer_list>
#include <string_view>

namespace basalt::models::hy4flash {

// Values are persisted in saved cells. Preserve the original FP8, F32 and FP16 identifiers.
enum class KvRow : int { Fp8 = 1, F32 = 2, Fp16 = 3, Int8 = 4, Nvfp4 = 5 };

constexpr bool kv_packed(KvRow row) {
    return row == KvRow::Fp8 || row == KvRow::Int8 || row == KvRow::Nvfp4;
}

#ifdef __CUDACC__
__host__ __device__
#endif
constexpr int kv_row_bytes(KvRow row) {
    switch (row) {
        case KvRow::Fp16: return 576 * 2;
        case KvRow::F32: return 576 * 4;
        case KvRow::Fp8: return 512 + 4 * 4 + 128;
        case KvRow::Int8: return 512 + 16 * 4 + 128;
        case KvRow::Nvfp4: return 256 + 32 + 128;
    }
    return 0;
}

constexpr const char* kv_row_name(KvRow row) {
    switch (row) {
        case KvRow::Fp16: return "fp16";
        case KvRow::F32: return "f32";
        case KvRow::Fp8: return "fp8";
        case KvRow::Int8: return "int8";
        case KvRow::Nvfp4: return "nvfp4";
    }
    return "";
}

// The adapter validates explicit values before planning or loading.
constexpr KvRow kv_row_format(std::string_view value) {
    for (auto row : {KvRow::Fp8, KvRow::F32, KvRow::Int8, KvRow::Nvfp4})
        if (value == kv_row_name(row)) return row;
    return KvRow::Fp16;
}

}  // namespace basalt::models::hy4flash
