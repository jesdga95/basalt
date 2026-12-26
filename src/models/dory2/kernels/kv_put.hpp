// src/models/dory2/kernels/kv_put.hpp - see kv_put.cu: the key and value rows of many chats into the fp16 cache.
#pragma once

#include <cuda_runtime.h>

#include <cstdint>

namespace basalt::models::dory2 {

constexpr int kKvLanes = 64;

/// Lanes of one launch: lane l is consecutive rows of one chat, rows first[l] .. first[l] + rows[l] - 1 of k and v,
/// written to the cells pos0[l] .. of its cache k[l] and v[l] ([cell][kvd] fp16).
struct KvLanes {
    int n = 0;
    int first[kKvLanes]{}, rows[kKvLanes]{};
    uint16_t* k[kKvLanes]{};
    uint16_t* v[kKvLanes]{};
};

/// Every lane's rows of k and v, rounded to fp16 as f32_to_f16_bulk rounds them; one launch for both.
///   k, v [span][kvd] f32   pos0 [n] int32 on the device: the first cell of each lane
void kv_put_lanes(const float* k, const float* v, int kvd, const KvLanes& lanes, const int32_t* pos0,
                  cudaStream_t stream);

}  // namespace basalt::models::dory2
