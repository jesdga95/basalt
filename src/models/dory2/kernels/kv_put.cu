// src/models/dory2/kernels/kv_put.cu - see kv_put.hpp: the key and value rows of many chats into the fp16 cache.
//
// One thread per element. The grid is (kvd blocks, the longest lane, 2 * lanes): z = 2 * lane + (0 for k, 1 for v),
// and a lane's threads past its rows return.
#include "models/dory2/kernels/kv_put.hpp"

#include "basalt/kernels/f16_bits.hpp"
#include "basalt/kernels/pdl.hpp"

#include <cuda_runtime.h>

namespace basalt::models::dory2 {

using basalt::kernels::f16_from_f32;
using basalt::kernels::launch_pdl;
using basalt::kernels::pdl_launch_dependents;
using basalt::kernels::pdl_wait;
namespace {

constexpr int kPutThreads = 256;

__global__ void __launch_bounds__(kPutThreads)
kv_put_kernel(const float* __restrict__ k, const float* __restrict__ v, int kvd, KvLanes lanes,
              const int32_t* __restrict__ pos0) {
    pdl_launch_dependents();
    pdl_wait();
    const int l = blockIdx.z / 2;
    const bool is_v = blockIdx.z & 1;
    const int t = blockIdx.y;
    const size_t c = (size_t) blockIdx.x * kPutThreads + threadIdx.x;
    if (t >= lanes.rows[l] || c >= (size_t) kvd) return;
    const float* src = (is_v ? v : k) + (size_t) (lanes.first[l] + t) * kvd + c;
    uint16_t* dst = (is_v ? lanes.v[l] : lanes.k[l]) + (size_t) (pos0[l] + t) * kvd + c;
    *dst = f16_from_f32(*src);
}

}  // namespace

void kv_put_lanes(const float* k, const float* v, int kvd, const KvLanes& lanes, const int32_t* pos0,
                  cudaStream_t stream) {
    if (lanes.n <= 0 || lanes.n > kKvLanes || kvd <= 0 || !k || !v || !pos0) return;
    int rows = 0;
    for (int l = 0; l < lanes.n; ++l) {
        if (lanes.first[l] < 0 || lanes.rows[l] <= 0 || !lanes.k[l] || !lanes.v[l]) return;
        rows = lanes.rows[l] > rows ? lanes.rows[l] : rows;
    }
    const dim3 grid((kvd + kPutThreads - 1) / kPutThreads, rows, 2 * lanes.n);
    launch_pdl(kv_put_kernel, grid, dim3(kPutThreads), 0, stream, k, v, kvd, lanes, pos0);
}

}  // namespace basalt::models::dory2
