// src/models/qwen4exp/kernels/lora.cu - see include/basalt/models/qwen4exp/kernels/lora.hpp.
//
// Storage mirrors cvec.cu: the host keeps the descriptors, and every device that holds the adapter keeps ONE
// contiguous A buffer and ONE B buffer (the factors were packed in that order by the loader), so a layer split
// copies two blocks per card instead of one allocation per module.
#include "basalt/core/device_copy.hpp"
#include "basalt/models/qwen4exp/kernels/lora.hpp"

#include <cuda_bf16.h>
#include <cuda_fp16.h>
#include <cuda_runtime.h>

#include <climits>
#include <cmath>
#include <limits>
#include <utility>
#include <vector>

namespace basalt::kernels {
namespace {

// the tables on every device that holds them (a layer split applies the adapter on several)
constexpr int kDevices = 64;
// One block a row: the rank intermediates are the block's shared memory, so the rank has a real bound.  It is checked
// at upload (and again here) and refused explicitly - v1 never skips a target it cannot apply.
constexpr int kLoraThreads = 256;
constexpr int kLoraWarps = kLoraThreads >> 5;
constexpr int kLoraMaxRank = 1024;   // 4 KiB of shared floats
constexpr int64_t kLoraOutTile = 4096;
struct DevTables {
    uint16_t* a = nullptr;
    uint16_t* b = nullptr;
    int* on = nullptr;
    size_t a_bytes = 0, b_bytes = 0;
};
DevTables g_dev[kDevices];

struct Item { int64_t layer; int module; int64_t in, out, rank; float scale; size_t a_off, b_off; };
std::vector<Item> g_items;          // host descriptors, in upload order
std::vector<uint16_t> g_a_host, g_b_host;
float g_scale = 1.0f;
uint32_t g_module_mask = 0;
bool g_on_host = false;

int cur_device() {
    int d = 0;
    if (cudaGetDevice(&d) != cudaSuccess || d < 0 || d >= kDevices) d = 0;
    return d;
}

bool is_item(const Item& it, int64_t layer, int module) { return it.layer == layer && it.module == module; }

bool count_of(int64_t a, int64_t b, uint64_t& out) {
    if (a <= 0 || b <= 0) return false;
    const uint64_t ua = (uint64_t) a, ub = (uint64_t) b;
    if (ua > (std::numeric_limits<uint64_t>::max)() / ub) return false;
    out = ua * ub;
    return true;
}

template <class T> __device__ __forceinline__ float activation(T v);
template <> __device__ __forceinline__ float activation<float>(float v) { return v; }
template <> __device__ __forceinline__ float activation<__half>(__half v) { return __half2float(v); }
template <> __device__ __forceinline__ float activation<__nv_bfloat16>(__nv_bfloat16 v) { return __bfloat162float(v); }

template <class DstT> __device__ __forceinline__ void accumulate(DstT* p, float d);
template <> __device__ __forceinline__ void accumulate<float>(float* p, float d) { *p += d; }
template <> __device__ __forceinline__ void accumulate<__nv_bfloat16>(__nv_bfloat16* p, float d) {
    *p = __float2bfloat16(__bfloat162float(*p) + d);
}

/// y[row, :] += scale * B[row_off : row_off + row_count, :] (A x[row, :]), tiled across output rows so wide
/// projections (such as output.weight) spread across SMs without extra allocations.  `rx` is the block's shared
/// memory.  The switch is read on the device so a captured graph serves both states.
template <class SrcT, class DstT>
__global__ void lora_apply_kernel(const SrcT* __restrict__ x, int64_t x_ld, DstT* __restrict__ dst, int64_t dst_ld,
                                  const __nv_bfloat16* __restrict__ a, const __nv_bfloat16* __restrict__ b,
                                  int in, int row_off, int row_count, int rank, int out_tile, float scale,
                                  const int* on) {
    if (on == nullptr || *on == 0 || scale == 0.0f) return;
    extern __shared__ float rx[];
    const int64_t row = blockIdx.x;
    const int warp = (int) (threadIdx.x >> 5);
    const int lane = (int) (threadIdx.x & 31);
    const int o_begin = (int) ((int64_t) blockIdx.y * out_tile);
    const int o_end = o_begin + out_tile < row_count ? o_begin + out_tile : row_count;
    const SrcT* xr = x + row * x_ld;
    // Coalesced warp-per-rank dot products: lanes stride contiguously across `in`.
    for (int j = warp; j < rank; j += kLoraWarps) {
        const __nv_bfloat16* ar = a + (size_t) j * in;
        float acc = 0.0f;
        for (int i = lane; i < in; i += 32) acc += __bfloat162float(ar[i]) * activation<SrcT>(xr[i]);
        for (int off = 16; off > 0; off >>= 1) acc += __shfl_xor_sync(0xffffffffu, acc, off);
        if (lane == 0) rx[j] = acc;
    }
    __syncthreads();
    DstT* dr = dst + row * dst_ld;
    // Coalesced warp-per-output-row dot products: lanes stride contiguously across `rank`.
    for (int o = o_begin + warp; o < o_end; o += kLoraWarps) {
        const __nv_bfloat16* br = b + (size_t) (row_off + o) * rank;
        float acc = 0.0f;
        for (int j = lane; j < rank; j += 32) acc += __bfloat162float(br[j]) * rx[j];
        for (int off = 16; off > 0; off >>= 1) acc += __shfl_xor_sync(0xffffffffu, acc, off);
        if (lane == 0) accumulate<DstT>(dr + o, scale * acc);
    }
}

template <class SrcT, class DstT>
void launch_lora(const dim3& grid, size_t smem, void* stream, const void* x, int64_t x_ld, void* dst, int64_t dst_ld,
                 const LoraFactor& f, int64_t row_off, int64_t count, int64_t out_tile, const int* on) {
    lora_apply_kernel<SrcT, DstT><<<grid, kLoraThreads, smem, (cudaStream_t) stream>>>(
        (const SrcT*) x, x_ld, (DstT*) dst, dst_ld, (const __nv_bfloat16*) f.a, (const __nv_bfloat16*) f.b,
        (int) f.in, (int) row_off, (int) count, (int) f.rank, (int) out_tile, f.scale, on);
}

bool upload_here(std::string& err) {
    DevTables& t = g_dev[cur_device()];
    if (t.on != nullptr) return true;
    const int flag = g_on_host ? 1 : 0;
    t.a_bytes = g_a_host.size() * sizeof(uint16_t);
    t.b_bytes = g_b_host.size() * sizeof(uint16_t);
    const size_t a_alloc = t.a_bytes == 0 ? 1 : t.a_bytes;   // cudaMalloc(0) is an error, and an empty pair is legal
    const size_t b_alloc = t.b_bytes == 0 ? 1 : t.b_bytes;
    if (cudaMalloc(&t.a, a_alloc) != cudaSuccess || cudaMalloc(&t.b, b_alloc) != cudaSuccess ||
        cudaMalloc(&t.on, sizeof(int)) != cudaSuccess ||
        (t.a_bytes != 0 && basalt::core::device_copy(t.a, g_a_host.data(), t.a_bytes, cudaMemcpyHostToDevice) != cudaSuccess) ||
        (t.b_bytes != 0 && basalt::core::device_copy(t.b, g_b_host.data(), t.b_bytes, cudaMemcpyHostToDevice) != cudaSuccess) ||
        basalt::core::device_copy(t.on, &flag, sizeof(int), cudaMemcpyHostToDevice) != cudaSuccess ||
        cudaStreamSynchronize(nullptr) != cudaSuccess) {
        if (t.a != nullptr) cudaFree(t.a);
        if (t.b != nullptr) cudaFree(t.b);
        if (t.on != nullptr) cudaFree(t.on);
        err = "lora: device allocation failed";
        t = DevTables{};
        return false;
    }
    return true;
}

}  // namespace

bool lora_upload(std::vector<LoraItem> items, float scale, std::string& err) {
    if (!std::isfinite(scale)) { err = "lora: scale is not finite"; return false; }
    if (items.empty()) { err = "lora: the adapter has no supported factors"; return false; }
    // Validate the whole adapter on the host BEFORE any device is freed or written: a bad factor must not leave the
    // run reporting a partially loaded adapter.
    const uint64_t size_max = (uint64_t) (std::numeric_limits<size_t>::max)();
    uint64_t a_total = 0, b_total = 0;
    for (const LoraItem& it : items) {
        if (!std::isfinite(it.scale) || !std::isfinite(scale * it.scale)) {
            err = "lora: factor scale is not finite";
            return false;
        }
        if (it.rank > kLoraMaxRank || it.in > INT_MAX || it.out > INT_MAX) {
            err = "lora: a factor's rank exceeds the kernel's " + std::to_string(kLoraMaxRank) +
                  " or its width exceeds int";
            return false;
        }
        uint64_t a_count = 0, b_count = 0;
        const bool valid_layer = it.module == kLoraOutput ? it.layer == -1 : it.layer >= 0;
        if (!valid_layer || it.module < 0 || it.module >= kLoraModules || !count_of(it.rank, it.in, a_count) ||
            !count_of(it.out, it.rank, b_count) || a_count != (uint64_t) it.a.size() ||
            b_count != (uint64_t) it.b.size() || a_count > size_max - a_total || b_count > size_max - b_total) {
            err = "lora: bad factor sizes";
            return false;
        }
        a_total += a_count;
        b_total += b_count;
    }
    int prev = 0;   // a new adapter replaces the old one on every device
    cudaGetDevice(&prev);
    for (int d = 0; d < kDevices; ++d) {
        if (g_dev[d].on == nullptr) continue;
        cudaSetDevice(d);
        cudaDeviceSynchronize();
        cudaFree(g_dev[d].a);
        cudaFree(g_dev[d].b);
        cudaFree(g_dev[d].on);
        g_dev[d] = DevTables{};
    }
    cudaSetDevice(prev);
    g_items.clear();
    g_a_host.clear();
    g_b_host.clear();
    g_module_mask = 0;
    g_a_host.reserve((size_t) a_total);
    g_b_host.reserve((size_t) b_total);
    for (LoraItem& it : items) {
        Item d{it.layer, it.module, it.in, it.out, it.rank, scale * it.scale, g_a_host.size(), g_b_host.size()};
        g_a_host.insert(g_a_host.end(), it.a.begin(), it.a.end());
        g_b_host.insert(g_b_host.end(), it.b.begin(), it.b.end());
        g_module_mask |= (1u << it.module);
        g_items.push_back(d);
    }
    g_scale = scale;
    g_on_host = true;
    if (!upload_here(err)) {
        g_items.clear();
        g_a_host.clear();
        g_b_host.clear();
        g_module_mask = 0;
        g_on_host = false;
        g_scale = 1.0f;
        return false;
    }
    return true;
}

bool lora_lookup(int64_t layer, int module, LoraFactor& out) {
    const DevTables& t = g_dev[cur_device()];
    if (t.on == nullptr) return false;
    for (const Item& it : g_items) {
        if (!is_item(it, layer, module)) continue;
        out.a = t.a + it.a_off;
        out.b = t.b + it.b_off;
        out.in = it.in;
        out.out = it.out;
        out.rank = it.rank;
        out.scale = it.scale;
        out.module = it.module;
        return true;
    }
    return false;
}

float lora_scale() { return g_scale; }
bool lora_loaded() { return !g_items.empty(); }
bool lora_has_module(int module) {
    return module >= 0 && module < kLoraModules && (g_module_mask & (1u << module)) != 0;
}

bool lora_replicate(std::string& err) { return g_items.empty() || upload_here(err); }

bool lora_apply_range_typed(int64_t layer, int module, int64_t row_off, int64_t row_count, const void* x,
                            LoraDType x_type, int64_t x_ld, void* dst, LoraDType dst_type, int64_t dst_ld,
                            int64_t n_rows, void* stream, std::string& err) {
    if (!lora_loaded()) return true;
    if (module < 0 || module >= kLoraModules) { err = "lora: apply names no supported module"; return false; }
    LoraFactor f;
    if (!lora_lookup(layer, module, f)) {
        // the adapter may simply not name this module (valid: every layer need not carry one), but an item it does
        // name must be on THIS device.
        for (const Item& it : g_items)
            if (is_item(it, layer, module)) {
                err = std::string("lora: ") + (layer >= 0 ? "blk." + std::to_string((long long) layer) + "." : "") +
                      lora_module_name(module) + " is not uploaded on this device";
                return false;
            }
        return true;
    }
    if (n_rows <= 0) return true;
    const int64_t count = row_count < 0 ? f.out : row_count;
    if (row_off < 0 || count <= 0 || row_off > f.out || count > f.out - row_off) {
        err = "lora: apply slice exceeds the factor's output rows";
        return false;
    }
    if (x == nullptr || dst == nullptr || x_ld < f.in || dst_ld < count) {
        err = "lora: apply buffers do not hold the factor's shape";
        return false;
    }
    if (f.scale == 0.0f) return true;
    const size_t smem = (size_t) f.rank * sizeof(float);
    const int64_t wide_tiles = (count + kLoraOutTile - 1) / kLoraOutTile;
    const int64_t out_tile = (count > 16384 || n_rows * wide_tiles >= 32) ? kLoraOutTile : (n_rows == 1 ? 128 : 256);
    const int64_t out_tiles = (count + out_tile - 1) / out_tile;
    if (f.rank <= 0 || f.rank > kLoraMaxRank || smem > 48u * 1024u ||
        n_rows > (int64_t) (std::numeric_limits<unsigned>::max)() || out_tiles > 65535) {
        err = "lora: apply shape exceeds the kernel's bound";
        return false;
    }
    const int* on = g_dev[cur_device()].on;
    if (on == nullptr) {
        err = std::string("lora: ") + (layer >= 0 ? "blk." + std::to_string((long long) layer) + "." : "") +
              lora_module_name(module) + " has no device table on this card";
        return false;
    }
    const dim3 grid((unsigned) n_rows, (unsigned) out_tiles);
    if (dst_type == kLoraF32) {
        if (x_type == kLoraF32) launch_lora<float, float>(grid, smem, stream, x, x_ld, dst, dst_ld, f, row_off, count, out_tile, on);
        else if (x_type == kLoraF16) launch_lora<__half, float>(grid, smem, stream, x, x_ld, dst, dst_ld, f, row_off, count, out_tile, on);
        else if (x_type == kLoraBf16) launch_lora<__nv_bfloat16, float>(grid, smem, stream, x, x_ld, dst, dst_ld, f, row_off, count, out_tile, on);
        else { err = "lora: unsupported source dtype"; return false; }
    } else if (dst_type == kLoraBf16) {
        if (x_type == kLoraF32) launch_lora<float, __nv_bfloat16>(grid, smem, stream, x, x_ld, dst, dst_ld, f, row_off, count, out_tile, on);
        else if (x_type == kLoraF16) launch_lora<__half, __nv_bfloat16>(grid, smem, stream, x, x_ld, dst, dst_ld, f, row_off, count, out_tile, on);
        else if (x_type == kLoraBf16) launch_lora<__nv_bfloat16, __nv_bfloat16>(grid, smem, stream, x, x_ld, dst, dst_ld, f, row_off, count, out_tile, on);
        else { err = "lora: unsupported source dtype"; return false; }
    } else {
        err = "lora: unsupported destination dtype";
        return false;
    }
    const cudaError_t e = cudaGetLastError();
    if (e != cudaSuccess) {
        err = std::string("lora: apply launch: ") + cudaGetErrorString(e);
        return false;
    }
    return true;
}

bool lora_apply_typed(int64_t layer, int module, const void* x, LoraDType x_type, int64_t x_ld, void* dst,
                      LoraDType dst_type, int64_t dst_ld, int64_t n_rows, void* stream, std::string& err) {
    return lora_apply_range_typed(layer, module, 0, -1, x, x_type, x_ld, dst, dst_type, dst_ld, n_rows, stream, err);
}

bool lora_apply_range(int64_t layer, int module, int64_t row_off, int64_t row_count, const void* x, bool x_f16,
                      int64_t x_ld, float* dst, int64_t dst_ld, int64_t n_rows, void* stream, std::string& err) {
    return lora_apply_range_typed(layer, module, row_off, row_count, x, x_f16 ? kLoraF16 : kLoraF32, x_ld, dst,
                                  kLoraF32, dst_ld, n_rows, stream, err);
}

bool lora_apply(int64_t layer, int module, const void* x, bool x_f16, int64_t x_ld,
                float* dst, int64_t dst_ld, int64_t n_rows, void* stream, std::string& err) {
    return lora_apply_range(layer, module, 0, -1, x, x_f16, x_ld, dst, dst_ld, n_rows, stream, err);
}

bool lora_set_enabled(bool on) {
    if (g_items.empty() || on == g_on_host) return true;
    int prev = 0;
    cudaGetDevice(&prev);
    const int v = on ? 1 : 0;
    bool ok = true;
    for (int d = 0; d < kDevices; ++d) {
        if (g_dev[d].on == nullptr) continue;
        cudaSetDevice(d);
        // nothing in flight may still read the flag
        if (cudaDeviceSynchronize() != cudaSuccess ||
            basalt::core::device_copy(g_dev[d].on, &v, sizeof(int), cudaMemcpyHostToDevice) != cudaSuccess)
            ok = false;
    }
    cudaSetDevice(prev);
    // Report the failure instead of claiming a switch some device did not take.
    if (ok) g_on_host = on;
    return ok;
}

bool lora_enabled() { return !g_items.empty() && g_on_host; }

}  // namespace basalt::kernels
