// src/prefill/moe_iq.cu - Host dispatch and grouping/quantization kernels for prefill_iq.
#include "moe_iq_internal.hpp"

#include "basalt/log.hpp"

#include <algorithm>
#include <cstdlib>
#include <mutex>

namespace basalt::prefill::iq {
namespace {

using detail::AB;
using detail::kFmtCount;
using detail::kOutRows;
using detail::LaunchFn;
using detail::SetupFn;
using detail::Tables;

void ck(cudaError_t e, const char* what) {
    if (e != cudaSuccess) {
        basalt::log::error("basalt", "prefill moe_iq: %s: %s", what, cudaGetErrorString(e));
        std::exit(1);
    }
}

void check_experts(int n_expert, const char* fn) {
    if (n_expert > kMaxExperts) {
        basalt::log::error("basalt", "prefill moe_iq: %s: n_expert=%d exceeds kMaxExperts=%d", fn, n_expert,
                           kMaxExperts);
        std::exit(1);
    }
}

void check_geom(const Geom& g, bool gu, const char* fn) {
    if (g.n_embd <= 0 || g.n_ff <= 0 || (g.n_embd % 256) != 0 || (g.n_ff % 256) != 0) {
        basalt::log::error("basalt", "prefill moe_iq: %s: n_embd=%d n_ff=%d must be positive multiples of 256", fn,
                           g.n_embd, g.n_ff);
        std::exit(1);
    }
    if (gu) {
        const size_t min_gu = (size_t) (g.n_embd / 256) * (size_t) detail::block_bytes(g.gu_type);
        if (min_gu == 0 || g.gu_row < min_gu || (g.gu_row & 1u) != 0 || (g.up_off & 1u) != 0) {
            basalt::log::error("basalt", "prefill moe_iq: %s: invalid gu_row=%zu (min %zu) or up_off=%zu", fn,
                               g.gu_row, min_gu, g.up_off);
            std::exit(1);
        }
    } else {
        const size_t min_d = (size_t) (g.n_ff / 256) * (size_t) detail::block_bytes(g.d_type);
        if (min_d == 0 || g.d_row < min_d || (g.d_row & 1u) != 0 || (g.down_off & 1u) != 0) {
            basalt::log::error("basalt", "prefill moe_iq: %s: invalid d_row=%zu (min %zu) or down_off=%zu", fn,
                               g.d_row, min_d, g.down_off);
            std::exit(1);
        }
    }
}

unsigned blocks(int64_t n, int per) { return (unsigned) ((n + per - 1) / per); }

// One warp per 64 values: stores 64 int8 codes + {d0, d1} (8 B pad to 80 B for 16-byte alignment).
__global__ void quant_act_kernel(const float* __restrict__ x, int64_t nblk, uint8_t* __restrict__ xa) {
    const int64_t w = (int64_t) blockIdx.x * (blockDim.x / 32) + (threadIdx.x >> 5);
    const int lane = threadIdx.x & 31;
    if (w >= nblk) return;
    const float v0 = x[w * 64 + lane], v1 = x[w * 64 + 32 + lane];
    float a0 = fabsf(v0), a1 = fabsf(v1);
#pragma unroll
    for (int o = 16; o > 0; o >>= 1) {
        a0 = fmaxf(a0, __shfl_xor_sync(0xffffffffu, a0, o));
        a1 = fmaxf(a1, __shfl_xor_sync(0xffffffffu, a1, o));
    }
    const int q0 = a0 >= 1e-36f ? __float2int_rn(v0 * (127.0f / a0)) : 0;
    const int q1 = a1 >= 1e-36f ? __float2int_rn(v1 * (127.0f / a1)) : 0;
    uint8_t* out = xa + w * AB;
    out[lane] = (uint8_t) (int8_t) q0;
    out[32 + lane] = (uint8_t) (int8_t) q1;
    if (lane == 0) *(float2*) (out + 64) = make_float2(a0 / 127.0f, a1 / 127.0f);
}

// GPU grouping against a device blob-pointer table (nullptr = expert skipped for this slice).
__global__ void count_blobs_kernel(const int32_t* __restrict__ ids, int64_t n, int E,
                                   const void* const* __restrict__ blobs, int32_t* __restrict__ cnt) {
    extern __shared__ int32_t hist[];
    for (int e = threadIdx.x; e < E; e += blockDim.x) hist[e] = 0;
    __syncthreads();
    for (int64_t i = (int64_t) blockIdx.x * blockDim.x + threadIdx.x; i < n; i += (int64_t) gridDim.x * blockDim.x) {
        const int e = ids[i];
        if ((unsigned) e < (unsigned) E && blobs[e] != nullptr) atomicAdd(&hist[e], 1);
    }
    __syncthreads();
    for (int e = threadIdx.x; e < E; e += blockDim.x)
        if (hist[e]) atomicAdd(&cnt[e], hist[e]);
}

__device__ int block_excl_sum(int v, int* total, int* sh) {
    const int lane = threadIdx.x & 31, w = threadIdx.x >> 5, nw = blockDim.x >> 5;
    int x = v;
#pragma unroll
    for (int o = 1; o < 32; o <<= 1) {
        const int y = __shfl_up_sync(0xffffffffu, x, o);
        if (lane >= o) x += y;
    }
    if (lane == 31) sh[w] = x;
    __syncthreads();
    if (w == 0) {
        int s = lane < nw ? sh[lane] : 0;
#pragma unroll
        for (int o = 1; o < 32; o <<= 1) {
            const int y = __shfl_up_sync(0xffffffffu, s, o);
            if (lane >= o) s += y;
        }
        sh[lane] = s;
    }
    __syncthreads();
    const int r = x - v + (w > 0 ? sh[w - 1] : 0);
    *total = sh[nw - 1];
    __syncthreads();
    return r;
}

__global__ void scan_tiles_kernel(Tables tb, int E) {
    __shared__ int sh[32];
    const int e = threadIdx.x;
    const int c = e < E ? tb.cnt[e] : 0;
    const int nt = (c + kTileRows - 1) / kTileRows;
    int rows = 0, tiles = 0;
    const int o = block_excl_sum(c, &rows, sh);
    const int to = block_excl_sum(nt, &tiles, sh);
    if (e < E) {
        tb.off[e] = o;
        tb.fill[e] = o;
        tb.ts[e] = to;
        for (int i = 0; i < nt; ++i) tb.tiles[to + i] = make_int2(e, o + i * kTileRows);
    }
    if (e == 0) {
        tb.off[E] = rows;
        tb.ts[E] = tiles;
    }
}

__global__ void scan_bounds_kernel(const int32_t* __restrict__ bounds, Tables tb, int E) {
    __shared__ int sh[32];
    const int e = threadIdx.x;
    const int o = e < E ? bounds[e] : 0;
    const int c = e < E ? (bounds[e + 1] - o) : 0;
    const int nt = (c + kTileRows - 1) / kTileRows;
    int tiles = 0;
    const int to = block_excl_sum(nt, &tiles, sh);
    if (e < E) {
        tb.off[e] = o;
        tb.ts[e] = to;
        for (int i = 0; i < nt; ++i) tb.tiles[to + i] = make_int2(e, o + i * kTileRows);
    }
    if (e == 0) {
        tb.off[E] = bounds[E];
        tb.ts[E] = tiles;
    }
}

__global__ void place_blobs_kernel(const int32_t* __restrict__ ids, int64_t n, int k, int E,
                                   const void* const* __restrict__ blobs, Tables tb, int32_t* __restrict__ slot,
                                   int32_t* __restrict__ src, const int32_t* __restrict__ base_off) {
    const int64_t i = (int64_t) blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= n) return;
    const int e = ids[i];
    if ((unsigned) e >= (unsigned) E || blobs[e] == nullptr) return;
    const int p = atomicAdd(&tb.fill[e], 1);
    const int base = base_off ? *base_off : 0;
    slot[i] = base + p;
    src[p] = (int32_t) (i / k);
}

constexpr int kMaxDevs = 64;

struct DevInfo {
    bool base_done = false;
    bool base_ok = false;
    bool sm75 = false;
    int sms = 0;
    bool fmt_done[kFmtCount]{};
    bool fmt_ok[kFmtCount]{};
    int occ_gu[kFmtCount]{};
    int occ_dn[kFmtCount]{};
};

std::mutex g_mu;
DevInfo g_dev[kMaxDevs];

constexpr SetupFn kSetup[kFmtCount] = {
    detail::setup_iq_q2k,   detail::setup_iq_iq1s,  detail::setup_iq_iq2xxs, detail::setup_iq_iq2xs,
    detail::setup_iq_iq2s,  detail::setup_iq_iq3xxs, detail::setup_iq_iq3s,
};

constexpr LaunchFn kLaunch[kFmtCount] = {
    detail::launch_iq_q2k,   detail::launch_iq_iq1s,  detail::launch_iq_iq2xxs, detail::launch_iq_iq2xs,
    detail::launch_iq_iq2s,  detail::launch_iq_iq3xxs, detail::launch_iq_iq3s,
};

// Lazily validates device capability and configures SMEM/occupancy only for the requested format index.
bool ensure_fmt(int fi, bool& sm75_out, int& sms_out, int& occ_gu_out, int& occ_dn_out) {
    int dev = 0;
    if (cudaGetDevice(&dev) != cudaSuccess || dev < 0 || dev >= kMaxDevs || fi < 0 || fi >= kFmtCount) {
        cudaGetLastError();
        return false;
    }
    std::lock_guard<std::mutex> lk(g_mu);
    DevInfo& d = g_dev[dev];
    if (!d.base_done) {
        d.base_done = true;
        int major = 0, minor = 0;
        if (cudaDeviceGetAttribute(&major, cudaDevAttrComputeCapabilityMajor, dev) == cudaSuccess &&
            cudaDeviceGetAttribute(&minor, cudaDevAttrComputeCapabilityMinor, dev) == cudaSuccess &&
            cudaDeviceGetAttribute(&d.sms, cudaDevAttrMultiProcessorCount, dev) == cudaSuccess && d.sms > 0) {
            const int cc = major * 10 + minor;
            if (cc >= 80) {
                d.sm75 = false;
                d.base_ok = true;
            } else if (cc >= 75) {
                d.sm75 = true;
                d.base_ok = true;
            } else {
                basalt::log::error("basalt", "prefill moe_iq: device %d (sm_%d) is below minimum sm_75", dev, cc);
            }
        } else {
            cudaGetLastError();
        }
    }
    if (!d.base_ok) return false;
    if (!d.fmt_done[fi]) {
        d.fmt_done[fi] = true;
        d.fmt_ok[fi] = kSetup[fi](d.sm75, d.occ_gu[fi], d.occ_dn[fi]);
        if (!d.fmt_ok[fi]) {
            basalt::log::error("basalt", "prefill moe_iq: format idx=%d failed setup on device %d (sm75=%d)", fi, dev,
                               (int) d.sm75);
            cudaGetLastError();
        }
    }
    if (!d.fmt_ok[fi]) return false;
    sm75_out = d.sm75;
    sms_out = d.sms;
    occ_gu_out = d.occ_gu[fi];
    occ_dn_out = d.occ_dn[fi];
    return true;
}

}  // namespace

bool supported(int gu_type, int d_type, int n_embd, int n_ff, int n_expert) {
    if (n_embd <= 0 || n_ff <= 0 || (n_embd % 256) != 0 || (n_ff % 256) != 0) return false;
    if (n_expert <= 0 || n_expert > kMaxExperts) return false;
    const int gi = detail::fmt_index(gu_type);
    const int di = detail::fmt_index(d_type);
    if (gi < 0 || di < 0) return false;
    bool sm75 = false;
    int sms = 0, og = 0, od = 0;
    return ensure_fmt(gi, sm75, sms, og, od) && ensure_fmt(di, sm75, sms, og, od);
}

size_t act_bytes(int64_t rows, int64_t cols) {
    if (rows <= 0 || cols <= 0) return 0;
    return (size_t) rows * (size_t) (cols / 64) * AB;
}

size_t group_bytes(int64_t n_pairs, int n_expert) {
    const int64_t np = std::max<int64_t>(0, n_pairs);
    const int ne = std::max(0, n_expert);
    const size_t tiles = (size_t) (np + kTileRows - 1) / kTileRows + (size_t) ne;
    return (detail::tiles_at(ne) + tiles * sizeof(int2) + 15) / 16 * 16;
}

const int32_t* group_total_ptr(const void* scratch, int n_expert) {
    const int32_t* p = (const int32_t*) scratch;
    return p + n_expert + n_expert;  // tb.off[n_expert]
}

void quantize_act(const float* x, int64_t rows, int64_t cols, void* xa, void* stream) {
    if (rows <= 0 || cols <= 0) return;
    if ((cols & 63) != 0) {
        basalt::log::error("basalt", "prefill moe_iq: quantize_act cols=%lld is not a multiple of 64",
                           (long long) cols);
        std::exit(1);
    }
    const int64_t nblk = rows * (cols / 64);
    quant_act_kernel<<<blocks(nblk, 8), 256, 0, (cudaStream_t) stream>>>(x, nblk, (uint8_t*) xa);
    ck(cudaGetLastError(), "quantize_act");
}

void group(const int32_t* ids, int64_t n_pairs, int k, int n_expert, const void* const* blobs, void* scratch,
           int32_t* slot, int32_t* src, const int32_t* base_off, void* stream) {
    if (n_expert <= 0) return;
    check_experts(n_expert, "group");
    const cudaStream_t s = (cudaStream_t) stream;
    const Tables tb = detail::tables(scratch, n_expert);
    if (n_pairs <= 0) {
        ck(cudaMemsetAsync(tb.off + n_expert, 0, sizeof(int32_t), s), "group zero off");
        ck(cudaMemsetAsync(tb.ts + n_expert, 0, sizeof(int32_t), s), "group zero ts");
        return;
    }
    if (k <= 0) {
        basalt::log::error("basalt", "prefill moe_iq: group k=%d must be positive", k);
        std::exit(1);
    }
    ck(cudaMemsetAsync(tb.cnt, 0, (size_t) n_expert * sizeof(int32_t), s), "group memset");
    const unsigned cg = std::min(blocks(n_pairs, 256 * 8), 256u);
    count_blobs_kernel<<<cg, 256, (size_t) n_expert * sizeof(int32_t), s>>>(ids, n_pairs, n_expert, blobs, tb.cnt);
    int scan_th = 32;
    while (scan_th < n_expert) scan_th <<= 1;
    scan_tiles_kernel<<<1, scan_th, 0, s>>>(tb, n_expert);
    place_blobs_kernel<<<blocks(n_pairs, 256), 256, 0, s>>>(ids, n_pairs, k, n_expert, blobs, tb, slot, src, base_off);
    ck(cudaGetLastError(), "group");
}

void group_from_bounds(const int32_t* bounds, int n_expert, void* scratch, void* stream) {
    if (n_expert <= 0) return;
    check_experts(n_expert, "group_from_bounds");
    const cudaStream_t s = (cudaStream_t) stream;
    const Tables tb = detail::tables(scratch, n_expert);
    int scan_th = 32;
    while (scan_th < n_expert) scan_th <<= 1;
    scan_bounds_kernel<<<1, scan_th, 0, s>>>(bounds, tb, n_expert);
    ck(cudaGetLastError(), "group_from_bounds");
}

void gate_up(const Geom& g, int n_expert, int64_t n_pairs, const void* const* blobs, void* scratch, const void* xa,
             const int32_t* src, void* ha, void* stream) {
    if (n_pairs <= 0 || n_expert <= 0) return;
    check_experts(n_expert, "gate_up");
    const int gi = detail::fmt_index(g.gu_type);
    bool sm75 = false;
    int sms = 0, occ_gu = 0, occ_dn = 0;
    if (!ensure_fmt(gi, sm75, sms, occ_gu, occ_dn)) {
        basalt::log::error("basalt", "prefill moe_iq: unsupported gate/up format %d", g.gu_type);
        std::exit(1);
    }
    check_geom(g, true, "gate_up");
    const cudaStream_t s = (cudaStream_t) stream;
    const Tables tb = detail::tables(scratch, n_expert);
    int* ctr = detail::item_counters(scratch, n_expert);
    ck(cudaMemsetAsync(ctr, 0, 2 * sizeof(int), s), "gate_up counters");
    const int64_t tiles = (n_pairs + kTileRows - 1) / kTileRows + n_expert;
    const unsigned max_gu = (unsigned) std::max(1, sms * occ_gu);
    const unsigned gr_gu = (unsigned) std::min<int64_t>(tiles * ((2 * g.n_ff) / kOutRows), max_gu);
    kLaunch[gi](sm75, true, gr_gu, g, n_expert, blobs, tb, xa, src, ha, nullptr, nullptr, ctr, s);
    ck(cudaGetLastError(), "gate_up");
}

void down(const Geom& g, int n_expert, int64_t n_pairs, const void* const* blobs, void* scratch, const void* ha,
          float* dm, const int32_t* base_off, void* stream) {
    if (n_pairs <= 0 || n_expert <= 0) return;
    check_experts(n_expert, "down");
    const int di = detail::fmt_index(g.d_type);
    bool sm75 = false;
    int sms = 0, occ_gu = 0, occ_dn = 0;
    if (!ensure_fmt(di, sm75, sms, occ_gu, occ_dn)) {
        basalt::log::error("basalt", "prefill moe_iq: unsupported down format %d", g.d_type);
        std::exit(1);
    }
    check_geom(g, false, "down");
    const cudaStream_t s = (cudaStream_t) stream;
    const Tables tb = detail::tables(scratch, n_expert);
    int* ctr = detail::item_counters(scratch, n_expert);
    const int64_t tiles = (n_pairs + kTileRows - 1) / kTileRows + n_expert;
    const unsigned max_dn = (unsigned) std::max(1, sms * occ_dn);
    const unsigned gr_dn = (unsigned) std::min<int64_t>(tiles * (g.n_embd / kOutRows), max_dn);
    kLaunch[di](sm75, false, gr_dn, g, n_expert, blobs, tb, ha, nullptr, nullptr, dm, base_off, ctr + 1, s);
    ck(cudaGetLastError(), "down");
}

void run(const Geom& g, int n_expert, int64_t n_pairs, const void* const* blobs, void* scratch, const void* xa,
         const int32_t* src, void* ha, float* dm, const int32_t* base_off, void* stream) {
    gate_up(g, n_expert, n_pairs, blobs, scratch, xa, src, ha, stream);
    down(g, n_expert, n_pairs, blobs, scratch, ha, dm, base_off, stream);
}

}  // namespace basalt::prefill::iq
