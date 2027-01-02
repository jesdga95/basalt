// src/models/qwen4exp/kernels/kv_stream.cu - see include/basalt/models/qwen4exp/kernels/kv_stream.hpp.
#include "kv_stream_resolve.cuh"

namespace basalt::kernels {
namespace {

// Grid (chunks, queries): block (c, q) walks chunk c of query q's ids.
__global__ void __launch_bounds__(RT) resolve_kernel(KvStreamMap m, const int32_t* __restrict__ ids,
                                                     const int32_t* __restrict__ steps, int cap, int page_size) {
    pdl_launch_dependents();
    pdl_wait();
    resolve_part(m, ids + (long long) blockIdx.y * cap, steps + (long long) blockIdx.y * kStepCount, 1, cap, page_size,
                 (int) blockIdx.x, (int) gridDim.x, (int) (gridDim.x * gridDim.y));
}

// Blocks blk, blk + nblk, ... of a copy: each copies one missed block's runs from the host copy into its slot, 16 B
// per thread.
__device__ void copy_misses(const KvStreamMap& m, const Runs& r, int blk, int nblk) {
    const int need = m.ctl[2];
    for (int k = blk; k < need; k += nblk) {
        const long long b = m.miss_block[k], sl = m.miss_slot[k];
        for (int a = 0; a < r.n; ++a) {
            const uint4* src = reinterpret_cast<const uint4*>(r.src[a] + b * r.len[a]);
            uint4* dst = reinterpret_cast<uint4*>(r.dst[a] + sl * r.len[a]);
            for (int i = threadIdx.x; i < r.len[a] / 16; i += blockDim.x) dst[i] = src[i];
        }
    }
}

__global__ void copy_kernel(KvStreamMap m, Runs r) {
    pdl_launch_dependents();
    pdl_wait();
    copy_misses(m, r, blockIdx.x, gridDim.x);
}

// Grid (chunks, segments): block (c, j) walks chunk c of segment j's rows, which resolve into its slot's map. A segment
// without a slot or rows, or a resident slot (null map), does nothing. The segments name distinct slots, so no two
// segments touch one map.
__global__ void __launch_bounds__(RT) resolve_seg_kernel(QsaSegTable t, const int32_t* __restrict__ ids,
                                                         const int32_t* __restrict__ steps, int cap, int page_size) {
    pdl_launch_dependents();
    pdl_wait();
    const QsaSeg sg = t.segs[blockIdx.y];
    if (sg.slot < 0 || sg.len <= 0) return;
    const KvStreamMap m = t.slots[sg.slot].map;
    if (m.ctl == nullptr) return;
    resolve_part(m, ids + (long long) sg.first * cap, steps + (long long) sg.first * kStepCount, sg.len, cap, page_size,
                 (int) blockIdx.x, (int) gridDim.x, (int) gridDim.x);
}

// Grid (copy blocks, segments): segment blockIdx.y's misses into its slot's pool.
__global__ void copy_seg_kernel(QsaSegTable t, QsaShapes s) {
    pdl_launch_dependents();
    pdl_wait();
    const QsaSeg sg = t.segs[blockIdx.y];
    if (sg.slot < 0 || sg.len <= 0) return;
    const QsaSegSlot& sl = t.slots[sg.slot];
    if (sl.map.ctl == nullptr) return;
    const Runs r = sl.k_pool != nullptr ? runs_fp16(sl.pools(), sl.host, s)
                   : sl.k_q80 != nullptr ? runs_k8v5(sl.pools(), sl.host, s)
                   : sl.k_q4 != nullptr ? runs_q4(sl.pools(), sl.host, s)
                                        : runs_int8(sl.pools(), sl.host, s);
    copy_misses(sl.map, r, blockIdx.x, gridDim.x);
}

__global__ void reset_kernel(KvStreamMap m) {
    const long long i0 = (long long) blockIdx.x * blockDim.x + threadIdx.x, st = (long long) gridDim.x * blockDim.x;
    for (long long i = i0; i < m.n_blocks; i += st) m.page_table[i] = -1;
    for (long long i = i0; i < m.n_slots; i += st) {
        m.slot_block[i] = -1;
        m.slot_stamp[i] = -1;
        m.slot_ref[i] = 0;
    }
    if (i0 < kKvCtlInts) m.ctl[i0] = 0;
}

__global__ void ring_kernel(int32_t* table, long long n_blocks, long long n_slots) {
    for (long long i = (long long) blockIdx.x * blockDim.x + threadIdx.x; i < n_blocks;
         i += (long long) gridDim.x * blockDim.x)
        table[i] = (int32_t) (i % n_slots);
}

}  // namespace

uint64_t kv_block_bytes(const QsaShapes& s, int fmt) {
    const uint64_t rows = (uint64_t) (s.n_head_kv * s.page_size);
    if (fmt == kKvK8V5) return rows * kv_k8v5_bytes_per_head((int) s.head_dim);
    if (fmt == kKvQ4) return rows * kv_q4_bytes_per_head((int) s.head_dim) * 2;
    return fmt == kKvInt8 ? rows * (uint64_t) s.head_dim * 2 + rows * (uint64_t) (s.head_dim / KV_Q8_GROUP) * 2 * 2
                : rows * (uint64_t) s.head_dim * 2 * 2;
}

bool kv_stream_reset(const KvStreamMap& m, void* stream, std::string* err) {
    reset_kernel<<<128, 256, 0, (cudaStream_t) stream>>>(m);
    return check("reset", err);
}

void kv_stream_resolve(const KvStreamMap& m, const QsaAttnPools& slots, const KvHostPools& host, int fmt,
                       const int32_t* ids, const int32_t* steps, int64_t n_q, int64_t cap, const QsaShapes& s,
                       void* stream) {
    if (n_q <= 0) return;
    if (s.n_head_kv * s.page_size * (s.head_dim / KV_Q8_GROUP) * 2 % 16 != 0) {
        basalt::log::error("basalt", "kv_stream: a block's scale run must be a multiple of 16 bytes");
        std::exit(1);
    }
    // one sweep step looks at RT consecutive slots `(hand + thread) % n_slots`; with fewer slots than RT two
    // threads see the same slot and may both take it for two different misses.  The engine never streams with fewer
    // than qsa_kv_resident_min() / page_size slots - 5,120 for an 8-row window, more as the window widens - so this
    // is a guard, not a limit.
    if (m.n_slots < kKvStreamMinSlots) {
        basalt::log::error("basalt", "kv_stream: %lld slots is fewer than the resolve block (%d): the clock sweep would take a "
                             "slot twice", (long long) m.n_slots, RT);
        std::exit(1);
    }
    launch_pdl(resolve_kernel, dim3((unsigned) ((cap + RT - 1) / RT), (unsigned) n_q), dim3(RT), 0, (cudaStream_t) stream,
               m, ids, steps, (int) cap, (int) s.page_size);
    check("resolve");
    launch_pdl(copy_kernel, dim3(96), dim3(128), 0, (cudaStream_t) stream, m, runs_of(slots, host, fmt, s));
    check("copy");
}

void kv_stream_resolve_seg(const QsaSegTable& t, const int32_t* ids, const int32_t* steps, int64_t cap,
                           const QsaShapes& s, void* stream) {
    static_assert(kKvStreamMinSlots == RT, "a streamed slot's pool holds at least one sweep step");
    if (t.n_seg <= 0) return;
    if (s.n_head_kv * s.page_size * (s.head_dim / KV_Q8_GROUP) * 2 % 16 != 0) {
        basalt::log::error("basalt", "kv_stream: a block's scale run must be a multiple of 16 bytes");
        std::exit(1);
    }
    // the slots' pool sizes live in the device table: the caller holds every streamed slot to kKvStreamMinSlots
    launch_pdl(resolve_seg_kernel, dim3((unsigned) ((cap + RT - 1) / RT), (unsigned) t.n_seg), dim3(RT), 0,
               (cudaStream_t) stream, t, ids, steps, (int) cap, (int) s.page_size);
    check("resolve seg");
    launch_pdl(copy_seg_kernel, dim3(96, (unsigned) t.n_seg), dim3(128), 0, (cudaStream_t) stream, t, s);
    check("copy seg");
}

void kv_ring_table(int32_t* page_table, int64_t n_blocks, int64_t n_slots, void* stream) {
    ring_kernel<<<64, 256, 0, (cudaStream_t) stream>>>(page_table, n_blocks, n_slots);
    check("ring table");
}

void kv_ring_restore(const QsaAttnPools& slots, const KvHostPools& host, int fmt, int64_t b0, int64_t b1,
                     int64_t n_slots, const QsaShapes& s, void* stream) {
    const Runs r = runs_of(slots, host, fmt, s);
    for (int64_t b = b0; b < b1;) {
        const int64_t sl = b % n_slots, run = std::min<int64_t>(b1 - b, n_slots - sl);   // up to the ring's end
        for (int a = 0; a < r.n; ++a)
            if (cudaMemcpyAsync(r.dst[a] + sl * r.len[a], r.src[a] + b * r.len[a], (size_t) (run * r.len[a]),
                                cudaMemcpyDefault, (cudaStream_t) stream) != cudaSuccess)
                check("ring restore");
        b += run;
    }
}

namespace {

cudaError_t copy_blocks_to_host(const Runs& r, int64_t host_b0, int64_t dev_b0, int64_t n_blocks, cudaStream_t stream) {
    for (int a = 0; a < r.n; ++a) {
        const cudaError_t e = cudaMemcpyAsync((void*) (r.src[a] + (size_t) host_b0 * (size_t) r.len[a]),
                                              r.dst[a] + (size_t) dev_b0 * (size_t) r.len[a],
                                              (size_t) n_blocks * (size_t) r.len[a], cudaMemcpyDefault, stream);
        if (e != cudaSuccess) return e;
    }
    return cudaSuccess;
}

}  // namespace

void kv_ring_save(const QsaAttnPools& slots, const KvHostPools& host, int fmt, int64_t b0, int64_t b1, int64_t n_slots,
                  const QsaShapes& s, void* stream) {
    const Runs r = runs_of(slots, host, fmt, s);   // src: the host copy, dst: the ring
    for (int64_t b = b0; b < b1;) {
        const int64_t sl = b % n_slots, run = std::min<int64_t>(b1 - b, n_slots - sl);   // up to the ring's end
        if (copy_blocks_to_host(r, b, sl, run, (cudaStream_t) stream) != cudaSuccess) check("ring save");
        b += run;
    }
}

bool kv_stage_from_host(const QsaAttnPools& stage, const KvHostPools& host, int fmt, int64_t n_blocks,
                        const QsaShapes& s, void* stream) {
    if (host.ring_blocks > 0) {
        basalt::log::error("basalt", "kv_stream: stage from host requires linear host pools (ring_blocks=%lld)",
                           (long long) host.ring_blocks);
        return false;
    }
    if (n_blocks <= 0) return true;
    const Runs r = runs_of(stage, host, fmt, s);
    for (int a = 0; a < r.n; ++a) {
        const cudaError_t e = cudaMemcpyAsync(r.dst[a], r.src[a], (size_t) (n_blocks * r.len[a]), cudaMemcpyDefault,
                                              (cudaStream_t) stream);
        if (e != cudaSuccess) {
            (void) cudaGetLastError();
            basalt::log::error("basalt", "kv_stream: stage from host: %s", cudaGetErrorString(e));
            return false;
        }
    }
    return true;
}

bool kv_save_to_host(const QsaAttnPools& stage, const KvHostPools& host, int fmt, int64_t b0, int64_t b1,
                     const QsaShapes& s, void* stream) {
    if (host.ring_blocks > 0) {
        basalt::log::error("basalt", "kv_stream: save to host requires linear host pools (ring_blocks=%lld)",
                           (long long) host.ring_blocks);
        return false;
    }
    if (b1 <= b0) return true;
    const Runs r = runs_of(stage, host, fmt, s);   // r.src: host copy, r.dst: staging pool
    const cudaError_t e = copy_blocks_to_host(r, b0, b0, b1 - b0, (cudaStream_t) stream);
    if (e != cudaSuccess) {
        (void) cudaGetLastError();
        basalt::log::error("basalt", "kv_stream: save to host: %s", cudaGetErrorString(e));
        return false;
    }
    return true;
}

namespace {

struct ResidentRuns {
    const uint8_t* src[4];
    const int32_t* page_table;
};

__device__ void mark_selected_history_stage(const int32_t* __restrict__ ids, const int32_t* __restrict__ steps,
                                            int64_t rows, int64_t cap, int64_t past, int cells_per_page,
                                            unsigned* __restrict__ mask, int64_t col, int lane, int64_t row0,
                                            int64_t row_step) {
    for (int64_t row = row0; row < rows; row += row_step) {
        const int width = steps[(size_t) row * kStepCount + kStepWidth];
        const int cell = (col < width && col < cap) ? ids[(size_t) row * cap + col] : -1;
        const int page = (cell >= 0 && cell < past) ? cell / cells_per_page : -1;
        const int previous = __shfl_up_sync(0xffffffffu, page, 1);
        if (page >= 0 && (lane == 0 || page != previous))
            atomicOr(mask + (page >> 5), 1u << (page & 31));
    }
}

__global__ void mark_selected_history(const int32_t* __restrict__ ids, const int32_t* __restrict__ steps, int64_t rows,
                                      int64_t cap, int64_t past, int cells_per_page, unsigned* __restrict__ mask) {
    const int64_t col = (int64_t) blockIdx.x * blockDim.x + threadIdx.x;
    const int lane = (int) (threadIdx.x & 31);
    mark_selected_history_stage(ids, steps, rows, cap, past, cells_per_page, mask, col, lane, blockIdx.y, gridDim.y);
}

__device__ void copy_selected_history_stage(const Runs& planes, const ResidentRuns& res,
                                            const uint32_t* __restrict__ mask, int pages, int cells_per_page,
                                            int kv_heads, int partial, int page, int lane) {
    if (page >= pages || !(mask[page >> 5] & (1u << (page & 31)))) return;
    const int sl = res.page_table != nullptr ? res.page_table[page] : -1;
    const bool from_res = sl >= 0;
    const size_t src_idx = from_res ? (size_t) sl : (size_t) page;
    const bool is_partial = (page + 1 == pages && partial != 0);
    if (!is_partial && planes.n == 4 && planes.len[0] == 2048 && planes.len[1] == 2048 && planes.len[2] == 64 &&
        planes.len[3] == 64) {
        // Standard INT8 page: copy all 4 planes with 4x ILP, pulling resident pages D2D and evicted pages via __ldcv.
        const uint4* ks = reinterpret_cast<const uint4*>((from_res ? res.src[0] : planes.src[0]) + src_idx * 2048u);
        const uint4* vs = reinterpret_cast<const uint4*>((from_res ? res.src[1] : planes.src[1]) + src_idx * 2048u);
        const uint4* kss = reinterpret_cast<const uint4*>((from_res ? res.src[2] : planes.src[2]) + src_idx * 64u);
        const uint4* vss = reinterpret_cast<const uint4*>((from_res ? res.src[3] : planes.src[3]) + src_idx * 64u);
        uint4* kd = reinterpret_cast<uint4*>(planes.dst[0] + (size_t) page * 2048u);
        uint4* vd = reinterpret_cast<uint4*>(planes.dst[1] + (size_t) page * 2048u);
        uint4* ksd = reinterpret_cast<uint4*>(planes.dst[2] + (size_t) page * 64u);
        uint4* vsd = reinterpret_cast<uint4*>(planes.dst[3] + (size_t) page * 64u);
        uint4 kv[4], vv[4], sv{};
        if (from_res) {
#pragma unroll
            for (int u = 0; u < 4; ++u) kv[u] = ks[lane + u * 32];
#pragma unroll
            for (int u = 0; u < 4; ++u) vv[u] = vs[lane + u * 32];
            if (lane < 4) sv = kss[lane];
            else if (lane < 8) sv = vss[lane - 4];
        } else {
#pragma unroll
            for (int u = 0; u < 4; ++u) kv[u] = __ldcv(ks + lane + u * 32);
#pragma unroll
            for (int u = 0; u < 4; ++u) vv[u] = __ldcv(vs + lane + u * 32);
            if (lane < 4) sv = __ldcv(kss + lane);
            else if (lane < 8) sv = __ldcv(vss + lane - 4);
        }
#pragma unroll
        for (int u = 0; u < 4; ++u) kd[lane + u * 32] = kv[u];
#pragma unroll
        for (int u = 0; u < 4; ++u) vd[lane + u * 32] = vv[u];
        if (lane < 4) ksd[lane] = sv;
        else if (lane < 8) vsd[lane - 4] = sv;
        return;
    }
    if (!is_partial && planes.n == 2 && planes.len[0] == 1152 && planes.len[1] == 1152) {
        // Standard packed 4-bit page: overlap both K and V loads.
        const uint4* ks = reinterpret_cast<const uint4*>((from_res ? res.src[0] : planes.src[0]) + src_idx * 1152u);
        const uint4* vs = reinterpret_cast<const uint4*>((from_res ? res.src[1] : planes.src[1]) + src_idx * 1152u);
        uint4* kd = reinterpret_cast<uint4*>(planes.dst[0] + (size_t) page * 1152u);
        uint4* vd = reinterpret_cast<uint4*>(planes.dst[1] + (size_t) page * 1152u);
        uint4 k0, k1, k2{}, v0, v1, v2{};
        if (from_res) {
            k0 = ks[lane]; k1 = ks[lane + 32];
            v0 = vs[lane]; v1 = vs[lane + 32];
            if (lane < 8) { k2 = ks[lane + 64]; v2 = vs[lane + 64]; }
        } else {
            k0 = __ldcv(ks + lane); k1 = __ldcv(ks + lane + 32);
            v0 = __ldcv(vs + lane); v1 = __ldcv(vs + lane + 32);
            if (lane < 8) { k2 = __ldcv(ks + lane + 64); v2 = __ldcv(vs + lane + 64); }
        }
        kd[lane] = k0; kd[lane + 32] = k1;
        vd[lane] = v0; vd[lane + 32] = v1;
        if (lane < 8) { kd[lane + 64] = k2; vd[lane + 64] = v2; }
        return;
    }
    for (int plane = 0; plane < planes.n; ++plane) {
        const int bytes = planes.len[plane];
        const uint8_t* src = (from_res ? res.src[plane] : planes.src[plane]) + src_idx * (size_t) bytes;
        uint8_t* dst = planes.dst[plane] + (size_t) page * (size_t) bytes;
        if (is_partial) {
            // The final old page can share cells with the just-appended chunk. Each KV head has its own cell axis.
            const int cell_bytes = bytes / (kv_heads * cells_per_page);
            for (int i = lane; i < bytes / 4; i += 32)
                if (((i * 4) / cell_bytes) % cells_per_page < partial)
                    reinterpret_cast<uint32_t*>(dst)[i] =
                        from_res ? reinterpret_cast<const uint32_t*>(src)[i]
                                 : __ldcv(reinterpret_cast<const uint32_t*>(src) + i);
        } else {
            const uint4* s4 = reinterpret_cast<const uint4*>(src);
            uint4* d4 = reinterpret_cast<uint4*>(dst);
            const int n4 = bytes >> 4;
            const int n4_vec = n4 & ~127;
            int i = lane;
            for (; i < n4_vec; i += 128) {
                uint4 v0, v1, v2, v3;
                if (from_res) {
                    v0 = s4[i]; v1 = s4[i + 32]; v2 = s4[i + 64]; v3 = s4[i + 96];
                } else {
                    v0 = __ldcv(s4 + i); v1 = __ldcv(s4 + i + 32);
                    v2 = __ldcv(s4 + i + 64); v3 = __ldcv(s4 + i + 96);
                }
                d4[i] = v0; d4[i + 32] = v1; d4[i + 64] = v2; d4[i + 96] = v3;
            }
            for (; i < n4; i += 32)
                d4[i] = from_res ? s4[i] : __ldcv(s4 + i);
        }
    }
}

__global__ void copy_selected_history(Runs planes, ResidentRuns res, const uint32_t* __restrict__ mask, int pages,
                                      int cells_per_page, int kv_heads, int partial) {
    const int lane = (int) (threadIdx.x & 31);
    const int page = (int) (blockIdx.x * (blockDim.x / 32) + threadIdx.x / 32);
    copy_selected_history_stage(planes, res, mask, pages, cells_per_page, kv_heads, partial, page, lane);
}

// The marked pages that a resident slot holds: copied device to device and unmarked, one warp a page.
__global__ void take_resident_pages(Runs planes, ResidentRuns res, uint32_t* __restrict__ mask, int pages,
                                    int cells_per_page, int kv_heads) {
    const int lane = (int) (threadIdx.x & 31);
    const int page = (int) (blockIdx.x * (blockDim.x / 32) + threadIdx.x / 32);
    if (page >= pages || res.page_table[page] < 0) return;
    copy_selected_history_stage(planes, res, mask, pages, cells_per_page, kv_heads, 0, page, lane);
    __syncwarp();   // every lane has read the mask
    if (lane == 0) atomicAnd(mask + (page >> 5), ~(1u << (page & 31)));
}

// Clears `mask` and marks the pages of [0, past) that the selections name.
cudaError_t mark_selected_pages(const int32_t* ids, const int32_t* steps, int64_t rows, int64_t cap, int64_t past,
                                int page_size, uint32_t* mask, cudaStream_t cs) {
    const int64_t pages = (past + page_size - 1) / page_size;
    if (const cudaError_t e = cudaMemsetAsync(mask, 0, (size_t) ((pages + 31) / 32) * sizeof(*mask), cs); e != cudaSuccess)
        return e;
    const unsigned gy = (unsigned) std::min<int64_t>(rows, 65535);
    mark_selected_history<<<dim3((unsigned) ((cap + 255) / 256), gy), 256, 0, cs>>>(ids, steps, rows, cap, past,
                                                                                    page_size, mask);
    return cudaPeekAtLastError();
}

}  // namespace

bool kv_stage_selected_ready(int fmt, const QsaShapes& s) {
    if (fmt != kKvF16 && fmt != kKvInt8 && fmt != kKvQ4 && fmt != kKvK8V5) return false;
    if (s.page_size <= 0 || s.n_head_kv <= 0 || s.head_dim <= 0) return false;
    if (fmt == kKvInt8 && (s.head_dim % KV_Q8_GROUP) != 0) return false;
    if (fmt == kKvQ4 && (s.head_dim % QK4_0) != 0) return false;
    if (fmt == kKvK8V5 && (s.head_dim % K8V5_BLOCK) != 0) return false;
    const Runs planes = runs_of(QsaAttnPools{}, KvHostPools{}, fmt, s);
    const int64_t rows_per_page = s.n_head_kv * s.page_size;
    for (int a = 0; a < planes.n; ++a)
        if (planes.len[a] <= 0 || (planes.len[a] % 16) != 0 || (planes.len[a] % rows_per_page) != 0 ||
            ((planes.len[a] / rows_per_page) % 4) != 0)
            return false;
    return planes.n > 0;
}

bool kv_stage_selected(const QsaAttnPools& stage, const KvHostPools& host, int fmt, const QsaShapes& s,
                       int64_t past, int64_t rows, int64_t cap, const int32_t* ids, const int32_t* steps,
                       uint32_t* page_mask, void* stream, const QsaAttnPools* resident) {
    if (host.ring_blocks > 0) {
        basalt::log::error("basalt", "kv_stream: kv_stage_selected requires linear host pools (ring_blocks=%lld)",
                           (long long) host.ring_blocks);
        return false;
    }
    if (!kv_stage_selected_ready(fmt, s)) {
        basalt::log::error("basalt", "kv_stream: kv_stage_selected geometry/format %d is unsupported", fmt);
        return false;
    }
    if (past <= 0 || rows <= 0 || cap <= 0) return true;
    if (ids == nullptr || steps == nullptr || page_mask == nullptr ||
        (((uintptr_t) ids | (uintptr_t) steps | (uintptr_t) page_mask) & 3u) != 0) {
        basalt::log::error("basalt", "kv_stream: kv_stage_selected ids/steps/page_mask pointers are null or misaligned");
        return false;
    }
    const Runs planes = runs_of(stage, host, fmt, s);
    for (int a = 0; a < planes.n; ++a) {
        if (planes.src[a] == nullptr || planes.dst[a] == nullptr ||
            (((uintptr_t) planes.src[a] | (uintptr_t) planes.dst[a]) & 15u) != 0) {
            basalt::log::error("basalt", "kv_stream: kv_stage_selected plane %d pointers are null or misaligned", a);
            return false;
        }
    }
    const int pages = (int) ((past + s.page_size - 1) / s.page_size);
    const auto cs = (cudaStream_t) stream;
    if (const cudaError_t e = mark_selected_pages(ids, steps, rows, cap, past, (int) s.page_size, page_mask, cs);
        e != cudaSuccess) {
        (void) cudaGetLastError();
        basalt::log::error("basalt", "kv_stream: marking selected history pages: %s", cudaGetErrorString(e));
        return false;
    }
    ResidentRuns res{};
    if (resident != nullptr && resident->page_table != nullptr && (((uintptr_t) resident->page_table) & 3u) == 0) {
        const Runs rr = runs_of(*resident, host, fmt, s);
        bool ok = rr.n == planes.n;
        for (int a = 0; ok && a < rr.n; ++a)
            ok = rr.dst[a] != nullptr && (((uintptr_t) rr.dst[a]) & 15u) == 0;
        if (ok) {
            for (int a = 0; a < rr.n; ++a) res.src[a] = rr.dst[a];
            res.page_table = resident->page_table;
        }
    }
    copy_selected_history<<<(unsigned) ((pages + 7) / 8), 256, 0, cs>>>(
        planes, res, page_mask, pages, (int) s.page_size, (int) s.n_head_kv, (int) (past % s.page_size));
    if (const cudaError_t e = cudaPeekAtLastError(); e != cudaSuccess) {
        (void) cudaGetLastError();
        basalt::log::error("basalt", "kv_stream: staging selected history pages: %s", cudaGetErrorString(e));
        return false;
    }
    return true;
}

KvStreamCounters kv_stream_counters(const KvStreamMap& m) {
    int32_t c[kKvCtlInts] = {};
    KvStreamCounters r;
    if (m.ctl == nullptr || basalt::core::device_copy(c, m.ctl, sizeof(c), cudaMemcpyDeviceToHost) != cudaSuccess) return r;
    const unsigned long long* u = reinterpret_cast<const unsigned long long*>(c + 4);
    r.misses = u[0];
    r.lookups = u[1];
    r.calls = u[2];
    r.overflow = c[3] != 0;
    return r;
}

namespace {

__device__ __forceinline__ unsigned long long disk_gtimer_ns() {
    unsigned long long t;
    asm volatile("mov.u64 %0, %%globaltimer;" : "=l"(t));
    return t;
}

__device__ __forceinline__ void copy_vec16(void* dst, const void* src, int bytes, int lane, int stride) {
    uint4* d = reinterpret_cast<uint4*>(dst);
    const uint4* s = reinterpret_cast<const uint4*>(src);
    const int n = bytes >> 4;
    for (int i = lane; i < n; i += stride) d[i] = s[i];
}

// NVFP4 disk blocks (kKvQ4): packed groups with their inline E4M3 scales, no scale runs. Same layout as the FP16
// helpers in kv_disk_fp16.cuh, on the pool's k_q4 / v_q4 planes.
__device__ __forceinline__ void q4_ring_copy(QsaAttnPools slots, KvHostPools host, int64_t rblk, int64_t dslot,
                                             const KvDiskDev& d) {
    copy_vec16(const_cast<uint8_t*>(slots.k_q4) + dslot * d.half_code_bytes,
               host.k_q4 + rblk * d.half_code_bytes, d.half_code_bytes, (int) threadIdx.x, (int) blockDim.x);
    copy_vec16(const_cast<uint8_t*>(slots.v_q4) + dslot * d.half_code_bytes,
               host.v_q4 + rblk * d.half_code_bytes, d.half_code_bytes, (int) threadIdx.x, (int) blockDim.x);
}

__device__ __forceinline__ void q4_staging_to_slot(const QsaAttnPools& slots, int64_t dslot, const uint8_t* src,
                                                   const KvDiskDev& d) {
    copy_vec16(const_cast<uint8_t*>(slots.k_q4) + dslot * d.half_code_bytes, src, d.half_code_bytes,
               (int) threadIdx.x, (int) blockDim.x);
    copy_vec16(const_cast<uint8_t*>(slots.v_q4) + dslot * d.half_code_bytes, src + d.half_code_bytes,
               d.half_code_bytes, (int) threadIdx.x, (int) blockDim.x);
}

__device__ __forceinline__ void q4_stage_to_packed(const QsaAttnPools& stage, int64_t sslot, uint8_t* dst,
                                                   const KvDiskDev& d) {
    copy_vec16(dst, stage.k_q4 + sslot * d.half_code_bytes, d.half_code_bytes, (int) threadIdx.x, (int) blockDim.x);
    copy_vec16(dst + d.half_code_bytes, stage.v_q4 + sslot * d.half_code_bytes, d.half_code_bytes,
               (int) threadIdx.x, (int) blockDim.x);
}

__device__ __forceinline__ void q4_packed_to_stage(const QsaAttnPools& stage, int64_t sslot, const uint8_t* src,
                                                   const KvDiskDev& d) {
    copy_vec16(const_cast<uint8_t*>(stage.k_q4) + sslot * d.half_code_bytes, src, d.half_code_bytes,
               (int) threadIdx.x, (int) blockDim.x);
    copy_vec16(const_cast<uint8_t*>(stage.v_q4) + sslot * d.half_code_bytes, src + d.half_code_bytes,
               d.half_code_bytes, (int) threadIdx.x, (int) blockDim.x);
}

__device__ void disk_prepare_part(const KvStreamMap& m, const KvDiskDev& d, int layer) {
    __shared__ int s_placed, s_overflow, s_disk_n, s_ring_n, s_invalid, s_already_failed;
    __shared__ int64_t s_flushed;
    if (threadIdx.x == 0) {
        s_placed = m.ctl[2];
        s_overflow = m.ctl[3];
    }
    __syncthreads();

    if (s_placed == 0 && s_overflow == 0) {
        if (threadIdx.x == 0) {
            d.dev_ctl->active_seq = 0;
            d.dev_ctl->ring_count = 0;
            d.dev_ctl->miss_count = 0;
            d.dev_ctl->prep_failed = 0;
            d.dev_ctl->wait_failed = 0;
        }
        return;
    }

    if (threadIdx.x == 0) {
        s_already_failed = d.doorbell->failed != 0 ? 1 : 0;
        s_flushed = d.flushed_blocks != nullptr ? *d.flushed_blocks : 0;
        s_disk_n = 0;
        s_ring_n = 0;
        s_invalid = 0;
    }
    __syncthreads();

    if (s_already_failed != 0) {
        if (threadIdx.x == 0) {
            d.dev_ctl->active_seq = 0;
            d.dev_ctl->ring_count = 0;
            d.dev_ctl->miss_count = 0;
            d.dev_ctl->prep_failed = 1;
            d.dev_ctl->wait_failed = 0;
        }
        return;
    }

    if (s_overflow != 0 || s_placed < 0 || s_placed > d.staging_blocks) {
        if (threadIdx.x == 0) {
            d.doorbell->active_seq = 0;
            d.doorbell->miss_count = 0;
            d.doorbell->failed = 1;
            __threadfence_system();
            d.dev_ctl->active_seq = 0;
            d.dev_ctl->ring_count = 0;
            d.dev_ctl->miss_count = 0;
            d.dev_ctl->prep_failed = 1;
            d.dev_ctl->wait_failed = 0;
        }
        return;
    }

    for (int i = (int) threadIdx.x; i < s_placed; i += (int) blockDim.x) {
        const int32_t blk = m.miss_block[i];
        const int32_t slot = m.miss_slot[i];
        if (blk < 0 || blk >= d.max_blocks || slot < 0) {
            atomicExch(&s_invalid, 1);
            continue;
        }
        if ((int64_t) blk < s_flushed) {
            const int idx = atomicAdd(&s_disk_n, 1);
            d.miss_blocks[idx] = blk;
            d.miss_slots[idx] = slot;
        } else {
            const int idx = atomicAdd(&s_ring_n, 1);
            d.ring_blocks[idx] = blk;
            d.ring_slots[idx] = slot;
        }
    }
    __syncthreads();

    if (threadIdx.x == 0) {
        if (s_invalid != 0) {
            d.doorbell->active_seq = 0;
            d.doorbell->miss_count = 0;
            d.doorbell->failed = 1;
            __threadfence_system();
            d.dev_ctl->active_seq = 0;
            d.dev_ctl->ring_count = 0;
            d.dev_ctl->miss_count = 0;
            d.dev_ctl->prep_failed = 1;
            d.dev_ctl->wait_failed = 0;
            return;
        }
        uint64_t active_seq = 0;
        if (s_disk_n > 0) {
            const uint64_t seq = d.doorbell->gpu_seq + 1;
            d.doorbell->gpu_seq = seq;
            d.doorbell->active_seq = seq;
            d.doorbell->layer = (uint32_t) layer;
            d.doorbell->miss_count = (uint32_t) s_disk_n;
            __threadfence_system();
            d.doorbell->req_seq = seq;
            __threadfence_system();
            active_seq = seq;
        }
        d.dev_ctl->active_seq = active_seq;
        d.dev_ctl->ring_count = s_ring_n;
        d.dev_ctl->miss_count = s_disk_n;
        d.dev_ctl->prep_failed = 0;
        d.dev_ctl->wait_failed = 0;
    }
}

__global__ void __launch_bounds__(RT) resolve_disk_kernel(KvStreamMap m, KvDiskDev d, int layer,
                                                          const int32_t* __restrict__ ids,
                                                          const int32_t* __restrict__ steps, int cap, int page_size) {
    pdl_launch_dependents();
    pdl_wait();
    if (!resolve_part(m, ids + (long long) blockIdx.y * cap, steps + (long long) blockIdx.y * kStepCount, 1, cap,
                      page_size, (int) blockIdx.x, (int) gridDim.x, (int) (gridDim.x * gridDim.y)))
        return;
    __syncthreads();
    disk_prepare_part(m, d, layer);
}

__global__ void disk_ring_wait_kernel(QsaAttnPools slots, KvHostPools host, KvDiskDev d, unsigned long long* abort_word,
                                      unsigned long long timeout_ns) {
    pdl_launch_dependents();
    pdl_wait();
    // Read only immutable prepare fields; wait failures are written to wait_failed for disk_copy_staging_kernel.
    const int prep_failed = d.dev_ctl->prep_failed;
    const int n_ring = (prep_failed == 0) ? d.dev_ctl->ring_count : 0;
    if (n_ring > 0) {
        const int half_scale_elems = d.half_scale_bytes / (int) sizeof(uint16_t);
        for (int idx = (int) blockIdx.x; idx < n_ring; idx += (int) gridDim.x) {
            const int64_t blk = (int64_t) d.ring_blocks[idx];
            const int64_t rblk = host.ring_blocks > 0 ? (blk % host.ring_blocks) : blk;
            const int64_t dslot = (int64_t) d.ring_slots[idx];
            if (d.fmt == kKvF16) { kv_disk_fp16::ring_copy(slots, host, rblk, dslot, d); continue; }
            if (d.fmt == kKvQ4) { q4_ring_copy(slots, host, rblk, dslot, d); continue; }
            copy_vec16(const_cast<int8_t*>(slots.k_q) + dslot * d.half_code_bytes,
                       host.k_q + rblk * d.half_code_bytes, d.half_code_bytes, (int) threadIdx.x, (int) blockDim.x);
            copy_vec16(const_cast<int8_t*>(slots.v_q) + dslot * d.half_code_bytes,
                       host.v_q + rblk * d.half_code_bytes, d.half_code_bytes, (int) threadIdx.x, (int) blockDim.x);
            copy_vec16(const_cast<uint16_t*>(slots.k_scale) + dslot * half_scale_elems,
                       host.k_scale + rblk * half_scale_elems, d.half_scale_bytes, (int) threadIdx.x,
                       (int) blockDim.x);
            copy_vec16(const_cast<uint16_t*>(slots.v_scale) + dslot * half_scale_elems,
                       host.v_scale + rblk * half_scale_elems, d.half_scale_bytes, (int) threadIdx.x,
                       (int) blockDim.x);
        }
        __syncthreads();
    }

    if (blockIdx.x != 0 || threadIdx.x != 0) return;
    if (prep_failed != 0) {
        if (abort_word != nullptr) {
            *abort_word = wait_abort_code_of(kWaitHostRelease, 1, __LINE__, 0);
            __threadfence_system();
        }
        return;
    }
    const uint64_t target = d.dev_ctl->active_seq;
    if (target == 0) return;

    if (d.doorbell->failed != 0) {
        d.dev_ctl->wait_failed = 1;
        if (abort_word != nullptr) {
            *abort_word = wait_abort_code_of(kWaitHostRelease, 1, __LINE__, 0);
            __threadfence_system();
        }
        return;
    }
    const unsigned long long t0 = disk_gtimer_ns();
    while (d.doorbell->done_seq < target) {
        if (d.doorbell->failed != 0) {
            d.dev_ctl->wait_failed = 1;
            if (abort_word != nullptr) {
                *abort_word = wait_abort_code_of(kWaitHostRelease, 1, __LINE__, 0);
                __threadfence_system();
            }
            return;
        }
        const unsigned long long elapsed = disk_gtimer_ns() - t0;
        if (elapsed >= kWaitPollNs &&
            wait_give_up(abort_word, elapsed, timeout_ns, wait_abort_code_of(kWaitHostRelease, 0, __LINE__, 0))) {
            d.doorbell->failed = 1;
            d.dev_ctl->wait_failed = 1;
            __threadfence_system();
            return;
        }
        __nanosleep(1000);
    }
    __threadfence_system();
    if (d.doorbell->failed != 0) {
        d.dev_ctl->wait_failed = 1;
        if (abort_word != nullptr) {
            *abort_word = wait_abort_code_of(kWaitHostRelease, 2, __LINE__, 0);
            __threadfence_system();
        }
    }
}

__global__ void disk_copy_staging_kernel(QsaAttnPools slots, KvDiskDev d) {
    pdl_launch_dependents();
    pdl_wait();
    const KvDiskDevCtl ctl = *d.dev_ctl;
    const int n_disk = (ctl.prep_failed == 0 && ctl.wait_failed == 0) ? ctl.miss_count : 0;
    if (n_disk <= 0) return;
    const int half_scale_elems = d.half_scale_bytes / (int) sizeof(uint16_t);
    for (int idx = (int) blockIdx.x; idx < n_disk; idx += (int) gridDim.x) {
        const int64_t dslot = (int64_t) d.miss_slots[idx];
        const uint8_t* src_codes = d.stage_codes + (int64_t) idx * (int64_t) d.page_bytes;
        if (d.fmt == kKvF16) { kv_disk_fp16::staging_to_slot(slots, dslot, src_codes, d); continue; }
        if (d.fmt == kKvQ4) { q4_staging_to_slot(slots, dslot, src_codes, d); continue; }
        const uint16_t* src_scales = d.stage_scales + (int64_t) idx * 2 * half_scale_elems;
        copy_vec16(const_cast<int8_t*>(slots.k_q) + dslot * d.half_code_bytes, src_codes, d.half_code_bytes,
                   (int) threadIdx.x, (int) blockDim.x);
        copy_vec16(const_cast<int8_t*>(slots.v_q) + dslot * d.half_code_bytes, src_codes + d.half_code_bytes,
                   d.half_code_bytes, (int) threadIdx.x, (int) blockDim.x);
        copy_vec16(const_cast<uint16_t*>(slots.k_scale) + dslot * half_scale_elems, src_scales, d.half_scale_bytes,
                   (int) threadIdx.x, (int) blockDim.x);
        copy_vec16(const_cast<uint16_t*>(slots.v_scale) + dslot * half_scale_elems, src_scales + half_scale_elems,
                   d.half_scale_bytes, (int) threadIdx.x, (int) blockDim.x);
    }
}

__global__ void disk_pack_stage_kernel(QsaAttnPools stage, int64_t stage_off, int64_t count, KvDiskDev d) {
    const int half_scale_elems = d.half_scale_bytes / (int) sizeof(uint16_t);
    for (int64_t idx = (int64_t) blockIdx.x; idx < count; idx += (int64_t) gridDim.x) {
        const int64_t sslot = stage_off + idx;
        uint8_t* dst_codes = d.stage_codes + idx * (int64_t) d.page_bytes;
        if (d.fmt == kKvF16) { kv_disk_fp16::stage_to_packed(stage, sslot, dst_codes, d); continue; }
        if (d.fmt == kKvQ4) { q4_stage_to_packed(stage, sslot, dst_codes, d); continue; }
        uint16_t* dst_scales = d.stage_scales + idx * 2 * half_scale_elems;
        copy_vec16(dst_codes, stage.k_q + sslot * d.half_code_bytes, d.half_code_bytes, (int) threadIdx.x,
                   (int) blockDim.x);
        copy_vec16(dst_codes + d.half_code_bytes, stage.v_q + sslot * d.half_code_bytes, d.half_code_bytes,
                   (int) threadIdx.x, (int) blockDim.x);
        copy_vec16(dst_scales, stage.k_scale + sslot * half_scale_elems, d.half_scale_bytes, (int) threadIdx.x,
                   (int) blockDim.x);
        copy_vec16(dst_scales + half_scale_elems, stage.v_scale + sslot * half_scale_elems, d.half_scale_bytes,
                   (int) threadIdx.x, (int) blockDim.x);
    }
}

// Block idx of the staging buffers goes to stage block `stage_off + idx`, or to miss_slots[idx] when stage_off < 0.
__global__ void disk_unpack_stage_kernel(QsaAttnPools stage, int64_t stage_off, int64_t count, KvDiskDev d) {
    const int half_scale_elems = d.half_scale_bytes / (int) sizeof(uint16_t);
    for (int64_t idx = (int64_t) blockIdx.x; idx < count; idx += (int64_t) gridDim.x) {
        const int64_t sslot = stage_off < 0 ? (int64_t) d.miss_slots[idx] : stage_off + idx;
        const uint8_t* src_codes = d.stage_codes + idx * (int64_t) d.page_bytes;
        if (d.fmt == kKvF16) { kv_disk_fp16::packed_to_stage(stage, sslot, src_codes, d); continue; }
        if (d.fmt == kKvQ4) { q4_packed_to_stage(stage, sslot, src_codes, d); continue; }
        const uint16_t* src_scales = d.stage_scales + idx * 2 * half_scale_elems;
        copy_vec16(const_cast<int8_t*>(stage.k_q) + sslot * d.half_code_bytes, src_codes, d.half_code_bytes,
                   (int) threadIdx.x, (int) blockDim.x);
        copy_vec16(const_cast<int8_t*>(stage.v_q) + sslot * d.half_code_bytes, src_codes + d.half_code_bytes,
                   d.half_code_bytes, (int) threadIdx.x, (int) blockDim.x);
        copy_vec16(const_cast<uint16_t*>(stage.k_scale) + sslot * half_scale_elems, src_scales, d.half_scale_bytes,
                   (int) threadIdx.x, (int) blockDim.x);
        copy_vec16(const_cast<uint16_t*>(stage.v_scale) + sslot * half_scale_elems, src_scales + half_scale_elems,
                   d.half_scale_bytes, (int) threadIdx.x, (int) blockDim.x);
    }
}

}  // namespace

void kv_stream_resolve_disk(KvStreamMap m, const QsaAttnPools& slots, const KvHostPools& host, const KvDiskDev& disk,
                            int layer, const int32_t* ids, const int32_t* steps, int64_t n_q, int64_t cap,
                            const QsaShapes& s, void* stream) {
    if (disk.doorbell == nullptr || disk.dev_ctl == nullptr || m.ctl == nullptr || n_q <= 0 || cap <= 0) return;
    if (m.n_slots < RT) {
        basalt::log::error("basalt", "kv_stream_resolve_disk: %lld slots < %d resolve block", (long long) m.n_slots, RT);
        std::exit(1);
    }
    if ((disk.half_code_bytes % 16) != 0 || (disk.half_scale_bytes % 16) != 0) {
        basalt::log::error("basalt", "kv_stream_resolve_disk: a block's K/V runs must be multiples of 16 bytes");
        std::exit(1);
    }
    unsigned long long* abort_word = wait_abort_device_word();
    cudaStream_t cs = static_cast<cudaStream_t>(stream);
    launch_pdl(resolve_disk_kernel, dim3((unsigned) ((cap + RT - 1) / RT), (unsigned) n_q), dim3(RT), 0, cs, m, disk,
               layer, ids, steps, (int) cap, (int) s.page_size);
    check("resolve disk");
    launch_pdl(disk_ring_wait_kernel, dim3(96), dim3(128), 0, cs, slots, host, disk, abort_word,
               (unsigned long long) kKvDiskWaitTimeoutNs);
    check("disk ring wait");
    launch_pdl(disk_copy_staging_kernel, dim3(96), dim3(128), 0, cs, slots, disk);
    check("disk copy staging");
}

void kv_disk_pack_from_stage(const QsaAttnPools& stage, int64_t stage_off, int64_t count, const KvDiskDev& disk,
                             void* stream) {
    if (count <= 0) return;
    const unsigned blocks = (unsigned) std::min<int64_t>(count, 96);
    disk_pack_stage_kernel<<<blocks, 128, 0, static_cast<cudaStream_t>(stream)>>>(stage, stage_off, count, disk);
    check("disk pack stage");
}

void kv_disk_unpack_to_stage(const QsaAttnPools& stage, int64_t stage_off, int64_t count, const KvDiskDev& disk,
                             void* stream) {
    if (count <= 0) return;
    const unsigned blocks = (unsigned) std::min<int64_t>(count, 96);
    disk_unpack_stage_kernel<<<blocks, 128, 0, static_cast<cudaStream_t>(stream)>>>(stage, stage_off, count, disk);
    check("disk unpack stage");
}

void kv_disk_unpack_selected(const QsaAttnPools& stage, int64_t count, const KvDiskDev& disk, void* stream) {
    kv_disk_unpack_to_stage(stage, -1, count, disk, stream);
}

bool kv_disk_select_blocks(const QsaAttnPools& stage, const QsaAttnPools& resident, const QsaShapes& s,
                           int64_t n_blocks, int64_t rows, int64_t cap, const int32_t* ids, const int32_t* steps,
                           uint32_t* block_mask, void* stream, int fmt) {
    const auto cs = (cudaStream_t) stream;
    cudaError_t e = mark_selected_pages(ids, steps, rows, cap, n_blocks * s.page_size, (int) s.page_size, block_mask, cs);
    if (e == cudaSuccess && resident.page_table != nullptr) {
        const Runs planes = runs_of(stage, KvHostPools{}, fmt, s), slots = runs_of(resident, KvHostPools{}, fmt, s);
        ResidentRuns res{};
        for (int a = 0; a < slots.n; ++a) res.src[a] = slots.dst[a];
        res.page_table = resident.page_table;
        take_resident_pages<<<(unsigned) ((n_blocks + 7) / 8), 256, 0, cs>>>(planes, res, block_mask, (int) n_blocks,
                                                                             (int) s.page_size, (int) s.n_head_kv);
        e = cudaPeekAtLastError();
    }
    if (e == cudaSuccess) return true;
    (void) cudaGetLastError();
    basalt::log::error("basalt", "kv_stream: selecting disk blocks: %s", cudaGetErrorString(e));
    return false;
}

}  // namespace basalt::kernels
