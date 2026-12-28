// src/models/qwen4exp/kernels/kv_stream_shared.cuh - cross-slot shared VRAM KV pool kernels & entry points.
// Included at the bottom of kv_stream.cu (single CUDA module, directly reusing disk_ring_wait/disk_copy_staging).
#pragma once

namespace basalt::kernels {
namespace {

unsigned shared_copy_grid_ctas() {
    static std::atomic<int> grid_of[64];   // two CTAs per multiprocessor
    int dev = 0;
    if (cudaGetDevice(&dev) != cudaSuccess || dev < 0 || dev >= 64) { cudaGetLastError(); dev = 0; }
    int gx = grid_of[dev].load(std::memory_order_acquire);
    if (gx == 0) {
        int sms = 0;
        if (cudaDeviceGetAttribute(&sms, cudaDevAttrMultiProcessorCount, dev) != cudaSuccess) { cudaGetLastError(); sms = 0; }
        gx = 2 * (sms > 0 ? sms : 48);
        grid_of[dev].store(gx, std::memory_order_release);
    }
    return static_cast<unsigned>(gx);
}

__device__ __forceinline__ bool resolve_shared_solo_part(const KvSharedMap& m, int32_t owner, const int32_t* ids,
                                                         const int32_t* steps, int cap, int page_size) {
    int32_t* pt = (owner >= 0 && owner < m.n_owners) ? m.page_tables[owner] : nullptr;
    return resolve_clock_part<true>(m, owner, pt, ids + (long long) blockIdx.y * cap,
                                    steps + (long long) blockIdx.y * kStepCount, 1, cap, page_size, (int) blockIdx.x,
                                    (int) gridDim.x, (int) (gridDim.x * gridDim.y));
}

__device__ __forceinline__ bool resolve_shared_seg_part(const KvSharedMap& m, const QsaSegTable& t, const int32_t* ids,
                                                        const int32_t* steps, int cap, int page_size) {
    const QsaSeg sg = t.segs[blockIdx.y];
    const int32_t owner = (sg.slot >= 0 && sg.len > 0) ? sg.slot : -1;
    int32_t* pt = owner >= 0 ? t.slots[owner].page_table : nullptr;
    return resolve_clock_part<true>(m, owner, pt, owner >= 0 ? (ids + (long long) sg.first * cap) : ids,
                                    owner >= 0 ? (steps + (long long) sg.first * kStepCount) : steps,
                                    owner >= 0 ? sg.len : 0, cap, page_size, (int) blockIdx.x, (int) gridDim.x,
                                    (int) (gridDim.x * gridDim.y));
}

__global__ void __launch_bounds__(RT) resolve_shared_solo_kernel(KvSharedMap m, int32_t owner, const int32_t* ids,
                                                                 const int32_t* steps, int cap, int page_size) {
    pdl_launch_dependents(); pdl_wait();
    resolve_shared_solo_part(m, owner, ids, steps, cap, page_size);
}

__global__ void __launch_bounds__(RT) resolve_shared_seg_kernel(KvSharedMap m, QsaSegTable t, const int32_t* ids,
                                                                const int32_t* steps, int cap, int page_size) {
    pdl_launch_dependents(); pdl_wait();
    resolve_shared_seg_part(m, t, ids, steps, cap, page_size);
}

__global__ void __launch_bounds__(128) copy_shared_solo_kernel(KvSharedMap m, Runs r) {
    pdl_launch_dependents(); pdl_wait();
    const int need = m.ctl[2];
    for (int k = (int) blockIdx.x; k < need; k += (int) gridDim.x)
        copy_runs_unrolled(r, m.miss_block[k], m.miss_slot[k]);
}

__global__ void __launch_bounds__(128) copy_shared_seg_kernel(KvSharedMap m, QsaSegTable t, QsaShapes s) {
    pdl_launch_dependents(); pdl_wait();
    const int need = m.ctl[2];
    for (int k = (int) blockIdx.x; k < need; k += (int) gridDim.x)
        copy_runs_unrolled(runs_from_slot(t.slots[m.miss_owner[k]], s), m.miss_block[k], m.miss_slot[k]);
}

__global__ void __launch_bounds__(RT) resolve_shared_disk_solo_kernel(KvSharedMap m, int32_t owner, KvDiskDev d,
                                                                      int stream_id, const int32_t* ids,
                                                                      const int32_t* steps, int cap, int page_size) {
    pdl_launch_dependents(); pdl_wait();
    if (!resolve_shared_solo_part(m, owner, ids, steps, cap, page_size)) return;
    __syncthreads();
    disk_prepare_common<false>(m, d, stream_id);
}

__global__ void __launch_bounds__(RT) resolve_shared_disk_seg_kernel(KvSharedMap m, QsaSegTable t, KvDiskDev d,
                                                                     int qsa_layer, const int32_t* ids,
                                                                     const int32_t* steps, int cap, int page_size) {
    pdl_launch_dependents(); pdl_wait();
    if (!resolve_shared_seg_part(m, t, ids, steps, cap, page_size)) return;
    __syncthreads();
    disk_prepare_common<true>(m, d, qsa_layer);
}

__global__ void __launch_bounds__(128) disk_ring_wait_shared_seg_kernel(QsaSegTable t, KvDiskDev d,
                                                                        unsigned long long* abort_word,
                                                                        unsigned long long timeout_ns) {
    pdl_launch_dependents(); pdl_wait();
    const int prep_failed = d.dev_ctl->prep_failed;
    const int n_ring = (prep_failed == 0) ? d.dev_ctl->ring_count : 0;
    if (n_ring > 0) {
        const QsaAttnPools shared_pools = t.slots[0].pools();
        for (int idx = (int) blockIdx.x; idx < n_ring; idx += (int) gridDim.x)
            disk_ring_copy_one(shared_pools, t.slots[d.ring_owners[idx]].host, (int64_t) d.ring_blocks[idx],
                               (int64_t) d.ring_slots[idx], d);
        __syncthreads();
    }
    disk_wait_doorbell(d, abort_word, timeout_ns, prep_failed);
}

__global__ void __launch_bounds__(128) disk_copy_staging_shared_seg_kernel(QsaSegTable t, KvDiskDev d) {
    pdl_launch_dependents(); pdl_wait();
    disk_copy_staging_all(t.slots[0].pools(), d);
}

// `owner < 0`: reset every owner, slot, and counter; `owner >= 0`: evict only `owner` (peer slots stay hot).
__global__ void clear_shared_kernel(KvSharedMap m, int32_t owner, bool clear_pt) {
    const long long i0 = (long long) blockIdx.x * blockDim.x + threadIdx.x;
    const long long st = (long long) gridDim.x * blockDim.x;
    if (clear_pt && m.page_tables != nullptr) {
        const int32_t o0 = owner < 0 ? 0 : owner, o1 = owner < 0 ? m.n_owners : (owner + 1);
        for (int32_t o = o0; o < o1; ++o)
            if (int32_t* pt = m.page_tables[o])
                for (long long i = i0; i < m.n_blocks; i += st) pt[i] = -1;
    }
    for (long long j = i0; j < m.n_slots; j += st) {
        if (owner < 0 || m.slot_owner[j] == owner) {
            m.slot_owner[j] = -1; m.slot_block[j] = -1; m.slot_stamp[j] = -1; m.slot_ref[j] = 0;
        }
    }
    if (owner < 0 && i0 < kKvCtlInts) m.ctl[i0] = 0;
}

}  // namespace

bool kv_shared_bind_owner(const KvSharedMap& m, int32_t owner, int32_t* page_table, void* stream, std::string* err) {
    if (m.page_tables == nullptr || owner < 0 || owner >= m.n_owners) {
        if (err != nullptr) *err = "kv_stream_shared: invalid owner in bind_owner";
        return false;
    }
    const cudaError_t e = stream != nullptr
        ? cudaMemcpyAsync(m.page_tables + owner, &page_table, sizeof(int32_t*), cudaMemcpyHostToDevice,
                          static_cast<cudaStream_t>(stream))
        : basalt::core::device_copy(m.page_tables + owner, &page_table, sizeof(int32_t*), cudaMemcpyHostToDevice);
    if (e != cudaSuccess) {
        if (err != nullptr) *err = std::string("kv_stream_shared: bind_owner: ") + cudaGetErrorString(e);
        return false;
    }
    return true;
}

bool kv_shared_reset_all(const KvSharedMap& m, void* stream, std::string* err) {
    if (m.ctl == nullptr || m.n_slots <= 0) return true;
    clear_shared_kernel<<<shared_copy_grid_ctas(), 256, 0, static_cast<cudaStream_t>(stream)>>>(m, -1, true);
    return check("shared reset_all", err);
}

bool kv_shared_evict_slot(const KvSharedMap& m, int32_t owner, void* stream, std::string* err, bool clear_page_table) {
    if (m.ctl == nullptr || m.n_slots <= 0 || owner < 0 || owner >= m.n_owners) return true;
    clear_shared_kernel<<<shared_copy_grid_ctas(), 256, 0, static_cast<cudaStream_t>(stream)>>>(m, owner, clear_page_table);
    return check("shared evict_slot", err);
}

void kv_stream_resolve_shared_solo(const KvSharedMap& m, int32_t owner, const QsaAttnPools& slots,
                                   const KvHostPools& host, int fmt, const int32_t* ids, const int32_t* steps,
                                   int64_t n_q, int64_t cap, const QsaShapes& s, void* stream) {
    if (n_q <= 0 || m.ctl == nullptr) return;
    kv_stream_check_params("kv_stream_shared", m.n_slots, s);
    cudaStream_t cs = static_cast<cudaStream_t>(stream);
    launch_pdl(resolve_shared_solo_kernel, dim3((unsigned) ((cap + RT - 1) / RT), (unsigned) n_q), dim3(RT), 0, cs, m,
               owner, ids, steps, (int) cap, (int) s.page_size);
    check("resolve shared solo");
    launch_pdl(copy_shared_solo_kernel, dim3(shared_copy_grid_ctas()), dim3(128), 0, cs, m,
               runs_of(slots, host, fmt, s));
    check("copy shared solo");
}

void kv_stream_resolve_shared_seg(const KvSharedMap& m, const QsaSegTable& t, const int32_t* ids, const int32_t* steps,
                                  int64_t cap, const QsaShapes& s, void* stream) {
    static_assert(kKvStreamMinSlots == RT, "a shared pool holds at least one sweep step");
    if (t.n_seg <= 0 || m.ctl == nullptr) return;
    kv_stream_check_params("kv_stream_shared", m.n_slots, s);
    cudaStream_t cs = static_cast<cudaStream_t>(stream);
    launch_pdl(resolve_shared_seg_kernel, dim3((unsigned) ((cap + RT - 1) / RT), (unsigned) t.n_seg), dim3(RT), 0, cs,
               m, t, ids, steps, (int) cap, (int) s.page_size);
    check("resolve shared seg");
    launch_pdl(copy_shared_seg_kernel, dim3(shared_copy_grid_ctas()), dim3(128), 0, cs, m, t, s);
    check("copy shared seg");
}

void kv_stream_resolve_shared_disk_solo(const KvSharedMap& m, int32_t owner, const QsaAttnPools& slots,
                                        const KvHostPools& host, const KvDiskDev& disk, int stream_id,
                                        const int32_t* ids, const int32_t* steps, int64_t n_q, int64_t cap,
                                        const QsaShapes& s, void* stream) {
    if (disk.doorbell == nullptr || disk.dev_ctl == nullptr || m.ctl == nullptr || n_q <= 0 || cap <= 0) return;
    kv_stream_check_params("kv_stream_resolve_shared_disk_solo", m.n_slots, s, disk.fmt == kKvInt8);
    cudaStream_t cs = static_cast<cudaStream_t>(stream);
    const unsigned gx = shared_copy_grid_ctas();
    launch_pdl(resolve_shared_disk_solo_kernel, dim3((unsigned) ((cap + RT - 1) / RT), (unsigned) n_q), dim3(RT), 0, cs,
               m, owner, disk, stream_id, ids, steps, (int) cap, (int) s.page_size);
    check("resolve shared disk solo");
    launch_pdl(disk_ring_wait_kernel, dim3(gx), dim3(128), 0, cs, slots, host, disk, wait_abort_device_word(),
               (unsigned long long) kKvDiskWaitTimeoutNs);
    check("disk ring wait shared solo");
    launch_pdl(disk_copy_staging_kernel, dim3(gx), dim3(128), 0, cs, slots, disk);
    check("disk copy staging shared solo");
}

void kv_stream_resolve_shared_disk_seg(const KvSharedMap& m, const QsaSegTable& t, const KvDiskDev& disk,
                                       int qsa_layer, const int32_t* ids, const int32_t* steps, int64_t cap,
                                       const QsaShapes& s, void* stream) {
    if (disk.doorbell == nullptr || disk.dev_ctl == nullptr || m.ctl == nullptr || t.n_seg <= 0 || cap <= 0) return;
    kv_stream_check_params("kv_stream_resolve_shared_disk_seg", m.n_slots, s, disk.fmt == kKvInt8);
    cudaStream_t cs = static_cast<cudaStream_t>(stream);
    const unsigned gx = shared_copy_grid_ctas();
    launch_pdl(resolve_shared_disk_seg_kernel, dim3((unsigned) ((cap + RT - 1) / RT), (unsigned) t.n_seg), dim3(RT), 0,
               cs, m, t, disk, qsa_layer, ids, steps, (int) cap, (int) s.page_size);
    check("resolve shared disk seg");
    launch_pdl(disk_ring_wait_shared_seg_kernel, dim3(gx), dim3(128), 0, cs, t, disk, wait_abort_device_word(),
               (unsigned long long) kKvDiskWaitTimeoutNs);
    check("disk ring wait shared seg");
    launch_pdl(disk_copy_staging_shared_seg_kernel, dim3(gx), dim3(128), 0, cs, t, disk);
    check("disk copy staging shared seg");
}

KvStreamCounters kv_shared_counters(const KvSharedMap& m) { return read_kv_counters(m.ctl); }

}  // namespace basalt::kernels
