// include/basalt/models/qwen4exp/kernels/kv_stream_shared.hpp - cross-slot shared VRAM KV page pool for QSA layers.
#pragma once

#include "basalt/models/qwen4exp/kernels/kv_disk.hpp"
#include "basalt/models/qwen4exp/kernels/kv_stream.hpp"
#include "basalt/models/qwen4exp/kernels/qsa_seg.hpp"

#include <cstdint>
#include <string>

namespace basalt::kernels {

/// Shared CLOCK residency map over one VRAM page pool (`n_slots` pages) serving up to `n_owners` batch slots.
struct KvSharedMap {
    int32_t** page_tables = nullptr;   ///< device [n_owners]: each slot's page_table[n_blocks]
    int32_t* slot_owner = nullptr;     ///< device [n_slots]: owning slot, or -1 if free
    int32_t* slot_block = nullptr;     ///< device [n_slots]: logical block id in owner's sequence, or -1
    int32_t* slot_stamp = nullptr;     ///< device [n_slots]: last resolve epoch touching this slot
    int32_t* slot_ref = nullptr;       ///< device [n_slots]: CLOCK second-chance reference bit
    int32_t* ctl = nullptr;            ///< device [kKvCtlInts]: epoch, hand, misses, overflow, counters, arrival
    int32_t* miss_owner = nullptr;     ///< device [n_slots]: owning slot of miss k
    int32_t* miss_block = nullptr;     ///< device [n_slots]: logical block of miss k
    int32_t* miss_slot = nullptr;      ///< device [n_slots]: assigned physical slot of miss k
    int64_t n_blocks = 0;
    int64_t n_slots = 0;
    int32_t n_owners = 0;
};

inline uint64_t kv_shared_map_bytes(int64_t n_slots, int32_t n_owners) {
    const uint64_t owners = (uint64_t) (n_owners > 0 ? n_owners : 1);
    return (uint64_t) n_slots * 4ull * 7ull + (uint64_t) kKvCtlInts * 4ull + owners * sizeof(int32_t*) + 256ull;
}

bool kv_shared_bind_owner(const KvSharedMap& m, int32_t owner, int32_t* page_table, void* stream = nullptr,
                          std::string* err = nullptr);
bool kv_shared_reset_all(const KvSharedMap& m, void* stream, std::string* err = nullptr);
bool kv_shared_evict_slot(const KvSharedMap& m, int32_t owner, void* stream, std::string* err = nullptr,
                          bool clear_page_table = true);

void kv_stream_resolve_shared_solo(const KvSharedMap& m, int32_t owner, const QsaAttnPools& slots,
                                   const KvHostPools& host, int fmt, const int32_t* ids, const int32_t* steps,
                                   int64_t n_q, int64_t cap, const QsaShapes& s, void* stream);
void kv_stream_resolve_shared_seg(const KvSharedMap& m, const QsaSegTable& t, const int32_t* ids, const int32_t* steps,
                                  int64_t cap, const QsaShapes& s, void* stream);
void kv_stream_resolve_shared_disk_solo(const KvSharedMap& m, int32_t owner, const QsaAttnPools& slots,
                                        const KvHostPools& host, const KvDiskDev& disk, int stream_id,
                                        const int32_t* ids, const int32_t* steps, int64_t n_q, int64_t cap,
                                        const QsaShapes& s, void* stream);
void kv_stream_resolve_shared_disk_seg(const KvSharedMap& m, const QsaSegTable& t, const KvDiskDev& disk,
                                       int qsa_layer, const int32_t* ids, const int32_t* steps, int64_t cap,
                                       const QsaShapes& s, void* stream);
KvStreamCounters kv_shared_counters(const KvSharedMap& m);

}  // namespace basalt::kernels
