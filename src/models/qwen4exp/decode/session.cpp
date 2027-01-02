// src/models/qwen4exp/decode/session.cpp - the session's state layout, KV mapping, zeroing and copying.
#include "basalt/models/qwen4exp/decode/session.hpp"
#include "session_internal.hpp"
#include "layer_internal.hpp"
#include "basalt/models/qwen4exp/kernels/kv_disk.hpp"
#include "basalt/models/qwen4exp/kernels/mrope.hpp"
#include "basalt/core/progress.hpp"
#include "basalt/models/qwen4exp/decode/kv_arena.hpp"
#include "basalt/platform/clock.hpp"
#include <algorithm>

#include "basalt/models/qwen4exp/kernels/qsa.hpp"
#include "basalt/models/qwen4exp/kernels/qsa_dec_q8.hpp"
#include "basalt/kernels/elementwise.hpp"
#include "basalt/kernels/quantize_act.hpp"
#include "basalt/models/qwen4exp/kernels/s2_expert_grouped.hpp"
#include "basalt/kernels/cpu/pool.hpp"
#include "basalt/models/qwen4exp/geometry.hpp"
#include "basalt/models/qwen4exp/kernels/ngram.hpp"
#include "basalt/platform/compiler.hpp"

#include <cuda_runtime.h>

#include <algorithm>
#include <atomic>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <vector>

namespace basalt::core {
namespace {

constexpr uint64_t SESSION_STATE_ALIGN = 256;

uint64_t align_up(uint64_t n, uint64_t a) { return (n + a - 1) / a * a; }

}  // namespace

/// `NG_HIST` rows of `hc_dim` floats: the PLE conv's history, which is the ONLY PLE state that lives in the
/// session arena.  The table and the weights are model-level and the caller owns them.
static uint64_t ple_hist_bytes() {
    return (uint64_t) basalt::kernels::NG_HIST * basalt::kernels::ple_hc_dim() * sizeof(float);
}

uint64_t session_bytes(const ModelGeometry& g, int64_t max_cells, int64_t k, int64_t layer_lo, int64_t layer_hi) {
    return session_bytes(g, max_cells, k, layer_lo, layer_hi, qsa_kv_elastic() > 0);
}

uint64_t session_bytes(const ModelGeometry& g, int64_t max_cells, int64_t k, int64_t layer_lo, int64_t layer_hi,
                       bool elastic_kv) {
    if (layer_hi < 0 || layer_hi > g.n_layers) layer_hi = g.n_layers;
    if (layer_lo < 0) layer_lo = 0;
    // QSA layers are `l % interval == interval-1`, so exactly `bound / interval` of them live below `bound`
    const int64_t I = std::max<int64_t>(g.qsa_interval, 1);
    const int64_t q_lo = layer_lo / I, q_hi = layer_hi / I;
    const int64_t q_n = std::max<int64_t>(q_hi - q_lo, g.n_qsa_layers() > 0 ? 1 : 0);
    const int64_t gdn_n = std::max<int64_t>((layer_hi - layer_lo) - std::max<int64_t>(q_hi - q_lo, 0), 0);
    uint64_t n = 0;
    n += gdn_buffers_bytes(g);
    n += (uint64_t) gdn_n * gdn_state_floats(g) * 4;
    // One QSA state carries the RoPE table; the others borrow it.
    if (g.n_qsa_layers() > 0)
        n += qsa_state_bytes(g, max_cells, true, 0, elastic_kv) +
             (uint64_t) (q_n - 1) * qsa_state_bytes(g, max_cells, false, 0, elastic_kv);
    n += qsa_buffers_bytes(g, max_cells);
    n += moe_buffers_bytes(g, k);
    n += block_buffers_bytes(g);
    n += ple_hist_bytes();                       // the PLE's NG_HIST normalized history rows
    return align_up(n, SESSION_STATE_ALIGN) + 4096;
}

uint64_t session_init(const ModelGeometry& g, int64_t max_cells, int64_t k, void* base, SessionState& s,
                      int64_t layer_lo, int64_t layer_hi) {
    if (layer_hi < 0 || layer_hi > g.n_layers) layer_hi = g.n_layers;
    if (layer_lo < 0) layer_lo = 0;
    uint8_t* p = (uint8_t*) base;
    uint64_t used = 0;
    auto take = [&](uint64_t bytes) {
        uint8_t* r = p + used;
        used = align_up(used + bytes, SESSION_STATE_ALIGN);
        return r;
    };

    s.max_cells = max_cells;
    s.k = k;
    s.layer_lo = layer_lo;
    s.layer_hi = layer_hi;
    const int64_t I = std::max<int64_t>(g.qsa_interval, 1);
    const int64_t q_n_range = layer_hi / I - layer_lo / I;
    s.qsa_ord0 = layer_lo / I;
    s.qsa_alloc = std::max<int64_t>(q_n_range, g.n_qsa_layers() > 0 ? 1 : 0);
    s.gdn_ord0 = layer_lo - layer_lo / I;
    s.gdn_alloc = std::max<int64_t>((layer_hi - layer_lo) - q_n_range, 0);

    gdn_buffers_init(g, take(gdn_buffers_bytes(g)), s.gdn);
    s.gdn_state = (float*) take((uint64_t) s.gdn_alloc * gdn_state_floats(g) * 4);

    // the QSA states are separate allocations carved from one arena, because `QsaState` is a struct of
    // pointers and `qsa_state_init` writes them - a contiguous array would need the arena to be laid out the
    // same way, which is a coupling with nothing to gain.  Only the range's ordinals are initialized; the
    // rest stay value-initialized nulls.  The FIRST ALLOCATED one (the session's primary, ordinal qsa_ord0)
    // owns the RoPE table that the others - and the prefill staging identity, and the MTP drafter - borrow.
    const uint64_t first = qsa_state_bytes(g, max_cells, true), rest = qsa_state_bytes(g, max_cells, false);
    s.qsa_state_arena = take(g.n_qsa_layers() > 0 ? first + (uint64_t) (s.qsa_alloc - 1) * rest : 0);
    s.qsa_states = new QsaState[(size_t) g.n_qsa_layers()]();
    s.qsa_buf_arena = take(qsa_buffers_bytes(g, max_cells));

    uint8_t* qp = (uint8_t*) s.qsa_state_arena;
    // Disk-backed KV streaming (when --kv-disk is set and slots < total logical pages): one shared backing store for
    // all QSA layers and all concurrent batch slots on this device. INT8, FP16 or NVFP4.
    if (!qsa_kv_disk_dir().empty() && g.n_qsa_layers() > 0 && qsa_kv_resident() > 0) {
        const QsaShapes shapes = qsa_shapes(g);
        const int n_shared = std::max(qsa_kv_shared_slots(), 1);
        const int64_t pages = (max_cells + shapes.page_size - 1) / shapes.page_size;
        const int64_t slots = (std::max(qsa_kv_resident(), qsa_kv_resident_min()) + shapes.page_size - 1) / shapes.page_size;
        const int fmt = qsa_kv_int8() ? basalt::kernels::kKvInt8
                                      : (qsa_kv_fp4() ? basalt::kernels::kKvQ4 : basalt::kernels::kKvF16);
        if (slots < pages * (int64_t) n_shared && basalt::kernels::kv_disk_format(fmt)) {
            s.kv_disk = new basalt::kernels::KvDiskBacking();
            s.owns_kv_disk = true;
            s.kv_disk_slot = 0;
            std::string kerr;
            // staging holds one verify window's misses: the run's window rows x 514 blocks (kv_stream.hpp)
            if (!s.kv_disk->init(qsa_kv_disk_dir(), (int) s.qsa_alloc, pages, shapes, kerr,
                                 basalt::kernels::kKvDiskDefaultRingBlocks,
                                 basalt::kernels::kv_disk_staging_blocks(shapes, qsa_kv_window_rows()), fmt, n_shared)) {
                basalt::log::error("basalt", "kv_disk: init failed: %s", kerr.c_str());
                delete s.kv_disk;
                s.kv_disk = nullptr;
                s.owns_kv_disk = false;
                delete[] s.qsa_states;
                s.qsa_states = nullptr;
                return 0;
            }
        }
    }
    // a layer whose pinned RAM could not be had (KV streaming's host copy) is half-built: going on would have the
    // attention read null host pointers at the first request ("illegal memory access"), so the session fails here
    QsaKvGroup group;   // the layers' pool arrays share one range (elastic states)
    group.layers = s.qsa_alloc;
    qsa_set_kv_group(&group);
    for (int64_t j = 0; j < s.qsa_alloc; ++j)
        if (qsa_state_init(g, max_cells, qp + (j == 0 ? 0 : first + (uint64_t) (j - 1) * rest),
                           s.qsa_states[s.qsa_ord0 + j], j == 0 ? nullptr : &s.qsa_states[s.qsa_ord0], 0,
                           s.kv_disk, (int) j) == 0) {
            qsa_set_kv_group(nullptr);
            s.kv_group = group.arena;
            session_release(s);
            delete[] s.qsa_states;
            s.qsa_states = nullptr;
            return 0;
        }
    qsa_set_kv_group(nullptr);
    if (group.arena != nullptr) { s.kv_group = group.arena; s.kv_extra.push_back(group.arena); }
    qsa_buffers_init(g, max_cells, s.qsa_buf_arena, s.qsa_bufs);

    s.moe_arena = take(moe_buffers_bytes(g, k));
    moe_buffers_init(g, k, s.moe_arena, s.moe);
    s.block_arena = take(block_buffers_bytes(g));
    block_buffers_init(g, s.block_arena, s.block);
    // THE PLE HISTORY: NG_HIST rows of hc_dim floats, row-fastest.  Sequence state, carved here and zeroed by
    // `session_zero`; it survives every token, which is the whole point of a conv history.
    s.ple_hist = (float*) take(ple_hist_bytes());
    s.R = s.block.R;
    return used;
}

uint64_t slot_state_bytes(const ModelGeometry& g, int64_t max_cells, int64_t layer_lo, int64_t layer_hi) {
    return slot_state_bytes(g, max_cells, layer_lo, layer_hi, qsa_kv_elastic() > 0);
}

uint64_t slot_state_bytes(const ModelGeometry& g, int64_t max_cells, int64_t layer_lo, int64_t layer_hi, bool elastic_kv) {
    if (layer_hi < 0 || layer_hi > g.n_layers) layer_hi = g.n_layers;
    if (layer_lo < 0) layer_lo = 0;
    const int64_t I = std::max<int64_t>(g.qsa_interval, 1);
    const int64_t q_lo = layer_lo / I, q_hi = layer_hi / I;
    const int64_t q_n = std::max<int64_t>(q_hi - q_lo, g.n_qsa_layers() > 0 ? 1 : 0);
    const int64_t gdn_n = std::max<int64_t>((layer_hi - layer_lo) - std::max<int64_t>(q_hi - q_lo, 0), 0);
    uint64_t n = 0;
    n += align_up((uint64_t) gdn_n * gdn_state_floats(g) * 4, SESSION_STATE_ALIGN);
    const bool shared_borrow = qsa_kv_shared_slots() > 1;
    if (g.n_qsa_layers() > 0)
        n += align_up((uint64_t) q_n * qsa_state_bytes(g, max_cells, false, 0, elastic_kv, shared_borrow),
                      SESSION_STATE_ALIGN);
    n += align_up(ple_hist_bytes(), SESSION_STATE_ALIGN);
    return n + 4096;
}

uint64_t session_host_bytes(const ModelGeometry& g, int64_t max_cells, int64_t layer_lo, int64_t layer_hi) {
    if (g.n_qsa_layers() == 0) return 0;
    if (layer_hi < 0 || layer_hi > g.n_layers) layer_hi = g.n_layers;
    if (layer_lo < 0) layer_lo = 0;
    const int64_t I = std::max<int64_t>(g.qsa_interval, 1);
    const int64_t q_n = std::max<int64_t>(layer_hi / I - layer_lo / I, 1);
    return (uint64_t) q_n * qsa_state_host_bytes(g, max_cells, 0);
}

uint64_t slot_state_init(const ModelGeometry& g, int64_t max_cells, int64_t k, void* base, SessionState& s,
                         const SessionState& rope_from, int64_t layer_lo, int64_t layer_hi, int slot_id) {
    if (layer_hi < 0 || layer_hi > g.n_layers) layer_hi = g.n_layers;
    if (layer_lo < 0) layer_lo = 0;
    uint8_t* p = (uint8_t*) base;
    uint64_t used = 0;
    auto take = [&](uint64_t bytes) {
        uint8_t* r = p + used;
        used = align_up(used + bytes, SESSION_STATE_ALIGN);
        return r;
    };
    s.max_cells = max_cells;
    s.k = k;
    s.layer_lo = layer_lo;
    s.layer_hi = layer_hi;
    const int64_t I = std::max<int64_t>(g.qsa_interval, 1);
    const int64_t q_n_range = layer_hi / I - layer_lo / I;
    s.qsa_ord0 = layer_lo / I;
    s.qsa_alloc = std::max<int64_t>(q_n_range, g.n_qsa_layers() > 0 ? 1 : 0);
    s.gdn_ord0 = layer_lo - layer_lo / I;
    s.gdn_alloc = std::max<int64_t>((layer_hi - layer_lo) - q_n_range, 0);
    s.gdn_state = (float*) take((uint64_t) s.gdn_alloc * gdn_state_floats(g) * 4);
    const bool shared_borrow = qsa_kv_shared_slots() > 1 && slot_id > 0;
    const uint64_t rest = qsa_state_bytes(g, max_cells, false, 0, qsa_kv_elastic() > 0, shared_borrow);
    s.qsa_state_arena = take(g.n_qsa_layers() > 0 ? (uint64_t) s.qsa_alloc * rest : 0);
    s.qsa_states = new QsaState[(size_t) g.n_qsa_layers()]();
    uint8_t* qp = (uint8_t*) s.qsa_state_arena;
    const QsaState* rope = &rope_from.qsa_states[rope_from.qsa_primary()];
    s.kv_disk = shared_borrow ? rope_from.kv_disk : nullptr;
    s.owns_kv_disk = false;
    s.kv_disk_slot = shared_borrow ? slot_id : 0;
    QsaKvGroup group;   // the layers' pool arrays share one range (elastic states)
    group.layers = s.qsa_alloc;
    qsa_set_kv_group(&group);
    for (int64_t j = 0; j < s.qsa_alloc; ++j) {
        const QsaState* share_q = shared_borrow ? &rope_from.qsa_states[s.qsa_ord0 + j] : nullptr;
        const int disk_stream = (s.kv_disk != nullptr) ? (slot_id * (int) s.qsa_alloc + (int) j) : -1;
        if (qsa_state_init(g, max_cells, qp + (uint64_t) j * rest, s.qsa_states[s.qsa_ord0 + j], rope, 0,
                           s.kv_disk, disk_stream, share_q, shared_borrow ? slot_id : -1) == 0) {
            qsa_set_kv_group(nullptr);
            s.kv_group = group.arena;
            session_release(s);
            delete[] s.qsa_states;
            s.qsa_states = nullptr;
            return 0;
        }
    }
    qsa_set_kv_group(nullptr);
    if (group.arena != nullptr) { s.kv_group = group.arena; s.kv_extra.push_back(group.arena); }
    s.ple_hist = (float*) take(ple_hist_bytes());
    return used;
}

bool slot_state_remap(SessionState& s, std::string& err) {
    // the state's ranges were backed again, zeroed (mode 0 page tables are the shared identity, outside them;
    // mode 1 resets its residency map and disk state so a fresh slot starts empty).
    bool reset = false;
    if (s.kv_disk != nullptr) {
        if (s.kv_disk->n_slots() > 1) s.kv_disk->reset_slot(s.kv_disk_slot);
        else s.kv_disk->reset_state();
    }
    for (int64_t j = 0; s.qsa_states != nullptr && j < s.qsa_alloc; ++j) {
        QsaState& st = s.qsa_states[s.qsa_ord0 + j];
        st.idx_q8_synced_h = 0;
        st.idx_q8_dev_dirty = false;
        if (st.idx_q8_synced != nullptr) {
            cudaMemsetAsync(st.idx_q8_synced, 0, 4, nullptr);
            reset = true;
        }
        if (st.kv_mode == 1) {
            if (!qsa_state_evict(st, nullptr, &err)) return false;
            reset = true;
        }
    }
    if (reset) {
        const cudaError_t ce = cudaDeviceSynchronize();
        if (ce != cudaSuccess) {
            err = std::string("slot_state_remap: ") + cudaGetErrorString(ce);
            return false;
        }
    }
    s.ple_prev[0] = -1;
    s.ple_prev[1] = -1;
    s.ple_token = -1;
    return true;
}

void slot_state_zero(SessionState& s, const ModelGeometry& g, void* stream) {
    cudaStream_t cs = (cudaStream_t) stream;
    cudaMemsetAsync(s.gdn_state, 0, (size_t) s.gdn_alloc * gdn_state_floats(g) * 4, cs);
    for (int64_t j = 0; j < s.qsa_alloc; ++j) qsa_state_zero(s.qsa_states[s.qsa_ord0 + j], g, stream);
    cudaMemsetAsync(s.ple_hist, 0, (size_t) ple_hist_bytes(), cs);
    s.ple_prev[0] = -1;
    s.ple_prev[1] = -1;
    s.ple_token = -1;
}

void session_release(SessionState& s) {
    for (int64_t j = 0; s.qsa_states != nullptr && j < s.qsa_alloc; ++j) {
        QsaState& q = s.qsa_states[s.qsa_ord0 + j];
        if (q.owns_rope) {
            basalt::kernels::rope_table_release(q.cos_tab);
            q.owns_rope = false;
        }
        qsa_state_release(q);
    }
    if (s.owns_kv_disk) delete s.kv_disk;
    s.kv_disk = nullptr;
    s.owns_kv_disk = false;
    s.kv_extra.erase(std::remove(s.kv_extra.begin(), s.kv_extra.end(), s.kv_group), s.kv_extra.end());
    delete s.kv_group;
    s.kv_group = nullptr;
}

int64_t session_kv_cells(const SessionState& s) {
    int64_t c = -1;
    for (int64_t j = 0; s.qsa_states != nullptr && j < s.qsa_alloc; ++j) {
        const QsaState& st = s.qsa_states[s.qsa_ord0 + j];
        if (st.kv_arena == nullptr && st.kv_group == nullptr) return -1;   // not elastic
        if (st.kv_arena != nullptr) c = c < 0 ? st.kv_arena->cells() : std::min(c, st.kv_arena->cells());
    }
    for (const KvArena* a : s.kv_extra) c = c < 0 ? a->cells() : std::min(c, a->cells());
    return c;
}

uint64_t session_kv_grow_bytes(const SessionState& s, int64_t cells) {
    uint64_t b = 0;
    for (int64_t j = 0; s.qsa_states != nullptr && j < s.qsa_alloc; ++j)
        if (const KvArena* a = s.qsa_states[s.qsa_ord0 + j].kv_arena) b += a->grow_bytes(cells);
    for (const KvArena* a : s.kv_extra) b += a->grow_bytes(cells);
    return b;
}

uint64_t session_kv_bytes_for(const SessionState& s, int64_t cells) {
    uint64_t b = 0;
    for (int64_t j = 0; s.qsa_states != nullptr && j < s.qsa_alloc; ++j)
        if (const KvArena* a = s.qsa_states[s.qsa_ord0 + j].kv_arena) b += a->bytes_for(cells);
    for (const KvArena* a : s.kv_extra) b += a->bytes_for(cells);
    return b;
}

uint64_t session_kv_floor_bytes(const ModelGeometry& g, int64_t max_cells, int64_t layer_lo, int64_t layer_hi, bool solo, uint64_t gran,
                                int64_t cells) {
    if (layer_hi < 0 || layer_hi > g.n_layers) layer_hi = g.n_layers;
    if (layer_lo < 0) layer_lo = 0;
    const int64_t I = std::max<int64_t>(g.qsa_interval, 1);
    const int64_t states = std::max<int64_t>(layer_hi / I - layer_lo / I, g.n_qsa_layers() > 0 ? 1 : 0);   // the session's qsa_alloc
    uint64_t b = qsa_kv_floor_bytes(g, max_cells, states, solo, gran, cells);
    if (!solo) b += KvArena::array_bytes(slot_state_bytes(g, max_cells, layer_lo, layer_hi, true), 0, 1, max_cells, 0, gran, cells);
    return b;
}

uint64_t session_kv_mapped_bytes(const SessionState& s) {
    uint64_t b = 0;
    for (int64_t j = 0; s.qsa_states != nullptr && j < s.qsa_alloc; ++j)
        if (const KvArena* a = s.qsa_states[s.qsa_ord0 + j].kv_arena) b += a->mapped_bytes();
    for (const KvArena* a : s.kv_extra) b += a->mapped_bytes();
    return b;
}

uint64_t session_kv_unique_mapped_bytes(const SessionState& s, std::unordered_set<unsigned long long>& seen) {
    uint64_t b = 0;
    for (int64_t j = 0; s.qsa_states != nullptr && j < s.qsa_alloc; ++j)
        if (const KvArena* a = s.qsa_states[s.qsa_ord0 + j].kv_arena) b += a->unique_mapped_bytes(seen);
    for (const KvArena* a : s.kv_extra) b += a->unique_mapped_bytes(seen);
    return b;
}

uint64_t session_kv_shared_bytes(const SessionState& s) {
    uint64_t b = 0;
    for (int64_t j = 0; s.qsa_states != nullptr && j < s.qsa_alloc; ++j)
        if (const KvArena* a = s.qsa_states[s.qsa_ord0 + j].kv_arena) b += a->shared_bytes();
    for (const KvArena* a : s.kv_extra) b += a->shared_bytes();
    return b;
}

int64_t session_kv_shared_cells(const SessionState& s) {
    int64_t c = -1;
    if (s.kv_group != nullptr && s.kv_group->has_shareable()) c = s.kv_group->shared_cells();
    for (int64_t j = 0; s.qsa_states != nullptr && j < s.qsa_alloc; ++j) {
        const QsaState& st = s.qsa_states[s.qsa_ord0 + j];
        if (st.kv_arena == nullptr && st.kv_group == nullptr) return 0;
        if (st.kv_arena != nullptr && st.kv_arena->has_shareable())
            c = c < 0 ? st.kv_arena->shared_cells() : std::min(c, st.kv_arena->shared_cells());
    }
    return c > 0 ? c : 0;
}

bool session_kv_usable(const SessionState& s) {
    if (s.kv_group != nullptr && !s.kv_group->usable()) return false;
    for (int64_t j = 0; s.qsa_states != nullptr && j < s.qsa_alloc; ++j)
        if (const KvArena* a = s.qsa_states[s.qsa_ord0 + j].kv_arena)
            if (!a->usable()) return false;
    for (const KvArena* a : s.kv_extra)
        if (a != nullptr && !a->usable()) return false;
    return true;
}

bool session_kv_has_read_only(const SessionState& s) {
    if (s.kv_group != nullptr && s.kv_group->has_read_only()) return true;
    for (int64_t j = 0; s.qsa_states != nullptr && j < s.qsa_alloc; ++j)
        if (const KvArena* a = s.qsa_states[s.qsa_ord0 + j].kv_arena)
            if (a->has_read_only()) return true;
    return false;
}

bool session_kv_needs_privatize(const SessionState& s, int64_t cells) {
    if (s.kv_group != nullptr && s.kv_group->needs_privatize(cells)) return true;
    for (int64_t j = 0; s.qsa_states != nullptr && j < s.qsa_alloc; ++j)
        if (const KvArena* a = s.qsa_states[s.qsa_ord0 + j].kv_arena)
            if (a->needs_privatize(cells)) return true;
    return false;
}

uint64_t session_kv_share_prefix(SessionState& dst, SessionState& src, int64_t prefix_cells, std::string& err) {
    err.clear();
    if (&dst == &src || prefix_cells <= 0) return 0;
    // Quantize src's INT8-g16 indexer companion up to prefix_cells BEFORE share_prefix_from marks physical granules
    // read-only, so shared granules hold valid quantized blocks and dst never writes into them.
    if (src.qsa_states != nullptr) {
        bool synced_any = false;
        for (int64_t j = 0; j < src.qsa_alloc; ++j) {
            const QsaState& st = src.qsa_states[src.qsa_ord0 + j];
            if (st.idx_q8 == nullptr || st.idx_q8_synced == nullptr || st.idx_q8_arena == nullptr) continue;
            const int64_t blk_cells = st.idx_q8_arena->page_cells();
            if (blk_cells <= 0) continue;
            const int64_t target = std::min(prefix_cells, st.idx_q8_arena->cells()) / blk_cells;
            if (target > st.idx_q8_synced_h && !st.idx_q8_arena->needs_privatize(st.idx_q8_synced_h * blk_cells)) {
                basalt::kernels::qsa_idx_q8_quantize_range(st.idx_pooled, st.idx_pooled_stride, st.idx_q8,
                                                           st.idx_q8_stride, st.idx_q8_synced_h, target,
                                                           st.idx_q8_synced, (int32_t) target, nullptr);
                st.idx_q8_synced_h = target;
                st.idx_q8_dev_dirty = false;
                synced_any = true;
            }
        }
        if (synced_any) cudaDeviceSynchronize();
    }
    uint64_t shared = 0;
    const auto rollback = [&] {
        std::string drop_err;
        (void) session_kv_unmap(dst, 0, drop_err);
        if (!session_kv_usable(src)) (void) session_kv_unmap(src, 0, drop_err);
    };
    if (dst.kv_group != nullptr && src.kv_group != nullptr) {
        shared += dst.kv_group->share_prefix_from(*src.kv_group, prefix_cells, err);
        if (!err.empty()) { rollback(); return 0; }
    }
    if (dst.qsa_states != nullptr && src.qsa_states != nullptr && dst.qsa_alloc == src.qsa_alloc) {
        for (int64_t j = 0; j < dst.qsa_alloc; ++j) {
            KvArena* da = dst.qsa_states[dst.qsa_ord0 + j].kv_arena;
            KvArena* sa = src.qsa_states[src.qsa_ord0 + j].kv_arena;
            if (da != nullptr && sa != nullptr) {
                shared += da->share_prefix_from(*sa, prefix_cells, err);
                if (!err.empty()) { rollback(); return 0; }
            }
        }
    }
    return shared;
}

bool session_kv_privatize_from(SessionState& s, int64_t cells, std::string& err, uint64_t keep_free) {
    const auto on_fail = [&] {
        if (!session_kv_usable(s)) { std::string drop_err; (void) session_kv_unmap(s, 0, drop_err); }
        return false;
    };
    if (s.kv_group != nullptr && !s.kv_group->privatize_from(cells, err, keep_free)) return on_fail();
    for (int64_t j = 0; s.qsa_states != nullptr && j < s.qsa_alloc; ++j)
        if (KvArena* a = s.qsa_states[s.qsa_ord0 + j].kv_arena)
            if (!a->privatize_from(cells, err, keep_free)) return on_fail();
    return true;
}

uint64_t session_kv_privatize_bytes(const SessionState& s, int64_t cells) {
    uint64_t b = 0;
    if (s.kv_group != nullptr) b += s.kv_group->privatize_bytes(cells);
    for (int64_t j = 0; s.qsa_states != nullptr && j < s.qsa_alloc; ++j)
        if (const KvArena* a = s.qsa_states[s.qsa_ord0 + j].kv_arena) b += a->privatize_bytes(cells);
    return b;
}

bool session_kv_map(SessionState& s, int64_t cells, std::string& err) {
    const auto on_fail = [&] {
        if (!session_kv_usable(s)) { std::string drop_err; (void) session_kv_unmap(s, 0, drop_err); }
        return false;
    };
    for (int64_t j = 0; s.qsa_states != nullptr && j < s.qsa_alloc; ++j)
        if (KvArena* a = s.qsa_states[s.qsa_ord0 + j].kv_arena)
            if (!a->map(cells, err)) return on_fail();
    for (KvArena* a : s.kv_extra)
        if (!a->map(cells, err)) return on_fail();
    return true;
}

bool session_kv_unmap(SessionState& s, int64_t cells, std::string& err) {
    // If a borrowed lazy batch slot is unmapping its state arena (which backs its page_table), evict all its entries
    // from the shared VRAM pool FIRST so no peer slot's CLOCK eviction ever writes into an unmapped page_table.
    if (cells <= 0 && s.qsa_states != nullptr) {
        bool evicted = false;
        const bool pt_backed = session_kv_cells(s) > 0;
        for (int64_t j = 0; j < s.qsa_alloc; ++j) {
            const QsaState& st = s.qsa_states[s.qsa_ord0 + j];
            if (st.kv_mode == 1 && st.shared_map.ctl != nullptr && !st.owns_shared_pool) {
                std::string ev_err;
                (void) qsa_state_evict(st, nullptr, &ev_err, pt_backed);
                evicted = true;
            }
        }
        if (evicted) (void) cudaDeviceSynchronize();
    }
    bool ok = true;
    const auto drop_one = [&](KvArena* a) {
        std::string ae;
        if (!a->unmap(cells, ae)) {
            if (ok) err = std::move(ae);
            ok = false;
        }
    };
    for (int64_t j = 0; s.qsa_states != nullptr && j < s.qsa_alloc; ++j)
        if (KvArena* a = s.qsa_states[s.qsa_ord0 + j].kv_arena) {
            drop_one(a);
            if (!ok && cells > 0) return false;
        }
    for (KvArena* a : s.kv_extra) {
        drop_one(a);
        if (!ok && cells > 0) return false;
    }
    for (int64_t j = 0; s.qsa_states != nullptr && j < s.qsa_alloc; ++j) {
        const QsaState& st = s.qsa_states[s.qsa_ord0 + j];
        if (st.idx_q8 == nullptr) continue;
        if (cells <= 0) {
            if (st.idx_q8_synced_h > 0) st.idx_q8_dev_dirty = true;
            st.idx_q8_synced_h = 0;
        } else {
            const int64_t blk_cells = st.idx_q8_arena != nullptr && st.idx_q8_arena->page_cells() > 0
                                          ? st.idx_q8_arena->page_cells() : 4;
            const int64_t keep = cells / blk_cells;
            if (keep < st.idx_q8_synced_h) {
                st.idx_q8_synced_h = keep;
                st.idx_q8_dev_dirty = true;
            }
        }
    }
    return ok;
}

uint64_t session_kv_unmap_bytes(const SessionState& s, int64_t cells) {
    uint64_t b = 0;
    for (int64_t j = 0; s.qsa_states != nullptr && j < s.qsa_alloc; ++j)
        if (const KvArena* a = s.qsa_states[s.qsa_ord0 + j].kv_arena) b += a->unmap_bytes(cells);
    for (const KvArena* a : s.kv_extra) b += a->unmap_bytes(cells);
    return b;
}

uint64_t session_kv_reclaimable_bytes(const SessionState& s, int64_t cells) {
    uint64_t b = 0;
    for (int64_t j = 0; s.qsa_states != nullptr && j < s.qsa_alloc; ++j)
        if (const KvArena* a = s.qsa_states[s.qsa_ord0 + j].kv_arena) b += a->reclaimable_bytes(cells);
    for (const KvArena* a : s.kv_extra) b += a->reclaimable_bytes(cells);
    return b;
}

void session_zero(SessionState& s, const ModelGeometry& g, const float* R_init, void* stream) {
    cudaStream_t cs = (cudaStream_t) stream;
    // the residual: `hc` copies of the one vector a caller hands in.  A real sequence's first token is the
    // embedding broadcast to every stream, which is the reference's own initial condition.
    if (R_init != nullptr) {
        for (int64_t c = 0; c < g.hc; ++c)
            cudaMemcpyAsync(s.block.R + (size_t) c * g.n_embd, R_init, (size_t) g.n_embd * 4,
                            cudaMemcpyDeviceToDevice, cs);
    } else {
        cudaMemsetAsync(s.block.R, 0, (size_t) g.hc * g.n_embd * 4, cs);
    }
    // every owned GDN layer's recurrence and conv history
    cudaMemsetAsync(s.gdn_state, 0, (size_t) s.gdn_alloc * gdn_state_floats(g) * 4, cs);
    // and every owned QSA layer's cache and indexer
    if (s.kv_disk != nullptr) {
        if (s.kv_disk->n_slots() > 1) s.kv_disk->reset_slot(s.kv_disk_slot);
        else s.kv_disk->reset_state();
    }
    for (int64_t j = 0; j < s.qsa_alloc; ++j) qsa_state_zero(s.qsa_states[s.qsa_ord0 + j], g, stream);
    // **AND THE PLE'S CONV HISTORY AND TOKEN WINDOW.**  A sequence that started with a warm history would
    // convolve over rows belonging to a different sequence - the conv reads NG_HIST previous NORMALIZED rows,
    // so a stale one is a real contribution and not a zero.  The token window resets to `NG_HIST`-many nulls
    // for the same reason: `ngram_rows` treats a missing predecessor as the EOS cut, which is what a sequence
    // boundary IS.
    cudaMemsetAsync(s.ple_hist, 0, (size_t) ple_hist_bytes(), cs);
    s.ple_prev[0] = -1;
    s.ple_prev[1] = -1;
    s.ple_token = -1;
}

bool qsa_state_idx_q8_needs_sync(const QsaState& st, const ModelGeometry& g, int64_t committed_blocks, bool force) {
    if (st.idx_q8 == nullptr || st.idx_q8_synced == nullptr) return false;
    const QsaShapes s = qsa_shapes(g);
    int64_t max_blk = st.max_cells / s.idx_block;
    if (st.idx_q8_arena != nullptr) max_blk = std::min(max_blk, st.idx_q8_arena->cells() / s.idx_block);
    const int64_t target = std::clamp<int64_t>(committed_blocks, 0, max_blk);
    if (target < st.idx_q8_synced_h || st.idx_q8_dev_dirty) return true;
    if (target == st.idx_q8_synced_h) return false;
    if (st.idx_q8_arena != nullptr && st.idx_q8_arena->needs_privatize(st.idx_q8_synced_h * s.idx_block)) return false;
    int dev = 0;
    if (cudaGetDevice(&dev) != cudaSuccess) { cudaGetLastError(); dev = 0; }
    const int64_t min_sync = basalt::kernels::qsa_dec_q8_min_active_blocks(dev, 1);
    return force || (target >= min_sync &&
                     (st.idx_q8_synced_h == 0 || target - st.idx_q8_synced_h >= basalt::kernels::kQsaDecQ8SyncStride));
}

void qsa_state_idx_q8_sync(const QsaState& st, const ModelGeometry& g, int64_t committed_blocks, bool force, void* stream) {
    if (st.idx_q8 == nullptr || st.idx_q8_synced == nullptr) return;
    const QsaShapes s = qsa_shapes(g);
    int64_t max_blk = st.max_cells / s.idx_block;
    if (st.idx_q8_arena != nullptr) max_blk = std::min(max_blk, st.idx_q8_arena->cells() / s.idx_block);
    const int64_t target = std::clamp<int64_t>(committed_blocks, 0, max_blk);
    const bool clamped = target < st.idx_q8_synced_h;
    if (clamped) st.idx_q8_synced_h = target;
    const bool writable = st.idx_q8_arena == nullptr || !st.idx_q8_arena->needs_privatize(st.idx_q8_synced_h * s.idx_block);
    int dev = 0;
    if (cudaGetDevice(&dev) != cudaSuccess) { cudaGetLastError(); dev = 0; }
    const int64_t min_sync = basalt::kernels::qsa_dec_q8_min_active_blocks(dev, 1);
    const bool quant = writable && target > st.idx_q8_synced_h &&
                       (force || (target >= min_sync &&
                                  (st.idx_q8_synced_h == 0 ||
                                   target - st.idx_q8_synced_h >= basalt::kernels::kQsaDecQ8SyncStride)));
    if (quant) {
        basalt::kernels::qsa_idx_q8_quantize_range(st.idx_pooled, st.idx_pooled_stride, st.idx_q8, st.idx_q8_stride,
                                                   st.idx_q8_synced_h, target, st.idx_q8_synced, (int32_t) target, stream);
        st.idx_q8_synced_h = target;
        st.idx_q8_dev_dirty = false;
    } else if (clamped || st.idx_q8_dev_dirty) {
        basalt::kernels::qsa_idx_q8_set_synced(st.idx_q8_synced, (int32_t) st.idx_q8_synced_h, stream);
        st.idx_q8_dev_dirty = false;
    }
}

bool session_idx_q8_active(const SessionState& s, const ModelGeometry& g, int64_t pos0, int64_t min_active_blocks) {
    if (s.qsa_states == nullptr || pos0 < 0 || min_active_blocks <= 0) return false;
    const int64_t blk = pos0 / std::max<int64_t>(g.idx_block, 1);
    if (blk < min_active_blocks) return false;
    bool any = false;
    for (int64_t j = 0; j < s.qsa_alloc; ++j) {
        const QsaState& st = s.qsa_states[s.qsa_ord0 + j];
        if (st.idx_q8 == nullptr || st.idx_q8_synced == nullptr || st.idx_q8_synced_h < min_active_blocks ||
            st.idx_q8_dev_dirty)
            return false;
        any = true;
    }
    return any;
}

bool session_idx_q8_needs_sync(const SessionState& s, const ModelGeometry& g, int64_t pos0) {
    if (s.qsa_states == nullptr || pos0 < 0) return false;
    const int64_t blk = pos0 / std::max<int64_t>(g.idx_block, 1);
    for (int64_t j = 0; j < s.qsa_alloc; ++j)
        if (qsa_state_idx_q8_needs_sync(s.qsa_states[s.qsa_ord0 + j], g, blk)) return true;
    return false;
}

void session_idx_q8_sync(SessionState& s, const ModelGeometry& g, int64_t pos0, void* stream) {
    if (s.qsa_states == nullptr || pos0 < 0) return;
    const int64_t blk = pos0 / std::max<int64_t>(g.idx_block, 1);
    for (int64_t j = 0; j < s.qsa_alloc; ++j)
        qsa_state_idx_q8_sync(s.qsa_states[s.qsa_ord0 + j], g, blk, false, stream);
}

namespace {
// the prompt session's layout over `base`; `s` gets the pointers
uint64_t prompt_session_layout(const ModelGeometry& g, int64_t max_cells, int64_t k, uint8_t* base, SessionState& s,
                               int64_t layer_lo, int64_t layer_hi) {
    if (layer_hi < 0 || layer_hi > g.n_layers) layer_hi = g.n_layers;
    if (layer_lo < 0) layer_lo = 0;
    uint64_t used = 0;
    auto take = [&](uint64_t bytes) {
        uint8_t* r = base + used;
        used = align_up(used + bytes, SESSION_STATE_ALIGN);
        return r;
    };
    const int64_t I = std::max<int64_t>(g.qsa_interval, 1);
    const int64_t q_n_range = layer_hi / I - layer_lo / I;
    s.max_cells = max_cells;
    s.k = k;
    s.layer_lo = layer_lo;
    s.layer_hi = layer_hi;
    s.qsa_ord0 = layer_lo / I;
    s.qsa_alloc = std::max<int64_t>(q_n_range, g.n_qsa_layers() > 0 ? 1 : 0);   // the primary state, as session_init
    s.gdn_ord0 = layer_lo - layer_lo / I;
    s.gdn_alloc = std::max<int64_t>((layer_hi - layer_lo) - q_n_range, 0);
    s.gdn_state = (float*) take((uint64_t) s.gdn_alloc * gdn_state_floats(g) * 4);
    if (s.qsa_states == nullptr && g.n_qsa_layers() > 0) s.qsa_states = new QsaState[(size_t) g.n_qsa_layers()]();
    const uint64_t per = qsa_prompt_state_bytes(g, max_cells);
    for (int64_t j = 0; j < s.qsa_alloc; ++j) qsa_prompt_state_carve(g, max_cells, take(per), s.qsa_states[s.qsa_ord0 + j]);
    s.ple_hist = (float*) take(ple_hist_bytes());
    s.ple.hist = s.ple_hist;
    s.ple.emb_dev = (float*) take((uint64_t) basalt::kernels::ple_n_embd() * 4);
    s.ple.scratch = (float*) take(ple_run_scratch_bytes());
    s.ple.token = &s.ple_token;
    s.ple.prev = s.ple_prev;
    s.R = nullptr;
    return used;
}
}  // namespace

uint64_t prompt_session_bytes(const ModelGeometry& g, int64_t max_cells, int64_t layer_lo, int64_t layer_hi) {
    SessionState s;
    const uint64_t n = prompt_session_layout(g, max_cells, 10, reinterpret_cast<uint8_t*>(uint64_t{1} << 20), s,
                                             layer_lo, layer_hi);
    delete[] s.qsa_states;
    return align_up(n, SESSION_STATE_ALIGN) + 4096;
}

void prompt_session_carve(const ModelGeometry& g, int64_t max_cells, int64_t k, void* base, SessionState& s,
                          int64_t layer_lo, int64_t layer_hi) {
    prompt_session_layout(g, max_cells, k, (uint8_t*) base, s, layer_lo, layer_hi);
}

void prompt_session_clear(SessionState& s, const ModelGeometry& g, void* stream) {
    cudaStream_t cs = (cudaStream_t) stream;
    cudaMemsetAsync(s.gdn_state, 0, (size_t) s.gdn_alloc * gdn_state_floats(g) * 4, cs);
    for (int64_t j = 0; j < s.qsa_alloc; ++j) qsa_prompt_state_clear(s.qsa_states[s.qsa_ord0 + j], g, stream);
    cudaMemsetAsync(s.ple_hist, 0, (size_t) ple_hist_bytes(), cs);
    s.ple_prev[0] = -1;
    s.ple_prev[1] = -1;
    s.ple_token = -1;
}

bool session_copy_state(SessionState& dst, const SessionState& src, const ModelGeometry& g, int64_t layer_lo,
                        int64_t layer_hi, int64_t cell0, int64_t cell1, const DeviceCopy& copy, std::string& err,
                        const DeviceCopy2D& copy_2d) {
    const int64_t I = std::max<int64_t>(g.qsa_interval, 1);
    const int64_t g0 = layer_lo - layer_lo / I, g1 = layer_hi - layer_hi / I;   // the GDN ordinals of the range
    const int64_t q0 = layer_lo / I, q1 = layer_hi / I;                         // and the QSA ones
    if (g0 < dst.gdn_ord0 || g1 > dst.gdn_ord0 + dst.gdn_alloc || g0 < src.gdn_ord0 || g1 > src.gdn_ord0 + src.gdn_alloc ||
        q0 < dst.qsa_ord0 || q1 > dst.qsa_ord0 + dst.qsa_alloc || q0 < src.qsa_ord0 || q1 > src.qsa_ord0 + src.qsa_alloc) {
        err = "a session state copy of layers one of the sessions does not hold";
        return false;
    }
    const uint64_t row = gdn_state_floats(g);
    if (g1 > g0 && !copy(dst.gdn_state + (size_t) (g0 - dst.gdn_ord0) * row, src.gdn_state + (size_t) (g0 - src.gdn_ord0) * row,
                         (uint64_t) (g1 - g0) * row * 4)) {
        err = "a session state copy could not be queued";
        return false;
    }
    for (int64_t q = q0; q < q1; ++q)
        if (!qsa_state_copy_cells(dst.qsa_states[q], src.qsa_states[q], g, cell0, cell1, copy, err, copy_2d))
            return false;
    if (layer_lo <= 1 && 1 < layer_hi && !copy(dst.ple_hist, src.ple_hist, ple_hist_bytes())) {
        err = "a session state copy could not be queued";
        return false;
    }
    return true;
}

}  // namespace basalt::core
