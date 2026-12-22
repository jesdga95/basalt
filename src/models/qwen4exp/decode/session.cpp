// src/models/qwen4exp/decode/session.cpp - the session's state layout, KV mapping, zeroing and copying.
#include "basalt/models/qwen4exp/decode/session.hpp"
#include "session_internal.hpp"
#include "layer_internal.hpp"
#include "basalt/models/qwen4exp/kernels/kv_disk.hpp"
#include "basalt/models/qwen4exp/kernels/mrope.hpp"
#include "basalt/core/progress.hpp"
#include "basalt/models/qwen4exp/decode/kv_arena.hpp"
#include <algorithm>

#include "basalt/models/qwen4exp/kernels/qsa.hpp"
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
#include <chrono>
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
        n += qsa_state_bytes(g, max_cells, true) + (uint64_t) (q_n - 1) * qsa_state_bytes(g, max_cells, false);
    n += qsa_buffers_bytes(g, max_cells);
    n += moe_buffers_bytes(g, k);
    n += block_buffers_bytes(g);
    n += ple_hist_bytes();                       // the PLE's NG_HIST normalized history rows
    n += 2 * sizeof(int32_t);                    // shadow_meta_dev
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
    // Disk-backed INT8 KV streaming (when --kv-disk is set and slots < total pages): one shared backing store for all
    // QSA layers of the single active conversation.
    if (!qsa_kv_disk_dir().empty() && g.n_qsa_layers() > 0 && qsa_kv_resident() > 0) {
        const QsaShapes shapes = qsa_shapes(g);
        const int64_t pages = (max_cells + shapes.page_size - 1) / shapes.page_size;
        const int64_t slots = (std::max(qsa_kv_resident(), qsa_kv_resident_min()) + shapes.page_size - 1) / shapes.page_size;
        if (slots < pages) {
            s.kv_disk = new basalt::kernels::KvDiskBacking();
            std::string kerr;
            // staging holds one verify window's misses: the run's window rows x 514 blocks (kv_stream.hpp)
            if (!s.kv_disk->init(qsa_kv_disk_dir(), (int) s.qsa_alloc, pages, shapes, kerr,
                                 basalt::kernels::kKvDiskDefaultRingBlocks,
                                 basalt::kernels::kv_disk_staging_blocks(shapes, qsa_kv_window_rows()))) {
                basalt::log::error("basalt", "kv_disk: init failed: %s", kerr.c_str());
                delete s.kv_disk;
                s.kv_disk = nullptr;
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
    s.shadow_meta_dev = (int32_t*) take(2 * sizeof(int32_t));
    for (int64_t j = 0; j < s.qsa_alloc; ++j) s.qsa_states[s.qsa_ord0 + j].shadow_meta = s.shadow_meta_dev;
    session_shadow_reset(s, nullptr);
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
    if (g.n_qsa_layers() > 0) n += align_up((uint64_t) q_n * qsa_state_bytes(g, max_cells, false, 0, elastic_kv), SESSION_STATE_ALIGN);
    n += align_up(ple_hist_bytes(), SESSION_STATE_ALIGN);
    n += align_up(2 * sizeof(int32_t), SESSION_STATE_ALIGN);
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
                         const SessionState& rope_from, int64_t layer_lo, int64_t layer_hi) {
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
    const uint64_t rest = qsa_state_bytes(g, max_cells, false);
    s.qsa_state_arena = take(g.n_qsa_layers() > 0 ? (uint64_t) s.qsa_alloc * rest : 0);
    s.qsa_states = new QsaState[(size_t) g.n_qsa_layers()]();
    uint8_t* qp = (uint8_t*) s.qsa_state_arena;
    const QsaState* rope = &rope_from.qsa_states[rope_from.qsa_primary()];
    QsaKvGroup group;   // the layers' pool arrays share one range (elastic states)
    group.layers = s.qsa_alloc;
    qsa_set_kv_group(&group);
    for (int64_t j = 0; j < s.qsa_alloc; ++j)
        if (qsa_state_init(g, max_cells, qp + (uint64_t) j * rest, s.qsa_states[s.qsa_ord0 + j], rope) == 0) {
            qsa_set_kv_group(nullptr);
            s.kv_group = group.arena;
            session_release(s);
            delete[] s.qsa_states;
            s.qsa_states = nullptr;
            return 0;
        }
    qsa_set_kv_group(nullptr);
    if (group.arena != nullptr) { s.kv_group = group.arena; s.kv_extra.push_back(group.arena); }
    s.ple_hist = (float*) take(ple_hist_bytes());
    s.shadow_meta_dev = (int32_t*) take(2 * sizeof(int32_t));
    for (int64_t j = 0; j < s.qsa_alloc; ++j) s.qsa_states[s.qsa_ord0 + j].shadow_meta = s.shadow_meta_dev;
    if (s.qsa_alloc > 0 && s.qsa_states[s.qsa_ord0].shadow_k != nullptr) {
        const QsaState& q0 = s.qsa_states[s.qsa_ord0];
        basalt::kernels::kv_shadow_track_reset(s.shadow_track, q0.shadow_sink);
        if (!qsa_kv_lazy()) session_shadow_sync(s, nullptr);
    }
    return used;
}

void slot_state_remap(SessionState& s) {
    // the state's ranges were backed again, zeroed (its page tables are the shared identity, outside them)
    s.ple_prev[0] = -1;
    s.ple_prev[1] = -1;
    s.ple_token = -1;
    session_shadow_reset(s, nullptr);
}

void slot_state_zero(SessionState& s, const ModelGeometry& g, void* stream) {
    cudaStream_t cs = (cudaStream_t) stream;
    cudaMemsetAsync(s.gdn_state, 0, (size_t) s.gdn_alloc * gdn_state_floats(g) * 4, cs);
    for (int64_t j = 0; j < s.qsa_alloc; ++j) qsa_state_zero(s.qsa_states[s.qsa_ord0 + j], g, stream);
    cudaMemsetAsync(s.ple_hist, 0, (size_t) ple_hist_bytes(), cs);
    s.ple_prev[0] = -1;
    s.ple_prev[1] = -1;
    s.ple_token = -1;
    session_shadow_reset(s, stream);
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
    delete s.kv_disk;
    s.kv_disk = nullptr;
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
    for (int64_t j = 0; s.qsa_states != nullptr && j < s.qsa_alloc; ++j) {
        const QsaState& st = s.qsa_states[s.qsa_ord0 + j];
        if (st.kv_arena == nullptr && st.kv_group == nullptr) return 0;
        if (st.kv_arena != nullptr) c = c < 0 ? st.kv_arena->shared_cells() : std::min(c, st.kv_arena->shared_cells());
    }
    for (const KvArena* a : s.kv_extra) c = c < 0 ? a->shared_cells() : std::min(c, a->shared_cells());
    return c > 0 ? c : 0;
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
    uint64_t shared = 0;
    if (dst.kv_group != nullptr && src.kv_group != nullptr) {
        shared += dst.kv_group->share_prefix_from(*src.kv_group, prefix_cells, err);
        if (!err.empty()) return 0;
    }
    if (dst.qsa_states != nullptr && src.qsa_states != nullptr && dst.qsa_alloc == src.qsa_alloc) {
        for (int64_t j = 0; j < dst.qsa_alloc; ++j) {
            KvArena* da = dst.qsa_states[dst.qsa_ord0 + j].kv_arena;
            KvArena* sa = src.qsa_states[src.qsa_ord0 + j].kv_arena;
            if (da != nullptr && sa != nullptr) {
                shared += da->share_prefix_from(*sa, prefix_cells, err);
                if (!err.empty()) return 0;
            }
        }
    }
    return shared;
}

bool session_kv_privatize_from(SessionState& s, int64_t cells, std::string& err, uint64_t keep_free) {
    if (s.kv_group != nullptr && !s.kv_group->privatize_from(cells, err, keep_free)) return false;
    for (int64_t j = 0; s.qsa_states != nullptr && j < s.qsa_alloc; ++j)
        if (KvArena* a = s.qsa_states[s.qsa_ord0 + j].kv_arena)
            if (!a->privatize_from(cells, err, keep_free)) return false;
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
    for (int64_t j = 0; s.qsa_states != nullptr && j < s.qsa_alloc; ++j)
        if (KvArena* a = s.qsa_states[s.qsa_ord0 + j].kv_arena)
            if (!a->map(cells, err)) return false;
    for (KvArena* a : s.kv_extra)
        if (!a->map(cells, err)) return false;
    return true;
}

bool session_kv_unmap(SessionState& s, int64_t cells, std::string& err) {
    for (int64_t j = 0; s.qsa_states != nullptr && j < s.qsa_alloc; ++j)
        if (KvArena* a = s.qsa_states[s.qsa_ord0 + j].kv_arena)
            if (!a->unmap(cells, err)) return false;
    for (KvArena* a : s.kv_extra)
        if (!a->unmap(cells, err)) return false;
    return true;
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
    if (s.kv_disk != nullptr) s.kv_disk->reset_state();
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
    session_shadow_reset(s, stream);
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
    s.shadow_meta_dev = (int32_t*) take(2 * sizeof(int32_t));
    for (int64_t j = 0; j < s.qsa_alloc; ++j) s.qsa_states[s.qsa_ord0 + j].shadow_meta = s.shadow_meta_dev;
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
    session_shadow_reset(s, stream);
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
    dst.shadow_track = src.shadow_track;
    if (dst.shadow_meta_dev != nullptr && src.shadow_meta_dev != nullptr &&
        !copy(dst.shadow_meta_dev, src.shadow_meta_dev, 2 * sizeof(int32_t))) {
        err = "a session state copy could not be queued";
        return false;
    }
    return true;
}

namespace {
bool session_shadow_dims(const SessionState& s, int32_t& sink_len, int32_t& tail_len, int32_t& tail_cap) {
    if (s.qsa_states == nullptr || s.qsa_alloc <= 0) return false;
    const QsaState& q = s.qsa_states[s.qsa_ord0];
    if (q.shadow_k == nullptr || (q.shadow_sink <= 0 && q.shadow_tail <= 0)) return false;
    sink_len = q.shadow_sink;
    tail_len = q.shadow_tail;
    tail_cap = q.shadow_tail_cap;
    return true;
}
}  // namespace

void session_shadow_sync(SessionState& s, void* stream) {
    int32_t sink_len = 0, tail_len = 0, tail_cap = 0;
    if (!session_shadow_dims(s, sink_len, tail_len, tail_cap) || s.shadow_meta_dev == nullptr) return;
    const int32_t meta[2] = {s.shadow_track.sink_valid, s.shadow_track.valid_from};
    if (stream != nullptr) {
        (void) cudaMemcpyAsync(s.shadow_meta_dev, meta, sizeof meta, cudaMemcpyHostToDevice, (cudaStream_t) stream);
    } else {
        (void) cudaMemcpy(s.shadow_meta_dev, meta, sizeof meta, cudaMemcpyHostToDevice);
    }
    s.shadow_track.synced_sink = meta[0];
    s.shadow_track.synced_valid_from = meta[1];
}

void session_shadow_reset(SessionState& s, void* stream) {
    int32_t sink_len = 0, tail_len = 0, tail_cap = 0;
    if (!session_shadow_dims(s, sink_len, tail_len, tail_cap)) return;
    basalt::kernels::kv_shadow_track_reset(s.shadow_track, sink_len);
    session_shadow_sync(s, stream);
}

void session_shadow_advance(SessionState& s, int64_t pos_end) {
    int32_t sink_len = 0, tail_len = 0, tail_cap = 0;
    if (!session_shadow_dims(s, sink_len, tail_len, tail_cap)) return;
    basalt::kernels::kv_shadow_track_advance(s.shadow_track, pos_end);
}

void session_shadow_commit_host(SessionState& s, int64_t pos_end) {
    int32_t sink_len = 0, tail_len = 0, tail_cap = 0;
    if (!session_shadow_dims(s, sink_len, tail_len, tail_cap)) return;
    basalt::kernels::kv_shadow_track_rewind(s.shadow_track, pos_end, sink_len, tail_cap);
}

void session_shadow_prepare(SessionState& s, int64_t pos0, void* stream) {
    int32_t sink_len = 0, tail_len = 0, tail_cap = 0;
    if (!session_shadow_dims(s, sink_len, tail_len, tail_cap)) return;
    if (pos0 < s.shadow_track.tail_hi)
        basalt::kernels::kv_shadow_track_rewind(s.shadow_track, pos0, sink_len, tail_cap);
    const int64_t need_floor = tail_len > 0 ? pos0 - (int64_t) tail_len + 1 : INT64_MAX;
    const bool vf_matters = tail_len > 0 && s.shadow_track.valid_from != s.shadow_track.synced_valid_from &&
                            (s.shadow_track.synced_valid_from < 0 ||
                             std::max<int64_t>(s.shadow_track.valid_from, s.shadow_track.synced_valid_from) > need_floor);
    if (s.shadow_track.sink_valid != s.shadow_track.synced_sink || vf_matters)
        session_shadow_sync(s, stream);
}

void session_shadow_rewind(SessionState& s, int64_t pos, void* stream) {
    int32_t sink_len = 0, tail_len = 0, tail_cap = 0;
    if (!session_shadow_dims(s, sink_len, tail_len, tail_cap)) return;
    basalt::kernels::kv_shadow_track_rewind(s.shadow_track, pos, sink_len, tail_cap);
    if (s.shadow_track.sink_valid != s.shadow_track.synced_sink ||
        s.shadow_track.valid_from != s.shadow_track.synced_valid_from)
        session_shadow_sync(s, stream);
}

void session_shadow_invalidate(SessionState& s, int64_t pos, void* stream) {
    int32_t sink_len = 0, tail_len = 0, tail_cap = 0;
    if (!session_shadow_dims(s, sink_len, tail_len, tail_cap)) return;
    basalt::kernels::kv_shadow_track_invalidate(s.shadow_track, pos);
    session_shadow_sync(s, stream);
}

}  // namespace basalt::core
