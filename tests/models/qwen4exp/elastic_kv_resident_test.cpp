// tests/models/qwen4exp/elastic_kv_resident_test.cpp - GPU tests for elastic idx_pooled/RoPE and lazy batch slots under --kv-resident.
#include "basalt/core/vmm.hpp"
#include "basalt/models/qwen4exp/decode/conversation_snapshot.hpp"
#include "basalt/models/qwen4exp/decode/kv_arena.hpp"
#include "basalt/models/qwen4exp/decode/layer.hpp"
#include "basalt/models/qwen4exp/decode/session.hpp"
#include "basalt/models/qwen4exp/kernels/kv_disk.hpp"
#include "basalt/models/qwen4exp/kernels/rope.hpp"
#include "models/qwen4exp/decode/layer_internal.hpp"
#include "models/qwen4exp/decode/tensor_index.hpp"
#include "models/qwen4exp/load/elastic_plan.hpp"
#include "models/qwen4exp/serve/slot_back.hpp"

#include <cuda_runtime.h>

#include <algorithm>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <filesystem>
#include <string>
#include <vector>

using namespace basalt::core;
using basalt::models::qwen4exp::serve::SlotBacking;
using basalt::models::qwen4exp::serve::remap_fresh_sides;

namespace {

int g_fail = 0;

void check(bool ok, const char* what) {
    if (!ok) {
        std::fprintf(stderr, "FAIL: %s\n", what);
        ++g_fail;
    }
}

void cuda_check(cudaError_t e, const char* where) {
    if (e != cudaSuccess) {
        std::fprintf(stderr, "CUDA error at %s: %s\n", where, cudaGetErrorString(e));
        std::exit(1);
    }
}

ModelGeometry tiny_qsa_geometry() {
    ModelGeometry g;
    g.n_layers = 8;
    g.qsa_interval = 4;   // 2 QSA layers, 6 GDN layers
    g.n_expert = 16;
    g.n_expert_used = 4;
    return g;
}

bool buf_equal(const ConversationBuffer& a, const ConversationBuffer& b) {
    if (a.size() != b.size()) return false;
    std::vector<uint8_t> va(a.size()), vb(b.size());
    return a.read(va.data(), 0, va.size()) && b.read(vb.data(), 0, vb.size()) && va == vb;
}

bool snap_equal(const ConversationKv& a, const ConversationKv& b) {
    return buf_equal(a.k, b.k) && buf_equal(a.v, b.v) && buf_equal(a.k_scale, b.k_scale) &&
           buf_equal(a.v_scale, b.v_scale) && buf_equal(a.pooled, b.pooled);
}

void check_map_value(const QsaState& st, int32_t expected, const char* label) {
    std::vector<int32_t> pt((size_t) st.n_pages, expected ^ 1);
    std::vector<int32_t> sb((size_t) st.n_slots, expected ^ 1);
    std::vector<int32_t> ss((size_t) st.n_slots, expected ^ 1);
    cuda_check(cudaMemcpy(pt.data(), st.map.page_table, pt.size() * sizeof(int32_t), cudaMemcpyDeviceToHost), label);
    cuda_check(cudaMemcpy(sb.data(), st.map.slot_block, sb.size() * sizeof(int32_t), cudaMemcpyDeviceToHost), label);
    cuda_check(cudaMemcpy(ss.data(), st.map.slot_stamp, ss.size() * sizeof(int32_t), cudaMemcpyDeviceToHost), label);
    bool pt_ok = true, sb_ok = true, ss_ok = true;
    for (int32_t v : pt) if (v != expected) { pt_ok = false; break; }
    for (int32_t v : sb) if (v != expected) { sb_ok = false; break; }
    for (int32_t v : ss) if (v != expected) { ss_ok = false; break; }
    check(pt_ok && sb_ok && ss_ok, label);
}

void check_map_reset(const QsaState& st, const char* label) { check_map_value(st, -1, label); }

void check_rope_prefix(const QsaState& st, int64_t n_rot, int64_t cells,
                       const std::vector<float>& ref_cos, const std::vector<float>& ref_sin, const char* label) {
    const size_t n = (size_t) cells * (size_t) (n_rot / 2);
    std::vector<float> got_cos(n), got_sin(n);
    cuda_check(cudaMemcpy(got_cos.data(), st.cos_tab, n * sizeof(float), cudaMemcpyDeviceToHost), label);
    cuda_check(cudaMemcpy(got_sin.data(), st.sin_tab, n * sizeof(float), cudaMemcpyDeviceToHost), label);
    const bool ok = std::memcmp(got_cos.data(), ref_cos.data(), n * sizeof(float)) == 0 &&
                    std::memcmp(got_sin.data(), ref_sin.data(), n * sizeof(float)) == 0;
    check(ok, label);
}

SlotBacking backing(SessionState& slot, int dev) {
    return {&slot, session_kv_cells(slot), dev};
}

bool admit_and_remap(SessionState& slot, int64_t cells, int dev, bool* was_fresh, std::string& err) {
    const SlotBacking before = backing(slot, dev);
    if (was_fresh != nullptr) *was_fresh = before.fresh();
    return session_kv_map(slot, cells, err) && remap_fresh_sides({before}, slot_state_remap, err);
}

void test_single_layer_grouped_reset(const char* name, const ModelGeometry& g, int64_t K, int dev) {
    // Split stage with 1 QSA layer (layer_lo=0, layer_hi=qsa_interval): idx_pooled_stride == idx_key_dim even though
    // idx_pooled lives in kv_group. Resetting at a 4,096-cell floor under a 65,536-cell resident limit must use
    // kv_group's backed cell count (not the RoPE kv_arena's or null).
    const int64_t single_hi = g.qsa_interval;
    const int64_t max_cells = 65536;
    const int64_t floor_cells = 4096;
    qsa_set_kv_resident(max_cells);
    qsa_set_kv_elastic(floor_cells);

    SessionState s1;
    void* sb1 = nullptr;
    cuda_check(cudaMalloc(&sb1, session_bytes(g, max_cells, K, 0, single_hi)), "cudaMalloc 1-layer stage");
    check(session_init(g, max_cells, K, sb1, s1, 0, single_hi) > 0, "session_init 1-layer stage");
    const QsaState& q1 = s1.qsa_states[s1.qsa_primary()];
    check(s1.qsa_alloc == 1 && q1.kv_mode == 0 && q1.kv_group != nullptr, "1-layer stage uses grouped mode 0");
    check(q1.idx_pooled_stride == g.idx_key_dim && q1.idx_pooled_arena == q1.kv_group,
          "1-layer stage tracks kv_group as idx_pooled owner despite stride == idx_dim");

    session_zero(s1, g, nullptr, nullptr);
    cuda_check(cudaDeviceSynchronize(), "1-layer stage session_zero at floor");

    std::string err;
    check(session_kv_map(s1, max_cells, err), "1-layer stage grow to max_cells");
    session_zero(s1, g, nullptr, nullptr);
    cuda_check(cudaDeviceSynchronize(), "1-layer stage session_zero at full");
    check(session_kv_unmap(s1, floor_cells, err), "1-layer stage shrink to floor");
    session_zero(s1, g, nullptr, nullptr);
    cuda_check(cudaDeviceSynchronize(), "1-layer stage session_zero after shrink");
    check(session_kv_unmap(s1, 0, err), "1-layer stage unmap to 0");
    session_zero(s1, g, nullptr, nullptr);
    cuda_check(cudaDeviceSynchronize(), "1-layer stage session_zero at 0");

    // Lazy extra slot on the same 1-layer stage (share_rope != nullptr -> kv_arena == nullptr, idx_pooled_arena == kv_group).
    const uint64_t slot_b = slot_state_bytes(g, max_cells, 0, single_hi);
    KvArena* lazy = new KvArena();
    check(lazy->open({slot_b}, 1, max_cells, err), "1-layer lazy slot KvArena open");
    SessionState slot;
    qsa_set_kv_lazy(true);
    check(slot_state_init(g, max_cells, K, lazy->array(0), slot, s1, 0, single_hi) > 0, "1-layer lazy slot_state_init");
    qsa_set_kv_lazy(false);
    slot.kv_extra.push_back(lazy);
    const QsaState& qs = slot.qsa_states[slot.qsa_primary()];
    check(qs.kv_arena == nullptr && qs.kv_group != nullptr && qs.idx_pooled_arena == qs.kv_group,
          "1-layer lazy slot has null kv_arena and kv_group as idx_pooled owner");
    bool fresh = false;
    check(admit_and_remap(slot, floor_cells, dev, &fresh, err) && fresh, "1-layer lazy slot admit at floor");
    slot_state_zero(slot, g, nullptr);
    cuda_check(cudaDeviceSynchronize(), "1-layer lazy slot_state_zero at floor");

    session_release(slot);
    delete[] slot.qsa_states;
    delete lazy;
    session_release(s1);
    delete[] s1.qsa_states;
    cuda_check(cudaFree(sb1), "cudaFree 1-layer stage");
    (void) name;
}

// Two logical ranks on one device let the peer refuse a grow without exhausting VRAM.
void test_tensor_slot(const ModelGeometry& g, int64_t cells, const SessionState& solo, int dev) {
    const int64_t floor = kElasticKvBaseBatch;
    std::string err;
    KvArena a, b, flat;
    check(open_tensor_slot(g, cells - 1, flat, err) && !flat.valid(), "tensor unaligned context stays eager");
    check(open_tensor_slot(g, qsa_kv_resident(), flat, err) && !flat.valid(), "tensor resident KV stays eager");
    if (!open_tensor_slot(g, cells, a, err) || !open_tensor_slot(g, cells, b, err) || !a.valid() || !b.valid()) {
        check(false, "open tensor slot pair");
        return;
    }
    const auto full = a.mapped_bytes();
    const auto gran = a.granularity();
    check(full == (slot_state_bytes(g, cells) + gran - 1) / gran * gran, "tensor full allocation matches plan");
    SessionState s;
    const auto used = slot_state_init(g, cells, g.n_expert_used, a.array(0), s, solo, 0, -1, &a);
    if (!used) { check(false, "tensor carve"); return; }
    check(used <= slot_state_bytes(g, cells, 0, -1, true), "tensor fixed state fits before index");
    auto& q = s.qsa_states[0];
    auto& other = s.qsa_states[1];
    check(q.idx_pooled_arena == &a && other.idx_pooled == q.idx_pooled + g.idx_key_dim &&
          q.idx_pooled_stride == g.idx_key_dim * g.n_qsa_layers(), "tensor layer-interleaved index");
    float* const last = other.idx_pooled + (other.idx_pooled_rows - 1) * other.idx_pooled_stride;
    const float salt = 29;
    cuda_check(cudaMemcpy(last, &salt, sizeof(float), cudaMemcpyHostToDevice), "write last spare row");
    check(a.unmap(floor, err) && b.unmap(floor, err), "release tensor tails");
    const auto small = a.mapped_bytes();
    check(small < full && small == a.bytes_for(floor), "only fixed state and first extent remain");
    slot_state_zero(s, g, nullptr);
    cuda_check(cudaDeviceSynchronize(), "reset partially mapped tensor state");
    ConversationKv out;
    check(!conversation_kv_save(out, q, g, cells, true, err), "refuse snapshot past tensor extent");
    err.clear();
    cuda_check(cudaMemcpy(q.idx_pooled, &salt, sizeof(float), cudaMemcpyHostToDevice), "seed live row");
    bool refused = false;
    const TensorIndexSide primary{&a, dev, 0}, peer{&b, dev, 0};
    check(!grow_tensor_slot(primary, {&b, dev, UINT64_MAX}, cells, refused, err) && refused,
          "peer reserve refuses tensor grow");
    check(a.mapped_bytes() == small && b.mapped_bytes() == small && a.usable() && b.usable(),
          "tensor grow rolls first rank back");
    err.clear();
    check(!grow_tensor_slot(primary, peer, cells + 1, refused, err) && !refused, "reject tensor grow past cap");
    err.clear();
    if (grow_tensor_slot(primary, peer, cells, refused, err) && a.mapped_bytes() == full && b.mapped_bytes() == full) {
        float first = 0, tail = 1;
        cuda_check(cudaMemcpy(&first, q.idx_pooled, sizeof(float), cudaMemcpyDeviceToHost), "read preserved row");
        cuda_check(cudaMemcpy(&tail, last, sizeof(float), cudaMemcpyDeviceToHost), "read regrown row");
        check(first == salt && tail == 0, "tensor growth preserves prefix and clears tail at stable addresses");
    } else check(false, "regrow both tensor ranks");
    session_release(s);
    delete[] s.qsa_states;
}

void test_compact_slot(ModelGeometry g, int64_t cells, const SessionState& solo) {
    check(!tensor_compact_bytes(g, cells), "reject unsplit geometry");
    g.n_head_kv = 1; g.n_head = 8;
    const auto bytes = tensor_compact_bytes(g, cells);
    check(bytes && bytes < slot_state_bytes(g, cells), "smaller compact tensor allocation");
    check(!tensor_compact_bytes(g, cells - 1), "reject incomplete block");
    check(tensor_host_index_bytes(g, cells) == 2 * (uint64_t(cells) / 4 + 2) * 512, "host charge includes spare rows");
    KvArena arena;
    std::string err;
    if (!open_tensor_slot(g, cells, arena, err, true) || !arena.valid()) { check(false, "open compact tensor slot"); return; }
    SessionState slot;
    if (!slot_state_init(g, cells, g.n_expert_used, arena.array(0), slot, solo, 0, -1, &arena, true)) {
        check(false, "compact tensor carve"); return;
    }
    auto& a = slot.qsa_states[0]; auto& b = slot.qsa_states[1];
    const auto full = arena.mapped_bytes();
    check(a.idx_preview && b.idx_preview == a.idx_preview + 50 && a.idx_preview_stride == 100 &&
          a.idx_pooled_stride == 128 && a.idx_pooled != b.idx_pooled, "separate host keys, interleaved previews");
    const auto last = b.idx_pooled_rows - 1;
    auto* tail = b.idx_preview + last * b.idx_preview_stride + 49;
    cuda_check(cudaMemset(tail, 1, sizeof(*tail)), "touch last preview");
    cuda_check(cudaDeviceSynchronize(), "settle preview writes");
    check(arena.unmap(kElasticKvBaseBatch, err) && arena.mapped_bytes() < full, "trim packed index");
    slot_state_zero(slot, g, nullptr);
    cuda_check(cudaDeviceSynchronize(), "reset compact slot");
    check(arena.map(cells, err) && arena.mapped_bytes() == full, "regrow packed index");
    uint32_t value = 1;
    cuda_check(cudaMemcpy(&value, tail, sizeof(value), cudaMemcpyDeviceToHost), "read regrown preview");
    check(!value, "preview address is stable and cleared");
    session_release(slot);
    delete[] slot.qsa_states;
}

void test_format(const char* name, bool int8, bool fp4, bool k8v5, int dev) {
    const ModelGeometry g = tiny_qsa_geometry();
    const int64_t K = g.n_expert_used;
    const uint64_t gran = KvArena::map_granularity();
    // Ensure max_cells spans multiple VMM granules of idx_pooled (512 B per 4-cell block = 128 B/cell)
    // and RoPE (cos/sin each 128 B/cell for n_rot = 64).
    const int64_t resident = 20480;
    const int64_t floor_cells = 4096;
    const int64_t min_multi_gran = (int64_t) ((4 * gran) / 128);
    const int64_t max_cells = std::max<int64_t>(65536, ((min_multi_gran + 4095) / 4096) * 4096);
    const int64_t grown_cells = std::max<int64_t>(40000, max_cells * 3 / 4);

    std::vector<float> ref_cos((size_t) max_cells * (size_t) (g.n_rot / 2));
    std::vector<float> ref_sin((size_t) max_cells * (size_t) (g.n_rot / 2));
    basalt::kernels::build_rope_table((int) g.n_rot, basalt::kernels::rope_scaling(), (int) max_cells,
                                      ref_cos.data(), ref_sin.data());

    qsa_set_kv_int8(int8);
    qsa_set_kv_fp4(fp4);
    qsa_set_kv_hybrid(false);
    qsa_set_kv_k8v5(k8v5);
    qsa_set_kv_resident(resident);

    // Fixed state with elastic_kv=true omits idx_pooled and RoPE, while keeping the fixed resident K/V slot pool.
    const uint64_t fixed_whole = session_bytes(g, max_cells, K, 0, g.n_layers, false);
    const uint64_t fixed_elastic = session_bytes(g, max_cells, K, 0, g.n_layers, true);
    check(fixed_elastic < fixed_whole, name);

    qsa_set_kv_elastic(floor_cells);
    SessionState ss;
    void* sbuf = nullptr;
    const uint64_t sbytes = session_bytes(g, max_cells, K, 0, g.n_layers);
    check(sbytes == fixed_elastic, "session_bytes default matches elastic_kv=true");
    cuda_check(cudaMalloc(&sbuf, sbytes), "cudaMalloc solo");
    check(session_init(g, max_cells, K, sbuf, ss) > 0, "session_init elastic kv_resident");

    const QsaState& q0 = ss.qsa_states[ss.qsa_primary()];
    check(q0.kv_mode == 1, "solo kv_mode == 1");
    check(q0.kv_arena != nullptr && q0.kv_group == nullptr && q0.idx_pooled_arena == q0.kv_arena,
          "solo uses per-layer elastic KvArena");
    check(q0.idx_pooled_stride == g.idx_key_dim, "solo idx_pooled remains contiguous");
    check(session_kv_grow_bytes(ss, max_cells) + session_kv_mapped_bytes(ss) == session_kv_bytes_for(ss, max_cells),
          "solo grow counts the unmapped part of the full session");
    check(session_kv_cells(ss) >= floor_cells && session_kv_cells(ss) < max_cells, "solo starts backed near floor");
    check_rope_prefix(q0, g.n_rot, floor_cells, ref_cos, ref_sin, "solo RoPE matches host table at floor");

    // Exact byte parity between runtime KvArena::bytes_for and planner session_kv_floor_bytes.
    for (int64_t c : {int64_t{0}, floor_cells, resident, grown_cells, max_cells}) {
        const uint64_t got = session_kv_bytes_for(ss, c);
        const uint64_t want = session_kv_floor_bytes(g, max_cells, 0, g.n_layers, true, gran, c);
        check(got == want, "solo session_kv_floor_bytes matches session_kv_bytes_for");
    }

    // Grow past resident window across multiple VMM granules: verify RoPE contents and qsa_state_zero safety.
    std::string err;
    check(session_kv_map(ss, grown_cells, err), "solo grow past kv_resident");
    check(session_kv_cells(ss) >= grown_cells, "solo cells grown");
    check_rope_prefix(q0, g.n_rot, grown_cells, ref_cos, ref_sin, "solo RoPE matches host table after grow");
    session_zero(ss, g, nullptr, nullptr);
    cuda_check(cudaDeviceSynchronize(), "session_zero after grow");
    check_map_reset(q0, "solo map reset after session_zero");

    // Snapshot capture/restore round-trip on elastic kv_mode == 1 (K8V5 snapshots require kv_mode == 0).
    if (!k8v5) {
        ConversationKv snap_a, snap_b;
        const int64_t upto = resident + 4096;
        check(conversation_kv_save(snap_a, q0, g, upto, true, err), "elastic kv_mode==1 snapshot save");
        uint8_t salt = 0x5a;
        for (ConversationBuffer* b : {&snap_a.k, &snap_a.v, &snap_a.pooled}) {
            b->visit(0, b->size(), [&](uint8_t* p, size_t n, size_t off) {
                for (size_t i = 0; i < n; ++i) p[i] = (uint8_t) ((salt + off + i * 13) & 0xff);
                return true;
            });
            salt += 17;
        }
        check(conversation_kv_restore(snap_a, q0, g, upto, true, err), "elastic kv_mode==1 snapshot restore");
        cuda_check(cudaDeviceSynchronize(), "snapshot restore sync");
        check_map_reset(q0, "solo map reset after snapshot restore");
        check(conversation_kv_save(snap_b, q0, g, upto, true, err), "elastic kv_mode==1 snapshot readback");
        check(snap_equal(snap_a, snap_b), "elastic kv_mode==1 snapshot byte-exact round-trip");
    }

    // Shrink and re-grow RoPE: newly remapped upper granules must be repopulated from host contents.
    const uint64_t mapped_grown = session_kv_mapped_bytes(ss);
    check(session_kv_unmap(ss, floor_cells, err), "solo shrink back to floor");
    check(session_kv_mapped_bytes(ss) < mapped_grown, "solo unmap freed VRAM");
    check(session_kv_map(ss, grown_cells, err), "solo regrow after shrink");
    check_rope_prefix(q0, g.n_rot, grown_cells, ref_cos, ref_sin, "solo RoPE repopulated after shrink+regrow");

    // Verify qsa_state_zero is safe when elastic idx_pooled is completely unmapped (cells() == 0).
    check(session_kv_unmap(ss, 0, err), "solo unmap to 0");
    check(session_kv_cells(ss) == 0, "solo cells == 0");
    session_zero(ss, g, nullptr, nullptr);
    cuda_check(cudaDeviceSynchronize(), "session_zero at cells == 0");

    // Lazy batch slot under kv_mode == 1: 0 bytes mapped at init, exact floor parity, admission/remap path.
    const uint64_t slot_b = slot_state_bytes(g, max_cells, 0, g.n_layers);
    KvArena* lazy = new KvArena();
    check(lazy->open({slot_b}, 1, max_cells, err), "lazy slot KvArena open");
    SessionState slot;
    qsa_set_kv_lazy(true);
    check(slot_state_init(g, max_cells, K, lazy->array(0), slot, ss, 0, g.n_layers) > 0, "lazy slot_state_init");
    qsa_set_kv_lazy(false);
    slot.kv_extra.push_back(lazy);

    check(session_kv_mapped_bytes(slot) == 0, "lazy slot starts with 0 VRAM mapped");
    check(session_kv_grow_bytes(slot, max_cells) == session_kv_bytes_for(slot, max_cells),
          "lazy slot grow counts its entire allocation");
    check(session_kv_cells(slot) == 0, "lazy slot starts with 0 cells backed");
    check(backing(slot, dev).fresh(), "lazy slot needs remap at 0 cells");
    for (int64_t c : {int64_t{0}, floor_cells, grown_cells, max_cells}) {
        const uint64_t got = session_kv_bytes_for(slot, c);
        const uint64_t want = session_kv_floor_bytes(g, max_cells, 0, g.n_layers, false, gran, c);
        check(got == want, "lazy slot session_kv_floor_bytes matches session_kv_bytes_for");
    }

    // First wake from 0: fresh VMM pages hold 0s until remap_fresh_sides resets KvStreamMap entries to -1.
    const SlotBacking first = backing(slot, dev);
    check(first.fresh(), "first wake flags slot as fresh");
    check(session_kv_map(slot, 8192, err), "lazy slot first map");
    check_map_value(slot.qsa_states[slot.qsa_primary()], 0, "freshly VMM-backed lazy slot map starts zeroed before remap");
    slot.ple_prev[0] = 42;
    slot.ple_token = 7;
    check(remap_fresh_sides({first}, slot_state_remap, err), "first wake remap_fresh_sides");
    check(session_kv_mapped_bytes(slot) >= slot_b, "lazy slot mapped fixed pool + elastic idx_pooled");
    check(session_kv_grow_bytes(slot, max_cells) + session_kv_mapped_bytes(slot) == session_kv_bytes_for(slot, max_cells),
          "active slot grow counts only its remaining allocation");
    check(slot.ple_prev[0] == -1 && slot.ple_prev[1] == -1 && slot.ple_token == -1, "remap resets PLE window");
    check(!backing(slot, dev).fresh(), "backed lazy slot no longer needs remap");
    for (int64_t j = 0; j < slot.qsa_alloc; ++j)
        check_map_reset(slot.qsa_states[slot.qsa_ord0 + j], "lazy slot map reset after first remap");

    // Non-fresh grow and partial shrink preserve active KvStreamMap state (must not remap).
    const int32_t sentinel = 17;
    cuda_check(cudaMemcpy(slot.qsa_states[slot.qsa_primary()].map.page_table, &sentinel, sizeof(int32_t),
                          cudaMemcpyHostToDevice),
               "write sentinel");
    bool grow_fresh = true;
    check(admit_and_remap(slot, grown_cells, dev, &grow_fresh, err) && !grow_fresh, "active grow is not fresh");
    int32_t got_sentinel = 0;
    cuda_check(cudaMemcpy(&got_sentinel, slot.qsa_states[slot.qsa_primary()].map.page_table, sizeof(int32_t),
                          cudaMemcpyDeviceToHost),
               "read sentinel after grow");
    check(got_sentinel == sentinel, "active grow preserves KvStreamMap");
    check(session_kv_unmap(slot, 8192, err) && !backing(slot, dev).fresh(), "partial shrink keeps slot mapped");
    cuda_check(cudaMemcpy(&got_sentinel, slot.qsa_states[slot.qsa_primary()].map.page_table, sizeof(int32_t),
                          cudaMemcpyDeviceToHost),
               "read sentinel after partial shrink");
    check(got_sentinel == sentinel, "partial shrink preserves KvStreamMap");

    // Park/evict lazy slot back to 0 VRAM, then wake a second time through the admission/remap path.
    check(session_kv_unmap(slot, 0, err), "lazy slot unmap to 0");
    check(session_kv_mapped_bytes(slot) == 0 && backing(slot, dev).fresh(), "lazy slot returned to 0 VRAM");
    // A failed admission may map the fixed state but leave the index empty. The minimum cell count
    // is still zero, so rollback must look at the individual arenas before retrying.
    check(lazy->map(8192, err), "partial slot admission");
    check(session_kv_cells(slot) == 0 && session_kv_mapped_bytes(slot) > 0, "partial state has no usable cells");
    check(session_kv_unmap_bytes(slot, 0) == session_kv_mapped_bytes(slot), "all partial pages are releasable");
    check(session_kv_unmap(slot, 0, err) && session_kv_mapped_bytes(slot) == 0, "rollback drops partial state");
    bool wake2_fresh = false;
    check(admit_and_remap(slot, 12288, dev, &wake2_fresh, err) && wake2_fresh, "lazy slot second admission");
    for (int64_t j = 0; j < slot.qsa_alloc; ++j)
        check_map_reset(slot.qsa_states[slot.qsa_ord0 + j], "lazy slot map reset after second remap");

    // Verify remap_fresh_sides propagates errors and stops before later sides.
    {
        int calls = 0;
        std::string rerr;
        const bool ok = remap_fresh_sides({first, first},
            [&](SessionState&, std::string& e) {
                ++calls;
                e = "simulated sync error";
                return false;
            },
            rerr);
        check(!ok && calls == 1 && rerr == "simulated sync error", "remap_fresh_sides propagates remap failure");
    }

    // COW prefix sharing under kv_mode == 1: solo -> fresh lazy slot (non-RoPE layers share idx_pooled
    // granules read-only) and extra slot -> fresh lazy slot (all QSA layers share idx_pooled).
    {
        check(session_kv_map(ss, grown_cells, err), "cow: grow solo to grown_cells");
        check(session_kv_map(slot, grown_cells, err), "cow: grow slot to grown_cells");
        const int64_t pooled_rows = grown_cells / g.idx_block;
        const size_t pooled_bytes = (size_t) pooled_rows * (size_t) g.idx_key_dim * sizeof(float);
        auto fill_pooled = [&](const SessionState& s, uint8_t base_salt) {
            std::vector<uint8_t> buf(pooled_bytes);
            for (int64_t j = 0; j < s.qsa_alloc; ++j) {
                const QsaState& st = s.qsa_states[s.qsa_ord0 + j];
                for (size_t i = 0; i < buf.size(); ++i)
                    buf[i] = (uint8_t) ((base_salt + j * 31 + (i / 4096) * 7 + i * 13) & 0xff);
                cuda_check(cudaMemcpy(st.idx_pooled, buf.data(), buf.size(), cudaMemcpyHostToDevice),
                           "cow: seed idx_pooled");
            }
        };
        auto check_pooled_equal = [&](const SessionState& a, const SessionState& b, const char* label) {
            std::vector<uint8_t> va(pooled_bytes), vb(pooled_bytes);
            bool eq = true;
            for (int64_t j = 0; j < a.qsa_alloc; ++j) {
                cuda_check(cudaMemcpy(va.data(), a.qsa_states[a.qsa_ord0 + j].idx_pooled, pooled_bytes,
                                      cudaMemcpyDeviceToHost),
                           label);
                cuda_check(cudaMemcpy(vb.data(), b.qsa_states[b.qsa_ord0 + j].idx_pooled, pooled_bytes,
                                      cudaMemcpyDeviceToHost),
                           label);
                if (va != vb) { eq = false; break; }
            }
            check(eq, label);
        };
        fill_pooled(ss, 0x21);
        fill_pooled(slot, 0x67);

        KvArena* lazy2 = new KvArena();
        check(lazy2->open({slot_b}, 1, max_cells, err), "cow: lazy2 KvArena open");
        SessionState slot2;
        qsa_set_kv_lazy(true);
        check(slot_state_init(g, max_cells, K, lazy2->array(0), slot2, ss, 0, g.n_layers) > 0,
              "cow: lazy2 slot_state_init");
        qsa_set_kv_lazy(false);
        slot2.kv_extra.push_back(lazy2);

        // 1) solo -> fresh lazy slot: layer 0 has 3 arrays (idx_pooled + cos/sin) vs 1, so layer 1 shares.
        const uint64_t sh1 = session_kv_share_prefix(slot2, ss, grown_cells, err);
        check(err.empty() && sh1 >= gran && session_kv_has_read_only(slot2),
              "cow: solo -> lazy shares non-RoPE idx_pooled granules");
        check(session_kv_cells(slot2) == 0 && backing(slot2, dev).fresh(),
              "cow: shared lazy slot stays fresh before state arena maps");
        bool fresh1 = false;
        check(admit_and_remap(slot2, grown_cells, dev, &fresh1, err) && fresh1,
              "cow: admit_and_remap solo -> lazy");
        for (int64_t j = 0; j < slot2.qsa_alloc; ++j)
            check_map_reset(slot2.qsa_states[slot2.qsa_ord0 + j], "cow: solo -> lazy map reset");
        if (!k8v5) {
            for (int64_t j = 0; j < slot2.qsa_alloc; ++j)
                check(conversation_kv_copy(ss.qsa_states[ss.qsa_ord0 + j], slot2.qsa_states[slot2.qsa_ord0 + j],
                                           g, grown_cells, true, err),
                      "cow: conversation_kv_copy solo -> lazy skips read-only prefix");
            check_pooled_equal(ss, slot2, "cow: solo -> lazy idx_pooled matches");
        }
        check(session_kv_privatize_from(slot2, 0, err) && !session_kv_has_read_only(slot2),
              "cow: privatize solo -> lazy");
        slot_state_zero(slot2, g, nullptr);
        cuda_check(cudaDeviceSynchronize(), "cow: slot_state_zero after privatize solo -> lazy");

        // 2) extra slot -> fresh lazy slot: both QSA layers have 1 array and share idx_pooled granules.
        check(session_kv_unmap(slot2, 0, err) && session_kv_mapped_bytes(slot2) == 0, "cow: unmap slot2 to 0");
        const uint64_t sh2 = session_kv_share_prefix(slot2, slot, grown_cells, err);
        check(err.empty() && sh2 >= 2 * gran && session_kv_has_read_only(slot2),
              "cow: extra -> lazy shares all QSA layers' idx_pooled granules");
        bool fresh2 = false;
        check(admit_and_remap(slot2, grown_cells, dev, &fresh2, err) && fresh2,
              "cow: admit_and_remap extra -> lazy");
        for (int64_t j = 0; j < slot2.qsa_alloc; ++j)
            check_map_reset(slot2.qsa_states[slot2.qsa_ord0 + j], "cow: extra -> lazy map reset");
        if (!k8v5) {
            for (int64_t j = 0; j < slot2.qsa_alloc; ++j)
                check(conversation_kv_copy(slot.qsa_states[slot.qsa_ord0 + j], slot2.qsa_states[slot2.qsa_ord0 + j],
                                           g, grown_cells, true, err),
                      "cow: conversation_kv_copy extra -> lazy skips read-only prefix");
            check_pooled_equal(slot, slot2, "cow: extra -> lazy idx_pooled matches");
        }
        check(session_kv_privatize_from(slot2, 0, err) && !session_kv_has_read_only(slot2),
              "cow: privatize extra -> lazy");
        slot_state_zero(slot2, g, nullptr);
        cuda_check(cudaDeviceSynchronize(), "cow: slot_state_zero after privatize extra -> lazy");

        session_release(slot2);
        delete[] slot2.qsa_states;
        delete lazy2;
    }

    session_release(slot);
    delete[] slot.qsa_states;
    delete lazy;
    if (fp4) {
        qsa_set_kv_elastic(0);
        test_tensor_slot(g, max_cells, ss, dev);
        test_compact_slot(g, max_cells, ss);
        qsa_set_kv_elastic(floor_cells);
    }
    session_release(ss);
    delete[] ss.qsa_states;
    cuda_check(cudaFree(sbuf), "cudaFree solo");

    // Context <= kv_resident must still fall back to whole-in-VRAM elastic mode 0 (grouped QsaKvGroup).
    {
        const int64_t small_cells = 16384;
        SessionState s0;
        void* sb0 = nullptr;
        cuda_check(cudaMalloc(&sb0, session_bytes(g, small_cells, K, 0, g.n_layers)), "cudaMalloc mode0 fallback");
        check(session_init(g, small_cells, K, sb0, s0) > 0, "session_init mode0 fallback");
        const QsaState& qm0 = s0.qsa_states[s0.qsa_primary()];
        check(qm0.kv_mode == 0 && qm0.kv_group != nullptr && qm0.idx_pooled_arena == qm0.kv_group,
              "context <= kv_resident uses elastic mode 0");
        check(session_kv_bytes_for(s0, small_cells) == session_kv_floor_bytes(g, small_cells, 0, g.n_layers, true, gran, small_cells),
              "mode0 fallback floor parity");
        session_release(s0);
        delete[] s0.qsa_states;
        cuda_check(cudaFree(sb0), "cudaFree mode0 fallback");
    }

    // Single-QSA-layer split stage regression (idx_pooled_stride == idx_dim while owned by kv_group).
    test_single_layer_grouped_reset(name, g, K, dev);

    qsa_set_kv_elastic(0);
    qsa_set_kv_resident(0);
    qsa_set_kv_int8(false);
    qsa_set_kv_fp4(false);
    qsa_set_kv_k8v5(false);
    std::printf("  %-12s ok\n", name);
}

void test_two_stage_split(int dev0, int dev1) {
    // Two-stage layer split under --kv-resident (physical two-card when dev0 != dev1):
    // side 0 on dev0 owns [0, 12) (3 QSA layers), side 1 on dev1 owns [12, 16) (1 QSA layer).
    ModelGeometry g;
    g.n_layers = 16;
    g.qsa_interval = 4;
    g.n_expert = 16;
    g.n_expert_used = 4;
    const int64_t K = g.n_expert_used;
    const int devs[2] = {dev0, dev1};
    const int64_t lo[2] = {0, 12};
    const int64_t hi[2] = {12, 16};
    uint64_t gran[2] = {0, 0};
    for (int k = 0; k < 2; ++k) {
        const OnDevice on(devs[k]);
        gran[k] = KvArena::map_granularity();
    }
    const uint64_t max_gran = std::max(gran[0], gran[1]);
    const int64_t resident = 20480;
    const int64_t floor_cells = 4096;
    const int64_t shrink_cells = 8192;
    const int64_t min_multi_gran = (int64_t) ((4 * max_gran) / 128);
    const int64_t max_cells = std::max<int64_t>(65536, ((min_multi_gran + 4095) / 4096) * 4096);
    const int64_t grown_cells = std::max<int64_t>(40000, max_cells * 3 / 4);

    qsa_set_kv_int8(true);
    qsa_set_kv_fp4(false);
    qsa_set_kv_hybrid(false);
    qsa_set_kv_k8v5(false);
    qsa_set_kv_resident(resident);
    qsa_set_kv_elastic(floor_cells);

    SessionState stage[2];
    void* sbuf[2] = {nullptr, nullptr};
    SessionState slot[2];
    KvArena* lazy[2] = {nullptr, nullptr};
    uint64_t slot_b[2] = {0, 0};
    std::string err;

    for (int k = 0; k < 2; ++k) {
        const OnDevice on(devs[k]);
        const uint64_t sb = session_bytes(g, max_cells, K, lo[k], hi[k]);
        cuda_check(cudaMalloc(&sbuf[k], sb), "two-card: cudaMalloc stage");
        check(session_init(g, max_cells, K, sbuf[k], stage[k], lo[k], hi[k]) > 0, "two-card: session_init stage");
        check(stage[k].qsa_states[stage[k].qsa_primary()].kv_mode == 1, "two-card: stage uses kv_mode == 1");
        check(session_kv_mapped_bytes(stage[k]) ==
                  session_kv_floor_bytes(g, max_cells, lo[k], hi[k], true, gran[k], floor_cells),
              "two-card: stage startup mapped bytes equal planned floor bytes");
        for (int64_t c : {int64_t{0}, floor_cells, shrink_cells, resident, grown_cells, max_cells}) {
            check(session_kv_bytes_for(stage[k], c) ==
                      session_kv_floor_bytes(g, max_cells, lo[k], hi[k], true, gran[k], c),
                  "two-card: stage planned bytes match runtime bytes_for");
        }

        slot_b[k] = slot_state_bytes(g, max_cells, lo[k], hi[k]);
        lazy[k] = new KvArena();
        check(lazy[k]->open({slot_b[k]}, 1, max_cells, err), "two-card: lazy slot KvArena open");
        qsa_set_kv_lazy(true);
        check(slot_state_init(g, max_cells, K, lazy[k]->array(0), slot[k], stage[k], lo[k], hi[k]) > 0,
              "two-card: lazy slot_state_init");
        qsa_set_kv_lazy(false);
        slot[k].kv_extra.push_back(lazy[k]);

        check(session_kv_mapped_bytes(slot[k]) == 0 && session_kv_cells(slot[k]) == 0,
              "two-card: lazy slot starts with 0 VRAM mapped on each card");
        for (int64_t c : {int64_t{0}, floor_cells, shrink_cells, resident, grown_cells, max_cells}) {
            check(session_kv_bytes_for(slot[k], c) ==
                      session_kv_floor_bytes(g, max_cells, lo[k], hi[k], false, gran[k], c),
                  "two-card: lazy slot planned bytes match runtime bytes_for");
        }

        // Exact parity between --gpu-plan's size_sessions() and live allocated + mapped bytes on this card.
        basalt::models::qwen4exp::Options opt;
        opt.serve = true;
        opt.batch = 2;
        opt.kv = "int8";
        opt.kv_resident = resident;
        basalt::model::CardMemory plan_card;
        const uint64_t plan_tail = basalt::models::qwen4exp::generate::size_sessions(
            plan_card, opt, g, nullptr, 8, max_cells, floor_cells, 1, lo[k], hi[k]);
        const uint64_t live_startup = sb + session_kv_mapped_bytes(stage[k]) + session_kv_mapped_bytes(slot[k]);
        const uint64_t live_full = sb + session_kv_bytes_for(stage[k], max_cells);
        const uint64_t live_tail = session_kv_grow_bytes(stage[k], max_cells) + session_kv_grow_bytes(slot[k], max_cells);
        check(plan_card.kv == live_startup && plan_card.kv_full == live_full && plan_tail == live_tail,
              "two-card: size_sessions startup/full/tail bytes match live mapped and grow bytes per card");
    }

    auto admit_both = [&](int64_t cells, const char* label) {
        std::vector<SlotBacking> before;
        for (int k = 0; k < 2; ++k) {
            const OnDevice on(devs[k]);
            before.push_back(backing(slot[k], devs[k]));
            check(session_kv_map(slot[k], cells, err), label);
        }
        check(remap_fresh_sides(before, slot_state_remap, err), label);
        return before;
    };

    // 1) Grow past resident window on both physical cards and verify planned vs mapped bytes + map reset.
    const std::vector<SlotBacking> b1 = admit_both(grown_cells, "two-card: first grow past resident window");
    check(b1[0].fresh() && b1[1].fresh(), "two-card: both sides flagged fresh on first wake");
    for (int k = 0; k < 2; ++k) {
        const OnDevice on(devs[k]);
        check(session_kv_cells(slot[k]) >= grown_cells, "two-card: slot cells past resident window");
        check(session_kv_mapped_bytes(slot[k]) ==
                  session_kv_floor_bytes(g, max_cells, lo[k], hi[k], false, gran[k], grown_cells),
              "two-card: grown mapped bytes equal planned bytes per card");
        for (int64_t j = 0; j < slot[k].qsa_alloc; ++j)
            check_map_reset(slot[k].qsa_states[slot[k].qsa_ord0 + j], "two-card: map reset after first wake");
    }

    // 2) Active grow to max_cells and shrink back to shrink_cells preserve KvStreamMap on both cards.
    const int32_t sentinel[2] = {19, 23};
    for (int k = 0; k < 2; ++k) {
        const OnDevice on(devs[k]);
        cuda_check(cudaMemcpy(slot[k].qsa_states[slot[k].qsa_primary()].map.page_table, &sentinel[k], sizeof(int32_t),
                              cudaMemcpyHostToDevice),
                   "two-card: write sentinel");
    }
    const std::vector<SlotBacking> b2 = admit_both(max_cells, "two-card: active grow to max_cells");
    check(!b2[0].fresh() && !b2[1].fresh(), "two-card: active grow is not fresh on either card");
    for (int k = 0; k < 2; ++k) {
        const OnDevice on(devs[k]);
        check(session_kv_mapped_bytes(slot[k]) ==
                  session_kv_floor_bytes(g, max_cells, lo[k], hi[k], false, gran[k], max_cells),
              "two-card: max_cells mapped bytes equal planned bytes per card");
        int32_t got = 0;
        cuda_check(cudaMemcpy(&got, slot[k].qsa_states[slot[k].qsa_primary()].map.page_table, sizeof(int32_t),
                              cudaMemcpyDeviceToHost),
                   "two-card: read sentinel after grow");
        check(got == sentinel[k], "two-card: active grow preserves KvStreamMap");
        check(session_kv_unmap(slot[k], shrink_cells, err), "two-card: shrink slot to shrink_cells");
        check(session_kv_mapped_bytes(slot[k]) ==
                  session_kv_floor_bytes(g, max_cells, lo[k], hi[k], false, gran[k], shrink_cells),
              "two-card: shrunk mapped bytes equal planned bytes per card");
        got = 0;
        cuda_check(cudaMemcpy(&got, slot[k].qsa_states[slot[k].qsa_primary()].map.page_table, sizeof(int32_t),
                              cudaMemcpyDeviceToHost),
                   "two-card: read sentinel after shrink");
        check(got == sentinel[k], "two-card: partial shrink preserves KvStreamMap");
    }

    // 2b) Asymmetric side agreement (mirrors Engine::slot_kv_back): side 0 maps max_cells while side 1 trims to
    // grown_cells, then side 0 releases down to `agreed = min(cells)` so both sides match and preserve KvStreamMap.
    {
        {
            const OnDevice on0(devs[0]);
            check(session_kv_map(slot[0], max_cells, err), "two-card agree: side 0 grows to max_cells");
        }
        {
            const OnDevice on1(devs[1]);
            check(session_kv_map(slot[1], grown_cells, err), "two-card agree: side 1 trims to grown_cells");
        }
        int64_t agreed = -1;
        for (int k = 0; k < 2; ++k) {
            const OnDevice on(devs[k]);
            const int64_t c = session_kv_cells(slot[k]);
            if (agreed < 0 || c < agreed) agreed = c;
        }
        check(agreed >= grown_cells, "two-card agree: agreed cells cover requested min_cells");
        for (int k = 0; k < 2; ++k) {
            const OnDevice on(devs[k]);
            if (session_kv_cells(slot[k]) > agreed)
                check(session_kv_unmap(slot[k], agreed, err), "two-card agree: larger side releases extra cells");
            check(session_kv_cells(slot[k]) == agreed, "two-card agree: both sides hold agreed cell count");
            check(session_kv_mapped_bytes(slot[k]) ==
                      session_kv_floor_bytes(g, max_cells, lo[k], hi[k], false, gran[k], agreed),
                  "two-card agree: agreed mapped bytes match planned bytes per card");
            int32_t got = 0;
            cuda_check(cudaMemcpy(&got, slot[k].qsa_states[slot[k].qsa_primary()].map.page_table, sizeof(int32_t),
                                  cudaMemcpyDeviceToHost),
                       "two-card agree: read sentinel");
            check(got == sentinel[k], "two-card agree: agreement shrink preserves KvStreamMap");
        }
    }

    // 3) Unmap to 0 on both cards.
    for (int k = 0; k < 2; ++k) {
        const OnDevice on(devs[k]);
        check(session_kv_unmap(slot[k], 0, err), "two-card: unmap slot to 0");
        check(session_kv_mapped_bytes(slot[k]) == 0 && session_kv_cells(slot[k]) == 0 &&
                  backing(slot[k], devs[k]).fresh(),
              "two-card: unmapped slot returns 0 VRAM and becomes fresh");
    }

    // 4) Failed second-side admission: side 0 succeeds, side 1 fails partially (only lazy fixed state mapped).
    // Rollback must drop both sides cleanly so the next admission wakes fresh and remaps both cards.
    {
        std::vector<SlotBacking> before(2);
        {
            const OnDevice on0(devs[0]);
            before[0] = backing(slot[0], devs[0]);
            check(session_kv_map(slot[0], grown_cells, err), "two-card rollback: side 0 maps");
        }
        {
            const OnDevice on1(devs[1]);
            before[1] = backing(slot[1], devs[1]);
            check(lazy[1]->map(grown_cells, err), "two-card rollback: side 1 partial state map");
            check(session_kv_cells(slot[1]) == 0 && session_kv_mapped_bytes(slot[1]) > 0,
                  "two-card rollback: side 1 partial map reports 0 usable cells");
        }
        for (int k = 1; k >= 0; --k) {
            const OnDevice on(devs[k]);
            check(session_kv_unmap_bytes(slot[k], before[(size_t) k].cells) == session_kv_mapped_bytes(slot[k]),
                  "two-card rollback: all mapped pages are releasable");
            check(session_kv_unmap(slot[k], before[(size_t) k].cells, err), "two-card rollback: unmap side");
            check(session_kv_mapped_bytes(slot[k]) == 0 && session_kv_cells(slot[k]) == 0 &&
                      backing(slot[k], devs[k]).fresh(),
                  "two-card rollback: side returned to 0 VRAM and fresh");
        }
    }

    // 5) Failed second-side remap after both sides mapped: rollback both sides, then reuse cleanly.
    {
        std::vector<SlotBacking> before(2);
        for (int k = 0; k < 2; ++k) {
            const OnDevice on(devs[k]);
            before[k] = backing(slot[k], devs[k]);
            check(session_kv_map(slot[k], grown_cells, err), "two-card remap-fail: map side");
        }
        int calls = 0;
        std::string rerr;
        const bool ok = remap_fresh_sides(before,
            [&](SessionState& s, std::string& e) {
                ++calls;
                if (calls == 2) {
                    e = "simulated second-side remap failure";
                    return false;
                }
                return slot_state_remap(s, e);
            },
            rerr);
        check(!ok && calls == 2 && rerr == "simulated second-side remap failure",
              "two-card remap-fail: second-side remap error propagated");
        for (int k = 1; k >= 0; --k) {
            const OnDevice on(devs[k]);
            check(session_kv_unmap(slot[k], before[(size_t) k].cells, err), "two-card remap-fail: rollback side");
            check(session_kv_mapped_bytes(slot[k]) == 0 && backing(slot[k], devs[k]).fresh(),
                  "two-card remap-fail: side returned to 0 VRAM");
        }
    }

    // 6) Reuse after failed second-side admissions: both cards admit past window, reset maps, zero cleanly,
    // and pass a byte-exact snapshot save/restore round-trip past the resident window on every QSA layer.
    const std::vector<SlotBacking> b3 = admit_both(grown_cells, "two-card: reuse after rollback");
    check(b3[0].fresh() && b3[1].fresh(), "two-card: reuse wakes fresh on both cards");
    const int64_t snap_upto = resident + 4096;
    for (int k = 0; k < 2; ++k) {
        const OnDevice on(devs[k]);
        check(session_kv_mapped_bytes(slot[k]) ==
                  session_kv_floor_bytes(g, max_cells, lo[k], hi[k], false, gran[k], grown_cells),
              "two-card: reused mapped bytes equal planned bytes per card");
        for (int64_t j = 0; j < slot[k].qsa_alloc; ++j)
            check_map_reset(slot[k].qsa_states[slot[k].qsa_ord0 + j], "two-card: map reset on reuse");
        slot_state_zero(slot[k], g, nullptr);
        cuda_check(cudaDeviceSynchronize(), "two-card: slot_state_zero on reuse");
        for (int64_t j = 0; j < slot[k].qsa_alloc; ++j) {
            const QsaState& q = slot[k].qsa_states[slot[k].qsa_ord0 + j];
            ConversationKv sa, sb_kv;
            check(conversation_kv_save(sa, q, g, snap_upto, true, err), "two-card reuse: snapshot save");
            uint8_t salt = (uint8_t) (0x33 + k * 29 + j * 11);
            for (ConversationBuffer* b : {&sa.k, &sa.v, &sa.pooled}) {
                b->visit(0, b->size(), [&](uint8_t* p, size_t n, size_t off) {
                    for (size_t i = 0; i < n; ++i) p[i] = (uint8_t) ((salt + off + i * 17) & 0xff);
                    return true;
                });
                salt += 19;
            }
            check(conversation_kv_restore(sa, q, g, snap_upto, true, err), "two-card reuse: snapshot restore");
            cuda_check(cudaDeviceSynchronize(), "two-card reuse: snapshot restore sync");
            check_map_reset(q, "two-card reuse: map reset after snapshot restore");
            check(conversation_kv_save(sb_kv, q, g, snap_upto, true, err), "two-card reuse: snapshot readback");
            check(snap_equal(sa, sb_kv), "two-card reuse: snapshot byte-exact round-trip past resident window");
        }
    }

    for (int k = 1; k >= 0; --k) {
        const OnDevice on(devs[k]);
        session_release(slot[k]);
        delete[] slot[k].qsa_states;
        delete lazy[k];
        session_release(stage[k]);
        delete[] stage[k].qsa_states;
        cuda_check(cudaFree(sbuf[k]), "two-card: cudaFree stage");
    }
    qsa_set_kv_elastic(0);
    qsa_set_kv_resident(0);
    qsa_set_kv_int8(false);
    std::printf("  two-stage split (CUDA%d + CUDA%d%s) ok\n", dev0, dev1, dev0 != dev1 ? ", physical" : ", single-card");
}

void test_kv_disk_elastic(const char* name, bool int8) {
    const ModelGeometry g = tiny_qsa_geometry();
    const int64_t K = g.n_expert_used;
    const uint64_t gran = KvArena::map_granularity();
    const int64_t resident = 20480;
    const int64_t floor_cells = 4096;
    const int64_t min_multi_gran = (int64_t) ((4 * gran) / 128);
    const int64_t max_cells = std::max<int64_t>(65536, ((min_multi_gran + 4095) / 4096) * 4096);
    const int64_t grown_cells = std::max<int64_t>(40000, max_cells * 3 / 4);

    const auto dir = std::filesystem::temp_directory_path() / ("basalt_elastic_kv_disk_" + std::string(name));
    std::error_code ec;
    std::filesystem::remove_all(dir, ec);
    std::filesystem::create_directories(dir, ec);

    std::vector<float> ref_cos((size_t) max_cells * (size_t) (g.n_rot / 2));
    std::vector<float> ref_sin((size_t) max_cells * (size_t) (g.n_rot / 2));
    basalt::kernels::build_rope_table((int) g.n_rot, basalt::kernels::rope_scaling(), (int) max_cells,
                                      ref_cos.data(), ref_sin.data());

    qsa_set_kv_int8(int8);
    qsa_set_kv_fp4(false);
    qsa_set_kv_hybrid(false);
    qsa_set_kv_k8v5(false);
    qsa_set_kv_resident(resident);
    qsa_set_kv_disk_dir(dir.string());
    qsa_set_kv_elastic(floor_cells);

    SessionState ss;
    void* sbuf = nullptr;
    const uint64_t sbytes = session_bytes(g, max_cells, K, 0, g.n_layers);
    check(sbytes < session_bytes(g, max_cells, K, 0, g.n_layers, false), "kv_disk elastic: fixed bytes omit idx_pooled+RoPE");
    cuda_check(cudaMalloc(&sbuf, sbytes), "kv_disk elastic: cudaMalloc");
    check(session_init(g, max_cells, K, sbuf, ss) > 0, "kv_disk elastic: session_init");

    const QsaState& q0 = ss.qsa_states[ss.qsa_primary()];
    check(ss.kv_disk != nullptr && q0.kv_mode == 1 && q0.kv_disk == ss.kv_disk, "kv_disk elastic: disk backing active");
    check(q0.kv_arena != nullptr && q0.kv_group == nullptr && q0.idx_pooled_arena == q0.kv_arena,
          "kv_disk elastic: per-layer VMM arena owns idx_pooled+RoPE");
    check(session_kv_cells(ss) >= floor_cells && session_kv_cells(ss) < max_cells, "kv_disk elastic: starts near floor");
    check_rope_prefix(q0, g.n_rot, floor_cells, ref_cos, ref_sin, "kv_disk elastic: RoPE matches at floor");

    // Exact parity between planner size_sessions / kv_disk_bytes and live allocations.
    basalt::models::qwen4exp::Options opt;
    opt.serve = true;
    opt.batch = 1;
    opt.kv = int8 ? "int8" : "fp16";
    opt.kv_resident = resident;
    opt.kv_disk = dir.string();
    basalt::model::CardMemory plan_card{};
    const uint64_t plan_tail = basalt::models::qwen4exp::generate::size_sessions(
        plan_card, opt, g, nullptr, 8, max_cells, floor_cells, 0);
    const uint64_t live_startup = sbytes + session_kv_mapped_bytes(ss);
    const uint64_t live_full = sbytes + session_kv_bytes_for(ss, max_cells);
    check(plan_card.kv == live_startup && plan_card.kv_full == live_full &&
              plan_tail == session_kv_grow_bytes(ss, max_cells),
          "kv_disk elastic: size_sessions startup/full/tail match live allocations");
    const basalt::kernels::QsaShapes sh = qsa_shapes(g);
    const basalt::kernels::KvDiskBytes dplan = basalt::kernels::kv_disk_bytes(
        sh, (int) ss.qsa_alloc, ss.kv_disk->max_blocks(), ss.kv_disk->staging_blocks(),
        int8 ? basalt::kernels::kKvInt8 : basalt::kernels::kKvF16);
    const basalt::kernels::KvDiskBytes dact = ss.kv_disk->actual_bytes();
    check(dplan.pinned == dact.pinned && dplan.pageable == dact.pageable && dplan.vram == dact.vram,
          "kv_disk elastic: kv_disk_bytes matches actual_bytes");

    // Grow, flush a committed disk range, zero (which rewinds disk + resets map), shrink to floor & 0, and regrow.
    std::string err;
    check(session_kv_map(ss, grown_cells, err), "kv_disk elastic: grow past resident window");
    check_rope_prefix(q0, g.n_rot, grown_cells, ref_cos, ref_sin, "kv_disk elastic: RoPE matches after grow");
    check(ss.kv_disk->flush_all_layers(32, err) && ss.kv_disk->flushed_blocks(0) == 32,
          "kv_disk elastic: flush_all_layers succeeds after grow");
    session_zero(ss, g, nullptr, nullptr);
    cuda_check(cudaDeviceSynchronize(), "kv_disk elastic: session_zero after grow");
    check(ss.kv_disk->flushed_blocks(0) == 0 && !ss.kv_disk->has_error(),
          "kv_disk elastic: session_zero resets disk flushed blocks cleanly");
    check_map_reset(q0, "kv_disk elastic: map reset after session_zero");

    const uint64_t mapped_grown = session_kv_mapped_bytes(ss);
    check(session_kv_unmap(ss, floor_cells, err) && session_kv_mapped_bytes(ss) < mapped_grown,
          "kv_disk elastic: shrink back to floor frees VRAM");
    check(session_kv_unmap(ss, 0, err) && session_kv_cells(ss) == 0, "kv_disk elastic: unmap to 0");
    session_zero(ss, g, nullptr, nullptr);
    cuda_check(cudaDeviceSynchronize(), "kv_disk elastic: session_zero at 0 cells");
    check(session_kv_map(ss, grown_cells, err), "kv_disk elastic: regrow from 0");
    check_rope_prefix(q0, g.n_rot, grown_cells, ref_cos, ref_sin, "kv_disk elastic: RoPE repopulated after 0->grow");
    check(ss.kv_disk->flush_all_layers(16, err) && ss.kv_disk->flushed_blocks(0) == 16 && !ss.kv_disk->has_error(),
          "kv_disk elastic: disk backing stays healthy after shrink/0/regrow cycle");
    check(slot_state_remap(ss, err) && ss.kv_disk->flushed_blocks(0) == 0 && !ss.kv_disk->has_error(),
          "kv_disk elastic: slot_state_remap resets map and rewinds disk flushed blocks");
    check_map_reset(q0, "kv_disk elastic: map reset after slot_state_remap");

    session_release(ss);
    delete[] ss.qsa_states;
    cuda_check(cudaFree(sbuf), "kv_disk elastic: cudaFree");
    qsa_set_kv_disk_dir("");
    qsa_set_kv_elastic(0);
    qsa_set_kv_resident(0);
    qsa_set_kv_int8(false);
    std::filesystem::remove_all(dir, ec);
    std::printf("  kv_disk_%-4s ok\n", name);
}

}  // namespace

int main() {
    if (!vmm::supported() || vmm::granularity() == 0) {
        std::printf("elastic_kv_resident_test: SKIP (CUDA VMM not supported)\n");
        return 77;
    }
    int dev = 0;
    cuda_check(cudaGetDevice(&dev), "cudaGetDevice");
    std::printf("elastic_kv_resident_test:\n");
    test_format("int8", true, false, false, dev);
    test_format("nvfp4", false, true, false, dev);
    test_format("k8v5", false, false, true, dev);
    test_format("fp16", false, false, false, dev);
    test_kv_disk_elastic("int8", true);
    test_kv_disk_elastic("fp16", false);
    test_two_stage_split(dev, dev);
    int ndev = 0;
    if (cudaGetDeviceCount(&ndev) == cudaSuccess && ndev >= 2) {
        auto device_usable = [](int d) -> bool {
            cudaDeviceProp prop{};
            if (cudaGetDeviceProperties(&prop, d) != cudaSuccess) {
                (void) cudaGetLastError();
                return false;
            }
#ifdef BASALT_CUDA_CC
            if (prop.major * 10 + prop.minor != BASALT_CUDA_CC) return false;
#endif
            const OnDevice on(d);
            return vmm::supported() && vmm::granularity() > 0;
        };
        int dev1 = -1;
        for (int d = 0; d < ndev; ++d) {
            if (d == dev) continue;
            if (device_usable(d)) {
                dev1 = d;
                break;
            }
        }
        if (dev1 >= 0) test_two_stage_split(dev, dev1);
        else std::printf("  two-stage split (physical): skip (no second compatible VMM GPU)\n");
    }
    std::printf("elastic_kv_resident_test: %s\n", g_fail == 0 ? "PASS" : "FAIL");
    return g_fail == 0 ? 0 : 1;
}
