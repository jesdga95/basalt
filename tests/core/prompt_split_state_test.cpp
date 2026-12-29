// tests/core/prompt_split_state_test.cpp - the prompt-time layer split's state moves, at the model's geometry and for
// every KV format: a layer range's state from a whole session into a prompt session carved for that range
// (session_copy_state through StagedCopy), the range's new cells back, and the range into a whole-model checkpoint
// (conversation_checkpoint_save_layers). Every byte is checked against the source, the rest against what was there.
// With KV streaming the whole session's cells are its host copy.  Also a slot of a streamed session that has no memory yet.
#include "basalt/models/qwen4exp/decode/conversation_snapshot.hpp"
#include "basalt/models/qwen4exp/decode/layer.hpp"
#include "basalt/models/qwen4exp/decode/session.hpp"
#include "basalt/core/staged_copy.hpp"
#include "basalt/core/vmm.hpp"
#include "basalt/models/qwen4exp/decode/kv_arena.hpp"
#include "basalt/models/qwen4exp/kernels/kv_k8v5.hpp"
#include "basalt/models/qwen4exp/kernels/kv_q4.hpp"
#include "basalt/models/qwen4exp/kernels/kv_q8.hpp"
#include "basalt/models/qwen4exp/kernels/qsa.hpp"

#include <cuda_runtime.h>

#include <algorithm>
#include <cstdint>
#include <cstdio>
#include <random>
#include <string>
#include <vector>

using namespace basalt::core;

namespace {
int g_fail = 0;
#define CHECK(c)                                                                          \
    do {                                                                                  \
        if (!(c)) { std::printf("FAIL %s:%d: %s\n", __FILE__, __LINE__, #c); ++g_fail; } \
    } while (0)

std::mt19937_64 g_rng(7);

void fill(void* d, size_t bytes) {
    std::vector<uint8_t> h(bytes);
    for (uint8_t& b : h) b = (uint8_t) g_rng();
    cudaMemcpy(d, h.data(), bytes, cudaMemcpyDefault);
}
std::vector<uint8_t> get(const void* d, size_t bytes) {
    std::vector<uint8_t> h(bytes);
    cudaMemcpy(h.data(), d, bytes, cudaMemcpyDefault);
    return h;
}

// one QSA array: its bytes (a streamed state's cells: its host copy), bytes per KV page (0: not paged), and page stride
struct Arr { const void* p; uint64_t page, bytes, stride; };

void fill_arr(const Arr& a) {
    if (a.page == 0 || a.stride == a.page) { fill(const_cast<void*>(a.p), a.bytes); return; }
    std::vector<uint8_t> h(a.bytes);
    for (uint8_t& b : h) b = (uint8_t) g_rng();
    cudaMemcpy2D(const_cast<void*>(a.p), a.stride, h.data(), a.page, a.page, a.bytes / a.page, cudaMemcpyDefault);
}
std::vector<uint8_t> get_arr(const Arr& a, uint64_t bytes) {
    if (a.page == 0 || a.stride == a.page) return get(a.p, bytes);
    std::vector<uint8_t> h(bytes);
    cudaMemcpy2D(h.data(), a.page, a.p, a.stride, a.page, bytes / a.page, cudaMemcpyDefault);
    return h;
}

std::vector<Arr> arrays(const QsaState& st, const ModelGeometry& g) {
    basalt::kernels::QsaShapes s = basalt::kernels::qsa_real_shapes();
    s.n_head_kv = g.n_head_kv;
    s.head_dim = g.head_dim;
    const uint64_t pr = (uint64_t) s.n_head_kv * s.page_size, n = (uint64_t) st.n_pages;
    const uint64_t code = pr * s.head_dim, scale = pr * (s.head_dim / basalt::kernels::KV_Q8_GROUP) * 2;
    const uint64_t q4 = pr * basalt::kernels::kv_q4_bytes_per_head((int) s.head_dim);
    const uint64_t k80 = pr * basalt::kernels::kv_k8v5_key_bytes_per_head((int) s.head_dim);
    const uint64_t q51 = pr * basalt::kernels::kv_k8v5_value_bytes_per_head((int) s.head_dim);
    const bool h = st.kv_mode == 1;
    const uint64_t mul = (!h && st.page_mul > 1 && st.kv_group != nullptr) ? (uint64_t) st.page_mul : 1;
    std::vector<Arr> v;
    if (st.kv_hybrid)
        v = {{h ? st.host.k_q : st.k_q, code, 0, 0}, {h ? st.host.k_scale : st.k_scale, scale, 0, 0},
             {h ? st.host.v_q4 : st.v_q4, q4, 0, 0}};
    else if (st.kv_k8v5) v = {{h ? st.host.k_q80 : st.k_q80, k80, 0, 0}, {h ? st.host.v_q51 : st.v_q51, q51, 0, 0}};
    else if (st.kv_q4) v = {{h ? st.host.k_q4 : st.k_q4, q4, 0, 0}, {h ? st.host.v_q4 : st.v_q4, q4, 0, 0}};
    else if (st.kv_int8)
        v = {{h ? st.host.k_q : st.k_q, code, 0, 0}, {h ? st.host.v_q : st.v_q, code, 0, 0},
             {h ? st.host.k_scale : st.k_scale, scale, 0, 0}, {h ? st.host.v_scale : st.v_scale, scale, 0, 0}};
    else v = {{h ? st.host.k_pool : st.k_pool, code * 2, 0, 0}, {h ? st.host.v_pool : st.v_pool, code * 2, 0, 0}};
    for (Arr& a : v) { a.bytes = a.page * n; a.stride = a.page * mul; }
    const uint64_t row = (uint64_t) g.idx_key_dim * 4;
    v.push_back({st.idx_pooled, row, row * (uint64_t) st.idx_pooled_rows, (uint64_t) st.idx_pooled_stride * 4});   // "page": one pooled row
    v.push_back({st.idx_tail, 0, (uint64_t) (s.idx_block - 1) * row, 0});
    v.push_back({st.idx_dead, 0, row, 0});
    v.push_back({st.idx_block_pos, 0, 4, 0});
    return v;
}

void fill_state(const SessionState& s, const ModelGeometry& g, uint64_t gdn_row) {
    fill(s.gdn_state, (size_t) (s.gdn_alloc * (int64_t) gdn_row));
    for (int64_t j = 0; j < s.qsa_alloc; ++j)
        for (const Arr& a : arrays(s.qsa_states[s.qsa_ord0 + j], g)) fill_arr(a);
}

// [lo, hi) of the bytes of `got` equal `want`'s, the rest `before`'s
bool range_is(const std::vector<uint8_t>& got, const std::vector<uint8_t>& want, const std::vector<uint8_t>& before,
              uint64_t lo, uint64_t hi) {
    for (uint64_t i = 0; i < got.size(); ++i)
        if (got[i] != (i >= lo && i < hi ? want[i] : before[i])) return false;
    return true;
}

void run_format(const char* name, bool int8, bool q4, bool hybrid, int dst_dev, bool streamed = false,
                bool elastic = false, bool k8v5 = false, bool use_2d = true) {
    qsa_set_kv_int8(int8);
    qsa_set_kv_fp4(q4);
    qsa_set_kv_hybrid(hybrid);
    qsa_set_kv_k8v5(k8v5);
    const ModelGeometry g;
    // cell bounds mid-page and mid-block; a streamed session needs more cells than it keeps in VRAM
    const int64_t K = 10, cells = streamed ? qsa_kv_resident_min() + 3000 : 2600, lb = 37, a0 = 1001, c1 = 2302;
    const int64_t I = g.qsa_interval, g0 = lb - lb / I, q0 = lb / I;
    std::string err;
    ConversationStateSizes z;
    CHECK(conversation_state_sizes(g, z, err));
    const uint64_t gdn_row = z.gdn / (uint64_t) g.n_gdn_layers();
    // the whole session on device 0, the prompt session of layers [lb, n_layers) on `dst_dev`
    SessionState ss, ps;
    void* sb = nullptr;
    void* pb = nullptr;
    cudaSetDevice(0);
    qsa_set_kv_resident(streamed ? qsa_kv_resident_min() : 0);
    qsa_set_kv_elastic(elastic ? 4096 : 0);
    const uint64_t sbytes = session_bytes(g, cells, K);
    CHECK(cudaMalloc(&sb, sbytes) == cudaSuccess && session_init(g, cells, K, sb, ss) > 0);
    qsa_set_kv_resident(0);
    qsa_set_kv_elastic(0);
    CHECK(ss.qsa_states[ss.qsa_primary()].kv_mode == (streamed ? 1 : 0));
    if (elastic) {
        CHECK(ss.qsa_states[ss.qsa_primary()].kv_group != nullptr && ss.qsa_states[ss.qsa_primary()].page_mul > 1);
    }
    cudaSetDevice(dst_dev);
    const uint64_t pbytes = prompt_session_bytes(g, cells, lb, g.n_layers);
    CHECK(cudaMalloc(&pb, pbytes) == cudaSuccess);
    prompt_session_carve(g, cells, K, pb, ps, lb, g.n_layers);
    CHECK(ps.gdn_ord0 == g0 && ps.gdn_alloc == g.n_gdn_layers() - g0 && ps.qsa_ord0 == q0 &&
          ps.qsa_alloc == g.n_qsa_layers() - q0);
    cudaStream_t st = nullptr;
    cudaStreamCreate(&st);
    prompt_session_clear(ps, g, st);
    cudaStreamSynchronize(st);
    cudaSetDevice(0);
    fill_state(ss, g, gdn_row);
    StagedCopy in, back;
    CHECK(in.init(0, dst_dev, 1u << 20, err) && back.init(dst_dev, 0, 3u << 18, err));   // pieces off every array size
    const DeviceCopy copy_in = [&](void* d, const void* s, uint64_t n) { return in.copy(d, s, n, err); };
    const DeviceCopy copy_back = [&](void* d, const void* s, uint64_t n) { return back.copy(d, s, n, err); };
    const DeviceCopy2D copy_in_2d = use_2d
        ? DeviceCopy2D([&](void* d, size_t dp, const void* s, size_t sp, size_t w, size_t r) {
              return in.copy_2d(d, dp, s, sp, w, r, err);
          })
        : DeviceCopy2D{};
    const DeviceCopy2D copy_back_2d = use_2d
        ? DeviceCopy2D([&](void* d, size_t dp, const void* s, size_t sp, size_t w, size_t r) {
              return back.copy_2d(d, dp, s, sp, w, r, err);
          })
        : DeviceCopy2D{};
    // ---- in: the range's state and its cells [0, a0)
    CHECK(session_copy_state(ps, ss, g, lb, g.n_layers, 0, a0, copy_in, err, copy_in_2d) && in.wait(err));
    CHECK(get(ps.gdn_state, ps.gdn_alloc * gdn_row) ==
          get((const uint8_t*) ss.gdn_state + g0 * gdn_row, ps.gdn_alloc * gdn_row));
    basalt::kernels::QsaShapes s = basalt::kernels::qsa_real_shapes();
    for (int64_t q = q0; q < g.n_qsa_layers(); ++q) {
        const std::vector<Arr> from = arrays(ss.qsa_states[q], g), to = arrays(ps.qsa_states[q], g);
        CHECK(from.size() == to.size());
        for (size_t i = 0; i < from.size() && i < to.size(); ++i) {
            // the pages (or pooled rows) the cells reach, every byte of the unpaged arrays
            uint64_t n = to[i].bytes;
            if (to[i].page > 0)
                n = i + 4 == to.size() ? std::min<uint64_t>(to[i].bytes, (uint64_t) (a0 / s.idx_block + 2) * to[i].page)
                                       : (uint64_t) ((a0 + s.page_size - 1) / s.page_size) * to[i].page;
            CHECK(get_arr(to[i], n) == get_arr(from[i], n));
        }
    }
    // ---- the stage reads its cells [a0, c1); then they go back, and nothing else of the whole session moves
    std::vector<std::vector<uint8_t>> before;
    cudaSetDevice(dst_dev);
    fill_state(ps, g, gdn_row);
    cudaSetDevice(0);
    for (int64_t q = 0; q < g.n_qsa_layers(); ++q)
        for (const Arr& a : arrays(ss.qsa_states[q], g)) before.push_back(get_arr(a, a.bytes));
    const std::vector<uint8_t> gdn_before = get(ss.gdn_state, ss.gdn_alloc * gdn_row), ple_before = get(ss.ple_hist, z.ple);
    CHECK(session_copy_state(ss, ps, g, lb, g.n_layers, a0, c1, copy_back, err, copy_back_2d) && back.wait(err));
    CHECK(get(ss.ple_hist, z.ple) == ple_before);   // the range does not reach layer 1: the PLE window stays
    std::vector<uint8_t> gdn_want = gdn_before;
    {
        const std::vector<uint8_t> p = get(ps.gdn_state, ps.gdn_alloc * gdn_row);
        std::copy(p.begin(), p.end(), gdn_want.begin() + (std::ptrdiff_t) (g0 * gdn_row));
    }
    CHECK(get(ss.gdn_state, ss.gdn_alloc * gdn_row) == gdn_want);
    size_t k = 0;
    for (int64_t q = 0; q < g.n_qsa_layers(); ++q) {
        const std::vector<Arr> to = arrays(ss.qsa_states[q], g);
        for (size_t i = 0; i < to.size(); ++i, ++k) {
            const std::vector<uint8_t> got = get_arr(to[i], to[i].bytes);
            if (q < q0) {
                CHECK(got == before[k]);
                continue;
            }
            const std::vector<uint8_t> want = get_arr(arrays(ps.qsa_states[q], g)[i], to[i].bytes);
            uint64_t lo = 0, hi = to[i].bytes;
            if (to[i].page > 0 && i + 4 == to.size()) {   // the pooled rows the cells reach and the spare one after
                lo = (uint64_t) (a0 / s.idx_block) * to[i].page;
                hi = std::min<uint64_t>(to[i].bytes, (uint64_t) (c1 / s.idx_block + 2) * to[i].page);
            } else if (to[i].page > 0) {
                lo = (uint64_t) (a0 / s.page_size) * to[i].page;
                hi = (uint64_t) ((c1 + s.page_size - 1) / s.page_size) * to[i].page;
            }
            CHECK(range_is(got, want, before[k], lo, hi));
        }
    }
    // ---- a whole-model checkpoint with the range's running state from the prompt session
    ConversationCheckpoint c;
    c.ids.assign((size_t) c1, 1);
    CHECK(conversation_checkpoint_save(c, ss, g, err));
    fill_state(ss, g, gdn_row);   // the whole session moves on; the checkpoint keeps the range's state from `ps`
    ConversationCheckpoint w = c;
    CHECK(conversation_checkpoint_save_layers(w, ps, g, lb, g.n_layers, err));
    std::vector<uint8_t> want(c.state_a.begin(), c.state_a.end());
    {
        const std::vector<uint8_t> p = get(ps.gdn_state, ps.gdn_alloc * gdn_row);
        std::copy(p.begin(), p.end(), want.begin() + (std::ptrdiff_t) (g0 * gdn_row));
    }
    CHECK(std::vector<uint8_t>(w.state_a.begin(), w.state_a.end()) == want);
    CHECK(std::vector<uint8_t>(w.state_b.begin(), w.state_b.end()) == std::vector<uint8_t>(c.state_b.begin(), c.state_b.end()));
    for (int64_t q = 0; q < g.n_qsa_layers(); ++q) {
        auto slice = [q](const CheckpointBytes& b, uint64_t each) {
            return std::vector<uint8_t>(b.begin() + (std::ptrdiff_t) (q * each), b.begin() + (std::ptrdiff_t) ((q + 1) * each));
        };
        if (q < q0) {
            CHECK(slice(w.state_c, z.tail) == slice(c.state_c, z.tail) && slice(w.state_d, z.dead) == slice(c.state_d, z.dead) &&
                  slice(w.state_e, z.block_pos) == slice(c.state_e, z.block_pos));
        } else {   // (arrays() ends with the tail, the spare key and the block position)
            const std::vector<Arr> a = arrays(ps.qsa_states[q], g);
            const size_t n = a.size();
            CHECK(slice(w.state_c, z.tail) == get(a[n - 3].p, z.tail) && slice(w.state_d, z.dead) == get(a[n - 2].p, z.dead) &&
                  slice(w.state_e, z.block_pos) == get(a[n - 1].p, z.block_pos));
        }
    }
    // a range the session does not hold is refused
    CHECK(!conversation_checkpoint_save_layers(w, ps, g, lb - 4, g.n_layers, err));
    CHECK(!session_copy_state(ss, ps, g, lb - 4, g.n_layers, a0, c1, copy_back, err));
    std::printf("prompt_split_state_test: %s KV%s%s%s, tier card CUDA%d: %s\n", name,
                streamed ? " streamed" : "", elastic ? " elastic-grouped" : "",
                elastic && !use_2d ? " (1D fallback)" : "", dst_dev, g_fail ? "FAILED" : "ok");
    cudaSetDevice(dst_dev);
    cudaStreamDestroy(st);
    cudaFree(pb);
    delete[] ps.qsa_states;
    cudaSetDevice(0);
    session_release(ss);
    cudaFree(sb);
}

// A streamed slot past the first, as the server starts it: its state's range is reserved and not backed, so its
// initialization writes nothing there, its size leaves the pooled keys out, and its first cells back it.
void run_lazy_streamed_slot() {
    if (!vmm::supported()) { std::printf("prompt_split_state_test: lazy streamed slot: no VMM, skipped\n"); return; }
    qsa_set_kv_int8(true);
    qsa_set_kv_fp4(false);
    qsa_set_kv_hybrid(false);
    qsa_set_kv_k8v5(false);
    const ModelGeometry g;
    const int64_t K = 10, cells = qsa_kv_resident_min() + 3000;
    const int fails = g_fail;
    std::string err;
    qsa_set_kv_resident(qsa_kv_resident_min());
    qsa_set_kv_elastic(1024);
    CHECK(slot_state_bytes(g, cells, 0, -1, true) < slot_state_bytes(g, cells, 0, -1, false));
    SessionState ss, slot;
    void* sb = nullptr;
    CHECK(cudaMalloc(&sb, session_bytes(g, cells, K)) == cudaSuccess && session_init(g, cells, K, sb, ss) > 0);
    {
        KvArena base;
        CHECK(base.open({slot_state_bytes(g, cells)}, 1, cells, err));
        qsa_set_kv_lazy(true);
        CHECK(slot_state_init(g, cells, K, base.array(0), slot, ss) > 0);
        qsa_set_kv_lazy(false);
        slot.kv_extra.push_back(&base);
        CHECK(cudaDeviceSynchronize() == cudaSuccess);
        CHECK(session_kv_cells(slot) == 0 && session_kv_mapped_bytes(slot) == 0);
        CHECK(session_kv_map(slot, 1024, err) && slot_state_remap(slot, err));
        CHECK(session_kv_cells(slot) >= 1024);
        const QsaState& st = slot.qsa_states[slot.qsa_primary()];
        CHECK(st.kv_mode == 1 && st.kv_arena != nullptr && st.kv_group == nullptr);
        const std::vector<uint8_t> table = get(st.page_table, (size_t) st.n_pages * sizeof(*st.page_table));
        CHECK(std::all_of(table.begin(), table.end(), [](uint8_t b) { return b == 0xff; }));   // no page resident
        // grown past the pages kept in VRAM: a new conversation clears those pages and no more
        CHECK(session_kv_map(slot, cells, err) && session_kv_cells(slot) > st.n_slots * basalt::kernels::qsa_real_shapes().page_size);
        const QsaState& next = slot.qsa_states[slot.qsa_primary() + 1];   // the layer whose pools follow this one's
        fill(next.k_q, 64);
        const std::vector<uint8_t> kept = get(next.k_q, 64);
        qsa_state_zero(st, g, nullptr);
        CHECK(get(next.k_q, 64) == kept);
        slot_state_zero(slot, g, nullptr);
        CHECK(cudaDeviceSynchronize() == cudaSuccess);
        session_release(slot);
    }
    qsa_set_kv_resident(0);
    qsa_set_kv_elastic(0);
    session_release(ss);
    cudaFree(sb);
    std::printf("prompt_split_state_test: lazy streamed slot: %s\n", g_fail == fails ? "ok" : "FAILED");
}
}  // namespace

int main() {
    int n = 0;
    if (cudaGetDeviceCount(&n) != cudaSuccess || n < 1) {
        std::printf("prompt_split_state_test: no GPU, skipped\n");
        return 77;
    }
    for (int dev : {0, n > 1 ? 1 : 0}) {
        run_format("fp16", false, false, false, dev);
        run_format("int8", true, false, false, dev);
        run_format("nvfp4", false, true, false, dev);
        run_format("hybrid K8V4", false, false, true, dev);
        run_format("fp16", false, false, false, dev, true);
        run_format("int8", true, false, false, dev, true);
        run_format("nvfp4", false, true, false, dev, true);
        run_format("hybrid K8V4", false, false, true, dev, true);
        run_format("K8V5", false, false, false, dev, true, false, true);
        // Elastic grouped KV (QsaKvGroup, page_mul > 1): both StagedCopy::copy_2d and per-page DeviceCopy fallback.
        run_format("fp16", false, false, false, dev, false, true);
        run_format("int8", true, false, false, dev, false, true);
        run_format("nvfp4", false, true, false, dev, false, true);
        run_format("hybrid K8V4", false, false, true, dev, false, true);
        run_format("K8V5", false, false, false, dev, false, true, true);
        run_format("int8", true, false, false, dev, false, true, false, false);
        if (n < 2) break;
    }
    cudaSetDevice(0);
    run_lazy_streamed_slot();
    if (g_fail) { std::printf("prompt_split_state_test: %d failures\n", g_fail); return 1; }
    std::printf("prompt_split_state_test: ok\n");
    return 0;
}
