// tests/core/prompt_split_state_test.cpp - the prompt-time layer split's state moves, at the model's geometry and for
// every KV format: a layer range's state from a whole session into a prompt session carved for that range
// (session_copy_state through StagedCopy), the range's new cells back, and the range into a whole-model checkpoint
// (conversation_checkpoint_save_layers). Every byte is checked against the source, the rest against what was there.
// With KV streaming the whole session's cells are its host copy.
#include "basalt/models/qwen4exp/decode/conversation_snapshot.hpp"
#include "basalt/models/qwen4exp/decode/layer.hpp"
#include "basalt/models/qwen4exp/decode/session.hpp"
#include "basalt/core/staged_copy.hpp"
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
    if (st.kv_hybrid) v = {{st.k_q, code, 0, 0}, {st.k_scale, scale, 0, 0}, {st.v_q4, q4, 0, 0}};
    else if (st.kv_k8v5) v = {{st.k_q80, k80, 0, 0}, {st.v_q51, q51, 0, 0}};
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

// qsa_state_copy_cells' storage-domain guard, direct: a copy across the domains (rotated against unrotated
// NVFP4, fp8 against FP32 pooled keys) must refuse before queuing anything, with both sides' bytes pinned,
// and a matching pair must still copy bitwise. The snapshot test asserts the restore's format refusals
// (rotated/unrotated INT8, nvfp4 4/6, fp8/fp32, each direction); the copy's own guard is pinned here across
// every clause - each storage format against the others, the parked and streamed-without-host modes, and
// the extent refusals.
void copy_cells_domains() {
    const ModelGeometry g;
    basalt::kernels::QsaShapes s = basalt::kernels::qsa_real_shapes();
    s.n_head_kv = g.n_head_kv;
    s.head_dim = g.head_dim;
    const int64_t pages = 8, cells = pages * s.page_size;
    const size_t per = basalt::kernels::kv_q4_bytes_per_head((int) g.head_dim);
    const size_t kv_bytes = (size_t) pages * s.page_size * g.n_head_kv * per;
    const size_t pooled_rows = (size_t) (cells / s.idx_block + 2);
    const DeviceCopy copy = [&](void* d, const void* sp, uint64_t n) {
        return cudaMemcpy(d, sp, n, cudaMemcpyDefault) == cudaSuccess;
    };
    const DeviceCopy2D copy_2d = DeviceCopy2D([&](void* d, size_t dp, const void* sp, size_t spch, size_t w, size_t r) {
        return cudaMemcpy2D(d, dp, sp, spch, w, r, cudaMemcpyDefault) == cudaSuccess;
    });
    struct Side {
        QsaState st{};
        std::vector<std::pair<void*, size_t>> mem;
        void* take(size_t bytes) {
            void* p = nullptr;
            CHECK(cudaMalloc(&p, bytes ? bytes : 1) == cudaSuccess);
            mem.push_back({p, bytes});
            return p;
        }
        ~Side() {
            for (auto& [p, n] : mem) cudaFree(p);
        }
    };
    auto make = [&](bool rot, bool fp4, bool fp8) {
        Side sd;
        sd.st.kv_q4 = fp4;
        sd.st.kv_fp4 = fp4;
        sd.st.kv_rot = rot;
        sd.st.max_cells = cells;
        sd.st.n_pages = pages;
        sd.st.n_slots = pages;
        sd.st.k_q4 = static_cast<uint8_t*>(sd.take(kv_bytes));
        sd.st.v_q4 = static_cast<uint8_t*>(sd.take(kv_bytes));
        sd.st.idx_pooled_rows = (int64_t) pooled_rows;
        sd.st.idx_pooled_stride = (int64_t) s.idx_dim;   // a plain state's own rows (the group's would be idx_dim * layers)
        sd.st.idx_fp8 = fp8;
        if (fp8) {
            sd.st.idx_pooled_fp8 = static_cast<uint8_t*>(sd.take(pooled_rows * (size_t) g.idx_key_dim));
            sd.st.idx_pooled = nullptr;
        } else {
            sd.st.idx_pooled = static_cast<float*>(sd.take(pooled_rows * (size_t) g.idx_key_dim * 4));
            sd.st.idx_pooled_fp8 = nullptr;
        }
        sd.st.idx_tail = static_cast<float*>(sd.take((size_t)(s.idx_block - 1) * g.idx_key_dim * 4));
        sd.st.idx_dead = static_cast<float*>(sd.take((size_t) g.idx_key_dim * 4));
        sd.st.idx_block_pos = static_cast<int32_t*>(sd.take(4));
        for (auto& [p, n] : sd.mem) fill(p, n);
        cudaDeviceSynchronize();
        return sd;
    };
    auto bytes_of = [](Side& sd) {
        std::vector<std::vector<uint8_t>> v;
        for (auto& [p, n] : sd.mem) v.push_back(get(p, n));
        return v;
    };
    auto refuses = [&](const char* what, Side& dst, Side& src) {
        std::string err;
        const std::vector<std::vector<uint8_t>> d = bytes_of(dst), sp = bytes_of(src);
        CHECK(!qsa_state_copy_cells(dst.st, src.st, g, 3, 29, copy, err, copy_2d));
        cudaDeviceSynchronize();
        CHECK(err.find("one format") != std::string::npos);
        CHECK(bytes_of(dst) == d && bytes_of(src) == sp);
        std::printf("  copy cells %s: refused, both sides' bytes pinned\n", what);
    };
    auto copies = [&](const char* what, Side& dst, Side& src) {
        std::string err;
        // the spare row behind the copied range, before the copy: both sides are filled independently, so
        // the dst's own bytes there are what an over-copy off by one row would overwrite with the src's
        void* const pooled = dst.st.idx_fp8 ? (void*) dst.st.idx_pooled_fp8 : (void*) dst.st.idx_pooled;
        const size_t row = (size_t) g.idx_key_dim * (dst.st.idx_fp8 ? 1u : 4u);
        uint8_t* const spare = static_cast<uint8_t*>(pooled) + (size_t) (29 / s.idx_block + 2) * row;
        const std::vector<uint8_t> spare_before = get(spare, row);
        CHECK(qsa_state_copy_cells(dst.st, src.st, g, 3, 29, copy, err, copy_2d));
        cudaDeviceSynchronize();
        // the copy reaches pooled rows [0, 9) for cells [3, 29) and its spare; row 9 stays the dst's own
        const size_t pooled_n = 9 * row;
        bool same = true;
        for (size_t i = 0; i < dst.mem.size(); ++i) {
            const auto& [p, n] = dst.mem[i];
            const size_t want = p == pooled ? pooled_n : n;
            same = same && get(p, want) == get(src.mem[i].first, want);
        }
        CHECK(same);
        CHECK(get(spare, row) == spare_before);
        std::printf("  copy cells %s: bitwise, the spare row behind the range untouched\n", what);
    };
    {
        Side rot = make(true, true, false), unrot = make(false, true, false);
        refuses("rotated nvfp4 into unrotated", unrot, rot);
        refuses("unrotated nvfp4 into rotated", rot, unrot);
    }
    {
        Side fp8 = make(false, true, true), fp32 = make(false, true, false);
        refuses("fp8 pooled keys into fp32", fp32, fp8);
        refuses("fp32 pooled keys into fp8", fp8, fp32);
    }
    {
        Side a = make(true, true, false), b = make(true, true, false);
        copies("rotated nvfp4 into rotated", b, a);
    }
    {
        Side a = make(false, true, true), b = make(false, true, true);
        copies("fp8 pooled keys into fp8", b, a);
    }
    {
        Side a = make(false, true, false), b = make(false, true, false);
        copies("fp32 pooled keys into fp32", b, a);
    }
    // the guard's remaining clauses: the other storage formats' mismatches (one side carries a flag the
    // other does not), a parked state and a streamed state without its host copy, and the extent refusals.
    // A single device array per side is enough - the mismatch and the extent are refused before any copy
    // reads the arrays.
    auto make_flags = [&](bool int8, bool hybrid, bool k8v5) {
        Side sd;
        sd.st.kv_int8 = int8;
        sd.st.kv_hybrid = hybrid;
        sd.st.kv_k8v5 = k8v5;
        sd.st.max_cells = cells;
        sd.st.n_pages = pages;
        sd.st.n_slots = pages;
        sd.st.k_q4 = static_cast<uint8_t*>(sd.take(kv_bytes));
        sd.st.idx_pooled_rows = (int64_t) pooled_rows;
        sd.st.idx_pooled_stride = (int64_t) s.idx_dim;
        sd.st.idx_pooled = static_cast<float*>(sd.take(pooled_rows * (size_t) g.idx_key_dim * 4));
        sd.st.idx_tail = static_cast<float*>(sd.take((size_t)(s.idx_block - 1) * g.idx_key_dim * 4));
        sd.st.idx_dead = static_cast<float*>(sd.take((size_t) g.idx_key_dim * 4));
        sd.st.idx_block_pos = static_cast<int32_t*>(sd.take(4));
        for (auto& [p, n] : sd.mem) fill(p, n);
        cudaDeviceSynchronize();
        return sd;
    };
    {
        Side i8 = make_flags(true, false, false), f16 = make_flags(false, false, false);
        refuses("int8 into fp16", f16, i8);
        refuses("fp16 into int8", i8, f16);
    }
    {
        Side hy = make_flags(false, true, false), f16 = make_flags(false, false, false);
        refuses("hybrid into fp16", f16, hy);
        refuses("fp16 into hybrid", hy, f16);
    }
    {
        Side k5 = make_flags(false, false, true), f16 = make_flags(false, false, false);
        refuses("k8v5 into fp16", f16, k5);
        refuses("fp16 into k8v5", k5, f16);
    }
    {
        // q4_0: q4 rows without the fp4 flag, and the rotation a real q4_0 state always carries
        // ("q4_0 has no unrotated mode") - with kv_rot equal on both sides, the mismatch below can only
        // fire the kv_q4 clause, not the rotation one
        Side q40 = make(true, false, false);
        q40.st.kv_q4 = true;
        Side f16 = make(false, false, false);
        refuses("q4_0 into fp16", f16, q40);
        refuses("fp16 into q4_0", q40, f16);
        // nvfp4 against q4_0: both are q4 rows with the same rotation, so kv_fp4 is the only differing
        // field - the clause that keeps an fp4 state out of a q4_0 one
        Side fp4 = make(true, true, false);
        refuses("nvfp4 into q4_0", q40, fp4);
        refuses("q4_0 into nvfp4", fp4, q40);
    }
    {
        Side parked = make(false, false, false);
        parked.st.kv_mode = 2;   // a parked state is never a copy's side, in either direction
        Side whole = make(false, false, false);
        refuses("a parked state into a whole one", whole, parked);
        refuses("a whole state into a parked one", parked, whole);
        Side streamed = make(false, false, false);
        streamed.st.kv_mode = 1;   // streamed, but no host copy: the guard wants each side whole or hosted
        refuses("a streamed state without its host copy", whole, streamed);
        refuses("a whole state into one streamed without its host copy", streamed, whole);
    }
    {
        auto refuses_extent = [&](const char* what, Side& dst, Side& src, int64_t c0, int64_t c1) {
            std::string err;
            const std::vector<std::vector<uint8_t>> d = bytes_of(dst), sp = bytes_of(src);
            CHECK(!qsa_state_copy_cells(dst.st, src.st, g, c0, c1, copy, err, copy_2d));
            cudaDeviceSynchronize();
            CHECK(err.find("past a state's cells") != std::string::npos);
            CHECK(bytes_of(dst) == d && bytes_of(src) == sp);
            std::printf("  copy cells %s: refused, both sides' bytes pinned\n", what);
        };
        Side a = make(false, true, false), b = make(false, true, false);
        refuses_extent("past the state's cells", a, b, 3, cells + 1);
        refuses_extent("from before cell 0", a, b, -1, 9);
        refuses_extent("an inverted range", a, b, 9, 3);
        Side short_src = make(false, true, false);   // the range fits the dst's cells but passes the src's own bound
        short_src.st.max_cells = 20;
        refuses_extent("past the source's cells", a, short_src, 3, 25);
        Side short_dst = make(false, true, false);   // and the mirror: the dst's own bound refuses too
        short_dst.st.max_cells = 20;
        refuses_extent("past the destination's cells", short_dst, b, 3, 25);
        {   // the bound is inclusive: cell1 == max_cells copies
            Side ea = make(false, true, false), eb = make(false, true, false);
            ea.st.max_cells = 29;
            eb.st.max_cells = 29;
            copies("cells ending at max_cells", eb, ea);
        }
        std::string err;   // the empty range is a successful no-op
        const std::vector<std::vector<uint8_t>> d = bytes_of(a), sp = bytes_of(b);
        CHECK(qsa_state_copy_cells(a.st, b.st, g, 9, 9, copy, err, copy_2d));
        cudaDeviceSynchronize();
        CHECK(bytes_of(a) == d && bytes_of(b) == sp);
        std::printf("  copy cells an empty range: succeeds, no bytes move\n");
    }
    cudaGetLastError();   // nothing here may leave an error for the callers after this function
}

// The state's rotation domain as qsa_state_init derives it from the format globals and the fp4-rotation
// flag (qsa_set_kv_fp4_rot): the one expression the kernel parity tests never see (they set the kernel
// args straight) and the snapshot fixtures bypass (they hand-build their states).  Every format the
// setters can reach, each with the rotation flag it is meant to carry.
void init_domains() {
    const ModelGeometry g;
    std::string err;
    ConversationStateSizes z;
    CHECK(conversation_state_sizes(g, z, err));
    const int64_t cells = 2600, K = 10;
    const uint64_t sbytes = session_bytes(g, cells, K);
    void* sb = nullptr;
    cudaSetDevice(0);
    CHECK(cudaMalloc(&sb, sbytes) == cudaSuccess);
    struct Combo {
        const char* name;
        bool int8, fp4, hybrid, k8v5, rot_flag, want;
    };
    const Combo combos[] = {
        {"fp16", false, false, false, false, true, false},
        {"int8", true, false, false, false, true, false},
        {"hybrid K8V4", false, false, true, false, true, false},
        {"K8V5", false, false, false, true, true, true},
        {"nvfp4", false, true, false, false, true, true},
        {"nvfp4-direct", false, true, false, false, false, false},
    };
    SessionState ss;
    for (const Combo& c : combos) {
        qsa_set_kv_int8(c.int8);
        qsa_set_kv_fp4(c.fp4);
        qsa_set_kv_hybrid(c.hybrid);
        qsa_set_kv_k8v5(c.k8v5);
        qsa_set_kv_fp4_rot(c.rot_flag);
        CHECK(session_init(g, cells, K, sb, ss) > 0);
        const QsaState& st = ss.qsa_states[ss.qsa_primary()];
        CHECK(st.kv_rot == c.want);
        std::printf("  init %s: kv_rot %d\n", c.name, (int) st.kv_rot);
        session_release(ss);          // each init carves a fresh state; release before the next re-inits
        delete[] ss.qsa_states;
        ss.qsa_states = nullptr;
    }
    qsa_set_kv_int8(false);
    qsa_set_kv_fp4(false);
    qsa_set_kv_hybrid(false);
    qsa_set_kv_k8v5(false);
    qsa_set_kv_fp4_rot(true);
    cudaFree(sb);
    cudaGetLastError();   // nothing here may leave an error for the callers after this function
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
}  // namespace

int main() {
    int n = 0;
    if (cudaGetDeviceCount(&n) != cudaSuccess || n < 1) {
        std::printf("prompt_split_state_test: no GPU, skipped\n");
        return 77;
    }
    copy_cells_domains();
    init_domains();
    for (int dev : {0, n > 1 ? 1 : 0}) {
        run_format("fp16", false, false, false, dev);
        run_format("int8", true, false, false, dev);
        run_format("nvfp4", false, true, false, dev);
        run_format("hybrid K8V4", false, false, true, dev);
        run_format("fp16", false, false, false, dev, true);
        run_format("int8", true, false, false, dev, true);
        run_format("nvfp4", false, true, false, dev, true);
        // Elastic grouped KV (QsaKvGroup, page_mul > 1): both StagedCopy::copy_2d and per-page DeviceCopy fallback.
        run_format("fp16", false, false, false, dev, false, true);
        run_format("int8", true, false, false, dev, false, true);
        run_format("nvfp4", false, true, false, dev, false, true);
        run_format("hybrid K8V4", false, false, true, dev, false, true);
        run_format("K8V5", false, false, false, dev, false, true, true);
        run_format("int8", true, false, false, dev, false, true, false, false);
        if (n < 2) break;
    }
    if (g_fail) { std::printf("prompt_split_state_test: %d failures\n", g_fail); return 1; }
    std::printf("prompt_split_state_test: ok\n");
    return 0;
}
