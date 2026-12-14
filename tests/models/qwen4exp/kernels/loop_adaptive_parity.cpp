// The adaptive gear of the looped adapter (basalt/models/qwen4exp/kernels/loop_adaptive.hpp) against host references,
// at the 35B-A3B's widths (n_embd 2048, 4 Hyper-Connection streams, 40 layers, core [12, 28)):
//   - the syndrome against an FP64 host reference, on random rows and on rows whose answer is known in closed form; a
//     token's bits do not depend on the launch width or on the token's place in it;
//   - the pass pick, bit for bit, at and around both thresholds, with 1, 2 and 3 passes;
//   - the 1x cache's snapshot: capture, overwrite, restore gives back exactly the window's pages, the indexer tail,
//     pooled rows and block position, and the core GDN rows, and nothing else changes (other layers, the other lane of
//     a grouped pool, the pages outside the window, guard bytes past every array), for each KV format, for contiguous
//     and per-row step windows (one past the last page), with every page in VRAM and with a streamed state's host copy.
// It also prints a microbench line for the gate's two kernels (µs per call and GB/s against the bytes they must move).
// Exits 77 without a CUDA device.
#include "basalt/model/loop/schedule.hpp"
#include "basalt/models/qwen4exp/decode/layer.hpp"
#include "basalt/models/qwen4exp/decode/layout.hpp"
#include "basalt/models/qwen4exp/decode/session.hpp"
#include "basalt/models/qwen4exp/kernels/loop_adaptive.hpp"
#include "basalt/models/qwen4exp/kernels/qsa.hpp"

#include <cuda_runtime.h>

#include <algorithm>
#include <cmath>
#include <cstdio>
#include <cstring>
#include <string>
#include <vector>

namespace k = basalt::kernels;
namespace core = basalt::core;
namespace lp = basalt::model::loop;

namespace {

int failures = 0;

void check(bool ok, const std::string& what) {
    if (!ok) {
        std::fprintf(stderr, "FAIL: %s\n", what.c_str());
        ++failures;
    }
}

uint32_t next(uint32_t& s) {
    s = s * 1664525u + 1013904223u;
    return s;
}

std::vector<float> values(size_t n, uint32_t seed, float scale = 1.0f, float offset = 0.0f) {
    std::vector<float> v(n);
    uint32_t s = seed * 2654435761u + 1;
    for (float& x : v) x = offset + scale * ((float) (next(s) >> 8) / (float) (1u << 24) - 0.5f);
    return v;
}

std::vector<uint8_t> bytes(size_t n, uint32_t seed) {
    std::vector<uint8_t> v(n);
    uint32_t s = seed * 2654435761u + 7;
    for (uint8_t& x : v) x = (uint8_t) (next(s) >> 24);
    return v;
}

template <class T>
T* dev(size_t n) {
    void* p = nullptr;
    if (cudaMalloc(&p, n * sizeof(T) + 16) != cudaSuccess) return nullptr;
    return static_cast<T*>(p);
}

template <class T>
void put(T* d, const std::vector<T>& h) {
    cudaMemcpy(d, h.data(), h.size() * sizeof(T), cudaMemcpyHostToDevice);
}

template <class T>
std::vector<T> get(const T* d, size_t n) {
    std::vector<T> h(n);
    cudaMemcpy(h.data(), d, n * sizeof(T), cudaMemcpyDeviceToHost);
    return h;
}

bool same(const void* a, const void* b, size_t n) { return std::memcmp(a, b, n) == 0; }

// ---------------------------------------------------------------- syndrome

constexpr int kEmbd = 2048, kHc = 4;
constexpr int kHcDim = kEmbd * kHc;

// syn = hc - ||sum_c u_c||^2 / hc, u_c the unit vector of stream c (the kernel's 1e-8 guard on the norm included)
double syndrome_ref(const float* row) {
    double inv[kHc];
    for (int c = 0; c < kHc; ++c) {
        double ss = 0;
        for (int j = 0; j < kEmbd; ++j) ss += (double) row[c * kEmbd + j] * row[c * kEmbd + j];
        inv[c] = 1.0 / (std::sqrt(ss) + 1e-8);
    }
    double acc = 0;
    for (int j = 0; j < kEmbd; ++j) {
        double sv = 0;
        for (int c = 0; c < kHc; ++c) sv += (double) row[c * kEmbd + j] * inv[c];
        acc += sv * sv;
    }
    return (double) kHc - acc / (double) kHc;
}

void test_syndrome() {
    const int n = 300;
    std::vector<float> h = values((size_t) n * kHcDim, 11, 2.0f);
    // rows 0..3 have closed-form answers: equal streams 0, opposite pairs hc, one-hot streams hc - 1, a zero row hc
    for (int c = 0; c < kHc; ++c)
        for (int j = 0; j < kEmbd; ++j) {
            const float x = h[(size_t) j];
            h[(size_t) 0 * kHcDim + c * kEmbd + j] = x * (float) (c + 1);
            h[(size_t) 1 * kHcDim + c * kEmbd + j] = (c % 2 == 0 ? x : -x);
            h[(size_t) 2 * kHcDim + c * kEmbd + j] = (j == c ? 1.0f : 0.0f);
            h[(size_t) 3 * kHcDim + c * kEmbd + j] = 0.0f;
        }
    float* dh = dev<float>(h.size());
    float* ds = dev<float>((size_t) n);
    put(dh, h);
    k::loop_gate_syndrome(dh, ds, n, kEmbd, kHc, nullptr);
    cudaDeviceSynchronize();
    const std::vector<float> got = get(ds, (size_t) n);

    double max_abs = 0, max_rel = 0;
    for (int t = 0; t < n; ++t) {
        const double want = syndrome_ref(&h[(size_t) t * kHcDim]);
        const double e = std::fabs((double) got[(size_t) t] - want);
        max_abs = std::fmax(max_abs, e);
        if (std::fabs(want) > 1e-3) max_rel = std::fmax(max_rel, e / std::fabs(want));
    }
    std::printf("syndrome: %d rows, max abs err %.3g, max rel err %.3g against FP64\n", n, max_abs, max_rel);
    // the two calibrated thresholds are 6e-4 apart: the error must stay far below that
    check(max_abs < 5e-5, "syndrome error against FP64 below 5e-5");
    check(std::fabs(got[0] - 0.0f) < 5e-5f, "equal streams: syndrome 0");
    check(std::fabs(got[1] - (float) kHc) < 5e-5f, "opposite pairs: syndrome hc");
    check(std::fabs(got[2] - (float) (kHc - 1)) < 5e-5f, "one-hot streams: syndrome hc - 1");
    check(std::fabs(got[3] - (float) kHc) < 5e-5f, "a zero row reads as the full syndrome (full depth)");
    for (int t = 0; t < n; ++t) check(got[(size_t) t] >= -5e-5f && got[(size_t) t] <= kHc + 5e-5f, "syndrome in [0, hc]");

    // a token's bits are the launch's business only: one row alone, a decode-width window, any offset
    const int widths[] = {1, 8, 37};
    const int offsets[] = {0, 5, 131, 263};
    for (int w : widths)
        for (int o : offsets) {
            if (o + w > n) continue;
            float* d1 = dev<float>((size_t) w);
            k::loop_gate_syndrome(dh + (size_t) o * kHcDim, d1, w, kEmbd, kHc, nullptr);
            cudaDeviceSynchronize();
            const std::vector<float> part = get(d1, (size_t) w);
            check(same(part.data(), got.data() + o, (size_t) w * sizeof(float)),
                  "syndrome bits independent of width " + std::to_string(w) + " and offset " + std::to_string(o));
            cudaFree(d1);
        }
    k::loop_gate_syndrome(dh, ds, 0, kEmbd, kHc, nullptr);   // empty window: a no-op
    check(cudaDeviceSynchronize() == cudaSuccess, "an empty window launches nothing");
    cudaFree(dh);
    cudaFree(ds);
}

// ---------------------------------------------------------------- pass pick

void test_select() {
    const int n = 300;
    const float tau1 = 2.467120f, tau2 = 2.466530f;
    std::vector<float> syn = values((size_t) 2 * n, 21, 0.4f, 2.47f);   // around both thresholds
    syn[0] = tau1;                     // at tau1: one pass
    syn[1] = std::nextafter(tau1, 9.0f);
    syn[(size_t) n + 1] = tau2;        // at tau2: two passes
    syn[2] = 3.0f;
    syn[(size_t) n + 2] = std::nextafter(tau2, 9.0f);   // just above both: the full depth
    const std::vector<float> R = values((size_t) n * kHcDim, 22), P0 = values((size_t) n * kHcDim, 23),
                             P1 = values((size_t) n * kHcDim, 24);
    float* dR = dev<float>(R.size());
    float* d0 = dev<float>(P0.size());
    float* d1 = dev<float>(P1.size());
    float* ds = dev<float>(syn.size());
    put(d0, P0);
    put(d1, P1);
    put(ds, syn);
    for (int passes : {1, 2, 3}) {
        put(dR, R);
        k::loop_gate_select(dR, d0, d1, ds, tau1, tau2, n, kHcDim, passes, nullptr);
        cudaDeviceSynchronize();
        const std::vector<float> got = get(dR, R.size());
        int p1 = 0, p2 = 0, p3 = 0;
        bool ok = true;
        for (int t = 0; t < n; ++t) {
            const std::vector<float>* src = &R;
            if (passes >= 2 && syn[(size_t) t] <= tau1) { src = &P0; ++p1; }
            else if (passes >= 3 && syn[(size_t) n + t] <= tau2) { src = &P1; ++p2; }
            else ++p3;
            ok = ok && same(&got[(size_t) t * kHcDim], &(*src)[(size_t) t * kHcDim], (size_t) kHcDim * sizeof(float));
        }
        std::printf("select: passes %d, %d/%d/%d tokens keep pass 0/pass 1/the last\n", passes, p1, p2, p3);
        check(ok, "select bit-identical to the host pick with " + std::to_string(passes) + " passes");
        if (passes == 3) check(p1 > 0 && p2 > 0 && p3 > 0, "the select test reaches all three outcomes");
    }
    cudaFree(dR);
    cudaFree(d0);
    cudaFree(d1);
    cudaFree(ds);
}

// ---------------------------------------------------------------- the 1x cache's snapshot

// One device (or pinned host) array with a guard tail: the guard must never change.
struct Arr {
    uint8_t* p = nullptr;
    size_t n = 0;   // bytes, guard included
    bool host = false;
};

struct Fmt {
    const char* name;
    int kind;   // 0 fp16, 1 int8, 2 nvfp4, 3 k8v5, 4 k8v4 (hybrid)
};

constexpr int64_t kPage = 4;   // qsa_real_shapes().page_size
constexpr int64_t kCells = 256, kPages = kCells / kPage;
constexpr int64_t kIdxDim = 128, kIdxBlock = 4;
constexpr int64_t kGuard = 4096;

// Per-page bytes of each pool array for a format, from layer.hpp's contract (2 KV heads x 4 cells x 256 dims).
std::vector<uint64_t> page_bytes(int kind) {
    const uint64_t cells = 2 * kPage;   // kv heads x cells in a page
    switch (kind) {
    case 0: return {cells * 256 * 2, cells * 256 * 2};                          // fp16 K, V
    case 1: return {cells * 256, cells * 256, cells * 4 * 2, cells * 4 * 2};    // int8 K, V codes; fp16 scale per 64
    case 2: return {cells * 144, cells * 144};                                  // NVFP4: 144 B per cell and head
    case 3: return {cells * 256 / 32 * 34, cells * 256 / 32 * 24};              // Q8_0 K, Q5_1 V
    default: return {cells * 256, cells * 4 * 2, cells * 144};                   // K8V4: int8 K, its scales, Q4 V
    }
}

// Bind array i of a format to the state's pointer (the VRAM side, or the host copy).
void bind(core::QsaState& st, int kind, int i, uint8_t* p, bool host) {
    auto& h = st.host;
    switch (kind) {
    case 0: (i == 0 ? (host ? h.k_pool : st.k_pool) : (host ? h.v_pool : st.v_pool)) = (uint16_t*) p; break;
    case 1:
        if (i == 0) (host ? h.k_q : st.k_q) = (int8_t*) p;
        if (i == 1) (host ? h.v_q : st.v_q) = (int8_t*) p;
        if (i == 2) (host ? h.k_scale : st.k_scale) = (uint16_t*) p;
        if (i == 3) (host ? h.v_scale : st.v_scale) = (uint16_t*) p;
        break;
    case 2: (i == 0 ? (host ? h.k_q4 : st.k_q4) : (host ? h.v_q4 : st.v_q4)) = p; break;
    case 3: (i == 0 ? (host ? h.k_q80 : st.k_q80) : (host ? h.v_q51 : st.v_q51)) = p; break;
    default:
        if (i == 0) (host ? h.k_q : st.k_q) = (int8_t*) p;
        if (i == 1) (host ? h.k_scale : st.k_scale) = (uint16_t*) p;
        if (i == 2) (host ? h.v_q4 : st.v_q4) = p;
        break;
    }
}

// Qwen4's geometry at the 35B-A3B's width and depth.  The GDN row keeps the geometry's default size: the snapshot copies
// whole rows, and what it must get right is which rows.
core::ModelGeometry geometry() {
    core::ModelGeometry g;
    g.n_embd = kEmbd;
    g.n_layers = 40;
    return g;
}

struct Window {
    const char* name;
    int64_t cell0;
    int n_tok;
    bool steps;
};

// The snapshot of one KV format.  `mode` 0: every page in VRAM, in a grouped pool (this layer is lane 1 of 2, the table
// holds page * page_mul).  `mode` 1: streamed, the authoritative copy on the host by block, the VRAM slots behind the
// table (-1 for a block that is not resident).
void test_snapshot(const Fmt& f, int mode, const Window& w) {
    const core::ModelGeometry g = geometry();
    lp::Config c;
    c.passes = 3;
    c.core_lb = 12;
    c.core_le = 28;
    c.cache_1x = true;
    const int64_t n_qsa = g.n_qsa_layers(), n_gdn = g.n_gdn_layers();
    const uint64_t gdn_floats = (uint64_t) g.ssm_state_size * g.ssm_v_heads * g.ssm_state_size +
                                (uint64_t) g.ssm_conv_channels * (g.ssm_d_conv - 1);
    const std::vector<uint64_t> pb = page_bytes(f.kind);
    const int64_t mul = mode == 0 ? 2 : 1;
    const std::string tag = std::string(f.name) + (mode == 0 ? " vram" : " streamed") + ", " + w.name;

    std::vector<Arr> arrs;   // every byte the test owns, in allocation order
    auto alloc = [&](size_t n, bool host) {
        Arr a;
        a.n = n + kGuard;
        a.host = host;
        void* p = nullptr;
        if (host) cudaHostAlloc(&p, a.n, cudaHostAllocMapped);
        else cudaMalloc(&p, a.n);
        a.p = (uint8_t*) p;
        arrs.push_back(a);
        return a.p;
    };

    core::SessionState ss;
    ss.gdn_ord0 = 0;
    ss.gdn_state = (float*) alloc((size_t) n_gdn * gdn_floats * 4, false);
    std::vector<core::QsaState> qs((size_t) n_qsa);
    std::vector<int32_t*> tables;
    for (int64_t q = 0; q < n_qsa; ++q) {
        core::QsaState& st = qs[(size_t) q];
        st.kv_int8 = f.kind == 1;
        st.kv_q4 = st.kv_fp4 = f.kind == 2;
        st.kv_k8v5 = f.kind == 3;
        st.kv_hybrid = f.kind == 4;
        st.kv_mode = mode;
        st.page_mul = mul;
        st.n_pages = kPages;
        st.n_slots = kPages;
        st.max_cells = kCells;
        for (size_t i = 0; i < pb.size(); ++i) {
            uint8_t* d = alloc((size_t) (kPages * mul) * pb[i], false);
            bind(st, f.kind, (int) i, d + (mode == 0 ? pb[i] : 0), false);   // lane 1 of the grouped pool
            if (mode == 1) bind(st, f.kind, (int) i, alloc((size_t) kPages * pb[i], true), true);
        }
        std::vector<int32_t> tab((size_t) kPages);
        for (int64_t p = 0; p < kPages; ++p)   // streamed: one in three blocks not resident, the rest scattered (5 is odd)
            tab[(size_t) p] = mode == 0 ? (int32_t) (p * mul) : (p % 3 == 1 ? -1 : (int32_t) ((p * 5) % kPages));
        int32_t* dt = (int32_t*) alloc(tab.size() * 4, false);
        cudaMemcpy(dt, tab.data(), tab.size() * 4, cudaMemcpyHostToDevice);
        st.page_table = dt;
        tables.push_back(dt);
        st.idx_pooled_rows = kCells / kIdxBlock + 2;
        st.idx_pooled_stride = 2 * kIdxDim;   // two layers' rows interleaved
        st.idx_tail = (float*) alloc((size_t) (kIdxBlock - 1) * kIdxDim * 4, false);
        st.idx_pooled = (float*) alloc((size_t) st.idx_pooled_rows * st.idx_pooled_stride * 4, false);
        st.idx_block_pos = (int32_t*) alloc(4, false);
    }
    ss.qsa_states = qs.data();

    // the window's position: the argument, or row 0 of a per-row step table
    const int stride = k::kStepCount;
    int32_t* dsteps = nullptr;
    if (w.steps) {
        std::vector<int32_t> st((size_t) w.n_tok * stride, 0);
        for (int r = 0; r < w.n_tok; ++r) st[(size_t) r * stride + k::kStepPos] = (int32_t) (w.cell0 + r);
        dsteps = (int32_t*) alloc(st.size() * 4, false);
        cudaMemcpy(dsteps, st.data(), st.size() * 4, cudaMemcpyHostToDevice);
    }
    const int64_t max_tok = 64;
    const k::LoopStateImage im = k::loop_state_image_bytes(g, ss, c, 0, g.n_layers, max_tok);
    uint8_t* gimg = alloc((size_t) im.gdn, false);
    uint8_t* qimg = alloc((size_t) im.qsa, false);
    check(im.gdn == (uint64_t) 12 * gdn_floats * 4, tag + ": the image holds the 12 core GDN rows");

    // A everywhere, the capture, B everywhere, the restore
    auto fill = [&](uint32_t seed, std::vector<std::vector<uint8_t>>& out) {
        out.clear();
        for (size_t i = 0; i < arrs.size(); ++i) {
            const Arr& a = arrs[i];
            bool skip = a.p == (uint8_t*) dsteps || a.p == gimg || a.p == qimg;
            for (int32_t* t : tables) skip = skip || a.p == (uint8_t*) t;
            if (skip) { out.emplace_back(); continue; }
            out.push_back(bytes(a.n, seed + (uint32_t) i));
            if (a.host) std::memcpy(a.p, out.back().data(), a.n);
            else cudaMemcpy(a.p, out.back().data(), a.n, cudaMemcpyHostToDevice);
        }
    };
    auto read = [&](size_t i) {
        const Arr& a = arrs[i];
        std::vector<uint8_t> h(a.n);
        if (a.host) std::memcpy(h.data(), a.p, a.n);
        else cudaMemcpy(h.data(), a.p, a.n, cudaMemcpyDeviceToHost);
        return h;
    };
    std::vector<std::vector<uint8_t>> A, B;
    fill(1000, A);
    const std::vector<uint8_t> canary = bytes(kGuard, 77);
    cudaMemcpy(gimg + im.gdn, canary.data(), kGuard, cudaMemcpyHostToDevice);
    cudaMemcpy(qimg + im.qsa, canary.data(), kGuard, cudaMemcpyHostToDevice);
    std::string err;
    bool ok = k::loop_state_capture(ss, g, c, 0, g.n_layers, w.cell0, dsteps, stride, w.n_tok, max_tok, gimg, qimg,
                                    nullptr, err);
    const cudaError_t e1 = cudaDeviceSynchronize();
    check(ok && e1 == cudaSuccess, tag + ": capture runs (" + err + cudaGetErrorString(e1) + ")");
    bool untouched = true;
    for (size_t i = 0; i < arrs.size(); ++i)
        if (!A[i].empty()) untouched = untouched && same(read(i).data(), A[i].data(), A[i].size());
    check(untouched, tag + ": the capture changes no state byte");
    fill(2000, B);
    ok = k::loop_state_restore(ss, g, c, 0, g.n_layers, w.cell0, dsteps, stride, w.n_tok, max_tok, gimg, qimg, nullptr,
                               err);
    const cudaError_t e2 = cudaDeviceSynchronize();
    check(ok && e2 == cudaSuccess, tag + ": restore runs (" + err + cudaGetErrorString(e2) + ")");
    check(same(get(gimg + im.gdn, (size_t) kGuard).data(), canary.data(), kGuard) &&
              same(get(qimg + im.qsa, (size_t) kGuard).data(), canary.data(), kGuard),
          tag + ": nothing is written past the image");

    // the expected state: B, with the window's regions back to A
    std::vector<std::vector<uint8_t>> want = B;
    auto back = [&](size_t arr, uint64_t off, uint64_t n) {
        std::memcpy(want[arr].data() + off, A[arr].data() + off, (size_t) n);
    };
    const int64_t first = w.cell0 / kPage;
    const int64_t nblk = w.steps ? std::min<int64_t>(max_tok / kPage + 2, w.n_tok + 2)
                                 : (w.cell0 % kPage + w.n_tok + kPage - 1) / kPage;
    for (int64_t l = 12; l < 28; ++l)
        if (!core::is_qsa_layer(g, l)) back(0, (uint64_t) (l - l / g.qsa_interval) * gdn_floats * 4, gdn_floats * 4);
    size_t ai = 1;   // arrs[0] is the GDN state
    std::vector<int32_t> tabh((size_t) kPages);
    for (int64_t q = 0; q < n_qsa; ++q) {
        const int64_t layer = q * g.qsa_interval + g.qsa_interval - 1;
        const bool core_layer = layer >= 12 && layer < 28;
        cudaMemcpy(tabh.data(), tables[(size_t) q], tabh.size() * 4, cudaMemcpyDeviceToHost);
        for (size_t i = 0; i < pb.size(); ++i) {
            const size_t dev_arr = ai++;
            const size_t host_arr = mode == 1 ? ai++ : 0;
            if (!core_layer) continue;
            for (int64_t b = first; b < first + nblk && b < kPages; ++b) {   // blocks past the last page: none
                const int64_t slot = tabh[(size_t) b];
                if (mode == 0) back(dev_arr, (uint64_t) (slot + 1) * pb[i], pb[i]);   // lane 1: one page on
                else {   // the host copy is the authority: a resident slot gets the host page the capture read
                    back(host_arr, (uint64_t) b * pb[i], pb[i]);
                    if (slot >= 0)
                        std::memcpy(want[dev_arr].data() + (uint64_t) slot * pb[i], A[host_arr].data() + (uint64_t) b * pb[i],
                                    (size_t) pb[i]);
                }
            }
        }
        ++ai;   // the page table
        const size_t tail_arr = ai++, pooled_arr = ai++, bpos_arr = ai++;
        if (!core_layer) continue;
        back(tail_arr, 0, (uint64_t) (kIdxBlock - 1) * kIdxDim * 4);
        back(bpos_arr, 0, 4);
        for (int64_t b = first; b < first + nblk && b < kCells / kIdxBlock + 2; ++b)
            back(pooled_arr, (uint64_t) b * 2 * kIdxDim * 4, (uint64_t) kIdxDim * 4);
    }
    bool exact = true;
    for (size_t i = 0; i < arrs.size(); ++i) {
        if (want[i].empty()) continue;
        const std::vector<uint8_t> got = read(i);
        if (!same(got.data(), want[i].data(), want[i].size())) {
            exact = false;
            size_t at = 0;
            while (at < got.size() && got[at] == want[i][at]) ++at;
            std::fprintf(stderr, "  %s: array %zu differs first at byte %zu of %zu\n", tag.c_str(), i, at, got.size());
        }
    }
    check(exact, tag + ": restore gives back exactly the window and the core rows, nothing else");
    for (const Arr& a : arrs) {
        if (a.host) cudaFreeHost(a.p);
        else cudaFree(a.p);
    }
}

// ---------------------------------------------------------------- microbench

template <class F>
double us_per_call(F f, int reps) {
    cudaEvent_t a, b;
    cudaEventCreate(&a);
    cudaEventCreate(&b);
    f();
    cudaEventRecord(a);
    for (int i = 0; i < reps; ++i) f();
    cudaEventRecord(b);
    cudaEventSynchronize(b);
    float ms = 0;
    cudaEventElapsedTime(&ms, a, b);
    cudaEventDestroy(a);
    cudaEventDestroy(b);
    return 1000.0 * ms / reps;
}

void bench() {
    for (int n : {8, 512}) {
        float* h = dev<float>((size_t) n * kHcDim);
        float* r0 = dev<float>((size_t) n * kHcDim);
        float* s = dev<float>((size_t) 2 * n);
        put(h, values((size_t) n * kHcDim, 5));
        put(r0, values((size_t) n * kHcDim, 6));
        put(s, std::vector<float>((size_t) 2 * n, 0.0f));   // every token exits at pass 0: the pick copies every row
        const double us1 = us_per_call([&] { k::loop_gate_syndrome(h, r0, n, kEmbd, kHc, nullptr); }, 200);
        const double gb1 = (double) n * kHcDim * 4 / (us1 * 1e3);
        const double us2 = us_per_call([&] { k::loop_gate_select(h, r0, r0, s, 1.0f, 1.0f, n, kHcDim, 3, nullptr); }, 200);
        const double gb2 = (double) n * kHcDim * 4 * 2 / (us2 * 1e3);
        std::printf("bench: %3d tokens: syndrome %7.2f us, %6.1f GB/s (reads the rows); select %7.2f us, %6.1f GB/s "
                    "(copies every row)\n",
                    n, us1, gb1, us2, gb2);
        cudaFree(h);
        cudaFree(r0);
        cudaFree(s);
    }
}

}  // namespace

int main() {
    int devices = 0;
    if (cudaGetDeviceCount(&devices) != cudaSuccess || devices == 0) {
        std::printf("loop adaptive: no CUDA device, skipped\n");
        return 77;
    }
    test_syndrome();
    test_select();
    const Fmt fmts[] = {{"fp16", 0}, {"int8", 1}, {"nvfp4", 2}, {"k8v5", 3}, {"k8v4", 4}};
    const Window wins[] = {{"cells 37..42", 37, 6, false},        // across a page boundary
                           {"cell 0", 0, 1, false},
                           {"cells 250..255", 250, 6, false},      // the last page
                           {"steps from 61, 8 rows", 61, 8, true},
                           {"steps from 250, 2 rows", 250, 2, true}};   // its block span runs past the last page
    for (const Fmt& f : fmts)
        for (int mode : {0, 1}) {
            if (mode == 1 && (f.kind == 3 || f.kind == 4)) continue;   // k8v5 and k8v4 are VRAM-only (layer.hpp)
            for (const Window& w : wins) test_snapshot(f, mode, w);
        }
    bench();
    if (failures) {
        std::printf("loop adaptive: %d FAILED\n", failures);
        return 1;
    }
    std::printf("loop adaptive: ok\n");
    return 0;
}
