// tests/models/qwen4exp/kernels/qsa_indexer_fp8_parity.cpp - --indexer-fp8's device WRITE path: the E4M3 bytes the
// DEVICE fp8 writers store, bitwise against the host codec (nvfp4_oracle.hpp's e4m3_magnitude_code|sign - the
// arithmetic kv4_e4m3_code runs) applied to the FP32 rows the SAME writer kernels produce over the same inputs,
// then read back through the FP8 scorer (qsa_pooled_row4<true>: kv4_e4m3_value per byte) and against the same
// scorer over the oracle bytes and over FP32 rows of the decoded values.  Until this test the fp8 instantiations
// were only ever fed HOST-CODED bytes: a wrong encode, a wrong spare row (b+1)*ps, or fp32 dead bits written
// into a code row in any of them would have shipped silently.
//
// Writers driven over known fp32 inputs, at several block phases (the spare at cell 0, completions mid-window,
// a batch start past cell 0 fed from the tail, contiguous and 2x row stride):
//   native_qsa_indexer_append            (append_one: pooled_fp8[b*ps+d] = code(y); spare row b+1 = code(dead);
//                                         dead and tail stay FP32)
//   native_qsa_indexer_append_batch      (append_first / append_blocks / append_tail)
//   native_qsa_indexer_commit_layers     (tail restored from the snapshot, then the rows appended in order)
//   native_qsa_indexer_commit_seg        (per (layer, segment) commits over a slot table)
//   qsa_dec_kv_post with part = 2        (the fused verify post's indexer_append_row<TAB, FP8>, standalone)
//   native_qsa_indexer_spare_codes       (the restores' recode: fp32 dead in, coded spare row out)
//
// The host oracle never re-implements the device's rsqrtf or trigonometry: the FP32 writer's own rows ARE the
// values the fp8 writer must code (the kernels' stated contract), so the comparison pins the encoding, the row
// arithmetic's storage and every store address without a float-tolerance anywhere.  What it does NOT check: the
// fp32 writer's arithmetic itself (qsa_parity's table/native and batch/sequential sections own that), and the
// TAB=true instantiations (unreachable: rope_table_for() returns an empty table on this branch; see the
// assumptions note in the PR description).
//   qsa_indexer_fp8_parity [seed]
#include "basalt/models/qwen4exp/kernels/mrope.hpp"
#include "basalt/models/qwen4exp/kernels/native_qsa_indexer.hpp"
#include "basalt/models/qwen4exp/kernels/qsa.hpp"
#include "basalt/models/qwen4exp/kernels/qsa_dec_fused.hpp"
#include "basalt/models/qwen4exp/kernels/qsa_seg.hpp"
#include "basalt/models/qwen4exp/kernels/qsa_select.hpp"
#include "nvfp4_oracle.hpp"   // the host E4M3 codec (kv4_e4m3_code's arithmetic, checked by kv_nvfp4_parity)

#include <cuda_runtime.h>

#include <algorithm>
#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <functional>
#include <random>
#include <string>
#include <vector>

namespace k = basalt::kernels;

namespace {

int g_fail = 0;

void ck(cudaError_t e, const char* w) {
    if (e != cudaSuccess) { std::fprintf(stderr, "%s: %s\n", w, cudaGetErrorString(e)); std::exit(2); }
}
template <typename T> T* dalloc(size_t n) {   // the +256 slack follows the siblings; nothing relies on it -
                                              // up()/down() are sized exactly and the pooled comparisons cover
                                              // the whole logical region plus the guard row
    T* p = nullptr;
    ck(cudaMalloc(&p, n * sizeof(T) + 256), "malloc");
    ck(cudaMemset(p, 0, n * sizeof(T) + 256), "memset");
    return p;
}
template <typename T> void up(T* d, const std::vector<T>& h) {
    ck(cudaMemcpy(d, h.data(), h.size() * sizeof(T), cudaMemcpyHostToDevice), "up");
}
template <typename T> std::vector<T> down(const T* d, size_t n) {
    std::vector<T> h(n);
    ck(cudaMemcpy(h.data(), d, n * sizeof(T), cudaMemcpyDeviceToHost), "down");
    return h;
}
void require(const char* what, bool ok, const std::string& detail) {
    if (ok) std::printf("  %-66s ok\n", what);
    else { std::printf("  %-66s FAIL (%s)\n", what, detail.c_str()); ++g_fail; }
}
template <typename T> long long ndiff(const std::vector<T>& a, const std::vector<T>& b) {
    long long n = 0;
    const size_t m = std::min(a.size(), b.size());
    for (size_t i = 0; i < m; ++i) n += std::memcmp(&a[i], &b[i], sizeof(T)) != 0;
    return n + (long long) (a.size() > m ? a.size() - m : b.size() > m ? b.size() - m : 0);
}

constexpr float kF32Canary = 2.5e33f;   // no RMS-normed pooled key, and none of the crafted edge values below,
                                        // can take this value: an untouched FP32 element (the edge dead's
                                        // saturation probes reach only 1e30, and a spare row legitimately
                                        // holds a copy of whatever the dead key was seeded with)
constexpr uint8_t kU8Canary = 0x7f;   // an untouched code byte: the positive NaN payload, a code the writers'
                                      // SATFINITE E4M3 encode never emits for the finite inputs the contract
                                      // guarantees - so even a one-element stray write cannot look like a canary
constexpr float EPS = 1e-6f;

const k::QsaShapes S_ = k::qsa_real_shapes();
const int ID = (int) S_.idx_dim, R = (int) S_.idx_block, TS = (R - 1) * ID;

// the host oracle: kv4_e4m3_code's own rule (SATFINITE E4M3, ties to even), magnitude code plus the sign bit
uint8_t code8(float v) { return (uint8_t) (nvfp4::e4m3_magnitude_code(v) | (std::signbit(v) ? 0x80u : 0u)); }
float decode8(uint32_t c) { return nvfp4::e4m3_value(c); }

// the expected byte image of a run: elements the FP32 run left at the canary must still hold the byte canary
// (the fp8 writer must not have touched them); everything else is the FP32 writer's value, coded
std::vector<uint8_t> expect8(const std::vector<float>& rows) {
    std::vector<uint8_t> w(rows.size());
    for (size_t i = 0; i < w.size(); ++i) w[i] = rows[i] == kF32Canary ? kU8Canary : code8(rows[i]);
    return w;
}

// one side's per-sequence indexer state (the fp8 side's `pooled` floats stay a canary the writer must not touch;
// setting BOTH `pooled` and `pooled_fp8` on an fp8 side is deliberate - the engine's buffers contract says
// "exactly one of the two", and the canary is how the harness pins that the writer really never touches the
// fp32 rows; the kernels dispatch solely on pooled_fp8 != nullptr)
struct Side {
    float* tail = nullptr;      // (R-1)*ID fp32, the raw tail
    float* dead = nullptr;      // ID fp32, the spare key
    float* pooled = nullptr;    // (mc/R+3)*ps: the FP32 rows (fp32 mode) or the write-protection canary (fp8);
                                // the engine's row count plus one trailing guard row
    uint8_t* pooled8 = nullptr; // (mc/R+3)*ps: the E4M3 rows (fp8 mode), same guard row
    float* snap = nullptr;      // (R-1)*ID: the commits' tail snapshot / the fused post's pre-window snapshot
    int32_t* bpos = nullptr;
    k::QsaIndexerBuffers bufs;
    int64_t mc = 0, ps = 0;
    size_t prows = 0;           // the allocation's row count: mc/R + 2 engine rows + the guard
};

Side make_side(int64_t mc, int64_t ps, bool fp8) {
    Side s;
    s.mc = mc;
    s.ps = ps;
    s.prows = (size_t) (mc / R + 3);   // the engine's mc/R + 2 rows plus one guard row a writer may not touch
    const size_t rows = s.prows * (size_t) ps;
    s.tail = dalloc<float>((size_t) TS);
    s.dead = dalloc<float>((size_t) ID);
    s.pooled = dalloc<float>(rows);
    s.pooled8 = dalloc<uint8_t>(rows);
    s.snap = dalloc<float>((size_t) TS);
    s.bpos = dalloc<int32_t>(1);
    k::QsaIndexerBuffers b;
    b.tail = s.tail;
    b.dead = s.dead;
    b.pooled = s.pooled;
    b.pooled_stride = ps;                 // floats from row to row in FP32 mode, BYTES in fp8 mode: the same
    b.block_pos = s.bpos;                 // number on both sides of a comparison, per the one-byte-row contract
    b.pooled_fp8 = fp8 ? s.pooled8 : nullptr;
    s.bufs = b;
    return s;
}

void seed_side(Side& s, const std::vector<float>& tail_h, const std::vector<float>& dead_h) {
    const size_t n = s.prows * (size_t) s.ps;
    up(s.tail, tail_h);
    up(s.dead, dead_h);
    up(s.snap, tail_h);                       // the restore paths start from the same pre-window tail
    up(s.pooled, std::vector<float>(n, kF32Canary));
    up(s.pooled8, std::vector<uint8_t>(n, kU8Canary));
    up(s.bpos, std::vector<int32_t>(1, -7));
}

void free_side(Side& s) {
    cudaFree(s.tail);
    cudaFree(s.dead);
    cudaFree(s.pooled);
    cudaFree(s.pooled8);
    cudaFree(s.snap);
    cudaFree(s.bpos);
}

// everything one run of one mode produced
struct RunOut {
    std::vector<uint8_t> codes;               // fp8 run: the pooled rows' bytes; fp32 run: empty
    std::vector<float> rows;                  // fp32 run: the pooled rows; fp8 run: the canary floats
    std::vector<float> dead, tail, snap;      // the FP32 regions (both modes keep them fp32)
    std::vector<int32_t> bpos;
    std::vector<uint8_t> oracle;              // run_pair only: the expected byte image of this run
    long long stray = 0;                      // fp8 run: pooled float elements the writer must never touch
};

// drive the writer(s) once in one storage mode and download everything
RunOut run_one(bool fp8, int64_t mc, int64_t ps, const std::vector<float>& tail_h, const std::vector<float>& dead_h,
               const std::function<void(const Side&, cudaStream_t)>& drive, cudaStream_t cs) {
    Side s = make_side(mc, ps, fp8);
    seed_side(s, tail_h, dead_h);
    drive(s, cs);
    ck(cudaStreamSynchronize(cs), "run sync");
    const size_t n = s.prows * (size_t) ps;
    RunOut o;
    if (fp8) {
        o.codes = down<uint8_t>(s.pooled8, n);
        o.rows = down<float>(s.pooled, n);
        for (size_t i = 0; i < o.rows.size(); ++i) o.stray += o.rows[i] != kF32Canary;
    } else {
        o.rows = down<float>(s.pooled, n);
    }
    o.dead = down<float>(s.dead, (size_t) ID);
    o.tail = down<float>(s.tail, (size_t) TS);
    o.snap = down<float>(s.snap, (size_t) TS);
    o.bpos = down<int32_t>(s.bpos, 1);
    free_side(s);
    return o;
}

// both modes over the same seeded state and the same drive: the fp8 bytes must be the host codec applied to the
// fp32 run's own rows, the fp32 regions must keep their float bits, and the fp32 pooled rows must be untouched.
// expect_writes trips the wholesale-skipped-write false pass (all sides at their canary seed agree bitwise)
RunOut run_pair(const char* label, int64_t mc, int64_t ps, const std::vector<float>& tail_h,
                const std::vector<float>& dead_h, const std::function<void(const Side&, cudaStream_t)>& drive,
                cudaStream_t cs, bool expect_writes = true) {
    const RunOut f = run_one(false, mc, ps, tail_h, dead_h, drive, cs);
    RunOut o = run_one(true, mc, ps, tail_h, dead_h, drive, cs);
    o.oracle = expect8(f.rows);
    long long bad = o.stray;
    for (size_t i = 0; i < o.oracle.size(); ++i) bad += o.codes[i] != o.oracle[i];
    bad += ndiff(o.dead, f.dead) + ndiff(o.tail, f.tail) + ndiff(o.snap, f.snap) + ndiff(o.bpos, f.bpos);
    require(label, bad == 0, std::to_string(bad) + " of " + std::to_string(o.oracle.size()) + " bytes/words wrong");
    size_t wrote = 0;
    for (const uint8_t c : o.codes) wrote += c != kU8Canary;
    require((std::string(label) + (expect_writes ? ", wrote into the coded rows" : ", wrote nothing")).c_str(),
            expect_writes ? wrote > 0 : wrote == 0,
            expect_writes ? "every byte is the canary" : "the coded rows moved without a completion");
    return o;
}

// two drives of the same scenario, per mode: A (the composite entry) must be bitwise B (the reference path)
void pair_vs(const char* label, int64_t mc, int64_t ps, const std::vector<float>& tail_h,
             const std::vector<float>& dead_h, const std::function<void(const Side&, cudaStream_t)>& a,
             const std::function<void(const Side&, cudaStream_t)>& b, cudaStream_t cs) {
    const RunOut fa = run_one(false, mc, ps, tail_h, dead_h, a, cs), fb = run_one(false, mc, ps, tail_h, dead_h, b, cs);
    const RunOut ca = run_one(true, mc, ps, tail_h, dead_h, a, cs), cb = run_one(true, mc, ps, tail_h, dead_h, b, cs);
    long long bad = ndiff(ca.codes, cb.codes) + ndiff(ca.dead, cb.dead) + ndiff(ca.tail, cb.tail) +
                    ndiff(ca.snap, cb.snap) + ndiff(ca.bpos, cb.bpos);
    bad += ndiff(fa.rows, fb.rows) + ndiff(fa.dead, fb.dead) + ndiff(fa.tail, fb.tail) + ndiff(fa.snap, fb.snap) +
           ndiff(fa.bpos, fb.bpos);
    bad += ndiff(ca.codes, expect8(fa.rows));   // the composite path still carries the oracle's own bytes
    require(label, bad == 0, std::to_string(bad) + " bytes/words differ between the paths");
}

std::vector<float> randvec(std::mt19937& rng, size_t n, float scale) {
    std::normal_distribution<float> nd(0.0f, 1.0f);
    std::vector<float> h(n);
    for (auto& x : h) x = nd(rng) * scale;
    return h;
}

// the crafted E4M3 edge values the random RMS-normed keys never reach: zeros, the subnormal grid and its round
// boundaries, tie points, the smallest normal, the +-448 saturation wall and magnitudes far past it
std::vector<float> edge_values() {
    return {0.0f,
            -0.0f,
            1.0f,
            -1.0f,
            0.5f,
            -0.5f,
            0.015625f,          // 2^-6, the smallest normal
            0.0078125f,         // 2^-7, four subnormal steps
            0.00390625f,        // 2^-8, a subnormal even step
            0.001953125f,       // 2^-9, the smallest subnormal
            0.0009765625f,      // 2^-10, rounds to zero
            0.0029296875f,      // 1.5 * 2^-9, a subnormal tie (to even: code 2)
            1.0625f,            // the 1.0|1.125 tie, to the even code
            -1.0625f,
            3.9999f,
            4.0f,
            416.0f,
            447.9f,
            448.0f,             // the format's maximum, kept
            -448.0f,
            449.0f,             // saturates to 448
            -449.0f,
            1e30f,              // saturates from far away
            -1e30f};
}

}  // namespace

int main(int argc, char** argv) {
    std::mt19937 rng(argc > 1 ? (unsigned) std::atoi(argv[1]) : 7u);
    cudaStream_t cs = nullptr;
    ck(cudaStreamCreate(&cs), "stream");
    const k::RopeScaling sc{};   // none: the identity scaling, no table (rope_table_for is a stub on this branch)

    // shared device inputs every scenario uploads into before it drives (identical content on every side)
    const int MT = 24;
    float* d_raw = dalloc<float>((size_t) MT * ID);
    float* d_gamma = dalloc<float>((size_t) ID);
    int32_t* d_steps = dalloc<int32_t>((size_t) MT * k::kStepCount);
    int32_t* d_pos = dalloc<int32_t>(MT);
    int32_t* d_rp = dalloc<int32_t>(MT);
    up(d_gamma, randvec(rng, (size_t) ID, 0.2f));

    // n sequential native appends, row t's position read from its steps row (qsa_dec_fused_parity's shape)
    auto seq = [&](const std::vector<int32_t>& cells, int32_t base, const std::vector<float>& raws, int off,
                   int64_t mc) {
        return [=](const Side& s, cudaStream_t st) {
            up(d_raw, raws);
            std::vector<int32_t> stp((size_t) cells.size() * k::kStepCount, 0), rp(cells.size());
            for (size_t t = 0; t < cells.size(); ++t) {
                stp[t * k::kStepCount + k::kStepPos] = cells[t];
                rp[t] = cells[t] + off;
            }
            up(d_steps, stp);
            up(d_rp, rp);
            for (size_t t = 0; t < cells.size(); ++t)
                k::native_qsa_indexer_append(d_raw + (size_t) t * ID, d_steps + (size_t) t * k::kStepCount + k::kStepPos,
                                             base, d_gamma, EPS, s.bufs, S_, mc, sc, st,
                                             off != 0 ? d_rp + t : nullptr);
        };
    };
    auto iota32 = [](int n, int first = 0) {
        std::vector<int32_t> v((size_t) n);
        for (int i = 0; i < n; ++i) v[(size_t) i] = first + i;
        return v;
    };

    // ============ 1. the single append (append_one): every block phase, both strides, offset, edge dead ========
    std::printf("\n-- native_qsa_indexer_append (append_one): fp8 bytes vs the host codec over the fp32 run\n");
    const int64_t MC1 = 1024;
    const std::vector<float> tail_h = randvec(rng, (size_t) TS, 1.0f), dead_h = randvec(rng, (size_t) ID, 1.0f);
    run_pair("append: cells 0..19 (5 completions), contiguous", MC1, ID, tail_h, dead_h,
             seq(iota32(20), 100, randvec(rng, 20 * (size_t) ID, 2.0f), 0, MC1), cs);
    run_pair("append: cells 0..19, 2x row stride", MC1, 2 * ID, tail_h, dead_h,
             seq(iota32(20), 100, randvec(rng, 20 * (size_t) ID, 2.0f), 0, MC1), cs);
    run_pair("append: the spare (cell 0) alone, base 0", MC1, ID, tail_h, dead_h,
             seq(std::vector<int32_t>{0}, 0, randvec(rng, (size_t) ID, 1.0f), 0, MC1), cs);
    run_pair("append: the spare (cell 0) alone, base 100 (angle 0 kept)", MC1, ID, tail_h, dead_h,
             seq(std::vector<int32_t>{0}, 100, randvec(rng, (size_t) ID, 1.0f), 0, MC1), cs);
    {
        std::vector<int32_t> gap_cells = iota32(12);   // cells ...11, then the gap crossings 13, 15, 19
        gap_cells.push_back(13);
        gap_cells.push_back(15);
        gap_cells.push_back(19);
        run_pair("append: completions after a gap (cells ...11,13,15,19)", MC1, ID, tail_h, dead_h,
                 seq(gap_cells, 100, randvec(rng, gap_cells.size() * (size_t) ID, 2.0f), 0, MC1), cs);
    }
    {
        const RunOut o = run_pair("append: tiny raws (subnormal-range codes)", MC1, ID, tail_h, dead_h,
                                  seq(iota32(8), 0, randvec(rng, 8 * (size_t) ID, 1e-4f), 0, MC1), cs);
        int low = 0;
        for (const uint8_t c : o.codes) low += c < 8 && c != kU8Canary;
        require("append: the tiny run really produced subnormal codes", low > 0, "no code below 8");
    }
    {
        std::vector<float> edge_dead = dead_h;
        const std::vector<float> ev = edge_values();
        for (size_t i = 0; i < ev.size() && i < (size_t) ID; ++i) edge_dead[i] = ev[i];
        run_pair("append: E4M3 edge values as the seeded dead (the spare row)", MC1, ID, tail_h, edge_dead,
                 seq(iota32(5, 3), 100, randvec(rng, 5 * (size_t) ID, 2.0f), 0, MC1), cs);
    }
    {
        const std::vector<float> r8 = randvec(rng, 8 * (size_t) ID, 2.0f);
        const RunOut a0 = run_pair("append: cells 0..7, no rotary offset", MC1, ID, tail_h, dead_h,
                                   seq(iota32(8), 0, r8, 0, MC1), cs);
        const RunOut a37 = run_pair("append: cells 0..7, rotary offset +37 (rope_pos_device)", MC1, ID, tail_h,
                                    dead_h, seq(iota32(8), 0, r8, 37, MC1), cs);
        require("append: the rotary offset moves the coded rows", ndiff(a0.codes, a37.codes) > 0,
                "offset changed nothing");
    }

    // ============ 2. the batch append (append_first / append_blocks / append_tail) ============================
    std::printf("\n-- native_qsa_indexer_append_batch: fp8 bytes vs the oracle, and vs sequential appends\n");
    auto batch = [&](int64_t n, int64_t p0, int32_t base, const std::vector<float>& raws, int64_t mc) {
        return [=](const Side& s, cudaStream_t st) {
            up(d_raw, raws);
            k::native_qsa_indexer_append_batch(d_raw, n, p0, base, d_gamma, EPS, s.bufs, S_, mc, sc, st);
        };
    };
    auto batch_case = [&](const char* label, int64_t n, int64_t p0, int32_t base, int64_t ps, bool expect_writes,
                          const std::vector<float>& th, const std::vector<float>& dh,
                          const std::vector<float>& raws) {
        run_pair(label, MC1, ps, th, dh, batch(n, p0, base, raws, MC1), cs, expect_writes);
        std::vector<int32_t> cells((size_t) n);
        for (int64_t i = 0; i < n; ++i) cells[(size_t) i] = (int32_t) (p0 + i);
        pair_vs((label + std::string(", vs sequential appends")).c_str(), MC1, ps, th, dh,
                batch(n, p0, base, raws, MC1), seq(cells, base, raws, 0, MC1), cs);
    };
    batch_case("batch: first + blocks 0..2 (n = 12)", 12, 0, 100, ID, true, tail_h, dead_h,
               randvec(rng, 12 * (size_t) ID, 2.0f));
    batch_case("batch: n = 12, 2x row stride", 12, 0, 100, 2 * ID, true, tail_h, dead_h,
               randvec(rng, 12 * (size_t) ID, 2.0f));
    batch_case("batch: mid-window start (p0 = 3, n = 5, tail-fed)", 5, 3, 100, ID, true, tail_h, dead_h,
               randvec(rng, 5 * (size_t) ID, 2.0f));
    batch_case("batch: no completion (p0 = 5, n = 2), tail fp32 only", 2, 5, 100, ID, false, tail_h, dead_h,
               randvec(rng, 2 * (size_t) ID, 2.0f));
    batch_case("batch: the spare alone (n = 1, append_first)", 1, 0, 100, ID, true, tail_h, dead_h,
               randvec(rng, (size_t) ID, 2.0f));

    // ============ 3. the block-boundary commit (commit_layers) ===============================================
    std::printf("\n-- native_qsa_indexer_commit_layers: fp8 bytes vs the oracle, and vs restore + appends\n");
    {
        const int64_t MCC = 64;
        const auto commit_case = [&](const char* label, const std::vector<int32_t>& cells, int off,
                                     const std::vector<float>& th, const std::vector<float>& dh) {
            const std::vector<float> raws = randvec(rng, cells.size() * (size_t) ID, 2.0f);
            const auto A = [&](const Side& s, cudaStream_t st) {
                up(d_raw, raws);
                std::vector<int32_t> rp(cells.size());
                for (size_t t = 0; t < cells.size(); ++t) rp[t] = cells[t] + off;
                up(d_pos, cells);
                up(d_rp, rp);
                k::QsaCommitLayers qa;
                k::QsaCommitLayer& L = qa.layer[0];
                L.raw = d_raw;
                L.tail_snap = s.snap;
                L.gamma = d_gamma;
                L.tail = s.tail;
                L.dead = s.dead;
                L.pooled = s.pooled;
                L.pooled_fp8 = s.bufs.pooled_fp8;
                L.block_pos = s.bpos;
                L.max_cells = (int) MCC;
                L.pooled_stride = (int) ID;
                qa.pos = d_pos;
                qa.rope_pos = off != 0 ? d_rp : nullptr;
                qa.rope_stride = 1;
                qa.epsilon = EPS;
                qa.pooled_fp8 = s.bufs.pooled_fp8 != nullptr;
                qa.n_layers = 1;
                qa.n_tok = (int) cells.size();
                k::native_qsa_indexer_commit_layers(qa, S_, sc, st);
            };
            const auto B = [&](const Side& s, cudaStream_t st) {
                up(d_raw, raws);
                std::vector<int32_t> rp(cells.size());
                for (size_t t = 0; t < cells.size(); ++t) rp[t] = cells[t] + off;
                up(d_pos, cells);
                up(d_rp, rp);
                ck(cudaMemcpyAsync(s.tail, s.snap, (size_t) TS * 4, cudaMemcpyDeviceToDevice, st), "tail restore");
                for (size_t t = 0; t < cells.size(); ++t)
                    k::native_qsa_indexer_append(d_raw + (size_t) t * ID, d_pos + t, 0, d_gamma, EPS, s.bufs, S_,
                                                 MCC, sc, st, off != 0 ? d_rp + t : nullptr);
            };
            run_pair((std::string(label) + ": fp8 vs the oracle").c_str(), MCC, ID, th, dh, A, cs);
            pair_vs((std::string(label) + ": vs restore + native appends").c_str(), MCC, ID, th, dh, A, B, cs);
        };
        commit_case("commit_layers: cells 0..7, blocks 0..1", iota32(8), 0, tail_h, dead_h);
        commit_case("commit_layers: cells 4..11 with offset +23", iota32(8, 4), 23, tail_h, dead_h);
        commit_case("commit_layers: padded rows skipped (-1, the partial-keep staging)",
                    std::vector<int32_t>{0, 1, 2, 3, -1, -1, -1, -1}, 0, tail_h, dead_h);
        {
            std::vector<float> edge_dead = dead_h;
            const std::vector<float> ev = edge_values();
            for (size_t i = 0; i < ev.size() && i < (size_t) ID; ++i) edge_dead[i] = ev[i];
            commit_case("commit_layers: E4M3 edge dead -> the spare row", iota32(8, 4), 0, tail_h, edge_dead);
        }
    }

    // ============ 4. the per-segment commit (commit_seg) over a slot table ===================================
    std::printf("\n-- native_qsa_indexer_commit_seg: per-slot bytes vs commit_layers on that slot\n");
    {
        const int64_t MCS = 64, NSLOT = 2;
        const int POS_STRIDE = 8;
        const std::vector<k::QsaSeg> segs = {{0, 0, 4, 0}, {1, 4, 5, 0}, {-1, 0, 0, 0}};   // the third is skipped
        const int NSEG = 3;
        const std::vector<float> tail_s = randvec(rng, (size_t) TS, 1.0f), dead_s = randvec(rng, (size_t) ID, 1.0f);
        const std::vector<float> raws = randvec(rng, 9 * (size_t) ID, 2.0f);   // 4 + 5 rows
        Side s8[2] = {make_side(MCS, ID, true), make_side(MCS, ID, true)};
        Side sf[2] = {make_side(MCS, ID, false), make_side(MCS, ID, false)};
        const std::vector<int32_t> slot_cells[2] = {iota32(4), iota32(5, 4)};
        const int slot_first[2] = {0, 4}, slot_len[2] = {4, 5};
        const int OFF = 11;

        const auto reseed = [&] {
            for (int i = 0; i < (int) NSLOT; ++i) { seed_side(s8[i], tail_s, dead_s); seed_side(sf[i], tail_s, dead_s); }
        };
        const auto seg_drive = [&](bool fp8) {
            up(d_raw, raws);
            // rope_pos is row-keyed (stride 1): one entry per batch token, 4 + 5 = 9
            std::vector<int32_t> pos((size_t) NSLOT * POS_STRIDE, -1), rp((size_t) (slot_first[1] + slot_len[1]), 0);
            for (int i = 0; i < (int) NSLOT; ++i)
                for (int t = 0; t < slot_len[i]; ++t) {
                    pos[(size_t) i * POS_STRIDE + t] = slot_cells[i][(size_t) t];
                    rp[(size_t)(slot_first[i] + t)] = slot_cells[i][(size_t) t] + OFF;
                }
            up(d_pos, pos);
            up(d_rp, rp);
            std::vector<k::QsaSegSlot> hslots(NSLOT);
            for (int i = 0; i < (int) NSLOT; ++i) {
                const Side& s = fp8 ? s8[i] : sf[i];
                hslots[i].tail = s.tail;
                hslots[i].dead = s.dead;
                hslots[i].pooled = s.pooled;
                hslots[i].pooled_fp8 = s.bufs.pooled_fp8;
                hslots[i].tail_snap = s.snap;
                hslots[i].block_pos = s.bpos;
                hslots[i].max_cells = (int) MCS;
                hslots[i].pooled_stride = (int) ID;
            }
            k::QsaSegSlot* d_slots = dalloc<k::QsaSegSlot>(NSLOT);
            ck(cudaMemcpy(d_slots, hslots.data(), NSLOT * sizeof(k::QsaSegSlot), cudaMemcpyHostToDevice), "slots");
            k::QsaSeg* d_segs = dalloc<k::QsaSeg>(NSEG);
            up(d_segs, segs);
            k::QsaSegCommit c;
            c.layer[0].slots = d_slots;
            c.layer[0].raw = d_raw;
            c.layer[0].gamma = d_gamma;
            c.segs = d_segs;
            c.pos = d_pos;
            c.pos_stride = POS_STRIDE;
            c.rope_pos = d_rp;
            c.rope_stride = 1;
            c.epsilon = EPS;
            c.pooled_fp8 = fp8;
            c.n_layers = 1;
            c.n_seg = NSEG;
            k::native_qsa_indexer_commit_seg(c, S_, sc, cs);
            ck(cudaStreamSynchronize(cs), "seg sync");
            cudaFree(d_slots);
            cudaFree(d_segs);
        };
        const auto layers_ref = [&](bool fp8) {   // commit_layers per slot: the segment chain's own reference
            up(d_raw, raws);
            for (int i = 0; i < (int) NSLOT; ++i) {
                const Side& s = fp8 ? s8[i] : sf[i];
                std::vector<int32_t> rp((size_t) slot_len[i]);
                for (int t = 0; t < slot_len[i]; ++t) rp[(size_t) t] = slot_cells[i][(size_t) t] + OFF;
                up(d_pos, std::vector<int32_t>(slot_cells[i].begin(), slot_cells[i].end()));
                up(d_rp, rp);
                k::QsaCommitLayers qa;
                k::QsaCommitLayer& L = qa.layer[0];
                L.raw = d_raw + (size_t) slot_first[i] * ID;   // the segment's own rows, as commit_seg offsets
                L.tail_snap = s.snap;
                L.gamma = d_gamma;
                L.tail = s.tail;
                L.dead = s.dead;
                L.pooled = s.pooled;
                L.pooled_fp8 = s.bufs.pooled_fp8;
                L.block_pos = s.bpos;
                L.max_cells = (int) MCS;
                L.pooled_stride = (int) ID;
                qa.pos = d_pos;
                qa.rope_pos = d_rp;
                qa.rope_stride = 1;
                qa.epsilon = EPS;
                qa.pooled_fp8 = s.bufs.pooled_fp8 != nullptr;
                qa.n_layers = 1;
                qa.n_tok = slot_len[i];
                k::native_qsa_indexer_commit_layers(qa, S_, sc, cs);
            }
            ck(cudaStreamSynchronize(cs), "ref sync");
        };
        const size_t nrows = (size_t) (MCS / R + 2) * (size_t) ID;
        for (bool fp8 : {true, false}) {
            reseed();
            seg_drive(fp8);
            std::vector<std::vector<uint8_t>> a8(2);
            std::vector<std::vector<float>> ar(2), ad(2), at(2), as(2);
            std::vector<std::vector<int32_t>> ab(2);
            for (int i = 0; i < (int) NSLOT; ++i) {
                const Side& s = fp8 ? s8[i] : sf[i];
                a8[i] = fp8 ? down<uint8_t>(s.pooled8, nrows) : std::vector<uint8_t>{};
                ar[i] = down<float>(s.pooled, nrows);
                ad[i] = down<float>(s.dead, (size_t) ID);
                at[i] = down<float>(s.tail, (size_t) TS);
                as[i] = down<float>(s.snap, (size_t) TS);
                ab[i] = down<int32_t>(s.bpos, 1);
            }
            reseed();
            layers_ref(fp8);
            long long bad = 0;
            for (int i = 0; i < (int) NSLOT; ++i) {
                const Side& s = fp8 ? s8[i] : sf[i];
                bad += ndiff(ad[i], down<float>(s.dead, (size_t) ID)) + ndiff(at[i], down<float>(s.tail, (size_t) TS)) +
                       ndiff(as[i], down<float>(s.snap, (size_t) TS)) + ndiff(ab[i], down<int32_t>(s.bpos, 1));
                if (fp8) {
                    bad += ndiff(a8[i], down<uint8_t>(s.pooled8, nrows));
                    for (float f : ar[i]) bad += f != kF32Canary;   // the fp32 rows the writer must never touch
                } else {
                    bad += ndiff(ar[i], down<float>(s.pooled, nrows));
                }
                if (fp8)   // the guard row past the engine's layout stays canary (a stray write would land there)
                    for (uint8_t c : down<uint8_t>(s.pooled8 + nrows, (size_t) ID)) bad += c != kU8Canary;
                else
                    for (float f : down<float>(s.pooled + nrows, (size_t) ID)) bad += f != kF32Canary;
            }
            if (fp8) {   // and the fp8 seg bytes against the fp32 seg run, coded by the host oracle
                reseed();
                seg_drive(false);
                for (int i = 0; i < (int) NSLOT; ++i) {
                    const std::vector<float> rows = down<float>(sf[i].pooled, nrows);
                    const std::vector<uint8_t> want = expect8(rows);
                    for (size_t j = 0; j < want.size(); ++j) bad += a8[i][j] != want[j];
                }
            }
            char label[96];
            std::snprintf(label, sizeof label, "commit_seg slot bytes %s: vs commit_layers per slot%s",
                          fp8 ? "fp8" : "fp32", fp8 ? " + oracle" : "");
            require(label, bad == 0, std::to_string(bad) + " bytes/words differ");
        }
        free_side(s8[0]);
        free_side(s8[1]);
        free_side(sf[0]);
        free_side(sf[1]);
    }

    // ============ 5. the fused verify post's indexer block (qsa_dec_kv_post, part = 2) =======================
    std::printf("\n-- qsa_dec_kv_post part=2 (indexer_append_row): fp8 bytes vs the oracle and the native appends\n");
    {
        const int64_t MC5 = 256;
        Side f8 = make_side(MC5, ID, true), ff = make_side(MC5, ID, false), n8 = make_side(MC5, ID, true);
        seed_side(f8, tail_h, dead_h);
        seed_side(ff, tail_h, dead_h);
        seed_side(n8, tail_h, dead_h);
        const std::vector<int> ns = {1, 3, 2, 4, 1, 1, 5, 8, 7, 2, 6, 3, 1, 4, 8, 2, 2, 3};
        const auto fused_args = [&](const Side& s, int len, bool with_off, int pos_stride = 1) {
            k::QsaDecKvPost a;
            a.pos_k = with_off ? d_rp : nullptr;      // the rows' rotary positions: [len][1] at stride 1, or the
                                                      // engine's own [len][n_kv] table via pos_stride 0
            a.pos_stride = pos_stride;
            a.steps = d_steps;                        // each row's cell at kStepPos
            a.idx_raw = d_raw;
            a.idx_k_norm = d_gamma;
            a.tail = s.tail;
            a.dead = s.dead;
            a.pooled = s.pooled;
            a.pooled_fp8 = s.bufs.pooled_fp8;
            a.pooled_stride = (int) ID;
            a.block_pos = s.bpos;
            a.tail_snap = s.snap;                     // non-null: the pre-window tail snapshot, fp32
            a.max_cells = (int) MC5;
            a.eps = EPS;
            a.part = 2;                               // the indexer block alone: no K/V buffers are touched
            (void) len;
            return a;
        };
        int64_t p = 0;
        long long bad = 0;
        int windows = 0;
        for (int rep = 0; rep < 2; ++rep) {
            const int off = rep % 2 ? 37 : 0;
            for (int n : ns) {
                if (p + n >= MC5) break;
                const std::vector<float> raws = randvec(rng, (size_t) n * ID, 2.0f);
                up(d_raw, raws);
                std::vector<int32_t> stp((size_t) n * k::kStepCount, 0), rp((size_t) n);
                for (int t = 0; t < n; ++t) {
                    stp[(size_t) t * k::kStepCount + k::kStepPos] = (int32_t) p + t;
                    rp[(size_t) t] = (int32_t) p + t + off;
                }
                up(d_steps, stp);
                up(d_rp, rp);
                k::qsa_dec_kv_post(fused_args(f8, n, off != 0), n, S_, sc, cs);      // indexer_append_row<,true>
                k::qsa_dec_kv_post(fused_args(ff, n, off != 0), n, S_, sc, cs);      // <,false>: the oracle rows
                ck(cudaMemcpyAsync(n8.snap, n8.tail, (size_t) TS * 4, cudaMemcpyDeviceToDevice, cs), "ref snap");
                for (int t = 0; t < n; ++t)   // the separate path the window ran before the fusion
                    k::native_qsa_indexer_append(d_raw + (size_t) t * ID, d_steps + (size_t) t * k::kStepCount,
                                                 0, d_gamma, EPS, n8.bufs, S_, MC5, sc, cs,
                                                 off != 0 ? d_rp + t : nullptr);
                ck(cudaStreamSynchronize(cs), "sync");
                const size_t nrows = (size_t) (MC5 / R + 2) * (size_t) ID;
                const std::vector<uint8_t> codes = down<uint8_t>(f8.pooled8, nrows);
                const std::vector<float> rows = down<float>(ff.pooled, nrows);
                const std::vector<uint8_t> ref = down<uint8_t>(n8.pooled8, nrows);
                const std::vector<uint8_t> want = expect8(rows);
                for (size_t i = 0; i < want.size(); ++i) bad += codes[i] != want[i];
                bad += ndiff(codes, ref);
                bad += ndiff(down<float>(f8.dead, (size_t) ID), down<float>(ff.dead, (size_t) ID)) +
                       ndiff(down<float>(f8.tail, (size_t) TS), down<float>(ff.tail, (size_t) TS)) +
                       ndiff(down<float>(f8.tail, (size_t) TS), down<float>(n8.tail, (size_t) TS)) +
                       ndiff(down<float>(f8.dead, (size_t) ID), down<float>(n8.dead, (size_t) ID)) +
                       ndiff(down<float>(f8.snap, (size_t) TS), down<float>(ff.snap, (size_t) TS)) +
                       ndiff(down<float>(f8.snap, (size_t) TS), down<float>(n8.snap, (size_t) TS)) +
                       ndiff(down<int32_t>(f8.bpos, 1), down<int32_t>(ff.bpos, 1)) +
                       ndiff(down<int32_t>(f8.bpos, 1), down<int32_t>(n8.bpos, 1));
                p += n;
                ++windows;
            }
        }
        require("fused post: 36 windows (spare at 0, every phase, offsets) vs oracle and native", bad == 0 && windows == 36,
                std::to_string(bad) + " bytes/words wrong, " + std::to_string(windows) + " windows");

        // one window on the engine's own pos_stride = 0: kv_post_args() leaves it defaulted and the kernel
        // resolves the [n][n_kv] table's stride as n_kv (2 here), reading column 0
        {
            const int n = 3;
            const int off = 11;
            const std::vector<float> raws = randvec(rng, (size_t) n * ID, 2.0f);
            up(d_raw, raws);
            std::vector<int32_t> stp((size_t) n * k::kStepCount, 0), rp((size_t) n * 2);
            for (int t = 0; t < n; ++t) {
                stp[(size_t) t * k::kStepCount + k::kStepPos] = (int32_t) p + t;
                rp[(size_t) 2 * t] = rp[(size_t) 2 * t + 1] = (int32_t) p + t + off;
            }
            up(d_steps, stp);
            up(d_rp, rp);
            k::qsa_dec_kv_post(fused_args(f8, n, true, 0), n, S_, sc, cs);
            k::qsa_dec_kv_post(fused_args(ff, n, true, 0), n, S_, sc, cs);
            ck(cudaMemcpyAsync(n8.snap, n8.tail, (size_t) TS * 4, cudaMemcpyDeviceToDevice, cs), "ref snap");
            for (int t = 0; t < n; ++t)
                k::native_qsa_indexer_append(d_raw + (size_t) t * ID, d_steps + (size_t) t * k::kStepCount,
                                             0, d_gamma, EPS, n8.bufs, S_, MC5, sc, cs, d_rp + 2 * t);
            ck(cudaStreamSynchronize(cs), "stride0 sync");
            const size_t nrows5 = (size_t) (MC5 / R + 2) * (size_t) ID;
            const std::vector<uint8_t> codes = down<uint8_t>(f8.pooled8, nrows5);
            const std::vector<float> rows = down<float>(ff.pooled, nrows5);
            const std::vector<uint8_t> ref = down<uint8_t>(n8.pooled8, nrows5);
            long long bad0 = ndiff(codes, expect8(rows)) + ndiff(codes, ref) +
                             ndiff(down<float>(f8.tail, (size_t) TS), down<float>(ff.tail, (size_t) TS)) +
                             ndiff(down<float>(f8.tail, (size_t) TS), down<float>(n8.tail, (size_t) TS)) +
                             ndiff(down<float>(f8.dead, (size_t) ID), down<float>(ff.dead, (size_t) ID)) +
                             ndiff(down<float>(f8.dead, (size_t) ID), down<float>(n8.dead, (size_t) ID)) +
                             ndiff(down<int32_t>(f8.bpos, 1), down<int32_t>(ff.bpos, 1)) +
                             ndiff(down<int32_t>(f8.bpos, 1), down<int32_t>(n8.bpos, 1));
            require("fused post: a pos_stride = 0 window (the engine's [n][n_kv] fallback) agrees", bad0 == 0,
                    std::to_string(bad0) + " bytes/words wrong");
        }
        {   // the fp8 sides' fp32 rows never moved, and the guard row past the engine's layout is untouched
            long long bad1 = 0;
            for (const Side* s : {&f8, &n8}) {
                for (float f : down<float>(s->pooled, s->prows * (size_t) s->ps)) bad1 += f != kF32Canary;
                for (uint8_t c : down<uint8_t>(s->pooled8 + (size_t) (MC5 / R + 2) * ID, (size_t) ID))
                    bad1 += c != kU8Canary;
            }
            require("fused post: the fp8 sides' fp32 rows and the guard row stayed canary", bad1 == 0,
                    std::to_string(bad1) + " words/bytes moved");
        }
        free_side(f8);
        free_side(ff);
        free_side(n8);
    }

    // ============ 6. the restores' recode: native_qsa_indexer_spare_codes ===================================
    std::printf("\n-- native_qsa_indexer_spare_codes: fp32 dead in, coded spare row out\n");
    {
        // (a) a dead row the appends themselves produced
        const RunOut src = run_pair("spare_codes source run (cells 0..3)", MC1, ID, tail_h, dead_h,
                                    seq(iota32(4), 100, randvec(rng, 4 * (size_t) ID, 2.0f), 0, MC1), cs);
        float* d_dead = dalloc<float>((size_t) ID);
        uint8_t* d_row = dalloc<uint8_t>((size_t) ID);
        up(d_dead, src.dead);
        k::native_qsa_indexer_spare_codes(d_dead, d_row, ID, cs);
        ck(cudaStreamSynchronize(cs), "spare sync");
        const auto got = down<uint8_t>(d_row, (size_t) ID);
        long long bad = 0;
        for (int d = 0; d < ID; ++d) bad += got[(size_t) d] != code8(src.dead[(size_t) d]);
        require("spare_codes: the appended run's dead row codes bitwise", bad == 0,
                std::to_string(bad) + " of " + std::to_string(ID) + " wrong");

        // (b) the crafted edge values, including a one-element row
        const std::vector<float> ev = edge_values();
        up(d_dead, ev);
        k::native_qsa_indexer_spare_codes(d_dead, d_row, (int64_t) ev.size(), cs);
        ck(cudaStreamSynchronize(cs), "spare sync");
        const auto got2 = down<uint8_t>(d_row, ev.size());
        bad = 0;
        long long searched = 0;
        for (size_t i = 0; i < ev.size(); ++i) {
            bad += got2[i] != code8(ev[i]);
            if (i < 16) {   // the fast oracle against the codebook search (kv_nvfp4_parity's own check, re-run here)
                const uint32_t m = nvfp4::e4m3_magnitude_code(ev[i]);
                searched += m != nvfp4::e4m3_magnitude_code_by_search(ev[i]);
            }
        }
        require("spare_codes: the E4M3 edge values code bitwise", bad == 0,
                std::to_string(bad) + " of " + std::to_string(ev.size()) + " wrong");
        require("spare_codes: the oracle matches the codebook search", searched == 0,
                std::to_string(searched) + " search disagreements");
        int spe = 0;
        for (size_t i = 0; i < ev.size(); ++i) spe += got2[i] == 0x7e || got2[i] == 0xfe || got2[i] == 0x80;
        require("spare_codes: saturation and -0 really reached", spe >= 4, "edge codes absent");
        const std::vector<float> lone = {-448.0f};
        up(d_dead, lone);
        k::native_qsa_indexer_spare_codes(d_dead, d_row, 1, cs);
        ck(cudaStreamSynchronize(cs), "spare sync");
        require("spare_codes: a one-element row codes bitwise", down<uint8_t>(d_row, 1)[0] == 0xfe, "code differs");
        cudaFree(d_dead);
        cudaFree(d_row);
    }

    // ============ 7. the write -> read loop: score the written bytes ========================================
    std::printf("\n-- the written bytes through the FP8 scorer (qsa_block_scores ..., pooled_fp8)\n");
    {
        const int64_t MC7 = 64;
        for (int64_t ps : {ID, 2 * ID}) {
            const std::vector<float> raws = randvec(rng, 8 * (size_t) ID, 2.0f);
            const RunOut o = run_pair("read-back source run (cells 0..7)", MC7, ps, tail_h, dead_h,
                                      seq(iota32(8), 100, raws, 0, MC7), cs);
            const size_t rn = o.codes.size();            // the run's full region: the engine's rows + the guard row
            uint8_t* d_wr = dalloc<uint8_t>(rn);         // the writer's bytes
            uint8_t* d_or = dalloc<uint8_t>(rn);         // the oracle's bytes
            float* d_rec = dalloc<float>(rn);            // FP32 rows of the oracle bytes, decoded
            float* d_dead7 = dalloc<float>((size_t) ID);
            up(d_wr, o.codes);
            up(d_or, o.oracle);
            {
                std::vector<float> rec(rn, 0.0f);
                for (size_t i = 0; i < o.oracle.size(); ++i) rec[i] = decode8(o.oracle[i]);
                up(d_rec, rec);
            }
            up(d_dead7, o.dead);
            float* d_q = dalloc<float>(2 * (size_t) S_.idx_n_head * ID);
            up(d_q, randvec(rng, 2 * (size_t) S_.idx_n_head * ID, 1.0f));
            int32_t* d_st7 = dalloc<int32_t>(2 * k::kStepCount);
            const int32_t maxb = (int32_t) (MC7 / R + 2);   // the engine's max_blocks: the pooled rows themselves
            float* d_a = dalloc<float>(2 * (size_t) maxb);
            float* d_b = dalloc<float>(2 * (size_t) maxb);
            float* d_c = dalloc<float>(2 * (size_t) maxb);
            for (int cfg = 0; cfg < 3; ++cfg) {
                // cfg 0: rows 0..1 coded + dead as the spare; cfg 1: n_bid one past the coded rows, so the reader
                // decodes the written spare row as a regular block b < n_bid (the engine itself takes block n_bid
                // from the fp32 dead key, which cfg 0 already covers); cfg 2: the rg decode entry
                const int32_t nkv = cfg == 1 ? 3 * R : 2 * R;
                const int32_t nbid = cfg == 1 ? 3 : 2;
                const int nq = cfg == 2 ? 2 : 1;
                const int64_t active = cfg == 2 ? -1 : nbid + 1;
                std::vector<int32_t> st((size_t) nq * k::kStepCount, 0);
                for (int i = 0; i < nq; ++i) {
                    st[(size_t) i * k::kStepCount + k::kStepNKv] = nkv;
                    st[(size_t) i * k::kStepCount + k::kStepNBid] = nbid;
                }
                up(d_st7, st);
                const auto read = [&](float* out, const void* fp8, const float* f32) {
                    k::qsa_block_scores(reinterpret_cast<const float*>(f32), ps, d_dead7, d_q, d_st7, nq, maxb, S_,
                                        out, cs, active, false, static_cast<const uint8_t*>(fp8));
                    ck(cudaStreamSynchronize(cs), "scores sync");
                };
                read(d_a, d_wr, nullptr);            // the FP8 reader over the DEVICE-WRITTEN bytes
                read(d_b, d_or, nullptr);            // the FP8 reader over the oracle bytes
                read(d_c, nullptr, d_rec);           // the FP32 reader over the decoded oracle values
                const auto va = down<float>(d_a, (size_t) nq * maxb), vb = down<float>(d_b, (size_t) nq * maxb),
                           vc = down<float>(d_c, (size_t) nq * maxb);
                long long d1 = ndiff(va, vb), d2 = ndiff(va, vc), nz = 0;
                for (const float v : va) nz += v != 0.0f;
                char label[128];
                std::snprintf(label, sizeof label, "read-back ps=%lld %s: writer bytes = oracle bytes = decoded fp32",
                              (long long) ps,
                              cfg == 0 ? "(blocks)" : cfg == 1 ? "(the spare row scored as a block)" : "(rg decode entry)");
                require(label, d1 == 0 && d2 == 0 && nz > 0,
                        "scores differ: " + std::to_string(d1) + "/" + std::to_string(d2) + ", nonzero " +
                        std::to_string(nz));
            }
            cudaFree(d_wr);
            cudaFree(d_or);
            cudaFree(d_rec);
            cudaFree(d_dead7);
            cudaFree(d_q);
            cudaFree(d_st7);
            cudaFree(d_a);
            cudaFree(d_b);
            cudaFree(d_c);
        }
    }

    cudaFree(d_raw);
    cudaFree(d_gamma);
    cudaFree(d_steps);
    cudaFree(d_pos);
    cudaFree(d_rp);
    ck(cudaStreamDestroy(cs), "stream done");
    std::printf("\nqsa_indexer_fp8_parity: %s\n", g_fail ? "FAIL" : "OK");
    return g_fail ? 1 : 0;
}
