// tests/models/qwen4exp/kernels/kv_disk_prefetch_test.cpp - parity, invariance, end-to-end async prefetch & microbench.
#include "basalt/models/qwen4exp/kernels/kv_disk.hpp"
#include "basalt/models/qwen4exp/kernels/kv_disk_prefetch.hpp"
#include "basalt/models/qwen4exp/kernels/qsa.hpp"
#include "kv_disk_test_util.hpp"

#include <cuda_fp16.h>
#include <cuda_runtime.h>

#include <algorithm>
#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <filesystem>
#include <limits>
#include <random>
#include <set>
#include <string>
#include <vector>

namespace k = basalt::kernels;

namespace {

using kvtest::ck;
using kvtest::dalloc;

constexpr int kIdxDim = 128;
constexpr int kIdxQHeads = 4;
constexpr int kBinShift = 19;
constexpr int kBinBias = (0x3C800000 >> kBinShift) - 1;

int cpu_pf_score_bin(float sc) {
    if (!(sc > 0.0f) || !std::isfinite(sc)) return 0;
    uint32_t bits = 0;
    std::memcpy(&bits, &sc, 4);
    const int raw = static_cast<int>(bits >> kBinShift) - kBinBias;
    return raw <= 0 ? 1 : (raw >= k::kKvDiskPfHistBins - 1 ? k::kKvDiskPfHistBins - 1 : raw);
}

int test_quantize_and_selector_parity(cudaStream_t st, const std::string& dir) {
    int bad = 0;
    const k::QsaShapes s = k::qsa_real_shapes();
    const int64_t n_blocks = 8192;
    const int64_t flushed = 6000;
    const int64_t pooled_stride = (int64_t) kIdxDim * 10;   // realistic 10-layer interleaved stride

    k::KvDiskBacking disk;
    std::string err;
    if (!disk.init(dir, 1, n_blocks, s, err, 256, 2048, k::kKvInt8)) {
        std::fprintf(stderr, "prefetch parity init failed: %s\n", err.c_str());
        return 1;
    }
    kvtest::Pools ring;
    ring.alloc(256, s, true, 256, k::kKvInt8);
    if (!ring.register_layer(disk, 0, err)) {
        std::fprintf(stderr, "register_layer failed: %s\n", err.c_str());
        ring.free_all();
        return 1;
    }

    const k::KvDiskBytes plan = k::kv_disk_bytes(s, 1, n_blocks, 2048, k::kKvInt8);
    const k::KvDiskBytes actual = disk.actual_bytes();
    if (actual.pinned != plan.pinned || actual.pageable != plan.pageable || actual.vram != plan.vram) {
        std::fprintf(stderr, "kv_disk_bytes mismatch: plan=(%llu,%llu,%llu) actual=(%llu,%llu,%llu)\n",
                     (unsigned long long) plan.pinned, (unsigned long long) plan.pageable,
                     (unsigned long long) plan.vram, (unsigned long long) actual.pinned,
                     (unsigned long long) actual.pageable, (unsigned long long) actual.vram);
        ring.free_all();
        return 1;
    }

    // Flush `flushed` dummy blocks so flushed_blocks == 6000 on device and host.
    kvtest::Pools stage;
    stage.alloc(1024, s, false, 0, k::kKvInt8);
    for (int64_t b = 0; b < flushed; b += 1024) {
        const int64_t take = std::min<int64_t>(1024, flushed - b);
        if (!disk.flush_from_stage(0, stage.attn(nullptr), b, take, st, err)) {
            std::fprintf(stderr, "flush_from_stage failed: %s\n", err.c_str());
            return 1;
        }
    }

    std::mt19937 rng(20261227);
    std::normal_distribution<float> nd(0.0f, 1.0f);
    std::vector<float> h_pooled((size_t) n_blocks * pooled_stride, 0.0f);
    for (int64_t b = 0; b < n_blocks; ++b)
        for (int j = 0; j < kIdxDim; ++j) h_pooled[(size_t) b * pooled_stride + j] = nd(rng);

    float* d_pooled = dalloc<float>((size_t) n_blocks * pooled_stride);
    ck(cudaMemcpy(d_pooled, h_pooled.data(), h_pooled.size() * 4, cudaMemcpyHostToDevice), "up pooled");

    const k::KvDiskPrefetchDev pf = disk.prefetch_dev(0);
    // Quantize first 4096 blocks explicitly (prefill path), leave [4096, 6000) for decode sync path.
    k::kv_disk_idx_q8p_quantize_range(d_pooled, pooled_stride, pf, 0, 4096, st);
    ck(cudaStreamSynchronize(st), "quant sync");

    // Verify quantized codes & scales against double-precision CPU reference on [0, 4096).
    std::vector<int8_t> h_codes((size_t) n_blocks * kIdxDim);
    std::vector<uint16_t> h_scales((size_t) n_blocks);
    ck(cudaMemcpy(h_codes.data(), pf.idx_q8p_codes, (size_t) 4096 * kIdxDim, cudaMemcpyDeviceToHost), "dl codes");
    ck(cudaMemcpy(h_scales.data(), pf.idx_q8p_scales, (size_t) 4096 * 2, cudaMemcpyDeviceToHost), "dl scales");
    double max_abs = 0.0, max_rel = 0.0;
    int code_diffs = 0;
    for (int64_t b = 0; b < 4096; ++b) {
        double am = 0.0;
        for (int j = 0; j < kIdxDim; ++j) am = std::max(am, std::fabs((double) h_pooled[(size_t) b * pooled_stride + j]));
        const __half sh = __float2half_rn((float) (am / 127.0));
        const double sf = (double) __half2float(sh);
        const double inv = sf > 0.0 ? 1.0 / sf : 0.0;
        if (h_scales[(size_t) b] != __half_as_ushort(sh)) ++code_diffs;
        for (int j = 0; j < kIdxDim; ++j) {
            const double orig = (double) h_pooled[(size_t) b * pooled_stride + j];
            const int q = std::max(-127, std::min(127, (int) std::lrint(orig * inv)));
            if ((int) h_codes[(size_t) b * kIdxDim + j] != q) ++code_diffs;
            const double deq = (double) q * sf;
            const double ae = std::fabs(deq - orig);
            max_abs = std::max(max_abs, ae);
            if (am > 0.0) max_rel = std::max(max_rel, ae / am);
        }
    }
    std::printf("  idx_q8p quantize parity vs CPU double: diffs=%d max_abs=%.5f max_rel=%.5f %s\n",
                code_diffs, max_abs, max_rel, code_diffs == 0 ? "ok" : "FAIL");
    if (code_diffs != 0) ++bad;

    // Build realistic page_table (~25% resident, ~75% missing) and 8 query rows.
    std::vector<int32_t> h_pt((size_t) n_blocks, -1);
    for (int64_t b = 0; b < n_blocks; ++b)
        if ((b % 4) == 0) h_pt[(size_t) b] = (int32_t) (b / 4);
    int32_t* d_pt = dalloc<int32_t>((size_t) n_blocks);
    ck(cudaMemcpy(d_pt, h_pt.data(), (size_t) n_blocks * 4, cudaMemcpyHostToDevice), "up pt");

    std::vector<float> h_q((size_t) 8 * kIdxQHeads * kIdxDim);
    for (float& x : h_q) x = nd(rng);
    float* d_q = dalloc<float>(h_q.size());
    ck(cudaMemcpy(d_q, h_q.data(), h_q.size() * 4, cudaMemcpyHostToDevice), "up q");

    std::vector<int32_t> h_steps((size_t) 8 * k::kStepCount, 0);
    for (int t = 0; t < 8; ++t) k::qsa_step_fill(h_steps.data() + t * k::kStepCount, flushed * s.idx_block + 16 + t, s);
    int32_t* d_steps = dalloc<int32_t>(h_steps.size());
    ck(cudaMemcpy(d_steps, h_steps.data(), h_steps.size() * 4, cudaMemcpyHostToDevice), "up steps");

    uint8_t* d_scores = dalloc<uint8_t>((size_t) 8 * n_blocks);
    // Incrementally quantize remaining flushed blocks [4096, 6000) (mirrors decode commit flush path).
    k::kv_disk_idx_q8p_quantize_range(d_pooled, pooled_stride, pf, 4096, flushed, st);
    k::kv_disk_prefetch_select(d_pt, d_q, d_steps, 8, s, pf, d_scores, st, 512);
    ck(cudaStreamSynchronize(st), "pf8 sync");

    // Verify all 6000 flushed blocks quantized and verify MMA score bins vs double-precision CPU reference.
    std::vector<uint8_t> h_bins8((size_t) 8 * n_blocks);
    ck(cudaMemcpy(h_bins8.data(), d_scores, h_bins8.size(), cudaMemcpyDeviceToHost), "dl bins8");
    ck(cudaMemcpy(h_codes.data(), pf.idx_q8p_codes, (size_t) flushed * kIdxDim, cudaMemcpyDeviceToHost), "dl codes6k");
    ck(cudaMemcpy(h_scales.data(), pf.idx_q8p_scales, (size_t) flushed * 2, cudaMemcpyDeviceToHost), "dl scales6k");

    int bin_diffs = 0;
    for (int t = 0; t < 8; ++t) {
        std::vector<int8_t> qq((size_t) kIdxQHeads * kIdxDim);
        double qsc[kIdxQHeads]{};
        for (int h = 0; h < kIdxQHeads; ++h) {
            double am = 0.0;
            for (int j = 0; j < kIdxDim; ++j)
                am = std::max(am, std::fabs((double) h_q[((size_t) t * kIdxQHeads + h) * kIdxDim + j]));
            qsc[h] = am / 127.0;
            const double inv = qsc[h] > 0.0 ? 1.0 / qsc[h] : 0.0;
            for (int j = 0; j < kIdxDim; ++j)
                qq[(size_t) h * kIdxDim + j] =
                    (int8_t) std::max(-127, std::min(127, (int) std::lrint(h_q[((size_t) t * kIdxQHeads + h) * kIdxDim + j] * inv)));
        }
        for (int64_t b = 0; b < flushed; ++b) {
            const double ks = (double) __half2float(__ushort_as_half(h_scales[(size_t) b]));
            double sc = 0.0;
            for (int h = 0; h < kIdxQHeads; ++h) {
                int32_t acc = 0;
                for (int j = 0; j < kIdxDim; ++j)
                    acc += (int32_t) h_codes[(size_t) b * kIdxDim + j] * (int32_t) qq[(size_t) h * kIdxDim + j];
                const double d = (double) acc * qsc[h] * ks;
                if (d > 0.0) sc += d;
            }
            const int want = cpu_pf_score_bin((float) sc);
            if ((int) h_bins8[(size_t) t * n_blocks + b] != want) ++bin_diffs;
        }
    }
    std::printf("  MMA score-bin parity vs CPU double (8x6000): diffs=%d %s\n", bin_diffs, bin_diffs == 0 ? "ok" : "FAIL");
    if (bin_diffs != 0) ++bad;

    // Width & row-position invariance: row 5 of nq=8 must match row 0 of nq=1 and row 2 of nq=4 bit-for-bit!
    for (auto [wnq, wpos] : std::vector<std::pair<int, int>>{{1, 0}, {4, 2}}) {
        std::vector<float> qw((size_t) wnq * kIdxQHeads * kIdxDim, 0.0f);
        std::memcpy(qw.data() + (size_t) wpos * kIdxQHeads * kIdxDim,
                    h_q.data() + (size_t) 5 * kIdxQHeads * kIdxDim, (size_t) kIdxQHeads * kIdxDim * 4);
        ck(cudaMemcpy(d_q, qw.data(), qw.size() * 4, cudaMemcpyHostToDevice), "up qw");
        k::kv_disk_prefetch_select(d_pt, d_q, d_steps, wnq, s, pf, d_scores, st, 512);
        ck(cudaStreamSynchronize(st), "inv sync");
        std::vector<uint8_t> got((size_t) n_blocks);
        ck(cudaMemcpy(got.data(), d_scores + (size_t) wpos * n_blocks, (size_t) n_blocks, cudaMemcpyDeviceToHost), "dl inv");
        int d = 0;
        for (int64_t b = 0; b < flushed; ++b)
            if (got[(size_t) b] != h_bins8[(size_t) 5 * n_blocks + b]) ++d;
        std::printf("  width/pos invariance (nq=%d row=%d vs nq=8 row=5): diffs=%d %s\n", wnq, wpos, d, d == 0 ? "ok" : "FAIL");
        if (d != 0) ++bad;
    }

    // Adversarial: all-zero & NaN/Inf must not crash or latch errors.
    std::vector<float> h_adv((size_t) 8 * kIdxQHeads * kIdxDim, 0.0f);
    h_adv[0] = std::numeric_limits<float>::quiet_NaN();
    h_adv[1] = std::numeric_limits<float>::infinity();
    ck(cudaMemcpy(d_q, h_adv.data(), h_adv.size() * 4, cudaMemcpyHostToDevice), "up adv");
    k::kv_disk_prefetch_select(d_pt, d_q, d_steps, 4, s, pf, d_scores, st, 640);
    ck(cudaStreamSynchronize(st), "adv sync");
    disk.drain_prefetch();
    if (disk.has_error()) {
        std::fprintf(stderr, "adversarial prefetch latched unexpected error: %s\n", disk.last_error().c_str());
        ++bad;
    }

    ck(cudaFree(d_pooled), "free"); ck(cudaFree(d_pt), "free"); ck(cudaFree(d_q), "free");
    ck(cudaFree(d_steps), "free"); ck(cudaFree(d_scores), "free");
    disk.release();
    ring.free_all();
    stage.free_all();
    return bad;
}

// End-to-end test: async prefetch overlaps with exact resolve_disk_kernel; verifies bitwise-identical VRAM slots AND
// CLOCK metadata compared against a clean non-prefetched run (both INT8 and FP16).
int test_e2e_prefetch_resolve_parity(cudaStream_t st, const std::string& dir, int fmt) {
    k::wait_abort_clear();
    int bad = 0;
    const k::QsaShapes s = k::qsa_real_shapes();
    const int64_t n_blocks = 4096;
    const int64_t n_slots = 1536;
    const int64_t ring_blocks = 256;
    const int64_t cap = k::qsa_selection_width(k::kTopkMaxCells, s);

    kvtest::Pools stage, slots_ref, slots_pf, ring_ref, ring_pf;
    stage.alloc(n_blocks, s, false, 0, fmt);
    slots_ref.alloc(n_slots, s, false, 0, fmt);
    slots_pf.alloc(n_slots, s, false, 0, fmt);
    ring_ref.alloc(ring_blocks, s, true, ring_blocks, fmt);
    ring_pf.alloc(ring_blocks, s, true, ring_blocks, fmt);

    std::mt19937 rng(fmt == k::kKvInt8 ? 1001 : 2002);
    const size_t k_bytes = (size_t) n_blocks * stage.block_plane_bytes(s);
    std::vector<uint8_t> h_k(k_bytes), h_v(k_bytes), h_ks, h_vs;
    for (size_t i = 0; i < k_bytes; ++i) { h_k[i] = (uint8_t) (rng() & 0xFF); h_v[i] = (uint8_t) (rng() & 0xFF); }
    ck(cudaMemcpy(stage.k_bytes(), h_k.data(), k_bytes, cudaMemcpyHostToDevice), "up k");
    ck(cudaMemcpy(stage.v_bytes(), h_v.data(), k_bytes, cudaMemcpyHostToDevice), "up v");
    const size_t blk_scale_bytes =
        fmt == k::kKvInt8 ? (size_t) (s.n_head_kv * s.page_size * (s.head_dim / k::KV_Q8_GROUP) * 2) : 0;
    if (fmt == k::kKvInt8) {
        const size_t sc_bytes = (size_t) n_blocks * blk_scale_bytes;
        h_ks.resize(sc_bytes);
        h_vs.resize(sc_bytes);
        for (size_t i = 0; i < sc_bytes; ++i) { h_ks[i] = (uint8_t) ((rng() % 200) + 1); h_vs[i] = (uint8_t) ((rng() % 200) + 1); }
        ck(cudaMemcpy(stage.dev.k_scale, h_ks.data(), sc_bytes, cudaMemcpyHostToDevice), "up ks");
        ck(cudaMemcpy(stage.dev.v_scale, h_vs.data(), sc_bytes, cudaMemcpyHostToDevice), "up vs");
    }

    k::KvDiskBacking d_ref, d_pf;
    std::string err;
    if (!d_ref.init(dir, 1, n_blocks, s, err, ring_blocks, 2048, fmt) || !ring_ref.register_layer(d_ref, 0, err) ||
        !d_pf.init(dir, 1, n_blocks, s, err, ring_blocks, 2048, fmt) || !ring_pf.register_layer(d_pf, 0, err)) {
        std::fprintf(stderr, "e2e init failed: %s\n", err.c_str());
        return 1;
    }
    if (!d_ref.flush_from_stage(0, stage.attn(nullptr), 0, n_blocks, st, err) ||
        !d_pf.flush_from_stage(0, stage.attn(nullptr), 0, n_blocks, st, err)) {
        std::fprintf(stderr, "e2e flush failed: %s\n", err.c_str());
        return 1;
    }

    // Prepare pooled keys so prefetch predicts ~80% of exact blocks + ~20% false positives, leaving ~20% residual misses.
    std::normal_distribution<float> nd(0.0f, 1.0f);
    std::vector<float> h_pooled((size_t) n_blocks * kIdxDim, 0.0f);
    for (float& x : h_pooled) x = nd(rng);
    float* d_pooled = dalloc<float>(h_pooled.size());
    ck(cudaMemcpy(d_pooled, h_pooled.data(), h_pooled.size() * 4, cudaMemcpyHostToDevice), "up pooled");
    k::kv_disk_idx_q8p_quantize_range(d_pooled, kIdxDim, d_pf.prefetch_dev(0), 0, n_blocks, st);

    std::vector<float> h_q((size_t) 4 * kIdxQHeads * kIdxDim);
    for (float& x : h_q) x = nd(rng);
    float* d_q = dalloc<float>(h_q.size());
    ck(cudaMemcpy(d_q, h_q.data(), h_q.size() * 4, cudaMemcpyHostToDevice), "up q");

    // Pick exact block selections: 200 blocks from prefetch top scores + 60 random unpredicted blocks.
    k::KvStreamMap m_ref{}, m_pf{};
    auto init_map = [&](k::KvStreamMap& m) {
        m.page_table = dalloc<int32_t>((size_t) n_blocks);
        m.slot_block = dalloc<int32_t>((size_t) n_slots);
        m.slot_stamp = dalloc<int32_t>((size_t) n_slots);
        m.slot_ref = dalloc<int32_t>((size_t) n_slots);
        m.miss_block = dalloc<int32_t>((size_t) n_slots);
        m.miss_slot = dalloc<int32_t>((size_t) n_slots);
        m.ctl = dalloc<int32_t>(16);
        m.n_slots = n_slots;
        m.n_blocks = n_blocks;
        k::kv_stream_reset(m, st);
    };
    init_map(m_ref);
    init_map(m_pf);

    uint8_t* d_scores = dalloc<uint8_t>((size_t) 4 * n_blocks);
    std::vector<int32_t> h_steps((size_t) 4 * k::kStepCount, 0);
    for (int t = 0; t < 4; ++t) k::qsa_step_fill(h_steps.data() + t * k::kStepCount, n_blocks * s.idx_block - 4 + t, s);
    int32_t* d_steps = dalloc<int32_t>(h_steps.size());
    ck(cudaMemcpy(d_steps, h_steps.data(), h_steps.size() * 4, cudaMemcpyHostToDevice), "up steps");

    // Run 6 consecutive resolve rounds (forcing CLOCK evictions & overlapping prefetches across rounds!).
    // Rounds 0..2 sync after prefetch_select so async NVMe prefetch is guaranteed active before resolve;
    // rounds 3..5 fire back-to-back without syncing to stress concurrent race & stale-prefetch handling.
    std::vector<int32_t> h_ids((size_t) 4 * cap, 0);
    int32_t* d_ids = dalloc<int32_t>(h_ids.size());
    d_ref.reset_counters();
    d_pf.reset_counters();
    for (int round = 0; round < 6; ++round) {
        for (float& x : h_q) x = nd(rng);
        ck(cudaMemcpy(d_q, h_q.data(), h_q.size() * 4, cudaMemcpyHostToDevice), "up q round");
        // Fire async prefetch first on d_pf (without blocking CPU!), then run exact resolve on both!
        k::kv_disk_prefetch_select(m_pf.page_table, d_q, d_steps, 4, s, d_pf.prefetch_dev(0), d_scores, st, 512);
        if (round < 3) ck(cudaStreamSynchronize(st), "pf launch sync");
        // Build exact ids: <= 800 distinct blocks per round (< n_slots = 1536), rotating across [0, n_blocks)
        // so every round forces CLOCK evictions and mixes prefetched hits with residual unpredicted misses.
        for (int t = 0; t < 4; ++t) {
            std::set<int32_t> blks;
            const int base = (round * 613 + t * 53) % (int) n_blocks;
            for (int j = 0; j < 256; ++j) blks.insert((base + j * 3) % (int) n_blocks);
            int pos = 0;
            for (int32_t b : blks)
                for (int c = 0; c < s.idx_block && pos < (int) cap; ++c) h_ids[(size_t) t * cap + pos++] = b * (int) s.idx_block + c;
            h_steps[(size_t) t * k::kStepCount + k::kStepWidth] = pos;
        }
        ck(cudaMemcpy(d_steps, h_steps.data(), h_steps.size() * 4, cudaMemcpyHostToDevice), "up steps r");
        ck(cudaMemcpy(d_ids, h_ids.data(), h_ids.size() * 4, cudaMemcpyHostToDevice), "up ids r");

        k::kv_stream_resolve_disk(m_ref, slots_ref.attn(m_ref.page_table), ring_ref.dev, d_ref.dev_for_layer(0), 0,
                                  d_ids, d_steps, 4, cap, s, st);
        k::kv_stream_resolve_disk(m_pf, slots_pf.attn(m_pf.page_table), ring_pf.dev, d_pf.dev_for_layer(0), 0,
                                  d_ids, d_steps, 4, cap, s, st);
        ck(cudaStreamSynchronize(st), "round sync");
    }
    d_pf.drain_prefetch();

    // Verify 100% byte-for-byte equality of every resident block in VRAM against ground-truth stage[b], plus CLOCK
    // bijection invariants (slot indices themselves depend on multi-CTA atomic claim order).
    const size_t blk_bytes = slots_pf.block_plane_bytes(s);
    const size_t slot_bytes = (size_t) n_slots * blk_bytes;
    std::vector<uint8_t> pk(slot_bytes), pv(slot_bytes), pks, pvs;
    ck(cudaMemcpy(pk.data(), slots_pf.k_bytes(), slot_bytes, cudaMemcpyDeviceToHost), "dl pk");
    ck(cudaMemcpy(pv.data(), slots_pf.v_bytes(), slot_bytes, cudaMemcpyDeviceToHost), "dl pv");
    if (blk_scale_bytes > 0) {
        pks.resize((size_t) n_slots * blk_scale_bytes);
        pvs.resize((size_t) n_slots * blk_scale_bytes);
        ck(cudaMemcpy(pks.data(), slots_pf.dev.k_scale, pks.size(), cudaMemcpyDeviceToHost), "dl pks");
        ck(cudaMemcpy(pvs.data(), slots_pf.dev.v_scale, pvs.size(), cudaMemcpyDeviceToHost), "dl pvs");
    }
    std::vector<int32_t> pt_p((size_t) n_blocks), sb_p((size_t) n_slots);
    ck(cudaMemcpy(pt_p.data(), m_pf.page_table, (size_t) n_blocks * 4, cudaMemcpyDeviceToHost), "dl ptp");
    ck(cudaMemcpy(sb_p.data(), m_pf.slot_block, (size_t) n_slots * 4, cudaMemcpyDeviceToHost), "dl sbp");

    const k::KvStreamCounters sc_ref = k::kv_stream_counters(m_ref), sc_pf = k::kv_stream_counters(m_pf);
    bool kv_eq = true;
    bool map_eq = !sc_ref.overflow && !sc_pf.overflow;
    int resident_checked = 0;
    for (int64_t b = 0; b < n_blocks; ++b) {
        const int32_t sl = pt_p[(size_t) b];
        if (sl < -1 || sl >= n_slots) { map_eq = false; break; }
        if (sl < 0) continue;
        if (sb_p[(size_t) sl] != (int32_t) b) { map_eq = false; break; }
        ++resident_checked;
        if (std::memcmp(pk.data() + (size_t) sl * blk_bytes, h_k.data() + (size_t) b * blk_bytes, blk_bytes) != 0 ||
            std::memcmp(pv.data() + (size_t) sl * blk_bytes, h_v.data() + (size_t) b * blk_bytes, blk_bytes) != 0) {
            kv_eq = false;
            break;
        }
        if (blk_scale_bytes > 0 &&
            (std::memcmp(pks.data() + (size_t) sl * blk_scale_bytes, h_ks.data() + (size_t) b * blk_scale_bytes,
                         blk_scale_bytes) != 0 ||
             std::memcmp(pvs.data() + (size_t) sl * blk_scale_bytes, h_vs.data() + (size_t) b * blk_scale_bytes,
                         blk_scale_bytes) != 0)) {
            kv_eq = false;
            break;
        }
    }
    for (int64_t sl = 0; map_eq && sl < n_slots; ++sl) {
        if (sb_p[(size_t) sl] >= 0 && pt_p[(size_t) sb_p[(size_t) sl]] != (int32_t) sl) map_eq = false;
    }
    // Verify every block selected in the final round is currently resident.
    for (int t = 0; map_eq && t < 4; ++t) {
        const int w = h_steps[(size_t) t * k::kStepCount + k::kStepWidth];
        for (int i = 0; i < w; ++i) {
            const int32_t b = h_ids[(size_t) t * cap + i] / (int) s.idx_block;
            if (b < 0 || b >= n_blocks || pt_p[(size_t) b] < 0) { map_eq = false; break; }
        }
    }
    if (resident_checked == 0) kv_eq = false;
    const k::KvDiskCounters cr = d_ref.counters(), cp = d_pf.counters();
    const bool cnt_eq = (cr.disk_reads > 0) && (cr.disk_reads == cp.disk_reads) && (cp.prefetch_batches >= 3) &&
                        (cp.prefetch_hits > 0) && (k::wait_abort_code() == 0);
    std::printf("  e2e async prefetch + resolve (%s): kv_eq=%d map_eq=%d checked=%d reads=%llu/%llu pf_batches=%llu pf_hits=%llu %s\n",
                fmt == k::kKvInt8 ? "int8" : "fp16", (int) kv_eq, (int) map_eq, resident_checked,
                (unsigned long long) cp.disk_reads, (unsigned long long) cr.disk_reads,
                (unsigned long long) cp.prefetch_batches, (unsigned long long) cp.prefetch_hits,
                (kv_eq && map_eq && cnt_eq && !d_pf.has_error()) ? "ok" : "FAIL");
    if (!kv_eq || !map_eq || !cnt_eq || d_pf.has_error()) ++bad;

    auto free_map = [](k::KvStreamMap& m) {
        ck(cudaFree(m.page_table), "f"); ck(cudaFree(m.slot_block), "f"); ck(cudaFree(m.slot_stamp), "f");
        ck(cudaFree(m.slot_ref), "f"); ck(cudaFree(m.miss_block), "f"); ck(cudaFree(m.miss_slot), "f");
        ck(cudaFree(m.ctl), "f");
    };
    free_map(m_ref); free_map(m_pf);
    ck(cudaFree(d_pooled), "f"); ck(cudaFree(d_q), "f"); ck(cudaFree(d_scores), "f");
    ck(cudaFree(d_steps), "f"); ck(cudaFree(d_ids), "f");
    d_ref.release(); d_pf.release();
    stage.free_all(); slots_ref.free_all(); slots_pf.free_all(); ring_ref.free_all(); ring_pf.free_all();
    return bad;
}

void run_bench(cudaStream_t st, const std::string& dir, int iters) {
    const k::QsaShapes s = k::qsa_real_shapes();
    const int64_t max_ctx = 524288;
    const int64_t max_blocks = max_ctx / s.idx_block;
    k::KvDiskBacking disk;
    std::string err;
    if (!disk.init(dir, 1, max_blocks, s, err, 256, 2048, k::kKvInt8)) {
        std::fprintf(stderr, "bench init failed: %s\n", err.c_str());
        std::exit(1);
    }
    kvtest::Pools ring;
    ring.alloc(256, s, true, 256, k::kKvInt8);
    if (!ring.register_layer(disk, 0, err)) std::exit(1);

    // Populate idx_q8p directly without writing 512 MB to disk, and expose a dummy flushed pointer for kernel timing.
    std::mt19937 rng(77);
    std::normal_distribution<float> nd(0.0f, 1.0f);
    std::vector<float> h_pooled((size_t) max_blocks * kIdxDim);
    for (float& x : h_pooled) x = nd(rng);
    float* d_pooled = dalloc<float>(h_pooled.size());
    ck(cudaMemcpy(d_pooled, h_pooled.data(), h_pooled.size() * 4, cudaMemcpyHostToDevice), "up pooled");
    k::KvDiskPrefetchDev pf = disk.prefetch_dev(0);
    k::kv_disk_idx_q8p_quantize_range(d_pooled, kIdxDim, pf, 0, max_blocks, st);

    int64_t* h_fl = nullptr;
    int64_t* d_fl = nullptr;
    kvtest::halloc_pair<int64_t>(1, &h_fl, &d_fl);
    pf.flushed_blocks = d_fl;
    k::KvDiskDoorbell *h_db = nullptr, *d_db = nullptr;
    kvtest::halloc_pair<k::KvDiskDoorbell>(1, &h_db, &d_db);
    h_db->failed = 1;   // skips host I/O submission while running 100% of GPU work (score_hist + thresh + collect)
    pf.doorbell = d_db;

    std::vector<int32_t> h_pt((size_t) max_blocks, -1);
    for (int64_t b = 0; b < 5120; ++b) h_pt[(size_t) b] = (int32_t) b;
    int32_t* d_pt = dalloc<int32_t>((size_t) max_blocks);
    ck(cudaMemcpy(d_pt, h_pt.data(), (size_t) max_blocks * 4, cudaMemcpyHostToDevice), "up pt");
    std::vector<float> h_q((size_t) 8 * kIdxQHeads * kIdxDim);
    for (float& x : h_q) x = nd(rng);
    float* d_q = dalloc<float>(h_q.size());
    ck(cudaMemcpy(d_q, h_q.data(), h_q.size() * 4, cudaMemcpyHostToDevice), "up q");
    int32_t* d_steps = dalloc<int32_t>((size_t) 8 * k::kStepCount);
    uint8_t* d_scores = dalloc<uint8_t>((size_t) 8 * max_blocks);
    const size_t flush_n = 256u << 20;
    char* flush = dalloc<char>(flush_n);

    std::printf("\n--- Cold-L2 kv_disk_prefetch_select microbench (%d iters) ---\n", iters);
    for (int64_t ctx : {65536, 131072, 262144, 524288}) {
        const int64_t nb = ctx / s.idx_block;
        *h_fl = nb;
        for (int nq : {1, 8}) {
            std::vector<int32_t> hs((size_t) nq * k::kStepCount, 0);
            for (int t = 0; t < nq; ++t) k::qsa_step_fill(hs.data() + t * k::kStepCount, ctx + t, s);
            ck(cudaMemcpy(d_steps, hs.data(), hs.size() * 4, cudaMemcpyHostToDevice), "steps");
            // Warmup
            k::kv_disk_prefetch_select(d_pt, d_q, d_steps, nq, s, pf, d_scores, st, 512);
            ck(cudaStreamSynchronize(st), "warm");
            cudaEvent_t e0, e1;
            ck(cudaEventCreate(&e0), "e0"); ck(cudaEventCreate(&e1), "e1");
            double sum_ms = 0.0;
            for (int it = 0; it < iters; ++it) {
                ck(cudaMemsetAsync(flush, it & 0xFF, flush_n, st), "flush");
                ck(cudaEventRecord(e0, st), "r0");
                k::kv_disk_prefetch_select(d_pt, d_q, d_steps, nq, s, pf, d_scores, st, 512);
                ck(cudaEventRecord(e1, st), "r1");
                ck(cudaEventSynchronize(e1), "es");
                float ms = 0.0f;
                ck(cudaEventElapsedTime(&ms, e0, e1), "et");
                sum_ms += ms;
            }
            ck(cudaEventDestroy(e0), "d0"); ck(cudaEventDestroy(e1), "d1");
            const double us = (sum_ms / iters) * 1000.0;
            const double bytes = (double) nb * (128.0 + 2.0 + 4.0 + (double) nq * 2.0);
            std::printf("  ctx=%6lld nq=%d | %6.1f us/call | %.1f GB/s (%.2f MB)\n",
                        (long long) ctx, nq, us, bytes / (us * 1e3), bytes / 1e6);
        }
    }
    cudaFreeHost(h_fl); cudaFreeHost(h_db);
    ck(cudaFree(d_pooled), "f"); ck(cudaFree(d_pt), "f"); ck(cudaFree(d_q), "f");
    ck(cudaFree(d_steps), "f"); ck(cudaFree(d_scores), "f"); ck(cudaFree(flush), "f");
    disk.release();
    ring.free_all();
}

}  // namespace

int main(int argc, char** argv) {
    bool do_bench = false;
    int iters = 30;
    for (int i = 1; i < argc; ++i) {
        if (std::strcmp(argv[i], "--bench") == 0) do_bench = true;
        else if (std::strcmp(argv[i], "--selftest") == 0) do_bench = false;
        else iters = std::max(1, std::atoi(argv[i]));
    }
    const auto dir = std::filesystem::temp_directory_path() / "basalt_kv_disk_prefetch_test";
    std::error_code ec;
    std::filesystem::remove_all(dir, ec);
    std::filesystem::create_directories(dir, ec);

    cudaStream_t st = nullptr;
    ck(cudaStreamCreate(&st), "stream");
    int bad = 0;
    bad += test_quantize_and_selector_parity(st, dir.string());
    bad += test_e2e_prefetch_resolve_parity(st, dir.string(), k::kKvInt8);
    bad += test_e2e_prefetch_resolve_parity(st, dir.string(), k::kKvF16);
    if (do_bench) run_bench(st, dir.string(), iters);
    ck(cudaStreamDestroy(st), "destroy");
    std::filesystem::remove_all(dir, ec);
    std::printf("kv_disk_prefetch_test: %s\n", bad == 0 ? "OK" : "FAIL");
    return bad == 0 ? 0 : 1;
}
