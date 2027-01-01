// tests/models/qwen4exp/kernels/dec_commit_parity.cpp - DEC_COMMIT's two launches against the commit graph's per-layer calls.
//
//     build/dec_commit_parity [--bench | --finisher [--bench] | --lazy [--bench] | --loop]
//
// GDN: gdn_commit_layers against gdn_conv_commit + gdn_step_norm_multi (state-only commit) per layer; QSA:
// native_qsa_indexer_commit_layers against the tail restore + n_tok native_qsa_indexer_append calls per layer, also
// with the window's rotary positions offset from the cells (an image prompt).
// Every state, conv history and indexer buffer must match bit for bit for n_keep = 0..7 at the model's geometry.
// Inputs random normal.  --bench: both as CUDA graphs over a window's layers (36 GDN, 12 QSA), in microseconds; the
// grid-stride GDN form per block count, alone and beside a chain of small copies on another stream.
// --finisher: the commit with its items claimed from a counter (begin kernel, indexer + PLE commits, GDN kernel on one
// stream) against the per-layer calls, with the finisher (the first node of the next window) on another stream before,
// during and after it: what the finisher's stream sees when it returns - every GDN state, conv history, indexer buffer
// and PLE history - must match bit for bit, for n_keep 1..8, over 200 epochs of both counter sets, and with nothing
// pending it touches nothing.  With --bench: the finisher's cost with nothing pending and its drain of what is left.
// --loop: the looped adapter's commit (basalt/models/qwen4exp/loop_hooks.hpp) for T = 2..4 passes: one gdn_commit_layers launch
// over the 36 + 12 (T - 1) GDN slots and the 12 + 4 (T - 1) QSA slots in launches of kQsaCommitMaxLayers, against the
// per-layer calls, bit for bit, for n_keep 0, 3 and 8.
// --lazy: gdn_commit_lazy against the commit kernel (bit for bit) and a CPU reference (within rounding), for n_keep 1..8:
// one launch owing every layer, one launch per layer with and without further items, a stop word turned mid-launch, two
// epochs in a row, nothing owed before the first epoch or after an epoch is done, the commit changing form between
// epochs (every layer in the commit kernel, or the first there and the rest lazy; settled in between), and the
// read-ahead (waiting for the pool or the peers, never waiting, every entry on CUDA0, the combine not started: the
// launches end without the word turning, the wait for it bounded).  With --bench: its throughput
// against the commit kernel, the cost of a launch with nothing owed and the read-ahead's rate.
#include "dec_commit_parity.hpp"
#include "basalt/models/qwen4exp/kernels/kv_q4.hpp"

using namespace dec_commit_parity_test;

namespace dec_commit_parity_test {

// Build a bytewise reference for each row the normal commit or a logprob request can read.
// The two KV cells straddle different pages. Reverse the mapping to exercise both translations.
bool compact_parity_mode(cudaStream_t s, bool measure, bool nvfp4) {
    ForkRows p{};
    p.layers = 30; p.qsa = 10; p.mt = 8;
    p.first = 29; p.from = 7; p.to = 2;
    p.channels = 8192; p.heads = 32; p.index_dim = 128;
    p.history_dim = 9 * 8192; p.tap_dim = 5 * 2048; p.dim = 2048; p.vocab = 248320;
    p.page = 4; p.kv_heads = 2; p.width = 256;
    p.nvfp4_row_bytes = nvfp4 ? (int) kv_q4_bytes_per_head(p.width) : 0;
    const int pages = 16;
    std::vector<int32_t> map(pages);
    for (int i = 0; i < pages; ++i) map[i] = pages - 1 - i;
    int32_t* table = nullptr;
    CK(cudaMalloc(&table, map.size() * sizeof(int32_t)));
    CK(cudaMemcpy(table, map.data(), map.size() * sizeof(int32_t), cudaMemcpyHostToDevice));

    struct Rows { void* dev; std::vector<uint8_t> expected; };
    std::vector<Rows> rows;
    std::mt19937 rng(nvfp4 ? 131 : 129);
    size_t moved = 0;
    auto fill = [&](auto*& ptr, int width, int count = 1, bool kv = false) {
        const size_t bytes = width * sizeof(*ptr);
        const int size = kv ? pages * p.page * p.kv_heads : p.mt * count;
        CK(cudaMalloc(&ptr, size * bytes));
        rows.push_back({ptr, std::vector<uint8_t>(size * bytes)});
        auto& data = rows.back().expected;
        for (auto& v : data) v = (uint8_t) rng();
        CK(cudaMemcpy(ptr, data.data(), data.size(), cudaMemcpyHostToDevice));
        for (int i = 0; i < count; ++i) {
            auto at = [&](int t) {
                const int cell = p.first + t;
                const int row = kv ? (map[cell / p.page] * p.kv_heads + i) * p.page + cell % p.page : i * p.mt + t;
                return data.data() + row * bytes;
            };
            std::memcpy(at(p.to), at(p.from), bytes);
            moved += bytes;
        }
    };
    fill(p.h, p.channels, p.layers); fill(p.qkv, p.channels, p.layers);
    fill(p.gate, p.heads, p.layers); fill(p.beta, p.heads, p.layers);
    fill(p.index, p.index_dim, p.qsa); fill(p.history, p.history_dim);
    fill(p.taps, p.tap_dim); fill(p.mixed, p.dim); fill(p.logits, p.vocab);
    for (int i = 0; i < p.qsa; ++i) {
        auto& r = p.pool[i];
        r.table = table;
        if (nvfp4) {
            fill(r.k4, p.nvfp4_row_bytes, p.kv_heads, true);
            fill(r.v4, p.nvfp4_row_bytes, p.kv_heads, true);
        } else {
            fill(r.k, p.width, p.kv_heads, true); fill(r.v, p.width, p.kv_heads, true);
            fill(r.ks, p.width / 64, p.kv_heads, true); fill(r.vs, p.width / 64, p.kv_heads, true);
        }
    }
    CK(cudaDeviceSynchronize());
    compact_fork(p, s);
    CK(cudaStreamSynchronize(s));
    int bad = 0;
    for (const auto& r : rows) bad += host(r.dev, r.expected.size()) != r.expected;
    std::printf("compact_fork (%s): %d of %zu buffers differ from the host copy\n", nvfp4 ? "nvfp4" : "int8", bad, rows.size());
    if (measure) {
        cudaEvent_t b, e;
        CK(cudaEventCreate(&b)); CK(cudaEventCreate(&e));
        CK(cudaEventRecord(b, s));
        for (int i = 0; i < 256; ++i) compact_fork(p, s);
        CK(cudaEventRecord(e, s)); CK(cudaEventSynchronize(e));
        float ms = 0;
        CK(cudaEventElapsedTime(&ms, b, e));
        std::printf("compact_fork (%s) hot: %.2f us, %.1f GB/s\n", nvfp4 ? "nvfp4" : "int8", ms * 1000 / 256, 2.0 * moved * 256 / (ms * 1e6));
        CK(cudaEventDestroy(b)); CK(cudaEventDestroy(e));
    }
    for (const auto& r : rows) CK(cudaFree(r.dev));
    CK(cudaFree(table));
    return bad == 0;
}

bool compact_parity(cudaStream_t s, bool measure) {
    return compact_parity_mode(s, measure, false) && compact_parity_mode(s, measure, true);
}

bool parity(cudaStream_t s) {
    std::mt19937 rng(7);
    int32_t* commit = nullptr;
    CK(cudaMalloc(&commit, (2 + MT) * 4));
    int32_t* rope = nullptr;   // the window's K rotary positions: the cells plus an image prompt's offset
    CK(cudaMalloc(&rope, MT * 4));
    Gdn g = make_gdn(rng, 3);
    Qsa q = make_qsa(rng, 3, commit + 2);
    const auto q0 = qsa_snapshot(q);
    bool ok = true, offset_moves = false;
    for (int n_keep = 0; n_keep <= MT; ++n_keep)
        for (int p0 : {0, 1, 5, 6, 1001}) {
            set_commit(commit, n_keep, p0);
            CK(cudaMemcpy(g.state, g.state0, g.nl * GDN_FLOATS * 4, cudaMemcpyDeviceToDevice));
            CK(cudaDeviceSynchronize());
            gdn_ref(g, commit, s);
            CK(cudaStreamSynchronize(s));
            const auto ra = host(g.state, g.nl * GDN_FLOATS * 4);
            for (int blocks : {1, 7, 24, 32, 170}) {
                CK(cudaMemcpy(g.state, g.state0, g.nl * GDN_FLOATS * 4, cudaMemcpyDeviceToDevice));
                CK(cudaDeviceSynchronize());
                gdn_new(g, commit, s, blocks);
                CK(cudaStreamSynchronize(s));
                const auto rb = host(g.state, g.nl * GDN_FLOATS * 4);
                if (ra != rb) { std::printf("  GDN n_keep=%d p0=%d blocks=%d: state differs\n", n_keep, p0, blocks); ok = false; }
            }
            qsa_restore(q, q0);
            CK(cudaDeviceSynchronize());
            qsa_ref(q, s);
            CK(cudaStreamSynchronize(s));
            const auto qa = qsa_snapshot(q);
            qsa_restore(q, q0);
            CK(cudaDeviceSynchronize());
            native_qsa_indexer_commit_layers(q.a, qsa_real_shapes(), RopeScaling{}, s);
            CK(cudaStreamSynchronize(s));
            const auto qb = qsa_snapshot(q);
            if (qa != qb) { std::printf("  QSA n_keep=%d p0=%d: indexer buffers differ\n", n_keep, p0); ok = false; }
            if (qa == q0 && n_keep > 0) { std::printf("  QSA n_keep=%d p0=%d: no change (no power)\n", n_keep, p0); ok = false; }
            for (int off : {23, -1}) {   // the commit rotates the kept rows as the window's appends did
                if (p0 + off < 0) continue;
                int32_t hr[MT];
                for (int t = 0; t < MT; ++t) hr[t] = p0 + t + off;
                CK(cudaMemcpy(rope, hr, sizeof(hr), cudaMemcpyHostToDevice));
                qsa_restore(q, q0);
                CK(cudaDeviceSynchronize());
                qsa_ref(q, s, rope);
                CK(cudaStreamSynchronize(s));
                const auto ra_off = qsa_snapshot(q);
                qsa_restore(q, q0);
                CK(cudaDeviceSynchronize());
                q.a.rope_pos = rope; q.a.rope_stride = 1;
                native_qsa_indexer_commit_layers(q.a, qsa_real_shapes(), RopeScaling{}, s);
                q.a.rope_pos = nullptr; q.a.rope_stride = 0;
                CK(cudaStreamSynchronize(s));
                const auto rb_off = qsa_snapshot(q);
                if (ra_off != rb_off) {
                    std::printf("  QSA n_keep=%d p0=%d offset %d: indexer buffers differ\n", n_keep, p0, off);
                    ok = false;
                }
                offset_moves = offset_moves || ra_off != qa;
            }
        }
    if (!offset_moves) { std::printf("  QSA: a rotary offset never changed the pooled keys (no power)\n"); ok = false; }
    std::printf("dec_commit parity (n_keep 0..7, GDN state + conv, QSA indexer with and without a rotary offset): %s\n",
                ok ? "BITWISE" : "FAILED");
    return ok;
}

void free_gdn(Gdn& g) {
    for (float* p : {g.state0, g.state, g.h, g.qkv, g.gate, g.beta, g.z, g.y, g.gamma}) CK(cudaFree(p));
}
void free_qsa(Qsa& q) {
    for (int l = 0; l < q.a.n_layers; ++l) {
        QsaCommitLayer& L = q.a.layer[l];
        for (const void* p : {(const void*) L.raw, (const void*) L.tail_snap, (const void*) L.gamma, (const void*) L.tail,
                              (const void*) L.dead, (const void*) L.pooled}) CK(cudaFree((void*) p));
        CK(cudaFree(L.block_pos));
    }
}

bool loop_slots(cudaStream_t s) {
    std::mt19937 rng(17);
    int32_t* commit = nullptr;
    CK(cudaMalloc(&commit, (2 + MT) * 4));
    bool ok = true;
    for (int T = 2; T <= 4; ++T) {
        const int ng = 36 + 12 * (T - 1), nq = 12 + 4 * (T - 1);
        Gdn g = make_gdn(rng, ng);
        std::vector<Qsa> qs;   // the QSA slots in launches of at most kQsaCommitMaxLayers
        for (int b = 0; b < nq; b += kQsaCommitMaxLayers) qs.push_back(make_qsa(rng, std::min(kQsaCommitMaxLayers, nq - b), commit + 2));
        std::vector<std::vector<uint8_t>> q0;
        for (const Qsa& q : qs) q0.push_back(qsa_snapshot(q));
        for (int n_keep : {0, 3, 8}) {
            set_commit(commit, n_keep, 37);
            CK(cudaMemcpy(g.state, g.state0, g.nl * GDN_FLOATS * 4, cudaMemcpyDeviceToDevice));
            CK(cudaDeviceSynchronize());
            gdn_ref(g, commit, s);
            CK(cudaStreamSynchronize(s));
            const auto ra = host(g.state, g.nl * GDN_FLOATS * 4);
            CK(cudaMemcpy(g.state, g.state0, g.nl * GDN_FLOATS * 4, cudaMemcpyDeviceToDevice));
            CK(cudaDeviceSynchronize());
            gdn_new(g, commit, s);
            CK(cudaStreamSynchronize(s));
            if (ra != host(g.state, g.nl * GDN_FLOATS * 4)) {
                std::printf("  loop T=%d GDN %d slots n_keep=%d: state differs\n", T, ng, n_keep);
                ok = false;
            }
            for (size_t b = 0; b < qs.size(); ++b) {
                qsa_restore(qs[b], q0[b]);
                CK(cudaDeviceSynchronize());
                qsa_ref(qs[b], s);
                CK(cudaStreamSynchronize(s));
                const auto qa = qsa_snapshot(qs[b]);
                qsa_restore(qs[b], q0[b]);
                CK(cudaDeviceSynchronize());
                native_qsa_indexer_commit_layers(qs[b].a, qsa_real_shapes(), RopeScaling{}, s);
                CK(cudaStreamSynchronize(s));
                if (qa != qsa_snapshot(qs[b])) {
                    std::printf("  loop T=%d QSA launch %zu (%d slots) n_keep=%d: indexer buffers differ\n", T, b,
                                qs[b].a.n_layers, n_keep);
                    ok = false;
                }
            }
        }
        free_gdn(g);
        for (Qsa& q : qs) free_qsa(q);
    }
    CK(cudaFree(commit));
    std::printf("dec_commit loop slots (T 2..4, GDN 48..72 slots, QSA 16..24 in launches of %d): %s\n",
                kQsaCommitMaxLayers, ok ? "BITWISE" : "FAILED");
    return ok;
}

void bench(cudaStream_t s) {
    std::mt19937 rng(11);
    int32_t* commit = nullptr;
    CK(cudaMalloc(&commit, (2 + MT) * 4));
    Gdn g = make_gdn(rng, 36);
    Qsa q = make_qsa(rng, 12, commit + 2);
    for (int n_keep : {1, 2, 3, 5}) {
        set_commit(commit, n_keep, 100);
        float us[2];
        for (int path = 0; path < 2; ++path) {
            cudaGraph_t gr;
            cudaGraphExec_t ge;
            CK(cudaStreamBeginCapture(s, cudaStreamCaptureModeThreadLocal));
            if (path == 0) { gdn_ref(g, commit, s); qsa_ref(q, s); }
            else { gdn_new(g, commit, s); native_qsa_indexer_commit_layers(q.a, qsa_real_shapes(), RopeScaling{}, s); }
            CK(cudaStreamEndCapture(s, &gr));
            CK(cudaGraphInstantiate(&ge, gr, 0));
            cudaEvent_t e0, e1;
            CK(cudaEventCreate(&e0)); CK(cudaEventCreate(&e1));
            for (int w = 0; w < 3; ++w) CK(cudaGraphLaunch(ge, s));
            constexpr int REPS = 50;
            CK(cudaEventRecord(e0, s));
            for (int r = 0; r < REPS; ++r) CK(cudaGraphLaunch(ge, s));
            CK(cudaEventRecord(e1, s));
            CK(cudaEventSynchronize(e1));
            float ms = 0;
            CK(cudaEventElapsedTime(&ms, e0, e1));
            us[path] = ms * 1000.0f / REPS;
            CK(cudaGraphExecDestroy(ge)); CK(cudaGraphDestroy(gr));
        }
        const double gb = 2.0 * 36 * (double) S * HV * S * 4 / 1e9;   // the states read and written
        std::printf("bench n_keep=%d: per-layer calls %.1f us | two launches %.1f us (GDN states %.0f MB: %.0f GB/s)\n",
                    n_keep, us[0], us[1], gb * 1e3, gb / (us[1] * 1e-6));
        for (int blocks : {8, 16, 24, 32, 48, 85, 170, 340}) {   // the GDN part alone from persistent blocks
            cudaEvent_t e0, e1;
            CK(cudaEventCreate(&e0)); CK(cudaEventCreate(&e1));
            for (int w = 0; w < 3; ++w) gdn_new(g, commit, s, blocks);
            constexpr int REPS = 20;
            CK(cudaEventRecord(e0, s));
            for (int r = 0; r < REPS; ++r) gdn_new(g, commit, s, blocks);
            CK(cudaEventRecord(e1, s));
            CK(cudaEventSynchronize(e1));
            float ms = 0;
            CK(cudaEventElapsedTime(&ms, e0, e1));
            const double u = ms * 1000.0 / REPS;
            std::printf("  GDN blocks=%3d: %7.1f us (%.0f GB/s)\n", blocks, u, gb / (u * 1e-6));
            CK(cudaEventDestroy(e0)); CK(cudaEventDestroy(e1));
        }
    }
}

// The segment commit against one gdn_commit_layers launch per segment: the whole window's GDN layers (36) over S
// segments of one row each (the batch window), as CUDA graphs, in microseconds; bitwise equal states first.
void bench_seg(cudaStream_t s) {
    std::mt19937 rng(17);
    constexpr int NL = 36;
    Gdn g = make_gdn(rng, NL);
    const size_t layer_floats = GDN_FLOATS;
    for (int nseg : {1, 2, 5, 8}) {
        // each segment owns a copy of the states; the window's rows are shared (row k for segment k)
        std::vector<float*> st(nseg), st_ref(nseg);
        std::vector<int32_t*> keep(nseg);
        std::vector<SegRow> rows(nseg);
        for (int k = 0; k < nseg; ++k) {
            CK(cudaMalloc(&st[k], NL * layer_floats * 4)); CK(cudaMalloc(&st_ref[k], NL * layer_floats * 4));
            CK(cudaMemcpy(st[k], g.state0, NL * layer_floats * 4, cudaMemcpyDeviceToDevice));
            CK(cudaMemcpy(st_ref[k], g.state0, NL * layer_floats * 4, cudaMemcpyDeviceToDevice));
            CK(cudaMalloc(&keep[k], 4));
            const int one = 1;
            CK(cudaMemcpy(keep[k], &one, 4, cudaMemcpyHostToDevice));
            rows[k] = SegRow{st[k], k, 0, 1, 1, k, 100, nullptr};
        }
        SegRow* d_rows = nullptr;
        CK(cudaMalloc(&d_rows, nseg * sizeof(SegRow)));
        CK(cudaMemcpy(d_rows, rows.data(), nseg * sizeof(SegRow), cudaMemcpyHostToDevice));
        auto per_seg = [&] {
            for (int k = 0; k < nseg; ++k) {
                GdnCommitLayers a;
                a.state = st_ref[k]; a.h = g.h + (size_t) k * C; a.qkv = g.qkv + (size_t) k * C;
                a.gate = g.gate + (size_t) k * HV; a.beta = g.beta + (size_t) k * HV;
                a.state_stride = GDN_FLOATS; a.h_stride = (size_t) MT * C; a.gb_stride = (size_t) MT * HV;
                a.C = C; a.h_k = HK; a.h_v = HV; a.n_layers = NL; a.n_keep = keep[k];
                gdn_commit_layers(a, s, 32);
            }
        };
        auto seg = [&] {
            GdnCommitSeg a;
            a.rows = d_rows; a.state_stride = GDN_FLOATS; a.h_stride = (size_t) MT * C; a.gb_stride = (size_t) MT * HV;
            a.h = g.h; a.qkv = g.qkv; a.gate = g.gate; a.beta = g.beta;
            a.C = C; a.h_k = HK; a.h_v = HV; a.n_layers = NL; a.n_rows = nseg;
            gdn_commit_layers_seg(a, s, 32);
        };
        per_seg(); seg();
        CK(cudaStreamSynchronize(s));
        bool same = true;
        for (int k = 0; k < nseg; ++k) same = same && host(st[k], NL * layer_floats * 4) == host(st_ref[k], NL * layer_floats * 4);
        float us[2];
        for (int path = 0; path < 2; ++path) {
            cudaGraph_t gr;
            cudaGraphExec_t ge;
            CK(cudaStreamBeginCapture(s, cudaStreamCaptureModeThreadLocal));
            if (path == 0) per_seg(); else seg();
            CK(cudaStreamEndCapture(s, &gr));
            CK(cudaGraphInstantiate(&ge, gr, 0));
            cudaEvent_t e0, e1;
            CK(cudaEventCreate(&e0)); CK(cudaEventCreate(&e1));
            for (int w = 0; w < 3; ++w) CK(cudaGraphLaunch(ge, s));
            constexpr int REPS = 50;
            CK(cudaEventRecord(e0, s));
            for (int r = 0; r < REPS; ++r) CK(cudaGraphLaunch(ge, s));
            CK(cudaEventRecord(e1, s));
            CK(cudaEventSynchronize(e1));
            float ms = 0;
            CK(cudaEventElapsedTime(&ms, e0, e1));
            us[path] = ms * 1000.0f / REPS;
            CK(cudaGraphExecDestroy(ge)); CK(cudaGraphDestroy(gr));
        }
        const double gb = 2.0 * nseg * NL * (double) S * HV * S * 4 / 1e9;
        std::printf("bench seg S=%d x 1 row: per-segment launches %.1f us | one segment launch %.1f us (%.0f GB/s), states %s\n",
                    nseg, us[0], us[1], gb / (us[1] * 1e-6), same ? "bitwise" : "DIFFER");
        for (int k = 0; k < nseg; ++k) { CK(cudaFree(st[k])); CK(cudaFree(st_ref[k])); CK(cudaFree(keep[k])); }
        CK(cudaFree(d_rows));
    }
}

// A chain of small device copies on its own stream (a stand-in for the draft's short kernels), alone and with the
// GDN commit launched beside it: how long the chain takes and when the commit ends, both from the common start.
void contention(cudaStream_t s) {
    std::mt19937 rng(13);
    int32_t* commit = nullptr;
    CK(cudaMalloc(&commit, (2 + MT) * 4));
    set_commit(commit, 2, 100);
    Gdn g = make_gdn(rng, 36);
    cudaStream_t v;
    CK(cudaStreamCreateWithFlags(&v, cudaStreamNonBlocking));
    constexpr size_t CH = 4u << 20;
    constexpr int N = 40;
    char *src = nullptr, *dst = nullptr;
    CK(cudaMalloc(&src, CH * N)); CK(cudaMalloc(&dst, CH * N));
    cudaEvent_t e0, ev, ec;
    CK(cudaEventCreate(&e0)); CK(cudaEventCreate(&ev)); CK(cudaEventCreate(&ec));
    for (int blocks : {-1, 8, 16, 24, 32, 48, 85}) {   // -1: the chain alone
        double sv = 0, sc = 0;
        constexpr int REPS = 20;
        for (int r = 0; r < REPS + 2; ++r) {
            CK(cudaDeviceSynchronize());
            CK(cudaEventRecord(e0, s));
            CK(cudaStreamWaitEvent(v, e0, 0));
            if (blocks >= 0) gdn_new(g, commit, s, blocks);
            CK(cudaEventRecord(ec, s));
            for (int i = 0; i < N; ++i) CK(cudaMemcpyAsync(dst + i * CH, src + i * CH, CH, cudaMemcpyDeviceToDevice, v));
            CK(cudaEventRecord(ev, v));
            CK(cudaDeviceSynchronize());
            float mv = 0, mc = 0;
            CK(cudaEventElapsedTime(&mv, e0, ev)); CK(cudaEventElapsedTime(&mc, e0, ec));
            if (r >= 2) { sv += mv; sc += mc; }
        }
        std::printf("  contention blocks=%3d: chain of %d x %zu MB copies %6.1f us, commit ends at %6.1f us\n", blocks,
                    N, CH >> 20, sv * 1000 / REPS, blocks >= 0 ? sc * 1000 / REPS : 0.0);
    }
}

}  // namespace dec_commit_parity_test

int main(int argc, char** argv) {
    wait_abort_init();   // the finisher's bounded waits report through it
    const std::string mode = argc > 1 ? argv[1] : "";
    cudaStream_t s;
    CK(cudaStreamCreateWithFlags(&s, cudaStreamNonBlocking));
    bool ok = compact_parity(s, mode == "--bench") && parity(s);
    if (mode == "--bench") { bench(s); bench_seg(s); contention(s); }
    if (mode == "--finisher") {
        ok = finisher_tests(s) && ok;
        if (argc > 2 && std::string(argv[2]) == "--bench") finisher_bench(s);
    }
    if (mode == "--loop") ok = loop_slots(s) && ok;
    if (mode == "--lazy") {
        ok = lazy_tests(s) && ok;
        if (argc > 2 && std::string(argv[2]) == "--bench") lazy_bench(s);
    }
    return ok ? 0 : 1;
}
