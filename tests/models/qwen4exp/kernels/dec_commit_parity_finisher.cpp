#include "dec_commit_parity.hpp"

#include "basalt/kernels/native_mmvq.hpp"

namespace dec_commit_parity_test {

// ---------------------------------------------------------------------------------------------------------------
// the finisher

// the engine launches the finisher with one block per SM
static int fin_blocks() {
    int dev = 0, sms = 0;
    cudaGetDevice(&dev);
    cudaDeviceGetAttribute(&sms, cudaDevAttrMultiProcessorCount, dev);
    return sms;
}
static const int FIN_BLOCKS = fin_blocks();
constexpr int64_t HS = (int64_t) basalt::kernels::NG_HIST * basalt::kernels::NG_HC_DIM;

template<typename T> T* mapped(size_t n, T** dev) {
    void* h = nullptr;
    CK(cudaHostAlloc(&h, n * sizeof(T), cudaHostAllocMapped));
    std::memset(h, 0, n * sizeof(T));
    CK(cudaHostGetDevicePointer((void**) dev, h, 0));
    return (T*) h;
}

struct Rig {
    Gdn g;
    Qsa q;
    int32_t* commit = nullptr;
    CommitCtl* ctl = nullptr;
    uint32_t *h_begun = nullptr, *d_begun = nullptr;   // written by the begin kernel
    int32_t *h_epoch = nullptr, *d_epoch = nullptr;
    float *ple_snap = nullptr, *ple_hist = nullptr, *ple_snap_out = nullptr, *state_out = nullptr;
    char* q_out = nullptr;
    size_t q_bytes = 0;
    uint32_t epoch = 0;
    uint32_t *h_gate = nullptr, *d_gate = nullptr;   // raised by the host to let the finisher's stream go on
    uint32_t gate_n = 0;
    std::vector<uint8_t> q0;
    cudaStream_t sc, sf;
    cudaEvent_t ev;
};

GdnCommitLayers rig_args(const Rig& r, const int32_t* keep) {
    GdnCommitLayers a;
    a.state = r.g.state; a.h = r.g.h; a.qkv = r.g.qkv; a.gate = r.g.gate; a.beta = r.g.beta;
    a.state_stride = GDN_FLOATS; a.h_stride = (size_t) MT * C; a.gb_stride = (size_t) MT * HV;
    a.C = C; a.h_k = HK; a.h_v = HV; a.n_layers = r.g.nl; a.n_keep = keep;
    return a;
}

// the commit graph's order: begin, indexer, PLE, then the GDN kernel
void rig_begin(Rig& r, uint32_t e) {
    r.h_epoch[0] = (int32_t) e;
    std::atomic_thread_fence(std::memory_order_seq_cst);
    gdn_commit_begin(r.ctl, r.d_epoch, r.d_begun, r.sc);
    (void) cudaStreamQuery(r.sc);   // submit the launch now: the host polls mapped memory the kernel writes
}
void rig_rest(Rig& r) {
    native_qsa_indexer_commit_layers(r.q.a, qsa_real_shapes(), RopeScaling{}, r.sc);
    copy_indexed(r.ple_hist, r.ple_snap, HS, r.commit + 1, HS, r.sc);
    gdn_commit_layers_dyn(rig_args(r, r.commit), r.ctl, r.sc, 32);
}
void rig_commit(Rig& r, uint32_t e) { rig_begin(r, e); rig_rest(r); }
// the host's check before it launches a window: the begin kernel of the epoch has run
void wait_begun(const volatile uint32_t* begun, uint32_t e) {
    const auto t0 = std::chrono::steady_clock::now();
    while (*begun != e) {
        if (std::chrono::steady_clock::now() - t0 > std::chrono::seconds(5)) { std::printf("begin kernel never ran\n"); std::exit(1); }
    }
}
void rig_finish(Rig& r) { gdn_commit_finish(rig_args(r, r.commit), r.ctl, r.sf, FIN_BLOCKS); }
// what the finisher's stream sees when the finisher has returned
void rig_snapshot(Rig& r) {
    CK(cudaMemcpyAsync(r.state_out, r.g.state, r.g.nl * GDN_FLOATS * 4, cudaMemcpyDeviceToDevice, r.sf));
    CK(cudaMemcpyAsync(r.ple_snap_out, r.ple_hist, HS * 4, cudaMemcpyDeviceToDevice, r.sf));
    size_t o = 0;
    for (int l = 0; l < r.q.a.n_layers; ++l) {
        const QsaCommitLayer& L = r.q.a.layer[l];
        CK(cudaMemcpyAsync(r.q_out + o, L.tail, TS * 4, cudaMemcpyDeviceToDevice, r.sf)); o += TS * 4;
        CK(cudaMemcpyAsync(r.q_out + o, L.dead, ID * 4, cudaMemcpyDeviceToDevice, r.sf)); o += ID * 4;
        CK(cudaMemcpyAsync(r.q_out + o, L.pooled, r.q.pooled_n * 4, cudaMemcpyDeviceToDevice, r.sf)); o += r.q.pooled_n * 4;
        CK(cudaMemcpyAsync(r.q_out + o, L.block_pos, 4, cudaMemcpyDeviceToDevice, r.sf)); o += 4;
    }
}

struct Ref {
    std::vector<uint8_t> state, q, ple;
};

void rig_init(Rig& r, std::mt19937& rng) {
    CK(cudaStreamCreateWithFlags(&r.sc, cudaStreamNonBlocking));
    CK(cudaStreamCreateWithFlags(&r.sf, cudaStreamNonBlocking));
    CK(cudaEventCreateWithFlags(&r.ev, cudaEventDisableTiming));
    CK(cudaMalloc(&r.commit, (2 + MT) * 4));
    r.g = make_gdn(rng, 36);
    r.q = make_qsa(rng, 12, r.commit + 2);
    CK(cudaMalloc(&r.ctl, sizeof(CommitCtl)));
    CK(cudaMemset(r.ctl, 0, sizeof(CommitCtl)));
    r.h_begun = mapped<uint32_t>(32, &r.d_begun);
    r.h_epoch = mapped<int32_t>(32, &r.d_epoch);
    r.h_gate = mapped<uint32_t>(32, &r.d_gate);
    r.ple_snap = dev_rand<float>(rng, (size_t) MT * HS, 1.0f);
    CK(cudaMalloc(&r.ple_hist, HS * 4));
    CK(cudaMalloc(&r.ple_snap_out, HS * 4));
    CK(cudaMalloc(&r.state_out, r.g.nl * GDN_FLOATS * 4));
    r.q_bytes = (size_t) r.q.a.n_layers * ((TS + ID + r.q.pooled_n + 1) * 4);
    CK(cudaMalloc(&r.q_out, r.q_bytes));
    r.q0 = qsa_snapshot(r.q);
    // every kernel loaded before one waits on another that has not launched yet
    set_commit(r.commit, 1, 10);
    const uint32_t e = ++r.epoch;
    rig_commit(r, e);
    CK(cudaStreamSynchronize(r.sc));
    rig_finish(r);
    wait_flag_ge(r.d_gate, 0, r.sf);
    CK(cudaDeviceSynchronize());
}

bool finisher_tests(cudaStream_t) {
    std::mt19937 rng(23);
    Rig r;
    rig_init(r, rng);
    const std::vector<uint8_t> ple0 = host(r.ple_hist, HS * 4);

    // the references: today's per-layer calls, per n_keep
    Ref refs[MT + 1];
    for (int n_keep = 1; n_keep <= MT; ++n_keep) {
        set_commit(r.commit, n_keep, 37 + n_keep);
        CK(cudaMemcpy(r.g.state, r.g.state0, r.g.nl * GDN_FLOATS * 4, cudaMemcpyDeviceToDevice));
        qsa_restore(r.q, r.q0);
        CK(cudaDeviceSynchronize());
        gdn_ref(r.g, r.commit, r.sc);
        qsa_ref(r.q, r.sc);
        CK(cudaStreamSynchronize(r.sc));
        refs[n_keep].state = host(r.g.state, r.g.nl * GDN_FLOATS * 4);
        refs[n_keep].q = qsa_snapshot(r.q);
        refs[n_keep].ple = host(r.ple_snap + (size_t) (n_keep - 1) * HS, HS * 4);
    }
    bool ok = true;
    // variants: 0 the finisher launched before the commit's work (after its begin kernel), 1-3 launched a host delay
    // later (the commit is part way), 4 after the commit
    const int delays[3] = {40, 120, 300};   // microseconds
    auto run_one = [&](int n_keep, int variant) {
        set_commit(r.commit, n_keep, 37 + n_keep);
        CK(cudaMemcpy(r.g.state, r.g.state0, r.g.nl * GDN_FLOATS * 4, cudaMemcpyDeviceToDevice));
        qsa_restore(r.q, r.q0);
        CK(cudaMemcpy(r.ple_hist, ple0.data(), HS * 4, cudaMemcpyHostToDevice));
        CK(cudaDeviceSynchronize());
        const uint32_t e = ++r.epoch;
        rig_begin(r, e);
        wait_begun(r.h_begun, e);
        if (variant == 0) { rig_finish(r); rig_snapshot(r); rig_rest(r); }
        else if (variant <= 3) {
            rig_rest(r);
            std::this_thread::sleep_for(std::chrono::microseconds(delays[variant - 1]));
            rig_finish(r);
            rig_snapshot(r);
        } else { rig_rest(r); CK(cudaStreamSynchronize(r.sc)); rig_finish(r); rig_snapshot(r); }
        CK(cudaStreamSynchronize(r.sf));
        CK(cudaStreamSynchronize(r.sc));
        const Ref& f = refs[n_keep];
        bool good = host(r.state_out, r.g.nl * GDN_FLOATS * 4) == f.state && host(r.q_out, r.q_bytes) == f.q &&
                    host(r.ple_snap_out, HS * 4) == f.ple;
        // and what is left after both have ended
        good = good && host(r.g.state, r.g.nl * GDN_FLOATS * 4) == f.state;
        if (!good) std::printf("  finisher n_keep=%d variant=%d epoch=%u: state differs\n", n_keep, variant, e);
        return good;
    };
    for (int n_keep = 1; n_keep <= MT; ++n_keep)
        for (int v = 0; v < 5; ++v) ok = run_one(n_keep, v) && ok;
    std::printf("finisher parity (n_keep 1..%d x before / during x3 / after, 36 GDN + 12 QSA layers): %s\n", MT,
                ok ? "BITWISE" : "FAILED");

    // 200 epochs: both counter sets alternate, the variant and n_keep vary
    bool ok200 = true;
    std::uniform_int_distribution<int> nk(1, MT), vr(0, 4);
    for (int k = 0; k < 200; ++k) ok200 = run_one(nk(rng), vr(rng)) && ok200;
    std::printf("finisher 200 epochs (both counter sets, mixed timing): %s\n", ok200 ? "BITWISE" : "FAILED");
    ok = ok && ok200;

    // nothing pending: the finisher touches nothing, whatever the counters hold
    {
        const std::vector<uint8_t> ctl0 = host(r.ctl, sizeof(CommitCtl));
        CK(cudaMemcpy(r.g.state, r.g.state0, r.g.nl * GDN_FLOATS * 4, cudaMemcpyDeviceToDevice));
        qsa_restore(r.q, r.q0);
        CK(cudaDeviceSynchronize());
        rig_finish(r);
        rig_snapshot(r);
        CK(cudaStreamSynchronize(r.sf));
        const bool same = host(r.state_out, r.g.nl * GDN_FLOATS * 4) == host(r.g.state0, r.g.nl * GDN_FLOATS * 4) &&
                          host(r.q_out, r.q_bytes) == r.q0 && host(r.ctl, sizeof(CommitCtl)) == ctl0;
        std::printf("finisher with nothing pending touches nothing: %s\n", same ? "OK" : "FAILED");
        ok = ok && same;
    }

    // the engine's pattern without a host sync: commit e after the finisher of e - 1, the state carried over; the GDN
    // state after 200 epochs against the per-layer calls applied in the same order
    {
        constexpr int N = 200;
        std::vector<int32_t*> cm(N + 1);
        std::vector<cudaEvent_t> fin(N + 1);
        int32_t* d_ep_arr = nullptr;
        int32_t* h_ep_arr = mapped<int32_t>(N + 1, &d_ep_arr);
        uint32_t* d_begun_arr = nullptr;
        uint32_t* h_begun_arr = mapped<uint32_t>(N + 1, &d_begun_arr);
        CK(cudaMemcpy(r.g.state, r.g.state0, r.g.nl * GDN_FLOATS * 4, cudaMemcpyDeviceToDevice));
        Gdn gref = r.g;
        CK(cudaMalloc(&gref.state, r.g.nl * GDN_FLOATS * 4));
        CK(cudaMemcpy(gref.state, r.g.state0, r.g.nl * GDN_FLOATS * 4, cudaMemcpyDeviceToDevice));
        CK(cudaDeviceSynchronize());
        std::uniform_int_distribution<int> dl(0, 150);
        const uint32_t e0 = r.epoch;
        std::vector<int> keeps(N + 1);
        for (int k = 1; k <= N; ++k) {
            keeps[k] = nk(rng);
            CK(cudaMalloc(&cm[k], (2 + MT) * 4));
            set_commit(cm[k], keeps[k], 500 + k);
            CK(cudaEventCreateWithFlags(&fin[k], cudaEventDisableTiming));
            h_ep_arr[k] = (int32_t) (e0 + k);
        }
        CK(cudaDeviceSynchronize());
        std::atomic_thread_fence(std::memory_order_seq_cst);
        for (int k = 1; k <= N; ++k) {
            if (k > 1) CK(cudaStreamWaitEvent(r.sc, fin[k - 1], 0));
            gdn_commit_begin(r.ctl, d_ep_arr + k, d_begun_arr + k, r.sc);
            (void) cudaStreamQuery(r.sc);   // submit the launch now: the host polls mapped memory the kernel writes
            copy_indexed(r.ple_hist, r.ple_snap, HS, cm[k] + 1, HS, r.sc);
            gdn_commit_layers_dyn(rig_args(r, cm[k]), r.ctl, r.sc, 32);
            wait_begun(h_begun_arr + k, e0 + k);
            std::this_thread::sleep_for(std::chrono::microseconds(dl(rng)));   // against the commit's progress
            gdn_commit_finish(rig_args(r, cm[k]), r.ctl, r.sf, FIN_BLOCKS);
            CK(cudaEventRecord(fin[k], r.sf));
        }
        CK(cudaDeviceSynchronize());
        for (int k = 1; k <= N; ++k) {
            gdn_ref(gref, cm[k], r.sc);
            CK(cudaStreamSynchronize(r.sc));
        }
        const bool same = host(r.g.state, r.g.nl * GDN_FLOATS * 4) == host(gref.state, r.g.nl * GDN_FLOATS * 4);
        std::printf("finisher chain (200 epochs, no host sync, state carried): %s\n", same ? "BITWISE" : "FAILED");
        ok = ok && same;
    }
    return ok;
}

// us per node of a chain of `n` nodes captured from `fn`, over graph replays
template<typename F> double chain_us(cudaStream_t s, int n, F fn) {
    cudaGraph_t gr;
    cudaGraphExec_t ge;
    CK(cudaStreamBeginCapture(s, cudaStreamCaptureModeThreadLocal));
    for (int i = 0; i < n; ++i) fn();
    CK(cudaStreamEndCapture(s, &gr));
    CK(cudaGraphInstantiate(&ge, gr, 0));
    cudaEvent_t e0, e1;
    CK(cudaEventCreate(&e0)); CK(cudaEventCreate(&e1));
    for (int w = 0; w < 5; ++w) CK(cudaGraphLaunch(ge, s));
    constexpr int REPS = 50;
    CK(cudaEventRecord(e0, s));
    for (int r = 0; r < REPS; ++r) CK(cudaGraphLaunch(ge, s));
    CK(cudaEventRecord(e1, s));
    CK(cudaEventSynchronize(e1));
    float ms = 0;
    CK(cudaEventElapsedTime(&ms, e0, e1));
    CK(cudaGraphExecDestroy(ge)); CK(cudaGraphDestroy(gr));
    return ms * 1000.0 / REPS / n;
}

void finisher_bench(cudaStream_t) {
    std::mt19937 rng(29);
    Rig r;
    rig_init(r, rng);
    unsigned long long* stamp = nullptr;
    CK(cudaMalloc(&stamp, 64 * 8));
    gpu_stamp(stamp, 0, r.sf);
    CK(cudaStreamSynchronize(r.sf));
    const GdnCommitLayers a = rig_args(r, r.commit);
    set_commit(r.commit, 3, 100);
    CK(cudaDeviceSynchronize());
    const double base = chain_us(r.sf, 50, [&] { gpu_stamp(stamp, 0, r.sf); });
    const double fm = chain_us(r.sf, 50, [&] { gdn_commit_finish(a, r.ctl, r.sf, FIN_BLOCKS); });
    std::printf("finisher, nothing pending, per node in a graph chain: %.2f us (a one-thread kernel: %.2f us)\n", fm, base);
    // the same node between two small kernels, against the two alone
    const double two = chain_us(r.sf, 50, [&] { gpu_stamp(stamp, 0, r.sf); gpu_stamp(stamp, 1, r.sf); });
    const double three = chain_us(r.sf, 50, [&] { gpu_stamp(stamp, 0, r.sf); gdn_commit_finish(a, r.ctl, r.sf, FIN_BLOCKS); gpu_stamp(stamp, 1, r.sf); });
    std::printf("  inserted between two one-thread kernels: +%.2f us per window\n", three - two);

    // the drain: the counters say `left` of the items are not claimed yet; time the finisher alone
    const int conv_blocks = (C + 127) / 128;
    const int per_layer = HV * (S / 32) + conv_blocks, total = per_layer * 36;
    cudaEvent_t e0, e1;
    CK(cudaEventCreate(&e0)); CK(cudaEventCreate(&e1));
    for (int n_keep : {2, 4}) {
        set_commit(r.commit, n_keep, 100);
        for (double left : {1.0, 0.75, 0.5, 0.25, 0.05}) {
            double sum = 0;
            constexpr int REPS = 20;
            for (int rep = 0; rep < REPS + 3; ++rep) {
                const uint32_t e = ++r.epoch;
                const uint32_t k0 = (uint32_t) (total * (1.0 - left));
                uint32_t w[10 * 32] = {};
                CK(cudaMemcpy(w, r.ctl, sizeof w, cudaMemcpyDeviceToHost));
                const int set = e & 1;
                w[(set * 4 + 0) * 32] = k0; w[(set * 4 + 1) * 32] = k0; w[(set * 4 + 2) * 32] = e; w[(set * 4 + 3) * 32] = e;
                w[8 * 32] = e; w[9 * 32] = e - 1;
                CK(cudaMemcpy(r.ctl, w, sizeof w, cudaMemcpyHostToDevice));
                CK(cudaDeviceSynchronize());
                CK(cudaEventRecord(e0, r.sf));
                gdn_commit_finish(a, r.ctl, r.sf, FIN_BLOCKS);
                CK(cudaEventRecord(e1, r.sf));
                CK(cudaEventSynchronize(e1));
                float ms = 0;
                CK(cudaEventElapsedTime(&ms, e0, e1));
                if (rep >= 3) sum += ms * 1000.0;
            }
            const double us = sum / REPS;
            const double mb = left * 2.0 * 36 * (double) S * HV * S * 4 / 1e6;
            std::printf("  drain n_keep=%d, %3.0f%% left: %7.1f us  (%.0f MB of state traffic: %.0f GB/s)\n", n_keep,
                        left * 100, us, mb, mb * 1e-3 / (us * 1e-6));
        }
    }
    // the whole commit: the static 32-block kernel against the claimed one
    set_commit(r.commit, 3, 100);
    for (int pass = 0; pass < 2; ++pass) {
        double sum = 0;
        constexpr int REPS = 30;
        for (int rep = 0; rep < REPS + 3; ++rep) {
            const uint32_t e = ++r.epoch;
            r.h_epoch[0] = (int32_t) e;
            std::atomic_thread_fence(std::memory_order_seq_cst);
            CK(cudaDeviceSynchronize());
            gdn_commit_begin(r.ctl, r.d_epoch, r.d_begun, r.sc);
            CK(cudaEventRecord(e0, r.sc));
            if (pass == 0) gdn_commit_layers(a, r.sc, 32); else gdn_commit_layers_dyn(a, r.ctl, r.sc, 32);
            CK(cudaEventRecord(e1, r.sc));
            CK(cudaEventSynchronize(e1));
            float ms = 0;
            CK(cudaEventElapsedTime(&ms, e0, e1));
            if (rep >= 3) sum += ms * 1000.0;
        }
        std::printf("  GDN commit, 32 blocks, %s items: %.1f us\n", pass == 0 ? "static" : "claimed", sum / REPS);
    }
}

// ---------------------------------------------------------------------------------------------------------------
// the lazy layers (gdn_commit_lazy)

// The GDN commit on the CPU (state rows r, head, column col; the conv history's last three inputs): the reference the
// GPU forms must meet within rounding (__expf).
void gdn_cpu(const std::vector<float>& st0, const std::vector<float>& h, const std::vector<float>& qkv,
             const std::vector<float>& gate, const std::vector<float>& beta, int nl, int n, std::vector<float>& out) {
    out = st0;
    const int qk = S * HK;
    for (int l = 0; l < nl; ++l) {
        float* st = out.data() + (size_t) l * GDN_FLOATS;
        const float* hl = h.data() + (size_t) l * MT * C;
        for (int head = 0; head < HV; ++head) {
            const int qh = head % HK;
            for (int col = 0; col < S; ++col) {
                float s[S];
                for (int r = 0; r < S; ++r) s[r] = st[((size_t) r * HV + head) * S + col];
                for (int t = 0; t < n; ++t) {
                    const float* ht = hl + (size_t) t * C;
                    const float g = std::exp(gate[((size_t) l * MT + t) * HV + head]);
                    const float b = beta[((size_t) l * MT + t) * HV + head];
                    double kv = 0;
                    for (int r = 0; r < S; ++r) kv += (double) s[r] * ht[qk + qh * S + r];
                    const float delta = (float) ((ht[2 * qk + head * S + col] - g * kv) * b);
                    for (int r = 0; r < S; ++r) s[r] = g * s[r] + ht[qk + qh * S + r] * delta;
                }
                for (int r = 0; r < S; ++r) st[((size_t) r * HV + head) * S + col] = s[r];
            }
        }
        float* hist = st + (size_t) S * HV * S;
        const float* ql = qkv.data() + (size_t) l * MT * C;
        for (int c = 0; c < C; ++c) {
            float seq[3];
            for (int j = 0; j < 3; ++j) {
                const int src = n + j;
                seq[j] = src < 3 ? hist[c * 3 + src] : ql[(size_t) (src - 3) * C + c];
            }
            for (int j = 0; j < 3; ++j) hist[c * 3 + j] = seq[j];
        }
    }
}

struct Lazy {
    Gdn g;
    int32_t* commit = nullptr;
    CommitCtl* ctl = nullptr;
    uint32_t *h_begun = nullptr, *d_begun = nullptr;
    int32_t *h_epoch = nullptr, *d_epoch = nullptr;
    uint32_t* stop = nullptr;   // the stand-in for the combine's word
    uint32_t epoch = 0;
};
GdnCommitLayers lazy_args(const Lazy& z) {
    GdnCommitLayers a;
    a.state = z.g.state; a.h = z.g.h; a.qkv = z.g.qkv; a.gate = z.g.gate; a.beta = z.g.beta;
    a.state_stride = GDN_FLOATS; a.h_stride = (size_t) MT * C; a.gb_stride = (size_t) MT * HV;
    a.C = C; a.h_k = HK; a.h_v = HV; a.n_layers = z.g.nl; a.n_keep = z.commit;
    return a;
}
void lazy_init(Lazy& z, std::mt19937& rng, int nl) {
    z.g = make_gdn(rng, nl);
    CK(cudaMalloc(&z.commit, (2 + MT) * 4));
    CK(cudaMalloc(&z.ctl, sizeof(CommitCtl)));
    CK(cudaMemset(z.ctl, 0, sizeof(CommitCtl)));
    if (!gdn_commit_lazy_none(z.ctl)) { std::printf("gdn_commit_lazy_none failed\n"); std::exit(1); }
    z.h_begun = mapped<uint32_t>(1, &z.d_begun);
    z.h_epoch = mapped<int32_t>(1, &z.d_epoch);
    CK(cudaMalloc(&z.stop, 4));
    CK(cudaMemset(z.stop, 0, 4));
}
void lazy_begin(Lazy& z, cudaStream_t s) {
    z.h_epoch[0] = (int32_t) ++z.epoch;
    std::atomic_thread_fence(std::memory_order_seq_cst);
    gdn_commit_begin(z.ctl, z.d_epoch, z.d_begun, s);
}
// the window's launches: one per layer, layer i's own items first; `go` bit i: launch i takes further items too
void lazy_pass(Lazy& z, cudaStream_t s, uint32_t go, int blocks) {
    for (int i = 0; i < z.g.nl; ++i) {
        const uint32_t v = (go >> i & 1u) ? 1u : 0u;   // *stop is 0: launch i goes on while its stop value is 1
        gdn_commit_lazy(lazy_args(z), z.ctl, i + 1, z.stop, v, s, blocks);
    }
}

// what the read-ahead is for: beside a waiting combine it leaves a projection's weights in L2 (the projection then takes
// about as long as its own repeat), beside one that does not wait it reads nothing (as long as from memory).  l2_read
// leaves them there whatever waits.
bool read_ahead_lands(const Lazy& z, cudaStream_t s, char* w, const int32_t* ids, unsigned long long* ptab) {
    constexpr int NI = 2048, ROWS = 4096, Q8_0 = 8, REPS = 15;
    constexpr size_t WB = (size_t) ROWS * (NI / 32) * 34, FB = (size_t) 256 << 20;
    constexpr uint32_t ring = 5;
    std::vector<uint8_t> hw(WB, 1);
    for (size_t b = 0; b < WB; b += 34) { hw[b] = 0; hw[b + 1] = 0x14; }   // each block's scale, a half float
    CK(cudaMemcpy(w, hw.data(), WB, cudaMemcpyHostToDevice));
    CK(cudaMemset(ptab, 0, 512 * 8));   // every entry off CUDA0
    const std::vector<float> hx(NI, 1.0f);
    float *x = nullptr, *y = nullptr;
    char *xq = nullptr, *flush = nullptr;
    CK(cudaMalloc(&x, NI * 4)); CK(cudaMalloc(&y, ROWS * 4)); CK(cudaMalloc(&xq, NI * 4)); CK(cudaMalloc(&flush, FB));
    CK(cudaMemcpy(x, hx.data(), NI * 4, cudaMemcpyHostToDevice));
    native_quantize_q8_1(x, xq, NI, 1, s);
    cudaEvent_t e0, e1;
    CK(cudaEventCreate(&e0)); CK(cudaEventCreate(&e1));
    auto project = [&] { native_mmvq(Q8_0, w, xq, y, NI, ROWS, 1, s); };
    auto timed = [&](auto&& before, auto&& run) {   // the median time of `run` once L2 was flushed and `before` ran
        std::vector<float> us;
        for (int r = 0; r < REPS; ++r) {
            CK(cudaMemsetAsync(flush, 0, FB, s));
            before();
            CK(cudaEventRecord(e0, s));
            run();
            CK(cudaEventRecord(e1, s));
            CK(cudaEventSynchronize(e1));
            float ms = 0;
            CK(cudaEventElapsedTime(&ms, e0, e1));
            us.push_back(ms * 1000.0f);
        }
        std::sort(us.begin(), us.end());
        return us[REPS / 2];
    };
    auto after = [&](auto&& before) { return timed(before, project); };
    GdnLazyPf pf;
    pf.p[0] = w; pf.n[0] = WB & ~(size_t) 15;
    pf.ids = ids; pf.n_ids = 80; pf.n_expert = 512; pf.ptab = ptab;
    auto read_ahead = [&](uint32_t word) {
        CK(cudaMemcpy(z.stop, &word, 4, cudaMemcpyHostToDevice));
        return after([&] { gdn_commit_lazy(lazy_args(z), z.ctl, 0, z.stop, ring, s, FIN_BLOCKS, &pf); });
    };
    const float cold = after([] {}), hot = after(project), half = (cold + hot) / 2;
    const float waiting = read_ahead(ring | 0x80000000u), idle = read_ahead(ring);
    L2Ranges lr;
    lr.p[0] = w; lr.n[0] = WB; lr.count = 1;
    const float side = after([&] { l2_read(lr, s); }), own = timed([] {}, [&] { l2_read(lr, s); });
    std::printf("lazy read-ahead, a %.1f MB projection: from memory %.1f us, repeated %.1f, after a waiting combine %.1f, "
                "after one that does not wait %.1f, after l2_read %.1f\n", WB / 1e6, cold, hot, waiting, idle, side);
    std::printf("l2_read alone: %.1f MB from memory in %.1f us, %.0f GB/s\n", WB / 1e6, own, WB / 1e3 / own);
    bool ok = true;
    if (hot > 0.75f * cold) { std::printf("  lazy read-ahead: L2 does not speed the projection up (no power)\n"); ok = false; }
    if (waiting > half) { std::printf("  lazy read-ahead: the weights are not in L2 after a waiting combine\n"); ok = false; }
    if (idle < half) { std::printf("  lazy read-ahead: weights were read beside a combine that does not wait\n"); ok = false; }
    if (side > half) { std::printf("  l2_read: the weights are not in L2\n"); ok = false; }
    CK(cudaMemcpy(hw.data(), w, WB, cudaMemcpyDeviceToHost));
    for (size_t b = 0; b < WB; ++b)
        if (hw[b] != (b % 34 == 0 ? 0 : b % 34 == 1 ? 0x14 : 1)) { std::printf("  read-ahead: a weight changed\n"); ok = false; break; }
    CK(cudaEventDestroy(e0)); CK(cudaEventDestroy(e1));
    CK(cudaFree(x)); CK(cudaFree(y)); CK(cudaFree(xq)); CK(cudaFree(flush));
    return ok;
}

bool lazy_tests(cudaStream_t s) {
    std::mt19937 rng(23);
    constexpr int NL = 5;
    Lazy z;
    lazy_init(z, rng, NL);
    const size_t bytes = (size_t) NL * GDN_FLOATS * 4;
    auto reset = [&] {
        CK(cudaMemcpy(z.g.state, z.g.state0, bytes, cudaMemcpyDeviceToDevice));
        CK(cudaDeviceSynchronize());
    };
    bool ok = true;
    // nothing owed before the first epoch, and nothing touched
    reset();
    set_commit(z.commit, 3, 100);
    gdn_commit_lazy(lazy_args(z), z.ctl, NL, nullptr, 0, s, 170);
    CK(cudaStreamSynchronize(s));
    if (host(z.g.state, bytes) != host(z.g.state0, bytes)) { std::printf("  lazy: a launch before any epoch changed the state\n"); ok = false; }
    std::vector<float> st0(NL * GDN_FLOATS), hh((size_t) NL * MT * C), qq((size_t) NL * MT * C), ga((size_t) NL * MT * HV),
        be((size_t) NL * MT * HV);
    CK(cudaMemcpy(st0.data(), z.g.state0, bytes, cudaMemcpyDeviceToHost));
    CK(cudaMemcpy(hh.data(), z.g.h, hh.size() * 4, cudaMemcpyDeviceToHost));
    CK(cudaMemcpy(qq.data(), z.g.qkv, qq.size() * 4, cudaMemcpyDeviceToHost));
    CK(cudaMemcpy(ga.data(), z.g.gate, ga.size() * 4, cudaMemcpyDeviceToHost));
    CK(cudaMemcpy(be.data(), z.g.beta, be.size() * 4, cudaMemcpyDeviceToHost));
    std::uniform_int_distribution<uint32_t> bits(0, (1u << NL) - 1);
    int cases = 0;
    double worst = 0;
    for (int n_keep = 1; n_keep <= MT; ++n_keep) {
        set_commit(z.commit, n_keep, 100);
        // the current commit kernel's result
        reset();
        gdn_new(z.g, z.commit, s, 32);
        CK(cudaStreamSynchronize(s));
        const auto ref = host(z.g.state, bytes);
        // the CPU's, within rounding
        {
            std::vector<float> cpu, gpu(NL * GDN_FLOATS);
            gdn_cpu(st0, hh, qq, ga, be, NL, n_keep, cpu);
            std::memcpy(gpu.data(), ref.data(), bytes);
            for (size_t i = 0; i < cpu.size(); ++i) {
                const double d = std::fabs((double) gpu[i] - cpu[i]) / std::max(1.0, std::fabs((double) cpu[i]));
                worst = std::max(worst, d);
            }
        }
        for (int blocks : {1, 7, 32, 170}) {
            // one launch owing every layer; then the window's form with each go pattern class
            for (int form = 0; form < 4; ++form) {
                reset();
                lazy_begin(z, s);
                if (form == 0) gdn_commit_lazy(lazy_args(z), z.ctl, NL, nullptr, 0, s, blocks);
                else lazy_pass(z, s, form == 1 ? 0u : form == 2 ? (1u << NL) - 1 : bits(rng), blocks);
                CK(cudaStreamSynchronize(s));
                const auto got = host(z.g.state, bytes);
                ++cases;
                if (got != ref) {
                    std::printf("  lazy n_keep=%d blocks=%d form %d: the state differs from the commit kernel's\n", n_keep, blocks, form);
                    ok = false;
                }
                // the epoch is done: a further launch owes nothing and touches nothing
                gdn_commit_lazy(lazy_args(z), z.ctl, NL, nullptr, 0, s, blocks);
                CK(cudaStreamSynchronize(s));
                if (host(z.g.state, bytes) != got) {
                    std::printf("  lazy n_keep=%d blocks=%d form %d: a launch after the epoch changed the state\n", n_keep, blocks, form);
                    ok = false;
                }
            }
        }
        // two epochs in a row: the second commits the result of the first
        reset();
        gdn_new(z.g, z.commit, s, 32);
        gdn_new(z.g, z.commit, s, 32);
        CK(cudaStreamSynchronize(s));
        const auto ref2 = host(z.g.state, bytes);
        reset();
        for (int e = 0; e < 2; ++e) {
            lazy_begin(z, s);
            lazy_pass(z, s, bits(rng), 170);
        }
        CK(cudaStreamSynchronize(s));
        ++cases;
        if (host(z.g.state, bytes) != ref2) { std::printf("  lazy n_keep=%d: two epochs differ from two commits\n", n_keep); ok = false; }
    }
    // The commit changes form between epochs, as a verifier's windows do when they change graphs: an epoch the commit
    // kernel takes whole is settled (its finisher, then gdn_commit_lazy_none) before windows whose finisher takes the
    // first layer and whose lazy launches take the rest; an epoch in that form is settled before whole-form windows.
    // The whole epoch's begin kernel leaves the lazy claims at zero: without gdn_commit_lazy_none the next lazy launches
    // commit its layers a second time (pass 0, the check's power).
    {
        const GdnCommitLayers whole = lazy_args(z);
        GdnCommitLayers first = whole, rest = whole;
        first.n_layers = 1;
        rest.state += GDN_FLOATS; rest.h += (size_t) MT * C; rest.qkv += (size_t) MT * C;
        rest.gate += (size_t) MT * HV; rest.beta += (size_t) MT * HV;
        rest.n_layers = NL - 1;
        set_commit(z.commit, 3, 100);
        std::vector<std::vector<uint8_t>> ref;   // the state after one, two and three commits
        reset();
        for (int e = 0; e < 3; ++e) {
            gdn_new(z.g, z.commit, s, 32);
            CK(cudaStreamSynchronize(s));
            ref.push_back(host(z.g.state, bytes));
        }
        auto epoch = [&](const GdnCommitLayers& a) {
            lazy_begin(z, s);
            gdn_commit_layers_dyn(a, z.ctl, s, 32);
        };
        auto settle = [&](const GdnCommitLayers& a, bool none) {
            gdn_commit_finish(a, z.ctl, s, FIN_BLOCKS);
            CK(cudaStreamSynchronize(s));
            if (none && !gdn_commit_lazy_none(z.ctl)) { std::printf("gdn_commit_lazy_none failed\n"); std::exit(1); }
        };
        auto lazy_window = [&] {   // a window of the lazy form: its finisher, then its layers' launches
            gdn_commit_finish(first, z.ctl, s, FIN_BLOCKS);
            for (int i = 0; i < NL - 1; ++i) gdn_commit_lazy(rest, z.ctl, i + 1, nullptr, 0, s, 170);
            CK(cudaStreamSynchronize(s));
        };
        auto whole_window = [&] {
            gdn_commit_finish(whole, z.ctl, s, FIN_BLOCKS);
            CK(cudaStreamSynchronize(s));
        };
        for (int pass = 0; pass < 2; ++pass) {
            reset();
            epoch(whole);
            settle(whole, pass == 1);
            lazy_window();
            const bool same = host(z.g.state, bytes) == ref[0];
            if (pass == 0) {
                if (same) { std::printf("  lazy forms: the lazy launches after a whole commit owed nothing without the settle (no power)\n"); ok = false; }
                continue;
            }
            ++cases;
            if (!same) { std::printf("  lazy forms: a lazy window after a settled whole commit changed the state\n"); ok = false; }
            epoch(first);
            lazy_window();
            ++cases;
            if (host(z.g.state, bytes) != ref[1]) { std::printf("  lazy forms: a lazy epoch after a whole one differs from two commits\n"); ok = false; }
            settle(first, true);
            whole_window();
            ++cases;
            if (host(z.g.state, bytes) != ref[1]) { std::printf("  lazy forms: a whole window after a settled lazy commit changed the state\n"); ok = false; }
            epoch(whole);
            whole_window();
            ++cases;
            if (host(z.g.state, bytes) != ref[2]) { std::printf("  lazy forms: a whole epoch after a lazy one differs from three commits\n"); ok = false; }
        }
    }
    // the stop word turned while a launch takes further items (another stream lowers it after a spin)
    {
        set_commit(z.commit, 4, 100);
        reset();
        gdn_new(z.g, z.commit, s, 32);
        CK(cudaStreamSynchronize(s));
        const auto ref = host(z.g.state, bytes);
        cudaStream_t o;
        CK(cudaStreamCreateWithFlags(&o, cudaStreamNonBlocking));
        for (int rep = 0; rep < 20; ++rep) {
            reset();
            CK(cudaMemset(z.stop, 0, 4));
            lazy_begin(z, s);
            CK(cudaStreamSynchronize(s));
            gdn_commit_lazy(lazy_args(z), z.ctl, 1, z.stop, 1u, s, 170);   // goes on while *stop != 1
            std::this_thread::sleep_for(std::chrono::microseconds(rep * 3));
            const uint32_t one = 1;
            CK(cudaMemcpyAsync(z.stop, &one, 4, cudaMemcpyHostToDevice, o));
            for (int i = 1; i < NL; ++i) gdn_commit_lazy(lazy_args(z), z.ctl, i + 1, z.stop, 1u, s, 170);
            CK(cudaDeviceSynchronize());
            ++cases;
            if (host(z.g.state, bytes) != ref) { std::printf("  lazy stop turned at %d us: the state differs\n", rep * 3); ok = false; }
        }
        CK(cudaStreamDestroy(o));
    }
    // the read-ahead: weights read into L2 only while the stop word says the combine waits (its ring with the top bit),
    // only for a layer with entries off CUDA0, and the launch ends once the word turns; the state stays the commit's
    {
        set_commit(z.commit, 3, 100);
        reset();
        gdn_new(z.g, z.commit, s, 32);
        CK(cudaStreamSynchronize(s));
        const auto ref = host(z.g.state, bytes);
        constexpr size_t WB = (size_t) 48 << 20;
        char* wbuf = nullptr;
        CK(cudaMalloc(&wbuf, WB));
        CK(cudaMemset(wbuf, 1, WB));
        int32_t* ids = nullptr;
        unsigned long long* ptab = nullptr;
        CK(cudaMalloc(&ids, 80 * 4));
        CK(cudaMalloc(&ptab, 512 * 8));
        std::vector<int32_t> hid(80);
        for (int i = 0; i < 80; ++i) hid[i] = (i * 37) % 512;
        CK(cudaMemcpy(ids, hid.data(), 80 * 4, cudaMemcpyHostToDevice));
        cudaStream_t o;
        CK(cudaStreamCreateWithFlags(&o, cudaStreamNonBlocking));
        for (int form = 0; form < 5; ++form) {   // 0: waiting for the pool, then turned; 1: never waiting; 2: every entry
                                                 // on CUDA0; 3: waiting for the peers' rows, then turned; 4: the combine
                                                 // not started (the previous ring), never turned
            std::vector<unsigned long long> hp(512, form == 2 ? 1ull : 0ull);
            CK(cudaMemcpy(ptab, hp.data(), 512 * 8, cudaMemcpyHostToDevice));
            GdnLazyPf pf;
            pf.p[0] = wbuf; pf.n[0] = WB / 2; pf.p[1] = wbuf + WB / 2; pf.n[1] = WB / 2;
            pf.ids = ids; pf.n_ids = 80; pf.n_expert = 512; pf.ptab = ptab;
            const uint32_t ring = 5;
            reset();
            const uint32_t w0 = form == 1 ? ring : form == 3 ? (ring | 0x40000000u) : form == 4 ? ring - 1 : (ring | 0x80000000u);
            CK(cudaMemcpy(z.stop, &w0, 4, cudaMemcpyHostToDevice));
            lazy_begin(z, s);
            for (int i = 0; i < NL; ++i) gdn_commit_lazy(lazy_args(z), z.ctl, i + 1, z.stop, ring, s, 170, &pf);
            if (form == 4) {   // the launches end on their own: the wait for the combine to start is bounded
                bool ended = false;
                for (int t = 0; t < 2000 && !ended; ++t) {
                    const cudaError_t q = cudaStreamQuery(s);
                    if (q != cudaErrorNotReady) {
                        CK(q);
                        ended = true;
                    } else {
                        std::this_thread::sleep_for(std::chrono::milliseconds(1));
                    }
                }
                if (!ended) { std::printf("  lazy read-ahead: a launch waited for the combine to start without a bound\n"); ok = false; }
            } else {
                std::this_thread::sleep_for(std::chrono::microseconds(200));
            }
            CK(cudaMemcpyAsync(z.stop, &ring, 4, cudaMemcpyHostToDevice, o));
            CK(cudaDeviceSynchronize());
            ++cases;
            if (host(z.g.state, bytes) != ref) { std::printf("  lazy read-ahead form %d: the state differs\n", form); ok = false; }
        }
        CK(cudaStreamDestroy(o));
        ok &= read_ahead_lands(z, s, wbuf, ids, ptab);
        CK(cudaFree(wbuf)); CK(cudaFree(ids)); CK(cudaFree(ptab));
    }
    // Reuse the contiguous input rows as one wide layer. Compare with the ordinary commit,
    // including stale counts just above the two smaller graph buckets.
    static_assert(NL * MT >= 32);
    auto a = lazy_args(z);
    a.n_layers = 1;
    a.h_stride = 32 * C;
    a.gb_stride = 32 * HV;
    for (int keep : {9, 17, 31, 32}) {
        for (int width : {8, 16, 32}) {
            if (keep > width + 1) continue;
            set_commit(z.commit, keep, 100);
            reset();
            gdn_commit_layers(a, s, 32, width);
            CK(cudaStreamSynchronize(s));
            const auto ref = host(z.g.state, bytes);
            for (bool lazy : {false, true}) {
                reset();
                lazy_begin(z, s);
                if (lazy) gdn_commit_lazy(a, z.ctl, 1, nullptr, 0, s, 32, nullptr, width);
                else {
                    gdn_commit_layers_dyn(a, z.ctl, s, 32, width);
                    gdn_commit_finish(a, z.ctl, s, FIN_BLOCKS, width);
                }
                CK(cudaStreamSynchronize(s));
                ++cases;
                if (host(z.g.state, bytes) != ref) {
                    std::printf("  commit keep=%d width=%d lazy=%d: state differs\n", keep, width, (int) lazy);
                    ok = false;
                }
            }
        }
    }
    std::printf("dec_commit lazy (n_keep 1..8 and wide buckets, %d cases, launch forms, stop words, epochs, form changes, read-ahead): %s; GPU vs CPU max rel diff %.2e\n",
                cases, ok ? "BITWISE" : "FAILED", worst);
    if (worst > 1e-4) { std::printf("  lazy: the commit is off the CPU reference\n"); ok = false; }
    return ok;
}

// Microbench: the lazy launch over a window's 35 lazy layers owing everything, against the commit kernel at 32 and
// 170 blocks; and a launch with nothing owed (the window's idle launches).
void lazy_bench(cudaStream_t s) {
    std::mt19937 rng(29);
    Lazy z;
    lazy_init(z, rng, 35);
    set_commit(z.commit, 3, 100);
    cudaEvent_t e0, e1;
    CK(cudaEventCreate(&e0)); CK(cudaEventCreate(&e1));
    auto timed = [&](auto&& f, int reps) {
        double sum = 0;
        for (int r = 0; r < reps + 3; ++r) {
            CK(cudaDeviceSynchronize());
            CK(cudaEventRecord(e0, s));
            f();
            CK(cudaEventRecord(e1, s));
            CK(cudaEventSynchronize(e1));
            float ms = 0;
            CK(cudaEventElapsedTime(&ms, e0, e1));
            if (r >= 3) sum += ms * 1000.0;
        }
        return sum / reps;
    };
    const double gb = 2.0 * 35 * (double) S * HV * S * 4 / 1e9;
    const double a32 = timed([&] { gdn_new(z.g, z.commit, s, 32); }, 20);
    const double a170 = timed([&] { gdn_new(z.g, z.commit, s, 170); }, 20);
    const double lz = timed([&] { lazy_begin(z, s); gdn_commit_lazy(lazy_args(z), z.ctl, 35, nullptr, 0, s, 170); }, 20);
    const double idle = timed([&] { gdn_commit_lazy(lazy_args(z), z.ctl, 35, nullptr, 0, s, 170); }, 50);
    std::printf("bench lazy (35 layers, n_keep 3): commit kernel 32 blocks %.1f us (%.0f GB/s), 170 blocks %.1f us (%.0f GB/s); "
                "lazy 170 blocks %.1f us (%.0f GB/s); lazy with nothing owed %.2f us\n",
                a32, gb / (a32 * 1e-6), a170, gb / (a170 * 1e-6), lz, gb / (lz * 1e-6), idle);
    {   // the read-ahead of a GDN layer's projections (47.3 MB), the combine waiting throughout, nothing owed
        constexpr size_t WB = 47300000 & ~(size_t) 15;
        char* wbuf = nullptr;
        CK(cudaMalloc(&wbuf, WB));
        int32_t* ids = nullptr;
        unsigned long long* ptab = nullptr;
        CK(cudaMalloc(&ids, 20 * 4)); CK(cudaMemset(ids, 0, 20 * 4));
        CK(cudaMalloc(&ptab, 512 * 8)); CK(cudaMemset(ptab, 0, 512 * 8));
        GdnLazyPf pf;
        pf.p[0] = wbuf; pf.n[0] = WB; pf.ids = ids; pf.n_ids = 20; pf.n_expert = 512; pf.ptab = ptab;
        const uint32_t waiting = 5u | 0x80000000u;
        CK(cudaMemcpy(z.stop, &waiting, 4, cudaMemcpyHostToDevice));
        if (!gdn_commit_lazy_none(z.ctl)) { std::printf("gdn_commit_lazy_none failed\n"); std::exit(1); }   // nothing owed
        char* flush = nullptr;
        CK(cudaMalloc(&flush, (size_t) 256 << 20));
        const double ra = timed([&] {
            CK(cudaMemsetAsync(flush, 0, (size_t) 256 << 20, s));   // L2 cold
            CK(cudaEventRecord(e0, s));
            gdn_commit_lazy(lazy_args(z), z.ctl, 0, z.stop, 5u, s, 170, &pf);
        }, 20);
        std::printf("bench lazy read-ahead of %.1f MB (L2 cold, the combine waiting): %.1f us (%.0f GB/s incl. launch)\n",
                    WB / 1e6, ra, WB / 1e9 / (ra * 1e-6));
        CK(cudaFree(wbuf)); CK(cudaFree(ids)); CK(cudaFree(ptab)); CK(cudaFree(flush));
    }
}

}  // namespace dec_commit_parity_test
