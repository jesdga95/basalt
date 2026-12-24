#include "dec_moe_parity.hpp"

#include <atomic>
#include <thread>

namespace dec_moe_parity_test {

void two_card_checks(LayerCase& c) {
    auto& bench = c.bench;
    auto& a3b = c.a3b;
    auto& s0 = c.s0;
    auto& s1 = c.s1;
    auto& l = c.l;
    auto& L = c.L;
    auto& blobs = c.blobs;
    auto& x = c.x;
    auto& dv = c.dv;
    auto& d_res0 = c.d_res0;
    auto& d_res1 = c.d_res1;
    auto& res0 = c.res0;
    auto& res1 = c.res1;
    auto& d_plan = c.d_plan;
    auto& d_xq2 = c.d_xq2;
    auto& d_ids = c.d_ids;
    auto& d_parts = c.d_parts;
    auto& d_ctr = c.d_ctr;
    auto& h_rings = c.h_rings;
    auto& h_x = c.h_x;
    auto& h_xq = c.h_xq;
    auto& h_words = c.h_words;
    auto& h_peer = c.h_peer;
    auto& xq_stride = c.xq_stride;

    constexpr int NX = 48;
    constexpr int RINGS = 48;
            ck(cudaSetDevice(1), "dev1");
            std::vector<unsigned long long> ptab((size_t) 64 * NE, 0ull);
            for (int e = 0; e < NE; ++e)
                if (res1[e] >= 0) ptab[(size_t) l * NE + e] = (unsigned long long) (dv[1].blob + (size_t) res1[e] * L.bytes);
            unsigned long long* d_ptab = dmal<unsigned long long>(ptab.size());
            ck(cudaMemcpy(d_ptab, ptab.data(), ptab.size() * 8, cudaMemcpyHostToDevice), "ptab");
            std::vector<K::NativeExpertLayout> lays(64, L);
            K::NativeExpertLayout* d_lay = dmal<K::NativeExpertLayout>(64);
            ck(cudaMemcpy(d_lay, lays.data(), 64 * sizeof(K::NativeExpertLayout), cudaMemcpyHostToDevice), "lay");
            void* pscr = dmal<uint8_t>(K::dec_moe_peer_scratch_bytes((int) H, (int) FF));
            unsigned int* parr = dmal<unsigned int>(16);
            const int pblocks = K::dec_moe_peer_blocks(L.gu_type == 42);
            ck(cudaSetDevice(0), "dev0");
            const int T = 3, n = T * (int) KK;
            // one routing for every ring; peer entries guaranteed
            std::vector<int32_t> ids(n);
            int np = 0;
            for (int t = 0; t < T; ++t)
                for (int j = 0; j < KK; ++j) ids[t * KK + j] = (t * 7 + j * 13) % 64;
            for (int i = 0; i < n; ++i) np += res0[ids[i]] < 0 && res1[ids[i]] >= 0;
            if (np == 0 && a3b && l == 0) {
                for (int e = 0; e < NE && !np; ++e)
                    if (res0[e] < 0 && res1[e] >= 0) { ids[0] = e; ++np; }
                if (!np) { std::printf("warm peer test needs a peer expert\n"); std::exit(2); }
            }
            ck(cudaMemcpy(d_ids, ids.data(), n * 4, cudaMemcpyHostToDevice), "ids");
            // `r0` / `r1` / `pt`: other residency tables and the peer's pointer table than the window's own (null: its own)
            int wT = T, xoff = 4;   // the window's rows, and the row offset the rings alternate their inputs by
            auto run_window = [&](bool peer_on, bool vram, int rings, const int32_t* r0 = nullptr, const int32_t* r1 = nullptr,
                                  const unsigned long long* pt = nullptr) {
                std::memset(h_words, 0, 256);
                h_words[48] = 0xfffffff0u;   // no CPU wait
                if (peer_on) {
                    ck(cudaSetDevice(1), "dev1");
                    ck(cudaMemsetAsync(parr, 0, 64, s1), "arrive");
                    K::DmPeerArgs pa;
                    pa.rings_m = h_rings; pa.xq_m = h_xq; pa.xq_stride = xq_stride; pa.seq_m = h_words + 16;
                    pa.done_m = h_words + 32; pa.rows_m = h_peer; pa.ptr = pt != nullptr ? pt : d_ptab; pa.lay = d_lay;
                    pa.n_expert = (int) NE; pa.k = (int) KK; pa.n_embd = (int) H; pa.n_ff = (int) FF; pa.steps = rings;
                    pa.scratch = pscr; pa.arrive = parr;
                    if (!K::dec_moe_peer_launch(pa, pblocks, s1, L.gu_type == 42)) std::exit(2);
                    ck(cudaSetDevice(0), "dev0");
                }
                for (int r = 0; r < rings; ++r) {
                    K::DmRouteArgs ra;
                    ra.ids = d_ids; ra.x = dv[0].x + (size_t) (r % 2) * xoff * H;   // rings alternate inputs
                    ra.n_tok = wT; ra.k = (int) KK; ra.n_embd = (int) H;
                    ra.n_expert = (int) NE; ra.layer = l; ra.res0 = r0 != nullptr ? r0 : d_res0;
                    ra.res1 = !peer_on ? nullptr : r1 != nullptr ? r1 : d_res1;
                    ra.cache_base = dv[0].blob; ra.blob = (long long) L.bytes; ra.plan = d_plan; ra.xq = d_xq2;
                    ra.ring_m = h_rings + r; ra.x_m = h_x + (size_t) r * MT * H; ra.xq_m = h_xq + r * xq_stride;
                    ra.host_seq_m = h_words; ra.peer_seq_m = h_words + 16; ra.ring = (uint32_t) r + 1; ra.ctr = d_ctr;
                    K::dec_moe_route(ra, s0);
                    if (vram)
                        K::native_expert_grouped(L, d_plan->ptr, d_plan->start, d_plan->counts, d_plan->dst,
                                                 d_plan->tok, n, n, d_xq2, dv[0].scr, d_parts, s0);
                    K::dec_moe_wait(d_plan, h_words + 32, h_words + 48, (uint32_t) r + 1, s0);
                }
            };
            run_window(true, false, RINGS);
            ck(cudaStreamSynchronize(s0), "window");
            ck(cudaSetDevice(1), "dev1");
            ck(cudaStreamSynchronize(s1), "window peer");
            // reference for the last ring's peer rows: native_expert_grouped on device 1
            {
                Groups G;
                std::vector<int> rows;
                int e = 0;
                for (int i = 0; i < n; ++i) {
                    if (!(res0[ids[i]] < 0 && res1[ids[i]] >= 0)) continue;
                    bool first = true;
                    for (int j = 0; j < i; ++j) first &= ids[j] != ids[i];
                    if (!first) continue;
                    G.ptr.push_back((unsigned long long) (dv[1].blob + (size_t) res1[ids[i]] * L.bytes));
                    G.start.push_back(e);
                    for (int j = i; j < n; ++j)
                        if (ids[j] == ids[i]) { G.dst.push_back(j); G.tok.push_back(j / KK + 4); rows.push_back(j); ++e; }
                }
                G.start.push_back(e);
                G.upload();
                ck(cudaMemsetAsync(dv[1].out, 0, (size_t) K::kDmCap * H * 4, s1), "memset");
                K::native_expert_grouped(L, G.d_ptr, G.d_start, G.d_n, G.d_dst, G.d_tok, n, n, dv[1].xq, dv[1].scr,
                                         dv[1].out, s1);
                ck(cudaStreamSynchronize(s1), "peer ref");
                const auto a = down(dv[1].out, (size_t) K::kDmCap * H);
                std::vector<float> b(h_peer, h_peer + (size_t) K::kDmCap * H);
                char what[64];
                std::snprintf(what, sizeof what, "window peer rows (%d entries)", (int) rows.size());
                report(what, l, ndiff_rows(a, b, rows), rows.size() * H);
                // a window whose last ring sends the peer nothing has no done count to check
                bool done_ok = rows.empty() || h_words[32] == (uint32_t) RINGS;
                if (!done_ok) { std::printf("  peer done word %u, want %d\n", h_words[32], RINGS); ++g_fail; }
                // Replay alternating inputs with warm-up enabled. Release the first launch early,
                // then reuse its counters and scratch for a full window with a delayed second ring.
                if (a3b && l == 0 && !rows.empty() && pblocks > 1) {
                    const size_t codes = 2 * NE * H;
                    auto* rq = dmal<int8_t>(codes);
                    auto* rs = dmal<float>(codes / 32);
                    ck(cudaMemsetAsync(rq, 0, codes, s1), "router");
                    ck(cudaMemsetAsync(rs, 0, codes / 32 * sizeof(float), s1), "scales");
                    ck(cudaMemcpyAsync(d_ptab + NE, d_ptab, NE * sizeof(*d_ptab), cudaMemcpyDeviceToDevice, s1), "warm table");
                    for (int count : {1, RINGS}) {
                        std::memset(h_words, 0, 256);
                        std::fill_n(h_peer, (size_t) n * H, -1234.0f);
                        ck(cudaMemsetAsync(parr, 0, 64, s1), "warm arrivals");
                        K::DmPeerArgs pa;
                        pa.rings_m = h_rings; pa.xq_m = h_xq; pa.xq_stride = xq_stride;
                        pa.seq_m = h_words + 16; pa.done_m = h_words + 32; pa.diag_m = h_words + 48;
                        pa.rows_m = h_peer; pa.ptr = d_ptab; pa.lay = d_lay;
                        pa.n_expert = NE; pa.k = KK; pa.n_embd = H; pa.n_ff = FF;
                        pa.steps = RINGS; pa.scratch = pscr; pa.arrive = parr; pa.rq = rq; pa.rs = rs;
                        if (!K::dec_moe_peer_launch(pa, pblocks, s1, L.gu_type == 42)) std::exit(2);
                        std::atomic_ref<uint32_t> seq(h_words[16]), done(h_words[32]);
                        for (uint32_t r = 1; r <= (uint32_t) count; ++r) {
                            if (r == 2) std::this_thread::sleep_for(std::chrono::milliseconds(1));
                            seq.store(r | (uint32_t) T << 16 | 1u << 28, std::memory_order_release);
                            const auto deadline = std::chrono::steady_clock::now() + std::chrono::seconds(10);
                            while (done.load(std::memory_order_acquire) < r)
                                if (std::chrono::steady_clock::now() > deadline) std::exit(2);
                            if (done.load(std::memory_order_acquire) != r) { ++g_fail; break; }
                        }
                        if (count < RINGS) seq.store(UINT32_MAX, std::memory_order_release);
                        ck(cudaStreamSynchronize(s1), "warm drain");
                        if (count == RINGS) {
                            std::copy_n(h_peer, (size_t) n * H, b.begin());
                            report("warm peer restart", l, ndiff_rows(a, b, rows), rows.size() * H);
                            if (h_words[48] != 0) ++g_fail;
                        }
                    }
                    cudaFree(rq);
                    cudaFree(rs);
                }
            }
            // a copy: an expert both cards hold gives the peer's rows the same bits as CUDA0's, once CUDA0 gives its copy up.
            // Both cards hold every blob (the expert's slot is its blob on each); window A has CUDA0 hold the copies, window B
            // has it evicted, so the route sends them to the peer
            {
                std::vector<int32_t> mres0 = res0, mres1 = res1, gone = res0;
                std::vector<int> copied;
                for (int i = 0; i < n && copied.size() < 3 * (size_t) KK; ++i) {
                    const int e = ids[i];
                    if (std::find(copied.begin(), copied.end(), e) != copied.end() || i % 3 == 2) continue;
                    copied.push_back(e);
                    mres0[e] = e % NX;
                    mres1[e] = e % NX;
                    gone[e] = -1;
                }
                std::vector<unsigned long long> mptab((size_t) 64 * NE, 0ull);
                for (int e = 0; e < NE; ++e)
                    if (mres1[e] >= 0) mptab[(size_t) l * NE + e] = (unsigned long long) (dv[1].blob + (size_t) mres1[e] * L.bytes);
                ck(cudaSetDevice(0), "dev0");
                int32_t *d_mres0 = dmal<int32_t>(NE), *d_mres1 = dmal<int32_t>(NE), *d_gone = dmal<int32_t>(NE);
                ck(cudaMemcpy(d_mres0, mres0.data(), NE * 4, cudaMemcpyHostToDevice), "copy res0");
                ck(cudaMemcpy(d_mres1, mres1.data(), NE * 4, cudaMemcpyHostToDevice), "copy res1");
                ck(cudaMemcpy(d_gone, gone.data(), NE * 4, cudaMemcpyHostToDevice), "copy gone");
                ck(cudaSetDevice(1), "dev1");
                unsigned long long* d_mptab = dmal<unsigned long long>(mptab.size());
                ck(cudaMemcpy(d_mptab, mptab.data(), mptab.size() * 8, cudaMemcpyHostToDevice), "copy ptab");
                ck(cudaSetDevice(0), "dev0");
                constexpr int MR = 2;
                // window A: CUDA0 holds the copies, its grouped call computes their rows into d_parts
                ck(cudaMemsetAsync(d_parts, 0, (size_t) K::kDmCap * H * 4, s0), "memset");
                run_window(true, true, MR, d_mres0, d_mres1, d_mptab);
                ck(cudaStreamSynchronize(s0), "copy window A");
                ck(cudaSetDevice(1), "dev1");
                ck(cudaStreamSynchronize(s1), "copy window A peer");
                ck(cudaSetDevice(0), "dev0");
                const auto a = down(d_parts, (size_t) K::kDmCap * H);
                int main_kind = 0;
                std::vector<int> rows;
                for (int i = 0; i < n; ++i)
                    if (std::find(copied.begin(), copied.end(), ids[i]) != copied.end()) {
                        rows.push_back(i);
                        main_kind += h_rings[MR - 1].kind[i] == 0;
                    }
                // window B: the same copies on the peer, CUDA0's copies gone
                run_window(true, false, MR, d_gone, d_mres1, d_mptab);
                ck(cudaStreamSynchronize(s0), "copy window B");
                ck(cudaSetDevice(1), "dev1");
                ck(cudaStreamSynchronize(s1), "copy window B peer");
                ck(cudaSetDevice(0), "dev0");
                int peer_kind = 0;
                for (int i : rows) peer_kind += h_rings[MR - 1].kind[i] == 2;
                const std::vector<float> b(h_peer, h_peer + (size_t) K::kDmCap * H);
                char what[96];
                std::snprintf(what, sizeof what, "copy: peer rows vs CUDA0's (%d entries)", (int) rows.size());
                report(what, l, ndiff_rows(a, b, rows), rows.size() * H);
                if (rows.empty() || main_kind != (int) rows.size() || peer_kind != (int) rows.size()) {
                    std::printf("  copy routing: %d of %d entries on CUDA0 while it holds them, %d on the peer once it does not\n",
                                main_kind, (int) rows.size(), peer_kind);
                    ++g_fail;
                }
                cudaFree(d_mres0); cudaFree(d_mres1); cudaFree(d_gone);
                ck(cudaSetDevice(1), "dev1");
                cudaFree(d_mptab);
                ck(cudaSetDevice(0), "dev0");
            }
            // wide windows: every width up to the rows CUDA0's tail holds (kVerifyDmMaxRows at 8 routed experts), every token
            // routing to one peer expert, so the peer's group has an entry a token: the peer's rows are bitwise
            // native_expert_grouped's on the peer and on CUDA0
            {
                const std::vector<int> widths = a3b ? std::vector<int>{13, 24, (int) K::kVerifyDmMaxRows} : std::vector<int>{(int) MT};
                int pe = -1;
                for (int e = 0; e < 64 && pe < 0; ++e)
                    if (res0[e] < 0 && res1[e] >= 0) pe = e;
                for (const int W : widths) {
                    const int wn = W * (int) KK;
                    if (pe < 0 || wn > K::kDmCap || W > MT) continue;
                    std::vector<int32_t> wids;
                    for (int t = 0; t < W; ++t) {
                        std::vector<int32_t> tk{(int32_t) pe};
                        for (int j = 0; (int) tk.size() < KK; ++j) {
                            const int32_t e = (t * 7 + j * 13) % 64;
                            if (std::find(tk.begin(), tk.end(), e) == tk.end()) tk.push_back(e);
                        }
                        wids.insert(wids.end(), tk.begin(), tk.end());
                    }
                    ck(cudaMemcpy(d_ids, wids.data(), (size_t) wn * 4, cudaMemcpyHostToDevice), "wide ids");
                    wT = W;
                    xoff = W + 4 <= MT ? 4 : 0;
                    constexpr int WR = 2;
                    run_window(true, false, WR);
                    ck(cudaStreamSynchronize(s0), "wide window");
                    ck(cudaSetDevice(1), "dev1");
                    ck(cudaStreamSynchronize(s1), "wide window peer");
                    ck(cudaSetDevice(0), "dev0");
                    const std::vector<float> got(h_peer, h_peer + (size_t) K::kDmCap * H);
                    for (int d = 1; d >= 0; --d) {   // the peer's card, then CUDA0 (the same blobs, the same rows)
                        ck(cudaSetDevice(d), "dev");
                        Groups G;
                        std::vector<int> rows;
                        int e = 0;
                        for (int i = 0; i < wn; ++i) {
                            if (!(res0[wids[i]] < 0 && res1[wids[i]] >= 0)) continue;
                            bool first = true;
                            for (int j = 0; j < i; ++j) first &= wids[j] != wids[i];
                            if (!first) continue;
                            G.ptr.push_back((unsigned long long) (dv[d].blob + (size_t) res1[wids[i]] * L.bytes));
                            G.start.push_back(e);
                            for (int j = i; j < wn; ++j)
                                if (wids[j] == wids[i]) { G.dst.push_back(j); G.tok.push_back(j / (int) KK + ((WR - 1) % 2) * xoff); rows.push_back(j); ++e; }
                        }
                        G.start.push_back(e);
                        G.upload();
                        const cudaStream_t s = d ? s1 : s0;
                        ck(cudaMemsetAsync(dv[d].out, 0, (size_t) K::kDmCap * H * 4, s), "memset");
                        K::native_expert_grouped(L, G.d_ptr, G.d_start, G.d_n, G.d_dst, G.d_tok, wn, wn, dv[d].xq, dv[d].scr,
                                                 dv[d].out, s);
                        ck(cudaStreamSynchronize(s), "wide ref");
                        const auto a = down(dv[d].out, (size_t) K::kDmCap * H);
                        char what[96];
                        std::snprintf(what, sizeof what, "wide window T=%d: peer rows vs %s (%d entries, a group of %d)", W,
                                      d ? "the peer's grouped call" : "CUDA0's grouped call", (int) rows.size(), W);
                        report(what, l, ndiff_rows(a, got, rows), rows.size() * H);
                        if (d == 1) {
                            const bool done_ok = h_words[32] == (uint32_t) WR;
                            if (!done_ok) { std::printf("  wide window T=%d: peer done word %u, want %d\n", W, h_words[32], WR); ++g_fail; }
                        }
                    }
                    ck(cudaSetDevice(0), "dev0");
                }
                wT = T;
                xoff = 4;
                ck(cudaMemcpy(d_ids, ids.data(), (size_t) n * 4, cudaMemcpyHostToDevice), "ids back");
            }
            ck(cudaSetDevice(0), "dev0");
            if (bench) {
                // The host waits for a completion on every ring. Empty rings publish none.
                if (np == 0) {
                    int e = 0;
                    while (e < NE && !(res0[e] < 0 && res1[e] >= 0)) ++e;
                    if (e == NE) {
                        std::fprintf(stderr, "no peer expert available for the ring benchmark\n");
                        ++g_fail;
                        return;
                    }
                    ids[0] = e;
                    np = 1;
                    ck(cudaMemcpy(d_ids, ids.data(), (size_t) n * 4, cudaMemcpyHostToDevice), "bench ids");
                }
                // The wide and eviction cases overwrite some rings. Rebuild the entire timed fixture.
                run_window(true, false, RINGS);
                ck(cudaStreamSynchronize(s0), "bench route");
                ck(cudaSetDevice(1), "dev1");
                ck(cudaStreamSynchronize(s1), "bench peer");
                ck(cudaSetDevice(0), "dev0");
                for (int r = 0; r < RINGS; ++r) {
                    if (h_rings[r].n_peer == np && h_rings[r].n_tok == T) continue;
                    std::fprintf(stderr, "bad peer benchmark fixture at ring %d\n", r);
                    ++g_fail;
                    return;
                }
                auto wall = [&](bool peer_on, bool vram) {
                    double best = 1e30;
                    for (int rep = 0; rep < 5; ++rep) {
                        ck(cudaDeviceSynchronize(), "sync");
                        const auto t0 = std::chrono::steady_clock::now();
                        run_window(peer_on, vram, RINGS);
                        ck(cudaStreamSynchronize(s0), "w");
                        const auto t1 = std::chrono::steady_clock::now();
                        best = std::min(best, std::chrono::duration<double, std::micro>(t1 - t0).count() / RINGS);
                        ck(cudaSetDevice(1), "dev1");
                        ck(cudaStreamSynchronize(s1), "w1");
                        ck(cudaSetDevice(0), "dev0");
                    }
                    return best;
                };
                // the peer alone, rung from the host (the refreshed rings in mapped memory)
                {
                    unsigned long long* h_st = hmap<unsigned long long>((size_t) RINGS * 8);
                    std::memset(h_words, 0, 256);
                    ck(cudaSetDevice(1), "dev1");
                    ck(cudaMemsetAsync(parr, 0, 16, s1), "arrive");
                    K::DmPeerArgs pa;
                    pa.rings_m = h_rings; pa.xq_m = h_xq; pa.xq_stride = xq_stride; pa.seq_m = h_words + 16;
                    pa.done_m = h_words + 32; pa.rows_m = h_peer; pa.ptr = d_ptab; pa.lay = d_lay;
                    pa.n_expert = (int) NE; pa.k = (int) KK; pa.n_embd = (int) H; pa.n_ff = (int) FF; pa.steps = RINGS;
                    pa.scratch = pscr; pa.arrive = parr; pa.stamps_m = h_st;
                    if (!K::dec_moe_peer_launch(pa, pblocks, s1, L.gu_type == 42)) std::exit(2);
                    ck(cudaSetDevice(0), "dev0");
                    std::vector<double> rt;
                    for (int r = 0; r < RINGS; ++r) {
                        const auto t0 = std::chrono::steady_clock::now();
                        std::atomic_ref<uint32_t>(h_words[16]).store(((uint32_t) r + 1) | (uint32_t) T << 16 | 1u << 28, std::memory_order_release);
                        while (std::atomic_ref<uint32_t>(h_words[32]).load(std::memory_order_acquire) < (uint32_t) r + 1) {}
                        rt.push_back(std::chrono::duration<double, std::micro>(std::chrono::steady_clock::now() - t0).count());
                    }
                    ck(cudaSetDevice(1), "dev1");
                    ck(cudaStreamSynchronize(s1), "lat");
                    ck(cudaSetDevice(0), "dev0");
                    std::sort(rt.begin() + 1, rt.end());
                    double ph[4] = {};
                    for (int r = 1; r < RINGS; ++r)
                        for (int i = 0; i < 4; ++i) ph[i] += (double) (h_st[r * 8 + i + 1] - h_st[r * 8 + i]) / 1e3 / (RINGS - 1);
                    std::printf("  bench: peer rung by the host: round trip median %.1f us (min %.1f); block 0 phases us: "
                                "fetch+sync %.1f group %.1f experts %.1f done %.1f\n",
                                rt[RINGS / 2], rt[1], ph[0], ph[1], ph[2], ph[3]);
                }
                // the same rings while an expert-sized copy from pinned host memory runs into this device on another
                // stream: a ring's round trip is counted as "during" when the copy has not finished at its start
                {
                    ck(cudaSetDevice(1), "dev1");
                    const size_t cb = L.bytes;
                    constexpr int kBurst = 10;
                    uint8_t* h_src = nullptr;
                    ck(cudaMallocHost((void**) &h_src, cb * kBurst), "copy src");
                    std::memset(h_src, 0x5a, cb * kBurst);
                    uint8_t* d_dst = dmal<uint8_t>(cb * kBurst);
                    cudaStream_t s2;
                    ck(cudaStreamCreateWithFlags(&s2, cudaStreamNonBlocking), "copy stream");
                    cudaEvent_t e0, e1;
                    ck(cudaEventCreate(&e0), "e0");
                    ck(cudaEventCreate(&e1), "e1");
                    struct Shape { const char* name; int pieces; bool gap; int copies; };
                    const Shape shapes[] = {{"no copy", 0, false, 0},
                                            {"1 copy, whole", 1, false, 1},
                                            {"16 chunks back to back", 16, false, 1},
                                            {"16 chunks, host callback between", 16, true, 1},
                                            {"8 chunks, host callback between", 8, true, 1},
                                            {"4 chunks, host callback between", 4, true, 1},
                                            {"burst of 10 whole copies", 1, false, kBurst}};
                    std::printf("  bench: peer rings beside a %.2f MB copy into the peer (pinned host source, other stream):\n",
                                (double) cb / 1e6);
                    for (const Shape& sh : shapes) {
                        std::vector<double> during, idle, gbs;
                        for (int launch = 0; launch < 40; ++launch) {
                            std::memset(h_words, 0, 256);
                            ck(cudaSetDevice(1), "dev1");
                            ck(cudaMemsetAsync(parr, 0, 16, s1), "arrive");
                            K::DmPeerArgs pa;
                            pa.rings_m = h_rings; pa.xq_m = h_xq; pa.xq_stride = xq_stride; pa.seq_m = h_words + 16;
                            pa.done_m = h_words + 32; pa.rows_m = h_peer; pa.ptr = d_ptab; pa.lay = d_lay;
                            pa.n_expert = (int) NE; pa.k = (int) KK; pa.n_embd = (int) H; pa.n_ff = (int) FF;
                            pa.steps = RINGS; pa.scratch = pscr; pa.arrive = parr;
                            if (!K::dec_moe_peer_launch(pa, pblocks, s1, L.gu_type == 42)) std::exit(2);
                            bool active = false;
                            int quiet = 0;
                            for (int r = 0; r < RINGS; ++r) {
                                if (sh.copies > 0 && !active && quiet >= 4 && r < RINGS - 6) {
                                    ck(cudaSetDevice(1), "dev1");
                                    ck(cudaEventRecord(e0, s2), "e0");
                                    for (int c = 0; c < sh.copies; ++c) {
                                        const size_t piece = (cb + sh.pieces - 1) / sh.pieces;
                                        for (int p = 0; p < sh.pieces; ++p) {
                                            const size_t off = (size_t) c * cb + p * piece;
                                            const size_t len = std::min(piece, cb - p * piece);
                                            ck(cudaMemcpyAsync(d_dst + off, h_src + off, len, cudaMemcpyHostToDevice, s2), "copy");
                                            if (sh.gap && p + 1 < sh.pieces)
                                                ck(cudaLaunchHostFunc(s2, [](void*) {}, nullptr), "gap");
                                        }
                                    }
                                    ck(cudaEventRecord(e1, s2), "e1");
                                    ck(cudaSetDevice(0), "dev0");
                                    active = true;
                                }
                                const bool busy = active && cudaEventQuery(e1) == cudaErrorNotReady;
                                if (active && !busy) {
                                    float ms = 0.0f;
                                    ck(cudaEventElapsedTime(&ms, e0, e1), "elapsed");
                                    gbs.push_back((double) cb * sh.copies / 1e9 / (ms / 1e3));
                                    active = false;
                                    quiet = 0;
                                }
                                const auto t0 = std::chrono::steady_clock::now();
                                std::atomic_ref<uint32_t>(h_words[16]).store(((uint32_t) r + 1) | (uint32_t) T << 16 | 1u << 28, std::memory_order_release);
                                while (std::atomic_ref<uint32_t>(h_words[32]).load(std::memory_order_acquire) < (uint32_t) r + 1) {}
                                const double us = std::chrono::duration<double, std::micro>(std::chrono::steady_clock::now() - t0).count();
                                if (r >= 2) (busy ? during : idle).push_back(us);
                                if (!busy && !active) ++quiet;
                            }
                            ck(cudaSetDevice(1), "dev1");
                            ck(cudaStreamSynchronize(s1), "rings");
                            ck(cudaStreamSynchronize(s2), "copy");
                            ck(cudaSetDevice(0), "dev0");
                        }
                        auto q = [](std::vector<double>& v, double f) {
                            if (v.empty()) return 0.0;
                            std::sort(v.begin(), v.end());
                            return v[(size_t) (f * (double) (v.size() - 1))];
                        };
                        std::printf("    %-34s idle rings median %.1f us | during the copy (%zu rings) median %.1f p90 %.1f us | "
                                    "copy %.1f GB/s\n", sh.name, q(idle, 0.5), during.size(), q(during, 0.5), q(during, 0.9),
                                    q(gbs, 0.5));
                    }
                    ck(cudaSetDevice(1), "dev1");
                    ck(cudaStreamDestroy(s2), "s2");
                    ck(cudaEventDestroy(e0), "e0");
                    ck(cudaEventDestroy(e1), "e1");
                    cudaFree(d_dst);
                    cudaFreeHost(h_src);
                    ck(cudaSetDevice(0), "dev0");
                }
                // the peer's L2 warm-up: host-rung rings with an idle gap between them, the ring's layer cycling over
                // LW layers whose peer experts are distinct blobs (each ring cold), the predictor's rows built so its top
                // k is the routed peer set; off: the same rings without the warm-up
                {
                    constexpr int LW = 8, NPOOL = 96;
                    constexpr double kGapUs = 120.0;
                    ck(cudaSetDevice(1), "dev1");
                    uint8_t* pool = dmal<uint8_t>((size_t) NPOOL * L.bytes);
                    for (int c = 0; c < NPOOL; ++c)
                        ck(cudaMemcpy(pool + (size_t) c * L.bytes, blobs.data() + (size_t) (c % NX) * L.bytes, L.bytes,
                                      cudaMemcpyHostToDevice), "pool");
                    std::vector<int> peer_ids;
                    for (int i = 0; i < n; ++i)
                        if (res0[ids[i]] < 0 && res1[ids[i]] >= 0 &&
                            std::find(peer_ids.begin(), peer_ids.end(), ids[i]) == peer_ids.end())
                            peer_ids.push_back(ids[i]);
                    const int npi = (int) peer_ids.size();
                    std::vector<unsigned long long> wtab((size_t) (LW + 1) * NE, 0ull);
                    for (int j = 0; j <= LW; ++j)
                        for (int q = 0; q < npi; ++q)
                            wtab[(size_t) j * NE + peer_ids[q]] =
                                (unsigned long long) (pool + (size_t) (((j % LW) * npi + q) % NPOOL) * L.bytes);
                    unsigned long long* d_wtab = dmal<unsigned long long>(wtab.size());
                    ck(cudaMemcpy(d_wtab, wtab.data(), wtab.size() * 8, cudaMemcpyHostToDevice), "wtab");
                    // a routed peer expert's row: the sum of the rings' token inputs (both alternating inputs), in int8
                    std::vector<float> sum((size_t) H, 0.0f);
                    for (int t = 0; t < T; ++t)
                        for (int h = 0; h < H; ++h) sum[h] += x[(size_t) t * H + h] + x[(size_t) (4 + t) * H + h];
                    std::vector<int8_t> rqh((size_t) (LW + 1) * NE * H, 0);
                    std::vector<float> rsh((size_t) (LW + 1) * NE * (H / 32), 0.0f);
                    for (int j = 0; j <= LW; ++j)
                        for (int e : peer_ids)
                            for (int b = 0; b < H / 32; ++b) {
                                float amax = 0.0f;
                                for (int i = 0; i < 32; ++i) amax = std::max(amax, std::fabs(sum[b * 32 + i]));
                                const float d = amax / 127.0f;
                                rsh[((size_t) j * NE + e) * (H / 32) + b] = d;
                                for (int i = 0; i < 32; ++i)
                                    rqh[((size_t) j * NE + e) * H + b * 32 + i] =
                                        (int8_t) (d > 0.0f ? std::lrintf(sum[b * 32 + i] / d) : 0);
                            }
                    int8_t* d_rq = dmal<int8_t>(rqh.size());
                    float* d_rs = dmal<float>(rsh.size());
                    ck(cudaMemcpy(d_rq, rqh.data(), rqh.size(), cudaMemcpyHostToDevice), "rq");
                    ck(cudaMemcpy(d_rs, rsh.data(), rsh.size() * 4, cudaMemcpyHostToDevice), "rs");
                    unsigned int* warr = dmal<unsigned int>(16);
                    for (int r = 0; r < RINGS; ++r) h_rings[r].layer = r % LW;
                    ck(cudaSetDevice(0), "dev0");
                    auto gapped = [&](bool warm) {
                        std::memset(h_words, 0, 256);
                        ck(cudaSetDevice(1), "dev1");
                        ck(cudaMemsetAsync(warr, 0, 64, s1), "arrive");
                        K::DmPeerArgs pa;
                        pa.rings_m = h_rings; pa.xq_m = h_xq; pa.xq_stride = xq_stride; pa.seq_m = h_words + 16;
                        pa.done_m = h_words + 32; pa.rows_m = h_peer; pa.ptr = d_wtab; pa.lay = d_lay;
                        pa.n_expert = (int) NE; pa.k = (int) KK; pa.n_embd = (int) H; pa.n_ff = (int) FF;
                        pa.steps = RINGS; pa.scratch = pscr; pa.arrive = warr;
                        if (warm) { pa.rq = d_rq; pa.rs = d_rs; }
                        if (!K::dec_moe_peer_launch(pa, pblocks, s1, L.gu_type == 42)) std::exit(2);
                        ck(cudaSetDevice(0), "dev0");
                        std::vector<double> rt;
                        for (int r = 0; r < RINGS; ++r) {
                            const auto t0 = std::chrono::steady_clock::now();
                            std::atomic_ref<uint32_t>(h_words[16]).store(((uint32_t) r + 1) | (uint32_t) T << 16 | 1u << 28, std::memory_order_release);
                            while (std::atomic_ref<uint32_t>(h_words[32]).load(std::memory_order_acquire) < (uint32_t) r + 1) {}
                            const auto t1 = std::chrono::steady_clock::now();
                            rt.push_back(std::chrono::duration<double, std::micro>(t1 - t0).count());
                            while (std::chrono::duration<double, std::micro>(std::chrono::steady_clock::now() - t1).count() <
                                   kGapUs) {}
                        }
                        ck(cudaSetDevice(1), "dev1");
                        ck(cudaStreamSynchronize(s1), "gapped");
                        ck(cudaSetDevice(0), "dev0");
                        std::sort(rt.begin() + 1, rt.end());
                        return rt[RINGS / 2];
                    };
                    double off = 1e30, on = 1e30;
                    for (int rep = 0; rep < 3; ++rep) {
                        off = std::min(off, gapped(false));
                        on = std::min(on, gapped(true));
                    }
                    std::printf("  bench: peer warm-up, host-rung rings %.0f us apart, %d distinct peer experts a ring, "
                                "cold each ring: round trip median %.1f us off, %.1f us on\n", kGapUs, npi, off, on);
                    for (int r = 0; r < RINGS; ++r) h_rings[r].layer = l;
                    ck(cudaSetDevice(1), "dev1");
                    for (void* p : {(void*) pool, (void*) d_wtab, (void*) d_rq, (void*) d_rs, (void*) warr}) cudaFree(p);
                    ck(cudaSetDevice(0), "dev0");
                }
                const double a0 = wall(false, false), a1 = wall(true, false), b0 = wall(false, true), b1 = wall(true, true);
                std::printf("  bench: per ring on CUDA0 (T=%d, %d peer entries, %d peer blocks): route+wait %.1f us, "
                            "+peer %.1f us | route+VRAM+wait %.1f us, +peer %.1f us\n",
                            T, np, pblocks, a0, a1, b0, b1);
            }
}

}  // namespace dec_moe_parity_test
