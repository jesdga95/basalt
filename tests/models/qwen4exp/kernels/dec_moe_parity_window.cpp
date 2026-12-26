#include "dec_moe_parity.hpp"
#include "basalt/kernels/moe_ffn.hpp"

namespace dec_moe_parity_test {

// A mixed plan may write only its local pairs. Compare them with the same pairs in an all-local plan.
static void tile_destinations(LayerCase& c, int rows, int blobs) {
    namespace moe = basalt::kernels::moe;
    const int pairs = rows * (int) KK;
    const size_t elements = (size_t) pairs * H;
    const auto s = c.s0;
    const moe::Experts ex{nullptr, c.L.bytes, (int) NE, (int) H, (int) FF, c.L.gu_type};
    const auto p = c.d_plan;
    const moe::TilePlan plan{p->ptr, p->start, p->counts, p->dst, p->tok, pairs};
    auto* xh = dmal<uint16_t>((size_t) rows * H);
    auto* h = dmal<uint16_t>((size_t) pairs * FF);
    auto* resident = dmal<int32_t>(NE);
    auto* ids = dmal<int32_t>(pairs);
    std::vector<int32_t> chosen(pairs), slots(NE);
    // Expert zero occurs once. Other experts repeat across rows and change their destination column.
    for (int i = 0; i < pairs; ++i) chosen[i] = i == 0 ? 0 : 1 + (i + i / (int) KK) % 31;
    ck(cudaMemcpyAsync(ids, chosen.data(), pairs * sizeof(int32_t), cudaMemcpyHostToDevice, s), "tile ids");
    K::DmRouteArgs route;
    route.ids = ids; route.x = c.dv[0].x; route.n_tok = rows; route.k = (int) KK; route.n_embd = (int) H;
    route.n_expert = (int) NE; route.res0 = resident; route.cache_base = c.dv[0].blob; route.blob = (long long) c.L.bytes;
    route.plan = p; route.mode = 1;
    std::vector<uint32_t> reference;
    for (int hits : {32, 0, 1, 13}) {
        for (int e = 0; e < NE; ++e) slots[e] = e < hits ? e % blobs : -1;
        ck(cudaMemcpyAsync(resident, slots.data(), NE * sizeof(int32_t), cudaMemcpyHostToDevice, s), "tile residency");
        // Put the canary on the launch stream too, so a late host copy cannot overwrite the kernel's output.
        ck(cudaMemsetAsync(c.d_parts, 0xff, elements * sizeof(float), s), "tile canary");
        K::dec_moe_route(route, s);
        moe::gate_up_tile(ex, plan, c.dv[0].x, rows, xh, h, s);
        moe::down_tile(ex, plan, h, c.d_parts, s);
        ck(cudaStreamSynchronize(s), "tile destinations");
        const auto output = down(reinterpret_cast<const uint32_t*>(c.d_parts), elements);
        if (hits == 32) reference = output;
        size_t bad = 0;
        for (size_t i = 0; i < elements; ++i) {
            const bool local = chosen[i / H] < hits;
            bad += local ? output[i] != reference[i] || output[i] == 0xffffffffu : output[i] != 0xffffffffu;
        }
        char what[64];
        std::snprintf(what, sizeof what, "tile destinations T=%d local ids<%d", rows, hits);
        report(what, c.l, bad, elements);
    }
    cudaFree(ids);
    cudaFree(resident);
    cudaFree(h);
    cudaFree(xh);
}

void window_checks(LayerCase& c, int T) {
    auto& bench = c.bench;
    auto& a3b = c.a3b;
    auto& s0 = c.s0;
    auto& rng = c.rng;
    auto& nd = c.nd;
    auto& l = c.l;
    auto& L = c.L;
    auto& peer_ok = c.peer_ok;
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
    auto& d_w = c.d_w;
    auto& d_sh = c.d_sh;
    auto& d_bo = c.d_bo;
    auto& d_bo2 = c.d_bo2;
    auto& d_parts = c.d_parts;
    auto& d_hit = c.d_hit;
    auto& d_ctr = c.d_ctr;
    auto& d_vscr = c.d_vscr;
    auto& d_vsync = c.d_vsync;
    auto& h_rings = c.h_rings;
    auto& h_x = c.h_x;
    auto& h_xq = c.h_xq;
    auto& h_words = c.h_words;
    auto& h_cpu = c.h_cpu;
    auto& h_peer = c.h_peer;
    auto& h_ymiss = c.h_ymiss;
    auto& xq_stride = c.xq_stride;

    constexpr int NX = 48;
    if (a3b && L.gu_type == 40 && L.d_type == 40) tile_destinations(c, T, NX);
            const int n = T * (int) KK;
            std::vector<int32_t> ids(n);
            for (int t = 0; t < T; ++t) {
                std::vector<int> pick;
                while ((int) pick.size() < KK) {
                    const int e = (int) (rng() % 64);   // a small pool: tokens share experts
                    if (std::find(pick.begin(), pick.end(), e) == pick.end()) pick.push_back(e);
                }
                // --a3b: every token routes to expert 7 too, so a window of 32 rows makes a group of 32 entries
                if (a3b && std::find(pick.begin(), pick.end(), 7) == pick.end()) pick[(size_t) (t % KK)] = 7;
                for (int j = 0; j < KK; ++j) ids[t * KK + j] = pick[j];
            }
            std::vector<float> w(n), sh((size_t) T * H), cpu((size_t) n * H), peer((size_t) n * H);
            for (auto& v : w) v = std::fabs(nd(rng)) * 0.1f;
            for (auto& v : sh) v = nd(rng);
            for (auto& v : cpu) v = nd(rng);
            for (auto& v : peer) v = nd(rng);
            ck(cudaMemcpy(d_ids, ids.data(), n * 4, cudaMemcpyHostToDevice), "ids");
            ck(cudaMemcpy(d_w, w.data(), n * 4, cudaMemcpyHostToDevice), "w");
            ck(cudaMemcpy(d_sh, sh.data(), sh.size() * 4, cudaMemcpyHostToDevice), "sh");
            std::memcpy(h_cpu, cpu.data(), cpu.size() * 4);
            std::memcpy(h_peer, peer.data(), peer.size() * 4);
            std::memset(h_words, 0, 256);
            K::DmRouteArgs ra;
            ra.ids = d_ids; ra.x = dv[0].x; ra.n_tok = T; ra.k = (int) KK; ra.n_embd = (int) H; ra.n_expert = (int) NE;
            ra.layer = l; ra.res0 = d_res0; ra.res1 = d_res1; ra.cache_base = dv[0].blob; ra.slot_off = nullptr;
            ra.blob = (long long) L.bytes; ra.plan = d_plan; ra.xq = d_xq2; ra.ring_m = h_rings + 5;
            ra.x_m = h_x + (size_t) 5 * MT * H; ra.xq_m = h_xq + 5 * xq_stride; ra.host_seq_m = h_words;
            ra.peer_seq_m = h_words + 16; ra.ring = 6; ra.ctr = d_ctr;
            K::dec_moe_route(ra, s0);
            ck(cudaStreamSynchronize(s0), "route");
            // reference: kinds, groups, xq
            std::vector<int32_t> kind(n);
            int nc = 0, np = 0;
            for (int i = 0; i < n; ++i) {
                kind[i] = res0[ids[i]] >= 0 ? 0 : res1[ids[i]] >= 0 ? 2 : -1;
                nc += kind[i] < 0;
                np += kind[i] == 2;
            }
            K::DmPlan P;
            ck(cudaMemcpy(&P, d_plan, sizeof P, cudaMemcpyDeviceToHost), "plan");
            size_t bad = 0;
            std::vector<int> seen(n, 0);
            for (int g = 0; g < P.counts[0]; ++g)
                for (int e = P.start[g]; e < P.start[g + 1]; ++e) {
                    const int i = P.dst[e];
                    bad += i < 0 || i >= n || kind[i] != 0 || P.tok[e] != i / KK ||
                           P.ptr[g] != (unsigned long long) (dv[0].blob + (size_t) res0[ids[i]] * L.bytes);
                    if (i >= 0 && i < n) ++seen[i];
                }
            for (int i = 0; i < n; ++i) bad += (kind[i] == 0) != (seen[i] == 1) || P.kind[i] != kind[i] ||
                                               h_rings[5].kind[i] != kind[i] || h_rings[5].ids[i] != ids[i];
            bad += P.counts[2] != np || P.counts[3] != nc || h_rings[5].n_peer != np || h_rings[5].n_cpu != nc ||
                   h_rings[5].n_tok != T || h_words[0] != 6 || (h_words[16] & 0xffffu) != 6 ||
                   ((h_words[16] >> 16) & 0xffu) != (uint32_t) T || ((h_words[16] >> 28) & 1u) != (np > 0 ? 1u : 0u);
            const auto q1 = down((const uint8_t*) dv[0].xq, (size_t) T * H / 32 * 36);
            const auto q2 = down((const uint8_t*) d_xq2, (size_t) T * H / 32 * 36);
            bad += std::memcmp(q1.data(), q2.data(), q1.size()) != 0;
            if (np > 0) bad += std::memcmp(q1.data(), h_xq + 5 * xq_stride, q1.size()) != 0;
            if (nc > 0) bad += std::memcmp(x.data(), h_x + (size_t) 5 * MT * H, (size_t) T * H * 4) != 0;
            char what[64];
            std::snprintf(what, sizeof what, "route T=%d (%d cpu, %d peer)", T, nc, np);
            report(what, l, bad, (size_t) n);
            {   // the split route (mode 1 then mode 2) leaves every byte the one launch left
                const std::vector<uint8_t> ring0((const uint8_t*) (h_rings + 5), (const uint8_t*) (h_rings + 6));
                const std::vector<uint8_t> xm0((const uint8_t*) (h_x + (size_t) 5 * MT * H),
                                               (const uint8_t*) (h_x + (size_t) 5 * MT * H + (size_t) T * H));
                const std::vector<uint8_t> xqm0(h_xq + 5 * xq_stride, h_xq + 5 * xq_stride + q1.size());
                const uint32_t w0 = h_words[0], w16 = h_words[16];
                h_rings[5] = K::DmRing{};
                std::memset(h_x + (size_t) 5 * MT * H, 0, (size_t) T * H * 4);
                std::memset(h_xq + 5 * xq_stride, 0, q1.size());
                h_words[0] = h_words[16] = 0;
                ck(cudaMemsetAsync(d_plan, 0xee, sizeof(K::DmPlan), s0), "memset");
                ck(cudaMemsetAsync(d_xq2, 0xee, q1.size(), s0), "memset");
                void* d_pub = dmal<uint8_t>(xq_stride);
                K::DmRouteArgs r1 = ra, r2 = ra;
                r1.mode = 1; r2.mode = 2; r2.xq_pub = d_pub;
                K::dec_moe_route(r1, s0);
                K::dec_moe_route(r2, s0);
                ck(cudaStreamSynchronize(s0), "split route");
                K::DmPlan P2;
                ck(cudaMemcpy(&P2, d_plan, sizeof P2, cudaMemcpyDeviceToHost), "plan");
                const auto q3 = down((const uint8_t*) d_xq2, q1.size());
                size_t bad2 = std::memcmp(P.counts, P2.counts, sizeof P.counts) != 0;
                for (int g = 0; g <= P.counts[0]; ++g) bad2 += P.start[g] != P2.start[g] || (g < P.counts[0] && P.ptr[g] != P2.ptr[g]);
                for (int e = 0; e < P.counts[1]; ++e) bad2 += P.dst[e] != P2.dst[e] || P.tok[e] != P2.tok[e];
                for (int i = 0; i < n; ++i) bad2 += P.kind[i] != P2.kind[i];
                bad2 += std::memcmp(q3.data(), q2.data(), q2.size()) != 0;
                bad2 += std::memcmp(ring0.data(), h_rings + 5, ring0.size()) != 0;
                if (nc > 0) bad2 += std::memcmp(xm0.data(), h_x + (size_t) 5 * MT * H, xm0.size()) != 0;
                if (np > 0) bad2 += std::memcmp(xqm0.data(), h_xq + 5 * xq_stride, xqm0.size()) != 0;
                bad2 += h_words[0] != w0 || h_words[16] != w16;
                cudaFree(d_pub);
                std::snprintf(what, sizeof what, "split route T=%d", T);
                report(what, l, bad2, (size_t) 6);
                // mode 1 with xq == nullptr (tile layers): plan-only single-block launch matches P
                ck(cudaMemsetAsync(d_plan, 0xee, sizeof(K::DmPlan), s0), "memset");
                r1.xq = nullptr;
                K::dec_moe_route(r1, s0);
                ck(cudaStreamSynchronize(s0), "plan-only route");
                ck(cudaMemcpy(&P2, d_plan, sizeof P2, cudaMemcpyDeviceToHost), "plan");
                size_t bad3 = std::memcmp(P.counts, P2.counts, sizeof P.counts) != 0;
                for (int g = 0; g <= P.counts[0]; ++g) bad3 += P.start[g] != P2.start[g] || (g < P.counts[0] && P.ptr[g] != P2.ptr[g]);
                for (int e = 0; e < P.counts[1]; ++e) bad3 += P.dst[e] != P2.dst[e] || P.tok[e] != P2.tok[e];
                for (int i = 0; i < n; ++i) bad3 += P.kind[i] != P2.kind[i];
                std::snprintf(what, sizeof what, "plan-only route T=%d", T);
                report(what, l, bad3, (size_t) n);
            }

            // tail: new = grouped into parts by the device plan, then dec_moe_combine reading the tiers' rows
            ck(cudaMemsetAsync(d_parts, 0xff, (size_t) K::kDmCap * H * 4, s0), "memset");
            K::native_expert_grouped(L, d_plan->ptr, d_plan->start, d_plan->counts, d_plan->dst, d_plan->tok, n, n,
                                     d_xq2, dv[0].scr, d_parts, s0);
            h_words[32] = 6;
            h_words[48] = 6;
            K::dec_moe_combine(d_parts, h_peer, h_cpu, d_plan, d_w, d_sh, d_bo, H, KK, T, h_words + 32, h_words + 48, 6, s0);
            // old: the mapped rows (CPU and peer rows, zeros at hits), copied with the hit rows zeroed, the hits
            // added, then the native combine
            for (int i = 0; i < n; ++i)
                std::memcpy(h_ymiss + (size_t) i * H, kind[i] == 0 ? std::vector<float>(H, 0.f).data()
                                                      : (kind[i] == 2 ? peer.data() : cpu.data()) + (size_t) i * H, H * 4);
            float* d_parts2 = d_hit + 0;   // reuse: hit rows go to d_hit, parts2 is a second buffer below
            float* d_p2 = dmal<float>((size_t) K::kDmCap * H);
            ck(cudaMemsetAsync(d_hit, 0, (size_t) K::kDmCap * H * 4, s0), "memset");
            K::native_expert_grouped(L, d_plan->ptr, d_plan->start, d_plan->counts, d_plan->dst, d_plan->tok, n, n,
                                     d_xq2, dv[0].scr, d_parts2, s0);
            K::copy_rows_from_mapped(d_p2, h_ymiss, n, H, d_plan->dst, d_plan->counts + 1, s0);
            K::moe_hit_add(d_p2, d_parts2, d_plan->dst, d_plan->counts + 1, n, H, s0);
            K::native_moe_combine_multi(d_p2, d_w, d_sh, d_bo2, H, KK, T, s0);
            ck(cudaStreamSynchronize(s0), "tail");
            const auto a = down(d_bo, (size_t) T * H), b = down(d_bo2, (size_t) T * H);
            size_t nd2 = 0;
            for (size_t i = 0; i < a.size(); ++i) nd2 += std::memcmp(&a[i], &b[i], 4) != 0;
            std::snprintf(what, sizeof what, "tail T=%d", T);
            report(what, l, nd2, a.size());
            if (a3b && T >= 16) {   // token output must not depend on window width or position in the window
                size_t ndw = 0;
                for (int tok : {0, T - 1}) {
                    K::DmPlan* d_p1 = dmal<K::DmPlan>(1);
                    int32_t* d_id1 = dmal<int32_t>(KK);
                    float* d_w1 = dmal<float>(KK);
                    float* d_bo1 = dmal<float>(H);
                    float* d_pt1 = dmal<float>((size_t) KK * H);
                    void* d_xq1 = dmal<uint8_t>((size_t) H / 32 * 36);
                    float* h_c1 = hmap<float>((size_t) KK * H);
                    float* h_pr1 = hmap<float>((size_t) KK * H);
                    ck(cudaMemcpy(d_id1, ids.data() + (size_t) tok * KK, (size_t) KK * 4, cudaMemcpyHostToDevice), "id1");
                    ck(cudaMemcpy(d_w1, w.data() + (size_t) tok * KK, (size_t) KK * 4, cudaMemcpyHostToDevice), "w1");
                    std::memcpy(h_c1, cpu.data() + (size_t) tok * KK * H, (size_t) KK * H * 4);
                    std::memcpy(h_pr1, peer.data() + (size_t) tok * KK * H, (size_t) KK * H * 4);
                    K::DmRouteArgs r1 = ra;
                    r1.ids = d_id1; r1.x = dv[0].x + (size_t) tok * H; r1.n_tok = 1; r1.plan = d_p1; r1.xq = d_xq1;
                    r1.ring_m = h_rings + 6; r1.x_m = h_x + (size_t) 6 * MT * H; r1.xq_m = h_xq + 6 * xq_stride;
                    r1.ring = 7;
                    K::dec_moe_route(r1, s0);
                    ck(cudaMemsetAsync(d_pt1, 0xff, (size_t) KK * H * 4, s0), "memset1");
                    K::native_expert_grouped(L, d_p1->ptr, d_p1->start, d_p1->counts, d_p1->dst, d_p1->tok, (int) KK,
                                             (int) KK, d_xq1, dv[0].scr, d_pt1, s0);
                    h_words[32] = 7;
                    h_words[48] = 7;
                    K::dec_moe_combine(d_pt1, h_pr1, h_c1, d_p1, d_w1, d_sh + (size_t) tok * H, d_bo1, H, KK, 1,
                                       h_words + 32, h_words + 48, 7, s0);
                    ck(cudaStreamSynchronize(s0), "tail width invariance");
                    const auto s1 = down(d_bo1, (size_t) H);
                    for (size_t c = 0; c < (size_t) H; ++c)
                        ndw += std::memcmp(&a[(size_t) tok * H + c], &s1[c], 4) != 0;
                    cudaFree(d_p1); cudaFree(d_id1); cudaFree(d_w1); cudaFree(d_bo1); cudaFree(d_pt1); cudaFree(d_xq1);
                    cudaFreeHost(h_c1); cudaFreeHost(h_pr1);
                }
                std::snprintf(what, sizeof what, "tail width-invariance T=%d vs T=1", T);
                report(what, l, ndw, (size_t) 2 * H);
            }
            cudaFree(d_p2);
            if (bench) {   // the combine alone, tiers landed 
                const double uc = time_us(s0, 200, [&] {
                    K::dec_moe_combine(d_parts, h_peer, h_cpu, d_plan, d_w, d_sh, d_bo, H, KK, T, h_words + 32,
                                       h_words + 48, 6, s0);
                });
                std::printf("  bench: combine T=%d (%d peer, %d cpu rows of %d): %.2f us per launch\n", T, np, nc, n, uc);
            }
            {   // the combine without its own wait (verify's call; DEC_GLUE & 4 takes the four-column kernel)
                float* d_bo3 = dmal<float>((size_t) MT * H);
                K::dec_moe_combine(d_parts, h_peer, h_cpu, d_plan, d_w, d_sh, d_bo3, H, KK, T, nullptr, nullptr, 6, s0);
                ck(cudaStreamSynchronize(s0), "combine");
                const auto c3 = down(d_bo3, (size_t) T * H);
                size_t nd3 = 0;
                for (size_t i = 0; i < a.size(); ++i) nd3 += std::memcmp(&a[i], &c3[i], 4) != 0;
                std::snprintf(what, sizeof what, "combine, no wait T=%d", T);
                report(what, l, nd3, a.size());
                if (bench) {
                    const double uc = time_us(s0, 200, [&] {
                        K::dec_moe_combine(d_parts, h_peer, h_cpu, d_plan, d_w, d_sh, d_bo3, H, KK, T, nullptr, nullptr, 6, s0);
                    });
                    std::printf("  bench: combine, no wait T=%d (%d peer, %d cpu rows of %d): %.2f us per launch\n", T, np,
                                nc, n, uc);
                }
                cudaFree(d_bo3);
            }
            // the combine waiting for the CPU pool's word itself (verify's call without --wait-stats, no wait launch):
            // the same sums with the words there from the start, and with the peer's rows and then the pool's word
            // landing while it waits; the peer rows it read hold the tag word again, cpu_seen holds the ring
            for (int late = 0; late < 2; ++late) {
                float* d_bo4 = dmal<float>((size_t) MT * H);
                unsigned* d_seen = dmal<unsigned>(1);
                const unsigned prev = 5;
                ck(cudaMemcpy(d_seen, &prev, 4, cudaMemcpyHostToDevice), "seen");
                const uint32_t tagw = K::dec_moe_tag_word();
                for (int i = 0; i < n; ++i)
                    if (kind[i] == 2)
                        for (int c = 0; c < (int) H; ++c)
                            if (late) std::memcpy(h_peer + (size_t) i * H + c, &tagw, 4);
                *(volatile uint32_t*) (h_words + 32) = late ? 5u : 6u;
                *(volatile uint32_t*) (h_words + 48) = late ? 5u : 6u;
                std::atomic_thread_fence(std::memory_order_seq_cst);
                K::dec_moe_combine(d_parts, h_peer, h_cpu, d_plan, d_w, d_sh, d_bo4, H, KK, T, nullptr, nullptr, 6, s0, false,
                                   h_words + 32, h_words + 48, d_seen);
                if (late) {   // the peer's rows land, then the pool's word
                    std::this_thread::sleep_for(std::chrono::milliseconds(2));
                    // Write each word once in order: glibc memcpy can issue overlapping 64-byte vector stores
                    // that overwrite the tag word the combine kernel already restored for that line.
                    for (int i = 0; i < n; ++i) {
                        if (kind[i] != 2) continue;
                        auto* dst = reinterpret_cast<volatile uint32_t*>(h_peer + (size_t) i * H);
                        const auto* src = reinterpret_cast<const uint32_t*>(peer.data() + (size_t) i * H);
                        for (int c = 0; c < (int) H; ++c) dst[c] = src[c];
                    }
                    std::atomic_thread_fence(std::memory_order_seq_cst);
                    *(volatile uint32_t*) (h_words + 32) = 6u;
                    std::this_thread::sleep_for(std::chrono::milliseconds(2));
                    *(volatile uint32_t*) (h_words + 48) = 6u;
                }
                ck(cudaStreamSynchronize(s0), "combine, own wait");
                const auto c4 = down(d_bo4, (size_t) T * H);
                size_t out_diff = 0, tag_diff = 0;
                for (size_t i = 0; i < a.size(); ++i) out_diff += std::memcmp(&a[i], &c4[i], 4) != 0;
                unsigned seen = 0;
                ck(cudaMemcpy(&seen, d_seen, 4, cudaMemcpyDeviceToHost), "seen");
                const size_t seen_diff = seen != 6u;
                for (int i = 0; i < n; ++i) {
                    if (kind[i] != 2) continue;
                    float* r = h_peer + (size_t) i * H;
                    for (int c = 0; c < (int) H; ++c) {
                        uint32_t u;
                        std::memcpy(&u, r + c, 4);
                        tag_diff += u != tagw;
                    }
                    std::memcpy(r, peer.data() + (size_t) i * H, H * 4);   // for the cases below
                }
                const size_t nd4 = out_diff + seen_diff + tag_diff;
                if (nd4)
                    std::printf("    detail: out=%zu seen=%u (want 6) tags_not_restored=%zu\n",
                                out_diff, seen, tag_diff);
                std::snprintf(what, sizeof what, "combine, own wait%s T=%d", late ? " (landing late)" : "", T);
                report(what, l, nd4, a.size());
                if (bench && !late) {   // one launch at a time: each puts back the tag words the next would wait on
                    cudaEvent_t b0, b1;
                    cudaEventCreate(&b0);
                    cudaEventCreate(&b1);
                    float best = 1e30f;
                    for (int rep = 0; rep < 25; ++rep) {
                        for (int i = 0; i < n; ++i)
                            if (kind[i] == 2) std::memcpy(h_peer + (size_t) i * H, peer.data() + (size_t) i * H, H * 4);
                        ck(cudaMemcpy(d_seen, &prev, 4, cudaMemcpyHostToDevice), "seen");
                        std::atomic_thread_fence(std::memory_order_seq_cst);
                        cudaEventRecord(b0, s0);
                        K::dec_moe_combine(d_parts, h_peer, h_cpu, d_plan, d_w, d_sh, d_bo4, H, KK, T, nullptr, nullptr, 6, s0,
                                           false, h_words + 32, h_words + 48, d_seen);
                        cudaEventRecord(b1, s0);
                        cudaEventSynchronize(b1);
                        float ms = 0.f;
                        cudaEventElapsedTime(&ms, b0, b1);
                        if (rep > 4) best = std::min(best, ms);
                    }
                    std::printf("  bench: combine, own wait T=%d (%d peer, %d cpu rows of %d): %.2f us per launch\n", T, np,
                                nc, n, 1e3 * best);
                    cudaEventDestroy(b0);
                    cudaEventDestroy(b1);
                    for (int i = 0; i < n; ++i)
                        if (kind[i] == 2) std::memcpy(h_peer + (size_t) i * H, peer.data() + (size_t) i * H, H * 4);
                }
                cudaFree(d_bo4);
                cudaFree(d_seen);
            }
            {   // the shared expert's gate applied in the combine (each variant) against the same combine of a shared
                // row gated before it (one IEEE product per value, as the shared expert's own gate kernel makes it)
                std::vector<float> g(T), shg(sh.size());
                for (auto& v : g) v = 1.0f / (1.0f + std::exp(-nd(rng)));
                for (int t = 0; t < T; ++t)
                    for (int c = 0; c < (int) H; ++c) {
                        volatile float p = sh[(size_t) t * H + c] * g[t];
                        shg[(size_t) t * H + c] = p;
                    }
                float* d_g = dmal<float>(MT);
                float* d_shg = dmal<float>((size_t) MT * H);
                float* d_b0 = dmal<float>((size_t) MT * H);
                float* d_b1 = dmal<float>((size_t) MT * H);
                unsigned* d_seen = dmal<unsigned>(1);
                ck(cudaMemcpy(d_g, g.data(), (size_t) T * 4, cudaMemcpyHostToDevice), "g");
                ck(cudaMemcpy(d_shg, shg.data(), shg.size() * 4, cudaMemcpyHostToDevice), "shg");
                for (int var = 0; var < 3; ++var) {   // 0: no wait, 1: its own wait, 2: every block waits (peer_done)
                    for (int gated = 0; gated < 2; ++gated) {
                        const unsigned prev = 5;
                        ck(cudaMemcpy(d_seen, &prev, 4, cudaMemcpyHostToDevice), "seen");
                        *(volatile uint32_t*) (h_words + 32) = 6u;
                        *(volatile uint32_t*) (h_words + 48) = 6u;
                        std::atomic_thread_fence(std::memory_order_seq_cst);
                        float* const out = gated ? d_b1 : d_b0;
                        const float* const shr = gated ? d_sh : d_shg;
                        const float* const gp = gated ? d_g : nullptr;
                        if (var == 0)
                            K::dec_moe_combine(d_parts, h_peer, h_cpu, d_plan, d_w, shr, out, H, KK, T, nullptr, nullptr, 6,
                                               s0, false, nullptr, nullptr, nullptr, gp);
                        else if (var == 1)
                            K::dec_moe_combine(d_parts, h_peer, h_cpu, d_plan, d_w, shr, out, H, KK, T, nullptr, nullptr, 6,
                                               s0, false, h_words + 32, h_words + 48, d_seen, gp);
                        else
                            K::dec_moe_combine(d_parts, h_peer, h_cpu, d_plan, d_w, shr, out, H, KK, T, h_words + 32,
                                               h_words + 48, 6, s0, false, nullptr, nullptr, nullptr, gp);
                        ck(cudaStreamSynchronize(s0), "gated combine");
                        for (int i = 0; i < n; ++i)   // the own-wait variant leaves the tag word in the peer rows it read
                            if (kind[i] == 2) std::memcpy(h_peer + (size_t) i * H, peer.data() + (size_t) i * H, H * 4);
                    }
                    const auto c0 = down(d_b0, (size_t) T * H), c1 = down(d_b1, (size_t) T * H);
                    size_t ndg = 0;
                    for (size_t i = 0; i < c0.size(); ++i) ndg += std::memcmp(&c0[i], &c1[i], 4) != 0;
                    std::snprintf(what, sizeof what, "combine, gate inside (%s) T=%d",
                                  var == 0 ? "no wait" : var == 1 ? "own wait" : "block waits", T);
                    report(what, l, ndg, c0.size());
                }
                cudaFree(d_g);
                cudaFree(d_shg);
                cudaFree(d_b0);
                cudaFree(d_b1);
                cudaFree(d_seen);
            }

            // DEC_GLUE: the plan built in the gate/up launch (+ the ring launch's kinds) vs the route's plan,
            // its rows vs native_expert_grouped's (d_parts2); needs DEC_GU2=2
            if (K::dec_moe_glue_ok(L)) {
                std::vector<unsigned long long> pt(NE);
                for (int e = 0; e < NE; ++e)
                    pt[e] = res0[e] >= 0 ? (unsigned long long) (dv[0].blob + (size_t) res0[e] * L.bytes) : 0ull;
                unsigned long long* d_pt = dmal<unsigned long long>(NE);
                ck(cudaMemcpy(d_pt, pt.data(), NE * 8, cudaMemcpyHostToDevice), "ptab");
                float* d_p4 = dmal<float>((size_t) K::kDmCap * H);
                void* d_pub = dmal<uint8_t>(xq_stride);
                ck(cudaMemsetAsync(d_plan, 0xee, sizeof(K::DmPlan), s0), "memset");
                K::DmRouteArgs r2 = ra;
                r2.mode = 2; r2.xq_pub = d_pub; r2.kinds = true;
                K::dec_moe_route(r2, s0);
                K::DmGlueArgs ga;
                ga.ids = d_ids; ga.ptab = d_pt; ga.n_tok = T; ga.k = (int) KK; ga.n_expert = (int) NE;
                ga.plan = d_plan; ga.xq = d_xq2;
                K::dec_moe_glue(L, ga, dv[0].scr, d_p4, n, s0);
                ck(cudaStreamSynchronize(s0), "glue");
                K::DmPlan P2;
                ck(cudaMemcpy(&P2, d_plan, sizeof P2, cudaMemcpyDeviceToHost), "plan");
                size_t bad3 = std::memcmp(P.counts, P2.counts, sizeof P.counts) != 0;
                for (int g = 0; g <= P.counts[0]; ++g) bad3 += P.start[g] != P2.start[g] || (g < P.counts[0] && P.ptr[g] != P2.ptr[g]);
                for (int e = 0; e < P.counts[1]; ++e) bad3 += P.dst[e] != P2.dst[e] || P.tok[e] != P2.tok[e];
                for (int i = 0; i < n; ++i) bad3 += P.kind[i] != P2.kind[i];
                std::snprintf(what, sizeof what, "glue plan T=%d", T);
                report(what, l, bad3, (size_t) n);
                const auto a4 = down(d_parts2, (size_t) n * H), b4 = down(d_p4, (size_t) n * H);
                std::vector<int> rows;
                for (int i = 0; i < n; ++i) if (kind[i] == 0) rows.push_back(i);
                std::snprintf(what, sizeof what, "glue rows T=%d (%d groups)", T, P.counts[0]);
                report(what, l, ndiff_rows(a4, b4, rows), rows.size() * H);
                {   // the ring's work in the launch: the ring, the mapped rows, the words and the kinds as route's
                    const std::vector<uint8_t> ring0((const uint8_t*) (h_rings + 5), (const uint8_t*) (h_rings + 6));
                    const std::vector<uint8_t> xm0((const uint8_t*) (h_x + (size_t) 5 * MT * H),
                                                   (const uint8_t*) (h_x + (size_t) 5 * MT * H + (size_t) T * H));
                    const size_t nq = (size_t) T * H / 32 * 36;
                    const std::vector<uint8_t> xqm0(h_xq + 5 * xq_stride, h_xq + 5 * xq_stride + nq);
                    h_rings[5] = K::DmRing{};
                    std::memset(h_x + (size_t) 5 * MT * H, 0, (size_t) T * H * 4);
                    std::memset(h_xq + 5 * xq_stride, 0, nq);
                    h_words[0] = h_words[16] = 0;
                    ck(cudaMemsetAsync(d_plan, 0xee, sizeof(K::DmPlan), s0), "memset");
                    ck(cudaMemsetAsync(d_p4, 0, (size_t) K::kDmCap * H * 4, s0), "memset");
                    K::DmGlueArgs gr = ga;
                    gr.ring_on = true; gr.ring = r2;
                    K::dec_moe_glue(L, gr, dv[0].scr, d_p4, n, s0);
                    ck(cudaStreamSynchronize(s0), "glue ring");
                    K::DmPlan P3;
                    ck(cudaMemcpy(&P3, d_plan, sizeof P3, cudaMemcpyDeviceToHost), "plan");
                    size_t bad4 = std::memcmp(P.counts, P3.counts, sizeof P.counts) != 0;
                    for (int g = 0; g <= P.counts[0]; ++g) bad4 += P.start[g] != P3.start[g] || (g < P.counts[0] && P.ptr[g] != P3.ptr[g]);
                    for (int e = 0; e < P.counts[1]; ++e) bad4 += P.dst[e] != P3.dst[e] || P.tok[e] != P3.tok[e];
                    for (int i = 0; i < n; ++i) bad4 += P.kind[i] != P3.kind[i];
                    bad4 += std::memcmp(ring0.data(), h_rings + 5, ring0.size()) != 0;
                    if (nc > 0) bad4 += std::memcmp(xm0.data(), h_x + (size_t) 5 * MT * H, xm0.size()) != 0;
                    if (np > 0) bad4 += std::memcmp(xqm0.data(), h_xq + 5 * xq_stride, nq) != 0;
                    bad4 += h_words[0] != 6 || (h_words[16] & 0xffffu) != 6;
                    std::snprintf(what, sizeof what, "glue ring T=%d", T);
                    report(what, l, bad4, (size_t) n);
                    const auto c4 = down(d_p4, (size_t) n * H);
                    std::snprintf(what, sizeof what, "glue ring rows T=%d", T);
                    report(what, l, ndiff_rows(a4, c4, rows), rows.size() * H);
                    // the ring's block started with the read and released by its counts (verify's call): the same header,
                    // kinds, words and q8_1 rows, every token's FFN input rows, the counts zeroed
                    {
                        std::memset(h_xq + 5 * xq_stride, 0, nq);
                        std::memset(h_x + (size_t) 5 * MT * H, 0, (size_t) T * H * 4);
                        h_rings[5] = K::DmRing{};
                        h_words[0] = h_words[16] = 0;
                        unsigned int* d_pc = dmal<unsigned int>(3);
                        const unsigned int counts[3] = {81, 1, 1};
                        ck(cudaMemcpy(d_pc, counts, 12, cudaMemcpyHostToDevice), "counts");
                        ck(cudaMemsetAsync(d_plan, 0xee, sizeof(K::DmPlan), s0), "memset");
                        ck(cudaMemsetAsync(d_p4, 0, (size_t) K::kDmCap * H * 4, s0), "memset");
                        K::DmGlueArgs gp = ga;
                        gp.ring_on = true; gp.ring = r2; gp.ring.pub_ctr = d_pc; gp.ring.pub_target = counts[0];
                        K::dec_moe_glue(L, gp, dv[0].scr, d_p4, n, s0);
                        ck(cudaStreamSynchronize(s0), "glue ring, counted");
                        K::DmPlan P5;
                        ck(cudaMemcpy(&P5, d_plan, sizeof P5, cudaMemcpyDeviceToHost), "plan");
                        unsigned int left[3] = {1, 1, 1};
                        ck(cudaMemcpy(left, d_pc, 12, cudaMemcpyDeviceToHost), "counts");
                        size_t bad5 = std::memcmp(P.counts, P5.counts, sizeof P.counts) != 0 || left[0] != 0 || left[1] != 0 ||
                                      left[2] != 0;
                        for (int g = 0; g <= P.counts[0]; ++g) bad5 += P.start[g] != P5.start[g] || (g < P.counts[0] && P.ptr[g] != P5.ptr[g]);
                        for (int e = 0; e < P.counts[1]; ++e) bad5 += P.dst[e] != P5.dst[e] || P.tok[e] != P5.tok[e];
                        for (int i = 0; i < n; ++i) bad5 += P.kind[i] != P5.kind[i];
                        bad5 += std::memcmp(ring0.data(), h_rings + 5, ring0.size()) != 0;
                        bad5 += std::memcmp(q1.data(), h_xq + 5 * xq_stride, nq) != 0;
                        for (int t = 0; t < T; ++t) {   // every token's row is the FFN input
                            const float* row = h_x + (size_t) 5 * MT * H + (size_t) t * H;
                            bad5 += std::memcmp(row, x.data() + (size_t) t * H, H * 4) != 0;
                        }
                        bad5 += h_words[0] != 6 || (h_words[16] & 0xffffu) != 6 || ((h_words[16] >> 16) & 0xffu) != (uint32_t) T ||
                                ((h_words[16] >> 28) & 1u) != (np > 0 ? 1u : 0u);
                        std::snprintf(what, sizeof what, "glue ring, counted T=%d", T);
                        report(what, l, bad5, (size_t) n);
                        const auto c5 = down(d_p4, (size_t) n * H);
                        std::snprintf(what, sizeof what, "glue ring rows, counted T=%d", T);
                        report(what, l, ndiff_rows(a4, c5, rows), rows.size() * H);
                        // the landed words (an adaptive round's copies into the slots): with the layer's word at the
                        // need the rows are the launch's without the words; with the word short, the blobs are garbage
                        // until a copy on another stream puts them back and raises the word after them, and the launch
                        // must still be waiting when that starts and end with the same rows
                        {
                            unsigned int* d_lw = dmal<unsigned int>(2);
                            uint32_t* h_lw = nullptr;
                            uint8_t* h_blobs = nullptr;
                            ck(cudaHostAlloc((void**) &h_lw, 64, cudaHostAllocPortable), "pinned");
                            ck(cudaHostAlloc((void**) &h_blobs, blobs.size(), cudaHostAllocPortable), "pinned");
                            std::memcpy(h_blobs, blobs.data(), blobs.size());
                            h_lw[0] = 1u;
                            cudaStream_t sc;
                            ck(cudaStreamCreateWithFlags(&sc, cudaStreamNonBlocking), "stream");
                            cudaEvent_t e_glue, e_word;
                            ck(cudaEventCreate(&e_glue), "event");
                            ck(cudaEventCreate(&e_word), "event");
                            for (int counted = 0; counted < 2; ++counted) {
                                for (int late = 0; late < 2; ++late) {
                                    K::DmGlueArgs gl = counted ? gp : gr;
                                    gl.landed = d_lw;
                                    gl.landed_need = d_lw + 1;
                                    ck(cudaMemset(d_lw, 0, 8), "words");
                                    if (late) {
                                        ck(cudaMemcpy(d_lw + 1, h_lw, 4, cudaMemcpyHostToDevice), "need");
                                        ck(cudaMemset(dv[0].blob, 0x5a, blobs.size()), "garble");
                                    }
                                    ck(cudaMemcpy(d_pc, counts, 12, cudaMemcpyHostToDevice), "counts");
                                    ck(cudaMemsetAsync(d_p4, 0, (size_t) K::kDmCap * H * 4, s0), "memset");
                                    ck(cudaDeviceSynchronize(), "landed setup");
                                    K::dec_moe_glue(L, gl, dv[0].scr, d_p4, n, s0);
                                    ck(cudaEventRecord(e_glue, s0), "event");
                                    bool early = false;
                                    if (late) {
                                        std::this_thread::sleep_for(std::chrono::milliseconds(20));
                                        early = cudaEventQuery(e_glue) == cudaSuccess;
                                        ck(cudaMemcpyAsync(dv[0].blob, h_blobs, blobs.size(), cudaMemcpyHostToDevice, sc), "blobs back");
                                        ck(cudaMemcpyAsync(d_lw, h_lw, 4, cudaMemcpyHostToDevice, sc), "word");
                                        ck(cudaEventRecord(e_word, sc), "event");
                                    }
                                    ck(cudaStreamSynchronize(s0), "landed glue");
                                    ck(cudaStreamSynchronize(sc), "landed copies");
                                    float after = 1.0f;
                                    if (late) ck(cudaEventElapsedTime(&after, e_word, e_glue), "elapsed");
                                    const auto c6 = down(d_p4, (size_t) n * H);
                                    std::snprintf(what, sizeof what, "glue rows, landed%s%s T=%d", counted ? ", counted" : "",
                                                  late ? " late" : "", T);
                                    report(what, l, ndiff_rows(a4, c6, rows) + (early ? 1 : 0) + (after < 0.0f ? 1 : 0),
                                           rows.size() * H);
                                }
                            }
                            cudaEventDestroy(e_glue);
                            cudaEventDestroy(e_word);
                            cudaStreamDestroy(sc);
                            cudaFreeHost(h_blobs);
                            cudaFreeHost(h_lw);
                            cudaFree(d_lw);
                        }
                        cudaFree(d_pc);
                    }
                    std::memcpy(h_x + (size_t) 5 * MT * H, xm0.data(), xm0.size());
                }
                if (bench) {
                    const double ug = time_us(s0, 200, [&] { K::dec_moe_glue(L, ga, dv[0].scr, d_p4, n, s0); });
                    const double ur = time_us(s0, 200, [&] {
                        K::DmRouteArgs r1 = ra;
                        r1.mode = 1;
                        K::dec_moe_route(r1, s0);
                        K::native_expert_grouped(L, d_plan->ptr, d_plan->start, d_plan->counts, d_plan->dst, d_plan->tok,
                                                 n, n, d_xq2, dv[0].scr, d_parts2, s0);
                    });
                    unsigned int* d_lw0 = dmal<unsigned int>(2);   // landed words at their need: the check alone
                    K::DmGlueArgs gw = ga;
                    gw.landed = d_lw0;
                    gw.landed_need = d_lw0 + 1;
                    const double ul = time_us(s0, 200, [&] { K::dec_moe_glue(L, gw, dv[0].scr, d_p4, n, s0); });
                    cudaFree(d_lw0);
                    const double mb = (double) P.counts[0] * (double) L.bytes / 1e6;   // the VRAM groups' expert bytes
                    std::printf("  bench: T=%d route + grouped %.2f us, glue %.2f us, glue with landed words %.2f us (%d groups, "
                                "%.1f MB: %.0f vs %.0f GB/s)\n",
                                T, ur, ug, ul, P.counts[0], mb, mb * 1e3 / ur, mb * 1e3 / ug);
                }
                // Many lanes repeat the same resident expert. Only the first column of each token survives.
                int resident = 0;
                while (resident < NE && !pt[resident]) ++resident;
                if (resident < NE) {
                    std::vector<int32_t> repeated(n, resident);
                    ck(cudaMemcpy(d_ids, repeated.data(), n * 4, cudaMemcpyHostToDevice), "repeated ids");
                    for (int rep = 0; rep < 3; ++rep)
                        K::dec_moe_glue(L, ga, dv[0].scr, d_p4, n, s0);
                    ck(cudaStreamSynchronize(s0), "repeated glue");
                    K::DmPlan plan;
                    ck(cudaMemcpy(&plan, d_plan, sizeof plan, cudaMemcpyDeviceToHost), "repeated plan");
                    size_t errors = plan.counts[0] != 1 || plan.counts[1] != T || plan.ptr[0] != pt[resident];
                    for (int t = 0; t < T; ++t) errors += plan.tok[t] != t || plan.dst[t] != t * KK;
                    report("glue repeated expert", l, errors, (size_t) n);
                    ck(cudaMemcpy(d_ids, ids.data(), n * 4, cudaMemcpyHostToDevice), "restore ids");
                }
                cudaFree(d_pt); cudaFree(d_p4); cudaFree(d_pub);
            } else {
                std::printf("  glue: skipped (DEC_GU2=2 not set or formats)\n");
            }

            // further peers: CPU-held experts split between two more tiers (some held by several: the first tier
            // that holds one takes it); the route in one launch, split in two and inside the glue launch, against a
            // CPU reference; the combine reading their rows as it reads the first peer's
            {
                // CUDA0 keeps every other expert it held, so the peers see enough entries
                std::vector<int32_t> rr0(NE, -1), rx0(NE, -1), rx1(NE, -1);
                for (int e = 0; e < NE; ++e) {
                    if (res0[e] >= 0 && e % 2 == 0) rr0[e] = res0[e];
                    if (rr0[e] < 0 && res1[e] < 0 && e % 3 != 2) (e % 3 == 0 ? rx0 : rx1)[e] = e % NX;
                    if (e % 6 == 0) rx1[e] = e % NX;                      // x0 holds it too: x0's
                    if (res1[e] >= 0 && e % 2 == 0) rx0[e] = e % NX;      // the first peer holds it too: its
                }
                int32_t* d_rr0 = dmal<int32_t>(NE);
                int32_t* d_rx0 = dmal<int32_t>(NE);
                int32_t* d_rx1 = dmal<int32_t>(NE);
                ck(cudaMemcpy(d_rr0, rr0.data(), NE * 4, cudaMemcpyHostToDevice), "rr0");
                ck(cudaMemcpy(d_rx0, rx0.data(), NE * 4, cudaMemcpyHostToDevice), "rx0");
                ck(cudaMemcpy(d_rx1, rx1.data(), NE * 4, cudaMemcpyHostToDevice), "rx1");
                K::DmRing* xr = hmap<K::DmRing>(2);
                uint32_t* xw = hmap<uint32_t>(32);   // [0] the first further peer's doorbell, [16] the second's
                K::DmRouteArgs rx = ra;
                rx.ring_m = h_rings + 6; rx.x_m = h_x + (size_t) 6 * MT * H; rx.xq_m = h_xq + 6 * xq_stride;
                rx.ring = 7; rx.n_x = 2; rx.res0 = d_rr0;
                rx.xres[0] = d_rx0; rx.xres[1] = d_rx1;
                rx.xring_m[0] = xr; rx.xring_m[1] = xr + 1;
                rx.xseq_m[0] = xw; rx.xseq_m[1] = xw + 16;
                std::vector<int32_t> xk(n);
                int xc = 0, xp0 = 0, xn[2] = {0, 0};
                for (int i = 0; i < n; ++i) {
                    const int e = ids[i];
                    xk[i] = rr0[e] >= 0 ? 0 : res1[e] >= 0 ? 2 : rx0[e] >= 0 ? 3 : rx1[e] >= 0 ? 4 : -1;
                    xc += xk[i] < 0;
                    xp0 += xk[i] == 2;
                    if (xk[i] >= 3) ++xn[xk[i] - 3];
                }
                const int xall = xp0 + xn[0] + xn[1];
                auto rings_ok = [&](const K::DmPlan& Q, bool plan_kinds) {
                    size_t b = 0;
                    for (int i = 0; i < n; ++i) {
                        b += h_rings[6].kind[i] != xk[i] || h_rings[6].ids[i] != ids[i];
                        if (plan_kinds) b += Q.kind[i] != xk[i];
                        for (int q = 0; q < 2; ++q)
                            b += xr[q].ids[i] != ids[i] || xr[q].kind[i] != (xk[i] == 3 + q ? 2 : xk[i] >= 0 ? 0 : -1);
                    }
                    if (plan_kinds) b += Q.counts[2] != xall || Q.counts[3] != xc;
                    b += h_rings[6].n_peer != xp0 || h_rings[6].n_cpu != xc || h_rings[6].n_tok != T;
                    for (int q = 0; q < 2; ++q) {
                        const uint32_t w = xw[16 * q];
                        b += xr[q].n_peer != xn[q] || xr[q].n_tok != T || (w & 0xffffu) != 7 ||
                             ((w >> 16) & 0xffu) != (uint32_t) T || ((w >> 28) & 1u) != (xn[q] > 0 ? 1u : 0u);
                    }
                    b += h_words[0] != 7 || (h_words[16] & 0xffffu) != 7 || ((h_words[16] >> 28) & 1u) != (xp0 > 0 ? 1u : 0u);
                    return b;
                };
                auto clear_rings = [&] {
                    std::memset((void*) (h_rings + 6), 0, sizeof(K::DmRing));
                    std::memset((void*) xr, 0, 2 * sizeof(K::DmRing));
                    h_words[0] = h_words[16] = 0;
                    xw[0] = xw[16] = 0;
                };
                clear_rings();
                K::dec_moe_route(rx, s0);
                ck(cudaStreamSynchronize(s0), "route, further peers");
                K::DmPlan PX;
                ck(cudaMemcpy(&PX, d_plan, sizeof PX, cudaMemcpyDeviceToHost), "plan");
                size_t bx = rings_ok(PX, true);
                if (xall > 0) bx += std::memcmp(down((const uint8_t*) d_xq2, (size_t) T * H / 32 * 36).data(),
                                                h_xq + 6 * xq_stride, (size_t) T * H / 32 * 36) != 0;
                std::snprintf(what, sizeof what, "route, peers T=%d (%d+%d+%d)", T, xp0, xn[0], xn[1]);
                report(what, l, bx, (size_t) n);
                const std::vector<uint8_t> rbytes((const uint8_t*) (h_rings + 6), (const uint8_t*) (h_rings + 7));
                const std::vector<uint8_t> xbytes((const uint8_t*) xr, (const uint8_t*) (xr + 2));
                {   // split: mode 1 then mode 2 leave the same rings and words
                    clear_rings();
                    void* d_pub = dmal<uint8_t>(xq_stride);
                    K::DmRouteArgs r1 = rx, r2 = rx;
                    r1.mode = 1; r2.mode = 2; r2.xq_pub = d_pub;
                    K::dec_moe_route(r1, s0);
                    K::dec_moe_route(r2, s0);
                    ck(cudaStreamSynchronize(s0), "split route, further peers");
                    size_t b2 = rings_ok(PX, false);
                    b2 += std::memcmp(rbytes.data(), h_rings + 6, rbytes.size()) != 0;
                    b2 += std::memcmp(xbytes.data(), xr, xbytes.size()) != 0;
                    cudaFree(d_pub);
                    std::snprintf(what, sizeof what, "split route, peers T=%d", T);
                    report(what, l, b2, (size_t) n);
                }
                if (K::dec_moe_glue_ok(L)) {   // the ring's work inside the gate/up launch
                    std::vector<unsigned long long> pt(NE);
                    for (int e = 0; e < NE; ++e)
                        pt[e] = rr0[e] >= 0 ? (unsigned long long) (dv[0].blob + (size_t) rr0[e] * L.bytes) : 0ull;
                    unsigned long long* d_pt = dmal<unsigned long long>(NE);
                    ck(cudaMemcpy(d_pt, pt.data(), NE * 8, cudaMemcpyHostToDevice), "ptab");
                    float* d_p4 = dmal<float>((size_t) K::kDmCap * H);
                    clear_rings();
                    ck(cudaMemsetAsync(d_plan, 0xee, sizeof(K::DmPlan), s0), "memset");
                    K::DmGlueArgs gx;
                    gx.ids = d_ids; gx.ptab = d_pt; gx.n_tok = T; gx.k = (int) KK; gx.n_expert = (int) NE;
                    gx.plan = d_plan; gx.xq = d_xq2;
                    gx.ring_on = true; gx.ring = rx; gx.ring.mode = 2; gx.ring.kinds = true;
                    K::dec_moe_glue(L, gx, dv[0].scr, d_p4, n, s0);
                    ck(cudaStreamSynchronize(s0), "glue ring, further peers");
                    K::DmPlan PG;
                    ck(cudaMemcpy(&PG, d_plan, sizeof PG, cudaMemcpyDeviceToHost), "plan");
                    size_t b3 = rings_ok(PG, true);
                    b3 += std::memcmp(xbytes.data(), xr, xbytes.size()) != 0;
                    std::snprintf(what, sizeof what, "glue ring, peers T=%d", T);
                    report(what, l, b3, (size_t) n);
                    cudaFree(d_pt); cudaFree(d_p4);
                    ck(cudaMemcpy(d_plan, &PX, sizeof PX, cudaMemcpyHostToDevice), "plan back");
                }
                // the combine: further peers' rows read from the peers' rows as the first peer's (kinds 3, 4 as 2)
                ck(cudaMemsetAsync(d_parts, 0xff, (size_t) K::kDmCap * H * 4, s0), "memset");
                K::native_expert_grouped(L, d_plan->ptr, d_plan->start, d_plan->counts, d_plan->dst, d_plan->tok, n, n,
                                         d_xq2, dv[0].scr, d_parts, s0);
                float* d_ba = dmal<float>((size_t) MT * H);
                float* d_bb = dmal<float>((size_t) MT * H);
                K::DmPlan PO = PX;
                for (int i = 0; i < n; ++i) if (PO.kind[i] >= 3) PO.kind[i] = 2;
                K::DmPlan* d_po = dmal<K::DmPlan>(1);
                ck(cudaMemcpy(d_po, &PO, sizeof PO, cudaMemcpyHostToDevice), "plan, one peer");
                size_t b4 = 0;
                for (int tagged = 0; tagged < 2; ++tagged) {
                    const volatile uint32_t* td = tagged ? h_words + 32 : nullptr;
                    h_words[32] = 7;
                    std::memcpy(h_peer, peer.data(), peer.size() * 4);
                    K::dec_moe_combine(d_parts, h_peer, h_cpu, d_plan, d_w, d_sh, d_ba, H, KK, T, nullptr, nullptr, 7, s0,
                                       tagged != 0, td);
                    ck(cudaStreamSynchronize(s0), "combine, further peers");
                    std::memcpy(h_peer, peer.data(), peer.size() * 4);
                    K::dec_moe_combine(d_parts, h_peer, h_cpu, d_po, d_w, d_sh, d_bb, H, KK, T, nullptr, nullptr, 7, s0,
                                       tagged != 0, td);
                    ck(cudaStreamSynchronize(s0), "combine, one peer");
                    const auto ca = down(d_ba, (size_t) T * H), cb = down(d_bb, (size_t) T * H);
                    for (size_t i = 0; i < ca.size(); ++i) b4 += std::memcmp(&ca[i], &cb[i], 4) != 0;
                }
                std::memcpy(h_peer, peer.data(), peer.size() * 4);
                std::snprintf(what, sizeof what, "combine, peers T=%d", T);
                report(what, l, b4, (size_t) 2 * T * H);
                cudaFree(d_ba); cudaFree(d_bb); cudaFree(d_po); cudaFree(d_rr0); cudaFree(d_rx0); cudaFree(d_rx1);
                cudaFreeHost(xr); cudaFreeHost(xw);
                ck(cudaMemcpy(d_plan, &P, sizeof P, cudaMemcpyHostToDevice), "plan back");   // the checks below read it
            }

            // the fused VRAM call vs native_expert_grouped (d_parts2 holds the grouped rows); its shared rows hold
            // the persistent kernels run a group past a tile of 12 entries in tiles, so every window the tail holds runs here
            if (peer_ok) {
                float* d_p3 = dmal<float>((size_t) K::kDmCap * H);
                ck(cudaMemsetAsync(d_p3, 0, (size_t) K::kDmCap * H * 4, s0), "memset");
                K::dec_moe_vram(L, d_plan, d_xq2, d_vscr, d_p3, d_vsync, s0);
                ck(cudaStreamSynchronize(s0), "vram");
                const auto a3 = down(d_parts2, (size_t) n * H), b3 = down(d_p3, (size_t) n * H);
                std::vector<int> rows;
                for (int i = 0; i < n; ++i) if (kind[i] == 0) rows.push_back(i);
                std::snprintf(what, sizeof what, "fused VRAM T=%d (%d groups)", T, P.counts[0]);
                report(what, l, ndiff_rows(a3, b3, rows), rows.size() * H);
                ck(cudaMemsetAsync(d_p3, 0, (size_t) K::kDmCap * H * 4, s0), "memset");
                for (int kind : {1, 2, 3}) {
                    // the TMA kernel stages 8 gate/up or 32 down rows in 11776 bytes: wider rows have no such kernel
                    if (kind == 1 && (L.gu_row * 8 > 11776 || L.d_row * 32 > 11776)) continue;
                    // its shared rows hold 12 entries of a group: a wider window's group has no such kernel
                    if (kind == 1 && T > 12) continue;
                    // Reuse the same completion counters across launches. Poison rows so a stale
                    // gate/up completion cannot pass by leaving the previous result in place.
                    for (int pass = 0; pass < 3; ++pass) {
                        ck(cudaMemsetAsync(d_p3, 0xff, (size_t) K::kDmCap * H * 4, s0), "memset");
                        K::dec_moe_vram(L, d_plan, d_xq2, d_vscr, d_p3, d_vsync, s0, kind, n);
                        ck(cudaStreamSynchronize(s0), "vram kind");
                        const auto t3 = down(d_p3, (size_t) n * H);
                        std::snprintf(what, sizeof what, "VRAM kind %d T=%d (%d groups) pass %d", kind, T, P.counts[0], pass);
                        report(what, l, ndiff_rows(a3, t3, rows), rows.size() * H);
                    }
                }
                cudaFree(d_p3);
            }
            if (bench && T == 3 && peer_ok) {
                // eight copies of the blobs (past the L2), the route kernel pointing each call at the next one
                uint8_t* big = dmal<uint8_t>(8 * blobs.size());
                for (int c = 0; c < 8; ++c)
                    ck(cudaMemcpy(big + c * blobs.size(), blobs.data(), blobs.size(), cudaMemcpyHostToDevice), "big");
                int rot = 0;
                auto route = [&] {
                    K::DmRouteArgs rb = ra;
                    rb.cache_base = big + (size_t) (rot++ % 8) * blobs.size();
                    K::dec_moe_route(rb, s0);
                };
                const double r0 = time_us(s0, 200, route);
                const double ug = time_us(s0, 200, [&] {
                    route();
                    K::native_expert_grouped(L, d_plan->ptr, d_plan->start, d_plan->counts, d_plan->dst, d_plan->tok,
                                             n, n, d_xq2, dv[0].scr, d_parts, s0);
                }) - r0;
                const double uf = time_us(s0, 200, [&] { route(); K::dec_moe_vram(L, d_plan, d_xq2, d_vscr, d_parts, d_vsync, s0); }) - r0;
                // the bulk-copy kernel stages 8 gate/up and 32 down rows: formats with wider rows are not timed (nan)
                const bool tma_fits = L.gu_row * 8 <= 11776 && L.d_row * 32 <= 11776;
                const double ut = !tma_fits ? std::nan("") :
                    time_us(s0, 200, [&] { route(); K::dec_moe_vram(L, d_plan, d_xq2, d_vscr, d_parts, d_vsync, s0, 1); }) - r0;
                const double u2 = time_us(s0, 200, [&] { route(); K::dec_moe_vram(L, d_plan, d_xq2, d_vscr, d_parts, d_vsync, s0, 2, n); }) - r0;
                const double u4 = time_us(s0, 200, [&] { route(); K::dec_moe_vram(L, d_plan, d_xq2, d_vscr, d_parts, d_vsync, s0, 3, n); }) - r0;
                auto phase = [&](int ph) {
                    K::native_expert_set_mode(-1, ph);
                    const double u = time_us(s0, 200, [&] {
                        route();
                        K::native_expert_grouped(L, d_plan->ptr, d_plan->start, d_plan->counts, d_plan->dst, d_plan->tok,
                                                 n, n, d_xq2, dv[0].scr, d_parts, s0);
                    }) - r0;
                    K::native_expert_set_mode(-1, 0);
                    return u;
                };
                const double ugu = phase(1), udn = phase(2);
                std::printf("  bench: grouped phases: gate/up+SwiGLU %.1f us (%.0f GB/s), down %.1f us (%.0f GB/s)\n", ugu,
                            P.counts[0] * (double) (2 * L.up_off) / ugu / 1e3, udn,
                            P.counts[0] * (double) (L.bytes - L.down_off) / udn / 1e3);
                const double gb = P.counts[0] * (double) L.bytes / 1e3;
                std::printf("  bench: VRAM share T=%d, %d groups (%d entries, %.1f MB), past the L2: route %.1f us | "
                            "grouped %.1f us %.0f GB/s | fused %.1f us %.0f GB/s | TMA %.1f us %.0f GB/s | PF1 %.1f us %.0f GB/s | "
                            "PF2 %.1f us %.0f GB/s\n",
                            T, P.counts[0], P.counts[1], gb / 1e3, r0, ug, gb / ug, uf, gb / uf, ut, gb / ut, u2, gb / u2, u4, gb / u4);
                cudaFree(big);
            }
}

}  // namespace dec_moe_parity_test
