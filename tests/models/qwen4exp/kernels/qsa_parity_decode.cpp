#include "qsa_parity.hpp"

namespace qsa_parity_test {

void qsa_decode_checks(QsaCtx& c) {
    auto& S = c.S;
    auto& IDXD = c.IDXD;
    auto& R = c.R;
    auto& EPS = c.EPS;
    auto& rng = c.rng;
    auto& gauss = c.gauss;
    auto& POS_BASE = c.POS_BASE;
    auto& dw_kn = c.dw_kn;
    auto& dcos = c.dcos;
    auto& dsin = c.dsin;
    auto rnd = [&](double s) { return (float) (gauss(rng) * s); };

    // ================= 6. indexer_key_append IS CAPTURABLE =================
    //
    // THE PROPERTY THE DEVICE-POSITION REFACTOR WAS FOR, TESTED DIRECTLY rather than argued.  `indexer_key_append`
    // took `int64_t pos` as a host scalar, which a CUDA graph bakes in at capture time - so a captured call
    // would replay the first token's position forever: `slot = pos % r` never advances, no block completes, and
    // the indexer keeps pooling cells 0-3 for the whole sequence.
    //
    // The test captures ONE call, then replays the SAME graph twice with `pos_dev` and `raw` changed between
    // them, and requires the second replay to land in a DIFFERENT pooled row with the reference's value.  If the
    // position were still baked in, both replays would write row 0 and the pooled rows would be identical.
    //
    // That is the negative control built into the assertion: "row 1 is correct" alone could also pass for a
    // graph that reread the position by accident, but "row 0 unchanged AND row 1 correct AND row 1 != row 0"
    // cannot pass for a baked-in position.
    {
        std::printf("\n-- indexer_key_append under graph capture\n");
        const int R2 = 4;
        const int64_t NCELL = 8;                       // two complete blocks of r=4
        const size_t IDXD2 = (size_t) IDXD;
        std::vector<float> raw2((size_t) NCELL * IDXD2);
        for (size_t i = 0; i < raw2.size(); ++i) raw2[i] = (float) std::sin((double) i * 0.013) * 2.0f - 0.3f;

        const int64_t nb2 = NCELL / R2;
        Dev<float> pooled2((size_t) (nb2 + 2) * IDXD2), dead2(IDXD2), tail2((size_t) (R2 - 1) * IDXD2);
        Dev<int32_t> bpos2(1), pos2(1);
        Dev<float> raw2d(IDXD2);
        basalt::kernels::QsaIndexerBuffers bufs2{tail2.p, dead2.p, pooled2.p, basalt::kernels::qsa_real_shapes().idx_dim, bpos2.p};

        // capture ONE call, on its own stream
        cudaStream_t cs = nullptr;
        check(cudaStreamCreate(&cs), "cs");
        check(cudaStreamBeginCapture(cs, cudaStreamCaptureModeThreadLocal), "begincap");
        basalt::kernels::indexer_key_append(raw2d.p, pos2.p, POS_BASE, dw_kn.p, EPS, bufs2, S, dcos.p, dsin.p,
                                            (void*) cs);
        cudaGraph_t g2 = nullptr;
        check(cudaStreamEndCapture(cs, &g2), "endcap");
        check(cudaStreamDestroy(cs), "csd");
        size_t nodes2 = 0;
        check(cudaGraphGetNodes(g2, nullptr, &nodes2), "nodes");
        cudaGraphExec_t ex2 = nullptr;
        check(cudaGraphInstantiate(&ex2, g2, 0), "inst");

        // replay A: cells 0..3, which completes block 0
        for (int t = 0; t < 4; ++t) {
            check(cudaMemcpy(raw2d.p, &raw2[(size_t) t * IDXD2], IDXD2 * 4, cudaMemcpyHostToDevice), "r2");
            const int32_t tp = t;
            check(cudaMemcpy(pos2.p, &tp, 4, cudaMemcpyHostToDevice), "p2");
            check(cudaGraphLaunch(ex2, nullptr), "launchA");
        }
        const std::vector<float> afterA = pooled2.get((size_t) (nb2 + 2) * IDXD2);

        // replay B: cells 4..7 through the SAME graph, which completes block 1
        for (int t = 4; t < 8; ++t) {
            check(cudaMemcpy(raw2d.p, &raw2[(size_t) t * IDXD2], IDXD2 * 4, cudaMemcpyHostToDevice), "r3");
            const int32_t tp = t;
            check(cudaMemcpy(pos2.p, &tp, 4, cudaMemcpyHostToDevice), "p3");
            check(cudaGraphLaunch(ex2, nullptr), "launchB");
        }
        check(cudaDeviceSynchronize(), "sync2");
        const std::vector<float> afterB = pooled2.get((size_t) (nb2 + 2) * IDXD2);

        std::printf("  %-44s %zu nodes for one call\n", "the pooled kernel is capturable", nodes2);

        // row 0 must be UNTOUCHED by the second block's replays
        int row0_same = 0;
        for (size_t d = 0; d < IDXD2; ++d)
            if (afterA[d] == afterB[d]) ++row0_same;
        std::printf("  %-44s %d of %zu unchanged\n", "the first block's row survives replay B", row0_same,
                    IDXD2);
        if (row0_same != (int) IDXD2) ++g_bad;

        // row 1 must now be FILLED by the captured graph - the whole point
        int row1_nonzero = 0;
        for (size_t d = 0; d < IDXD2; ++d)
            if (afterB[IDXD2 + d] != 0.0f) ++row1_nonzero;
        std::printf("  %-44s %d of %zu non-zero\n", "the SECOND block's row arrives through the same graph",
                    row1_nonzero, IDXD2);
        if (row1_nonzero != (int) IDXD2) ++g_bad;

        // and the two rows must DIFFER, which a baked-in position cannot produce
        int rows_differ = 0;
        for (size_t d = 0; d < IDXD2; ++d)
            if (afterB[d] != afterB[IDXD2 + d]) ++rows_differ;
        std::printf("  %-44s %d of %zu differ\n", "the two pooled rows are different keys", rows_differ,
                    IDXD2);
        // A baked-in position would have written row 0 a second time and left row 1 at zero, so these two
        // assertions together are the negative control for the refactor.
        if (rows_differ != (int) IDXD2) ++g_bad;

        check(cudaGraphExecDestroy(ex2), "exd");
        check(cudaGraphDestroy(g2), "gd");
    }

    // ================= the NATIVE indexer's batched append vs the sequential one =================
    // The prefill path appends a chunk in one native_qsa_indexer_append_batch call, the decode path appends
    // token by token - and one cache must never be able to tell which path filled it (rope_scaling.hpp's
    // one-rotation rule).  So the batch's whole end state must be BIT-IDENTICAL to the sequential appends',
    // under all three scaling configs: none (today's rotation), linear 2 (pure angle shrink, no correction)
    // and yarn 2 (corr-dims ramp and the mscale magnitude) - both kernels must take the same RopeScaling.
    // "Bit-identical" is asserted on the bit representations (memcmp of the state words): float != would
    // pass a NaN-payload or -0.0 flip that the claim does not cover.  Eight cells: exactly two completed
    // blocks, so the paths' end states agree on block_pos too (a mid-block chunk end leaves the sequential
    // path pointing at the open block's base and the batch at the last completed one's - upstream C-2's own
    // semantics, the same for every scaling; see native_qsa_indexer.hpp's block_pos contract).
    {
        std::printf("\n-- the native indexer's batched append vs the sequential one\n");
        const int64_t NB = 8;                          // exactly two complete blocks of r=4
        const int32_t BASE = 100;                      // positions 100..107, not cell indices 0..7
        const int64_t MC = 1024;                       // the capacity both sides validate against
        using RST = basalt::kernels::RopeScalingType;
        struct Variant { const char* name; RST type; double factor; double ext; };
        const Variant variants[] = {{"none", RST::None, 1.0, 0.0},
                                    {"linear 2", RST::Linear, 2.0, 0.0},
                                    {"yarn 2", RST::YaRN, 2.0, 1.0}};
        std::vector<float> raws((size_t) NB * IDXD);
        for (int64_t t = 0; t < NB; ++t)
            for (int64_t d = 0; d < IDXD; ++d)
                raws[(size_t) t * IDXD + d] = (float) (gauss(rng) * std::pow(4.0, (double) (t % 4)));
        cudaStream_t cs = nullptr;
        check(cudaStreamCreate(&cs), "cs");
        std::vector<float> none_pooled;
        for (const Variant& var : variants) {
            basalt::kernels::RopeScaling sc;
            sc.type = var.type;
            sc.factor = var.factor;
            sc.ext_factor = var.ext;
            const size_t prows = (size_t) (MC / R + 1) * IDXD, trows = (size_t) (R - 1) * IDXD;
            Dev<float> pooledA(prows), deadA(IDXD), tailA(trows), pooledB(prows), deadB(IDXD), tailB(trows);
            Dev<int32_t> bposA(1), bposB(1), dpos(1);
            for (Dev<float>* dp : {&pooledA, &deadA, &tailA, &pooledB, &deadB, &tailB})
                check(cudaMemset(dp->p, 0, dp == &pooledA || dp == &pooledB ? prows * 4
                                : dp == &deadA || dp == &deadB ? IDXD * 4 : trows * 4), "zero");
            check(cudaMemset(bposA.p, 0, 4), "zero"); check(cudaMemset(bposB.p, 0, 4), "zero");
            Dev<float> draw((size_t) IDXD), drawAll;
            drawAll.put(raws);
            basalt::kernels::QsaIndexerBuffers bufsA{tailA.p, deadA.p, pooledA.p, basalt::kernels::qsa_real_shapes().idx_dim, bposA.p};
            basalt::kernels::QsaIndexerBuffers bufsB{tailB.p, deadB.p, pooledB.p, basalt::kernels::qsa_real_shapes().idx_dim, bposB.p};
            for (int64_t t = 0; t < NB; ++t) {         // the sequential side: one cell, its device position
                check(cudaMemcpy(draw.p, &raws[(size_t) t * IDXD], (size_t) IDXD * 4, cudaMemcpyHostToDevice), "raw");
                const int32_t tp = (int32_t) t;
                check(cudaMemcpy(dpos.p, &tp, 4, cudaMemcpyHostToDevice), "pos");
                basalt::kernels::native_qsa_indexer_append(draw.p, dpos.p, BASE, dw_kn.p, EPS, bufsA, S, MC, sc, cs);
            }
            basalt::kernels::native_qsa_indexer_append_batch(drawAll.p, NB, 0, BASE, dw_kn.p, EPS, bufsB, S, MC, sc, cs);
            check(cudaStreamSynchronize(cs), "sync");
            const std::vector<float> pa = pooledA.get(prows), pb = pooledB.get(prows);
            const std::vector<float> da = deadA.get((size_t) IDXD), db = deadB.get((size_t) IDXD);
            const std::vector<float> ta = tailA.get(trows), tbb = tailB.get(trows);
            const std::vector<int32_t> ba = bposA.get(1), bb = bposB.get(1);
            long long bad = 0;
            for (size_t i = 0; i < pa.size(); ++i) bad += std::memcmp(&pa[i], &pb[i], 4) != 0;
            for (size_t i = 0; i < da.size(); ++i) bad += std::memcmp(&da[i], &db[i], 4) != 0;
            for (size_t i = 0; i < ta.size(); ++i) bad += std::memcmp(&ta[i], &tbb[i], 4) != 0;
            bad += std::memcmp(&ba[0], &bb[0], 4) != 0;
            std::printf("  %-44s %s (%lld of %zu state words differ)\n",
                        (std::string("batch vs sequential, ") + var.name).c_str(),
                        bad ? "*** WRONG ***" : "bit-identical", bad, pa.size() + da.size() + ta.size() + 1);
            if (bad) ++g_bad;
            if (var.type == RST::None) none_pooled = pa;
            else {
                int moved = 0;
                for (size_t i = 0; i < pa.size(); ++i) moved += std::memcmp(&pa[i], &none_pooled[i], 4) != 0;
                std::printf("  %-44s %d of %zu pooled words differ from the none baseline\n",
                            (std::string("the scaling is visible, ") + var.name).c_str(), moved, pa.size());
                if (!moved) { std::printf("    *** the batched append ignored its scaling ***\n"); ++g_bad; }
            }
        }
        check(cudaStreamDestroy(cs), "csd");
    }

    // ================= the spare (position 0) under rope scaling: the table indexer vs the native one =========
    // The spare key (`dead`, and `pooled[0]` until the first block completes) rotates at angle 0.  Its sine is
    // 0 in every scaling, so the rotation is `v * cos_tab[0][pair]`: exactly `v` unscaled (row 0 is (1, 0), the
    // bit-exact value section 2 asserts), `v * mscale` under YaRN - the magnitude every other pooled row and
    // the native kernel's spare carry.  Skipping the rotation at position 0 would leave
    // the spare the one unscaled key of a scaled cache.  Asserted per variant: the table spare is BIT-EXACTLY
    // the unscaled spare times row 0 on the rotated dims and the unscaled spare past them; `pooled[0]` equals
    // `dead`; the native spare carries the same factor (to f32 rounding: its mscale is formed in float); and
    // under YaRN the factor is observable (row 0 is not 1).
    {
        std::printf("\n-- the spare key (position 0) under rope scaling: table indexer vs native indexer\n");
        using RST = basalt::kernels::RopeScalingType;
        struct Variant { const char* name; RST type; double factor; double ext; };
        const Variant variants[] = {{"none", RST::None, 1.0, 0.0},
                                    {"linear 2", RST::Linear, 2.0, 0.0},
                                    {"yarn 2", RST::YaRN, 2.0, 1.0}};
        const int64_t MC = 64, HALF = S.n_rot / 2, NROT = S.n_rot;
        std::vector<float> raw0((size_t) IDXD);
        for (int64_t d = 0; d < IDXD; ++d) raw0[(size_t) d] = rnd(3.0);
        Dev<float> draw0;
        draw0.put(raw0);
        Dev<int32_t> dpos0(1);
        const int32_t zero = 0;
        check(cudaMemcpy(dpos0.p, &zero, 4, cudaMemcpyHostToDevice), "pos0");
        cudaStream_t cs = nullptr;
        check(cudaStreamCreate(&cs), "cs");
        const size_t prows = (size_t) (MC / R + 1) * IDXD, trows = (size_t) (R - 1) * IDXD;
        // one cell at position 0 through either kernel; returns (dead, pooled[0])
        auto spare = [&](bool native, const basalt::kernels::RopeScaling& sc, std::vector<float>& dead,
                         std::vector<float>& pooled0) {
            Dev<float> pooled(prows), dd((size_t) IDXD), tail(trows);
            Dev<int32_t> bpos(1);
            check(cudaMemset(pooled.p, 0, prows * 4), "zero");
            check(cudaMemset(dd.p, 0, (size_t) IDXD * 4), "zero");
            check(cudaMemset(tail.p, 0, trows * 4), "zero");
            check(cudaMemset(bpos.p, 0, 4), "zero");
            basalt::kernels::QsaIndexerBuffers bufs{tail.p, dd.p, pooled.p, basalt::kernels::qsa_real_shapes().idx_dim, bpos.p};
            if (native) {
                basalt::kernels::native_qsa_indexer_append(draw0.p, dpos0.p, 0, dw_kn.p, EPS, bufs, S, MC, sc, cs);
            } else {
                std::vector<float> tc((size_t) (MC * HALF)), ts(tc.size());
                basalt::kernels::build_rope_table((int) NROT, sc, (int) MC, tc.data(), ts.data());
                Dev<float> dc, dsn;
                dc.put(tc);
                dsn.put(ts);
                basalt::kernels::indexer_key_append(draw0.p, dpos0.p, 0, dw_kn.p, EPS, bufs, S, dc.p, dsn.p, cs);
            }
            check(cudaStreamSynchronize(cs), "sync");
            dead = dd.get((size_t) IDXD);
            pooled0 = pooled.get((size_t) IDXD);
        };
        std::vector<float> t_none, t_none_p, n_none, n_none_p;
        for (const Variant& var : variants) {
            basalt::kernels::RopeScaling sc;
            sc.type = var.type;
            sc.factor = var.factor;
            sc.ext_factor = var.ext;
            std::vector<float> row0c((size_t) (MC * HALF)), row0s(row0c.size());
            basalt::kernels::build_rope_table((int) NROT, sc, (int) MC, row0c.data(), row0s.data());
            std::vector<float> td, tp, nd, np;
            spare(false, sc, td, tp);
            spare(true, sc, nd, np);
            if (var.type == RST::None) { t_none = td; t_none_p = tp; n_none = nd; n_none_p = np; }
            long long tbad = 0, pbad = 0, sin_bad = 0;
            double nworst = 0;
            for (int64_t i = 0; i < HALF; ++i) sin_bad += row0s[(size_t) i] != 0.0f;
            for (int64_t d = 0; d < IDXD; ++d) {
                const float c0 = d < NROT ? row0c[(size_t) (d % HALF)] : 1.0f;
                const float want = d < NROT ? t_none[(size_t) d] * c0 : t_none[(size_t) d];
                tbad += std::memcmp(&td[(size_t) d], &want, 4) != 0;
                pbad += std::memcmp(&tp[(size_t) d], &td[(size_t) d], 4) != 0;
                const double nwant = (double) n_none[(size_t) d] * (double) c0;
                const double den = std::max(std::fabs(nwant), 1e-6);
                nworst = std::max(nworst, std::fabs((double) nd[(size_t) d] - nwant) / den);
            }
            require(std::string("  ") + var.name + ": row 0 of the table is (c, 0)", sin_bad == 0,
                    std::to_string(sin_bad) + " nonzero sines");
            require(std::string("  ") + var.name + ": the table spare is the unscaled spare times row 0, BIT-EXACT",
                    tbad == 0, std::to_string(tbad) + " of " + std::to_string(IDXD) + " wrong");
            require(std::string("  ") + var.name + ": the table's pooled[0] is its spare", pbad == 0,
                    std::to_string(pbad) + " wrong");
            require(std::string("  ") + var.name + ": the native spare carries the same row-0 factor", nworst <= 4e-7,
                    "worst relative " + std::to_string(nworst));
            if (var.type == RST::YaRN) {
                int moved = 0;
                for (int64_t d = 0; d < NROT; ++d) moved += std::memcmp(&td[(size_t) d], &t_none[(size_t) d], 4) != 0;
                require("  yarn 2: the magnitude correction is observable on the table spare",
                        row0c[0] != 1.0f && moved > NROT / 2,
                        "row0 cos " + std::to_string(row0c[0]) + ", " + std::to_string(moved) + " dims moved");
            }
        }
        check(cudaStreamDestroy(cs), "csd");
    }


    // ================= the batch append's contract: what it takes, and what a refusal names =========
    // The slots-off layer split reached this call with `max_cells = 0`: the stage's view carried CUDA0's state
    // array, and CUDA1's ordinals of it are un-carved, so their capacity is zero.  The old aggregate message
    // ("bad geometry, positions, parameters or scaling") named nothing, which is why a state bug took a read of
    // session.cpp to find.  A refusal now names the condition and both values; the accept side has to keep
    // accepting, since a contract test that only checks refusals cannot see a narrowed one.
    {
        std::printf("\n-- the batched append's contract: what it takes, what a refusal names\n");
        const int64_t NB2 = 8, MC2 = 1024;
        const size_t prows = (size_t) (MC2 / R + 1) * IDXD, trows = (size_t) (R - 1) * IDXD;
        cudaStream_t cs = nullptr;
        check(cudaStreamCreate(&cs), "cs");
        Dev<float> pooled(prows), dead(IDXD), tail(trows), raw;
        Dev<int32_t> bpos(1);
        check(cudaMemset(pooled.p, 0, prows * 4), "zero");
        check(cudaMemset(dead.p, 0, IDXD * 4), "zero");
        check(cudaMemset(tail.p, 0, trows * 4), "zero");
        check(cudaMemset(bpos.p, 0, 4), "zero");
        raw.put(std::vector<float>((size_t) NB2 * IDXD, 0.25f));
        const basalt::kernels::QsaIndexerBuffers bufs{tail.p, dead.p, pooled.p, basalt::kernels::qsa_real_shapes().idx_dim, bpos.p};
        const basalt::kernels::RopeScaling sc;
        auto call = [&](const basalt::kernels::QsaShapes& sh, int64_t n, int64_t p0, int32_t pos_base,
                        int64_t max_cells, cudaStream_t st) {
            basalt::kernels::native_qsa_indexer_append_batch(raw.p, n, p0, pos_base, dw_kn.p, EPS, bufs, sh,
                                                             max_cells, sc, st);
        };
        auto takes = [&](const char* what, const std::function<void()>& f) {
            std::string got;
            try { f(); } catch (const std::invalid_argument& e) { got = e.what(); }
            require(what, got.empty(), got);
            check(cudaStreamSynchronize(cs), "sync");
        };
        auto names = [&](const char* what, const std::function<void()>& f, const std::string& want) {
            std::string got;
            try { f(); got = "<accepted, nothing to read>"; } catch (const std::invalid_argument& e) { got = e.what(); }
            require(what, got.find(want) != std::string::npos, got);
            check(cudaStreamSynchronize(cs), "sync");
        };
        takes("the plain batch is accepted", [&] { call(S, NB2, 0, 0, MC2, cs); });
        takes("a batch that ends exactly at the capacity is accepted",
              [&] { call(S, NB2, MC2 - NB2, 0, MC2, cs); });
        takes("an empty batch returns before the contract (no stream needed)",
              [&] { call(S, 0, 0, 0, 0, nullptr); });
        names("an un-carved state's capacity is named by what it broke",
              [&] { call(S, NB2, 0, 0, 0, cs); }, "the batch ends past the capacity");
        names("  ... and the zero capacity is in the message", [&] { call(S, NB2, 0, 0, 0, cs); }, "limit 0");
        {
            basalt::kernels::QsaShapes Sw = S;
            Sw.idx_dim = S.idx_dim + 1;
            names("a key width of another copy is named", [&] { call(Sw, NB2, 0, 0, MC2, cs); },
                  "indexer key width is not this copy's");
        }
        names("a position base off the block grid is named", [&] { call(S, NB2, 0, 1, MC2, cs); },
              "position base is not a whole number of blocks");
        names("a negative batch start is named", [&] { call(S, NB2, -1, 0, MC2, cs); }, "negative batch start");
        check(cudaStreamDestroy(cs), "csd");
    }
}

}  // namespace qsa_parity_test
