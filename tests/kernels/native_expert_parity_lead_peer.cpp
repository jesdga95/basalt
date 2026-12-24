// tests/kernels/native_expert_parity_lead_peer.cpp - a second card's expert input against the main card's, on one card.
// The main card quantizes an expert's input with native_quantize_q8_1, which is built with fast math. A second card uses
// quantize_q8_1_rows, which is not, unless it is asked for the main card's instructions (`lead_fm`: what a model's second
// card runs). Checks:
//   (1) lead_fm writes the bits native_quantize_q8_1 writes, in every block of a few million (the plain quantizer differs from
//       them in about 2e-5 of the blocks, by one code: counted and printed, not a failure),
//   (2) an expert's rows on lead_fm's blocks are the rows on the main card's blocks, on random rows and on the rows the plain
//       quantizer differs on (where the plain quantizer's rows differ too: counted),
//   (3) one expert's rows do not depend on the plan around it (group and entry capacities), or on dependent against plain
//       launches,
//   (4) a deterministic boundary row where plain and lead_fm differ by one code (same scale/sum word): the expert's row
//       on lead_fm's blocks matches the main card's, and on the plain blocks differs.
// The hashes printed are for comparing cards: the same seeds give the same floats.
#include "native_expert_parity.hpp"

#include "basalt/kernels/native_mmvq.hpp"

namespace native_expert_parity_test {
namespace {

uint64_t fnv(const void* p, size_t n) {
    uint64_t h = 1469598103934665603ull;
    for (size_t i = 0; i < n; ++i) h = (h ^ ((const uint8_t*) p)[i]) * 1099511628211ull;
    return h;
}

constexpr size_t kBlock = 36;   // block_q8_1: half2 ds, 32 codes

// native_quantize_q8_1 takes at most 320 columns a call: the rows in calls of 256, as a window's
void lead_quantize(const float* x, void* y, int rows, int64_t width, cudaStream_t s) {
    for (int r = 0; r < rows; r += 256) {
        const int c = std::min(256, rows - r);
        basalt::kernels::native_quantize_q8_1(x + (size_t) r * width, (uint8_t*) y + (size_t) r * width / 32 * kBlock,
                                              (int) width, c, s);
    }
}

// the blocks of `a` and `b` that differ; with `what`, one line says how (scale/sum word, codes)
size_t compare_blocks(const std::vector<uint8_t>& a, const std::vector<uint8_t>& b, const char* what) {
    const size_t nb = a.size() / kBlock;
    size_t ds = 0, qs = 0, codes = 0, diff = 0;
    int maxd = 0;
    for (size_t i = 0; i < nb; ++i) {
        const uint8_t* pa = a.data() + i * kBlock;
        const uint8_t* pb = b.data() + i * kBlock;
        const bool d = std::memcmp(pa, pb, 4) != 0;
        size_t c = 0;
        for (size_t j = 4; j < kBlock; ++j) {
            if (pa[j] == pb[j]) continue;
            ++c;
            maxd = std::max(maxd, std::abs((int) (int8_t) pa[j] - (int) (int8_t) pb[j]));
        }
        ds += d;
        qs += c > 0;
        codes += c;
        diff += d || c > 0;
    }
    if (what)
        std::printf("    %-24s %zu of %zu blocks differ (scale/sum %zu, codes %zu blocks, %zu codes, max step %d)\n", what, diff, nb,
                    ds, qs, codes, maxd);
    return diff;
}

}  // namespace

int check_lead_peer(cudaStream_t s) {
    namespace K = basalt::kernels;
    constexpr int64_t GH = 768, GF = 4096;
    constexpr int NQ = 2048, NR = 512;
    constexpr float cap = 16.f;
    int failures = 0;
    auto expect = [&](bool ok, const char* what) {
        if (!ok) { std::printf("  FAIL: %s\n", what); ++failures; }
    };
    cudaDeviceProp prop{};
    int dev = 0;
    cudaGetDevice(&dev);
    cudaGetDeviceProperties(&prop, dev);
    std::printf("lead vs second card on %s (sm_%d%d)\n", prop.name, prop.major, prop.minor);

    // (1) the quantizers on the same floats
    std::mt19937 rng(21);
    std::normal_distribution<float> nd(0.f, 1.f);
    const size_t n = (size_t) NQ * GH, qbytes = n / 32 * kBlock;
    float* dx;
    uint8_t *dl, *dl2, *dp, *dm;
    cudaMalloc((void**) &dx, n * 4);
    cudaMalloc((void**) &dl, qbytes);
    cudaMalloc((void**) &dl2, qbytes);
    cudaMalloc((void**) &dp, qbytes);
    cudaMalloc((void**) &dm, qbytes);
    std::vector<uint8_t> hl(qbytes), hl2(qbytes), hp(qbytes), hm(qbytes);
    const struct { const char* name; float sigma; float tail; } dists[] = {
        {"normal 0.25", 0.25f, 0.f}, {"normal 1", 1.f, 0.f}, {"normal 8", 8.f, 0.f}, {"heavy tail", 1.f, 1.5f}};
    std::vector<float> x(n);
    for (const auto& d : dists) {
        std::normal_distribution<float> ln(0.f, std::max(d.tail, 1e-6f));
        for (auto& v : x) v = nd(rng) * d.sigma * (d.tail > 0.f ? std::exp(ln(rng)) : 1.f);
        cudaMemcpy(dx, x.data(), n * 4, cudaMemcpyHostToDevice);
        lead_quantize(dx, dl, NQ, GH, s);
        lead_quantize(dx, dl2, NQ, GH, s);
        K::quantize_q8_1_rows(dx, NQ, GH, dp, s);
        K::quantize_q8_1_rows(dx, NQ, GH, dm, s, true);
        cudaStreamSynchronize(s);
        cudaMemcpy(hl.data(), dl, qbytes, cudaMemcpyDeviceToHost);
        cudaMemcpy(hl2.data(), dl2, qbytes, cudaMemcpyDeviceToHost);
        cudaMemcpy(hp.data(), dp, qbytes, cudaMemcpyDeviceToHost);
        cudaMemcpy(hm.data(), dm, qbytes, cudaMemcpyDeviceToHost);
        std::printf("  %s, %d rows of %lld: hash lead %016llx plain %016llx lead_fm %016llx\n", d.name, NQ, (long long) GH,
                    (unsigned long long) fnv(hl.data(), qbytes), (unsigned long long) fnv(hp.data(), qbytes),
                    (unsigned long long) fnv(hm.data(), qbytes));
        expect(compare_blocks(hl, hl2, "lead vs lead again") == 0, "the main card's quantizer is not repeatable");
        compare_blocks(hl, hp, "lead vs plain");
        expect(compare_blocks(hl, hm, "lead vs lead_fm") == 0, "lead_fm differs from the main card's quantizer");
    }

    // one gateless MXFP4 expert, 768 wide with 4,096 inner values, as the layer is
    const int t39 = GGML_TYPE_MXFP4;
    cpu::NativeFmt f;
    std::string err;
    if (!cpu::native_fmt(t39, t39, GH, GF, f, err)) { std::printf("lead_peer: %s\n", err.c_str()); return 1; }
    cpu::native_fmt_gateless(f, cap);
    auto L = K::native_expert_layout(t39, t39, GH, GF);
    K::native_expert_gateless(L, cap);
    std::vector<uint8_t> blob(f.bytes);
    const auto* tf = ggml_get_type_traits((ggml_type) t39);
    std::normal_distribution<float> wd(0.f, 0.05f);
    std::vector<float> row((size_t) std::max(GH, GF));
    for (int64_t r = 0; r < GF; ++r) {
        for (int64_t i = 0; i < GH; ++i) row[i] = wd(rng);
        tf->from_float_ref(row.data(), blob.data() + r * f.up_row, GH);
    }
    for (int64_t r = 0; r < GH; ++r) {
        for (int64_t i = 0; i < GF; ++i) row[i] = wd(rng);
        tf->from_float_ref(row.data(), blob.data() + f.down_off + r * f.d_row, GF);
    }
    std::vector<float> xe((size_t) NR * GH);
    for (auto& v : xe) v = nd(rng) * 2.f;
    void *dblob, *dxe, *dxl, *dxp, *dxm, *dscr;
    float* dout;
    unsigned long long* dptr;
    int32_t *dstart, *dn, *ddst, *dtok;
    cudaMalloc(&dblob, blob.size());
    cudaMalloc(&dxe, xe.size() * 4);
    cudaMalloc(&dxl, (size_t) NR * GH / 32 * kBlock);
    cudaMalloc(&dxp, (size_t) NR * GH / 32 * kBlock);
    cudaMalloc(&dxm, (size_t) NR * GH / 32 * kBlock);
    cudaMalloc(&dscr, K::native_expert_scratch_bytes(NR, GF));
    cudaMalloc((void**) &dout, (size_t) NR * GH * 4);
    cudaMalloc((void**) &dptr, 16 * 8);
    cudaMalloc((void**) &dstart, 17 * 4);
    cudaMalloc((void**) &dn, 4);
    cudaMalloc((void**) &ddst, NR * 4);
    cudaMalloc((void**) &dtok, NR * 4);
    cudaMemcpy(dblob, blob.data(), blob.size(), cudaMemcpyHostToDevice);
    // `groups` groups of `per` entries, entry e computing token off + e of the activations `xq` into row e: the rows of the call
    auto run = [&](const void* xq, int groups, int per, int off, std::vector<float>& out) {
        const int ne = groups * per;
        std::vector<int32_t> st((size_t) groups + 1), tk((size_t) ne), dst((size_t) ne);
        std::vector<unsigned long long> pt((size_t) groups, (unsigned long long) dblob);
        for (int g = 0; g <= groups; ++g) st[(size_t) g] = g * per;
        for (int e = 0; e < ne; ++e) { tk[(size_t) e] = off + e; dst[(size_t) e] = e; }
        cudaMemcpy(dptr, pt.data(), pt.size() * 8, cudaMemcpyHostToDevice);
        cudaMemcpy(dstart, st.data(), st.size() * 4, cudaMemcpyHostToDevice);
        cudaMemcpy(dn, &groups, 4, cudaMemcpyHostToDevice);
        cudaMemcpy(ddst, dst.data(), dst.size() * 4, cudaMemcpyHostToDevice);
        cudaMemcpy(dtok, tk.data(), tk.size() * 4, cudaMemcpyHostToDevice);
        K::native_expert_grouped(L, dptr, dstart, dn, ddst, dtok, groups, ne, xq, dscr, dout, s);
        cudaStreamSynchronize(s);
        out.resize((size_t) ne * GH);
        cudaMemcpy(out.data(), dout, out.size() * 4, cudaMemcpyDeviceToHost);
    };
    // the rows of `a` (row e) that differ from the rows of `ref` (row off + e)
    auto rows_differ = [&](const std::vector<float>& a, const std::vector<float>& ref, int off) {
        int bad = 0;
        for (size_t e = 0; e < a.size() / GH; ++e)
            bad += std::memcmp(a.data() + e * GH, ref.data() + (size_t) (off + (int) e) * GH, GH * 4) != 0;
        return bad;
    };

    // (2) the expert's rows on each quantizer's blocks: 512 random rows
    cudaMemcpy(dxe, xe.data(), xe.size() * 4, cudaMemcpyHostToDevice);
    lead_quantize((const float*) dxe, dxl, NR, GH, s);
    K::quantize_q8_1_rows((const float*) dxe, NR, GH, dxp, s);
    K::quantize_q8_1_rows((const float*) dxe, NR, GH, dxm, s, true);
    std::vector<float> ref, again, plain, fm, got;
    run(dxl, 1, NR, 0, ref);
    run(dxl, 1, NR, 0, again);
    run(dxp, 1, NR, 0, plain);
    run(dxm, 1, NR, 0, fm);
    std::printf("  expert rows, %d random tokens: lead again %d rows differ, plain %d, lead_fm %d; hash lead %016llx lead_fm %016llx\n",
                NR, rows_differ(again, ref, 0), rows_differ(plain, ref, 0), rows_differ(fm, ref, 0),
                (unsigned long long) fnv(ref.data(), ref.size() * 4), (unsigned long long) fnv(fm.data(), fm.size() * 4));
    expect(rows_differ(again, ref, 0) == 0, "the expert's rows are not repeatable");
    expect(rows_differ(fm, ref, 0) == 0, "an expert's rows on lead_fm's blocks differ from the main card's");

    // (3) one expert's rows under other plans, lead blocks, against the one-group plan
    std::printf("  rows differing from the one-group plan (the main card launches programmatic dependents, a second card plain):\n");
    const int plans[][2] = {{1, 512}, {2, 256}, {4, 128}, {8, 64}, {16, 32}, {1, 8}, {2, 4}, {4, 2}, {8, 1}, {1, 1}};
    int plan_bad = 0, plan_rows = 0;
    for (const bool dep : {true, false}) {
        K::native_grouped_set_dependents(dep);
        for (const auto& p : plans) {
            for (int off = 0; off < (p[0] * p[1] == 1 ? 64 : 1); ++off) {
                run(dxl, p[0], p[1], off, got);
                plan_bad += rows_differ(got, ref, off);
                plan_rows += (int) (got.size() / GH);
            }
        }
    }
    K::native_grouped_set_dependents(true);
    std::printf("    %d plans of 1 to 512 entries, dependents on and off: %d of %d rows differ\n", (int) (2 * std::size(plans)),
                plan_bad, plan_rows);
    expect(plan_bad == 0, "an expert's rows depend on the plan around it");

    // (4) deterministic boundary row: plain and lead_fm differ in exactly one code of one block (same scale/sum word),
    // and that one-code difference changes the expert's row while lead_fm keeps the main card's row
    {
        const size_t row_bytes = (size_t) GH / 32 * kBlock;
        void *bxl, *bxp, *bxm;
        cudaMalloc(&bxl, row_bytes);
        cudaMalloc(&bxp, row_bytes);
        cudaMalloc(&bxm, row_bytes);
        std::mt19937 rb(9001);
        std::normal_distribution<float> nb(0.f, 1.f);
        std::vector<float> xb(n), boundary;
        bool found = false;
        int found_seed = 0, found_row = 0, found_block = 0, found_code = 0, plain_code = 0, fm_code = 0;
        for (int attempt = 0; attempt < 32 && !found; ++attempt) {
            for (auto& v : xb) v = nb(rb);
            cudaMemcpy(dx, xb.data(), n * 4, cudaMemcpyHostToDevice);
            K::quantize_q8_1_rows(dx, NQ, GH, dp, s);
            K::quantize_q8_1_rows(dx, NQ, GH, dm, s, true);
            cudaStreamSynchronize(s);
            cudaMemcpy(hp.data(), dp, qbytes, cudaMemcpyDeviceToHost);
            cudaMemcpy(hm.data(), dm, qbytes, cudaMemcpyDeviceToHost);
            for (size_t ib = 0; ib < qbytes / kBlock && !found; ++ib) {
                const uint8_t* pa = hp.data() + ib * kBlock;
                const uint8_t* pb = hm.data() + ib * kBlock;
                if (std::memcmp(pa, pb, 4) != 0) continue;
                int codes = 0, step = 0, ci = 0, cv = 0, fv = 0;
                for (size_t j = 4; j < kBlock; ++j) {
                    if (pa[j] == pb[j]) continue;
                    ++codes;
                    const int a = (int) (int8_t) pa[j], b = (int) (int8_t) pb[j];
                    step = std::max(step, std::abs(a - b));
                    ci = (int) (j - 4);
                    cv = a;
                    fv = b;
                }
                if (codes != 1 || step != 1) continue;
                found = true;
                found_seed = 9001, found_row = attempt * NQ + (int) (ib / (size_t) (GH / 32));
                found_block = (int) (ib % (size_t) (GH / 32));
                found_code = ci, plain_code = cv, fm_code = fv;
                boundary.assign(xb.begin() + (int64_t) (ib / (size_t) (GH / 32)) * GH,
                                xb.begin() + ((int64_t) (ib / (size_t) (GH / 32)) + 1) * GH);
            }
        }
        expect(found, "no deterministic boundary row where plain and lead_fm differ by one code");
        if (found) {
            cudaMemcpy(dxe, boundary.data(), (size_t) GH * 4, cudaMemcpyHostToDevice);
            lead_quantize((const float*) dxe, bxl, 1, GH, s);
            K::quantize_q8_1_rows((const float*) dxe, 1, GH, bxp, s);
            K::quantize_q8_1_rows((const float*) dxe, 1, GH, bxm, s, true);
            std::vector<float> bl, bp, bf;
            run(bxl, 1, 1, 0, bl);
            run(bxp, 1, 1, 0, bp);
            run(bxm, 1, 1, 0, bf);
            std::printf("  boundary row (seed %d, row %d, block %d, code %d): plain %d, lead_fm %d (one code apart); "
                        "expert row plain vs lead %d, lead_fm vs lead %d; hash lead %016llx plain %016llx lead_fm %016llx\n",
                        found_seed, found_row, found_block, found_code, plain_code, fm_code, rows_differ(bp, bl, 0),
                        rows_differ(bf, bl, 0), (unsigned long long) fnv(bl.data(), bl.size() * 4),
                        (unsigned long long) fnv(bp.data(), bp.size() * 4), (unsigned long long) fnv(bf.data(), bf.size() * 4));
            expect(rows_differ(bf, bl, 0) == 0, "an expert's row on lead_fm's boundary blocks differs from the main card's");
            expect(rows_differ(bp, bl, 0) == 1, "the plain quantizer's one-code boundary does not change the expert's row");
            expect(rows_differ(bp, bf, 0) == 1, "the plain and lead_fm expert rows do not differ on the boundary row");
        }
        cudaFree(bxl);
        cudaFree(bxp);
        cudaFree(bxm);
    }

    // more blocks, and the rows the plain quantizer differs on
    {
        std::mt19937 r2(77);
        std::normal_distribution<float> n2(0.f, 1.f), ln2(0.f, 1.5f);
        constexpr int REP = 32;   // REP sets of NQ rows, then REP with a heavy tail
        std::vector<float> x2(n), pick;
        std::vector<uint8_t> a(qbytes), b(qbytes), c(qbytes);
        size_t blocks = 0, bad_plain = 0, bad_fm = 0, bad_rows = 0, rows = 0;
        for (int rep = 0; rep < 2 * REP; ++rep) {
            const bool tail = rep >= REP;
            for (auto& v : x2) v = n2(r2) * (tail ? std::exp(ln2(r2)) : 1.f);
            cudaMemcpy(dx, x2.data(), n * 4, cudaMemcpyHostToDevice);
            lead_quantize(dx, dl, NQ, GH, s);
            K::quantize_q8_1_rows(dx, NQ, GH, dp, s);
            K::quantize_q8_1_rows(dx, NQ, GH, dm, s, true);
            cudaStreamSynchronize(s);
            cudaMemcpy(a.data(), dl, qbytes, cudaMemcpyDeviceToHost);
            cudaMemcpy(b.data(), dp, qbytes, cudaMemcpyDeviceToHost);
            cudaMemcpy(c.data(), dm, qbytes, cudaMemcpyDeviceToHost);
            blocks += qbytes / kBlock;
            rows += NQ;
            size_t last = (size_t) -1;
            for (size_t ib = 0; ib < qbytes / kBlock; ++ib) {
                bad_fm += std::memcmp(a.data() + ib * kBlock, c.data() + ib * kBlock, kBlock) != 0;
                if (std::memcmp(a.data() + ib * kBlock, b.data() + ib * kBlock, kBlock) == 0) continue;
                ++bad_plain;
                const size_t r = ib / (size_t) (GH / 32);
                if (r == last) continue;
                last = r;
                ++bad_rows;
                if (pick.size() < (size_t) 128 * GH) pick.insert(pick.end(), x2.begin() + r * GH, x2.begin() + (r + 1) * GH);
            }
        }
        std::printf("  %zu rows of %lld (%zu blocks), normal and heavy tail: plain differs from lead in %zu blocks (%.1e a block, "
                    "%.2e a row), lead_fm in %zu\n", rows, (long long) GH, blocks, bad_plain, (double) bad_plain / blocks,
                    (double) bad_rows / rows, bad_fm);
        expect(bad_fm == 0, "lead_fm differs from the main card's quantizer");
        const int nr = (int) (pick.size() / GH);
        if (nr > 0) {
            cudaMemcpy(dxe, pick.data(), pick.size() * 4, cudaMemcpyHostToDevice);
            lead_quantize((const float*) dxe, dxl, nr, GH, s);
            K::quantize_q8_1_rows((const float*) dxe, nr, GH, dxp, s);
            K::quantize_q8_1_rows((const float*) dxe, nr, GH, dxm, s, true);
            std::vector<float> ol, op, of;
            run(dxl, 1, nr, 0, ol);
            run(dxp, 1, nr, 0, op);
            run(dxm, 1, nr, 0, of);
            // the largest relative difference of an expert row (its own length as the unit) from the main card's
            auto worst = [&](const std::vector<float>& a) {
                double w = 0;
                for (int e = 0; e < nr; ++e) {
                    double d = 0, m = 0;
                    for (int64_t i = 0; i < GH; ++i) {
                        const double x = a[(size_t) e * GH + i], y = ol[(size_t) e * GH + i];
                        d += (x - y) * (x - y);
                        m += y * y;
                    }
                    w = std::max(w, std::sqrt(d / std::max(m, 1e-30)));
                }
                return w;
            };
            std::printf("  the expert on the %d rows the plain quantizer differs on: plain %d rows differ from lead (worst relative "
                        "%.2e), lead_fm %d (worst %.2e)\n", nr, rows_differ(op, ol, 0), worst(op), rows_differ(of, ol, 0), worst(of));
            expect(rows_differ(of, ol, 0) == 0, "an expert's rows on lead_fm's blocks differ from the main card's");
        } else {
            std::printf("  no row where the plain quantizer differs: the rows check has no power on this card\n");
        }
    }

    // microbench: microseconds per call, and the bytes a call moves (the floats read, the blocks written) over that time
    {
        cudaEvent_t e0, e1;
        cudaEventCreate(&e0);
        cudaEventCreate(&e1);
        for (const int rows : {1, 16, 512}) {
            const double bytes = (double) rows * GH * 4 + (double) rows * GH / 32 * kBlock;
            auto time_us = [&](auto&& call) {
                for (int i = 0; i < 20; ++i) call();
                cudaEventRecord(e0, s);
                for (int i = 0; i < 200; ++i) call();
                cudaEventRecord(e1, s);
                cudaEventSynchronize(e1);
                float ms = 0;
                cudaEventElapsedTime(&ms, e0, e1);
                return (double) ms * 1e3 / 200;
            };
            const double us_lead = time_us([&] { lead_quantize(dx, dl, rows, GH, s); });
            const double us_plain = time_us([&] { K::quantize_q8_1_rows(dx, rows, GH, dp, s); });
            const double us_fm = time_us([&] { K::quantize_q8_1_rows(dx, rows, GH, dm, s, true); });
            std::printf("  bench quantize, %3d rows of %lld: main card's %.2f us (%.1f GB/s), plain %.2f us (%.1f GB/s), lead_fm %.2f us "
                        "(%.1f GB/s)\n", rows, (long long) GH, us_lead, bytes / us_lead / 1e3, us_plain, bytes / us_plain / 1e3, us_fm,
                        bytes / us_fm / 1e3);
        }
        cudaEventDestroy(e0);
        cudaEventDestroy(e1);
    }

    for (void* q : {(void*) dx, (void*) dl, (void*) dl2, (void*) dp, (void*) dm, dblob, dxe, dxl, dxp, dxm, dscr, (void*) dout,
                    (void*) dptr, (void*) dstart, (void*) dn, (void*) ddst, (void*) dtok})
        cudaFree(q);
    expect(cudaGetLastError() == cudaSuccess, "a launch failed");
    std::printf("lead vs second card: %d failures\n", failures);
    return failures;
}

}  // namespace native_expert_parity_test
