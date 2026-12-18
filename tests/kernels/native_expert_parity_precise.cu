// tests/kernels/native_expert_parity_precise.cu - the precise routed-expert decode path's component parity, bitwise.
//
// The precise path (Mistral-5's gateless MXFP4 experts) forms its q8_1 activation blocks, its squared ReLU and its
// row products with one pinned arithmetic (basalt/kernels/native_precise.hpp): one IEEE-754 result per operation,
// round-to-nearest-even codes, the order-free fmaxf amax, the xor-butterfly block sum, the two-branch tanh.  This
// test pins that arithmetic itself before it pins the paths that use it:
//
//   * the reference is spelled from the pinned primitives alone, and the edge expectations (ties round to even,
//     saturation, NaN/inf, subnormal scales) are hardcoded, so a change to the primitives fails here;
//   * the primitives must be bitwise host == device over a sweep and the edges (the paths mix host and device);
//   * the precise paths' GPU entry points - the quantizer's two and the fused relu2 + quantize inside the grouped
//     kernel - gate bitwise against the reference;
//   * the current (legacy) paths' divergence from the reference is reported - it is the reason the precise path
//     exists, and the report is the record of what it fixes.
//
// .cu, not .cpp: the selftest runs the primitives on the device.
#include "native_expert_parity_precise_reference.cuh"
#include "basalt/kernels/cpu/mxfp4_avx2.hpp"

namespace native_expert_parity_test {
namespace {

constexpr int NT = 3;  // tokens in the grouped and end-to-end fixtures

// ---------------------------------------------------------------- the precise paths: hard bitwise gates

// A stored half that is a NaN: f16_from_f32 keeps the sign and the quiet bit and drops the payload, and a NaN's
// payload and sign may differ between the host's fold and the device's butterfly - a reader reconstructs NaN
// either way, so the gates compare two NaN halves as equal.
bool half_nan(uint16_t h) {
    return (h & 0x7C00u) == 0x7C00u && (h & 0x03FFu) != 0u;
}

// The precise quantizer's two GPU entry points over every edge + random block, bitwise against the reference:
// the rows entry point (what the peer's and the card's decode input run through) and the card's own quantizer's
// shape (n_in columns, quantized as one vector), in MAX_QUANT_NCOLS chunks like its callers run it.
int check_precise_quantizer(cudaStream_t s) {
    const std::vector<edge_case> edges = edge_cases();
    const size_t nb = edges.size();
    std::vector<float> x(nb * 32);
    std::vector<ref_q8_block> refs(nb);
    for (size_t b = 0; b < nb; ++b) {
        std::memcpy(&x[b * 32], edges[b].x.data(), sizeof(float) * 32);
        refs[b] = ref_quantize_block(&x[b * 32]);
    }
    float* dx;
    uint8_t *dyr, *dym;
    if (cudaMalloc(&dx, nb * 32 * 4) != cudaSuccess || cudaMalloc(&dyr, nb * 36) != cudaSuccess ||
        cudaMalloc(&dym, nb * 36) != cudaSuccess) {
        std::printf("FAIL precise quantizer: cudaMalloc\n");
        return 1;
    }
    cudaMemcpy(dx, x.data(), nb * 32 * 4, cudaMemcpyHostToDevice);
    quantize_q8_1_rows(dx, (int64_t) nb, 32, dyr, s, true);
    for (size_t base = 0; base < nb;) {
        const int cnt = (int) std::min((size_t) 320, nb - base);
        basalt::kernels::native_quantize_q8_1_precise(dx + base * 32, dym + base * 36, 32, cnt, s);
        base += (size_t) cnt;
    }
    cudaStreamSynchronize(s);
    std::vector<uint8_t> yr(nb * 36), ym(nb * 36);
    cudaMemcpy(yr.data(), dyr, nb * 36, cudaMemcpyDeviceToHost);
    cudaMemcpy(ym.data(), dym, nb * 36, cudaMemcpyDeviceToHost);
    cudaFree(dx);
    cudaFree(dyr);
    cudaFree(dym);

    int failures = 0;
    const char* names[2] = {"rows", "card"};
    const std::vector<uint8_t>* outs[2] = {&yr, &ym};
    for (int k = 0; k < 2; ++k) {
        int bad = 0;
        std::string first;
        for (size_t b = 0; b < nb; ++b) {
            const ref_q8_block& r = refs[b];
            const uint8_t* p = outs[k]->data() + b * 36;
            const uint16_t db = le16(p), sb = le16(p + 2);
            const int8_t* qs = (const int8_t*) (p + 4);
            const bool md = db != r.dbits && !(half_nan(db) && half_nan(r.dbits));
            const bool ms = sb != r.sbits && !(half_nan(sb) && half_nan(r.sbits));
            bool mq = false;
            for (int i = 0; i < 32; ++i) mq = mq || qs[i] != r.qs[i];
            if (md || ms || mq) {
                if (++bad < 4) {
                    char t[192];
                    std::snprintf(t, sizeof(t), "%s block %zu (%s): d %04x/%04x s %04x/%04x qs[0..3] %d,%d,%d,%d / %d,%d,%d,%d",
                                  names[k], b, edges[b].name, db, r.dbits, sb, r.sbits, qs[0], r.qs[0], qs[1], r.qs[1],
                                  qs[2], r.qs[2], qs[3], r.qs[3]);
                    if (first.empty()) first = t;
                }
            }
        }
        if (bad) {
            std::printf("FAIL precise quantizer (%s): %d of %zu blocks differ from the reference\n%s\n", names[k], bad, nb,
                        first.c_str());
            failures += bad;
        }
    }
    if (!failures)
        std::printf("precise quantizer: both GPU entry points bitwise == the reference over %zu blocks\n", nb);
    return failures;
}

// The precise relu2 + quantize fusion, through the grouped kernel itself: after the launch the scratch buffer still
// holds the gate/up floats and the h blocks (grouped_impl's layout: gate, up, h, hq at 0, fa, 2 fa, 3 fa), so the
// gate compares hq against the reference's relu2 + quantize of the very u values the kernel saw - the composition
// gated without reproducing the GEMM.  Runs once with the default launch chain and once with dependents off (the
// peer's plain launches), the two h buffers bitwise equal and both against the reference.
int check_precise_relu2_grouped(cudaStream_t s) {
    constexpr int64_t GH = 768, GF = 4096;
    constexpr float cap = 16.f;
    const int t39 = GGML_TYPE_MXFP4;
    int failures = 0;
    cpu::NativeFmt f;
    std::string err;
    if (!cpu::native_fmt(t39, t39, GH, GF, f, err)) {
        std::printf("FAIL precise relu2 grouped: %s\n", err.c_str());
        return 1;
    }
    cpu::native_fmt_gateless(f, cap);
    auto L = basalt::kernels::native_expert_layout(t39, t39, GH, GF);
    basalt::kernels::native_expert_gateless(L, cap);
    if (!L.act_precise) {
        std::printf("FAIL precise relu2 grouped: the gateless layout did not set act_precise\n");
        ++failures;
    }
    // the blob: random rows quantized by ggml, [up GF x GH | down GH x GF], as check_gateless builds it
    std::mt19937 rng(5);
    std::normal_distribution<float> nd(0.f, 0.05f);
    std::vector<uint8_t> blob(f.bytes);
    const auto* tf = ggml_get_type_traits((ggml_type) t39);
    std::vector<float> row((size_t) std::max(GH, GF));
    for (int64_t r = 0; r < GF; ++r) {
        for (int64_t i = 0; i < GH; ++i) row[i] = nd(rng);
        tf->from_float_ref(row.data(), blob.data() + r * f.up_row, GH);
    }
    for (int64_t r = 0; r < GH; ++r) {
        for (int64_t i = 0; i < GF; ++i) row[i] = nd(rng);
        tf->from_float_ref(row.data(), blob.data() + f.down_off + r * f.d_row, GF);
    }
    std::normal_distribution<float> xd(0.f, 8.f);   // wide enough that the cap bites on some rows
    std::vector<float> x((size_t) NT * GH);
    for (auto& v : x) v = xd(rng);

    void *dblob, *dx, *dxq, *dscr;
    float* dout;
    unsigned long long* dptr;
    int32_t *dstart, *dn, *ddst, *dtok;
    if (cudaMalloc(&dblob, blob.size()) != cudaSuccess || cudaMalloc(&dx, x.size() * 4) != cudaSuccess ||
        cudaMalloc(&dxq, (size_t) NT * GH / 32 * 36) != cudaSuccess ||
        cudaMalloc(&dscr, basalt::kernels::native_expert_scratch_bytes(NT, GF)) != cudaSuccess ||
        cudaMalloc((void**) &dout, (size_t) NT * GH * 4) != cudaSuccess || cudaMalloc((void**) &dptr, 8) != cudaSuccess ||
        cudaMalloc((void**) &dstart, 8) != cudaSuccess || cudaMalloc((void**) &dn, 4) != cudaSuccess ||
        cudaMalloc((void**) &ddst, NT * 4) != cudaSuccess || cudaMalloc((void**) &dtok, NT * 4) != cudaSuccess) {
        std::printf("FAIL precise relu2 grouped: cudaMalloc\n");
        return failures + 1;
    }
    cudaMemcpy(dblob, blob.data(), blob.size(), cudaMemcpyHostToDevice);
    cudaMemcpy(dx, x.data(), x.size() * 4, cudaMemcpyHostToDevice);
    const unsigned long long p = (unsigned long long) dblob;
    const int32_t st[2] = {0, NT}, one = 1, idx[NT] = {0, 1, 2};
    cudaMemcpy(dptr, &p, 8, cudaMemcpyHostToDevice);
    cudaMemcpy(dstart, st, 8, cudaMemcpyHostToDevice);
    cudaMemcpy(dn, &one, 4, cudaMemcpyHostToDevice);
    cudaMemcpy(ddst, idx, NT * 4, cudaMemcpyHostToDevice);
    cudaMemcpy(dtok, idx, NT * 4, cudaMemcpyHostToDevice);
    quantize_q8_1_rows((const float*) dx, NT, GH, dxq, s, true);   // the precise input quantizer, as decode_experts runs it
    if (cudaGetLastError() != cudaSuccess) {
        std::printf("FAIL precise relu2 grouped: the input quantize launch failed\n");
        ++failures;
    }

    const size_t fa = ((size_t) NT * GF * 4 + 255) & ~(size_t) 255;
    const size_t hqb = (size_t) NT * (GF / 32) * 36;
    std::vector<float> gup(2 * fa / 4);
    std::vector<uint8_t> hqa(hqb), hqbb(hqb);
    std::vector<float> out((size_t) NT * GH);
    for (int pass = 0; pass < 2; ++pass) {
        const bool dep_prev = basalt::kernels::native_grouped_set_dependents(pass == 0);
        basalt::kernels::native_expert_grouped(L, dptr, dstart, dn, ddst, dtok, 1, NT, dxq, dscr, dout, s);
        basalt::kernels::native_grouped_set_dependents(dep_prev);
        cudaStreamSynchronize(s);
        if (cudaGetLastError() != cudaSuccess) {
            std::printf("FAIL precise relu2 grouped: the grouped launch failed (pass %d)\n", pass);
            ++failures;
        }
        cudaMemcpy(gup.data(), dscr, 2 * fa, cudaMemcpyDeviceToHost);
        cudaMemcpy(hqbb.data(), (char*) dscr + 3 * fa, hqb, cudaMemcpyDeviceToHost);
        cudaMemcpy(out.data(), dout, out.size() * 4, cudaMemcpyDeviceToHost);
        if (pass == 1) {   // the two launch mechanisms: the same bits
            size_t diff = 0;
            for (size_t i = 0; i < hqb; ++i) diff += hqa[i] != hqbb[i];
            if (diff) {
                std::printf("FAIL precise relu2 grouped: the chained and the plain launches store %zu differing bytes\n",
                            diff);
                ++failures;
            }
        } else {
            hqa = hqbb;   // pass 0's blocks, for the comparison above
        }
        // u, exactly as the relu2 kernel sees it: entry e's columns [0, half) in gate, the rest in up
        const int half = (int) GF / 2;
        size_t bad = 0;
        std::string first;
        std::vector<float> href(hqb / 36 * 32);
        for (int e = 0; e < NT; ++e)
            for (int c = 0; c < (int) GF; ++c) {
                const float u = c < half ? gup[e * half + c] : gup[fa / 4 + e * half + c - half];
                href[(size_t) e * GF + c] = relu2_ref(u, cap);
            }
        for (size_t b = 0; b < hqb / 36; ++b) {
            float blk[32];
            for (int i = 0; i < 32; ++i) blk[i] = href[b * 32 + i];
            const ref_q8_block r = ref_quantize_block(blk);
            const uint8_t* bp = hqbb.data() + b * 36;
            const uint16_t db = le16(bp), sb = le16(bp + 2);
            const int8_t* qs = (const int8_t*) (bp + 4);
            const bool md = db != r.dbits && !(half_nan(db) && half_nan(r.dbits));
            const bool ms = sb != r.sbits && !(half_nan(sb) && half_nan(r.sbits));
            bool mq = false;
            for (int i = 0; i < 32; ++i) mq = mq || qs[i] != r.qs[i];
            if (md || ms || mq) {
                if (++bad < 4) {
                    char t[192];
                    std::snprintf(t, sizeof(t), "pass %d h block %zu: d %04x/%04x s %04x/%04x qs[0..3] %d,%d,%d,%d / %d,%d,%d,%d",
                                  pass, b, db, r.dbits, sb, r.sbits, qs[0], r.qs[0], qs[1], r.qs[1], qs[2], r.qs[2],
                                  qs[3], r.qs[3]);
                    if (first.empty()) first = t;
                }
            }
        }
        if (bad) {
            std::printf("FAIL precise relu2 grouped: pass %d: %zu of %zu h blocks differ from the reference\n%s\n", pass,
                        bad, hqb / 36, first.c_str());
            failures += bad;
        }
        bool finite = true;
        for (float v : out) finite = finite && std::isfinite(v);
        if (!finite) {
            std::printf("FAIL precise relu2 grouped: pass %d produced a non-finite expert output\n", pass);
            ++failures;
        }
    }
    if (!failures)
        std::printf("precise relu2 grouped: %zu h blocks bitwise == the reference in both launch passes\n", hqb / 36);
    for (void* q : {dblob, dx, dxq, dscr, (void*) dout, (void*) dptr, (void*) dstart, (void*) dn, (void*) ddst, (void*) dtok})
        cudaFree(q);
    return failures;
}

// ---------------------------------------------------------------- the CPU side of the precise path

// The CPU's precise Q8_0 quantizer over every edge + random block, bitwise against the reference: the scale bits
// (two NaN halves compare equal, as on the GPU) and all 32 codes.  A three-block run checks the block stride.
int check_precise_quantizer_cpu() {
    const std::vector<edge_case> edges = edge_cases();
    const size_t nb = edges.size();
    int failures = 0;
    std::vector<uint8_t> y((nb + 3) * 34);
    size_t bad = 0;
    std::string first;
    for (size_t b = 0; b < nb; ++b) {
        const ref_q8_block r = ref_quantize_block(edges[b].x.data());
        cpu::quantize_q8_0_precise(edges[b].x.data(), y.data() + b * 34, 32);
        const uint8_t* p = y.data() + b * 34;
        const uint16_t db = le16(p);
        const int8_t* qs = (const int8_t*) (p + 2);
        const bool md = db != r.dbits && !(half_nan(db) && half_nan(r.dbits));
        bool mq = false;
        for (int i = 0; i < 32; ++i) mq = mq || qs[i] != r.qs[i];
        if (md || mq) {
            if (bad < 4) {
                char t[192];
                std::snprintf(t, sizeof(t), "cpu block %zu (%s): d %04x/%04x qs[0..3] %d,%d,%d,%d / %d,%d,%d,%d", b,
                              edges[b].name, db, r.dbits, qs[0], r.qs[0], qs[1], r.qs[1], qs[2], r.qs[2], qs[3],
                              r.qs[3]);
                if (first.empty()) first = t;
            }
            ++bad;
        }
    }
    if (bad) {
        std::printf("FAIL precise quantizer (cpu): %zu of %zu blocks differ from the reference\n%s\n", bad, nb,
                    first.c_str());
        failures += (int) bad;
    }
    {   // one call over three blocks: the stride must put each block at 34 * block index
        std::vector<float> x3(3 * 32);
        for (int b = 0; b < 3; ++b) std::memcpy(&x3[b * 32], edges[b].x.data(), sizeof(float) * 32);
        cpu::quantize_q8_0_precise(x3.data(), y.data() + nb * 34, 3 * 32);
        for (int b = 0; b < 3; ++b) {
            const ref_q8_block r = ref_quantize_block(&x3[b * 32]);
            const uint8_t* p = y.data() + (nb + b) * 34;
            const uint16_t db = le16(p);
            const int8_t* qs = (const int8_t*) (p + 2);
            bool mq = false;
            for (int i = 0; i < 32; ++i) mq = mq || qs[i] != r.qs[i];
            const bool md = db != r.dbits && !(half_nan(db) && half_nan(r.dbits));
            if (md || mq) {
                std::printf("FAIL precise quantizer (cpu, 3-block run): block %d differs\n", b);
                ++failures;
            }
        }
    }
    if (!failures) std::printf("precise quantizer (cpu): bitwise == the reference over %zu blocks + a 3-block run\n", nb);
    return failures;
}

// ------------------------------------------------- the AVX-512 row kernel against the scalar oracle
//
// The vector entry points, bitwise against the scalar one, over widths, token counts (including batches past the
// four-token pack) and the weight / activation edges a production row can carry: the subnormal and the top E8M0
// exponents, all sixteen nibble codes, zero and saturated codes, and zero / inf / NaN / denormal / max activation
// scales.  The end-to-end gate covers the model's own geometry; this one covers the entry point itself, including
// row subranges, because the pool splits rows across threads.
int check_precise_rows_avx_oracle(decltype(&cpu::native_mxfp4_rows_precise) kernel, const char* isa) {
    std::printf("precise row oracle for %s\n", isa);
    int failures = 0;
    std::mt19937 rng(20261218);
    const int widths[] = {256, 512, 768, 1024, 2048, 4096};
    const int token_counts[] = {1, 2, 3, 4, 5, 6, 8};
    const uint8_t e_edges[] = {0, 1, 2, 3, 126, 127, 128, 254, 255};
    constexpr int rows_n = 5;
    size_t checked = 0, nans = 0;
    const auto nan_bits = [](float f) {
        const uint32_t u = fbits(f);
        return (u & 0x7f800000u) == 0x7f800000u && (u & 0x007fffffu) != 0;
    };
    for (int n : widths) {
        const int nb = n / 32;
        const size_t row_bytes = (size_t) nb * 17;
        std::vector<uint8_t> w((size_t) rows_n * row_bytes);
        for (int r = 0; r < rows_n; ++r)
            for (int b = 0; b < nb; ++b) {
                uint8_t* blk = w.data() + (size_t) r * row_bytes + (size_t) b * 17;
                blk[0] = (r < 2 && b < 9) ? e_edges[b] : (uint8_t) rng();   // every edge exponent gets a block
                for (int i = 0; i < 16; ++i) {
                    switch (r) {
                        case 0: blk[1 + i] = 0x00; break;                 // all codes +0
                        case 1: blk[1 + i] = (uint8_t) (i * 17); break;   // both nibbles walk all sixteen codes
                        case 3: blk[1 + i] = 0; break;                    // zero weights
                        case 4: blk[1 + i] = 0x77; break;                 // biggest positive code in both nibbles
                        default: blk[1 + i] = (uint8_t) rng();
                    }
                }
            }
        const size_t act_bytes_t = (size_t) nb * 34;
        const uint16_t d_edge[] = {0x0000, 0x7c00, 0xfc00, 0x7e00, 0x0001, 0x6400, 0x8001, 0x3f80};
        std::vector<uint8_t> act(8 * act_bytes_t);
        for (auto& v : act) v = (uint8_t) rng();
        for (size_t t = 0; t < 8; ++t)
            for (int b = 0; b < nb; ++b) {
                uint8_t* blk = act.data() + t * act_bytes_t + (size_t) b * 34;
                if (t == 0) std::memset(blk + 2, 0, 32);   // zero activations
                if (t == 1)
                    for (int i = 0; i < 32; ++i) blk[2 + i] = (uint8_t) (i & 1 ? 127 : -128);   // saturated codes
                if (t < 3 && b < 8) std::memcpy(blk, &d_edge[b], 2);   // zero / +-inf / NaN / denormal / max scales
            }
        for (int nt : token_counts) {
            const void* ap[8];
            float ref[8][rows_n], got[8][rows_n];
            float* rp[8];
            float* gp[8];
            for (int t = 0; t < 8; ++t) {
                ap[t] = act.data() + (size_t) t * act_bytes_t;
                rp[t] = ref[t];
                gp[t] = got[t];
            }
            cpu::native_mxfp4_rows_precise(w.data(), row_bytes, n, ap, nt, rp, 0, rows_n);
            kernel(w.data(), row_bytes, n, ap, nt, gp, 0, rows_n);
            size_t bad = 0;
            std::string first;
            for (int t = 0; t < nt; ++t)
                for (int r = 0; r < rows_n; ++r) {
                    ++checked;
                    if (std::memcmp(&ref[t][r], &got[t][r], 4) == 0) continue;
                    if (nan_bits(ref[t][r]) && nan_bits(got[t][r])) {   // NaN payloads, like the h-block gate
                        ++nans;
                        continue;
                    }
                    if (bad < 3) {
                        char buf[160];
                        std::snprintf(buf, sizeof(buf), "n %d nt %d token %d row %d: scalar %a, vector %a", n, nt, t, r,
                                      (double) ref[t][r], (double) got[t][r]);
                        if (first.empty()) first = buf;
                    }
                    ++bad;
                }
            if (bad) {
                std::printf("FAIL precise vector rows: %zu of %d outputs differ (n %d, nt %d)\n%s\n", bad,
                            rows_n * nt, n, nt, first.c_str());
                failures += (int) bad;
            }
            cpu::native_mxfp4_rows_precise(w.data(), row_bytes, n, ap, nt, rp, 1, 4);
            kernel(w.data(), row_bytes, n, ap, nt, gp, 1, 4);
            for (int t = 0; t < nt; ++t)
                for (int r = 1; r < 4; ++r)
                    if (std::memcmp(&ref[t][r], &got[t][r], 4) != 0 && !(nan_bits(ref[t][r]) && nan_bits(got[t][r]))) {
                        std::printf("FAIL precise vector rows: subrange differs (n %d, nt %d, token %d, row %d)\n", n,
                                    nt, t, r);
                        ++failures;
                    }
            for (int t = 0; t < nt; ++t) {
                const void* one_act[1] = {ap[t]};
                float single_ref[rows_n], single_got[rows_n];
                float* one_ref[1] = {single_ref};
                float* one_got[1] = {single_got};
                cpu::native_mxfp4_rows_precise(w.data(), row_bytes, n, one_act, 1, one_ref, 0, rows_n);
                kernel(w.data(), row_bytes, n, one_act, 1, one_got, 0, rows_n);
                for (int r = 0; r < rows_n; ++r) {
                    const bool scalar_same = std::memcmp(&single_ref[r], &ref[t][r], 4) == 0 ||
                                             (nan_bits(single_ref[r]) && nan_bits(ref[t][r]));
                    const bool avx_same = std::memcmp(&single_got[r], &got[t][r], 4) == 0 ||
                                          (nan_bits(single_got[r]) && nan_bits(got[t][r]));
                    if (!scalar_same || !avx_same) {
                        std::printf("FAIL precise vector rows: batch-dependent output (n %d, nt %d, token %d, row %d)\n",
                                    n, nt, t, r);
                        ++failures;
                    }
                }
            }
        }
    }
    if (!failures)
        std::printf("precise vector rows: bitwise == the scalar oracle over %zu outputs (%zu NaN pairs)\n", checked,
                    nans);
    return failures;
}

// The vector quantizers against the scalar canonical quantizer, over every edge and random block.  NaN scale halves
// compare equal as on the GPU; codes are compared exactly.
int check_precise_quantizer_avx(decltype(&cpu::quantize_q8_0_precise) kernel) {
    const std::vector<edge_case> edges = edge_cases();
    const size_t nb = edges.size();
    std::vector<uint8_t> scalar(nb * 34), avx(nb * 34);
    size_t bad = 0;
    std::string first;
    for (size_t b = 0; b < nb; ++b) {
        cpu::quantize_q8_0_precise(edges[b].x.data(), scalar.data() + b * 34, 32);
        kernel(edges[b].x.data(), avx.data() + b * 34, 32);
        const uint8_t* sp = scalar.data() + b * 34;
        const uint8_t* ap = avx.data() + b * 34;
        const uint16_t sd = le16(sp), ad = le16(ap);
        const bool md = sd != ad && !(half_nan(sd) && half_nan(ad));
        bool mq = false;
        for (int i = 0; i < 32; ++i) mq = mq || sp[2 + i] != ap[2 + i];
        if (md || mq) {
            if (bad < 4) {
                char buf[192];
                std::snprintf(buf, sizeof(buf), "block %zu (%s): scalar d %04x qs %d,%d,%d,%d / avx d %04x qs %d,%d,%d,%d",
                              b, edges[b].name, sd, (int8_t) sp[2], (int8_t) sp[3], (int8_t) sp[4], (int8_t) sp[5],
                              ad, (int8_t) ap[2], (int8_t) ap[3], (int8_t) ap[4], (int8_t) ap[5]);
                if (first.empty()) first = buf;
            }
            ++bad;
        }
    }
    if (bad) {
        std::printf("FAIL precise vector quantizer: %zu of %zu blocks differ from scalar\n%s\n", bad, nb,
                    first.c_str());
        return (int) bad;
    }
    std::printf("precise vector quantizer: bitwise == scalar over %zu blocks\n", nb);
    return 0;
}

// The whole gateless decode path on both sides of the card, bitwise: the CPU pool's entry points (native_quant_act,
// native_gu_rows, native_quant_h, native_down_rows) against the card's grouped kernel, on one blob and one set of
// activations.  Three levels localize a mismatch: the gate/up dots against the grouped kernel's scratch floats, the
// h blocks against its fused relu2 + quantize output (scale bits and codes), and the expert outputs themselves.
int check_precise_end_to_end(cudaStream_t s) {
    constexpr int64_t GH = 768, GF = 4096;
    constexpr float cap = 16.f;
    const int t39 = GGML_TYPE_MXFP4;
    int failures = 0;
    cpu::NativeFmt f;
    std::string err;
    if (!cpu::native_fmt(t39, t39, GH, GF, f, err)) {
        std::printf("FAIL precise end-to-end: %s\n", err.c_str());
        return 1;
    }
    cpu::native_fmt_gateless(f, cap);
    auto L = basalt::kernels::native_expert_layout(t39, t39, GH, GF);
    basalt::kernels::native_expert_gateless(L, cap);
    if (!f.act_precise || !L.act_precise) {
        std::printf("FAIL precise end-to-end: the gateless formats did not set act_precise (cpu %d, gpu %d)\n",
                    (int) f.act_precise, (int) L.act_precise);
        ++failures;
    }
    // the blob: random rows quantized by ggml, [up GF x GH | down GH x GF], as check_precise_relu2_grouped builds it
    std::mt19937 rng(5);
    std::normal_distribution<float> nd(0.f, 0.05f);
    std::vector<uint8_t> blob(f.bytes);
    const auto* tf = ggml_get_type_traits((ggml_type) t39);
    std::vector<float> row((size_t) std::max(GH, GF));
    for (int64_t r = 0; r < GF; ++r) {
        for (int64_t i = 0; i < GH; ++i) row[i] = nd(rng);
        tf->from_float_ref(row.data(), blob.data() + r * f.up_row, GH);
    }
    for (int64_t r = 0; r < GH; ++r) {
        for (int64_t i = 0; i < GF; ++i) row[i] = nd(rng);
        tf->from_float_ref(row.data(), blob.data() + f.down_off + r * f.d_row, GF);
    }
    std::normal_distribution<float> xd(0.f, 8.f);   // wide enough that the cap bites on some rows
    std::vector<float> x((size_t) NT * GH);
    for (auto& v : x) v = xd(rng);

    // the CPU path: quantize -> gate/up rows + relu2 -> quantize h -> down rows
    const size_t act_bytes_t = (size_t) (GH / 32) * 34;   // Q8_0 blocks per token
    const size_t h_bytes_t = (size_t) (GF / 32) * 34;
    std::vector<uint8_t> act((size_t) NT * act_bytes_t), hq((size_t) NT * h_bytes_t);
    std::vector<float> ff((size_t) NT * GF), out((size_t) NT * GH);
    const void* actp[NT];
    float* ffp[NT];
    const void* hqp[NT];
    float* outp[NT];
    for (int t = 0; t < NT; ++t) {
        actp[t] = act.data() + (size_t) t * act_bytes_t;
        ffp[t] = ff.data() + (size_t) t * GF;
        hqp[t] = hq.data() + (size_t) t * h_bytes_t;
        outp[t] = out.data() + (size_t) t * GH;
        cpu::native_quant_act(f, x.data() + (size_t) t * GH, (void*) actp[t]);
    }
    cpu::native_gu_rows(f, blob.data(), actp, NT, ffp, 0, GF);
    for (int t = 0; t < NT; ++t) cpu::native_quant_h(f, ffp[t], (void*) hqp[t]);
    cpu::native_down_rows(f, blob.data(), hqp, NT, outp, 0, GH);

    // the card's path: the precise input quantizer, then the grouped kernel
    void *dblob, *dx, *dxq, *dscr;
    float* dout;
    unsigned long long* dptr;
    int32_t *dstart, *dn, *ddst, *dtok;
    if (cudaMalloc(&dblob, blob.size()) != cudaSuccess || cudaMalloc(&dx, x.size() * 4) != cudaSuccess ||
        cudaMalloc(&dxq, (size_t) NT * GH / 32 * 36) != cudaSuccess ||
        cudaMalloc(&dscr, basalt::kernels::native_expert_scratch_bytes(NT, GF)) != cudaSuccess ||
        cudaMalloc((void**) &dout, (size_t) NT * GH * 4) != cudaSuccess || cudaMalloc((void**) &dptr, 8) != cudaSuccess ||
        cudaMalloc((void**) &dstart, 8) != cudaSuccess || cudaMalloc((void**) &dn, 4) != cudaSuccess ||
        cudaMalloc((void**) &ddst, NT * 4) != cudaSuccess || cudaMalloc((void**) &dtok, NT * 4) != cudaSuccess) {
        std::printf("FAIL precise end-to-end: cudaMalloc\n");
        return failures + 1;
    }
    cudaMemcpy(dblob, blob.data(), blob.size(), cudaMemcpyHostToDevice);
    cudaMemcpy(dx, x.data(), x.size() * 4, cudaMemcpyHostToDevice);
    const unsigned long long p = (unsigned long long) dblob;
    const int32_t st[2] = {0, NT}, one = 1, idx[NT] = {0, 1, 2};
    cudaMemcpy(dptr, &p, 8, cudaMemcpyHostToDevice);
    cudaMemcpy(dstart, st, 8, cudaMemcpyHostToDevice);
    cudaMemcpy(dn, &one, 4, cudaMemcpyHostToDevice);
    cudaMemcpy(ddst, idx, NT * 4, cudaMemcpyHostToDevice);
    cudaMemcpy(dtok, idx, NT * 4, cudaMemcpyHostToDevice);
    quantize_q8_1_rows((const float*) dx, NT, GH, dxq, s, true);
    basalt::kernels::native_expert_grouped(L, dptr, dstart, dn, ddst, dtok, 1, NT, dxq, dscr, dout, s);
    cudaStreamSynchronize(s);
    if (cudaGetLastError() != cudaSuccess) {
        std::printf("FAIL precise end-to-end: the grouped launch failed\n");
        ++failures;
    }

    const size_t fa = ((size_t) NT * GF * 4 + 255) & ~(size_t) 255;
    const size_t hqb = (size_t) NT * (GF / 32) * 36;
    std::vector<float> gup(2 * fa / 4);
    std::vector<uint8_t> hqg(hqb);
    std::vector<float> outg((size_t) NT * GH);
    cudaMemcpy(gup.data(), dscr, 2 * fa, cudaMemcpyDeviceToHost);
    cudaMemcpy(hqg.data(), (char*) dscr + 3 * fa, hqb, cudaMemcpyDeviceToHost);
    cudaMemcpy(outg.data(), dout, out.size() * 4, cudaMemcpyDeviceToHost);
    {   // GPU component timings: the precise input quantizer and the grouped expert's relu2/quantize work.
        const int qi = 100, gi = 20;
        const auto time_quant = [&](bool precise) {
            cudaEvent_t a, b;
            cudaEventCreate(&a);
            cudaEventCreate(&b);
            cudaEventRecord(a, s);
            for (int i = 0; i < qi; ++i) quantize_q8_1_rows((const float*) dx, NT, GH, dxq, s, precise);
            cudaEventRecord(b, s);
            cudaStreamSynchronize(s);
            float ms = 0.f;
            cudaEventElapsedTime(&ms, a, b);
            cudaEventDestroy(a);
            cudaEventDestroy(b);
            return ms * 1000.0 / qi;
        };
        const double qp = time_quant(true), ql = time_quant(false);
        std::printf("bench GPU input quantization: precise %.1f us (legacy %.1f us, %.2fx)\n", qp, ql, qp / ql);
        const auto time_grouped = [&](bool precise) {
            basalt::kernels::NativeExpertLayout lp = L;
            lp.act_precise = precise;
            cudaEvent_t a, b;
            cudaEventCreate(&a);
            cudaEventCreate(&b);
            cudaEventRecord(a, s);
            for (int i = 0; i < gi; ++i)
                basalt::kernels::native_expert_grouped(lp, dptr, dstart, dn, ddst, dtok, 1, NT, dxq, dscr, dout, s);
            cudaEventRecord(b, s);
            cudaStreamSynchronize(s);
            float ms = 0.f;
            cudaEventElapsedTime(&ms, a, b);
            cudaEventDestroy(a);
            cudaEventDestroy(b);
            return ms * 1000.0 / gi;
        };
        const double gp = time_grouped(true), gl = time_grouped(false);
        std::printf("bench GPU grouped expert: precise %.1f us (legacy %.1f us, %.2fx)\n", gp, gl, gp / gl);
    }
    for (void* q : {dblob, dx, dxq, dscr, (void*) dout, (void*) dptr, (void*) dstart, (void*) dn, (void*) ddst,
                    (void*) dtok})
        cudaFree(q);

    // level 1: the gate/up dots, through the relu2 both sides apply.  native_gu_rows leaves h = relu2(dot) in ff,
    // while the grouped kernel's scratch holds the raw dots: it stores up rows [0, half) in its gate region and
    // [half, GF) in its up region, so token t's row r is gup[t * half + r] or gup[fa / 4 + t * half + r - half].
    // Comparing ff against relu2 of those dots checks the CPU's row products against the card's, bit for bit.
    const int half = (int) GF / 2;
    size_t bad = 0;
    std::string first;
    for (int t = 0; t < NT; ++t)
        for (int r = 0; r < (int) GF; ++r) {
            const float u = r < half ? gup[t * half + r] : gup[fa / 4 + t * half + r - half];
            const float href = relu2_ref(u, cap);
            const float c = ff[(size_t) t * GF + r];
            if (std::memcmp(&href, &c, 4) != 0) {
                if (bad < 4) {
                    char buf[192];
                    std::snprintf(buf, sizeof(buf), "token %d row %d: cpu h %a, relu2(gpu dot %a) %a", t, r,
                                  (double) c, (double) u, (double) href);
                    if (first.empty()) first = buf;
                }
                ++bad;
            }
        }
    if (bad) {
        std::printf("FAIL precise end-to-end (dots): %zu of %zu gate/up rows differ\n%s\n", bad, (size_t) NT * GF,
                    first.c_str());
        failures += (int) bad;
    }
    // level 2: the h blocks - the card's Q8_1 (d in the low half of ds, codes at +4) against the CPU's Q8_0
    bad = 0;
    first.clear();
    for (size_t b = 0; b < hqb / 36; ++b) {
        const uint8_t* gp = hqg.data() + b * 36;
        const uint8_t* cp = hq.data() + b * 34;
        const uint16_t gd = le16(gp), cd = le16(cp);
        const int8_t* gq = (const int8_t*) (gp + 4);
        const int8_t* cq = (const int8_t*) (cp + 2);
        const bool md = gd != cd && !(half_nan(gd) && half_nan(cd));
        bool mq = false;
        for (int i = 0; i < 32; ++i) mq = mq || gq[i] != cq[i];
        if (md || mq) {
            if (bad < 4) {
                char buf[192];
                std::snprintf(buf, sizeof(buf), "h block %zu: cpu d %04x qs[0..3] %d,%d,%d,%d / gpu d %04x %d,%d,%d,%d",
                              b, cd, cq[0], cq[1], cq[2], cq[3], gd, gq[0], gq[1], gq[2], gq[3]);
                if (first.empty()) first = buf;
            }
            ++bad;
        }
    }
    if (bad) {
        std::printf("FAIL precise end-to-end (h blocks): %zu of %zu differ\n%s\n", bad, hqb / 36, first.c_str());
        failures += (int) bad;
    }
    // level 3: the expert outputs, bit for bit
    bad = 0;
    first.clear();
    for (size_t i = 0; i < out.size(); ++i) {
        if (std::memcmp(&out[i], &outg[i], 4) != 0) {
            if (bad < 4) {
                char buf[160];
                std::snprintf(buf, sizeof(buf), "output %zu: cpu %a gpu %a", i, (double) out[i], (double) outg[i]);
                if (first.empty()) first = buf;
            }
            ++bad;
        }
    }
    if (bad) {
        std::printf("FAIL precise end-to-end (outputs): %zu of %zu differ\n%s\n", bad, out.size(), first.c_str());
        failures += (int) bad;
    }
    if (!failures)
        std::printf("precise end-to-end: cpu == gpu bitwise (dots, %zu h blocks, %zu outputs)\n", hqb / 36, out.size());
    {   // microbench: the down rows for one token and for a speculative batch, precise against legacy (act_precise off)
        const int iters = 20;
        std::vector<float> outs(8 * (size_t) GH);
        const void* h8[8];
        float* o8[8];
        for (int t = 0; t < 8; ++t) {
            h8[t] = hqp[0];   // the same activation for every token: this times the kernel, not the caches
            o8[t] = outs.data() + (size_t) t * GH;
        }
        const auto time_rows = [&](const cpu::NativeFmt& fm, int nt) {
            const auto t0 = std::chrono::steady_clock::now();
            for (int i = 0; i < iters; ++i) cpu::native_down_rows(fm, blob.data(), h8, nt, o8, 0, (int) GH);
            return std::chrono::duration<double, std::micro>(std::chrono::steady_clock::now() - t0).count() / iters;
        };
        cpu::NativeFmt legacy = f;
        legacy.act_precise = false;
        for (int nt : {1, 3, 7}) {
            const double tp = time_rows(f, nt), tl = time_rows(legacy, nt);
            std::printf("bench precise down rows, %d token%s: %.1f us (legacy %.1f us, %.2fx)\n", nt, nt > 1 ? "s" : "",
                        tp, tl, tp / tl);
        }
    }
    {   // component timings: the precise activation work versus the legacy CPU paths
        const int iters = 50;
        cpu::NativeFmt legacy = f;
        legacy.act_precise = false;
        const auto time_quant = [&](const cpu::NativeFmt& fm) {
            const auto t0 = std::chrono::steady_clock::now();
            for (int i = 0; i < iters; ++i) cpu::native_quant_h(fm, ffp[0], (void*) hqp[0]);
            return std::chrono::duration<double, std::micro>(std::chrono::steady_clock::now() - t0).count() / iters;
        };
        const double qp = time_quant(f), ql = time_quant(legacy);
        std::printf("bench precise h quantization: %.1f us (legacy %.1f us, %.2fx)\n", qp, ql, qp / ql);
        std::vector<float> raw((size_t) GF);
        for (int r = 0; r < GF; ++r) raw[r] = r < half ? gup[r] : gup[fa / 4 + r - half];
        volatile float sink = 0.f;
        const auto time_relu = [&](bool precise) {
            const auto t0 = std::chrono::steady_clock::now();
            for (int i = 0; i < iters; ++i) {
                float v = 0.f;
                for (int r = 0; r < GF; ++r) {
                    if (precise) v += basalt::kernels::relu2_pinned(raw[r], cap);
                    else {
                        const float z = std::max(cap * std::tanh(raw[r] / cap), 0.f);
                        v += z * z;
                    }
                }
                sink = v;
            }
            return std::chrono::duration<double, std::micro>(std::chrono::steady_clock::now() - t0).count() / iters;
        };
        const double rp = time_relu(true), rl = time_relu(false);
        std::printf("bench scalar precise relu2: %.1f us (legacy %.1f us, %.2fx; sink %.3f)\n", rp, rl, rp / rl,
                    (double) sink);
        if (cpu::cpu_avx512_ok()) {
            std::vector<float> work(GF);
            const auto time_avx = [&] {
                const auto t0 = std::chrono::steady_clock::now();
                for (int i = 0; i < iters; ++i) {
                    std::memcpy(work.data(), raw.data(), raw.size() * sizeof(float));
                    cpu::relu2_pinned_avx512(work.data(), GF, cap);
                    sink = work[0];
                }
                return std::chrono::duration<double, std::micro>(std::chrono::steady_clock::now() - t0).count() / iters;
            };
            const double ra = time_avx();
            std::printf("bench avx512 relu2: %.1f us (scalar precise %.1f us, legacy %.1f us)\n", ra, rp, rl);
        }
        {   // the complete gate/up path, including its activation and relu2 work
            const void* a1[1] = {actp[0]};
            float* f1[1] = {ffp[0]};
            const auto time_gu = [&](const cpu::NativeFmt& fm) {
                const auto t0 = std::chrono::steady_clock::now();
                for (int i = 0; i < iters; ++i) cpu::native_gu_rows(fm, blob.data(), a1, 1, f1, 0, GF);
                return std::chrono::duration<double, std::micro>(std::chrono::steady_clock::now() - t0).count() / iters;
            };
            const double gp = time_gu(f), gl = time_gu(legacy);
            std::printf("bench precise gate/up rows: %.1f us (legacy %.1f us, %.2fx)\n", gp, gl, gp / gl);
        }
    }
    return failures;
}

}  // namespace

int check_gateless_precise(cudaStream_t s) {
    int failures = check_reference_expectations();
    failures += check_precise_selftest();
    failures += check_relu2(s);
    failures += check_precise_quantizer(s);      // the precise quantizer's GPU entry points, bitwise vs the reference
    failures += check_precise_quantizer_cpu();   // the CPU's precise Q8_0 quantizer, bitwise vs the same reference
    if (cpu::cpu_avx512_ok()) failures += check_precise_quantizer_avx(cpu::quantize_q8_0_precise_avx512);
    if (cpu::cpu_avx512_ok()) failures += check_precise_rows_avx_oracle(cpu::native_mxfp4_rows_precise_avx512, "AVX-512");
#if defined(__x86_64__) || defined(_M_X64)
    if (cpu::cpu_avx2_ok()) failures += check_precise_rows_avx_oracle(cpu::mxfp4_256_precise_base, "AVX2");
    if (cpu::cpu_avx2_ok()) {
        failures += check_precise_quantizer_avx(cpu::quantize_q8_0_precise_avx2);
        for (const auto& edge : edge_cases()) {
            auto got = edge.x;
            cpu::relu2_pinned_avx2(got.data(), 31, 16.f);
            for (int i = 0; i < 31; ++i)
                if (fbits(got[i]) != fbits(relu2_ref(edge.x[i], 16.f))) {
                    std::printf("FAIL precise AVX2 relu2 for %a\n", edge.x[i]);
                    ++failures;
                    break;
                }
        }
    }
    if (cpu::cpu_avxvnni_ok()) failures += check_precise_rows_avx_oracle(cpu::mxfp4_256_precise_vnni, "AVX-VNNI");
#endif
    failures += check_precise_relu2_grouped(s);  // the fused precise relu2 + quantize, bitwise vs the reference
    failures += check_precise_end_to_end(s);     // the whole gateless path, cpu vs gpu bitwise
    failures += report_legacy_quantizer_divergence(s);
    return failures;
}

}  // namespace native_expert_parity_test
