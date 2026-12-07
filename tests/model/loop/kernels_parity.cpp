// The looped adapter's row kernels (basalt/model/loop/kernels.hpp) against an FP64 host reference, and their fixed order:
// a row's bits are the same whatever the launch holds (one row, a decode-width window, a prompt-width chunk), past 65535
// rows too.  Exits 77 without a CUDA device.
#include "basalt/model/loop/kernels.hpp"

#include <cuda_runtime.h>

#include <cmath>
#include <cstdio>
#include <cstring>
#include <string>
#include <vector>

namespace k = basalt::kernels;

namespace {

int failures = 0;

void check(bool ok, const std::string& what) {
    if (!ok) {
        std::fprintf(stderr, "FAIL: %s\n", what.c_str());
        ++failures;
    }
}

std::vector<float> values(size_t n, uint32_t seed, float scale = 1.0f, float offset = 0.0f) {
    std::vector<float> v(n);
    uint32_t s = seed * 2654435761u + 1;
    for (float& x : v) {
        s = s * 1664525u + 1013904223u;
        x = offset + scale * ((float) (s >> 8) / (float) (1u << 24) - 0.5f);
    }
    return v;
}

struct Dev {
    float* p = nullptr;
    explicit Dev(size_t n) { cudaMalloc(&p, n * sizeof(float) + 1); }
    explicit Dev(const std::vector<float>& h) : Dev(h.size()) { cudaMemcpy(p, h.data(), h.size() * sizeof(float), cudaMemcpyHostToDevice); }
    ~Dev() { cudaFree(p); }
    std::vector<float> get(size_t n) const {
        std::vector<float> h(n);
        cudaMemcpy(h.data(), p, n * sizeof(float), cudaMemcpyDeviceToHost);
        return h;
    }
};

double rel_err(const std::vector<float>& got, const std::vector<double>& want) {
    double num = 0, den = 0;
    for (size_t i = 0; i < want.size(); ++i) {
        num = std::fmax(num, std::fabs((double) got[i] - want[i]));
        den = std::fmax(den, std::fabs(want[i]));
    }
    return num / (den > 0 ? den : 1);
}

bool same_bits(const float* a, const float* b, size_t n) { return std::memcmp(a, b, n * sizeof(float)) == 0; }

// host FP64 references
std::vector<double> gemm_ref(const std::vector<float>& x, const std::vector<float>& w, const std::vector<float>* y0, int64_t n,
                             int64_t out, int64_t in) {
    std::vector<double> y((size_t) (n * out));
    for (int64_t t = 0; t < n; ++t)
        for (int64_t o = 0; o < out; ++o) {
            double s = y0 ? (*y0)[(size_t) (t * out + o)] : 0.0;
            for (int64_t j = 0; j < in; ++j) s += (double) x[(size_t) (t * in + j)] * w[(size_t) (o * in + j)];
            y[(size_t) (t * out + o)] = s;
        }
    return y;
}

// per (row, stream): x / sqrt(mean(x^2) + eps) w, and the root
void grms_ref(const double* x, const float* w, double* y, double* rms, int64_t hc, int64_t ne) {
    for (int64_t c = 0; c < hc; ++c) {
        double ss = 0;
        for (int64_t j = 0; j < ne; ++j) ss += x[c * ne + j] * x[c * ne + j];
        const double r = std::sqrt(ss / (double) ne + 1e-6);
        if (rms) rms[c] = r;
        for (int64_t j = 0; j < ne; ++j) y[c * ne + j] = x[c * ne + j] / r * (w ? (double) w[c * ne + j] : 1.0);
    }
}

double stream_rms(const double* v, int64_t ne) {
    double ss = 0;
    for (int64_t j = 0; j < ne; ++j) ss += v[j] * v[j];
    return std::sqrt(ss / (double) ne + 1e-6);
}

void test_gemm() {
    std::string err;
    // shapes: inner widths inside one chunk, on a chunk edge and across chunks; outputs below and above a tile; a
    // low-rank down projection over a prompt block's rows (the shape the split tiles are for)
    const int64_t shapes[][3] = {{5, 3, 100}, {130, 256, 100}, {64, 700, 100}, {7, 1300, 100}, {128, 8192, 256}};
    for (const auto& sh : shapes) {
        const int64_t out = sh[0], in = sh[1], n = sh[2];
        const size_t part_floats = (size_t) (n * out * ((in + k::kLoopChunk - 1) / k::kLoopChunk));
        const std::vector<float> x = values((size_t) (n * in), 1), w = values((size_t) (out * in), 2), y0 = values((size_t) (n * out), 3);
        Dev dx(x), dw(w), dy((size_t) (n * out)), dacc(y0), done((size_t) out), dwin((size_t) (8 * out)), dsp((size_t) (n * out)),
            dspacc(y0), dpart(part_floats);
        const bool ok = k::loop_gemm(dx.p, in, dw.p, in, dy.p, out, n, out, in, false, nullptr, 0, nullptr, err) &&
                        k::loop_gemm(dx.p, in, dw.p, in, dacc.p, out, n, out, in, true, nullptr, 0, nullptr, err) &&
                        k::loop_gemm(dx.p, in, dw.p, in, dsp.p, out, n, out, in, false, dpart.p, part_floats, nullptr, err) &&
                        k::loop_gemm(dx.p, in, dw.p, in, dspacc.p, out, n, out, in, true, dpart.p, part_floats, nullptr, err);
        check(ok, "loop_gemm launches: " + err);
        const std::vector<float> y = dy.get((size_t) (n * out)), acc = dacc.get((size_t) (n * out));
        const std::string tag = " (out " + std::to_string((long long) out) + ", in " + std::to_string((long long) in) + ")";
        check(rel_err(y, gemm_ref(x, w, nullptr, n, out, in)) < 1e-5, "loop_gemm against FP64" + tag);
        check(rel_err(acc, gemm_ref(x, w, &y0, n, out, in)) < 1e-5, "accumulating loop_gemm against FP64" + tag);
        // the tiles with a block per chunk (where the inner dimension has several) against the tiles summing them all
        check(same_bits(dsp.get((size_t) (n * out)).data(), y.data(), (size_t) (n * out)) &&
                  same_bits(dspacc.get((size_t) (n * out)).data(), acc.data(), (size_t) (n * out)),
              "split tiles give the tiles' bits" + tag);
        // the same rows from a one-row launch and an eight-row window: without the scratch the warp shape (several
        // chunks) or the tiles (one), with it the tiles split by chunk, against the tiles over all n rows
        bool bits = true;
        for (int64_t t : {(int64_t) 0, (int64_t) 37, n - 1}) {
            check(k::loop_gemm(dx.p + t * in, in, dw.p, in, done.p, out, 1, out, in, false, nullptr, 0, nullptr, err), err);
            bits = bits && same_bits(done.get((size_t) out).data(), y.data() + t * out, (size_t) out);
        }
        check(k::loop_gemm(dx.p + 40 * in, in, dw.p, in, dwin.p, out, 8, out, in, false, nullptr, 0, nullptr, err), err);
        bits = bits && same_bits(dwin.get((size_t) (8 * out)).data(), y.data() + 40 * out, (size_t) (8 * out));
        check(k::loop_gemm(dx.p + 40 * in, in, dw.p, in, dwin.p, out, 8, out, in, false, dpart.p, part_floats, nullptr, err), err);
        bits = bits && same_bits(dwin.get((size_t) (8 * out)).data(), y.data() + 40 * out, (size_t) (8 * out));
        check(k::loop_gemm(dx.p + 37 * in, in, dw.p, in, done.p, out, 1, out, in, false, dpart.p, part_floats, nullptr, err), err);
        bits = bits && same_bits(done.get((size_t) out).data(), y.data() + 37 * out, (size_t) out);
        check(bits, "a row's bits do not depend on its launch" + tag);
    }
    check(!k::loop_gemm(nullptr, 0, nullptr, 0, nullptr, 0, 1, 1, k::kLoopMaxInner + 1, false, nullptr, 0, nullptr, err) &&
              err.find("inner dimension") != std::string::npos,
          "an inner dimension past the limit is refused");
}

void test_many_rows() {
    std::string err;
    const int64_t n = 70000, hc = 2, ne = 16, hcd = hc * ne, out = 3;
    const std::vector<float> x = values((size_t) (n * hcd), 4), w = values((size_t) (out * hcd), 5);
    Dev dx(x), dw(w), dy((size_t) (n * out)), dn((size_t) (n * hcd)), done((size_t) hcd), dgo((size_t) out);
    check(k::loop_gemm(dx.p, hcd, dw.p, hcd, dy.p, out, n, out, hcd, false, nullptr, 0, nullptr, err) &&
              k::loop_grms(dx.p, nullptr, dn.p, nullptr, n, hc, ne, nullptr, err) && cudaDeviceSynchronize() == cudaSuccess,
          "launches past 65535 rows: " + err);
    const int64_t t = n - 1;
    check(k::loop_gemm(dx.p + t * hcd, hcd, dw.p, hcd, dgo.p, out, 1, out, hcd, false, nullptr, 0, nullptr, err) &&
              k::loop_grms(dx.p + t * hcd, nullptr, done.p, nullptr, 1, hc, ne, nullptr, err),
          err);
    check(same_bits(dy.get((size_t) (n * out)).data() + t * out, dgo.get((size_t) out).data(), (size_t) out) &&
              same_bits(dn.get((size_t) (n * hcd)).data() + t * hcd, done.get((size_t) hcd).data(), (size_t) hcd),
          "the last of 70000 rows matches its own launch");
}

struct Shape {
    int64_t hc, ne, rank;
};

void test_entry_and_mixer(const Shape& sh, bool weighted, bool match) {
    std::string err;
    const int64_t n = 40, hc = sh.hc, ne = sh.ne, hcd = hc * ne, r = sh.rank;
    const std::string tag = " (hc " + std::to_string((long long) hc) + ", width " + std::to_string((long long) ne) + (weighted ? ", norms" : "") +
                            (match ? ", matched)" : ")");
    const std::vector<float> anchor = values((size_t) (n * hcd), 10, 2.0f), mprev = values((size_t) (n * hcd), 11, 3.0f),
                             R0 = values((size_t) (n * hcd), 12, 1.5f);
    const std::vector<float> ns = values((size_t) hcd, 13, 0.5f, 1.0f), na = values((size_t) hcd, 14, 0.5f, 1.0f),
                             ea = values((size_t) (r * 2 * hcd), 15, 0.2f), eb = values((size_t) (hcd * r), 16, 0.2f),
                             gs = values((size_t) hcd, 17), gm = values((size_t) hcd, 18), ma = values((size_t) (r * hcd), 19, 0.2f),
                             mb = values((size_t) (hcd * r), 20, 0.2f), g = values((size_t) hcd, 21), dk = values((size_t) hcd, 22, 0.2f);
    Dev dA(anchor), dM(mprev), dR((size_t) (n * hcd)), dR1((size_t) hcd), dX(R0), dX1(std::vector<float>(R0.begin() + 17 * hcd, R0.begin() + 18 * hcd));
    Dev dns(ns), dna(na), dea(ea), deb(eb), dgs(gs), dgm(gm), dma(ma), dmb(mb), dg(g), ddk(dk);
    const k::LoopScratchFloats sf = k::loop_scratch_floats(n, hc, ne, (int) r);
    Dev dscr(sf.total()), dscr1(k::loop_scratch_floats(1, hc, ne, (int) r).total());
    const k::LoopScratch s = k::loop_scratch_at(dscr.p, n, hc, ne, (int) r), s1 = k::loop_scratch_at(dscr1.p, 1, hc, ne, (int) r);

    k::LoopEntry e;
    e.norm_s = weighted ? dns.p : nullptr;
    e.norm_a = weighted ? dna.p : nullptr;
    e.a = dea.p;
    e.b = deb.p;
    e.gs = dgs.p;
    e.gm = dgm.p;
    e.rank = (int) r;
    e.delta_rms_match = match;
    k::LoopMixer m;
    m.norm = weighted ? dns.p : nullptr;
    m.a = dma.p;
    m.b = dmb.p;
    m.g = dg.p;
    m.dk = ddk.p;
    m.rank = (int) r;
    m.delta_rms_match = match;
    const int64_t t = 17;
    check(k::loop_entry_rows(e, dA.p, dM.p, dR.p, n, hc, ne, s, nullptr, err) &&
              k::loop_entry_rows(e, dA.p + t * hcd, dM.p + t * hcd, dR1.p, 1, hc, ne, s1, nullptr, err) &&
              k::loop_mixer_rows(m, dM.p, dX.p, n, hc, ne, s, nullptr, err) &&
              k::loop_mixer_rows(m, dM.p + t * hcd, dX1.p, 1, hc, ne, s1, nullptr, err),
          "entry and mixer launch: " + err);
    const std::vector<float> R = dR.get((size_t) (n * hcd)), X = dX.get((size_t) (n * hcd));
    check(same_bits(R.data() + t * hcd, dR1.get((size_t) hcd).data(), (size_t) hcd) &&
              same_bits(X.data() + t * hcd, dX1.get((size_t) hcd).data(), (size_t) hcd),
          "entry and mixer rows do not depend on the launch" + tag);

    std::vector<double> Rw((size_t) (n * hcd)), Xw((size_t) (n * hcd));
    std::vector<double> a(hcd), mp(hcd), sn(hcd), an(hcd), arms(hc), cat(2 * hcd), lo(r), d(hcd), x(hcd);
    for (int64_t row = 0; row < n; ++row) {
        for (int64_t j = 0; j < hcd; ++j) {
            a[j] = anchor[row * hcd + j];
            mp[j] = mprev[row * hcd + j];
            x[j] = R0[row * hcd + j];
        }
        // entry: R = a + gs (s_hat - a) + gm d
        grms_ref(mp.data(), weighted ? ns.data() : nullptr, sn.data(), nullptr, hc, ne);
        grms_ref(a.data(), weighted ? na.data() : nullptr, an.data(), arms.data(), hc, ne);
        for (int64_t q = 0; q < r; ++q) {
            double v = 0;
            for (int64_t j = 0; j < hcd; ++j) v += ea[q * 2 * hcd + j] * sn[j] + ea[q * 2 * hcd + hcd + j] * an[j];
            lo[q] = v;
        }
        for (int64_t j = 0; j < hcd; ++j) {
            double v = 0;
            for (int64_t q = 0; q < r; ++q) v += eb[j * r + q] * lo[q];
            d[j] = v;
        }
        for (int64_t c = 0; c < hc; ++c) {
            const double s_rms = stream_rms(sn.data() + c * ne, ne), d_rms = stream_rms(d.data() + c * ne, ne);
            for (int64_t j = c * ne; j < (c + 1) * ne; ++j) {
                const double s_hat = sn[j] * arms[c] / s_rms, dd = match ? d[j] * arms[c] / d_rms : d[j];
                Rw[row * hcd + j] = a[j] + gs[j] * (s_hat - a[j]) + gm[j] * dd;
            }
        }
        // mixer: R = R + dk R + g d
        grms_ref(mp.data(), weighted ? ns.data() : nullptr, sn.data(), nullptr, hc, ne);
        for (int64_t q = 0; q < r; ++q) {
            double v = 0;
            for (int64_t j = 0; j < hcd; ++j) v += ma[q * hcd + j] * sn[j];
            lo[q] = v;
        }
        for (int64_t j = 0; j < hcd; ++j) {
            double v = 0;
            for (int64_t q = 0; q < r; ++q) v += mb[j * r + q] * lo[q];
            d[j] = v;
        }
        for (int64_t c = 0; c < hc; ++c) {
            const double x_rms = stream_rms(x.data() + c * ne, ne), d_rms = stream_rms(d.data() + c * ne, ne);
            for (int64_t j = c * ne; j < (c + 1) * ne; ++j)
                Xw[row * hcd + j] = x[j] + dk[j] * x[j] + g[j] * (match ? d[j] * x_rms / d_rms : d[j]);
        }
    }
    check(rel_err(R, Rw) < 1e-4, "entry against FP64" + tag);
    check(rel_err(X, Xw) < 1e-4, "mixer against FP64" + tag);
}

void test_lora() {
    std::string err;
    const int64_t n = 50, in = 300, out = 70, r = 16, ldy = out + 5;
    const std::vector<float> x = values((size_t) (n * in), 30), a = values((size_t) (r * in), 31, 0.2f), b = values((size_t) (out * r), 32, 0.2f),
                             y0 = values((size_t) (n * ldy), 33);
    Dev dx(x), da(a), db(b), dy(y0), dtmp((size_t) (n * r));
    k::LoopLora l;
    l.a = da.p;
    l.b = db.p;
    l.in = (int) in;
    l.out = (int) out;
    l.rank = (int) r;
    check(k::loop_lora_rows(l, dx.p, in, dy.p, ldy, n, dtmp.p, nullptr, err), "loop_lora_rows: " + err);
    const std::vector<float> y = dy.get((size_t) (n * ldy));
    std::vector<float> got;
    std::vector<double> want;
    bool pad = true;
    for (int64_t t = 0; t < n; ++t) {
        for (int64_t o = 0; o < out; ++o) {
            double v = y0[t * ldy + o];
            for (int64_t q = 0; q < r; ++q) {
                double lo = 0;
                for (int64_t j = 0; j < in; ++j) lo += (double) a[q * in + j] * x[t * in + j];
                v += b[o * r + q] * lo;
            }
            got.push_back(y[t * ldy + o]);
            want.push_back(v);
        }
        for (int64_t o = out; o < ldy; ++o) pad = pad && y[t * ldy + o] == y0[t * ldy + o];
    }
    check(rel_err(got, want) < 1e-5, "LoRA rows against FP64");
    check(pad, "LoRA rows write only their outputs");
}

void test_f16_rows() {
    std::string err;
    const int64_t rows = 3, cols = 5, lds = 8;
    std::vector<uint16_t> h((size_t) (rows * lds));
    for (size_t i = 0; i < h.size(); ++i) h[i] = (uint16_t) (0x3c00 + i);   // 1 + i / 1024
    uint16_t* dh = nullptr;
    cudaMalloc(&dh, h.size() * 2);
    cudaMemcpy(dh, h.data(), h.size() * 2, cudaMemcpyHostToDevice);
    Dev dst((size_t) (rows * cols));
    check(k::loop_f16_rows(dh, lds, dst.p, cols, rows, nullptr, err), "loop_f16_rows: " + err);
    const std::vector<float> f = dst.get((size_t) (rows * cols));
    bool ok = true;
    for (int64_t r = 0; r < rows; ++r)
        for (int64_t c = 0; c < cols; ++c) ok = ok && f[r * cols + c] == 1.0f + (float) (r * lds + c) / 1024.0f;
    check(ok, "f16 rows widen exactly");
    cudaFree(dh);
}

}  // namespace

int main() {
    int devices = 0;
    if (cudaGetDeviceCount(&devices) != cudaSuccess || devices == 0) {
        std::printf("loop kernels: no CUDA device, skipped\n");
        return 77;
    }
    test_gemm();
    test_many_rows();
    for (bool weighted : {false, true})
        for (bool match : {false, true}) test_entry_and_mixer({2, 300, 8}, weighted, match);
    test_entry_and_mixer({4, 512, 128}, true, true);
    test_lora();
    test_f16_rows();
    if (cudaDeviceSynchronize() != cudaSuccess) check(false, "the device faulted");
    if (failures) return 1;
    std::printf("loop kernels: ok\n");
    return 0;
}
