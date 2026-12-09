// src/models/deepseek41/dspark_parity.cpp - parity of the DSpark drafter's kernels against plain CPU references, at the
// drafter's geometry (5120 -> 2304 -> 5120 MXFP4 experts, 512-wide latents, a 129280-row rank-256 Markov table), with
// a microbench line for the expert kernels; and a drafter that keeps some experts computes what the whole one does on them.
#include "basalt/core/device_copy.hpp"
#include "basalt/kernels/native_mmvq.hpp"
#include "basalt/kernels/sampler.hpp"
#include "basalt/models/deepseek41/kernels.hpp"
#include "models/deepseek41/dspark.hpp"
#include "models/deepseek41/dspark_kernels.hpp"
#include "models/deepseek41/kernels/test_util.hpp"
#include "models/deepseek41/ops.hpp"

#include <algorithm>
#include <cmath>
#include <cstring>
#include <cstdio>
#include <limits>
#include <map>
#include <random>
#include <vector>

using namespace basalt::models::deepseek41;
using dstest::check;
using dstest::Dev;

namespace {

const float kMx[16] = {0, 1, 2, 3, 4, 6, 8, 12, -0.f, -1, -2, -3, -4, -6, -8, -12};

float scale_of(unsigned e) {
    uint32_t bits = e < 2 ? (0x00200000u << e) : ((e - 1) << 23);
    float f;
    std::memcpy(&f, &bits, 4);
    return f;
}

// One MXFP4 row dot x, in double.
double row_dot(const uint8_t* row, const float* x, int n) {
    double s = 0;
    for (int b = 0; b < n / 32; ++b) {
        const uint8_t* blk = row + (size_t) b * 17;
        const double sc = scale_of(blk[0]);
        for (int j = 0; j < 16; ++j) {
            s += sc * kMx[blk[1 + j] & 15] * x[b * 32 + j];
            s += sc * kMx[blk[1 + j] >> 4] * x[b * 32 + j + 16];
        }
    }
    return s;
}

std::vector<uint8_t> random_mxfp4(std::mt19937& rng, size_t rows, int n_in) {
    std::vector<uint8_t> w(rows * mxfp4_row_bytes(n_in) + kMxfp4Pad);
    for (size_t i = 0; i < w.size(); ++i) w[i] = (uint8_t) (rng() & 0xff);
    for (size_t r = 0; r < rows; ++r)
        for (int b = 0; b < n_in / 32; ++b) w[r * mxfp4_row_bytes(n_in) + (size_t) b * 17] = (uint8_t) (118 + rng() % 6);
    return w;
}

// fp16 bits as a float (normal and zero values).
float half_bits(uint16_t h) {
    const uint32_t e = (h >> 10) & 31, m = h & 1023, sign = (uint32_t) (h >> 15) << 31;
    uint32_t bits = sign;
    if (e) bits |= ((e + 112) << 23) | (m << 13);
    else if (m) {   // subnormal
        int k = 0;
        uint32_t mm = m;
        while (!(mm & 1024)) { mm <<= 1; ++k; }
        bits |= ((uint32_t) (113 - k) << 23) | ((mm & 1023) << 13);
    }
    float f;
    std::memcpy(&f, &bits, 4);
    return f;
}

// The values q8_1 blocks (fp16 scale and sum, 32 int8) stand for.
std::vector<float> q8_1_values(const std::vector<uint8_t>& q, size_t n) {
    std::vector<float> v(n);
    for (size_t b = 0; b < n / 32; ++b) {
        const uint8_t* blk = &q[b * 36];
        const float d = half_bits((uint16_t) (blk[0] | blk[1] << 8));
        for (int i = 0; i < 32; ++i) v[b * 32 + i] = d * (float) (int8_t) blk[4 + i];
    }
    return v;
}

int failures = 0;

void verdict(const char* what, const dstest::Err& e, double tol) {
    const bool ok = e.rms_rel < tol;
    std::printf("%-22s rms_rel %.2e max_abs %.2e  %s\n", what, e.rms_rel, e.max_abs, ok ? "ok" : "FAIL");
    if (!ok) ++failures;
}

}  // namespace

int main() {
    std::mt19937 rng(7);
    std::normal_distribution<float> nd(0.f, 1.f);
    constexpr int kT = 5, kK = 3, kE = 16, kIn = 5120, kFF = 2304, kOut = 5120;
    cudaEvent_t e0, e1;
    cudaEventCreate(&e0);
    cudaEventCreate(&e1);

    // ---- routed experts
    const auto gate = random_mxfp4(rng, (size_t) kE * kFF, kIn), up = random_mxfp4(rng, (size_t) kE * kFF, kIn);
    const auto down = random_mxfp4(rng, (size_t) kE * kOut, kFF);
    std::vector<float> x((size_t) kT * kIn);
    for (float& v : x) v = nd(rng);
    std::vector<int32_t> ids(kT * kK);
    for (int p = 0; p < kT * kK; ++p) ids[p] = (int32_t) (rng() % kE);
    Dev<uint8_t> dg(gate), du(up), dd(down);
    Dev<float> dx(x), dout((size_t) kT * kK * kOut);
    Dev<int32_t> did(ids);
    cudaStream_t qs;
    check(cudaStreamCreate(&qs), "stream");
    Dev<uint8_t> dxq(basalt::kernels::native_q8_1_bytes(kIn, kT)), dhq(basalt::kernels::native_q8_1_bytes(kT * kK * kFF, 1));
    basalt::kernels::native_quantize_q8_1(dx.p, dxq.p, kIn, kT, qs);
    dspark_moe_gate_up(dg.p, du.p, kIn, kFF, dxq.p, did.p, kT, kK, 10.f, nullptr, dhq.p, qs);
    dspark_moe_down(dd.p, kFF, kOut, dhq.p, did.p, kT, kK, nullptr, dout.p, qs);
    check(cudaDeviceSynchronize(), "experts");
    // the references take the values the q8_1 activations stand for
    const std::vector<float> xv = q8_1_values(dxq.down(), x.size());
    std::vector<float> h_ref((size_t) kT * kK * kFF), o_ref((size_t) kT * kK * kOut);
    for (int p = 0; p < kT * kK; ++p) {
        const int t = p / kK, e = ids[p];
        for (int r = 0; r < kFF; ++r) {
            const double g = std::fmin(row_dot(&gate[((size_t) e * kFF + r) * mxfp4_row_bytes(kIn)], &xv[(size_t) t * kIn], kIn), 10.0);
            const double u = std::fmin(std::fmax(row_dot(&up[((size_t) e * kFF + r) * mxfp4_row_bytes(kIn)], &xv[(size_t) t * kIn], kIn), -10.0), 10.0);
            h_ref[(size_t) p * kFF + r] = (float) (g / (1.0 + std::exp(-g)) * u);
        }
    }
    const std::vector<uint8_t> hq_got = dhq.down();
    const std::vector<float> hv = q8_1_values(hq_got, h_ref.size());
    verdict("moe gate_up (q8_1)", dstest::compare(hv, h_ref, 1e-2), 3e-2);
    {   // against fp32 activations, what the kernels before q8_1 computed: the activations' rounding
        std::vector<float> h32(h_ref.size());
        for (int p = 0; p < kT * kK; ++p) {
            const int t = p / kK, e = ids[p];
            for (int r = 0; r < kFF; ++r) {
                const double g = std::fmin(row_dot(&gate[((size_t) e * kFF + r) * mxfp4_row_bytes(kIn)], &x[(size_t) t * kIn], kIn), 10.0);
                const double u = std::fmin(std::fmax(row_dot(&up[((size_t) e * kFF + r) * mxfp4_row_bytes(kIn)], &x[(size_t) t * kIn], kIn), -10.0), 10.0);
                h32[(size_t) p * kFF + r] = (float) (g / (1.0 + std::exp(-g)) * u);
            }
        }
        verdict("moe gate_up vs fp32 x", dstest::compare(hv, h32, 1e-2), 3e-2);
    }
    const std::vector<float> o_got = dout.down();
    for (int p = 0; p < kT * kK; ++p)
        for (int r = 0; r < kOut; ++r)
            o_ref[(size_t) p * kOut + r] = (float) row_dot(&down[((size_t) ids[p] * kOut + r) * mxfp4_row_bytes(kFF)], &hv[(size_t) p * kFF], kFF);
    verdict("moe down", dstest::compare(o_got, o_ref, 1e-2), 1e-4);
    {   // against the fp32 hidden rows
        std::vector<float> o32(o_ref.size());
        for (int p = 0; p < kT * kK; ++p)
            for (int r = 0; r < kOut; ++r)
                o32[(size_t) p * kOut + r] = (float) row_dot(&down[((size_t) ids[p] * kOut + r) * mxfp4_row_bytes(kFF)], &h_ref[(size_t) p * kFF], kFF);
        verdict("moe down vs fp32 h", dstest::compare(o_got, o32, 1e-2), 3e-2);
    }
    {   // frozen: the quantized hidden state and down output hash to the bits of the dp4a kernels
        constexpr uint64_t kFrozen = 0xaab7159af4b976c7ull;
        uint64_t hh = 1469598103934665603ull;
        for (uint8_t b : hq_got) hh = (hh ^ b) * 1099511628211ull;
        const uint8_t* ob = reinterpret_cast<const uint8_t*>(o_got.data());
        for (size_t i = 0; i < o_got.size() * sizeof(float); ++i) hh = (hh ^ ob[i]) * 1099511628211ull;
        const bool ok = hh == kFrozen;
        std::printf("moe frozen             %016llx (want %016llx)  %s\n", (unsigned long long) hh, (unsigned long long) kFrozen, ok ? "ok" : "FAIL");
        if (!ok) ++failures;
    }
    {   // a head that reads two rows: the other rows are skipped (zeros out of down), the two keep their bits
        Dev<int32_t> dlive(std::vector<int32_t>{2});
        Dev<float> dout2((size_t) kT * kK * kOut);
        Dev<uint8_t> dhq2(basalt::kernels::native_q8_1_bytes(kT * kK * kFF, 1));
        dspark_moe_gate_up(dg.p, du.p, kIn, kFF, dxq.p, did.p, kT, kK, 10.f, dlive.p, dhq2.p, qs);
        dspark_moe_down(dd.p, kFF, kOut, dhq2.p, did.p, kT, kK, dlive.p, dout2.p, qs);
        check(cudaDeviceSynchronize(), "live rows");
        const std::vector<float> b = dout2.down();
        const std::vector<uint8_t> hqb = dhq2.down();
        const size_t live_hq = basalt::kernels::native_q8_1_bytes(2 * kK * kFF, 1), live_o = (size_t) 2 * kK * kOut;
        bool same = std::memcmp(o_got.data(), b.data(), live_o * 4) == 0 && std::memcmp(hq_got.data(), hqb.data(), live_hq) == 0;
        for (size_t i = live_o; i < b.size(); ++i) same = same && b[i] == 0.f;
        std::printf("%-22s %s\n", "moe live rows", same ? "bitwise" : "FAIL");
        if (!same) ++failures;
    }
    {   // a token's q8_1 hidden state and down output must not depend on the block width or token position
        constexpr int kRow = 2;
        const size_t xq_row = basalt::kernels::native_q8_1_bytes(kIn, 1);
        const size_t hq_row = basalt::kernels::native_q8_1_bytes(kK * kFF, 1);
        const size_t o_row = (size_t) kK * kOut;
        Dev<uint8_t> dhq1(hq_row);
        Dev<float> dout1(o_row);
        dspark_moe_gate_up(dg.p, du.p, kIn, kFF, dxq.p + (size_t) kRow * xq_row, did.p + kRow * kK, 1, kK, 10.f, nullptr, dhq1.p, qs);
        dspark_moe_down(dd.p, kFF, kOut, dhq1.p, did.p + kRow * kK, 1, kK, nullptr, dout1.p, qs);
        check(cudaDeviceSynchronize(), "width independence");
        const auto hq1 = dhq1.down();
        const auto o1 = dout1.down();
        const bool same = std::memcmp(hq1.data(), hq_got.data() + (size_t) kRow * hq_row, hq_row) == 0 &&
                          std::memcmp(o1.data(), o_got.data() + (size_t) kRow * o_row, o_row * 4) == 0;
        std::printf("%-22s %s\n", "moe width indep", same ? "bitwise" : "FAIL");
        if (!same) ++failures;
    }

    // ---- combine
    std::vector<float> w(kT * kK), sh((size_t) kT * kOut);
    for (float& v : w) v = nd(rng);
    for (float& v : sh) v = nd(rng);
    Dev<float> dw(w), dsh(sh), dc((size_t) kT * kOut);
    dspark_moe_combine(dout.p, dw.p, dsh.p, kT, kK, kOut, dc.p, nullptr);
    check(cudaDeviceSynchronize(), "combine");
    std::vector<float> c_ref((size_t) kT * kOut);
    for (int t = 0; t < kT; ++t)
        for (int i = 0; i < kOut; ++i) {
            double s = sh[(size_t) t * kOut + i];
            for (int k = 0; k < kK; ++k) s += (double) w[t * kK + k] * o_ref[((size_t) t * kK + k) * kOut + i];
            c_ref[(size_t) t * kOut + i] = (float) s;
        }
    verdict("moe combine", dstest::compare(dc.down(), c_ref, 1e-2), 1e-4);

    // ---- latent rotation
    std::vector<float> raw((size_t) kT * 512), nw(512), freq(32);
    for (float& v : raw) v = nd(rng);
    for (float& v : nw) v = 0.5f + std::fabs(nd(rng));
    for (int i = 0; i < 32; ++i) freq[i] = std::pow(10000.f, -(float) i / 32.f);
    std::vector<int32_t> pos = {1000, 1001, 1002, 1003, 1004};
    Dev<float> draw(raw), dnw(nw), dfreq(freq), dkv((size_t) kT * 512);
    Dev<int32_t> dpos(pos);
    Dev<uint16_t> dring((size_t) 132 * 512);
    dspark_kv_rope(draw.p, dnw.p, dpos.p, kT, 1e-20f, dfreq.p, dkv.p, dring.p, 132, nullptr);
    check(cudaDeviceSynchronize(), "kv_rope");
    std::vector<float> kv_ref((size_t) kT * 512);
    for (int t = 0; t < kT; ++t) {
        double ss = 0;
        for (int c = 0; c < 512; ++c) ss += (double) raw[(size_t) t * 512 + c] * raw[(size_t) t * 512 + c];
        const double r = 1.0 / std::sqrt(ss / 512 + 1e-20);
        std::vector<double> y(512);
        for (int c = 0; c < 512; ++c) y[c] = raw[(size_t) t * 512 + c] * r * nw[c];
        for (int c = 0; c < 448; ++c) kv_ref[(size_t) t * 512 + c] = (float) y[c];
        for (int p = 0; p < 32; ++p) {
            const double a = pos[t] * (double) freq[p], co = std::cos(a), s = std::sin(a);
            kv_ref[(size_t) t * 512 + 448 + 2 * p] = (float) (y[448 + 2 * p] * co - y[449 + 2 * p] * s);
            kv_ref[(size_t) t * 512 + 449 + 2 * p] = (float) (y[448 + 2 * p] * s + y[449 + 2 * p] * co);
        }
    }
    verdict("kv rope", dstest::compare(dkv.down(), kv_ref, 1e-2), 1e-5);

    // ---- stream mean, per row and independent of how many rows share a launch
    {
        constexpr int kR = 3, kStride = 3 * kOut;
        std::vector<float> streams((size_t) kR * 4 * kOut);
        for (float& v : streams) v = nd(rng);
        Dev<float> ds(streams), dm((size_t) kR * kStride), dm1((size_t) kStride);
        dspark_hc_mean(ds.p, kR, kOut, dm.p, kStride, nullptr);
        dspark_hc_mean(ds.p + (size_t) 4 * kOut, 1, kOut, dm1.p, kStride, nullptr);
        check(cudaDeviceSynchronize(), "hc_mean");
        std::vector<float> m_ref((size_t) kR * kStride, 0.f);
        const std::vector<float> got = dm.down();
        for (int r = 0; r < kR; ++r)
            for (int i = 0; i < kOut; ++i) {
                double acc = 0;
                for (int c = 0; c < 4; ++c) acc += streams[((size_t) r * 4 + c) * kOut + i];
                m_ref[(size_t) r * kStride + i] = (float) (acc * 0.25);
            }
        std::vector<float> got_rows, ref_rows;
        for (int r = 0; r < kR; ++r) {
            got_rows.insert(got_rows.end(), got.begin() + (size_t) r * kStride, got.begin() + (size_t) r * kStride + kOut);
            ref_rows.insert(ref_rows.end(), m_ref.begin() + (size_t) r * kStride, m_ref.begin() + (size_t) r * kStride + kOut);
        }
        verdict("stream mean", dstest::compare(got_rows, ref_rows, 1e-2), 1e-6);
        const std::vector<float> one = dm1.down();
        const bool same = std::memcmp(one.data(), got.data() + (size_t) kStride, (size_t) kOut * sizeof(float)) == 0;
        std::printf("%-22s %s\n", "stream mean width", same ? "ok" : "FAIL");
        if (!same) ++failures;
    }

    // ---- Markov bias and confidence
    constexpr int kV = 129280;
    std::vector<uint16_t> w2((size_t) kV * 256), w1((size_t) 8 * 256);
    auto bf16 = [&](float f) { uint32_t b; std::memcpy(&b, &f, 4); return (uint16_t) (b >> 16); };
    auto unbf = [&](uint16_t h) { uint32_t b = (uint32_t) h << 16; float f; std::memcpy(&f, &b, 4); return f; };
    for (uint16_t& v : w2) v = bf16(0.1f * nd(rng));
    for (uint16_t& v : w1) v = bf16(nd(rng));
    std::vector<float> logits(kV);
    for (float& v : logits) v = nd(rng);
    std::vector<int32_t> tok = {5};
    Dev<uint16_t> dw2(w2), dw1(w1);
    Dev<float> dlog(logits), dcol(kV), dp(256);
    Dev<int32_t> dtok(tok);
    dspark_markov_gather(dw1.p, dtok.p, dp.p, nullptr);
    dspark_markov_bias(dw2.p, dp.p, dlog.p, kV, dcol.p, nullptr);
    check(cudaDeviceSynchronize(), "markov");
    std::vector<float> p_ref(256), col_ref(kV);
    for (int r = 0; r < 256; ++r) p_ref[r] = unbf(w1[5 * 256 + r]);
    verdict("markov gather", dstest::compare(dp.down(), p_ref, 1e-3), 1e-7);
    for (int v = 0; v < kV; ++v) {
        double s = logits[v];
        for (int r = 0; r < 256; ++r) s += (double) unbf(w2[(size_t) v * 256 + r]) * p_ref[r];
        col_ref[v] = (float) s;
    }
    verdict("markov bias", dstest::compare(dcol.down(), col_ref, 1e-2), 1e-5);
    std::vector<float> cw(5120 + 256), hh(5120);
    for (float& v : cw) v = 0.05f * nd(rng);
    for (float& v : hh) v = nd(rng);
    Dev<float> dcw(cw), dhh(hh), dcf(1);
    dspark_conf(dcw.p, dhh.p, dp.p, 5120, dcf.p, nullptr);
    check(cudaDeviceSynchronize(), "conf");
    double s = 0;
    for (int i = 0; i < 5120; ++i) s += (double) cw[i] * hh[i];
    for (int i = 0; i < 256; ++i) s += (double) cw[5120 + i] * p_ref[i];
    verdict("confidence", dstest::compare(dcf.down(), std::vector<float>{(float) (1.0 / (1.0 + std::exp(-s)))}, 1e-3), 1e-5);

    // ---- kept experts: the ranking's first per stage, topped up in index order, ascending
    {
        std::vector<std::pair<int32_t, int32_t>> ranked;
        for (int e = 127; e >= 0; --e) ranked.push_back({0, e});                  // stage 0: most routed is the highest index
        for (int e = 0; e < 20; ++e) ranked.push_back({1, (e * 37) % 128});      // stage 1: names fewer than it keeps
        ranked.push_back({7, 3});                                               // out of range: ignored
        const auto kept = dspark_kept_experts(ranked, 3, 128, 32);
        bool ok = kept.size() == 3;
        for (const auto& k : kept) ok = ok && k.size() == 32 && std::is_sorted(k.begin(), k.end());
        ok = ok && kept[0].front() == 96 && kept[0].back() == 127;               // 96..127
        for (int e = 0; e < 20 && ok; ++e) ok = std::binary_search(kept[1].begin(), kept[1].end(), (e * 37) % 128);
        ok = ok && kept[2].front() == 0 && kept[2].back() == 31;                 // no ranking: the first 32
        std::printf("%-22s %s\n", "kept experts", ok ? "ok" : "FAIL");
        if (!ok) ++failures;
    }

    // ---- a kept subset against the whole: the experts by remapped ids, the router with the rest's bias at -inf, bit for bit
    {
        const std::vector<int> keep = {1, 4, 5, 9, 12, 13, 14, 15};
        const size_t gu_one = (size_t) kFF * mxfp4_row_bytes(kIn), d_one = (size_t) kOut * mxfp4_row_bytes(kFF);
        std::vector<uint8_t> kg(keep.size() * gu_one + kMxfp4Pad), ku(keep.size() * gu_one + kMxfp4Pad), kd(keep.size() * d_one + kMxfp4Pad);
        for (size_t i = 0; i < keep.size(); ++i) {
            std::memcpy(&kg[i * gu_one], &gate[(size_t) keep[i] * gu_one], gu_one);
            std::memcpy(&ku[i * gu_one], &up[(size_t) keep[i] * gu_one], gu_one);
            std::memcpy(&kd[i * d_one], &down[(size_t) keep[i] * d_one], d_one);
        }
        std::vector<int32_t> cid(kT * kK), fid(kT * kK);
        for (int p = 0; p < kT * kK; ++p) {
            cid[p] = (int32_t) (rng() % keep.size());
            fid[p] = keep[(size_t) cid[p]];
        }
        Dev<uint8_t> dkg(kg), dku(ku), dkd(kd);
        Dev<int32_t> dcid(cid), dfid(fid);
        Dev<float> o1((size_t) kT * kK * kOut), o2((size_t) kT * kK * kOut);
        Dev<uint8_t> hq1(dhq.n), hq2(dhq.n);
        dspark_moe_gate_up(dg.p, du.p, kIn, kFF, dxq.p, dfid.p, kT, kK, 10.f, nullptr, hq1.p, qs);
        dspark_moe_down(dd.p, kFF, kOut, hq1.p, dfid.p, kT, kK, nullptr, o1.p, qs);
        dspark_moe_gate_up(dkg.p, dku.p, kIn, kFF, dxq.p, dcid.p, kT, kK, 10.f, nullptr, hq2.p, qs);
        dspark_moe_down(dkd.p, kFF, kOut, hq2.p, dcid.p, kT, kK, nullptr, o2.p, qs);
        check(cudaDeviceSynchronize(), "kept experts");
        const bool same_e = o1.down() == o2.down() && hq1.down() == hq2.down();

        constexpr int kAll = 128, kKeep = 32;
        std::vector<float> rw((size_t) kAll * kIn), rb(kAll);
        for (float& v : rw) v = 0.02f * nd(rng);
        for (float& v : rb) v = 0.1f * nd(rng);
        std::vector<int> rk;
        for (int e = 0; e < kAll; ++e)
            if (rng() % 4 == 0 && (int) rk.size() < kKeep) rk.push_back(e);
        for (int e = 0; (int) rk.size() < kKeep; ++e)
            if (!std::binary_search(rk.begin(), rk.end(), e)) { rk.push_back(e); std::sort(rk.begin(), rk.end()); }
        std::vector<float> masked = rb, krw((size_t) kKeep * kIn), krb(kKeep);
        for (int e = 0; e < kAll; ++e)
            if (!std::binary_search(rk.begin(), rk.end(), e)) masked[(size_t) e] = -INFINITY;
        for (int i = 0; i < kKeep; ++i) {
            std::memcpy(&krw[(size_t) i * kIn], &rw[(size_t) rk[(size_t) i] * kIn], (size_t) kIn * 4);
            krb[(size_t) i] = rb[(size_t) rk[(size_t) i]];
        }
        Dev<float> drw(rw), dmb(masked), dkrw(krw), dkrb(krb), l1((size_t) kT * kAll), l2((size_t) kT * kKeep), w1(kT * kK), w2(kT * kK);
        Dev<int32_t> i1(kT * kK), i2(kT * kK);
        RouterArgs ra;
        ra.n_embd = kIn;
        ra.k = kK;
        ra.n_expert = kAll;
        router(dx.p, drw.p, dmb.p, kT, ra, l1.p, i1.p, w1.p, nullptr);
        ra.n_expert = kKeep;
        router(dx.p, dkrw.p, dkrb.p, kT, ra, l2.p, i2.p, w2.p, nullptr);
        check(cudaDeviceSynchronize(), "kept router");
        const auto gi1 = i1.down(), gi2 = i2.down();
        bool same_r = w1.down() == w2.down();
        for (int p = 0; p < kT * kK; ++p) same_r = same_r && gi2[p] >= 0 && gi2[p] < kKeep && gi1[p] == rk[(size_t) gi2[p]];
        std::printf("%-22s experts %s, router %s\n", "kept against whole", same_e ? "bit for bit" : "DIFFER", same_r ? "bit for bit" : "DIFFER");
        if (!same_e || !same_r) ++failures;
    }

    // ---- microbench: one layer's expert work for a 5-row block (bytes are what the kernels touch)
    float ms = 0;
    cudaEventRecord(e0, qs);
    constexpr int kReps = 20;
    for (int i = 0; i < kReps; ++i) {
        dspark_moe_gate_up(dg.p, du.p, kIn, kFF, dxq.p, did.p, kT, kK, 10.f, nullptr, dhq.p, qs);
        dspark_moe_down(dd.p, kFF, kOut, dhq.p, did.p, kT, kK, nullptr, dout.p, qs);
    }
    cudaEventRecord(e1, qs);
    cudaEventSynchronize(e1);
    cudaEventElapsedTime(&ms, e0, e1);
    const double bytes = (double) kT * kK * (2.0 * kFF * mxfp4_row_bytes(kIn) + (double) kOut * mxfp4_row_bytes(kFF));
    std::printf("bench: 5 rows x top-3 expert layer %.1f us (%.0f GB/s of pair-reads)\n", 1000.0 * ms / kReps,
                bytes / (ms / kReps * 1e-3) / 1e9);

    // ---- staged latents: a verify window's rows projected together (8 slots, as DsparkDrafter::stage) and the accepted
    // ones committed into a ring hold the bits a projection of only those rows would write (as DsparkDrafter::inject)
    {
        constexpr int kFf = 3 * 5120, kLat = 512, kRing = 128, kStage = 8, kRows = 6;
        auto q80 = [&](size_t rows, int n_in) {   // Q8_0: an fp16 scale then 32 int8 per 32 values
            std::vector<uint8_t> w(rows * (size_t) (n_in / 32) * 34);
            for (size_t b = 0; b < w.size() / 34; ++b) {
                const uint16_t sc = (uint16_t) (0x2000 + rng() % 0x0400);   // about 2^-7 .. 2^-6
                std::memcpy(&w[b * 34], &sc, 2);
                for (int j = 0; j < 32; ++j) w[b * 34 + 2 + j] = (uint8_t) (rng() & 0xff);
            }
            return w;
        };
        const auto fc = q80(5120, kFf), wkv = q80(kLat, 5120);
        std::vector<float> feats((size_t) kRows * kFf), enc((size_t) 5120), kvn(kLat), freq(32);
        for (float& v : feats) v = nd(rng);
        for (float& v : enc) v = 1.0f + 0.1f * nd(rng);
        for (float& v : kvn) v = 1.0f + 0.1f * nd(rng);
        for (int i = 0; i < 32; ++i) freq[i] = std::pow(10000.0f, -2.0f * (float) i / 64.0f);
        Dev<uint8_t> dfc(fc), dwkv(wkv);
        Dev<float> dfeat(feats), denc(enc), dkvn(kvn), dfreq(freq), mx((size_t) kRows * 5120), mxn((size_t) kRows * 5120),
            kvraw((size_t) kRows * kLat);
        Dev<uint8_t> xq(basalt::kernels::native_q8_1_bytes(kFf, kRows));
        Dev<uint16_t> staged((size_t) 3 * kStage * kLat), ring0((size_t) kRing * kLat), ring1((size_t) kRing * kLat),
            ring2((size_t) kRing * kLat), ref((size_t) kRing * kLat);
        const int64_t pos0 = 1000;   // slots past the ring's end wrap
        std::vector<int32_t> pos(kRows);
        for (int j = 0; j < kRows; ++j) pos[j] = (int32_t) (pos0 + j);
        Dev<int32_t> dpos(pos);
        const auto project = [&](const float* f, int n, uint16_t* rows, int slots) {
            basalt::kernels::native_quantize_q8_1(f, xq.p, kFf, n, qs);
            basalt::kernels::native_mmvq(8, dfc.p, xq.p, mx.p, kFf, 5120, n, qs);
            rms_norm_rows(mx.p, denc.p, n, 5120, 1e-20f, mxn.p, nullptr);
            basalt::kernels::native_quantize_q8_1(mxn.p, xq.p, 5120, n, qs);
            basalt::kernels::native_mmvq(8, dwkv.p, xq.p, kvraw.p, 5120, kLat, n, qs);
            dspark_kv_rope(kvraw.p, dkvn.p, dpos.p, n, 1e-20f, dfreq.p, nullptr, rows, slots, qs);
        };
        project(dfeat.p, kRows, staged.p, kStage);   // stage 0's rows; the other two stages hold copies of them
        check(basalt::core::device_copy(staged.p + (size_t) kStage * kLat, staged.p, (size_t) kStage * kLat * 2, cudaMemcpyDeviceToDevice), "copy");
        check(basalt::core::device_copy(staged.p + (size_t) 2 * kStage * kLat, staged.p, (size_t) kStage * kLat * 2, cudaMemcpyDeviceToDevice), "copy");
        bool same = true;
        for (int q = 1; q <= kRows; ++q) {
            check(cudaMemset(ref.p, 0, ref.n * 2), "memset");
            check(cudaMemset(ring0.p, 0, ring0.n * 2), "memset");
            check(cudaMemset(ring1.p, 0, ring1.n * 2), "memset");
            check(cudaMemset(ring2.p, 0, ring2.n * 2), "memset");
            project(dfeat.p, q, ref.p, kRing);   // only the accepted rows
            dspark_commit_rows(staged.p, kStage, ring0.p, ring1.p, ring2.p, kRing, pos0, q, qs);
            check(cudaDeviceSynchronize(), "staged latents");
            const auto r = ref.down();
            same = same && r == ring0.down() && r == ring1.down() && r == ring2.down();
        }
        std::printf("%-22s %s\n", "staged latents", same ? "bitwise" : "FAIL");
        if (!same) ++failures;
    }

    // ---- stochastic draft sampling: exact CPU FP64 parity, tie-breaking, CUDA graph capture, and Leviathan/Chen losslessness
    {
        auto host_philox = [](uint64_t seed, uint64_t counter, uint32_t purpose) -> float {
            uint32_t c0 = (uint32_t) counter, c1 = (uint32_t) (counter >> 32);
            uint32_t c2 = (uint32_t) seed, c3 = (uint32_t) (seed >> 32);
            for (int r = 0; r < 10; ++r) {
                const uint64_t p0 = (uint64_t) 0x9E3779B9u * c0;
                const uint64_t p1 = (uint64_t) 0xBB67AE85u * c2;
                const uint32_t n0 = (uint32_t) (p1 >> 32) ^ c1 ^ (uint32_t) r;
                const uint32_t n1 = (uint32_t) p1;
                const uint32_t n2 = (uint32_t) (p0 >> 32) ^ c3 ^ purpose;
                const uint32_t n3 = (uint32_t) p0;
                c0 = n0; c1 = n1; c2 = n2; c3 = n3;
            }
            return (float) (c0 >> 8) * (1.0f / 16777216.0f);
        };
        struct RefDraw {
            int32_t pick = 0;
            std::vector<int32_t> q_ids;
            std::vector<float> q_p;
        };
        auto cpu_sample_ref = [&](const std::vector<float>& row, const DsparkDrawMeta& m, int step_i) -> RefDraw {
            const int V = (int) row.size();
            int k = (m.top_k > 0 && m.top_k < kDsparkQMax) ? (int) m.top_k : kDsparkQMax;
            if (k > V) k = V;
            if (k < 1) k = 1;
            std::vector<std::pair<float, int32_t>> items;
            items.reserve((size_t) V);
            for (int v = 0; v < V; ++v) {
                if (row[(size_t) v] > -std::numeric_limits<float>::infinity())
                    items.push_back({row[(size_t) v], v});
            }
            auto cmp = [](const std::pair<float, int32_t>& a, const std::pair<float, int32_t>& b) {
                return a.first > b.first || (a.first == b.first && a.second < b.second);
            };
            const int n_valid = std::min(k, (int) items.size());
            if (n_valid > 0) std::partial_sort(items.begin(), items.begin() + n_valid, items.end(), cmp);
            RefDraw out;
            out.q_ids.assign(kDsparkQMax, -1);
            out.q_p.assign(kDsparkQMax, 0.0f);
            if (n_valid == 0) {
                out.pick = 0;
                out.q_ids[0] = 0;
                out.q_p[0] = 1.0f;
                return out;
            }
            if (!(m.temperature > 0.0f)) {
                out.pick = items[0].second;
                out.q_ids[0] = items[0].second;
                out.q_p[0] = 1.0f;
                return out;
            }
            int n_keep = n_valid;
            const float mx = items[0].first;
            if (m.top_p < 1.0f && n_keep > 1) {
                std::vector<double> ex((size_t) n_keep);
                double sum = 0.0;
                for (int i = 0; i < n_keep; ++i) {
                    ex[(size_t) i] = std::exp((double) items[(size_t) i].first - (double) mx);
                    sum += ex[(size_t) i];
                }
                int cut = n_keep;
                double cum = 0.0;
                for (int i = 0; i < n_keep; ++i) {
                    cum += ex[(size_t) i] / sum;
                    if (cum >= (double) m.top_p) { cut = i + 1; break; }
                }
                const int mk = m.min_keep > 1 ? (int) m.min_keep : 1;
                if (cut < mk) cut = std::min(mk, n_keep);
                if (cut < n_keep) n_keep = cut;
            }
            if (m.min_p > 0.0f && n_keep > 1) {
                const float thresh = mx + std::log(m.min_p);
                for (int i = 1; i < n_keep; ++i) {
                    if (items[(size_t) i].first < thresh) { n_keep = i; break; }
                }
            }
            const float inv_t = 1.0f / m.temperature;
            std::vector<float> sc((size_t) n_keep);
            for (int i = 0; i < n_keep; ++i)
                sc[(size_t) i] = inv_t != 1.0f ? items[(size_t) i].first * inv_t : items[(size_t) i].first;
            const float smx = sc[0];
            std::vector<double> ex((size_t) n_keep);
            double sum = 0.0;
            for (int i = 0; i < n_keep; ++i) {
                ex[(size_t) i] = std::exp((double) sc[(size_t) i] - (double) smx);
                sum += ex[(size_t) i];
            }
            for (int i = 0; i < n_keep; ++i) {
                ex[(size_t) i] = sum > 0.0 ? ex[(size_t) i] / sum : (i == 0 ? 1.0 : 0.0);
                out.q_ids[(size_t) i] = items[(size_t) i].second;
                out.q_p[(size_t) i] = (float) ex[(size_t) i];
            }
            const float u = host_philox(m.seed, (uint64_t) (m.pos + 1 + step_i), 1u);
            double cum = 0.0;
            int pi = n_keep - 1;
            for (int i = 0; i < n_keep; ++i) {
                cum += ex[(size_t) i];
                if ((double) u < cum) { pi = i; break; }
            }
            out.pick = items[(size_t) pi].second;
            return out;
        };

        std::vector<float> s_logits(kV);
        for (float& v : s_logits) v = 2.5f * nd(rng);
        Dev<float> ds_log(s_logits);
        Dev<uint8_t> ds_ws(dspark_sample_workspace_bytes());
        Dev<DsparkDrawMeta> ds_meta(1);
        Dev<int32_t> ds_pick(1), ds_qids(kDsparkQMax);
        Dev<float> ds_qp(kDsparkQMax);

        auto check_case = [&](const char* label, const std::vector<float>& host_row, const Dev<float>& dev_row,
                              const DsparkDrawMeta& m, int step_i, cudaGraphExec_t graph = nullptr) -> bool {
            check(basalt::core::device_copy(ds_meta.p, &m, sizeof(m), cudaMemcpyHostToDevice), "meta h2d");
            if (graph) {
                check(cudaGraphLaunch(graph, qs), "sample graph launch");
            } else {
                dspark_sample_row(dev_row.p, (int) host_row.size(), ds_meta.p, step_i, ds_pick.p, ds_qids.p, ds_qp.p,
                                  ds_ws.p, qs);
            }
            check(cudaStreamSynchronize(qs), "sample sync");
            const RefDraw ref = cpu_sample_ref(host_row, m, step_i);
            const int32_t got_pick = ds_pick.down()[0];
            const std::vector<int32_t> got_ids = ds_qids.down();
            const std::vector<float> got_p = ds_qp.down();
            bool ok = got_pick == ref.pick && got_ids == ref.q_ids;
            double psum = 0.0;
            float max_dp = 0.0f;
            for (int i = 0; i < kDsparkQMax; ++i) {
                psum += got_p[(size_t) i];
                max_dp = std::max(max_dp, std::fabs(got_p[(size_t) i] - ref.q_p[(size_t) i]));
            }
            ok = ok && max_dp < 1e-6f && std::fabs(psum - 1.0) < 1e-5;
            if (!ok) {
                std::printf("  %s mismatch: pick %d (want %d) max_dp %.2e psum %.6f\n", label, got_pick, ref.pick,
                            max_dp, psum);
            }
            return ok;
        };

        bool parity_ok = true;
        parity_ok &= check_case("k64_t07", s_logits, ds_log, {100, 42ull, 64, 1, 0.7f, 0.95f, 0.05f}, 0);
        parity_ok &= check_case("k16_t10", s_logits, ds_log, {555, 999ull, 16, 1, 1.0f, 1.0f, 0.0f}, 2);
        parity_ok &= check_case("k32_t13", s_logits, ds_log, {0, 12345ull, 32, 3, 1.3f, 0.80f, 0.02f}, 4);
        parity_ok &= check_case("temp0", s_logits, ds_log, {7, 1ull, 64, 1, 0.0f, 0.95f, 0.05f}, 0);
        parity_ok &= check_case("topp0", s_logits, ds_log, {8, 2ull, 32, 2, 0.7f, 0.0f, 0.0f}, 1);
        parity_ok &= check_case("minp_hi", s_logits, ds_log, {9, 3ull, 32, 1, 0.7f, 1.0f, 1.5f}, 2);

        // Exact tie-breaking across multiple 4,096-logit blocks + all -inf edge case
        std::vector<float> tie_logits(kV, -10.0f);
        const int tie_idx[] = {17, 4096 + 3, 4096 + 4095, 8192 + 5, 65536 + 1, 129279};
        for (int idx : tie_idx) tie_logits[(size_t) idx] = 12.5f;
        Dev<float> d_tie(tie_logits);
        parity_ok &= check_case("ties", tie_logits, d_tie, {12, 77ull, 16, 1, 0.8f, 1.0f, 0.0f}, 1);

        std::vector<float> ninf_logits(kV, -std::numeric_limits<float>::infinity());
        Dev<float> d_ninf(ninf_logits);
        parity_ok &= check_case("all_ninf", ninf_logits, d_ninf, {12, 77ull, 16, 1, 0.8f, 0.95f, 0.05f}, 0);

        // CUDA graph capture once, replay with changing pos/seed/top_k/temperature/top_p/min_p
        cudaGraph_t sg = nullptr;
        cudaGraphExec_t sge = nullptr;
        check(cudaStreamBeginCapture(qs, cudaStreamCaptureModeRelaxed), "sample capture begin");
        dspark_sample_row(ds_log.p, kV, ds_meta.p, 3, ds_pick.p, ds_qids.p, ds_qp.p, ds_ws.p, qs);
        check(cudaStreamEndCapture(qs, &sg), "sample capture end");
        check(cudaGraphInstantiateWithFlags(&sge, sg, 0), "sample graph instantiate");
        cudaGraphDestroy(sg);
        parity_ok &= check_case("graph_r1", s_logits, ds_log, {1000, 11ull, 64, 1, 0.7f, 0.95f, 0.05f}, 3, sge);
        parity_ok &= check_case("graph_r2", s_logits, ds_log, {2000, 22ull, 20, 1, 1.1f, 0.90f, 0.01f}, 3, sge);
        parity_ok &= check_case("graph_r3", s_logits, ds_log, {3000, 33ull, 8, 2, 0.5f, 0.85f, 0.0f}, 3, sge);
        cudaGraphExecDestroy(sge);
        std::printf("%-22s %s\n", "sample_row parity", parity_ok ? "ok" : "FAIL");
        if (!parity_ok) ++failures;

        // Microbench dspark_sample_row at DeepSeek-V4.1 vocab (129,280)
        {
            const DsparkDrawMeta bm{100, 42ull, 64, 1, 0.7f, 0.95f, 0.05f};
            check(basalt::core::device_copy(ds_meta.p, &bm, sizeof(bm), cudaMemcpyHostToDevice), "bm meta");
            for (int i = 0; i < 5; ++i)
                dspark_sample_row(ds_log.p, kV, ds_meta.p, 0, ds_pick.p, ds_qids.p, ds_qp.p, ds_ws.p, qs);
            cudaEventRecord(e0, qs);
            constexpr int kSReps = 50;
            for (int i = 0; i < kSReps; ++i)
                dspark_sample_row(ds_log.p, kV, ds_meta.p, 0, ds_pick.p, ds_qids.p, ds_qp.p, ds_ws.p, qs);
            cudaEventRecord(e1, qs);
            cudaEventSynchronize(e1);
            float sms = 0.0f;
            cudaEventElapsedTime(&sms, e0, e1);
            std::printf("bench: dspark_sample_row (V=%d, k=64) %.1f us\n", kV, 1000.0 * sms / kSReps);
        }

        // End-to-end Leviathan/Chen losslessness: dspark_sample_row -> basalt::kernels::sample_tokens(..., n_drawn=1)
        {
            constexpr int kSV = 4096;
            constexpr int kDraws = 16000;
            std::vector<float> p_row(kSV, -20.0f), q_row(kSV, -20.0f);
            // 10 competing tokens with intentionally mismatched target p vs proposal q
            const int ids[10] = {10, 200, 511, 1024, 1500, 2048, 2500, 3001, 3500, 4090};
            const float lp[10] = {4.2f, 3.9f, 3.6f, 3.3f, 3.0f, 2.7f, 2.4f, 2.1f, 1.8f, 1.5f};
            const float lq[10] = {3.5f, 4.4f, 3.1f, 3.7f, 2.2f, 3.2f, 2.8f, 1.9f, 2.6f, 1.2f};
            for (int i = 0; i < 10; ++i) {
                p_row[(size_t) ids[i]] = lp[i];
                q_row[(size_t) ids[i]] = lq[i];
            }
            DsparkDrawMeta m_q{0, 1234567ull, 16, 1, 0.8f, 0.95f, 0.05f};
            const RefDraw p_ref = cpu_sample_ref(p_row, m_q, 0);
            const RefDraw q_ref = cpu_sample_ref(q_row, m_q, 0);
            std::map<int32_t, double> p_map, q_map;
            for (int i = 0; i < kDsparkQMax; ++i) {
                if (p_ref.q_ids[(size_t) i] >= 0) p_map[p_ref.q_ids[(size_t) i]] = p_ref.q_p[(size_t) i];
                if (q_ref.q_ids[(size_t) i] >= 0) q_map[q_ref.q_ids[(size_t) i]] = q_ref.q_p[(size_t) i];
            }
            double alpha_theory = 0.0;
            for (const auto& [tok, pv] : p_map) {
                auto it = q_map.find(tok);
                if (it != q_map.end()) alpha_theory += std::min(pv, it->second);
            }

            Dev<float> dp_log(p_row), dq_log(q_row);
            Dev<int32_t> d_draft(1), d_out(1), d_qids(kDsparkQMax);
            Dev<float> d_qp(kDsparkQMax);
            Dev<DsparkDrawMeta> d_m(1);
            int32_t* h_pair = nullptr;
            check(cudaHostAlloc((void**) &h_pair, 2 * sizeof(int32_t), cudaHostAllocPortable), "pair host");
            std::map<int32_t, int> counts;
            int accepted = 0;
            for (int n = 0; n < kDraws; ++n) {
                m_q.pos = n;
                check(cudaMemcpyAsync(d_m.p, &m_q, sizeof(m_q), cudaMemcpyHostToDevice, qs), "m_q h2d");
                dspark_sample_row(dq_log.p, kSV, d_m.p, 0, d_draft.p, d_qids.p, d_qp.p, ds_ws.p, qs);
                basalt::kernels::SamplerParams sp{};
                sp.top_k = m_q.top_k;
                sp.top_p = m_q.top_p;
                sp.min_p = m_q.min_p;
                sp.temperature = m_q.temperature;
                sp.min_keep = m_q.min_keep;
                sp.seed = m_q.seed;
                sp.counter = (uint64_t) n;
                sp.draw_drafts = true;
                sp.drafts = d_draft.p;
                sp.q_ids = d_qids.p;
                sp.q_p = d_qp.p;
                sp.q_n = kDsparkQMax;
                sp.n_drawn = 1;
                basalt::kernels::sample_tokens(dp_log.p, 1, kSV, nullptr, 0, sp, d_out.p, qs);
                check(cudaMemcpyAsync(h_pair + 0, d_draft.p, sizeof(int32_t), cudaMemcpyDeviceToHost, qs), "draft d2h");
                check(cudaMemcpyAsync(h_pair + 1, d_out.p, sizeof(int32_t), cudaMemcpyDeviceToHost, qs), "out d2h");
                check(cudaStreamSynchronize(qs), "draw sync");
                if (h_pair[0] == h_pair[1]) ++accepted;
                ++counts[h_pair[1]];
            }
            cudaFreeHost(h_pair);
            const double alpha_emp = (double) accepted / (double) kDraws;
            const double alpha_se = std::sqrt(alpha_theory * (1.0 - alpha_theory) / (double) kDraws);
            bool dist_ok = std::fabs(alpha_emp - alpha_theory) < 4.5 * alpha_se;
            double max_z = 0.0;
            for (const auto& [tok, cnt] : counts) {
                if (p_map.find(tok) == p_map.end()) dist_ok = false;   // zero mass outside target support
            }
            for (const auto& [tok, pv] : p_map) {
                const double emp = (double) counts[tok] / (double) kDraws;
                const double se = std::sqrt(std::max(pv * (1.0 - pv), 1e-6) / (double) kDraws);
                const double z = std::fabs(emp - pv) / se;
                max_z = std::max(max_z, z);
                if (z > 4.5) dist_ok = false;
            }
            std::printf("%-22s alpha %.4f (theory %.4f) max_z %.2f  %s\n", "drawn_drafts lossless", alpha_emp,
                        alpha_theory, max_z, dist_ok ? "ok" : "FAIL");
            if (!dist_ok) ++failures;
        }

        // Multi-row exact-geometry test (V=129280, T=6, n_drawn=5, top_k=64): verifies strided q_ids/q_p layout
        // between dspark_sample_row and sampler.cu's narrow split kernel (identical logits => 5/5 accepted).
        {
            constexpr int kRows = kDsparkBlock + 1;
            std::vector<float> win_logits((size_t) kRows * kV);
            for (float& v : win_logits) v = 2.0f * nd(rng);
            Dev<float> d_wlog(win_logits);
            Dev<int32_t> d_drafts(kDsparkBlock), d_wout(kRows), d_wqids((size_t) kDsparkBlock * kDsparkQMax);
            Dev<float> d_wqp((size_t) kDsparkBlock * kDsparkQMax);
            const DsparkDrawMeta wm{500, 314159ull, 64, 1, 0.7f, 0.95f, 0.05f};
            check(basalt::core::device_copy(ds_meta.p, &wm, sizeof(wm), cudaMemcpyHostToDevice), "wm h2d");
            for (int i = 0; i < kDsparkBlock; ++i) {
                dspark_sample_row(d_wlog.p + (size_t) i * kV, kV, ds_meta.p, i, d_drafts.p + i,
                                  d_wqids.p + (size_t) i * kDsparkQMax, d_wqp.p + (size_t) i * kDsparkQMax, ds_ws.p, qs);
            }
            basalt::kernels::SamplerParams sp{};
            sp.top_k = wm.top_k;
            sp.top_p = wm.top_p;
            sp.min_p = wm.min_p;
            sp.temperature = wm.temperature;
            sp.min_keep = wm.min_keep;
            sp.seed = wm.seed;
            sp.counter = 500;
            sp.draw_drafts = true;
            sp.drafts = d_drafts.p;
            sp.q_ids = d_wqids.p;
            sp.q_p = d_wqp.p;
            sp.q_n = kDsparkQMax;
            sp.n_drawn = kDsparkBlock;
            basalt::kernels::sample_tokens(d_wlog.p, kRows, kV, nullptr, 0, sp, d_wout.p, qs);
            check(cudaStreamSynchronize(qs), "window sync");
            const auto dr = d_drafts.down();
            const auto out = d_wout.down();
            bool win_ok = out[(size_t) kDsparkBlock] >= 0 && out[(size_t) kDsparkBlock] < kV;
            for (int i = 0; i < kDsparkBlock; ++i) win_ok = win_ok && out[(size_t) i] == dr[(size_t) i];
            std::printf("%-22s %s\n", "drawn window V=129280", win_ok ? "5/5 ok" : "FAIL");
            if (!win_ok) ++failures;
        }
    }

    // ---- batched DSpark kernels: bitwise parity against solo kernels, graph capture, and Markov bias microbench
    {
        constexpr int kS = kDsparkMaxBatchSlots;
        constexpr int kMetaStride = 4 * kT + kT * kT + 2;

        // 1. dspark_block_inputs_batch vs kS x dspark_block_inputs
        {
            std::vector<int32_t> hmeta((size_t) kS * kMetaStride);
            std::vector<float> hemb((size_t) kS * kIn), hmask((size_t) 4 * (kT - 1) * kIn);
            for (float& v : hemb) v = nd(rng);
            for (float& v : hmask) v = nd(rng);
            for (int s = 0; s < kS; ++s) {
                int32_t* m = hmeta.data() + (size_t) s * kMetaStride;
                const int pos0 = 100 + s * 37;
                for (int t = 0; t < kT; ++t) {
                    m[t] = pos0 + t;
                    m[kT + t] = pos0 - (s * 7);
                    m[2 * kT + t] = s * 7;
                    m[3 * kT + t] = kT;
                    for (int j = 0; j < kT; ++j) m[4 * kT + t * kT + j] = j;
                }
                m[4 * kT + kT * kT] = 1 + (s % kT);
                m[4 * kT + kT * kT + 1] = (s + 1) * 13;
            }
            Dev<int32_t> dmeta_in(hmeta), dmeta_b((size_t) kS * kMetaStride), dpos_b((size_t) kS * kT),
                dsel_b((size_t) kS * kT * kT), dlive_b(kS), dtok_b((size_t) kS * (kT + 1));
            Dev<float> demb(hemb), dmask(hmask), dx_b((size_t) kS * kT * 4 * kIn), dcur_b((size_t) kS * kT * kIn);
            dspark_block_inputs_batch(dmeta_in.p, kMetaStride, kS, demb.p, dmask.p, kIn, kT, dmeta_b.p, dpos_b.p,
                                      dsel_b.p, dlive_b.p, dtok_b.p, dx_b.p, dcur_b.p, qs);
            Dev<int32_t> dmeta_ref((size_t) kS * kMetaStride);
            Dev<float> dx_ref((size_t) kS * kT * 4 * kIn), dcur_ref((size_t) kS * kT * kIn);
            for (int s = 0; s < kS; ++s) {
                dspark_block_inputs(dmeta_in.p + (size_t) s * kMetaStride, kMetaStride, demb.p + (size_t) s * kIn,
                                    dmask.p, kIn, kT, dmeta_ref.p + (size_t) s * kMetaStride,
                                    dx_ref.p + (size_t) s * kT * 4 * kIn, dcur_ref.p + (size_t) s * kT * kIn, qs);
            }
            check(cudaStreamSynchronize(qs), "batch block inputs");
            const auto got_meta = dmeta_b.down(), ref_meta = dmeta_ref.down();
            const auto got_pos = dpos_b.down(), got_sel = dsel_b.down(), got_live = dlive_b.down(),
                       got_tok = dtok_b.down();
            const auto got_x = dx_b.down(), ref_x = dx_ref.down(), got_cur = dcur_b.down(), ref_cur = dcur_ref.down();
            bool ok = got_meta == ref_meta && got_x == ref_x && got_cur == ref_cur;
            for (int s = 0; s < kS && ok; ++s) {
                const int32_t* m = hmeta.data() + (size_t) s * kMetaStride;
                for (int t = 0; t < kT; ++t) ok = ok && got_pos[(size_t) s * kT + t] == m[t];
                for (int j = 0; j < kT * kT; ++j) ok = ok && got_sel[(size_t) s * kT * kT + j] == m[4 * kT + j];
                ok = ok && got_live[(size_t) s] == m[4 * kT + kT * kT];
                ok = ok && got_tok[(size_t) s * (kT + 1)] == m[4 * kT + kT * kT + 1];
            }
            std::printf("%-22s %s\n", "batch block inputs", ok ? "bitwise" : "FAIL");
            if (!ok) ++failures;

            // 2. dspark_compact_rows (S=8, 5 -> 3 rows/slot)
            constexpr int kDstRows = 3;
            Dev<float> dcomp((size_t) kS * kDstRows * kIn);
            dspark_compact_rows(dcur_b.p, kS, kT, kDstRows, kIn, dcomp.p, qs);
            check(cudaStreamSynchronize(qs), "compact rows");
            const auto comp = dcomp.down();
            bool cok = true;
            for (int s = 0; s < kS && cok; ++s)
                for (int t = 0; t < kDstRows && cok; ++t)
                    cok = std::memcmp(comp.data() + ((size_t) s * kDstRows + t) * kIn,
                                      got_cur.data() + ((size_t) s * kT + t) * kIn, (size_t) kIn * sizeof(float)) == 0;
            std::printf("%-22s %s\n", "batch compact rows", cok ? "bitwise" : "FAIL");
            if (!cok) ++failures;
        }

        // 3. dspark_moe_gate_up & dspark_moe_down with per-slot live_stride
        {
            constexpr int kMS = 4;
            const std::vector<int32_t> live_per_slot = {1, 3, 5, 2};
            std::vector<float> bx((size_t) kMS * kT * kIn);
            for (float& v : bx) v = nd(rng);
            std::vector<int32_t> bids((size_t) kMS * kT * kK);
            for (int32_t& id : bids) id = (int32_t) (rng() % kE);
            Dev<float> dbx(bx), bdout((size_t) kMS * kT * kK * kOut), sdout((size_t) kMS * kT * kK * kOut);
            Dev<int32_t> dbid(bids), dlive_s(live_per_slot);
            Dev<uint8_t> dbxq(basalt::kernels::native_q8_1_bytes(kIn, kMS * kT)),
                bdhq(basalt::kernels::native_q8_1_bytes(kMS * kT * kK * kFF, 1)),
                sdhq(basalt::kernels::native_q8_1_bytes(kMS * kT * kK * kFF, 1));
            basalt::kernels::native_quantize_q8_1(dbx.p, dbxq.p, kIn, kMS * kT, qs);
            dspark_moe_gate_up(dg.p, du.p, kIn, kFF, dbxq.p, dbid.p, kMS * kT, kK, 10.f, dlive_s.p, bdhq.p, qs, kT);
            dspark_moe_down(dd.p, kFF, kOut, bdhq.p, dbid.p, kMS * kT, kK, dlive_s.p, bdout.p, qs, kT);
            const size_t xq_slot = basalt::kernels::native_q8_1_bytes(kIn, kT);
            const size_t hq_slot = basalt::kernels::native_q8_1_bytes(kT * kK * kFF, 1);
            for (int s = 0; s < kMS; ++s) {
                dspark_moe_gate_up(dg.p, du.p, kIn, kFF, dbxq.p + (size_t) s * xq_slot, dbid.p + (size_t) s * kT * kK,
                                   kT, kK, 10.f, dlive_s.p + s, sdhq.p + (size_t) s * hq_slot, qs);
                dspark_moe_down(dd.p, kFF, kOut, sdhq.p + (size_t) s * hq_slot, dbid.p + (size_t) s * kT * kK, kT, kK,
                                dlive_s.p + s, sdout.p + (size_t) s * kT * kK * kOut, qs);
            }
            check(cudaStreamSynchronize(qs), "batch moe live");
            const auto bo = bdout.down(), so = sdout.down();
            const bool mok = bo == so;
            std::printf("%-22s %s\n", "batch moe live_stride", mok ? "bitwise" : "FAIL");
            if (!mok) ++failures;
        }

        // 4. Batched Markov gather + bias + conf + argmax vs solo, plus CUDA graph capture & microbench
        {
            constexpr int kSteps = 3;
            std::vector<float> blogits((size_t) kS * kSteps * kV);
            for (float& v : blogits) v = nd(rng);
            // Plant exact ties across blocks on slot 3, step 1
            for (int idx : {17, 256 + 17, 4096 + 5, 65536 + 9, kV - 1})
                blogits[((size_t) 3 * kSteps + 1) * kV + idx] = 100.0f;
            std::vector<float> bhcout((size_t) kS * kT * kIn);
            for (float& v : bhcout) v = nd(rng);
            std::vector<int32_t> btok((size_t) kS * (kT + 1), 0);
            for (int s = 0; s < kS; ++s) btok[(size_t) s * (kT + 1)] = s % 8;

            Dev<float> dblog(blogits), dbhc(bhcout), dbw1p((size_t) kSteps * kS * 256), dbcol((size_t) kS * kV),
                dbconf((size_t) kS * kT);
            Dev<int32_t> dbtok(btok);
            Dev<uint8_t> dam_ws_b(dspark_argmax_batch_workspace_bytes(kS));
            check(cudaMemset(dam_ws_b.p, 0, dam_ws_b.n), "am_ws_b zero");

            // Capture batched Markov head steps into a ThreadLocal CUDA graph and run it (dw2 has kV rows of bf16[256])
            cudaGraph_t mg = nullptr;
            cudaGraphExec_t mge = nullptr;
            check(cudaStreamBeginCapture(qs, cudaStreamCaptureModeThreadLocal), "markov batch capture begin");
            for (int i = 0; i < kSteps; ++i) {
                float* wi = dbw1p.p + (size_t) i * kS * 256;
                dspark_markov_gather_batch(dw2.p, dbtok.p, kT + 1, i, kS, wi, qs);
                dspark_conf_batch(dcw.p, dbhc.p, kT, i, wi, kIn, kS, kT, dbconf.p, qs);
                dspark_markov_bias_batch(dw2.p, wi, dblog.p, kV, kS, kSteps, i, dbcol.p, qs);
                dspark_argmax_batch(dbcol.p, kV, kS, dbtok.p, kT + 1, i + 1, dam_ws_b.p, qs);
            }
            check(cudaStreamEndCapture(qs, &mg), "markov batch capture end");
            check(cudaGraphInstantiateWithFlags(&mge, mg, 0), "markov batch instantiate");
            cudaGraphDestroy(mg);
            check(cudaGraphLaunch(mge, qs), "markov batch launch");
            check(cudaStreamSynchronize(qs), "markov batch sync");
            cudaGraphExecDestroy(mge);

            // Solo reference over each slot and step
            Dev<float> sw1p(256), scol(kV), sconf(1);
            Dev<int32_t> stok(kT + 1);
            Dev<uint8_t> sam_ws(argmax_workspace_bytes());
            check(cudaMemset(sam_ws.p, 0, sam_ws.n), "sam_ws zero");
            const auto got_tok = dbtok.down();
            const auto got_w1p_all = dbw1p.down();
            const auto got_conf = dbconf.down(), got_col_last = dbcol.down();
            bool ok = true;
            for (int s = 0; s < kS && ok; ++s) {
                std::vector<int32_t> init_tok(kT + 1, 0);
                init_tok[0] = btok[(size_t) s * (kT + 1)];
                check(basalt::core::device_copy(stok.p, init_tok.data(), (kT + 1) * sizeof(int32_t),
                                                cudaMemcpyHostToDevice),
                      "solo tok h2d");
                for (int i = 0; i < kSteps; ++i) {
                    dspark_markov_gather(dw2.p, stok.p + i, sw1p.p, qs);
                    dspark_conf(dcw.p, dbhc.p + ((size_t) s * kT + i) * kIn, sw1p.p, kIn, sconf.p, qs);
                    dspark_markov_bias(dw2.p, sw1p.p, dblog.p + ((size_t) s * kSteps + i) * kV, kV, scol.p, qs);
                    argmax_index(scol.p, kV, stok.p + i + 1, sam_ws.p, qs);
                    check(cudaStreamSynchronize(qs), "solo markov step");
                    const auto ref_w1p = sw1p.down();
                    ok = ok && std::memcmp(ref_w1p.data(), got_w1p_all.data() + ((size_t) i * kS + s) * 256,
                                           256 * sizeof(float)) == 0;
                    const float ref_c = sconf.down()[0];
                    ok = ok && std::memcmp(&ref_c, &got_conf[(size_t) s * kT + i], sizeof(float)) == 0;
                    if (i == kSteps - 1) {
                        const auto ref_col = scol.down();
                        ok = ok && std::memcmp(ref_col.data(), got_col_last.data() + (size_t) s * kV,
                                               (size_t) kV * sizeof(float)) == 0;
                    }
                }
                const auto ref_tok = stok.down();
                for (int i = 0; i <= kSteps; ++i)
                    ok = ok && ref_tok[(size_t) i] == got_tok[(size_t) s * (kT + 1) + i];
            }
            std::printf("%-22s %s\n", "batch markov+argmax", ok ? "bitwise" : "FAIL");
            if (!ok) ++failures;

            // 5. dspark_sample_batch (mixed greedy + stochastic slots, graph-captured) vs solo dspark_sample_row
            {
                constexpr int kSS = 4;
                std::vector<DsparkDrawMeta> smeta(kSS);
                smeta[0] = {100, 42ull, 64, 1, 0.7f, 0.95f, 0.05f};
                smeta[1] = {200, 0ull, 1, 1, 0.0f, 1.0f, 0.0f};   // greedy slot in mixed batch
                smeta[2] = {300, 999ull, 32, 2, 1.1f, 0.85f, 0.02f};
                smeta[3] = {400, 777ull, 16, 1, 0.8f, 1.0f, 0.0f};
                Dev<DsparkDrawMeta> dsmeta_b(smeta);
                Dev<int32_t> dbtok_s((size_t) kSS * (kT + 1)), dbqids((size_t) kSS * kSteps * kDsparkQMax);
                Dev<float> dbqp((size_t) kSS * kSteps * kDsparkQMax);
                Dev<uint8_t> dsws_b((size_t) kSS * dspark_sample_workspace_bytes());
                cudaGraph_t bsg = nullptr;
                cudaGraphExec_t bsge = nullptr;
                check(cudaStreamBeginCapture(qs, cudaStreamCaptureModeThreadLocal), "sample batch capture begin");
                dspark_sample_batch(dbcol.p, kV, dsmeta_b.p, 1, kSS, dbtok_s.p, kT + 1, kSteps, dbqids.p, dbqp.p,
                                    dsws_b.p, qs);
                check(cudaStreamEndCapture(qs, &bsg), "sample batch capture end");
                check(cudaGraphInstantiateWithFlags(&bsge, bsg, 0), "sample batch instantiate");
                cudaGraphDestroy(bsg);
                check(cudaGraphLaunch(bsge, qs), "sample batch launch");
                check(cudaStreamSynchronize(qs), "sample batch sync");
                cudaGraphExecDestroy(bsge);
                const auto btok_s = dbtok_s.down(), bqids = dbqids.down();
                const auto bqp = dbqp.down();

                Dev<int32_t> spick(1), sqids(kDsparkQMax);
                Dev<float> sqp(kDsparkQMax);
                Dev<DsparkDrawMeta> sm1(1);
                bool sok = true;
                for (int s = 0; s < kSS && sok; ++s) {
                    check(basalt::core::device_copy(sm1.p, &smeta[(size_t) s], sizeof(DsparkDrawMeta),
                                                    cudaMemcpyHostToDevice),
                          "sm1 h2d");
                    dspark_sample_row(dbcol.p + (size_t) s * kV, kV, sm1.p, 1, spick.p, sqids.p, sqp.p, dsws_b.p, qs);
                    check(cudaStreamSynchronize(qs), "solo sample");
                    const size_t qoff = ((size_t) s * kSteps + 1) * kDsparkQMax;
                    sok = sok && spick.down()[0] == btok_s[(size_t) s * (kT + 1) + 2];
                    const auto rids = sqids.down();
                    const auto rp = sqp.down();
                    sok = sok && std::memcmp(rids.data(), bqids.data() + qoff, kDsparkQMax * sizeof(int32_t)) == 0;
                    sok = sok && std::memcmp(rp.data(), bqp.data() + qoff, kDsparkQMax * sizeof(float)) == 0;
                }
                std::printf("%-22s %s\n", "batch sample mixed", sok ? "bitwise" : "FAIL");
                if (!sok) ++failures;
            }

            // 6. Microbench: serial 8 x markov_bias vs 1 x markov_bias_batch (S=8)
            {
                constexpr int kMReps = 20;
                for (int r = 0; r < 3; ++r)
                    dspark_markov_bias_batch(dw2.p, dbw1p.p, dblog.p, kV, kS, kSteps, 0, dbcol.p, qs);
                cudaEventRecord(e0, qs);
                for (int r = 0; r < kMReps; ++r)
                    for (int s = 0; s < kS; ++s)
                        dspark_markov_bias(dw2.p, dbw1p.p + (size_t) s * 256, dblog.p + (size_t) s * kSteps * kV, kV,
                                           dbcol.p + (size_t) s * kV, qs);
                cudaEventRecord(e1, qs);
                cudaEventSynchronize(e1);
                float ms_serial = 0.0f;
                cudaEventElapsedTime(&ms_serial, e0, e1);
                cudaEventRecord(e0, qs);
                for (int r = 0; r < kMReps; ++r)
                    dspark_markov_bias_batch(dw2.p, dbw1p.p, dblog.p, kV, kS, kSteps, 0, dbcol.p, qs);
                cudaEventRecord(e1, qs);
                cudaEventSynchronize(e1);
                float ms_batch = 0.0f;
                cudaEventElapsedTime(&ms_batch, e0, e1);
                std::printf("bench: markov_bias x%d serial %.1f us vs batch %.1f us (%.2fx)\n", kS,
                            1000.0 * ms_serial / kMReps, 1000.0 * ms_batch / kMReps,
                            ms_batch > 0.0f ? ms_serial / ms_batch : 0.0f);
            }
        }
    }

    std::printf(failures ? "FAILED\n" : "PASSED\n");
    return failures ? 1 : 0;
}
