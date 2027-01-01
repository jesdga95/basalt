// Parity test of the DeepSeek-V4.1 Engram post-op and the host n-gram hash: random inputs at the real geometry
// against a double-precision host reference, independence from the window width and position, chunked hashing
// against whole-sequence hashing, a microbench, and (with --fixture DIR) real layers against the per-layer
// fixtures, including the hashed table rows read from the pack (--pack PATH).
#include "basalt/models/deepseek41/kernels.hpp"
#include "models/deepseek41/engram_rows.hpp"
#include "test_util.hpp"

#include <algorithm>
#include <cstdlib>
#include <cstring>
#include <cmath>
#include <fstream>

using namespace dstest;
using namespace basalt::models::deepseek41;

namespace {

constexpr int D = 5120, HC = 4, KVW = (HC + 1) * D;

void ref_apply(const float* kv, const std::vector<float>& gw, std::vector<double>& x, const EngramArgs& a) {
    const float* value = kv + HC * D;
    for (int c = 0; c < HC; ++c) {
        double xx = 0, kk = 0;
        for (int d = 0; d < D; ++d) { xx += x[c * D + d] * x[c * D + d]; kk += (double) kv[c * D + d] * kv[c * D + d]; }
        const double rx = 1.0 / std::sqrt(xx / D + a.rms_eps), rk = 1.0 / std::sqrt(kk / D + a.rms_eps);
        double dot = 0;
        for (int d = 0; d < D; ++d) dot += x[c * D + d] * rx * (kv[c * D + d] * rk) * gw[c * D + d];
        dot /= std::sqrt((double) D);
        const double g = 1.0 / (1.0 + std::exp(-std::copysign(std::sqrt(std::max(std::fabs(dot), 1e-6)), dot)));
        for (int d = 0; d < D; ++d) x[c * D + d] += g * value[d];
    }
}

std::vector<float> run(const Dev<float>& gw, const std::vector<float>& kv, std::vector<float> x, int T) {
    Dev<float> dkv(kv), dx(x);
    engram_apply(dkv.p, gw.p, nullptr, T, EngramArgs{}, dx.p, nullptr);
    return dx.down();
}

}  // namespace

int main(int argc, char** argv) {
    std::string fixture, pack;
    int row_type = 20, row_bytes = 144;   // IQ4_NL; a --row-bytes given must be the type's row of 256 values
    for (int i = 1; i < argc; ++i) {
        if (!std::strcmp(argv[i], "--fixture") && i + 1 < argc) fixture = argv[++i];
        else if (!std::strcmp(argv[i], "--pack") && i + 1 < argc) pack = argv[++i];
        else if (!std::strcmp(argv[i], "--row-type") && i + 1 < argc) row_type = std::atoi(argv[++i]);
        else if (!std::strcmp(argv[i], "--row-bytes") && i + 1 < argc) row_bytes = std::atoi(argv[++i]);
    }
    const EngramBlock b = engram_block(row_type);
    if (b.values == 0 || 256 % b.values) {
        std::printf("--row-type %d is not an Engram row type\n", row_type);
        return 1;
    }
    const size_t want = (size_t) (256 / b.values) * b.bytes;
    if (row_bytes <= 0 || (size_t) row_bytes != want) {
        std::printf("--row-type %d: --row-bytes must be %zu (a row of 256 values)\n", row_type, want);
        return 1;
    }
    Verdict v;
    EngramArgs a;

    // ---- random inputs; keys correlated with the streams to a varied degree so the gate spans both signs
    const int Tmax = 9;
    auto gw_h = randn((size_t) HC * D, 21, 1.f);
    Dev<float> gw(gw_h);
    auto x_h = randn((size_t) Tmax * HC * D, 22, 2.f);
    auto noise = randn((size_t) Tmax * KVW, 23);
    std::vector<float> kv_h(noise);
    for (int t = 0; t < Tmax; ++t)
        for (int c = 0; c < HC; ++c) {
            const float corr = (float) (t % 3 - 1) * 0.15f * (float) (c + 1);
            for (int d = 0; d < D; ++d) kv_h[(size_t) t * KVW + c * D + d] += corr * x_h[((size_t) t * HC + c) * D + d];
        }
    auto got = run(gw, kv_h, x_h, Tmax);
    double max_abs = 0, mx = 0;
    for (int t = 0; t < Tmax; ++t) {
        std::vector<double> x(x_h.begin() + (size_t) t * HC * D, x_h.begin() + (size_t)(t + 1) * HC * D);
        ref_apply(&kv_h[(size_t) t * KVW], gw_h, x, a);
        for (int i = 0; i < HC * D; ++i) {
            max_abs = std::max(max_abs, std::fabs(got[(size_t) t * HC * D + i] - x[i]));
            mx = std::max(mx, std::fabs(x[i]));
        }
    }
    std::printf("random T=%d: max abs %.3g (max |v| %.2f)\n", Tmax, max_abs, mx);
    v.expect(max_abs < 1e-4 * mx, "engram_apply error");

    bool bitwise = true;
    for (int T : {1, 2, 3, 4})
        for (int start : {0, 2, 5}) {
            if (start + T > Tmax) continue;
            std::vector<float> xs(x_h.begin() + (size_t) start * HC * D, x_h.begin() + (size_t)(start + T) * HC * D);
            std::vector<float> ks(kv_h.begin() + (size_t) start * KVW, kv_h.begin() + (size_t)(start + T) * KVW);
            auto o = run(gw, ks, xs, T);
            bitwise = bitwise && !std::memcmp(o.data(), &got[(size_t) start * HC * D], (size_t) T * HC * D * 4);
        }
    std::printf("window/position independence: %s\n", bitwise ? "bitwise identical" : "DIFFERS");
    v.expect(bitwise, "output depends on window width or position");

    // ---- hash: a window-by-window pass equals a whole-sequence pass; dead tokens and the sequence start pad
    EngramHashParams hp;
    hp.token_map.resize(1000);
    for (int i = 0; i < 1000; ++i) hp.token_map[i] = (i % 17 == 5) ? -1 : (i * 7) % 311;
    hp.pad_token_id = 2;
    hp.mult = {76632096046245ull, 4839876093313ull, 35959672319349ull, 73987337458391ull};
    for (int c = 0; c < hp.n_cols(); ++c) { hp.primes.push_back(1000003 + 2 * c); hp.offsets.push_back((uint64_t) c * 1100000); }
    {
        std::vector<int32_t> seq(40);
        for (int i = 0; i < 40; ++i) seq[i] = (i * 37 + 11) % 1000;
        const int nc = hp.n_cols();
        std::vector<int32_t> whole((size_t) 40 * nc), chunk((size_t) 40 * nc);
        engram_hash(hp, 0, seq.data(), 40, 0, nullptr, whole.data());
        for (int s = 0; s < 40; s += 3) {
            const int n = std::min(3, 40 - s);
            int32_t prev[3] = {0, 0, 0};
            for (int j = 0; j < 3; ++j) if (s - 3 + j >= 0) prev[j] = seq[s - 3 + j];
            engram_hash(hp, 0, &seq[s], n, s, s ? prev : nullptr, &chunk[(size_t) s * nc]);
        }
        v.expect(whole == chunk, "chunked hash differs from the whole-sequence hash");
        // token 0 sees only itself: every n-gram column beyond n=1 is built from pad tokens
        std::vector<int32_t> a1(nc), a2(nc);
        int32_t t1[1] = {seq[0]}, t2[1] = {seq[0]};
        engram_hash(hp, 0, t1, 1, 0, nullptr, a1.data());
        engram_hash(hp, 0, t2, 1, 0, nullptr, a2.data());
        v.expect(a1 == a2 && a1 == std::vector<int32_t>(whole.begin(), whole.begin() + nc), "start-of-sequence hash");
        std::printf("hash: chunked == whole sequence: %s\n", whole == chunk ? "yes" : "NO");
    }

    // ---- microbench
    for (int T : {1, 4}) {
        Dev<float> dkv(std::vector<float>(kv_h.begin(), kv_h.begin() + (size_t) T * KVW)),
            dx(std::vector<float>(x_h.begin(), x_h.begin() + (size_t) T * HC * D));
        char name[64];
        std::snprintf(name, sizeof name, "engram_apply T=%d", T);
        bench_line(name, bench_us([&] { engram_apply(dkv.p, gw.p, nullptr, T, a, dx.p, nullptr); }),
                   (double) T * (KVW + 2 * HC * D) * 4 + (double) HC * D * 4);
    }

    // ---- MXFP8 Engram GPU dequant parity: exhaustive codes x scales + random rows + batch/position invariance + microbench
    {
        // 256 scales x 256 codes = 256 rows of 256 values (8 blocks of 32 per row, covering every (scale, code) pair)
        constexpr int kRows = 256, kCols = 256;
        const size_t rb = engram_row_bytes(kEngramMxfp8, kCols);
        std::vector<uint8_t> raw_h((size_t) kRows * rb);
        for (int s = 0; s < kRows; ++s) {
            uint8_t* row = raw_h.data() + (size_t) s * rb;
            for (int b = 0; b < 8; ++b) {
                row[b * 33] = (uint8_t) s;
                for (int j = 0; j < 32; ++j) row[b * 33 + 1 + j] = (uint8_t) (b * 32 + j);
            }
        }
        std::vector<float> ref_h((size_t) kRows * kCols);
        for (int r = 0; r < kRows; ++r)
            engram_row_f32(kEngramMxfp8, kCols, raw_h.data() + (size_t) r * rb, ref_h.data() + (size_t) r * kCols);
        Dev<uint8_t> draw(raw_h);
        Dev<float> dgpu((size_t) kRows * kCols);
        engram_dequant_mxfp8_f32(draw.p, (int64_t) kRows * kCols, dgpu.p, nullptr);
        const std::vector<float> got_h = dgpu.down();
        const bool bit_exact = !std::memcmp(got_h.data(), ref_h.data(), ref_h.size() * sizeof(float));
        // Scale 0xFE (2^127) times large E4M3 codes (up to 448) intentionally overflows FP32 to +/-inf on both CPU and
        // GPU; filter those out before compare() so inf - inf does not pollute max_abs while memcmp checks every bit.
        std::vector<float> fin_got, fin_ref;
        fin_got.reserve(got_h.size());
        fin_ref.reserve(ref_h.size());
        int non_finite = 0;
        for (size_t i = 0; i < ref_h.size(); ++i) {
            if (std::isfinite(ref_h[i]) && std::isfinite(got_h[i])) {
                fin_got.push_back(got_h[i]);
                fin_ref.push_back(ref_h[i]);
            } else {
                ++non_finite;
            }
        }
        const Err em = compare(fin_got, fin_ref);
        std::printf("engram_dequant_mxfp8_f32 (all 256x256 scale x code): %s (finite max abs %.2e max rel %.2e, %d expected non-finite)\n",
                    bit_exact ? "bitwise identical" : "DIFFERS", em.max_abs, em.max_rel, non_finite);
        v.expect(bit_exact && em.max_abs == 0.0, "engram_dequant_mxfp8_f32 must be bit-exact with engram_row_f32");

        // Random rows with finite scales (mirrors engram_rows_test)
        {
            constexpr int kRandRows = 512;
            std::vector<uint8_t> r_raw((size_t) kRandRows * rb);
            uint32_t st = 0x51a7c321u;
            auto next_u8 = [&]() -> uint8_t {
                st = st * 1664525u + 1013904223u;
                return (uint8_t) (st >> 24);
            };
            for (uint8_t& x : r_raw) x = next_u8();
            for (int r = 0; r < kRandRows; ++r)
                for (int b = 0; b < 8; ++b)
                    r_raw[(size_t) r * rb + (size_t) b * 33] = (uint8_t) (100 + (next_u8() % 21));
            std::vector<float> r_ref((size_t) kRandRows * kCols);
            for (int r = 0; r < kRandRows; ++r)
                engram_row_f32(kEngramMxfp8, kCols, r_raw.data() + (size_t) r * rb, r_ref.data() + (size_t) r * kCols);
            Dev<uint8_t> dr_raw(r_raw);
            Dev<float> dr_gpu((size_t) kRandRows * kCols);
            engram_dequant_mxfp8_f32(dr_raw.p, (int64_t) kRandRows * kCols, dr_gpu.p, nullptr);
            const std::vector<float> r_got = dr_gpu.down();
            const bool r_exact = !std::memcmp(r_got.data(), r_ref.data(), r_ref.size() * sizeof(float));
            const Err er = compare(r_got, r_ref);
            std::printf("engram_dequant_mxfp8_f32 (%d random rows): %s (max abs %.2e max rel %.2e)\n",
                        kRandRows, r_exact ? "bitwise identical" : "DIFFERS", er.max_abs, er.max_rel);
            v.expect(r_exact && er.max_abs == 0.0, "engram_dequant_mxfp8_f32 random rows differ from engram_row_f32");
        }

        // Batch/position invariance: sub-slices at different offsets and widths match bitwise
        bool inv = true;
        for (int n_sub : {1, 3, 7, 16})
            for (int off : {0, 5, 19}) {
                Dev<float> dsub((size_t) n_sub * kCols);
                engram_dequant_mxfp8_f32(draw.p + (size_t) off * rb, (int64_t) n_sub * kCols, dsub.p, nullptr);
                const std::vector<float> sub = dsub.down();
                inv = inv && !std::memcmp(sub.data(), got_h.data() + (size_t) off * kCols, sub.size() * sizeof(float));
            }
        std::printf("engram_dequant_mxfp8_f32 batch/position invariance: %s\n", inv ? "bitwise identical" : "DIFFERS");
        v.expect(inv, "engram_dequant_mxfp8_f32 depends on batch width or position");

        // Microbench at real 16K prefill chunk geometry: 16384 * 24 = 393216 rows x 256 values
        constexpr int64_t kBenchRows = 16384LL * 24;
        std::vector<uint8_t> b_raw((size_t) kBenchRows * rb);
        for (size_t i = 0; i < b_raw.size(); ++i) b_raw[i] = raw_h[i % raw_h.size()];
        Dev<uint8_t> db_raw(b_raw);
        Dev<float> db_out((size_t) kBenchRows * kCols);
        const double bytes = (double) kBenchRows * ((double) rb + (double) kCols * 4.0);
        bench_line("engram_dequant_mxfp8_f32 (16K x 24 cols)",
                   bench_us([&] { engram_dequant_mxfp8_f32(db_raw.p, kBenchRows * kCols, db_out.p, nullptr); }), bytes);
    }

    // ---- FITQ 2.0 Engram GPU dequant parity: representative codes including fq6 (274) + invariance + microbench
    {
        constexpr int kRandRows = 256, kCols = 256;
        uint32_t st = 0x2f17c9a3u;
        auto next_u32 = [&]() -> uint32_t {
            st = st * 1664525u + 1013904223u;
            return st;
        };
        const int test_types[] = {260, 267, 269, 272, 274};  // fq0p5, fq2p5, fq3p5, fq5, fq6
        for (int rt : test_types) {
            const float unit = basalt::kernels::cpu::fitq_default_unit(rt);
            const size_t rb = engram_row_bytes(rt, kCols);
            std::vector<uint8_t> raw_h((size_t) kRandRows * rb);
            for (int r = 0; r < kRandRows; ++r) {
                uint8_t* row = raw_h.data() + (size_t) r * rb;
                // Finite F16 scales (exp in 10..18)
                const uint16_t hsc = (uint16_t) (((10 + (next_u32() % 9)) << 10) | (next_u32() & 0x3FFu) |
                                                 ((next_u32() & 1u) << 15));
                std::memcpy(row, &hsc, 2);
                for (size_t off = 2; off < rb; off += 4) {
                    const uint32_t w = next_u32();
                    std::memcpy(row + off, &w, 4);
                }
            }
            std::vector<float> ref_h((size_t) kRandRows * kCols);
            for (int r = 0; r < kRandRows; ++r)
                engram_row_f32(rt, kCols, raw_h.data() + (size_t) r * rb, ref_h.data() + (size_t) r * kCols, unit);
            Dev<uint8_t> draw(raw_h);
            Dev<float> dgpu((size_t) kRandRows * kCols);
            engram_dequant_fitq_f32(rt, unit, draw.p, kRandRows, dgpu.p, nullptr);
            const std::vector<float> got_h = dgpu.down();
            const bool exact = !std::memcmp(got_h.data(), ref_h.data(), ref_h.size() * sizeof(float));
            const Err er = compare(got_h, ref_h);
            std::printf("engram_dequant_fitq_f32 (type %d, %d rows): %s (max abs %.2e max rel %.2e)\n",
                        rt, kRandRows, exact ? "bitwise identical" : "DIFFERS", er.max_abs, er.max_rel);
            v.expect(exact && er.max_abs == 0.0, "engram_dequant_fitq_f32 must be bit-exact with fitq_engram_row_f32");
            if (rt == 274) {
                bool inv = true;
                for (int n_sub : {1, 3, 7, 16})
                    for (int off : {0, 5, 19}) {
                        Dev<float> dsub((size_t) n_sub * kCols);
                        engram_dequant_fitq_f32(rt, unit, draw.p + (size_t) off * rb, n_sub, dsub.p, nullptr);
                        const std::vector<float> sub = dsub.down();
                        inv = inv && !std::memcmp(sub.data(), got_h.data() + (size_t) off * kCols, sub.size() * sizeof(float));
                    }
                std::printf("engram_dequant_fitq_f32 (fq6) batch/position invariance: %s\n",
                            inv ? "bitwise identical" : "DIFFERS");
                v.expect(inv, "engram_dequant_fitq_f32 depends on batch width or position");
                constexpr int64_t kBenchRows = 16384LL * 24;
                std::vector<uint8_t> b_raw((size_t) kBenchRows * rb);
                for (size_t i = 0; i < b_raw.size(); ++i) b_raw[i] = raw_h[i % raw_h.size()];
                Dev<uint8_t> db_raw(b_raw);
                Dev<float> db_out((size_t) kBenchRows * kCols);
                const double bytes = (double) kBenchRows * ((double) rb + (double) kCols * 4.0);
                bench_line("engram_dequant_fitq_f32 fq6 (16K x 24 cols)",
                           bench_us([&] { engram_dequant_fitq_f32(rt, unit, db_raw.p, kBenchRows, db_out.p, nullptr); }),
                           bytes);
            }
        }
    }

    // ---- fixtures
    if (!fixture.empty()) {
        std::vector<char> raw;
        EngramHashParams fp;
        uint64_t sec_off = 0;
        std::vector<int32_t> layers;
        bool have_params = read_file(fixture + "/engram_params.bin", raw);
        if (have_params) {
            const char* q = raw.data();
            int32_t hdr[5];
            std::memcpy(hdr, q, 20); q += 20;
            std::memcpy(&sec_off, q, 8); q += 8;
            fp.n_gram = hdr[0]; fp.n_head = hdr[1]; fp.pad_token_id = hdr[2];
            layers.resize(hdr[3]); std::memcpy(layers.data(), q, 4 * layers.size()); q += 4 * layers.size();
            fp.token_map.resize(hdr[4]); std::memcpy(fp.token_map.data(), q, 4 * fp.token_map.size()); q += 4 * fp.token_map.size();
            fp.mult.resize(layers.size() * fp.n_gram); std::memcpy(fp.mult.data(), q, 8 * fp.mult.size()); q += 8 * fp.mult.size();
            fp.primes.resize(layers.size() * fp.n_cols()); std::memcpy(fp.primes.data(), q, 8 * fp.primes.size()); q += 8 * fp.primes.size();
            fp.offsets.resize(fp.primes.size()); std::memcpy(fp.offsets.data(), q, 8 * fp.offsets.size());
        }
        for (int e = 0; e < (int) layers.size(); ++e) {
            const int L = layers[e];
            std::vector<float> egate;
            if (!read_vec(fixture + "/w.blk." + std::to_string(L) + ".engram_gate.weight.bin", egate)) { v.failures++; continue; }
            Dev<float> dg(egate);
            for (const char* p : {"p1", "p2", "p3"})
                for (int step : {0, 1}) {
                    const std::string base = fixture + "/" + p + ".s" + std::to_string(step) + ".";
                    auto fx = [&](const char* name, std::vector<float>& out) {
                        return read_vec(base + name + "." + std::to_string(L) + ".bin", out);
                    };
                    std::vector<float> x_in, kv, ref_out, ref_gate, rows;
                    if (!read_vec(base + "l_out." + std::to_string(L - 1) + ".bin", x_in) || !fx("engram_kv", kv) ||
                        !fx("engram_out", ref_out) || !fx("engram_rows", rows)) {
                        std::printf("fixture %s s%d L%d missing\n", p, step, L);
                        v.failures++;
                        continue;
                    }
                    const int T = (int) (kv.size() / KVW);
                    auto out = run(dg, kv, x_in, T);
                    Err e1 = compare(out, ref_out);
                    std::printf("fixture %s s%d L%-2d T=%2d: engram_out rel rms %.3g max abs %.3g", p, step, L, T, e1.rms_rel, e1.max_abs);
                    v.expect(e1.rms_rel < 1e-4, "fixture engram_out");
                    // the hashed rows against the gathered rows of the fixture
                    if (!pack.empty() && have_params) {
                        std::vector<char> tj;
                        read_file(fixture + "/" + p + ".tokens.json", tj);
                        std::string js(tj.begin(), tj.end());
                        auto grab = [&](const char* key) {
                            std::vector<int32_t> r;
                            size_t begin = js.find(std::string("\"") + key + "\"");
                            begin = js.find('[', begin);
                            const size_t en = js.find(']', begin);
                            const char* s = js.c_str() + begin + 1;
                            while (s < js.c_str() + en) {
                                char* nx;
                                long val = std::strtol(s, &nx, 10);
                                if (nx == s) { ++s; continue; }
                                r.push_back((int32_t) val);
                                s = nx;
                            }
                            return r;
                        };
                        auto prompt = grab("prompt"), dec = grab("decoded");
                        std::vector<int32_t> all(prompt);
                        all.insert(all.end(), dec.begin(), dec.end());
                        const int n_cols = fp.n_cols();
                        const int pos0 = step == 0 ? 0 : (int) prompt.size() + step - 1;
                        const int n = T;
                        std::vector<int32_t> ids((size_t) n * n_cols);
                        const int32_t* prev = nullptr;
                        if (pos0 > 0) prev = &all[pos0 - (fp.n_gram - 1)];
                        engram_hash(fp, e, &all[pos0], n, pos0, prev, ids.data());
                        std::ifstream f(pack, std::ios::binary);
                        std::vector<float> mine((size_t) n * n_cols * 256);
                        for (size_t r = 0; r < ids.size(); ++r) {
                            uint8_t blob[4096];
                            f.seekg((std::streamoff)(sec_off + (uint64_t) ids[r] * (uint64_t) row_bytes));
                            f.read((char*) blob, row_bytes);
                            engram_row_f32(row_type, 256, blob, &mine[r * 256]);
                        }
                        Err e2 = compare(mine, rows, 1e-2);
                        std::printf("; hashed rows max abs %.3g", e2.max_abs);
                        v.expect(e2.max_abs < 1e-6, "hashed rows differ from the fixture rows");
                    }
                    std::printf("\n");
                }
        }
    }
    std::printf(v.failures ? "engram_parity: FAILED\n" : "engram_parity: ok\n");
    return v.failures ? 1 : 0;
}
