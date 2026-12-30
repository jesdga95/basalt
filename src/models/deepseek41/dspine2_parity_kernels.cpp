// src/models/deepseek41/dspine2_parity_kernels.cpp - ds41_dspine2_parity: the DSpine2 kernels against host references.
#include "models/deepseek41/dspine2_parity.hpp"

#include "basalt/artifact/dequant.hpp"
#include "basalt/models/deepseek41/attn.hpp"
#include "basalt/models/deepseek41/attn_index.hpp"
#include "models/deepseek41/dspine2_kernels.hpp"

#include <algorithm>
#include <map>
#include <numeric>
#include <set>
#include <utility>

namespace ds2test {
using namespace basalt::models::deepseek41;

namespace {

constexpr int kN = kDspine2N;
constexpr int kL = kDspine2Latent;
constexpr float kEps = 1e-20f;

using Floats = std::vector<float>;
using Ints = std::vector<int32_t>;

void norm_row(const float* x, const float* w, int n, double eps, float* out, double extra = 1.0) {
    double ss = 0;
    for (int i = 0; i < n; ++i) ss += (double) x[i] * x[i];
    const double inv = 1.0 / std::sqrt(ss / n + eps);
    for (int i = 0; i < n; ++i) out[i] = (float) (x[i] * inv * w[i] * extra);
}
double rms_of(const float* x, int n, double floor) {
    double ss = 0;
    for (int i = 0; i < n; ++i) ss += (double) x[i] * x[i];
    return std::sqrt(std::max(ss / n, floor));
}
double silu(double v) { return v / (1.0 + std::exp(-v)); }

void rope_row(float* row, int64_t pos, const RopeTable& t, bool inverse) {
    for (int i = 0; i < kAttnRopeDim / 2; ++i) {
        const double a = (double) pos * t.step[i], c = std::cos(a) * t.mscale, s = std::sin(a) * t.mscale * (inverse ? -1 : 1);
        float* v = row + kL - kAttnRopeDim + 2 * i;
        const double re = v[0], im = v[1];
        v[0] = (float) (re * c - im * s);
        v[1] = (float) (re * s + im * c);
    }
}

Floats decoded_fp8(const uint8_t* row) {
    Floats v(kL);
    for (int i = 0; i < kL; ++i) v[(size_t) i] = e4m3_value(row[i]) * e8m0_value(row[kL + i / 32]);
    return v;
}
Floats decoded_fp4(const uint8_t* row) {
    Floats v(kL);
    for (int i = 0; i < kL; ++i)
        v[(size_t) i] = e2m1_value(row[i / 2] >> (i & 1 ? 4 : 0) & 15) * e4m3_value(row[kL / 2 + i / 16]);
    return v;
}
Floats from_bf16(const std::vector<uint16_t>& v) {
    Floats f(v.size());
    std::transform(v.begin(), v.end(), f.begin(), bf16_value);
    return f;
}
Floats from_half(const std::vector<uint16_t>& v) {
    Floats f(v.size());
    std::transform(v.begin(), v.end(), f.begin(), half_value);
    return f;
}
/// q8_1 blocks (fp16 scale and sum, 32 codes) as values.
Floats from_q8_1(const std::vector<uint8_t>& b) {
    Floats f(b.size() / 36 * 32);
    for (size_t k = 0; k * 36 < b.size(); ++k) {
        uint16_t d;
        std::memcpy(&d, &b[k * 36], 2);
        for (size_t i = 0; i < 32; ++i) f[k * 32 + i] = half_value(d) * (float) (int8_t) b[k * 36 + 4 + i];
    }
    return f;
}

void commit_kernels(cudaStream_t s) {
    Rng r(1);
    const int rows = 5, width = 1024;
    const Floats aux = r.normals((size_t) rows * 4 * kN, 0, 3), w = r.normals((size_t) 4 * kN, 1, .2f);
    Dev<float> d_aux(aux), d_w(w), out(aux.size());
    dspine2_aux_norm(d_aux.p, d_w.p, rows, kEps, out.p, s);
    Floats want(aux.size());
    for (int t = 0; t < rows; ++t)
        for (int i = 0; i < 4; ++i)
            norm_row(&aux[(size_t) (4 * t + i) * kN], &w[(size_t) i * kN], kN, kEps, &want[(size_t) (4 * t + i) * kN]);
    check_close(fetch(out.p, want.size(), s), want, 1e-6, "aux_norm");

    const Floats a = r.normals((size_t) rows * width, 0, 2), g = r.normals((size_t) rows * width, 0, 1), b = r.normals(width, 0, 1);
    Dev<float> d_a(a), d_g(g), d_b(b), act(a.size());
    dspine2_aux_act(d_a.p, d_g.p, d_b.p, rows, width, act.p, s);
    want.assign(a.size(), 0);
    for (size_t i = 0; i < a.size(); ++i) want[i] = (float) (silu(a[i]) / (1.0 + std::exp(-((double) g[i] + b[i % width]))));
    check_close(fetch(act.p, want.size(), s), want, 1e-6, "aux_act");

    const Floats h = r.normals((size_t) rows * kN, 0, 1), up = r.normals((size_t) rows * kN, 0, 1);
    Dev<float> d_h(h), d_up(up), fused(h.size()), last(kN);
    dspine2_fuse(d_h.p, d_up.p, rows, fused.p, last.p, s);
    want.assign(h.size(), 0);
    for (size_t i = 0; i < h.size(); ++i) want[i] = h[i] + up[i];
    check_close(fetch(fused.p, want.size(), s), want, 0, "fuse");
    check(fetch(last.p, kN, s) == Floats(want.end() - kN, want.end()), "fuse keeps the last row");

    const RopeTable rope = rope_table_compressed();
    const int n = 16;
    const int64_t pos0 = 701 * kDspine2Ring - 9;   // wraps the ring
    const Floats raw = r.normals((size_t) n * kL, 0, 2), nw = r.normals(kL, 1, .2f), gate = r.normals(kL, 0, .3f);
    Dev<float> d_raw(raw), d_nw(nw), d_gate(gate);
    Dev<uint16_t> ring((size_t) kDspine2Ring * kL);
    dspine2_own_rows(d_raw.p, d_nw.p, d_gate.p, pos0, n, kEps, rope, ring.p, s);
    want.assign((size_t) kDspine2Ring * kL, 0);
    for (int t = 0; t < n; ++t) {
        float* o = &want[(size_t) ((pos0 + t) % kDspine2Ring) * kL];
        norm_row(&raw[(size_t) t * kL], nw.data(), kL, kEps, o);
        for (int i = 0; i < kL; ++i) o[i] *= gate[(size_t) i];
        rope_row(o, pos0 + t, rope, false);
    }
    check_close(from_bf16(fetch(ring.p, want.size(), s)), want, 4e-3, "own_rows (bf16, past a ring's end)");
}

void union_kernel(cudaStream_t s) {
    Rng r(2);
    // distinct ascending rows from `lo`, `each` apart on average, with the last `empty` of the 512 set to -1
    const auto picks = [&](int lo, int each, int empty) {
        Ints v((size_t) kTopK);
        int at = lo;
        for (int i = 0; i < kTopK; ++i) {
            v[(size_t) i] = i < kTopK - empty ? at : -1;
            at += 1 + (int) (r.next() % (uint64_t) (2 * each - 1));
        }
        return v;
    };
    struct Case {
        const char* what;
        Ints a, b;
    };
    const Ints same = picks(3, 4, 0), few = picks(0, 1, 500);
    const Case cases[] = {{"union: 512 new rows, 256 kept", picks(0, 1, 0), picks(100000, 3, 0)},
                          {"union: no new row", same, same},
                          {"union: about half new", picks(0, 2, 0), picks(0, 2, 0)},
                          {"union: short lists", few, picks(5, 1, 490)},
                          {"union: both empty", Ints((size_t) kTopK, -1), Ints((size_t) kTopK, -1)},
                          {"union: layer 36 empty", Ints((size_t) kTopK, -1), picks(0, 5, 0)}};
    for (const Case& c : cases) {
        Dev<int32_t> a(c.a), b(c.b), out((size_t) kDspine2Union);
        dspine2_union(a.p, b.p, out.p, s);
        check(fetch(out.p, out.n, s) == union_of(c.a, c.b), c.what);
    }
}

void key_kernels(cudaStream_t s) {
    Rng r(3);
    const int cap = 3, rows = 6, glob_rows = 900;
    const std::vector<uint8_t> glob = random_fp4_rows(glob_rows, r);
    std::vector<uint8_t> ring[3];
    for (auto& v : ring) v = random_fp8_rows(kDspine2Ring, r);
    std::vector<uint16_t> own((size_t) 3 * kDspine2Ring * kL);
    for (uint16_t& v : own) v = bf16_bits(.3f * r.normal());
    Ints ids((size_t) kDspine2Union);
    for (int32_t& v : ids) v = (int32_t) (r.next() % (glob_rows + 50)) - 20;
    Dev<uint8_t> d_glob(glob), d_ring0(ring[0]), d_ring1(ring[1]), d_ring2(ring[2]);
    Dev<uint16_t> d_own(own), win((size_t) 3 * cap * kDspine2Win * kL), comp((size_t) cap * kDspine2Sel * kL);
    Dev<int32_t> d_ids(ids), sel((size_t) cap * rows * kDspine2Sel);

    Dspine2KeySegs segs;
    const int64_t pos[2] = {850, 40};   // a full window over the ring's end, and a short one
    for (int q = 0; q < 2; ++q) {
        Dspine2KeySeg& g = segs.s[q];
        g.win[0] = d_ring0.p;
        g.win[1] = d_ring1.p;
        g.win[2] = d_ring2.p;
        g.own = d_own.p;
        g.glob = d_glob.p;
        g.ids = q == 0 ? d_ids.p : nullptr;
        g.start = std::max<int64_t>(0, pos[q] - kDspine2Win);
        g.n = (int) (pos[q] - g.start);
        g.limit = pos[q];
        for (int t = 0; t < g.n; ++t)
            if (r.next() % 3) g.own_mask[t >> 5] |= 1u << (t & 31);
    }
    dspine2_win_keys(segs, 2, cap, win.p, s);
    Floats want((size_t) 3 * cap * kDspine2Win * kL, 0);
    for (int l = 0; l < 3; ++l)
        for (int q = 0; q < 2; ++q)
            for (int t = 0; t < segs.s[q].n; ++t) {
                const size_t slot = (size_t) ((segs.s[q].start + t) % kDspine2Ring);
                const Floats v = decoded_fp8(&ring[l][slot * kWinRowBytes]);
                const bool mine = segs.s[q].own_mask[t >> 5] >> (t & 31) & 1u;
                for (int i = 0; i < kL; ++i)
                    want[((size_t) (l * cap + q) * kDspine2Win + (size_t) t) * kL + (size_t) i] =
                        v[(size_t) i] + (mine ? bf16_value(own[((size_t) l * kDspine2Ring + slot) * kL + (size_t) i]) : 0.0f);
            }
    check_close(from_half(fetch(win.p, want.size(), s)), want, 1e-3, "win_keys");

    dspine2_glob_keys(segs, 2, rows, comp.p, sel.p, s);
    want.assign((size_t) cap * kDspine2Sel * kL, 0);
    Ints want_sel((size_t) cap * rows * kDspine2Sel, 0);
    for (int q = 0; q < 2; ++q)
        for (int j = 0; j < kDspine2Union; ++j) {
            const int32_t id = q == 0 ? ids[(size_t) j] : -1;
            const bool ok = id >= 0 && id < pos[q];
            for (int t = 0; t < rows; ++t)
                want_sel[(size_t) (q * rows + t) * kDspine2Sel + (size_t) j] = ok ? q * kDspine2Sel + j : -1;
            if (!ok) continue;
            const Floats v = decoded_fp4(&glob[(size_t) id * kCompRowBytes]);
            std::copy(v.begin(), v.end(), want.begin() + (ptrdiff_t) (((size_t) q * kDspine2Sel + (size_t) j) * kL));
        }
    check_close(from_half(fetch(comp.p, want.size(), s)), want, 1e-3, "glob_keys");
    check(fetch(sel.p, want_sel.size(), s) == want_sel, "glob_keys: row ids, hidden rows");

    // the block's rows: fp8 rounding within half a step of the value, and a scale shared by 32
    const RopeTable rope = rope_table_compressed();
    const Floats raw = r.normals((size_t) 2 * rows * kL, 0, 2), nw = r.normals(kL, 1, .2f);
    Ints at((size_t) 2 * rows);
    for (int t = 0; t < 2 * rows; ++t) at[(size_t) t] = (t < rows ? 850 : 40) + t % rows;
    Dev<float> d_raw(raw), d_nw(nw);
    Dev<int32_t> d_at(at);
    dspine2_block_keys(d_raw.p, d_nw.p, d_at.p, 2, rows, kEps, rope, comp.p, s);
    const Floats got = from_half(fetch(comp.p, comp.n, s));
    int off = 0;
    for (int t = 0; t < 2 * rows; ++t) {
        Floats v(kL);
        norm_row(&raw[(size_t) t * kL], nw.data(), kL, kEps, v.data());
        rope_row(v.data(), at[(size_t) t], rope, false);
        const float* g = &got[(size_t) ((t / rows) * kDspine2Sel + kDspine2Union + t % rows) * kL];
        for (int b = 0; b < kL; b += 32) {
            float top = 1e-4f;
            for (int i = b; i < b + 32; ++i) top = std::max(top, std::fabs(v[(size_t) i]));
            const float scale = std::exp2(std::ceil(std::log2(top / 448.0f)));
            for (int i = b; i < b + 32; ++i) {
                int e;
                std::frexp(std::max(std::fabs(v[(size_t) i]) / scale, 1.0f / 64), &e);
                const float half_step = std::ldexp(1.0f, e - 5) * scale;
                if (std::fabs(g[i] - v[(size_t) i]) > half_step * 1.001f) ++off;
            }
        }
    }
    check(off == 0, "block_keys: fp8 rounding (" + std::to_string(off) + " values off)");
}

void input_kernels(cudaStream_t s) {
    Rng r(4);
    const int S = 2, n = 6, windows = 3, cap = S * n;
    const Dspine2SlotMeta meta[S] = {{77, 1000, 128, 2, 1}, {88, 0, 0, 0, 0}};
    const Floats emb = r.normals((size_t) S * kN, 0, 1), store = r.normals((size_t) windows * kN, 0, 2);
    Dev<Dspine2SlotMeta> d_meta(std::vector<Dspine2SlotMeta>(meta, meta + S));
    Dev<float> d_emb(emb), d_store(store), raw0(emb.size()), prev(emb.size()), valid(S);
    Dev<int32_t> pos(cap), ws(cap), wn(cap), lim(cap), sel((size_t) cap * kDspine2Sel), tok((size_t) S * kDspine2Tok);
    dspine2_inputs(d_meta.p, d_emb.p, d_store.p, S, n, {pos.p, ws.p, wn.p, lim.p, sel.p, tok.p, raw0.p, prev.p, valid.p}, s);
    const Ints g_pos = fetch(pos.p, cap, s), g_ws = fetch(ws.p, cap, s), g_wn = fetch(wn.p, cap, s), g_lim = fetch(lim.p, cap, s),
               g_sel = fetch(sel.p, sel.n, s), g_tok = fetch(tok.p, tok.n, s);
    bool ok = true;
    for (int q = 0; q < S; ++q)
        for (int t = 0; t < n; ++t) {
            const size_t row = (size_t) (q * n + t);
            ok = ok && g_pos[row] == meta[q].pos + t && g_ws[row] == q * kDspine2Win && g_wn[row] == meta[q].win_n &&
                 g_lim[row] >= S * kDspine2Sel;
            for (int j = 0; j < kDspine2Block; ++j)
                ok = ok && g_sel[row * kDspine2Sel + (size_t) (kDspine2Union + j)] ==
                               (j <= t ? q * kDspine2Sel + kDspine2Union + j : -1);
        }
    check(ok && g_tok[0] == 77 && g_tok[(size_t) kDspine2Tok] == 88, "inputs: positions, windows, causal columns, anchors");
    Floats prev_want(emb.size(), 0);
    std::copy_n(&store[(size_t) 2 * kN], kN, prev_want.begin());
    check(fetch(raw0.p, raw0.n, s) == emb && fetch(prev.p, prev.n, s) == prev_want && fetch(valid.p, S, s) == Floats({1, 0}),
          "inputs: the anchor's row and the fused row before it");

    const Floats e1 = r.normals(kN, 1, .1f), h1 = r.normals(kN, 1, .1f), e2 = r.normals(kN, 1, .1f), h2 = r.normals(kN, 1, .1f);
    Dev<float> de1(e1), dh1(h1), de2(e2), dh2(h2), eh1((size_t) S * 2 * kN), eh2((size_t) S * 2 * kN), rms(S), rms_f(S);
    dspine2_entry_norms(raw0.p, prev.p, valid.p, de1.p, dh1.p, de2.p, dh2.p, S, kEps, eh1.p, eh2.p, rms.p, s);
    Floats w1(eh1.n), w2(eh2.n), wr(S), wf(S);
    for (int q = 0; q < S; ++q) {
        const size_t o = (size_t) q * 2 * kN;
        norm_row(&emb[(size_t) q * kN], e1.data(), kN, kEps, &w1[o]);
        norm_row(&prev_want[(size_t) q * kN], h1.data(), kN, kEps, &w1[o + kN]);
        norm_row(&emb[(size_t) q * kN], e2.data(), kN, kEps, &w2[o]);
        norm_row(&prev_want[(size_t) q * kN], h2.data(), kN, kEps, &w2[o + kN], meta[q].prev_valid);
        wr[(size_t) q] = (float) rms_of(&emb[(size_t) q * kN], kN, 1e-6);
    }
    check_close(fetch(eh1.p, eh1.n, s), w1, 1e-6, "entry_norms: the fusion's input");
    check_close(fetch(eh2.p, eh2.n, s), w2, 1e-6, "entry_norms: the slots' input");
    check_close(fetch(rms.p, S, s), wr, 1e-6, "entry_norms: rms");

    const Floats eh = r.normals((size_t) S * kN, 0, 1), gate = r.normals(kN, 0, .5f), mask = r.normals(kN, 0, .1f),
                 embed = r.normals((size_t) (kDspine2Block - 1) * kN, 0, .2f), down = r.normals((size_t) S * 7 * kL, 0, 1),
                 up = r.normals((size_t) S * (n - 1) * kN, 0, .3f);
    Dev<float> d_eh(eh), d_gate(gate), d_mask(mask), d_embed(embed), d_down(down), d_up(up), lat((size_t) S * (n - 1) * kL),
        cur((size_t) cap * kN), x((size_t) cap * 4 * kN);
    dspine2_slot0(raw0.p, d_eh.p, d_gate.p, valid.p, S, n, cur.p, rms_f.p, s);
    dspine2_slot_latents(d_down.p, S, n - 1, lat.p, s);
    dspine2_slots(d_mask.p, d_embed.p, d_up.p, rms_f.p, rms.p, S, n, cur.p, x.p, s);
    Floats wc((size_t) cap * kN), wl(lat.n), wx(x.n);
    for (int q = 0; q < S; ++q) {
        float* row0 = &wc[(size_t) (q * n) * kN];
        for (int i = 0; i < kN; ++i)
            row0[i] = emb[(size_t) q * kN + (size_t) i] +
                      (meta[q].prev_valid ? eh[(size_t) q * kN + (size_t) i] * gate[(size_t) i] : 0.0f);
        wf[(size_t) q] = (float) rms_of(row0, kN, 1e-6);
        for (int g = 0; g < n - 1; ++g) {
            for (int i = 0; i < kL; ++i)
                wl[(size_t) (q * (n - 1) + g) * kL + (size_t) i] = (float) silu(down[(size_t) (q * 7 + g) * kL + (size_t) i]);
            for (int i = 0; i < kN; ++i)
                wc[(size_t) (q * n + g + 1) * kN + (size_t) i] =
                    mask[(size_t) i] + wf[(size_t) q] * embed[(size_t) g * kN + (size_t) i] +
                    wr[(size_t) q] * up[(size_t) (q * (n - 1) + g) * kN + (size_t) i];
        }
    }
    for (int row = 0; row < cap; ++row)
        for (int k = 0; k < 4; ++k) std::copy_n(&wc[(size_t) row * kN], kN, &wx[(size_t) (4 * row + k) * kN]);
    check_close(fetch(rms_f.p, S, s), wf, 1e-6, "slot0: rms");
    check_close(fetch(lat.p, lat.n, s), wl, 1e-6, "slot_latents");
    check_close(fetch(cur.p, cur.n, s), wc, 1e-6, "slots");
    check_close(fetch(x.p, x.n, s), wx, 1e-6, "slots: four streams");
}

void group_kernel(cudaStream_t s) {
    Rng r(9);
    const int k = 3;
    const auto* experts = reinterpret_cast<const uint8_t*>(0x100000);
    const size_t stride = 4096;
    bool ok = true;
    for (const auto& [rows, n_exp] : {std::pair(1, 3), std::pair(8, 5), std::pair(64, 128), std::pair(64, 3)}) {
        const size_t pairs = (size_t) rows * k;
        Ints ids;
        for (int t = 0; t < rows; ++t) {   // distinct in a row
            const int first = (int) (r.next() % (uint64_t) n_exp);
            for (int i = 0; i < k; ++i) ids.push_back((first + i) % n_exp);
        }
        std::map<int32_t, Ints> want;
        for (size_t p = 0; p < pairs; ++p) want[ids[p]].push_back((int32_t) p);
        Dev<int32_t> d_ids(ids), start(pairs + 1), count(1), dst(pairs), tok(pairs);
        Dev<unsigned long long> ptr(pairs);
        dspine2_group(d_ids.p, rows, k, experts, stride, {ptr.p, start.p, count.p, dst.p, tok.p}, s);
        const Ints g_start = fetch(start.p, start.n, s), g_dst = fetch(dst.p, pairs, s), g_tok = fetch(tok.p, pairs, s);
        const std::vector<unsigned long long> g_ptr = fetch(ptr.p, pairs, s);
        ok = ok && fetch(count.p, 1, s)[0] == (int32_t) want.size();
        size_t g = 0, at = 0;
        for (const auto& [e, list] : want) {
            ok = ok && g_ptr[g] == reinterpret_cast<unsigned long long>(experts) + (unsigned long long) e * stride && g_start[g] == (int32_t) at;
            for (int32_t p : list) {
                ok = ok && g_dst[at] == p && g_tok[at] == p / k;
                ++at;
            }
            ++g;
        }
        ok = ok && g_start[g] == (int32_t) pairs;
    }
    check(ok, "group: each expert's pairs, in order");
}

void topk_kernel(cudaStream_t s) {
    Rng r(5);
    const int V = 16384, cols = 5;
    // column 3 has few distinct values, so ties at the threshold; column 4 a run of -inf and one NaN
    Floats y((size_t) cols * V);
    for (int c = 0; c < cols; ++c)
        for (int v = 0; v < V; ++v) {
            float x = c == 3 ? std::nearbyint(r.normal() * 4) : r.normal() * 5;
            if (c == 4 && v < 9000) x = -INFINITY;
            y[(size_t) c * V + (size_t) v] = x;
        }
    y[(size_t) 4 * V + 9001] = NAN;
    Dev<float> d_y(y);
    Dev<uint8_t> ws(dspine2_topk_workspace_bytes());
    Dev<int32_t> cand((size_t) cols * kDspine2CandCap);
    for (const char* what : {"topk", "topk again in the same workspace"}) {
        dspine2_topk(d_y.p, V, cols, cand.p, ws.p, s);
        const Ints got = fetch(cand.p, cand.n, s);
        bool ok = true;
        for (int c = 0; c < cols; ++c) {
            const float* col = y.data() + (size_t) c * V;
            Floats sorted;
            for (int v = 0; v < V; ++v)
                if (!std::isnan(col[v])) sorted.push_back(col[v]);
            std::sort(sorted.begin(), sorted.end(), std::greater<>());
            const float thr = sorted[kDspine2TopK - 1];
            const bool ties = std::upper_bound(sorted.begin(), sorted.end(), thr, std::greater<>()) - sorted.begin() <= kDspine2CandCap;
            std::set<int32_t> want, have;
            for (int v = 0; v < V; ++v)
                if (ties ? col[v] >= thr : col[v] > thr) want.insert(v);
            size_t listed = 0;
            for (int i = 0; i < kDspine2CandCap; ++i)
                if (const int32_t v = got[(size_t) c * kDspine2CandCap + (size_t) i]; v >= 0) {
                    have.insert(v);
                    ++listed;
                }
            if (have != want || listed != want.size()) {
                ok = false;
                std::printf("    column %d: %zu listed, %zu wanted\n", c, listed, want.size());
            }
        }
        check(ok, what);
    }
}

void tail_kernels(cudaStream_t s) {
    Rng r(6);
    const int S = 3, n = 5, V = 4096, row = 2, step = 2;
    std::vector<uint16_t> emb((size_t) V * kN);
    for (uint16_t& v : emb) v = bf16_bits(.02f * r.normal());
    Ints tok((size_t) S * kDspine2Tok, 0);
    for (int q = 0; q < S; ++q) tok[(size_t) (q * kDspine2Tok + step)] = 100 + 999 * q;
    const Floats w = r.normals(kN, 1, .1f);
    Dev<uint16_t> d_emb(emb);
    Dev<int32_t> d_tok(tok);
    Dev<float> d_w(w);
    Dev<uint8_t> xq((size_t) S * kN / 32 * 36);
    // a q8_1 value is within half a step of its input; the step is the block's largest value over 127
    const auto check_q = [&](const Floats& want, const char* what) {
        const Floats got = from_q8_1(fetch(xq.p, xq.n, s));
        int off = 0;
        for (size_t b = 0; b < want.size(); b += 32) {
            float top = 0;
            for (size_t i = b; i < b + 32; ++i) top = std::max(top, std::fabs(want[i]));
            for (size_t i = b; i < b + 32; ++i) off += std::fabs(got[i] - want[i]) > top * (.505f / 127 + 1e-3f);
        }
        check(off == 0, std::string(what) + " (" + std::to_string(off) + " values off)");
    };
    Floats rows((size_t) S * kN), want((size_t) S * kN);
    for (int q = 0; q < S; ++q) {
        for (int i = 0; i < kN; ++i)
            rows[(size_t) (q * kN + i)] = bf16_value(emb[(size_t) (100 + 999 * q) * kN + (size_t) i]);
        norm_row(&rows[(size_t) q * kN], w.data(), kN, 1e-6, &want[(size_t) q * kN]);
    }
    dspine2_tail_embed(d_emb.p, V, d_tok.p, step, d_w.p, S, 1e-6f, xq.p, s);
    check_q(want, "tail_embed");

    const size_t many = (size_t) S * n * kN, few = (size_t) S * kN;
    const Floats gh = r.normals(many, 0, 1), uh = r.normals(many, 0, 1), ge = r.normals(few, 0, 1), ue = r.normals(few, 0, 1),
                 d = r.normals(few, 0, 2);
    Dev<float> d_gh(gh), d_uh(uh), d_ge(ge), d_ue(ue), d_d(d), out(few);
    dspine2_tail_act(d_gh.p, d_uh.p, n, row, d_ge.p, d_ue.p, S, xq.p, s);
    for (int q = 0; q < S; ++q)
        for (int i = 0; i < kN; ++i) {
            const size_t a = (size_t) (q * n + row) * kN + (size_t) i, b = (size_t) q * kN + (size_t) i;
            want[b] = (float) (silu((double) gh[a] + ge[b]) * ((double) uh[a] + ue[b]));
        }
    check_q(want, "tail_act");

    const float scale = .37f;
    dspine2_tail_state(d_gh.p, n, row, d_d.p, scale, S, out.p, s);
    for (int q = 0; q < S; ++q) {
        const float* h = &gh[(size_t) (q * n + row) * kN];
        float* o = &want[(size_t) q * kN];
        for (int i = 0; i < kN; ++i) o[i] = h[i] + scale * d[(size_t) (q * kN + i)];
        const double f = rms_of(h, kN, 1e-8) / rms_of(o, kN, 1e-8);
        for (int i = 0; i < kN; ++i) o[i] = (float) (o[i] * f);
    }
    check_close(fetch(out.p, few, s), want, 1e-6, "tail_state");

    Ints cand((size_t) S * n * kDspine2CandCap, -1);
    for (size_t i = 0; i < cand.size(); ++i)
        if (i % kDspine2CandCap < 1100) cand[i] = (int32_t) ((i * 7) % V);
    Dev<int32_t> d_cand(cand);
    Dev<float> score((size_t) S * kDspine2CandCap);
    // `values`: the rows of `head` as floats
    const auto check_scores = [&](const void* head, bool q6k, const Floats& values, const std::string& what) {
        dspine2_cand_scores(head, q6k, d_cand.p, n, row, out.p, 1, 0, S, score.p, s);
        const Floats got = fetch(score.p, score.n, s);
        Floats have, wanted;
        bool empty = true;
        for (int q = 0; q < S; ++q)
            for (int i = 0; i < kDspine2CandCap; ++i) {
                const int32_t id = cand[(size_t) (q * n + row) * kDspine2CandCap + (size_t) i];
                const float g = got[(size_t) q * kDspine2CandCap + (size_t) i];
                if (id < 0) {
                    empty = empty && std::isinf(g) && g < 0;
                    continue;
                }
                double a = 0;
                for (int k = 0; k < kN; ++k) a += (double) values[(size_t) id * kN + (size_t) k] * want[(size_t) (q * kN + k)];
                have.push_back(g);
                wanted.push_back((float) a);
            }
        check_close(have, wanted, 1e-5, what);
        check(empty, what + ": -inf where there is no candidate");
    };
    Floats values(emb.size());
    for (size_t i = 0; i < emb.size(); ++i) values[i] = bf16_value(emb[i]);
    check_scores(d_emb.p, false, values, "cand_scores");
    // Q6_K rows of random codes and scales under a small step, against dequantize_q6_K
    std::vector<uint8_t> q6((size_t) V * kN / 256 * 210);
    for (uint8_t& b : q6) b = (uint8_t) r.next();
    for (size_t b = 0; b * 210 < q6.size(); ++b) {
        const uint16_t step = half_bits(.001f + .001f * r.uniform());
        std::memcpy(&q6[b * 210 + 208], &step, 2);
        basalt::dequantize_q6_K(&q6[b * 210], &values[b * 256]);
    }
    Dev<uint8_t> d_q6(q6);
    check_scores(d_q6.p, true, values, "cand_scores, Q6_K rows");
}

void pick_kernel(cudaStream_t s) {
    Rng r(7);
    const int S = 4, n = 3, step = 1;
    Ints cand((size_t) S * n * kDspine2CandCap, -1);
    Floats score((size_t) S * kDspine2CandCap, -INFINITY);
    for (int q = 0; q < S; ++q)
        for (int i = 0; i < (q == 3 ? 40 : 1030); ++i) {   // the last has fewer than a proposal holds
            const size_t at = (size_t) ((i * 37) % kDspine2CandCap);   // holes between them
            const float v = 3.0f * r.normal();
            cand[(size_t) (q * n + step) * kDspine2CandCap + at] = 50 + 91 * i;
            score[(size_t) q * kDspine2CandCap + at] = q % 2 == 0 ? std::round(4.0f * v) / 4.0f : v;   // with ties
        }
    std::vector<DsparkDrawMeta> meta((size_t) S);
    meta[1].temperature = 1.0f;
    meta[1].top_k = 0;
    meta[2].temperature = 0.6f;
    meta[2].top_p = 0.95f;
    meta[2].top_k = 20;
    meta[3].temperature = 0.8f;
    meta[3].min_p = 0.05f;
    for (int q = 0; q < S; ++q) {
        meta[(size_t) q].seed = 1234;
        meta[(size_t) q].pos = 500;
    }
    Dev<int32_t> d_cand(cand), tok((size_t) S * kDspine2Tok), q_ids((size_t) S * n * kDsparkQMax);
    Dev<float> d_score(score), q_p((size_t) S * n * kDsparkQMax), conf((size_t) S * n);
    const auto run = [&](const std::vector<DsparkDrawMeta>& m) {
        Dev<DsparkDrawMeta> d(m);
        dspine2_pick(d_score.p, d_cand.p, n, step, d.p, step, S, n, tok.p, q_ids.p, q_p.p, conf.p, s);
        return fetch(tok.p, tok.n, s);
    };
    const Ints t = run(meta), ids = fetch(q_ids.p, q_ids.n, s);
    const Floats p = fetch(q_p.p, q_p.n, s), c = fetch(conf.p, conf.n, s);
    double top_q = 0;
    for (int q = 0; q < S; ++q) {
        std::vector<std::pair<float, int32_t>> order;
        for (int i = 0; i < kDspine2CandCap; ++i)
            if (const int32_t id = cand[(size_t) (q * n + step) * kDspine2CandCap + (size_t) i]; id >= 0)
                order.push_back({-score[(size_t) q * kDspine2CandCap + (size_t) i], id});
        std::sort(order.begin(), order.end());
        const DsparkDrawMeta& m = meta[(size_t) q];
        const size_t row = (size_t) (q * n + step);
        const int32_t drawn = t[(size_t) (q * kDspine2Tok + step + 1)];
        const std::string who = "pick, settings " + std::to_string(q);
        if (m.temperature <= 0) {
            double sum = 0;
            for (const auto& o : order) sum += std::exp((double) order[0].first - o.first);
            check(drawn == order[0].second && std::fabs(c[row] - 1 / sum) < 1e-5, who + ": greedy token and confidence");
            continue;
        }
        order.resize(std::min(order.size(), (size_t) (m.top_k > 0 ? std::min(m.top_k, kDsparkQMax) : kDsparkQMax)));
        std::vector<double> v;
        double sum = 0, cum = 0;
        for (const auto& o : order) sum += std::exp((double) order[0].first - o.first);
        for (const auto& o : order) {
            const double u = (double) order[0].first - o.first;
            if (cum >= m.top_p || (m.min_p > 0 && u < std::log(m.min_p))) break;
            cum += std::exp(u) / sum;
            v.push_back(std::exp(u / m.temperature));
        }
        sum = std::accumulate(v.begin(), v.end(), 0.0);
        bool same = true, listed = false;
        double total = 0;
        for (int i = 0; i < kDsparkQMax; ++i) {
            const float got = p[row * kDsparkQMax + (size_t) i];
            const int32_t id = ids[row * kDsparkQMax + (size_t) i];
            const bool in = (size_t) i < v.size();
            same = same && id == (in ? order[(size_t) i].second : -1) && std::fabs(got - (in ? v[(size_t) i] / sum : 0)) < 2e-5;
            listed = listed || (in && id == drawn);
            total += got;
        }
        check(same && std::fabs(total - 1) < 1e-6, who + ": the proposal");
        check(listed && c[row] == p[row * kDsparkQMax], who + ": the draw is of it, the confidence its largest");
        if (q == 1) top_q = v[0] / sum;
    }
    // the draws follow the proposal
    const int rounds = 500;
    int hits = 0;
    const int32_t top = ids[(size_t) (n + step) * kDsparkQMax];
    Floats one(score.begin() + kDspine2CandCap, score.begin() + 2 * kDspine2CandCap);
    for (int q = 0; q < S; ++q) {
        need(cudaMemcpy(d_score.p + (size_t) q * kDspine2CandCap, one.data(), one.size() * sizeof(float), cudaMemcpyHostToDevice), "copy");
        need(cudaMemcpy(d_cand.p + (size_t) (q * n + step) * kDspine2CandCap, cand.data() + (size_t) (n + step) * kDspine2CandCap,
                        kDspine2CandCap * sizeof(int32_t), cudaMemcpyHostToDevice), "copy");
        meta[(size_t) q] = meta[1];
    }
    for (int k = 0; k < rounds; ++k) {
        for (int q = 0; q < S; ++q) meta[(size_t) q].seed = (uint64_t) (k * S + q + 1);
        const Ints d = run(meta);
        for (int q = 0; q < S; ++q) hits += d[(size_t) (q * kDspine2Tok + step + 1)] == top;
    }
    const double share = (double) hits / (rounds * S), sd = std::sqrt(top_q * (1 - top_q) / (rounds * S));
    char text[120];
    std::snprintf(text, sizeof text, "pick: the top token drawn %.4f of the time, its proposal %.4f", share, top_q);
    check(std::fabs(share - top_q) < 4.5 * sd, text);
}

/// sparse_mqa with 776 selected rows, the drafter's width, against the plain formula.
void wide_mqa(cudaStream_t s) {
    Rng r(8);
    const int T = 3, wcap = 2 * kDspine2Win, crow = 2 * kDspine2Sel;
    const Floats q = r.normals((size_t) T * kAttnHeads * kL, 0, 1), sinks = r.normals(kAttnHeads, 0, 1);
    std::vector<uint16_t> win((size_t) wcap * kL), comp((size_t) crow * kL);
    for (uint16_t& v : win) v = half_bits(r.normal());
    for (uint16_t& v : comp) v = half_bits(r.normal());
    const Ints start = {0, kDspine2Win, kDspine2Win}, count = {128, 40, 0}, limit = {crow, crow, crow}, pos = {5000, 41, 3};
    Ints sel((size_t) T * kDspine2Sel);
    for (int32_t& v : sel) v = r.next() % 5 ? (int32_t) (r.next() % (uint64_t) crow) : -1;
    Dev<float> d_q(q), d_sinks(sinks), out(q.size()), ws(sparse_mqa_workspace_floats(T, kDspine2Sel));
    Dev<uint16_t> d_win(win), d_comp(comp);
    Dev<int32_t> d_start(start), d_count(count), d_limit(limit), d_pos(pos), d_sel(sel);
    MqaArgs a;
    a.n_tokens = T;
    a.q = d_q.p;
    a.win = d_win.p;
    a.comp = d_comp.p;
    a.win_type = a.comp_type = LatentType::F16;
    a.win_cap = wcap;
    a.win_start = d_start.p;
    a.win_n = d_count.p;
    a.sel = d_sel.p;
    a.n_sel = kDspine2Sel;
    a.comp_limit = d_limit.p;
    a.sinks = d_sinks.p;
    a.pos = d_pos.p;
    a.rope = rope_table_compressed();
    a.out = out.p;
    sparse_mqa(a, ws.p, s);
    const Floats fw = from_half(win), fc = from_half(comp);
    Floats want(q.size());
    for (int t = 0; t < T; ++t) {
        std::vector<const float*> keys;
        for (int j = 0; j < count[(size_t) t]; ++j) keys.push_back(&fw[(size_t) (start[(size_t) t] + j) * kL]);
        for (int j = 0; j < kDspine2Sel; ++j)
            if (const int32_t id = sel[(size_t) t * kDspine2Sel + (size_t) j]; id >= 0) keys.push_back(&fc[(size_t) id * kL]);
        for (int h = 0; h < kAttnHeads; ++h) {
            const float* qh = &q[(size_t) (t * kAttnHeads + h) * kL];
            std::vector<double> l(keys.size());
            double top = sinks[(size_t) h];
            for (size_t k = 0; k < keys.size(); ++k) {
                for (int i = 0; i < kL; ++i) l[k] += (double) qh[i] * keys[k][i];
                top = std::max(top, l[k] *= a.scale);
            }
            double den = std::exp(sinks[(size_t) h] - top);
            for (double& v : l) den += v = std::exp(v - top);
            std::vector<double> o(kL);
            for (size_t k = 0; k < keys.size(); ++k)
                for (int i = 0; i < kL; ++i) o[(size_t) i] += l[k] / den * keys[k][i];
            float* w = &want[(size_t) (t * kAttnHeads + h) * kL];
            for (int i = 0; i < kL; ++i) w[i] = (float) o[(size_t) i];
            rope_row(w, pos[(size_t) t], a.rope, true);
        }
    }
    check_close(fetch(out.p, out.n, s), want, 1e-2, "sparse_mqa with 776 selected rows");
}

}  // namespace

std::vector<int32_t> union_of(const std::vector<int32_t>& idx36, const std::vector<int32_t>& idx32) {
    Ints out = idx36;
    const std::set<int32_t> seen(idx36.begin(), idx36.end());
    for (int32_t v : idx32)
        if (v >= 0 && !seen.count(v) && out.size() < (size_t) kDspine2Union) out.push_back(v);
    out.resize(kDspine2Union, -1);
    return out;
}

void union_reference_tests() {
    std::printf("the union's reference, which the kernel is held to\n");
    Ints a((size_t) kTopK), b((size_t) kTopK);
    std::iota(a.begin(), a.end(), 0);
    std::iota(b.begin(), b.end(), 400);
    Ints u = union_of(a, b);
    check(u.size() == 768 && u[511] == 511 && u[512] == 512 && u[767] == 767, "400 new rows: the first 256 are kept");
    std::iota(b.begin(), b.end(), 100);
    u = union_of(a, b);
    check(u[512] == 512 && u[611] == 611 && u[612] == -1 && u[767] == -1, "100 new rows, then -1");
    check(union_of(a, a)[512] == -1, "no new row");
    a[5] = a[511] = -1;
    b.assign((size_t) kTopK, -1);
    b[7] = 5;
    b[9] = 511;
    u = union_of(a, b);
    check(u[5] == -1 && u[511] == -1 && u[512] == 5 && u[513] == 511 && u[514] == -1, "empty places stay, and are no rows");
}

std::vector<uint8_t> random_fp8_rows(size_t rows, Rng& r) {
    std::vector<uint8_t> v(rows * kWinRowBytes);
    for (size_t i = 0; i < v.size(); ++i) {
        const uint64_t x = r.next() >> 20;
        v[i] = i % kWinRowBytes < (size_t) kL ? (uint8_t) ((x & 0x87) | (x >> 8 & 3) << 3 | 0x20) : (uint8_t) (127 + (x & 1));
    }
    return v;
}
std::vector<uint8_t> random_fp4_rows(size_t rows, Rng& r) {
    std::vector<uint8_t> v(rows * kCompRowBytes);
    for (size_t i = 0; i < v.size(); ++i) {
        const uint64_t x = r.next() >> 20;
        v[i] = i % kCompRowBytes < (size_t) kL / 2 ? (uint8_t) x : (uint8_t) (0x28 | (x & 7));
    }
    return v;
}

void kernel_tests(cudaStream_t s) {
    std::printf("kernels against host references\n");
    commit_kernels(s);
    union_kernel(s);
    key_kernels(s);
    input_kernels(s);
    group_kernel(s);
    topk_kernel(s);
    tail_kernels(s);
    pick_kernel(s);
    wide_mqa(s);
}

}  // namespace ds2test
