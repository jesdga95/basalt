// tests/kernels/gqa_attn_parity.cpp - gqa_decode_attn and gqa_prompt_attn (basalt/kernels/gqa_attn.hpp) and
// attn_qk_prepare (dense_ops.hpp) against a CPU reference in double precision, at the Qwen3.5-27B attention geometry
// (24 query heads, 4 KV heads, 256 wide, 64 rotated dims, interleaved M-RoPE sections 11/11/10), unscaled and under YaRN.
//
// Checks: each kernel's max absolute and relative error to the reference (the int8 prompt kernel's narrow, split and
// 8-warp launches; writes to and reads from int8 and NVFP4 caches); a decode row's output is bitwise the same
// whatever the window width or the row's place in it; the prompt kernel's rows agree with decode's within fp16 rounding.
// Exit 77 without a GPU.  Prints one line per check and a microbench line for the decode and prompt kernels.
#include "gqa_attn_parity.hpp"
#include <cstring>
#include <random>

using namespace gqa_attn_parity_test;

// A drafter prompt chunk can exceed its ring. Compare each surviving K and V with the
// same row written to a linear cache. A nonzero start checks both the cell and the rotation.
static bool prompt_ring() {
    constexpr int rows = 4096, heads = 8, hd = 128, width = heads * hd, start = 24576;
    std::vector<float> x(rows * width), norm(hd, 1.f);
    std::vector<int32_t> pos(rows * 3);
    std::mt19937 gen(812);
    std::normal_distribution<float> dist;
    for (float& v : x) v = dist(gen);
    for (int i = 0; i < rows * 3; ++i) pos[i] = start + i / 3;
    float *k = dev<float>(x.size()), *v = dev<float>(x.size()), *kn = dev<float>(hd);
    int32_t* p = dev<int32_t>(pos.size());
    ck(cudaMemcpy(k, x.data(), x.size() * sizeof(float), cudaMemcpyHostToDevice), "ring keys");
    for (float& f : x) f = dist(gen);
    ck(cudaMemcpy(v, x.data(), x.size() * sizeof(float), cudaMemcpyHostToDevice), "ring values");
    ck(cudaMemcpy(kn, norm.data(), hd * sizeof(float), cudaMemcpyHostToDevice), "ring norm");
    ck(cudaMemcpy(p, pos.data(), pos.size() * sizeof(int32_t), cudaMemcpyHostToDevice), "ring positions");
    basalt::kernels::RopeSpec rope;
    rope.rot = hd;
    rope.theta = 10000000.f;
    uint16_t *kc = dev<uint16_t>(x.size()), *vc = dev<uint16_t>(x.size());
    const auto read = [&](int cap, std::vector<uint16_t>& keys, std::vector<uint16_t>& values) {
        basalt::kernels::attn_qk_prepare(nullptr, k, v, nullptr, kn, 1e-6f, rope, p, rows, 0, heads, nullptr, kc, vc,
                                         cap ? start : 0, nullptr, hd, false, cap);
        ck(cudaMemcpy(keys.data(), kc, keys.size() * sizeof(uint16_t), cudaMemcpyDeviceToHost), "read ring keys");
        ck(cudaMemcpy(values.data(), vc, values.size() * sizeof(uint16_t), cudaMemcpyDeviceToHost), "read ring values");
    };
    std::vector<uint16_t> keys(x.size()), values(x.size());
    read(0, keys, values);
    bool ok = true;
    for (const int cap : {4096, 2304, 17}) {
        std::vector<uint16_t> dk(cap * width), dv(cap * width);
        read(cap, dk, dv);
        int errors = 0;
        for (int t = rows - cap; t < rows; ++t) {
            const int cell = (start + t) % cap;
            for (int i = 0; i < width; ++i)
                errors += dk[cell * width + i] != keys[t * width + i] || dv[cell * width + i] != values[t * width + i];
        }
        std::printf("drafter prompt ring: %d rows, %d cells, %d different K/V pairs\n", rows, cap, errors);
        ok &= errors == 0;
    }
    cudaFree(k); cudaFree(v); cudaFree(kn); cudaFree(p); cudaFree(kc); cudaFree(vc);
    return ok;
}

int main(int argc, char** argv) {
    int n_dev = 0;
    if (cudaGetDeviceCount(&n_dev) != cudaSuccess || n_dev == 0) {
        std::printf("no GPU\n");
        return 77;
    }
    std::mt19937 rng(7);
    std::normal_distribution<float> nd(0.f, 1.f);
    int fails = 0;
    if (!prompt_ring()) ++fails;

    // ---- attn_qk_prepare: q/k norm, partial rope with M-RoPE axes, cache write; unscaled, then under YaRN x2 past the
    // trained 262,144 against transformers' YaRN (_compute_yarn_parameters: the frequency blend by pair index, cos and sin
    // times 0.1 ln(factor) + 1), the angle rounded as the kernel takes it (fp32 position times fp32 frequency)
    for (const bool yarn : {false, true}) {
        const int T = 3;
        std::vector<float> qf((size_t) T * NH * 2 * HD), k((size_t) T * NKV * HD), v(k.size()), qn(HD), kn(HD);
        for (auto& x : qf) x = nd(rng);
        for (auto& x : k) x = nd(rng);
        for (auto& x : v) x = nd(rng);
        for (auto& x : qn) x = 1.0f + 0.1f * nd(rng);
        for (auto& x : kn) x = 1.0f + 0.1f * nd(rng);
        std::vector<int32_t> pos = {5, 5, 5, 6, 9, 11, 7, 7, 7};   // a text row, an image row (t, h, w), a text row
        if (yarn) pos = {300001, 300001, 300001, 400000, 400003, 400005, 524287, 524287, 524287};
        basalt::kernels::RopeSpec rope;
        rope.rot = ROT;
        rope.theta = 1e7f;
        for (int i = 0; i < ROT / 2; ++i) rope.axis[i] = (int8_t) (i % 3 == 1 && i < 33 ? 1 : i % 3 == 2 && i < 30 ? 2 : 0);
        const double factor = 2.0, orig = 262144.0, base = 1e7;
        std::vector<double> inv_freq(ROT / 2);
        double mscale = 1.0;
        for (int i = 0; i < ROT / 2; ++i) inv_freq[(size_t) i] = std::pow(base, -2.0 * i / ROT);
        if (yarn) {
            rope.scaling.type = basalt::kernels::RopeScalingType::YaRN;
            rope.scaling.factor = factor;
            rope.scaling.orig_ctx = orig;
            rope.scaling.freq_base = base;
            rope.scaling.ext_factor = 1.0;
            // transformers: find_correction_range(beta_fast 32, beta_slow 1, dim, base, orig) with truncation, a linear
            // ramp over dim / 2 pairs, inv = interp (1 - extrap_factor) + extrap extrap_factor, extrap_factor = 1 - ramp
            const auto corr = [&](double rot) { return ROT * std::log(orig / (rot * 2 * kPi)) / (2 * std::log(base)); };
            const double lo = std::max(0.0, std::floor(corr(32))), hi0 = std::min((double) ROT - 1, std::ceil(corr(1)));
            const double hi = lo == hi0 ? hi0 + 0.001 : hi0;
            for (int i = 0; i < ROT / 2; ++i) {
                const double ramp = std::min(1.0, std::max(0.0, (i - lo) / (hi - lo)));
                const double ex = 1.0 - ramp, extrap = inv_freq[(size_t) i];
                inv_freq[(size_t) i] = extrap / factor * (1.0 - ex) + extrap * ex;
            }
            mscale = 0.1 * std::log(factor) + 1.0;
        }
        float *d_qf = dev<float>(qf.size()), *d_k = dev<float>(k.size()), *d_v = dev<float>(v.size()), *d_qn = dev<float>(HD),
              *d_kn = dev<float>(HD), *d_qo = dev<float>((size_t) T * NH * HD);
        int32_t* d_pos = dev<int32_t>(pos.size());
        const int64_t cell0 = 10;
        uint16_t *d_kc = dev<uint16_t>((size_t) (cell0 + T) * NKV * HD), *d_vc = dev<uint16_t>((size_t) (cell0 + T) * NKV * HD);
        ck(cudaMemcpy(d_qf, qf.data(), qf.size() * 4, cudaMemcpyHostToDevice), "copy");
        ck(cudaMemcpy(d_k, k.data(), k.size() * 4, cudaMemcpyHostToDevice), "copy");
        ck(cudaMemcpy(d_v, v.data(), v.size() * 4, cudaMemcpyHostToDevice), "copy");
        ck(cudaMemcpy(d_qn, qn.data(), HD * 4, cudaMemcpyHostToDevice), "copy");
        ck(cudaMemcpy(d_kn, kn.data(), HD * 4, cudaMemcpyHostToDevice), "copy");
        ck(cudaMemcpy(d_pos, pos.data(), pos.size() * 4, cudaMemcpyHostToDevice), "copy");
        basalt::kernels::attn_qk_prepare(d_qf, d_k, d_v, d_qn, d_kn, 1e-6f, rope, d_pos, T, NH, NKV, d_qo, d_kc, d_vc, cell0, nullptr);
        std::vector<float> qo((size_t) T * NH * HD);
        std::vector<uint16_t> kc((size_t) (cell0 + T) * NKV * HD);
        ck(cudaMemcpy(qo.data(), d_qo, qo.size() * 4, cudaMemcpyDeviceToHost), "copy");
        ck(cudaMemcpy(kc.data(), d_kc, kc.size() * 2, cudaMemcpyDeviceToHost), "copy");
        Err eq, ek;
        for (int t = 0; t < T; ++t)
            for (int j = 0; j < NH + NKV; ++j) {
                const bool isq = j < NH;
                const float* x = isq ? &qf[((size_t) t * NH + j) * 2 * HD] : &k[((size_t) t * NKV + (j - NH)) * HD];
                const float* w = isq ? qn.data() : kn.data();
                double ss = 0;
                for (int i = 0; i < HD; ++i) ss += (double) x[i] * x[i];
                const double inv = 1.0 / std::sqrt(ss / HD + 1e-6);
                std::vector<double> y(HD);
                for (int i = 0; i < HD; ++i) y[(size_t) i] = x[i] * inv * w[i];
                std::vector<double> r = y;
                for (int i = 0; i < ROT / 2; ++i) {
                    const int32_t p = pos[(size_t) t * 3 + rope.axis[i]];
                    const double f = yarn ? (double) ((float) p * (float) inv_freq[(size_t) i]) : inv_freq[(size_t) i] * p;
                    const double c = std::cos(f) * mscale, sn = std::sin(f) * mscale;
                    r[(size_t) i] = y[(size_t) i] * c - y[(size_t) i + ROT / 2] * sn;
                    r[(size_t) i + ROT / 2] = y[(size_t) i + ROT / 2] * c + y[(size_t) i] * sn;
                }
                for (int i = 0; i < HD; ++i) {
                    if (isq) eq.add(qo[((size_t) t * NH + j) * HD + i], r[(size_t) i]);
                    else ek.add(h2f(kc[(((size_t) cell0 + t) * NKV + (j - NH)) * HD + i]), r[(size_t) i]);
                }
            }
        std::printf("attn_qk_prepare%s: q max abs %.3g rel %.3g; k (fp16 cache) max abs %.3g rel %.3g\n", yarn ? " (YaRN x2)" : "",
                    eq.abs, eq.rel, ek.abs, ek.rel);
        if (eq.abs > 1e-3 || ek.rel > 2e-3) ++fails;
    }

    nvfp4_qk_prepare_checks(nd, fails);

    // ---- attention: a cache of L cells, decode windows and a prompt chunk
    const int64_t L = 3000, max_cells = 8192;   // four chunks per split selects the two-tile kernel
    std::vector<uint16_t> kc((size_t) max_cells * NKV * HD), vc(kc.size());
    for (auto& x : kc) x = basalt::kernels::f16_from_f32(nd(rng));
    for (auto& x : vc) x = basalt::kernels::f16_from_f32(nd(rng));
    const int TP = 300;   // the prompt chunk: rows at cells L - TP .. L - 1
    std::vector<float> q((size_t) TP * NH * HD);
    for (auto& x : q) x = 2.0f * nd(rng);
    uint16_t *d_kc = dev<uint16_t>(kc.size()), *d_vc = dev<uint16_t>(vc.size());
    float *d_q = dev<float>(q.size()), *d_out = dev<float>(q.size());
    float* d_scr = dev<float>(basalt::kernels::gqa_decode_scratch_floats(max_cells, basalt::kernels::kGqaMaxWindow, NH));
    ck(cudaMemcpy(d_kc, kc.data(), kc.size() * 2, cudaMemcpyHostToDevice), "copy");
    ck(cudaMemcpy(d_vc, vc.data(), vc.size() * 2, cudaMemcpyHostToDevice), "copy");
    ck(cudaMemcpy(d_q, q.data(), q.size() * 4, cudaMemcpyHostToDevice), "copy");
    const int64_t p0 = L - TP;
    // reference for the last 8 rows and a few early ones
    const std::vector<int> rows = {0, 1, 57, TP - 8, TP - 7, TP - 6, TP - 5, TP - 4, TP - 3, TP - 2, TP - 1};
    std::vector<std::vector<double>> want(rows.size(), std::vector<double>((size_t) NH * HD));
    for (size_t i = 0; i < rows.size(); ++i) ref_attn(&q[(size_t) rows[i] * NH * HD], kc, vc, p0 + rows[i] + 1, want[i].data());
    // decode: the last 8 rows as windows of 1..8 rows; each row bitwise equal across widths
    constexpr int TW = basalt::kernels::kGqaMaxWindow;
    std::vector<float> single((size_t) TW * NH * HD), got((size_t) TW * NH * HD);
    Err ed;
    bool bitwise = true;
    for (int T = 1; T <= TW; ++T) {
        const int r0 = TP - T;
        basalt::kernels::gqa_decode_attn(d_q + (size_t) r0 * NH * HD, d_kc, d_vc, NH, NKV, p0 + r0, T, d_scr, max_cells, d_out, nullptr);
        ck(cudaMemcpy(got.data(), d_out, (size_t) T * NH * HD * 4, cudaMemcpyDeviceToHost), "copy");
        // row TP-1 is the window's last row: compare with the single-row window
        const float* last = &got[(size_t) (T - 1) * NH * HD];
        if (T == 1) std::memcpy(single.data(), last, (size_t) NH * HD * 4);
        else if (std::memcmp(single.data(), last, (size_t) NH * HD * 4) != 0) bitwise = false;
        for (int t = 0; t < T; ++t) {
            const int row = r0 + t;
            for (size_t i = 0; i < rows.size(); ++i)
                if (rows[i] == row)
                    for (int j = 0; j < NH * HD; ++j) ed.add(got[(size_t) t * NH * HD + j], want[i][(size_t) j]);
        }
    }
    std::printf("gqa_decode_attn: max abs %.3g rel %.3g vs double; the last row bitwise equal across widths 1-%d: %s\n", ed.abs,
                ed.rel, TW, bitwise ? "yes" : "NO");
    if (ed.abs > 1e-3 || !bitwise) ++fails;   // fp16 q, K, V and p on the tensor cores
    {
        std::vector<uint32_t> masks(32);
        masks[0] = 1;
        for (int t = 1; t < 32; ++t) masks[t] = masks[(t - 1) / 2] | (1u << t);
        uint32_t* d_masks = dev<uint32_t>(masks.size());
        ck(cudaMemcpy(d_masks, masks.data(), masks.size() * sizeof(uint32_t), cudaMemcpyHostToDevice), "tree masks");
        Err tree_error;
        std::vector<double> reference((size_t) NH * HD);
        for (int T : {2, 8, 16, 32}) {
            basalt::kernels::gqa_decode_attn(d_q, d_kc, d_vc, NH, NKV, p0, T, d_scr, max_cells, d_out,
                                            nullptr, nullptr, {}, nullptr, nullptr, {}, d_masks);
            ck(cudaMemcpy(got.data(), d_out, (size_t) T * NH * HD * 4, cudaMemcpyDeviceToHost), "tree output");
            for (int t = 0; t < T; ++t) {
                ref_attn(&q[(size_t) t * NH * HD], kc, vc, p0 + t + 1, reference.data(), masks[t], p0);
                for (int j = 0; j < NH * HD; ++j) tree_error.add(got[(size_t) t * NH * HD + j], reference[j]);
            }
        }
        std::printf("gqa tree attention: max abs %.3g rel %.3g vs double\n", tree_error.abs, tree_error.rel);
        if (tree_error.abs > 1e-3) ++fails;
        cudaFree(d_masks);
    }
    {
        // a captured window reads its first cell on the device and loops its blocks over the chunks in use: bitwise the
        // host-position launch, past the grid's first round of chunks
        const int64_t L2 = 12000, cap2 = 65536, at = L2 - 8;
        std::vector<uint16_t> k2((size_t) L2 * NKV * HD), v2(k2.size());
        for (auto& x : k2) x = basalt::kernels::f16_from_f32(nd(rng));
        for (auto& x : v2) x = basalt::kernels::f16_from_f32(nd(rng));
        uint16_t *d_k2 = dev<uint16_t>((size_t) cap2 * NKV * HD), *d_v2 = dev<uint16_t>((size_t) cap2 * NKV * HD);
        float* d_s2 = dev<float>(basalt::kernels::gqa_decode_scratch_floats(cap2, 16, NH));
        int32_t* d_at = dev<int32_t>(2);
        const int32_t at2[2] = {(int32_t) at, 0};
        ck(cudaMemcpy(d_k2, k2.data(), k2.size() * 2, cudaMemcpyHostToDevice), "copy");
        ck(cudaMemcpy(d_v2, v2.data(), v2.size() * 2, cudaMemcpyHostToDevice), "copy");
        ck(cudaMemcpy(d_at, at2, sizeof at2, cudaMemcpyHostToDevice), "copy");
        std::vector<float> h1((size_t) 8 * NH * HD), h2(h1.size());
        basalt::kernels::gqa_decode_attn(d_q, d_k2, d_v2, NH, NKV, at, 8, d_s2, cap2, d_out, nullptr);
        ck(cudaMemcpy(h1.data(), d_out, h1.size() * 4, cudaMemcpyDeviceToHost), "copy");
        basalt::kernels::gqa_decode_attn(d_q, d_k2, d_v2, NH, NKV, at, 8, d_s2, cap2, d_out, nullptr, d_at);
        ck(cudaMemcpy(h2.data(), d_out, h2.size() * 4, cudaMemcpyDeviceToHost), "copy");
        const bool same = std::memcmp(h1.data(), h2.data(), h1.size() * 4) == 0;
        std::printf("gqa_decode_attn: device first cell at %lld of %lld cells bitwise the host launch: %s\n", (long long) at,
                    (long long) cap2, same ? "yes" : "NO");
        if (!same) ++fails;
        {   // queries one float past a 16-byte boundary: bitwise the aligned launch
            float* d_qo = dev<float>((size_t) 8 * NH * HD + 1);
            ck(cudaMemcpy(d_qo + 1, d_q, (size_t) 8 * NH * HD * 4, cudaMemcpyDeviceToDevice), "copy");
            basalt::kernels::gqa_decode_attn(d_qo + 1, d_k2, d_v2, NH, NKV, at, 8, d_s2, cap2, d_out, nullptr);
            ck(cudaMemcpy(h2.data(), d_out, h2.size() * 4, cudaMemcpyDeviceToHost), "copy");
            const bool same_q = std::memcmp(h1.data(), h2.data(), h1.size() * 4) == 0;
            std::printf("gqa_decode_attn: queries at a 4-byte offset bitwise the aligned launch: %s\n", same_q ? "yes" : "NO");
            if (!same_q) ++fails;
            cudaFree(d_qo);
        }
        {   // two sequences' windows in one launch (a batch window's segments), each bitwise its own launch
            const int TA = 5, TB = 7;
            std::vector<float> solo((size_t) (TA + TB) * NH * HD), seg(solo.size());
            basalt::kernels::gqa_decode_attn(d_q, d_k2, d_v2, NH, NKV, 3000, TA, d_s2, cap2, d_out, nullptr);
            ck(cudaMemcpy(solo.data(), d_out, (size_t) TA * NH * HD * 4, cudaMemcpyDeviceToHost), "copy");
            basalt::kernels::gqa_decode_attn(d_q + (size_t) TA * NH * HD, d_k2, d_v2, NH, NKV, at - TB, TB, d_s2, cap2, d_out, nullptr);
            ck(cudaMemcpy(solo.data() + (size_t) TA * NH * HD, d_out, (size_t) TB * NH * HD * 4, cudaMemcpyDeviceToHost), "copy");
            const int32_t atb[2] = {(int32_t) (at - TB), 0};
            ck(cudaMemcpy(d_at, atb, sizeof atb, cudaMemcpyHostToDevice), "copy");
            basalt::kernels::GqaSeg sg[2];
            sg[0].T = TA; sg[0].k_cache = d_k2; sg[0].v_cache = d_v2; sg[0].pos0 = 3000;
            sg[1].T = TB; sg[1].k_cache = d_k2; sg[1].v_cache = d_v2; sg[1].pos0 = at - TB; sg[1].pos_dev = d_at;
            basalt::kernels::gqa_decode_attn_segs(d_q, NH, NKV, sg, 2, d_s2, cap2, d_out, nullptr);
            ck(cudaMemcpy(seg.data(), d_out, seg.size() * 4, cudaMemcpyDeviceToHost), "copy");
            const bool same_seg = std::memcmp(solo.data(), seg.data(), seg.size() * 4) == 0;
            std::printf("gqa_decode_attn_segs: windows of %d and %d rows in one launch bitwise their own launches: %s\n", TA, TB,
                        same_seg ? "yes" : "NO");
            if (!same_seg) ++fails;
            // device-table indirect path with kv_stride = 3 (simulating multi-layer [seg][layer] packing), NTL=1 and NTL=2
            const int stride = 3, layer = 1;
            const int G = NH / NKV;
            const int t1 = (TA * G + 15) / 16 + (TB * G + 15) / 16;
            const int t2 = (TA * G + 31) / 32 + (TB * G + 31) / 32;
            const int ntl_plan = basalt::kernels::gqa_decode_segs_dev_ntl(t1, t2, cap2, false, false);
            const bool ntl_policy_ok =
                basalt::kernels::gqa_decode_segs_dev_ntl(17, 16, cap2, false, false) == 1 &&
                basalt::kernels::gqa_decode_segs_dev_ntl(16, 12, cap2, false, false) == 1 &&
                basalt::kernels::gqa_decode_segs_dev_ntl(10, 7, cap2, false, false) == ntl_plan;
            if (!ntl_policy_ok) ++fails;
            std::vector<basalt::kernels::AttnSegKv> hkv((size_t) 2 * stride);
            hkv[(size_t) 0 * stride + layer] = {d_k2, d_v2, {}, {}};
            hkv[(size_t) 1 * stride + layer] = {d_k2, d_v2, {}, {}};
            basalt::kernels::AttnBatchMeta* d_meta = nullptr;
            basalt::kernels::AttnSegKv* d_kv = nullptr;
            ck(cudaMalloc(&d_meta, sizeof(basalt::kernels::AttnBatchMeta)), "malloc meta");
            ck(cudaMalloc(&d_kv, hkv.size() * sizeof(basalt::kernels::AttnSegKv)), "malloc kv");
            ck(cudaMemcpy(d_kv, hkv.data(), hkv.size() * sizeof(basalt::kernels::AttnSegKv), cudaMemcpyHostToDevice), "copy kv");
            for (int ntl : {1, ntl_plan}) {
                const int R = 16 * ntl;
                basalt::kernels::AttnBatchMeta hmeta{};
                hmeta.n = 2;
                hmeta.row0[1] = TA;
                hmeta.row0[2] = TA + TB;
                hmeta.tile0[1] = (TA * G + R - 1) / R;
                hmeta.tile0[2] = hmeta.tile0[1] + (TB * G + R - 1) / R;
                hmeta.pos0[0] = 3000;
                hmeta.pos0[1] = (int32_t) (at - TB);
                ck(cudaMemcpy(d_meta, &hmeta, sizeof hmeta, cudaMemcpyHostToDevice), "copy meta");
                std::vector<float> seg_dev(solo.size());
                basalt::kernels::gqa_decode_attn_segs_dev(d_q, NH, NKV, TA + TB, hmeta.tile0[2], d_meta, d_kv + layer, stride,
                                                          false, false, d_s2, cap2, d_out, nullptr, nullptr, nullptr, ntl);
                ck(cudaMemcpy(seg_dev.data(), d_out, seg_dev.size() * 4, cudaMemcpyDeviceToHost), "copy dev");
                const bool same_dev = std::memcmp(solo.data(), seg_dev.data(), seg_dev.size() * 4) == 0;
                std::printf("gqa_decode_attn_segs_dev (ntl=%d): fp16 device table bitwise solo launches: %s\n", ntl,
                            same_dev ? "yes" : "NO");
                if (!same_dev) ++fails;
                // capture once with [TA, TB], swap metadata to [TB, TA] (same rows and total_tiles), replay the same graph
                cudaStream_t cap_st = nullptr;
                ck(cudaStreamCreateWithFlags(&cap_st, cudaStreamNonBlocking), "create stream");
                cudaGraph_t gr = nullptr;
                cudaGraphExec_t ge = nullptr;
                ck(cudaStreamBeginCapture(cap_st, cudaStreamCaptureModeRelaxed), "begin capture");
                basalt::kernels::gqa_decode_attn_segs_dev(d_q, NH, NKV, TA + TB, hmeta.tile0[2], d_meta, d_kv + layer, stride,
                                                          false, false, d_s2, cap2, d_out, cap_st, nullptr, nullptr, ntl);
                ck(cudaStreamEndCapture(cap_st, &gr), "end capture");
                ck(cudaGraphInstantiate(&ge, gr, 0), "instantiate graph");
                cudaGraphDestroy(gr);
                basalt::kernels::AttnBatchMeta hswap{};
                hswap.n = 2;
                hswap.row0[1] = TB;
                hswap.row0[2] = TB + TA;
                hswap.tile0[1] = (TB * G + R - 1) / R;
                hswap.tile0[2] = hswap.tile0[1] + (TA * G + R - 1) / R;
                hswap.pos0[0] = (int32_t) (at - TB);
                hswap.pos0[1] = 3000;
                ck(cudaMemcpyAsync(d_meta, &hswap, sizeof hswap, cudaMemcpyHostToDevice, cap_st), "copy swap meta");
                ck(cudaGraphLaunch(ge, cap_st), "launch graph");
                ck(cudaStreamSynchronize(cap_st), "sync graph");
                std::vector<float> swap_got(solo.size()), swap_ref(solo.size());
                ck(cudaMemcpy(swap_got.data(), d_out, swap_got.size() * 4, cudaMemcpyDeviceToHost), "copy swap got");
                basalt::kernels::gqa_decode_attn(d_q, d_k2, d_v2, NH, NKV, at - TB, TB, d_s2, cap2, d_out, nullptr);
                ck(cudaMemcpy(swap_ref.data(), d_out, (size_t) TB * NH * HD * 4, cudaMemcpyDeviceToHost), "copy swap ref0");
                basalt::kernels::gqa_decode_attn(d_q + (size_t) TB * NH * HD, d_k2, d_v2, NH, NKV, 3000, TA, d_s2, cap2, d_out, nullptr);
                ck(cudaMemcpy(swap_ref.data() + (size_t) TB * NH * HD, d_out, (size_t) TA * NH * HD * 4, cudaMemcpyDeviceToHost), "copy swap ref1");
                const bool same_swap = std::memcmp(swap_ref.data(), swap_got.data(), swap_ref.size() * 4) == 0;
                std::printf("gqa_decode_attn_segs_dev (ntl=%d): captured graph replayed with swapped segments bitwise solo: %s\n",
                            ntl, same_swap ? "yes" : "NO");
                if (!same_swap) ++fails;
                cudaGraphExecDestroy(ge);
                cudaStreamDestroy(cap_st);
                if (ntl_plan == 1) break;
            }
            cudaFree(d_meta);
            cudaFree(d_kv);
            ck(cudaMemcpy(d_at, at2, sizeof at2, cudaMemcpyHostToDevice), "copy");
        }
        // its cost at a short context in a large capacity, against the host launch's grid of the chunks in use
        const int32_t near_at[2] = {2999, 0};
        ck(cudaMemcpy(d_at, near_at, sizeof near_at, cudaMemcpyHostToDevice), "copy");
        double us[2];
        for (int dv = 0; dv < 2; ++dv) {
            for (int i = 0; i < 5; ++i)
                basalt::kernels::gqa_decode_attn(d_q, d_k2, d_v2, NH, NKV, 2999, 1, d_s2, cap2, d_out, nullptr, dv ? d_at : nullptr);
            cudaDeviceSynchronize();
            const auto t0 = std::chrono::steady_clock::now();
            for (int i = 0; i < 200; ++i)
                basalt::kernels::gqa_decode_attn(d_q, d_k2, d_v2, NH, NKV, 2999, 1, d_s2, cap2, d_out, nullptr, dv ? d_at : nullptr);
            cudaDeviceSynchronize();
            us[dv] = std::chrono::duration<double, std::micro>(std::chrono::steady_clock::now() - t0).count() / 200;
        }
        std::printf("bench: decode 1 row x 3000 cells in %lld: %.1f us host first cell, %.1f us device first cell\n",
                    (long long) cap2, us[0], us[1]);
        for (int T : {1, 8, 16}) {   // a window of T rows near 12K cells
            for (int i = 0; i < 5; ++i) basalt::kernels::gqa_decode_attn(d_q, d_k2, d_v2, NH, NKV, at - 8, T, d_s2, cap2, d_out, nullptr);
            cudaDeviceSynchronize();
            const auto t0 = std::chrono::steady_clock::now();
            for (int i = 0; i < 100; ++i) basalt::kernels::gqa_decode_attn(d_q, d_k2, d_v2, NH, NKV, at - 8, T, d_s2, cap2, d_out, nullptr);
            cudaDeviceSynchronize();
            std::printf("bench: decode %d rows x %lld cells: %.1f us\n", T, (long long) at, std::chrono::duration<double, std::micro>(std::chrono::steady_clock::now() - t0).count() / 100);
        }
        cudaFree(d_k2); cudaFree(d_v2); cudaFree(d_s2); cudaFree(d_at);
    }
    // prompt chunk
    basalt::kernels::gqa_prompt_attn(d_q, d_kc, d_vc, NH, NKV, p0, TP, d_out, nullptr);
    std::vector<float> pr(q.size());
    ck(cudaMemcpy(pr.data(), d_out, pr.size() * 4, cudaMemcpyDeviceToHost), "copy");
    Err ep;
    for (size_t i = 0; i < rows.size(); ++i)
        for (int j = 0; j < NH * HD; ++j) ep.add(pr[(size_t) rows[i] * NH * HD + j], want[i][(size_t) j]);
    std::printf("gqa_prompt_attn: max abs %.3g rel %.3g vs double (fp16 q and p)\n", ep.abs, ep.rel);
    if (ep.abs > 5e-3) ++fails;

    // ---- int8 cache: the same cells as codes and per-64 scales (the write kernel's rule), against the reference on the
    // dequantized values
    {
        const size_t rows = (size_t) max_cells * NKV;
        std::vector<int8_t> k8(rows * HD), v8(rows * HD);
        std::vector<uint16_t> ks(rows * HD / 64), vs(rows * HD / 64), kd(kc.size()), vd(vc.size());
        auto quant = [&](const std::vector<uint16_t>& src, std::vector<int8_t>& q, std::vector<uint16_t>& sc, std::vector<uint16_t>& deq) {
            for (size_t g = 0; g < rows * HD / 64; ++g) {
                float amax = 0;
                for (int i = 0; i < 64; ++i) amax = std::max(amax, std::fabs(h2f(src[g * 64 + i])));
                const uint16_t h = basalt::kernels::f16_from_f32(amax / 127.0f);
                const float s16 = h2f(h);
                sc[g] = h;
                for (int i = 0; i < 64; ++i) {
                    const float c = s16 > 0 ? std::rint(h2f(src[g * 64 + i]) / s16) : 0.0f;
                    q[g * 64 + i] = (int8_t) std::max(-127.0f, std::min(127.0f, c));
                    deq[g * 64 + i] = basalt::kernels::f16_from_f32(q[g * 64 + i] * s16);
                }
            }
        };
        quant(kc, k8, ks, kd);
        quant(vc, v8, vs, vd);
        basalt::kernels::KvInt8 q8;
        ck(cudaMalloc(&q8.k, k8.size()), "malloc");
        ck(cudaMalloc(&q8.v, v8.size()), "malloc");
        ck(cudaMalloc(&q8.ks, ks.size() * 2), "malloc");
        ck(cudaMalloc(&q8.vs, vs.size() * 2), "malloc");
        cudaMemcpy(q8.k, k8.data(), k8.size(), cudaMemcpyHostToDevice);
        cudaMemcpy(q8.v, v8.data(), v8.size(), cudaMemcpyHostToDevice);
        cudaMemcpy(q8.ks, ks.data(), ks.size() * 2, cudaMemcpyHostToDevice);
        cudaMemcpy(q8.vs, vs.data(), vs.size() * 2, cudaMemcpyHostToDevice);
        // the prompt kernel rounds the queries to int8 per 64 dims (amax / 127) for its int8 QK: references on the
        // queries as given and on those
        auto ref8 = [&](const float* qrow, int64_t visible, double* w, double* wq) {
            ref_attn(qrow, kd, vd, visible, w);
            std::vector<float> qq(qrow, qrow + (size_t) NH * HD);
            for (size_t g0 = 0; g0 < qq.size(); g0 += 64) {
                float amax = 0;
                for (int i = 0; i < 64; ++i) amax = std::max(amax, std::fabs(qq[g0 + i]));
                for (int i = 0; i < 64; ++i)
                    qq[g0 + i] = amax > 0 ? (float) std::nearbyint(qq[g0 + i] * (127.0f / amax)) * (amax / 127.0f) : 0.0f;
            }
            ref_attn(qq.data(), kd, vd, visible, wq);
        };
        std::vector<double> w8((size_t) NH * HD), w8q((size_t) NH * HD);
        ref8(&q[(size_t) (TP - 1) * NH * HD], p0 + TP, w8.data(), w8q.data());
        basalt::kernels::gqa_decode_attn(d_q + (size_t) (TP - 1) * NH * HD, nullptr, nullptr, NH, NKV, p0 + TP - 1, 1, d_scr,
                                         max_cells, d_out, nullptr, nullptr, q8);
        std::vector<float> g8((size_t) NH * HD);
        ck(cudaMemcpy(g8.data(), d_out, g8.size() * 4, cudaMemcpyDeviceToHost), "copy");
        // The aligned vector load and unaligned scalar load must give the
        // same rows, including a partially filled second query tile.
        float* shifted = dev<float>(8 * NH * HD + 1);
        for (int rows : {5, 6, 7, 8}) {
            const float* aligned = d_q + (size_t) (TP - rows) * NH * HD;
            const size_t n = (size_t) rows * NH * HD;
            ck(cudaMemcpy(shifted + 1, aligned, n * sizeof(float), cudaMemcpyDeviceToDevice), "shift query");
            std::vector<float> a(n), b(n);
            auto run = [&](const float* input, std::vector<float>& output) {
                basalt::kernels::gqa_decode_attn(input, nullptr, nullptr, NH, NKV, p0 + TP - rows, rows, d_scr,
                                                 max_cells, d_out, nullptr, nullptr, q8);
                ck(cudaMemcpy(output.data(), d_out, n * sizeof(float), cudaMemcpyDeviceToHost), "query staging");
            };
            run(aligned, a);
            run(shifted + 1, b);
            if (std::memcmp(a.data(), b.data(), n * sizeof(float)) != 0 ||
                std::memcmp(a.data() + n - g8.size(), g8.data(), g8.size() * sizeof(float)) != 0) {
                std::printf("int8 cache: query staging differs at %d rows\n", rows);
                ++fails;
            }
        }
        cudaFree(shifted);
        Err e8;
        for (int j = 0; j < NH * HD; ++j) e8.add(g8[(size_t) j], w8[(size_t) j]);
        std::printf("int8 cache: decode max abs %.3g rel %.3g vs double on the dequantized cells\n", e8.abs, e8.rel);
        // decode reads code x scale in fp32, the reference its fp16 rounding
        if (e8.abs > 1e-3) ++fails;

        // prompt chunks at the end of the L cells: 300 rows (narrow: 4-warp blocks), the same with split scratch (the
        // cells split over more blocks and merged), and 2048 rows (8-warp blocks), each at rows on and around the block
        // and key-tile edges
        const int TB = 2048;
        std::vector<float> qb((size_t) TB * NH * HD);
        for (auto& x : qb) x = 2.0f * nd(rng);
        float *d_qb = dev<float>(qb.size()), *d_ob = dev<float>(qb.size());
        ck(cudaMemcpy(d_qb, qb.data(), qb.size() * 4, cudaMemcpyHostToDevice), "copy");
        const size_t split_floats = basalt::kernels::gqa_prompt_split_floats(TP, NH, 8);
        float* d_split = dev<float>(split_floats);
        for (int cfg = 0; cfg < 3; ++cfg) {
            const int T = cfg < 2 ? TP : TB;
            const int64_t pp = L - T;
            const float* qh = cfg < 2 ? q.data() : qb.data();
            basalt::kernels::gqa_prompt_attn(cfg < 2 ? d_q : d_qb, nullptr, nullptr, NH, NKV, pp, T, d_ob, nullptr, q8,
                                             cfg == 1 ? d_split : nullptr, cfg == 1 ? split_floats : 0);
            std::vector<float> po((size_t) T * NH * HD);
            ck(cudaMemcpy(po.data(), d_ob, po.size() * 4, cudaMemcpyDeviceToHost), "copy");
            Err p8, p8q;
            for (const int r : {0, 1, 57, 63, 64, 65, 127, 128, 255, T - 2, T - 1, 1000, 2047}) {
                if (r >= T) continue;
                ref8(&qh[(size_t) r * NH * HD], pp + r + 1, w8.data(), w8q.data());
                for (int j = 0; j < NH * HD; ++j) {
                    p8.add(po[(size_t) r * NH * HD + j], w8[(size_t) j]);
                    p8q.add(po[(size_t) r * NH * HD + j], w8q[(size_t) j]);
                }
            }
            static const char* what[3] = {"300 rows", "300 rows split", "2048 rows"};
            std::printf("int8 cache: prompt %s max abs %.3g (%.3g against int8-rounded queries) vs double on the dequantized "
                        "cells\n", what[cfg], p8.abs, p8q.abs);
            // the prompt's QK reads int8 queries; its P V rounds each probability times its cell's scale to u8 per row per
            // 64-cell tile (half a step of 1/255 of the tile's largest product each), summed exactly in int32
            if (p8q.abs > 2e-2 || p8.abs > 3e-2) ++fails;
        }
        // Extending the prompt across a key tile must not change the rows whose causal mask hid the new cells.
        std::vector<float> all((size_t) TP * NH * HD), prefix(all.size());
        basalt::kernels::gqa_prompt_attn(d_q, nullptr, nullptr, NH, NKV, 0, TP, d_ob, nullptr, q8);
        ck(cudaMemcpy(all.data(), d_ob, all.size() * sizeof(float), cudaMemcpyDeviceToHost), "full prompt");
        for (int n : {1, 15, 16, 17, 63, 64, 65, 127, 128, 129, 255, 256, 257}) {
            const size_t bytes = (size_t) n * NH * HD * sizeof(float);
            basalt::kernels::gqa_prompt_attn(d_q, nullptr, nullptr, NH, NKV, 0, n, d_ob, nullptr, q8);
            ck(cudaMemcpy(prefix.data(), d_ob, bytes, cudaMemcpyDeviceToHost), "prompt prefix");
            if (std::memcmp(prefix.data(), all.data(), bytes) != 0) {
                std::printf("int8 cache: the first %d prompt rows differ in a longer call\n", n);
                ++fails;
            }
        }
        cudaFree(d_qb);
        cudaFree(d_ob);
        cudaFree(d_split);
    }

    // ---- NVFP4 cache: the same cells as codes and per-16 scales (the write rule), the decode kernel against the reference
    // on the decoded cells, a row's bits the same at every window width and beside another window in one launch; a prompt
    // chunk through the int8 copy (kv4_to_int8) and the int8 kernel
    {
        const size_t n = (size_t) max_cells * NKV * HD;
        std::vector<uint8_t> c4[2], s4[2];
        std::vector<uint16_t> d4[2];
        for (int t = 0; t < 2; ++t) {
            std::vector<float> x(n);
            for (size_t i = 0; i < n; ++i) x[i] = h2f((t ? vc : kc)[i]);
            quant4(x, c4[t], s4[t], d4[t]);
        }
        const basalt::kernels::KvInt8 f4 = alloc4(n);
        ck(cudaMemcpy(f4.k, c4[0].data(), n / 2, cudaMemcpyHostToDevice), "copy");
        ck(cudaMemcpy(f4.v, c4[1].data(), n / 2, cudaMemcpyHostToDevice), "copy");
        ck(cudaMemcpy(f4.ks, s4[0].data(), n / 16, cudaMemcpyHostToDevice), "copy");
        ck(cudaMemcpy(f4.vs, s4[1].data(), n / 16, cudaMemcpyHostToDevice), "copy");
        std::vector<double> w4((size_t) NH * HD);
        ref_attn(&q[(size_t) (TP - 1) * NH * HD], d4[0], d4[1], p0 + TP, w4.data());
        std::vector<float> one((size_t) NH * HD), win((size_t) TW * NH * HD);
        bool same = true;
        Err e4;
        for (int T = 1; T <= TW; ++T) {
            basalt::kernels::gqa_decode_attn(d_q + (size_t) (TP - T) * NH * HD, nullptr, nullptr, NH, NKV, p0 + TP - T, T, d_scr,
                                             max_cells, d_out, nullptr, nullptr, f4);
            ck(cudaMemcpy(win.data(), d_out, (size_t) T * NH * HD * 4, cudaMemcpyDeviceToHost), "copy");
            const float* last = &win[(size_t) (T - 1) * NH * HD];
            if (T == 1) {
                std::memcpy(one.data(), last, one.size() * 4);
                for (int j = 0; j < NH * HD; ++j) e4.add(one[(size_t) j], w4[(size_t) j]);
            } else if (std::memcmp(one.data(), last, one.size() * 4) != 0) {
                same = false;
            }
        }
        std::printf("nvfp4 cache: decode max abs %.3g rel %.3g vs double on the decoded cells; the last row bitwise equal across "
                    "widths 1-%d: %s\n", e4.abs, e4.rel, TW, same ? "yes" : "NO");
        if (e4.abs > 1e-3 || !same) ++fails;
        {
            const int TA = 5, TB = 7;
            std::vector<float> solo((size_t) (TA + TB) * NH * HD), seg(solo.size());
            basalt::kernels::gqa_decode_attn(d_q, nullptr, nullptr, NH, NKV, 1000, TA, d_scr, max_cells, d_out, nullptr, nullptr, f4);
            ck(cudaMemcpy(solo.data(), d_out, (size_t) TA * NH * HD * 4, cudaMemcpyDeviceToHost), "copy");
            basalt::kernels::gqa_decode_attn(d_q + (size_t) TA * NH * HD, nullptr, nullptr, NH, NKV, 2500, TB, d_scr, max_cells, d_out,
                                             nullptr, nullptr, f4);
            ck(cudaMemcpy(solo.data() + (size_t) TA * NH * HD, d_out, (size_t) TB * NH * HD * 4, cudaMemcpyDeviceToHost), "copy");
            basalt::kernels::GqaSeg sg[2];
            sg[0].T = TA;
            sg[0].pos0 = 1000;
            sg[0].q8 = f4;
            sg[1] = sg[0];
            sg[1].T = TB;
            sg[1].pos0 = 2500;
            basalt::kernels::gqa_decode_attn_segs(d_q, NH, NKV, sg, 2, d_scr, max_cells, d_out, nullptr);
            ck(cudaMemcpy(seg.data(), d_out, seg.size() * 4, cudaMemcpyDeviceToHost), "copy");
            const bool same_seg = std::memcmp(solo.data(), seg.data(), seg.size() * 4) == 0;
            std::printf("nvfp4 cache: windows of %d and %d rows in one launch bitwise their own launches: %s\n", TA, TB,
                        same_seg ? "yes" : "NO");
            if (!same_seg) ++fails;
            const int G = NH / NKV;
            const bool ntl4_policy_ok =
                basalt::kernels::gqa_decode_segs_dev_ntl(17, 16, 65536, true, true) == 1 &&
                basalt::kernels::gqa_decode_segs_dev_ntl(12, 8, 65536, true, true) == 1 &&
                basalt::kernels::gqa_decode_segs_dev_ntl(10, 7, 65536, true, true) == 1 &&
                basalt::kernels::gqa_decode_segs_dev_ntl(5, 3, 65536, true, true) == 1 &&
                basalt::kernels::gqa_decode_segs_dev_ntl(7, 4, 65536, true, true) == 2 &&
                basalt::kernels::gqa_decode_segs_dev_ntl(8, 4, 65536, true, true) == 2 &&
                basalt::kernels::gqa_decode_segs_dev_ntl(24, 12, 65536, true, true) == 2 &&
                basalt::kernels::gqa_decode_segs_dev_ntl(8, 4, 8160, true, true) == 1 &&
                basalt::kernels::gqa_decode_segs_dev_ntl(8, 4, 8161, true, true) == 2;
            if (!ntl4_policy_ok) {
                std::printf("nvfp4 cache: gqa_decode_segs_dev_ntl policy mismatch\n");
                ++fails;
            }
            // Aligned vs unaligned (4-byte offset) query staging across NTL=1 and NTL=2, including partial tiles
            {
                float* shifted = dev<float>(16 * NH * HD + 1);
                bool same_q4 = true;
                for (int nrows : {1, 5, 6, 7, 8, 16}) {
                    const float* aligned = d_q + (size_t) (TP - nrows) * NH * HD;
                    const size_t nf = (size_t) nrows * NH * HD;
                    ck(cudaMemcpy(shifted + 1, aligned, nf * sizeof(float), cudaMemcpyDeviceToDevice), "shift nvfp4 q");
                    std::vector<float> a(nf), b(nf);
                    basalt::kernels::gqa_decode_attn(aligned, nullptr, nullptr, NH, NKV, p0 + TP - nrows, nrows, d_scr, max_cells,
                                                     d_out, nullptr, nullptr, f4);
                    ck(cudaMemcpy(a.data(), d_out, nf * sizeof(float), cudaMemcpyDeviceToHost), "nvfp4 q aligned");
                    basalt::kernels::gqa_decode_attn(shifted + 1, nullptr, nullptr, NH, NKV, p0 + TP - nrows, nrows, d_scr, max_cells,
                                                     d_out, nullptr, nullptr, f4);
                    ck(cudaMemcpy(b.data(), d_out, nf * sizeof(float), cudaMemcpyDeviceToHost), "nvfp4 q shifted");
                    if (std::memcmp(a.data(), b.data(), nf * sizeof(float)) != 0 ||
                        std::memcmp(a.data() + nf - one.size(), one.data(), one.size() * sizeof(float)) != 0)
                        same_q4 = false;
                }
                std::printf("nvfp4 cache: unaligned query staging bitwise aligned across 1-16 rows: %s\n",
                            same_q4 ? "yes" : "NO");
                if (!same_q4) ++fails;
                cudaFree(shifted);
            }
            // Tree-verify attention mask with NVFP4 across NTL=1 and NTL=2
            {
                std::vector<uint32_t> masks(32);
                masks[0] = 1;
                for (int t = 1; t < 32; ++t) masks[t] = masks[(t - 1) / 2] | (1u << t);
                uint32_t* d_masks = dev<uint32_t>(masks.size());
                ck(cudaMemcpy(d_masks, masks.data(), masks.size() * sizeof(uint32_t), cudaMemcpyHostToDevice), "nvfp4 tree masks");
                Err tree4;
                std::vector<double> ref4((size_t) NH * HD);
                for (int T : {2, 8, 16, 32}) {
                    basalt::kernels::gqa_decode_attn(d_q, nullptr, nullptr, NH, NKV, p0, T, d_scr, max_cells, d_out,
                                                     nullptr, nullptr, f4, nullptr, nullptr, {}, d_masks);
                    ck(cudaMemcpy(got.data(), d_out, (size_t) T * NH * HD * sizeof(float), cudaMemcpyDeviceToHost), "nvfp4 tree out");
                    for (int t = 0; t < T; ++t) {
                        ref_attn(&q[(size_t) t * NH * HD], d4[0], d4[1], p0 + t + 1, ref4.data(), masks[t], p0);
                        for (int j = 0; j < NH * HD; ++j) tree4.add(got[(size_t) t * NH * HD + j], ref4[(size_t) j]);
                    }
                }
                std::printf("nvfp4 cache: tree attention max abs %.3g rel %.3g vs double\n", tree4.abs, tree4.rel);
                if (tree4.abs > 1e-3) ++fails;
                cudaFree(d_masks);
            }
            // Distinct second NVFP4 cache + kv_stride > 1 so graph replay exercises distinct KV buffers and strided kv tables
            const basalt::kernels::KvInt8 f4b = alloc4(n);
            ck(cudaMemcpy(f4b.k, c4[1].data(), n / 2, cudaMemcpyHostToDevice), "copy f4b k");
            ck(cudaMemcpy(f4b.v, c4[0].data(), n / 2, cudaMemcpyHostToDevice), "copy f4b v");
            ck(cudaMemcpy(f4b.ks, s4[1].data(), n / 16, cudaMemcpyHostToDevice), "copy f4b ks");
            ck(cudaMemcpy(f4b.vs, s4[0].data(), n / 16, cudaMemcpyHostToDevice), "copy f4b vs");
            std::vector<float> solo_distinct((size_t) (TA + TB) * NH * HD);
            basalt::kernels::gqa_decode_attn(d_q, nullptr, nullptr, NH, NKV, 1000, TA, d_scr, max_cells, d_out, nullptr, nullptr, f4);
            ck(cudaMemcpy(solo_distinct.data(), d_out, (size_t) TA * NH * HD * 4, cudaMemcpyDeviceToHost), "copy solo0");
            basalt::kernels::gqa_decode_attn(d_q + (size_t) TA * NH * HD, nullptr, nullptr, NH, NKV, 2500, TB, d_scr, max_cells, d_out,
                                             nullptr, nullptr, f4b);
            ck(cudaMemcpy(solo_distinct.data() + (size_t) TA * NH * HD, d_out, (size_t) TB * NH * HD * 4, cudaMemcpyDeviceToHost),
               "copy solo1");
            const int stride4 = 3, layer4 = 1;
            std::vector<basalt::kernels::AttnSegKv> hkv((size_t) 2 * stride4);
            hkv[(size_t) 0 * stride4 + layer4] = {nullptr, nullptr, f4, {}};
            hkv[(size_t) 1 * stride4 + layer4] = {nullptr, nullptr, f4b, {}};
            basalt::kernels::AttnBatchMeta* d_meta = nullptr;
            basalt::kernels::AttnSegKv* d_kv = nullptr;
            ck(cudaMalloc(&d_meta, sizeof(basalt::kernels::AttnBatchMeta)), "malloc meta");
            ck(cudaMalloc(&d_kv, hkv.size() * sizeof(basalt::kernels::AttnSegKv)), "malloc kv");
            ck(cudaMemcpy(d_kv, hkv.data(), hkv.size() * sizeof(basalt::kernels::AttnSegKv), cudaMemcpyHostToDevice), "copy kv");
            for (int ntl : {1, 2}) {
                const int R = 16 * ntl;
                basalt::kernels::AttnBatchMeta hmeta{};
                hmeta.n = 2;
                hmeta.row0[1] = TA;
                hmeta.row0[2] = TA + TB;
                hmeta.tile0[1] = (TA * G + R - 1) / R;
                hmeta.tile0[2] = hmeta.tile0[1] + (TB * G + R - 1) / R;
                hmeta.pos0[0] = 1000;
                hmeta.pos0[1] = 2500;
                ck(cudaMemcpy(d_meta, &hmeta, sizeof hmeta, cudaMemcpyHostToDevice), "copy meta");
                ck(cudaMemset(d_out, 0x7f, solo_distinct.size() * 4), "poison dev out");
                std::vector<float> seg_dev(solo_distinct.size());
                basalt::kernels::gqa_decode_attn_segs_dev(d_q, NH, NKV, TA + TB, hmeta.tile0[2], d_meta, d_kv + layer4, stride4,
                                                          true, true, d_scr, max_cells, d_out, nullptr, nullptr, nullptr, ntl);
                ck(cudaMemcpy(seg_dev.data(), d_out, seg_dev.size() * 4, cudaMemcpyDeviceToHost), "copy dev");
                const bool same_dev = std::memcmp(solo_distinct.data(), seg_dev.data(), seg_dev.size() * 4) == 0;
                std::printf("nvfp4 cache: gqa_decode_attn_segs_dev (ntl=%d, stride=%d) bitwise solo launches: %s\n", ntl,
                            stride4, same_dev ? "yes" : "NO");
                if (!same_dev) ++fails;
                // Graph capture + swapped-segment & swapped-KV replay for NVFP4 at both NTL=1 and NTL=2
                ck(cudaDeviceSynchronize(), "sync before nvfp4 capture");
                cudaStream_t cap_st = nullptr;
                ck(cudaStreamCreateWithFlags(&cap_st, cudaStreamNonBlocking), "create nvfp4 cap stream");
                cudaGraph_t gr = nullptr;
                cudaGraphExec_t ge = nullptr;
                ck(cudaStreamBeginCapture(cap_st, cudaStreamCaptureModeRelaxed), "begin nvfp4 capture");
                basalt::kernels::gqa_decode_attn_segs_dev(d_q, NH, NKV, TA + TB, hmeta.tile0[2], d_meta, d_kv + layer4, stride4,
                                                          true, true, d_scr, max_cells, d_out, cap_st, nullptr, nullptr, ntl);
                ck(cudaStreamEndCapture(cap_st, &gr), "end nvfp4 capture");
                ck(cudaGraphInstantiate(&ge, gr, 0), "instantiate nvfp4 graph");
                cudaGraphDestroy(gr);
                basalt::kernels::AttnBatchMeta hswap{};
                hswap.n = 2;
                hswap.row0[1] = TB;
                hswap.row0[2] = TB + TA;
                hswap.tile0[1] = (TB * G + R - 1) / R;
                hswap.tile0[2] = hswap.tile0[1] + (TA * G + R - 1) / R;
                hswap.pos0[0] = 2500;
                hswap.pos0[1] = 1000;
                std::vector<basalt::kernels::AttnSegKv> hkv_swap((size_t) 2 * stride4);
                hkv_swap[(size_t) 0 * stride4 + layer4] = {nullptr, nullptr, f4b, {}};
                hkv_swap[(size_t) 1 * stride4 + layer4] = {nullptr, nullptr, f4, {}};
                ck(cudaMemcpyAsync(d_meta, &hswap, sizeof hswap, cudaMemcpyHostToDevice, cap_st), "copy nvfp4 swap meta");
                ck(cudaMemcpyAsync(d_kv, hkv_swap.data(), hkv_swap.size() * sizeof(basalt::kernels::AttnSegKv),
                                   cudaMemcpyHostToDevice, cap_st),
                   "copy nvfp4 swap kv");
                ck(cudaMemsetAsync(d_out, 0x7f, solo_distinct.size() * 4, cap_st), "poison nvfp4 swap out");
                ck(cudaGraphLaunch(ge, cap_st), "launch nvfp4 graph");
                ck(cudaStreamSynchronize(cap_st), "sync nvfp4 graph");
                std::vector<float> swap_got(solo_distinct.size()), swap_ref(solo_distinct.size());
                ck(cudaMemcpy(swap_got.data(), d_out, swap_got.size() * 4, cudaMemcpyDeviceToHost), "copy nvfp4 swap got");
                basalt::kernels::gqa_decode_attn(d_q, nullptr, nullptr, NH, NKV, 2500, TB, d_scr, max_cells, d_out, nullptr, nullptr, f4b);
                ck(cudaMemcpy(swap_ref.data(), d_out, (size_t) TB * NH * HD * 4, cudaMemcpyDeviceToHost), "copy nvfp4 swap ref0");
                basalt::kernels::gqa_decode_attn(d_q + (size_t) TB * NH * HD, nullptr, nullptr, NH, NKV, 1000, TA, d_scr, max_cells,
                                                 d_out, nullptr, nullptr, f4);
                ck(cudaMemcpy(swap_ref.data() + (size_t) TB * NH * HD, d_out, (size_t) TA * NH * HD * 4, cudaMemcpyDeviceToHost),
                   "copy nvfp4 swap ref1");
                const bool same_swap = std::memcmp(swap_ref.data(), swap_got.data(), swap_ref.size() * 4) == 0;
                std::printf("nvfp4 cache: gqa_decode_attn_segs_dev (ntl=%d) captured graph replay (distinct KV) bitwise solo: %s\n",
                            ntl, same_swap ? "yes" : "NO");
                if (!same_swap) ++fails;
                cudaGraphExecDestroy(ge);
                cudaStreamDestroy(cap_st);
                ck(cudaMemcpy(d_kv, hkv.data(), hkv.size() * sizeof(basalt::kernels::AttnSegKv), cudaMemcpyHostToDevice), "restore kv");
            }
            free4(f4b);
            cudaFree(d_meta);
            cudaFree(d_kv);
        }
        {
            basalt::kernels::KvInt8 c8;
            ck(cudaMalloc(&c8.k, n), "malloc");
            ck(cudaMalloc(&c8.v, n), "malloc");
            ck(cudaMalloc(&c8.ks, n / 64 * 2), "malloc");
            ck(cudaMalloc(&c8.vs, n / 64 * 2), "malloc");
            basalt::kernels::kv4_to_int8(f4, c8, L, NKV, nullptr);
            basalt::kernels::gqa_prompt_attn(d_q, nullptr, nullptr, NH, NKV, p0, TP, d_out, nullptr, c8);
            std::vector<float> po(q.size());
            ck(cudaMemcpy(po.data(), d_out, po.size() * 4, cudaMemcpyDeviceToHost), "copy");
            Err p4;
            std::vector<double> wr((size_t) NH * HD);
            for (const int r : {0, 1, 57, 63, 64, 65, 127, 128, 255, TP - 2, TP - 1}) {
                ref_attn(&q[(size_t) r * NH * HD], d4[0], d4[1], p0 + r + 1, wr.data());
                for (int j = 0; j < NH * HD; ++j) p4.add(po[(size_t) r * NH * HD + j], wr[(size_t) j]);
            }
            std::printf("nvfp4 cache: prompt 300 rows through the int8 copy max abs %.3g rel %.3g vs double on the decoded cells\n",
                        p4.abs, p4.rel);
            // the int8 prompt kernel's own rounding (int8 queries, u8 probabilities) on top of the copy's int8 rounding
            if (p4.abs > 3e-2) ++fails;
            cudaFree(c8.k); cudaFree(c8.v); cudaFree(c8.ks); cudaFree(c8.vs);
        }
        free4(f4);
    }

    // ---- microbench: one decode row at 3000 cells, and the 300-row chunk
    cudaEvent_t a, b;
    cudaEventCreate(&a);
    cudaEventCreate(&b);
    const int reps = 50;
    cudaEventRecord(a);
    for (int i = 0; i < reps; ++i)
        basalt::kernels::gqa_decode_attn(d_q, d_kc, d_vc, NH, NKV, L - 1, 1, d_scr, max_cells, d_out, nullptr);
    cudaEventRecord(b);
    cudaEventSynchronize(b);
    float ms = 0;
    cudaEventElapsedTime(&ms, a, b);
    const double us_dec = 1000.0 * ms / reps, bytes = (double) L * NKV * HD * 2 * 2;
    cudaEventRecord(a);
    for (int i = 0; i < 10; ++i) basalt::kernels::gqa_prompt_attn(d_q, d_kc, d_vc, NH, NKV, p0, TP, d_out, nullptr);
    cudaEventRecord(b);
    cudaEventSynchronize(b);
    cudaEventElapsedTime(&ms, a, b);
    const double us_pr = 1000.0 * ms / 10;
    double flops = 0;
    for (int t = 0; t < TP; ++t) flops += 4.0 * NH * HD * (double) (p0 + t + 1);
    std::printf("bench: decode 1 row x %lld cells %.1f us (%.0f GB/s of K/V); prompt %d rows %.1f us (%.1f TFLOP/s)\n",
                (long long) L, us_dec, bytes / us_dec / 1e3, TP, us_pr, flops / us_pr / 1e6);
    if (argc > 1 && std::strcmp(argv[1], "--bench") == 0) {   // a 2048-row chunk at the end of 4K and 16K caches, fp16 and int8
        for (const int64_t cells : {4096, 16384}) {
            const int64_t T2 = 2048, pp = cells - T2;
            uint16_t* bk = dev<uint16_t>((size_t) cells * NKV * HD);
            uint16_t* bv = dev<uint16_t>((size_t) cells * NKV * HD);
            float* bq = dev<float>((size_t) T2 * NH * HD);
            float* bo = dev<float>((size_t) T2 * NH * HD);
            basalt::kernels::KvInt8 b8;
            cudaMalloc(&b8.k, (size_t) cells * NKV * HD);
            cudaMalloc(&b8.v, (size_t) cells * NKV * HD);
            cudaMalloc(&b8.ks, (size_t) cells * NKV * HD / 64 * 2);
            cudaMalloc(&b8.vs, (size_t) cells * NKV * HD / 64 * 2);
            cudaMemset(bk, 0x2A, (size_t) cells * NKV * HD * 2);
            cudaMemset(bv, 0x2A, (size_t) cells * NKV * HD * 2);
            cudaMemset(bq, 0x3C, (size_t) T2 * NH * HD * 4);
            cudaMemset(b8.k, 0x11, (size_t) cells * NKV * HD);
            cudaMemset(b8.v, 0x11, (size_t) cells * NKV * HD);
            cudaMemset(b8.ks, 0x20, (size_t) cells * NKV * HD / 64 * 2);
            cudaMemset(b8.vs, 0x20, (size_t) cells * NKV * HD / 64 * 2);
            double fl = 0;
            for (int64_t t = 0; t < T2; ++t) fl += 4.0 * NH * HD * (double) (pp + t + 1);
            // fp16, int8, int8 with scratch for three key splits
            const size_t sf = basalt::kernels::gqa_prompt_split_floats(T2, NH, 3);
            float* bs = dev<float>(sf);
            for (int run = 0; run < 3; ++run) {
                const basalt::kernels::KvInt8 kv = run ? b8 : basalt::kernels::KvInt8{};
                float* scr = run == 2 ? bs : nullptr;
                basalt::kernels::gqa_prompt_attn(bq, bk, bv, NH, NKV, pp, T2, bo, nullptr, kv, scr, sf);
                cudaEventRecord(a);
                for (int i = 0; i < 5; ++i) basalt::kernels::gqa_prompt_attn(bq, bk, bv, NH, NKV, pp, T2, bo, nullptr, kv, scr, sf);
                cudaEventRecord(b);
                cudaEventSynchronize(b);
                cudaEventElapsedTime(&ms, a, b);
                std::printf("bench: prompt chunk 2048 rows at %lld cells, %s cache: %.2f ms (%.1f TFLOP/s)\n", (long long) cells,
                            run == 0 ? "fp16" : run == 1 ? "int8" : "int8 split scratch", ms / 5, fl / (ms / 5) / 1e9);
            }
            cudaFree(bs);
            cudaFree(bk); cudaFree(bv); cudaFree(bq); cudaFree(bo); cudaFree(b8.k); cudaFree(b8.v); cudaFree(b8.ks); cudaFree(b8.vs);
        }
    }
    nvfp4_to_int8_checks(fails, argc, argv);
    nvfp4_decode_extra_checks(fails);
    decode_frozen_checks(fails);
    std::printf("%s\n", fails ? "FAIL" : "PASS");
    return fails ? 1 : 0;
}
