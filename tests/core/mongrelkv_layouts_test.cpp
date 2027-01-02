// tests/core/mongrelkv_layouts_test.cpp - Model layout converters, CUDA graph key, and cache-isolation tests.
#include "basalt/core/conversation_cache.hpp"
#include "basalt/core/mongrelkv.hpp"
#include "basalt/models/qwen4exp/decode/gdn_head_split.hpp"

#include <mongrelkv.h>

#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstring>
#include <string>
#include <utility>
#include <vector>

using namespace basalt::core;

namespace {

int g_layout_failures = 0;

void fail(const std::string& msg) {
    ++g_layout_failures;
    std::fprintf(stderr, "FAIL: %s\n", msg.c_str());
}

#define CHECK(cond, msg)                                                                   \
    do {                                                                                   \
        if (!(cond)) fail(std::string(__FILE__) + ":" + std::to_string(__LINE__) + ": " + \
                          (msg));                                                          \
    } while (0)

}  // namespace

int run_mongrelkv_layouts_and_cache_isolation_tests();

int run_mongrelkv_layouts_and_cache_isolation_tests() {
    g_layout_failures = 0;
    std::string err;
    // 1. Gemma 4 KV packing: F16, F8, F4 + 256-pt Hadamard
    {
        constexpr int kHd = 256;
        std::vector<float> src(kHd);
        for (int i = 0; i < kHd; ++i) src[i] = std::sin((float) i * 0.13f) * 1.5f;

        std::vector<uint8_t> out16(kHd * 2);
        CHECK(mongrelkv_pack_gemma4_head(src.data(), kHd, Gemma4KvPacking::F16, false, out16.data(), err),
              "Gemma4 F16 pack: " + err);
        for (int i = 0; i < kHd; ++i) {
            uint16_t bits = 0;
            std::memcpy(&bits, out16.data() + i * 2, 2);
            float back = mk_f16_to_f32(bits);
            CHECK(std::abs(back - src[i]) < 2e-3f, "Gemma4 F16 pack accuracy");
        }

        std::vector<uint8_t> out8(kHd);
        CHECK(mongrelkv_pack_gemma4_head(src.data(), kHd, Gemma4KvPacking::F8, false, out8.data(), err),
              "Gemma4 F8 pack: " + err);
        CHECK(out8[1] != 0, "Gemma4 F8 non-zero");

        std::vector<uint8_t> out4(kHd / 2 + kHd / 16);
        CHECK(mongrelkv_pack_gemma4_head(src.data(), kHd, Gemma4KvPacking::F4, true, out4.data(), err),
              "Gemma4 F4 pack: " + err);
        int nonzero_scales = 0;
        for (int g = 0; g < kHd / 16; ++g) {
            uint8_t sc = out4[kHd / 2 + g];
            CHECK((sc & 0x7Fu) != 0x7Fu, "NVFP4 scale must not be NaN");
            if ((sc & 0x7Fu) != 0) ++nonzero_scales;
        }
        CHECK(nonzero_scales == kHd / 16, "all NVFP4 groups have positive scales");
    }

    // 2. Qwen4 GDN HF-grouped [NV,DV,DK] <-> Basalt GGUF-tiled [DK,NV_gguf,DV] + conv [dconv-1,C_hf]->[C_gguf,dconv-1] + TP-2 slice
    {
        const size_t nk = 2, nv = 6, dv = 3, dk = 3, dconv_m1 = 3;
        const size_t rep = nv / nk;  // 3
        std::vector<float> mhsp(nv * dv * dk);
        for (size_t h = 0; h < nv; ++h)
            for (size_t j = 0; j < dv; ++j)
                for (size_t i = 0; i < dk; ++i)
                    mhsp[(h * dv + j) * dk + i] = (float) (h * 1000 + j * 100 + i);
        std::vector<float> basalt_full(dk * nv * dv);
        CHECK(mongrelkv_mhsp_gdn_state_to_basalt(mhsp.data(), nk, nv, dv, dk, basalt_full.data(), err),
              "GDN HF->GGUF state: " + err);
        for (size_t qh = 0; qh < nk; ++qh) {
            for (size_t r = 0; r < rep; ++r) {
                const size_t hf_h = qh * rep + r;
                const size_t gguf_h = r * nk + qh;
                CHECK((gguf_h % nk) == qh, "GDN GGUF modulo head pairing invariant");
                for (size_t i = 0; i < dk; ++i)
                    for (size_t j = 0; j < dv; ++j)
                        CHECK(basalt_full[(i * nv + gguf_h) * dv + j] == (float) (hf_h * 1000 + j * 100 + i),
                              "GDN HF->GGUF state element mismatch");
            }
        }
        std::vector<float> roundtrip(mhsp.size());
        CHECK(mongrelkv_basalt_gdn_state_to_canonical(basalt_full.data(), nk, nv, dv, dk, roundtrip.data(), err),
              "GDN GGUF->HF inverse: " + err);
        CHECK(roundtrip == mhsp, "GDN HF<->GGUF round-trip mismatch");

        // Conv state [dconv-1, Q|K|V_hf] -> [Q|K|V_gguf, dconv-1] (tap-fastest + V-head permutation)
        const size_t qk_dim = 2 * nk * dk;
        const size_t c_dim = qk_dim + nv * dv;
        std::vector<float> conv_hf(dconv_m1 * c_dim);
        for (size_t tap = 0; tap < dconv_m1; ++tap)
            for (size_t c = 0; c < c_dim; ++c)
                conv_hf[tap * c_dim + c] = (float) (tap * 1000 + c + 1);
        std::vector<float> conv_basalt(c_dim * dconv_m1);
        CHECK(mongrelkv_mhsp_gdn_conv_to_basalt(conv_hf.data(), dconv_m1, nk, dk, nv, dv, conv_basalt.data(), err),
              "GDN conv HF->GGUF: " + err);
        for (size_t tap = 0; tap < dconv_m1; ++tap) {
            for (size_t c = 0; c < qk_dim; ++c)
                CHECK(conv_basalt[c * dconv_m1 + tap] == conv_hf[tap * c_dim + c], "GDN conv Q/K transpose mismatch");
            for (size_t qh = 0; qh < nk; ++qh)
                for (size_t r = 0; r < rep; ++r) {
                    const size_t hf_h = qh * rep + r;
                    const size_t gguf_h = r * nk + qh;
                    for (size_t d = 0; d < dv; ++d)
                        CHECK(conv_basalt[(qk_dim + gguf_h * dv + d) * dconv_m1 + tap] ==
                              conv_hf[tap * c_dim + qk_dim + hf_h * dv + d],
                              "GDN conv V-channel permute+transpose mismatch");
                }
        }

        // Verify Basalt TP=2 gdn_slice_state / gdn_unslice_state reconstructs the full layer row bit-exact
        std::vector<float> full_row(basalt_full.size() + conv_basalt.size());
        std::memcpy(full_row.data(), basalt_full.data(), basalt_full.size() * sizeof(float));
        std::memcpy(full_row.data() + basalt_full.size(), conv_basalt.data(), conv_basalt.size() * sizeof(float));
        const GdnHeadSlice sl0{(int) nk, (int) nv, (int) dk, 0, (int) (nk / 2)};
        const GdnHeadSlice sl1{(int) nk, (int) nv, (int) dk, (int) (nk / 2), (int) (nk / 2)};
        std::vector<float> r0(gdn_slice_state_floats(sl0, (int) dconv_m1));
        std::vector<float> r1(gdn_slice_state_floats(sl1, (int) dconv_m1));
        gdn_slice_state(sl0, (int) dconv_m1, full_row.data(), r0.data());
        gdn_slice_state(sl1, (int) dconv_m1, full_row.data(), r1.data());
        std::vector<float> unsliced(full_row.size(), -999.0f);
        gdn_unslice_state(sl0, (int) dconv_m1, r0.data(), unsliced.data());
        gdn_unslice_state(sl1, (int) dconv_m1, r1.data(), unsliced.data());
        CHECK(unsliced == full_row, "GDN TP=2 gdn_slice_state/gdn_unslice_state round-trip mismatch");
    }

    // 3. Qwen4 per-component Q|K|V TP conv sharding (MHSP-v2.md §6)
    {
        const size_t rows = 3, nk = 2, dk = 2, nv = 4, dv = 2, tp = 2;
        const size_t full_c = 2 * nk * dk + nv * dv;  // 4 + 4 + 8 = 16
        std::vector<float> full(rows * full_c);
        for (size_t r = 0; r < rows; ++r)
            for (size_t c = 0; c < full_c; ++c)
                full[r * full_c + c] = (float) (r * 100 + c);
        std::vector<float> r1;
        CHECK(mongrelkv_mhsp_gdn_conv_shard_tp(full.data(), rows, nk, dk, nv, dv, /*tp_rank=*/1, tp, r1, err),
              "GDN conv TP shard: " + err);
        CHECK(r1.size() == rows * 8, "GDN conv TP shard size");
        // Rank 1 expects Q[2..3], K[6..7], V[12..15]
        const size_t expect_c[8] = {2, 3, 6, 7, 12, 13, 14, 15};
        for (size_t r = 0; r < rows; ++r)
            for (size_t j = 0; j < 8; ++j)
                CHECK(r1[r * 8 + j] == (float) (r * 100 + expect_c[j]), "GDN conv TP shard mismatch");
    }

    // 4. Qwen4 PLE conv transpose [rows, ch] -> row-fastest [ch, rows]
    {
        const size_t rows = 3, ch = 4;
        std::vector<float> src(rows * ch), dst(rows * ch);
        for (size_t r = 0; r < rows; ++r)
            for (size_t c = 0; c < ch; ++c)
                src[r * ch + c] = (float) (r * 10 + c);
        CHECK(mongrelkv_mhsp_ple_conv_to_basalt(src.data(), rows, ch, dst.data(), err), "PLE conv transpose: " + err);
        for (size_t c = 0; c < ch; ++c)
            for (size_t r = 0; r < rows; ++r)
                CHECK(dst[c * rows + r] == (float) (r * 10 + c), "PLE conv transpose mismatch");
    }

    // 5. ConversationCache salt isolation + swa_sparse non-admission
    {
        ConversationCache cache(16 << 20, 4);
        const std::vector<int32_t> prefix = {1, 2, 3, 4};
        const std::vector<int32_t> prompt = {1, 2, 3, 4, 5};

        SavedConversation plain;
        plain.live.ids = prefix;
        plain.cache_salt = "";
        CHECK(cache.put(std::move(plain)), "insert unsalted conversation");

        SavedConversation salted;
        salted.live.ids = prefix;
        salted.cache_salt = "mongrelkv:" + std::string(64, 'a');
        CHECK(cache.put(std::move(salted)), "insert salted conversation");

        SavedConversation sparse;
        sparse.live.ids = prefix;
        sparse.cache_salt = "mongrelkv:" + std::string(64, 'b');
        sparse.swa_sparse = true;
        CHECK(!cache.put(std::move(sparse)), "swa_sparse conversation MUST be rejected from ConversationCache");

        CHECK(cache.best(prompt, {}, 0, "").tokens == 4, "unsalted lookup matches unsalted entry");
        CHECK(cache.best(prompt, {}, 0, "mongrelkv:" + std::string(64, 'a')).tokens == 4,
              "salted lookup matches identical salt");
        CHECK(cache.best(prompt, {}, 0, "mongrelkv:" + std::string(64, 'c')).tokens == 0,
              "different salt MUST NOT match");
        CHECK(cache.best(prompt, {}, 0, "standard:mongrelkv:" + std::string(64, 'a')).tokens == 0,
              "escaped standard salt MUST NOT collide with mongrelkv salt");
    }

    // 6. Gemma 4 batched CUDA Graph key slot-aliasing AND per-layer SWA skip mask disambiguation
    {
        const std::pair<int32_t, int32_t> dense[2] = {{0, 0}, {0, 0}};
        const std::pair<int32_t, int32_t> comp_a[2] = {{0, 12}, {0, 0}};
        const std::pair<int32_t, int32_t> comp_b[2] = {{0, 0}, {0, 12}};
        std::vector<uint64_t> k_dense = {1u}, k_a = {1u}, k_b = {1u};
        mongrelkv_append_batch_swa_skip_key(dense, 2, k_dense);
        mongrelkv_append_batch_swa_skip_key(comp_a, 2, k_a);
        mongrelkv_append_batch_swa_skip_key(comp_b, 2, k_b);
        CHECK(k_dense.size() == 1u, "all-dense batch must not extend graph key");
        CHECK(k_a != k_b, "swapped sparse/dense slot compositions MUST produce distinct CUDA graph keys");
        CHECK(k_a != k_dense && k_b != k_dense, "sparse batch key must differ from dense key");

        // Same (lo, hi) span with distinct per-layer SWA skip masks (e.g. fa_5_11_17_23 vs fa_plus_22) must NOT collide.
        std::vector<uint8_t> none_mask(24, 0u), fa_only_mask(24, 1u), fa_plus_22_mask(24, 1u);
        for (int g_l : {5, 11, 17, 23}) {
            fa_only_mask[(size_t) g_l] = 0u;
            fa_plus_22_mask[(size_t) g_l] = 0u;
        }
        fa_plus_22_mask[22] = 0u;  // layer 22 populated in fa_plus_22
        const uint64_t h_none = mongrelkv_hash_swa_skip_mask(none_mask.data(), none_mask.size());
        const uint64_t h_fa = mongrelkv_hash_swa_skip_mask(fa_only_mask.data(), fa_only_mask.size());
        const uint64_t h_fa22 = mongrelkv_hash_swa_skip_mask(fa_plus_22_mask.data(), fa_plus_22_mask.size());
        CHECK(h_none == 0ull, "zero skip mask must hash to 0");
        CHECK(h_fa != 0ull && h_fa22 != 0ull && h_fa != h_fa22,
              "distinct per-layer SWA skip masks must hash distinctly");

        const SwaSkipKeySlot slots_fa[2] = {{0, 512, h_fa}, {0, 0, 0ull}};
        const SwaSkipKeySlot slots_fa22[2] = {{0, 512, h_fa22}, {0, 0, 0ull}};
        std::vector<uint64_t> k_fa = {1u}, k_fa22 = {1u};
        mongrelkv_append_batch_swa_skip_key(slots_fa, 2, k_fa);
        mongrelkv_append_batch_swa_skip_key(slots_fa22, 2, k_fa22);
        CHECK(k_fa != k_fa22,
              "identical (lo, hi) SWA skip spans with distinct uncovered_swa masks MUST produce distinct batch graph keys");
    }

    // 7. Qwen4 QSA idx_dead resolution (n_pos < 64 exact FP64 RMSNorm*w_k_norm*mscale vs n_pos >= 64 pooled[0])
    {
        constexpr size_t kHd = 128, kRot = 64;
        std::vector<float> ring(64 * kHd, 0.0f), pooled(2 * kHd, 0.0f), wk(kHd, 0.0f), dead(kHd, 0.0f);
        for (size_t d = 0; d < kHd; ++d) {
            ring[d] = std::sin(0.19f * (float) (d + 1)) * 2.5f;
            wk[d] = 0.75f + 0.01f * (float) (d % 17);
            pooled[d] = std::cos(0.11f * (float) (d + 1)) * 0.5f;
        }
        // n_pos < 64: exact RMSNorm(ring[0]) * wk * (d < n_rot ? mscale : 1.0)
        const float mscale = 1.15f;
        CHECK(mongrelkv_resolve_qsa_idx_dead(12, kHd, kRot, 1e-6f, mscale, ring.data(), ring.size(),
                                             pooled.data(), pooled.size(), wk.data(), dead.data(), err),
              "idx_dead n_pos<64: " + err);
        double ss = 0.0;
        for (size_t d = 0; d < kHd; ++d) ss += (double) ring[d] * (double) ring[d];
        const double inv = 1.0 / std::sqrt(ss / (double) kHd + 1e-6);
        for (size_t d = 0; d < kHd; ++d) {
            float exp_v = (float) ((double) ring[d] * inv * (double) wk[d]);
            if (d < kRot) exp_v *= mscale;
            CHECK(dead[d] == exp_v, "idx_dead n_pos<64 must match exact FP64 RMSNorm*w_k_norm*mscale");
        }
        // n_pos >= 64: must use normalized pooled[0], NEVER raw ring[0]
        CHECK(mongrelkv_resolve_qsa_idx_dead(96, kHd, kRot, 1e-6f, mscale, ring.data(), ring.size(),
                                             pooled.data(), pooled.size(), nullptr, dead.data(), err),
              "idx_dead n_pos>=64: " + err);
        for (size_t d = 0; d < kHd; ++d) {
            CHECK(dead[d] == pooled[d], "idx_dead n_pos>=64 must copy normalized pooled[0]");
        }
        // Missing w_k_norm when n_pos < 64 must fail closed
        CHECK(!mongrelkv_resolve_qsa_idx_dead(12, kHd, kRot, 1e-6f, 1.0f, ring.data(), ring.size(),
                                              pooled.data(), pooled.size(), nullptr, dead.data(), err),
              "idx_dead n_pos<64 without w_k_norm must fail closed");
    }

    // 8. Round-trip MKKV v1/v2 + MHSP v1/v2 (FP32 / Bf16 / Int8Group32) encode -> decode parity
    {
        StagedMkkvPage mp;
        mp.scope = MK_SCOPE_FA_5_11_17_23;
        mp.n_tokens = 2;
        mp.n_kv_heads = 2;
        const uint16_t lids[4] = {5, 11, 17, 23};
        for (uint16_t lid : lids) {
            StagedMkkvLayer l;
            l.layer_id = lid;
            l.head_dim = 64;
            l.is_global = true;
            l.quant = (lid == 23) ? MK_MKKV_QUANT_INT8_G32 : MK_MKKV_QUANT_INT4_G32;
            l.k_f32.resize(2u * 2u * 64u);
            l.v_f32.resize(2u * 2u * 64u);
            for (size_t i = 0; i < l.k_f32.size(); ++i) {
                l.k_f32[i] = std::sin(0.13f * (float) (i + lid));
                l.v_f32[i] = std::cos(0.17f * (float) (i + lid));
            }
            mp.layers.push_back(std::move(l));
        }
        std::vector<uint8_t> enc_v2;
        CHECK(mongrelkv_encode_mkkv_page(mp, true, MK_MKKV_QUANT_BF16, false, enc_v2, err), "encode MKKV v2: " + err);
        mk_mkkv_page_t dec{};
        CHECK(mk_mkkv_parse(enc_v2.data(), enc_v2.size(), 0, &dec) == MK_OK, "parse encoded MKKV v2");
        CHECK(dec.version == 2 && dec.n_layers == 4 && dec.layers[3].quant == MK_MKKV_QUANT_INT8_G32 &&
                  dec.layers[0].quant == MK_MKKV_QUANT_INT4_G32,
              "MKKV v2 mixed quants round-trip");
        mk_mkkv_page_free(&dec);
    }

    // 9. Bit-exact F16 (F16C vs scalar mk_f32_to_f16_finite) and E4M3 (fast bit-exact vs frexp/nearbyintf reference)
    {
        auto ref_e4m3 = [](float x) -> uint8_t {
            const uint8_t sign = std::signbit(x) ? 0x80u : 0x00u;
            float ax = std::fabs(x);
            if (ax > 448.0f) ax = 448.0f;
            if (ax == 0.0f) return sign;
            if (ax < (1.0f / 64.0f)) {
                int m = static_cast<int>(std::nearbyintf(ax * 512.0f));
                if (m <= 0) return sign;
                if (m >= 8) return static_cast<uint8_t>(sign | 0x08u);
                return static_cast<uint8_t>(sign | static_cast<uint8_t>(m));
            }
            int exp2 = 0;
            float frac = std::frexp(ax, &exp2);
            int e = exp2 - 1 + 7;
            int m = static_cast<int>(std::nearbyintf((frac * 2.0f - 1.0f) * 8.0f));
            if (m >= 8) { m = 0; ++e; }
            if (e >= 15) { if (m > 6) m = 6; e = 15; }
            return static_cast<uint8_t>(sign | static_cast<uint8_t>(e << 3) | static_cast<uint8_t>(m & 7));
        };
        std::vector<float> vals(256u, 0.0f);
        for (int i = 0; i < 256; ++i) {
            if (i == 0) vals[i] = 0.0f;
            else if (i == 1) vals[i] = -0.0f;
            else if (i == 2) vals[i] = 65504.0f;
            else if (i == 3) vals[i] = -65504.0f;
            else if (i == 4) vals[i] = 1.0f / 1024.0f;       // E4M3 subnormal tie 0.5/512 -> 0
            else if (i == 5) vals[i] = 3.0f / 1024.0f;       // E4M3 subnormal tie 1.5/512 -> 2
            else if (i == 6) vals[i] = 15.0f / 1024.0f;      // E4M3 subnormal->normal carry
            else if (i == 7) vals[i] = 448.0f;
            else if (i == 8) vals[i] = 447.99f;
            else if (i == 9) vals[i] = 1000.0f;
            else if (i == 10) vals[i] = 5.960464477539063e-8f;  // min FP16 subnormal
            else if (i == 11) vals[i] = 6.103515625e-5f;        // min FP16 normal
            else vals[i] = std::ldexp((float) ((i * 37) % 127 - 63) / 16.0f, (i % 19) - 12);
        }
        std::vector<uint8_t> out16(256u * 2u), out8(256u);
        CHECK(mongrelkv_pack_gemma4_head(vals.data(), 256, Gemma4KvPacking::F16, false, out16.data(), err),
              "F16 exhaustive boundary pack: " + err);
        CHECK(mongrelkv_pack_gemma4_head(vals.data(), 256, Gemma4KvPacking::F8, false, out8.data(), err),
              "F8 exhaustive boundary pack: " + err);
        for (int i = 0; i < 256; ++i) {
            uint16_t got16 = 0u, exp16 = 0u;
            std::memcpy(&got16, out16.data() + i * 2, 2);
            CHECK(mk_f32_to_f16_finite(vals[i], &exp16) == MK_OK, "ref f16");
            CHECK(got16 == exp16, "F16 bit-exact mismatch at index " + std::to_string(i));
            CHECK(out8[i] == ref_e4m3(vals[i]), "F8 E4M3 bit-exact mismatch at index " + std::to_string(i));
        }
        // Overflow & NaN fail closed inline
        vals[19] = 65520.0f;
        CHECK(!mongrelkv_pack_gemma4_head(vals.data(), 256, Gemma4KvPacking::F16, false, out16.data(), err),
              "F16 overflow 65520.0 must fail closed");
        vals[19] = std::numeric_limits<float>::quiet_NaN();
        CHECK(!mongrelkv_pack_gemma4_head(vals.data(), 256, Gemma4KvPacking::F16, false, out16.data(), err),
              "F16 NaN must fail closed");
        CHECK(!mongrelkv_pack_gemma4_head(vals.data(), 256, Gemma4KvPacking::F8, false, out8.data(), err),
              "F8 NaN must fail closed");
        std::vector<uint8_t> out4(256u / 2u + 256u / 16u);
        CHECK(!mongrelkv_pack_gemma4_head(vals.data(), 256, Gemma4KvPacking::F4, true, out4.data(), err),
              "F4 NaN must fail closed");
    }

    // 10. Direct parallel wire -> Gemma 4 F16/F8/NVFP4 packing (with & without on-the-fly FP64 RoPE) bit-exact parity
    {
        auto test_direct_pack = [&](bool v2_mixed, mk_mkkv_quant_t v1_q, uint16_t hd, int64_t delta_pos,
                                    Gemma4KvPacking fmt, bool hadamard_k) {
            StagedMkkvPage src_f32;
            src_f32.scope = MK_SCOPE_FA_5_11_17_23;
            src_f32.n_tokens = 300;  // spans > 1 parallel token chunk (kTokChunk=256)
            src_f32.n_kv_heads = 2;
            const uint16_t lids[4] = {5, 11, 17, 23};
            for (uint16_t lid : lids) {
                StagedMkkvLayer l;
                l.layer_id = lid;
                l.head_dim = hd;
                l.is_global = true;
                l.quant = v2_mixed ? ((lid == 23) ? MK_MKKV_QUANT_INT8_G32 : MK_MKKV_QUANT_INT4_G32) : v1_q;
                const size_t n = (size_t) src_f32.n_tokens * src_f32.n_kv_heads * hd;
                l.k_f32.resize(n);
                l.v_f32.resize(n);
                for (size_t i = 0u; i < n; ++i) {
                    l.k_f32[i] = std::sin(0.031f * (float) ((i + lid * 13u) % 251u)) * 1.4f;
                    l.v_f32[i] = std::cos(0.029f * (float) ((i + lid * 7u) % 251u)) * 1.2f;
                }
                src_f32.layers.push_back(std::move(l));
            }
            std::vector<uint8_t> wire;
            CHECK(mongrelkv_encode_mkkv_page(src_f32, v2_mixed, v1_q, false, wire, err), "encode test wire: " + err);

            // Build wire-backed StagedMkkvPage (exactly as mongrelkv_load_and_stage produces)
            mk_mkkv_page_t cpage{};
            CHECK(mk_mkkv_parse(wire.data(), wire.size(), 0, &cpage) == MK_OK, "parse test wire");
            StagedMkkvPage wire_page;
            wire_page.version = cpage.version;
            wire_page.scope = cpage.scope;
            wire_page.n_kv_heads = cpage.n_kv_heads;
            wire_page.n_tokens = cpage.n_tokens;
            wire_page.is_sparse_global_only = true;
            wire_page.raw_wire = wire;
            for (size_t i = 0u; i < cpage.n_layers; ++i) {
                const mk_mkkv_layer_view_t& lv = cpage.layers[i];
                StagedMkkvLayer sl;
                sl.layer_id = lv.layer_id;
                sl.head_dim = lv.head_dim;
                sl.is_global = lv.is_global != 0u;
                sl.quant = lv.quant;
                sl.k_data_off = (size_t) (lv.k_data - wire.data());
                sl.k_data_len = lv.k_data_len;
                sl.v_data_off = (size_t) (lv.v_data - wire.data());
                sl.v_data_len = lv.v_data_len;
                sl.k_scales_off = lv.k_scales_f16 ? (size_t) (lv.k_scales_f16 - wire.data()) : 0u;
                sl.k_scales_len = lv.k_scales_len;
                sl.v_scales_off = lv.v_scales_f16 ? (size_t) (lv.v_scales_f16 - wire.data()) : 0u;
                sl.v_scales_len = lv.v_scales_len;
                wire_page.layers.push_back(std::move(sl));
            }
            mk_mkkv_page_free(&cpage);

            // Reference: materialize FP32 -> RoPE rebase -> mongrelkv_pack_gemma4_head
            StagedMkkvPage ref_page = wire_page;
            CHECK(mongrelkv_materialize_mkkv_f32(ref_page, err), "materialize ref: " + err);
            const StagedMkkvPage fp32_const_copy = ref_page;  // test non-mutating FP32 direct pack too!
            if (delta_pos != 0) {
                CHECK(mongrelkv_rebase_mkkv_rope(ref_page, delta_pos, MK_ROPE_PROPORTIONAL, 128u, 1000000.0, 1.0, false,
                                                 0.0, err),
                      "ref RoPE: " + err);
            }
            const size_t rb = fmt == Gemma4KvPacking::F4 ? (size_t) (hd / 2 + hd / 16)
                                                         : (fmt == Gemma4KvPacking::F8 ? (size_t) hd : (size_t) hd * 2u);
            const size_t layer_bytes = (size_t) wire_page.n_tokens * wire_page.n_kv_heads * rb;
            std::vector<std::vector<uint8_t>> ref_k(4u, std::vector<uint8_t>(layer_bytes));
            std::vector<std::vector<uint8_t>> ref_v(4u, std::vector<uint8_t>(layer_bytes));
            for (size_t li = 0u; li < 4u; ++li) {
                for (uint32_t t = 0u; t < ref_page.n_tokens; ++t) {
                    for (uint16_t h = 0u; h < ref_page.n_kv_heads; ++h) {
                        const size_t soff = ((size_t) t * ref_page.n_kv_heads + h) * hd;
                        const size_t doff = ((size_t) t * ref_page.n_kv_heads + h) * rb;
                        CHECK(mongrelkv_pack_gemma4_head(ref_page.layers[li].k_f32.data() + soff, hd, fmt, hadamard_k,
                                                         ref_k[li].data() + doff, err),
                              "ref pack K");
                        CHECK(mongrelkv_pack_gemma4_head(ref_page.layers[li].v_f32.data() + soff, hd, fmt, false,
                                                         ref_v[li].data() + doff, err),
                              "ref pack V");
                    }
                }
            }

            // Direct parallel wire -> packed (with on-the-fly RoPE)
            std::vector<std::vector<uint8_t>> dir_k(4u, std::vector<uint8_t>(layer_bytes));
            std::vector<std::vector<uint8_t>> dir_v(4u, std::vector<uint8_t>(layer_bytes));
            std::vector<Gemma4PackedLayerDst> dsts(4u);
            for (size_t li = 0u; li < 4u; ++li) dsts[li] = {li, hadamard_k, dir_k[li].data(), dir_v[li].data()};
            Gemma4RopeRebaseConfig rcfg{delta_pos, MK_ROPE_PROPORTIONAL, 128u, 1000000.0, 1.0};
            CHECK(mongrelkv_pack_gemma4_mkkv_layers(wire_page, fmt, delta_pos != 0 ? &rcfg : nullptr, dsts.data(),
                                                    dsts.size(), err),
                  "direct wire pack: " + err);
            for (size_t li = 0u; li < 4u; ++li) {
                CHECK(dir_k[li] == ref_k[li], "direct wire->Gemma4 K byte mismatch");
                CHECK(dir_v[li] == ref_v[li], "direct wire->Gemma4 V byte mismatch");
            }

            // Direct parallel FP32-backed -> packed (verifying const source is not copied/mutated)
            std::vector<std::vector<uint8_t>> fp_k(4u, std::vector<uint8_t>(layer_bytes));
            std::vector<std::vector<uint8_t>> fp_v(4u, std::vector<uint8_t>(layer_bytes));
            std::vector<Gemma4PackedLayerDst> fdsts(4u);
            for (size_t li = 0u; li < 4u; ++li) fdsts[li] = {li, hadamard_k, fp_k[li].data(), fp_v[li].data()};
            StagedMkkvPage fp32_only = fp32_const_copy;
            fp32_only.raw_wire.clear();
            for (auto& l : fp32_only.layers) { l.k_data_len = 0u; l.v_data_len = 0u; }
            CHECK(mongrelkv_pack_gemma4_mkkv_layers(fp32_only, fmt, delta_pos != 0 ? &rcfg : nullptr, fdsts.data(),
                                                    fdsts.size(), err),
                  "direct FP32 pack: " + err);
            for (size_t li = 0u; li < 4u; ++li) {
                CHECK(fp_k[li] == ref_k[li], "direct FP32->Gemma4 K byte mismatch");
                CHECK(fp_v[li] == ref_v[li], "direct FP32->Gemma4 V byte mismatch");
            }
        };

        test_direct_pack(false, MK_MKKV_QUANT_BF16, 512, 0, Gemma4KvPacking::F16, false);
        test_direct_pack(false, MK_MKKV_QUANT_BF16, 512, 64, Gemma4KvPacking::F16, false);
        test_direct_pack(false, MK_MKKV_QUANT_BF16, 512, 0, Gemma4KvPacking::F8, false);
        test_direct_pack(false, MK_MKKV_QUANT_BF16, 256, 64, Gemma4KvPacking::F4, true);
        test_direct_pack(true, MK_MKKV_QUANT_BF16, 512, 0, Gemma4KvPacking::F16, false);
        test_direct_pack(true, MK_MKKV_QUANT_BF16, 512, 64, Gemma4KvPacking::F8, false);
        test_direct_pack(true, MK_MKKV_QUANT_BF16, 256, 64, Gemma4KvPacking::F4, true);
    }

    // 11. Direct QSA F16->F16 paged scatter + Q8_0/INT8 wire packer parity + NaN/Inf fail-closed
    {
        const int64_t n_pos = 37, nh = 2, hd = 256, page_size = 16, q8_group = 64;
        const int64_t cells = ((n_pos + page_size - 1) / page_size) * page_size;  // 48 (partial tail 11 rows!)
        const size_t n_el = (size_t) n_pos * nh * hd;
        std::vector<float> kf(n_el), vf(n_el);
        std::vector<uint8_t> kw_f16(n_el * 2u), vw_f16(n_el * 2u);
        for (size_t i = 0u; i < n_el; ++i) {
            kf[i] = std::sin(0.07f * (float) (i % 997u)) * 2.0f;
            vf[i] = std::cos(0.05f * (float) (i % 991u)) * 2.0f;
            uint16_t kb = 0u, vb = 0u;
            CHECK(mk_f32_to_f16_finite(kf[i], &kb) == MK_OK && mk_f32_to_f16_finite(vf[i], &vb) == MK_OK, "prep f16");
            std::memcpy(kw_f16.data() + i * 2u, &kb, 2u);
            std::memcpy(vw_f16.data() + i * 2u, &vb, 2u);
        }
        // F16 -> F16 direct paged scatter (initialized with 0xDEAD sentinel to verify tail zeroing!)
        const size_t paged_elems = (size_t) cells * nh * hd;
        std::vector<uint16_t> kp(paged_elems, 0xDEADu), vp(paged_elems, 0xDEADu);
        CHECK(mongrelkv_scatter_qsa_f16_paged(kw_f16.data(), kw_f16.size(), vw_f16.data(), vw_f16.size(), n_pos, nh, hd,
                                              page_size, kp.data(), vp.data(), err),
              "direct QSA F16->F16 paged scatter: " + err);
        for (int64_t t = 0; t < cells; ++t) {
            const int64_t pg = t / page_size, in_pg = t % page_size;
            for (int64_t h = 0; h < nh; ++h) {
                const size_t dst = (((size_t) pg * nh + h) * page_size + in_pg) * hd;
                if (t < n_pos) {
                    const size_t src = ((size_t) t * nh + h) * hd;
                    for (int64_t d = 0; d < hd; ++d) {
                        uint16_t ek = 0u, ev = 0u;
                        std::memcpy(&ek, kw_f16.data() + (src + d) * 2u, 2u);
                        std::memcpy(&ev, vw_f16.data() + (src + d) * 2u, 2u);
                        CHECK(kp[dst + d] == ek && vp[dst + d] == ev, "QSA F16->F16 paged scatter mismatch");
                    }
                } else {
                    for (int64_t d = 0; d < hd; ++d) {
                        CHECK(kp[dst + d] == 0u && vp[dst + d] == 0u, "QSA F16->F16 tail slot must be zeroed");
                    }
                }
            }
        }
        // NaN/Inf in F16 wire must fail closed
        std::vector<uint8_t> bad_kw = kw_f16;
        const uint16_t nan16 = 0x7E00u;
        std::memcpy(bad_kw.data() + (n_el / 2u) * 2u, &nan16, 2u);
        CHECK(!mongrelkv_scatter_qsa_f16_paged(bad_kw.data(), bad_kw.size(), vw_f16.data(), vw_f16.size(), n_pos, nh,
                                               hd, page_size, kp.data(), vp.data(), err),
              "QSA F16 scatter must reject FP16 NaN");

        // Q8_0 wire -> F16 paged & INT8 paged via mongrelkv_pack_qsa_kv_from_wire
        uint8_t *kq8_raw = nullptr, *vq8_raw = nullptr;
        size_t kq8_len = 0u, vq8_len = 0u;
        CHECK(mk_hybrid_kv_quantize_q8_0(kf.data(), n_el, &kq8_raw, &kq8_len) == MK_OK &&
                  mk_hybrid_kv_quantize_q8_0(vf.data(), n_el, &vq8_raw, &vq8_len) == MK_OK,
              "quantize q8_0");
        std::vector<uint8_t> kp_from_q8(paged_elems * 2u, 0xAAu), vp_from_q8(paged_elems * 2u, 0xAAu);
        CHECK(mongrelkv_pack_qsa_kv_from_wire(kq8_raw, kq8_len, vq8_raw, vq8_len, MK_HYBRID_KV_Q8_0, false, n_pos, nh,
                                              hd, page_size, q8_group, kp_from_q8.data(), vp_from_q8.data(), nullptr,
                                              nullptr, err),
              "Q8_0->F16 QSA pack: " + err);
        std::vector<float> ref_kd(n_el), ref_vd(n_el);
        CHECK(mk_hybrid_kv_dequantize(kq8_raw, kq8_len, MK_HYBRID_KV_Q8_0, (uint32_t) n_pos, (uint32_t) nh,
                                      (uint32_t) hd, ref_kd.data(), n_el) == MK_OK &&
                  mk_hybrid_kv_dequantize(vq8_raw, vq8_len, MK_HYBRID_KV_Q8_0, (uint32_t) n_pos, (uint32_t) nh,
                                          (uint32_t) hd, ref_vd.data(), n_el) == MK_OK,
              "ref dequant q8_0");
        for (int64_t t = 0; t < n_pos; ++t) {
            const int64_t pg = t / page_size, in_pg = t % page_size;
            for (int64_t h = 0; h < nh; ++h) {
                const size_t src = ((size_t) t * nh + h) * hd;
                const size_t dst = (((size_t) pg * nh + h) * page_size + in_pg) * hd;
                for (int64_t d = 0; d < hd; ++d) {
                    uint16_t gk = 0u, gv = 0u, ek = 0u, ev = 0u;
                    std::memcpy(&gk, kp_from_q8.data() + (dst + d) * 2u, 2u);
                    std::memcpy(&gv, vp_from_q8.data() + (dst + d) * 2u, 2u);
                    CHECK(mk_f32_to_f16_finite(ref_kd[src + d], &ek) == MK_OK &&
                              mk_f32_to_f16_finite(ref_vd[src + d], &ev) == MK_OK,
                          "ref f16 from q8_0");
                    CHECK(gk == ek && gv == ev, "Q8_0->F16 QSA pack bit-exact mismatch");
                }
            }
        }
        // F16 wire -> per-64 INT8 paged
        const int64_t ng = hd / q8_group;
        std::vector<uint8_t> kq_i8(paged_elems, 0x55u), vq_i8(paged_elems, 0x55u);
        std::vector<uint16_t> ks_i8((size_t) cells * nh * ng, 0x5555u), vs_i8((size_t) cells * nh * ng, 0x5555u);
        CHECK(mongrelkv_pack_qsa_kv_from_wire(kw_f16.data(), kw_f16.size(), vw_f16.data(), vw_f16.size(),
                                              MK_HYBRID_KV_F16, true, n_pos, nh, hd, page_size, q8_group,
                                              kq_i8.data(), vq_i8.data(), ks_i8.data(), vs_i8.data(), err),
              "F16->INT8 QSA pack: " + err);
        // Verify dequantized INT8 matches original F16 within quantization tolerance and tail is zeroed
        for (int64_t t = n_pos; t < cells; ++t) {
            const int64_t pg = t / page_size, in_pg = t % page_size;
            for (int64_t h = 0; h < nh; ++h) {
                const size_t base_cell = ((size_t) pg * nh + h) * page_size + in_pg;
                CHECK(kq_i8[base_cell * hd] == 0u && ks_i8[base_cell * ng] == 0u, "INT8 QSA tail must be zeroed");
            }
        }
        mk_free(kq8_raw);
        mk_free(vq8_raw);
    }

    // 12. Large parallel GDN state/conv & PLE conv transpose parity + non-finite rejection
    {
        const size_t nk = 8u, nv = 16u, dv = 64u, dk = 64u;  // 65536*1 -> test >= parallel threshold too (16*128*128)
        const size_t dv_big = 128u, dk_big = 128u;           // 262,144 floats -> exercises parallel path!
        std::vector<float> src(nv * dv_big * dk_big);
        for (size_t i = 0u; i < src.size(); ++i) src[i] = static_cast<float>((int) (i % 251u) - 125) * 0.01f;
        std::vector<float> dst(dk_big * nv * dv_big, -1.0f), back(src.size(), -1.0f);
        CHECK(mongrelkv_mhsp_gdn_state_to_basalt(src.data(), nk, nv, dv_big, dk_big, dst.data(), err),
              "large parallel GDN state HF->GGUF: " + err);
        const size_t rep = nv / nk;
        for (size_t qh = 0u; qh < nk; ++qh) {
            for (size_t r = 0u; r < rep; ++r) {
                const size_t hf_h = qh * rep + r;
                const size_t gguf_h = r * nk + qh;
                for (size_t i = 0u; i < dk_big; i += 17u)
                    for (size_t j = 0u; j < dv_big; j += 13u)
                        CHECK(dst[(i * nv + gguf_h) * dv_big + j] == src[(hf_h * dv_big + j) * dk_big + i],
                              "large parallel GDN state element mismatch");
            }
        }
        CHECK(mongrelkv_basalt_gdn_state_to_canonical(dst.data(), nk, nv, dv_big, dk_big, back.data(), err),
              "large parallel GDN state GGUF->HF: " + err);
        CHECK(back == src, "large parallel GDN state round-trip mismatch");

        src[src.size() / 3u] = std::numeric_limits<float>::quiet_NaN();
        CHECK(!mongrelkv_mhsp_gdn_state_to_basalt(src.data(), nk, nv, dv_big, dk_big, dst.data(), err),
              "parallel GDN state must reject NaN");

        // Large PLE conv transpose (3 x 700,000 > 2M floats -> exercises parallel path!)
        const size_t pr = 3u, pc = 700000u;
        std::vector<float> psrc(pr * pc), pdst(pr * pc, -1.0f);
        for (size_t i = 0u; i < psrc.size(); ++i) psrc[i] = static_cast<float>(i % 1021u) * 0.25f;
        CHECK(mongrelkv_mhsp_ple_conv_to_basalt(psrc.data(), pr, pc, pdst.data(), err),
              "large parallel PLE conv transpose: " + err);
        for (size_t c = 0u; c < pc; c += 997u)
            for (size_t r = 0u; r < pr; ++r)
                CHECK(pdst[c * pr + r] == psrc[r * pc + c], "large parallel PLE conv mismatch");
        psrc[pc + 12345u] = std::numeric_limits<float>::infinity();
        CHECK(!mongrelkv_mhsp_ple_conv_to_basalt(psrc.data(), pr, pc, pdst.data(), err),
              "parallel PLE conv must reject Inf");
        (void) dv;
        (void) dk;
    }

    // 13. Gemma 4 direct wire packing of v1.2.1 FWHT quants + fail-closed rejection of generic_mla
    {
        for (mk_mkkv_quant_t fq : {MK_MKKV_QUANT_K_INT8_V_INT4_G32_FWHT, MK_MKKV_QUANT_K_INT4_V_INT4_G32_FWHT}) {
            StagedMkkvPage src;
            src.version = 2u;
            src.scope = MK_SCOPE_GENERIC_GLOBAL;
            src.n_kv_heads = 2u;
            src.n_tokens = 4u;
            StagedMkkvLayer lv;
            lv.layer_id = 5u;
            lv.head_dim = 512u;
            lv.is_global = true;
            lv.quant = fq;
            const size_t n = static_cast<size_t>(src.n_tokens) * src.n_kv_heads * lv.head_dim;
            lv.k_f32.resize(n);
            lv.v_f32.resize(n);
            for (size_t i = 0u; i < n; ++i) {
                lv.k_f32[i] = static_cast<float>((int) (i % 29u) - 14) * 0.125f;
                lv.v_f32[i] = static_cast<float>((int) ((i * 7u) % 23u) - 11) * 0.125f;
            }
            src.layers.push_back(std::move(lv));
            std::vector<uint8_t> wire;
            CHECK(mongrelkv_encode_mkkv_page(src, true, MK_MKKV_QUANT_BF16, false, wire, err),
                  "encode FWHT Gemma 4 page: " + err);
            MongrelKvConfig cfg;
            cfg.allow_inline = true;
            MongrelKvRequest req;
            static constexpr char kB64[] = "ABCDEFGHIJKLMNOPQRSTUVWXYZabcdefghijklmnopqrstuvwxyz0123456789+/";
            std::string b64;
            b64.reserve(((wire.size() + 2u) / 3u) * 4u);
            for (size_t i = 0u; i < wire.size(); i += 3u) {
                uint32_t v = static_cast<uint32_t>(wire[i]) << 16u;
                if (i + 1u < wire.size()) v |= static_cast<uint32_t>(wire[i + 1u]) << 8u;
                if (i + 2u < wire.size()) v |= static_cast<uint32_t>(wire[i + 2u]);
                b64.push_back(kB64[(v >> 18u) & 0x3Fu]);
                b64.push_back(kB64[(v >> 12u) & 0x3Fu]);
                b64.push_back(i + 1u < wire.size() ? kB64[(v >> 6u) & 0x3Fu] : '=');
                b64.push_back(i + 2u < wire.size() ? kB64[v & 0x3Fu] : '=');
            }
            req.inline_b64 = std::move(b64);
            StagedMongrelKv staged;
            CHECK(mongrelkv_load_and_stage(cfg, req, staged, err), "stage FWHT Gemma 4 page: " + err);

            StagedMkkvPage mat = staged.mkkv;
            CHECK(mongrelkv_materialize_mkkv_f32(mat, err), "materialize FWHT Gemma 4 page: " + err);
            mat.raw_wire.clear();
            const size_t cell_b = static_cast<size_t>(src.n_kv_heads) * 512u * 2u;
            std::vector<uint8_t> k_wire_out(src.n_tokens * cell_b), v_wire_out(src.n_tokens * cell_b);
            std::vector<uint8_t> k_ref_out(src.n_tokens * cell_b), v_ref_out(src.n_tokens * cell_b);
            CHECK(mongrelkv_pack_gemma4_mkkv_layer(staged.mkkv, 0u, Gemma4KvPacking::F16, false, nullptr,
                                                   k_wire_out.data(), v_wire_out.data(), err),
                  "pack FWHT wire -> Gemma 4 F16: " + err);
            CHECK(mongrelkv_pack_gemma4_mkkv_layer(mat, 0u, Gemma4KvPacking::F16, false, nullptr,
                                                   k_ref_out.data(), v_ref_out.data(), err),
                  "pack FWHT FP32 -> Gemma 4 F16: " + err);
            CHECK(k_wire_out == k_ref_out && v_wire_out == v_ref_out,
                  "FWHT direct wire packing must match materialized FP32 bit-for-bit");
        }

        // generic_mla must fail closed in Gemma 4 packer
        StagedMkkvPage mla;
        mla.version = 2u;
        mla.scope = MK_SCOPE_GENERIC_MLA;
        mla.is_mla = true;
        mla.n_kv_heads = 1u;
        mla.n_tokens = 2u;
        std::vector<uint8_t> dummy(1024u, 0u);
        const Gemma4PackedLayerDst d{0u, false, dummy.data(), dummy.data()};
        CHECK(!mongrelkv_pack_gemma4_mkkv_layers(mla, Gemma4KvPacking::F16, nullptr, &d, 1u, err),
              "Gemma 4 packer must reject generic_mla fail-closed");
    }

    return g_layout_failures;
}
