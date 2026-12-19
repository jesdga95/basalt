// SPDX-License-Identifier: MIT
// JQ4_K row . Q8_K row on NEON: from llama.cpp PR #30715 (EAddario, MIT), the Arm64 counterpart of the JQ4_K row
// in ggml_cpu_dots.c. Included by ggml_cpu_dots_neon.c.

static inline int8x16_t jqk_values_tbl(const int8_t * values, int n_values) {
    int8_t tbl[16];
    for (int i = 0; i < 16; ++i) { tbl[i] = values[i % n_values]; }
    return vld1q_s8(tbl);
}

static void ggml_vec_dot_jq4_k_q8_K(int n, float * GGML_RESTRICT s, size_t bs, const void * GGML_RESTRICT vx, size_t bx, const void * GGML_RESTRICT vy, size_t by, int nrc) {
    assert(n % QK_K == 0);
    assert(nrc == 1);
    UNUSED(nrc);
    UNUSED(bx);
    UNUSED(by);
    UNUSED(bs);

    const block_jq4_k * GGML_RESTRICT x = vx;
    const block_q8_K  * GGML_RESTRICT y = vy;

    const int nb = n / QK_K;

    const int8x16_t  values = jqk_values_tbl(kvalues_jq4k, 16);
    const uint8x16_t m4b = vdupq_n_u8(0x0f);

    float sumf = 0;

    for (int ibl = 0; ibl < nb; ++ibl) {

        const uint8_t * qs = x[ibl].qs;
        const int8_t  * q8 = y[ibl].qs;
        const uint16_t extra = x[ibl].extra;

        int32x4_t acc = vdupq_n_s32(0);
        for (int ib = 0; ib < QK_K / 16; ib += 2) {

            const uint8x16_t bits = vld1q_u8(qs);
            qs += 16;

            const uint8_t hb = x[ibl].scales_h[ib / 4];
            const int ls1 = ((x[ibl].scales_l[ib / 2] & 0xf) | (((hb >> (2 * (ib % 4))) & 3) << 4)) - 32;
            const int ls2 = ((x[ibl].scales_l[ib / 2] >> 4) | (((hb >> (2 * (ib % 4) + 2)) & 3) << 4)) - 32;

            const int8x16_t v1 = vaddq_s8(ggml_vqtbl1q_s8(values, vandq_u8  (bits, m4b)), vdupq_n_s8(JQ4K_PHASE * ((extra >> (ib + 0)) & 1)));
            const int8x16_t v2 = vaddq_s8(ggml_vqtbl1q_s8(values, vshrq_n_u8(bits, 4)),   vdupq_n_s8(JQ4K_PHASE * ((extra >> (ib + 1)) & 1)));

            acc = vmlaq_n_s32(acc, ggml_vdotq_s32(vdupq_n_s32(0), v1, vld1q_s8(q8)), ls1);
            acc = vmlaq_n_s32(acc, ggml_vdotq_s32(vdupq_n_s32(0), v2, vld1q_s8(q8 + 16)), ls2);
            q8 += 32;
        }

        sumf += GGML_CPU_FP16_TO_FP32(x[ibl].d) * y[ibl].d * vaddvq_s32(acc);
    }

    *s = sumf;
}