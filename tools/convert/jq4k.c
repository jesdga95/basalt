// Bit-exact C port of quant_codecs.jq4_k (plain path: weights = x^2) -- float32 everywhere, numpy summation order.
// Build: gcc -O3 -ffp-contract=off -fno-fast-math -shared -fPIC jq4k.c -o libjq4k.so   (never -ffast-math / FMA contraction)
#include <stdint.h>
#include <string.h>
#include <math.h>
#include <stddef.h>

static const float KV[16] = {-127,-96,-78,-62,-47,-34,-22,-11,-1,11,23,36,51,67,85,104};
#define PHASE 15.0f

static float pw(const float *a, long n) {            // numpy's pairwise_sum (float32)
    if (n < 8) { float r = -0.0f; for (long i = 0; i < n; i++) r += a[i]; return r; }
    if (n <= 128) {
        float r[8]; for (int j = 0; j < 8; j++) r[j] = a[j];
        long i; for (i = 8; i < n - (n % 8); i += 8) for (int j = 0; j < 8; j++) r[j] += a[i + j];
        float res = ((r[0] + r[1]) + (r[2] + r[3])) + ((r[4] + r[5]) + (r[6] + r[7]));
        for (; i < n; i++) res += a[i];
        return res;
    }
    long n2 = n / 2; n2 -= n2 % 8;
    return pw(a, n2) + pw(a + n2, n - n2);
}
static inline float sum(const float *a, long n) { return 0.0f + pw(a, n); }

typedef struct { float thr[16]; float cb[16]; } Book;   // thr[j] = cb[j-1] + cb[j]

static inline int best_index(float x, const float *thr) {   // the 4-step search tree, NaN -> 0
    int idx = 0;
    idx = (x >= thr[idx + 8]) ? idx + 8 : idx;
    idx = (x >= thr[idx + 4]) ? idx + 4 : idx;
    idx = (x >= thr[idx + 2]) ? idx + 2 : idx;
    idx = (x >= thr[idx + 1]) ? idx + 1 : idx;
    return idx;
}
static float fp16_away(float d) {
    _Float16 h = (_Float16)d; float hd = (float)h;
    if (fabsf(hd) < fabsf(d)) { uint16_t b; memcpy(&b, &h, 2); b = (uint16_t)(b + 1); memcpy(&h, &b, 2); return (float)h; }
    return hd;
}

static void quant_sb(const float *X, uint8_t *out, const Book *bk) {
    float x2[256], W[256];
    for (int i = 0; i < 256; i++) { x2[i] = 2.0f * X[i]; W[i] = X[i] * X[i]; }
    float best[16], dsub[16]; int extra[16]; int zero[16];
    for (int s = 0; s < 16; s++) {
        const float *x = X + s * 16, *xx = x2 + s * 16, *w = W + s * 16;
        float amax = 0, signed_v = x[0];
        { float m = -1; for (int i = 0; i < 16; i++) { float a = fabsf(x[i]); if (a > m) { m = a; signed_v = x[i]; } } amax = m; }
        zero[s] = amax < 1e-15f;
        float safe_signed = signed_v != 0 ? signed_v : 1.0f;
        float b = 0, ds = 0; int ex = 0;
        for (int p = 0; p < 2; p++) {
            const float *cb = bk[p].cb, *thr = bk[p].thr;
            for (int isd = 0; isd < 2; isd++) {
                float v0 = isd == 0 ? cb[0] : cb[15];
                for (int itry = -7; itry <= 7; itry++) {
                    float iden = ((float)itry + v0) / safe_signed;
                    float q[16], wq[16], t1[16], t2[16];
                    for (int i = 0; i < 16; i++) {
                        q[i] = cb[best_index(xx[i] * iden, thr)];
                        wq[i] = w[i] * q[i];
                        t1[i] = wq[i] * x[i];
                        t2[i] = wq[i] * q[i];
                    }
                    float sqx = sum(t1, 16), sq2 = sum(t2, 16);
                    if (sq2 > 0 && sqx * sqx > b * sq2) {
                        float sq2s = sq2;
                        b = sqx * sqx / sq2s; ds = sqx / sq2s; ex = p;
                    }
                }
            }
        }
        best[s] = b; dsub[s] = ds; extra[s] = ex;
    }
    float S[16];
    for (int s = 0; s < 16; s++) S[s] = zero[s] ? 0.0f : dsub[s];
    float sgn = S[0]; { float m = -1; for (int s = 0; s < 16; s++) { float a = fabsf(S[s]); if (a > m) { m = a; sgn = S[s]; } } }
    float d_glob = fp16_away(sgn / -32.0f);
    float idg = d_glob != 0 ? 1.0f / d_glob : 0.0f;
    int ls[16]; int bits[16]; float ph[16];
    for (int s = 0; s < 16; s++) {
        float r = rintf(idg * S[s]); if (r < -32.0f) r = -32.0f; if (r > 31.0f) r = 31.0f;
        ls[s] = (int)r; bits[s] = extra[s] & 1; ph[s] = bits[s] ? PHASE : 0.0f;
    }
    uint8_t code[256];
    #define CODES_FOR(dsb) do { for (int s = 0; s < 16; s++) { \
        float dl = (dsb) * (float)ls[s]; float idl = dl != 0 ? 1.0f / dl : 0.0f; \
        for (int i = 0; i < 16; i++) { float xs = x2[s*16+i] * idl; if (ph[s] != 0) xs = xs - 2.0f*PHASE; \
            code[s*16+i] = (uint8_t)best_index(xs, bk[0].thr); } } } while (0)
    CODES_FOR(d_glob);
    float t1[256], t2[256];
    for (int s = 0; s < 16; s++) for (int i = 0; i < 16; i++) {
        int k = s*16+i; float q = (KV[code[k]] + ph[s]) * (float)ls[s];
        float wq = W[k] * q; t1[k] = wq * X[k]; t2[k] = wq * q;
    }
    float sqx = sum(t1, 256), sq2 = sum(t2, 256);
    float d2 = sq2 > 0 ? sqx / sq2 : d_glob;
    d2 = (float)(_Float16)d2;
    CODES_FOR(d2);

    uint8_t l[16]; for (int s = 0; s < 16; s++) l[s] = (uint8_t)(ls[s] + 32);
    _Float16 d16h = (_Float16)d2; uint16_t d16; memcpy(&d16, &d16h, 2);
    uint16_t exb = 0; for (int s = 0; s < 16; s++) exb |= (uint16_t)(bits[s] << s);
    memcpy(out, &d16, 2); memcpy(out + 2, &exb, 2);
    for (int k = 0; k < 4; k++) { uint8_t h0=l[4*k]>>4,h1=l[4*k+1]>>4,h2=l[4*k+2]>>4,h3=l[4*k+3]>>4;
        out[4+k] = (uint8_t)(h0 | (h1<<2) | (h2<<4) | (h3<<6)); }
    for (int k = 0; k < 8; k++) out[8+k] = (uint8_t)((l[2*k] & 0xf) | ((l[2*k+1] & 0xf) << 4));
    for (int g = 0; g < 8; g++) for (int j = 0; j < 16; j++)
        out[16 + g*16 + j] = (uint8_t)(code[(2*g)*16 + j] | (code[(2*g+1)*16 + j] << 4));
}

void jq4k_quantize(const float *x, uint8_t *out, size_t n_sb) {
    Book bk[2];
    for (int p = 0; p < 2; p++) {
        for (int i = 0; i < 16; i++) bk[p].cb[i] = p == 0 ? KV[i] : KV[i] + PHASE;
        bk[p].thr[0] = 0; for (int j = 1; j < 16; j++) bk[p].thr[j] = bk[p].cb[j-1] + bk[p].cb[j];
    }
    for (size_t i = 0; i < n_sb; i++) quant_sb(x + i * 256, out + i * 144, bk);
}
