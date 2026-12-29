// Shared by the 256-bit i-quant row builds, inside the anonymous namespace.
inline float h2f(uint16_t h) { return _mm_cvtss_f32(_mm_cvtph_ps(_mm_cvtsi32_si128((int) h))); }

inline float hsum8(__m256 v) {
    const __m128 lo = _mm256_castps256_ps128(v), hi = _mm256_extractf128_ps(v, 1);
    __m128 s = _mm_add_ps(lo, hi);
    s = _mm_hadd_ps(s, s);
    s = _mm_hadd_ps(s, s);
    return _mm_cvtss_f32(s);
}

// Software prefetch on the AVX-2 path: the pool streams the expert rows from DRAM, so ask for the bytes a few blocks
// before the decode needs them (in bytes: two gate/up rows ahead).
constexpr int prefetch_ahead = 2048;
