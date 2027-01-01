// src/vision/preprocess.cpp - see basalt/vision/preprocess.hpp.
#include "basalt/vision/preprocess.hpp"

#include "basalt/platform/compiler.hpp"
#include "preprocess_internal.hpp"

#include <algorithm>
#include <cmath>
#include <cstdint>
#include <cstring>
#include <memory>
#include <stdexcept>
#include <utility>

#define STB_IMAGE_IMPLEMENTATION
#define STBI_ONLY_JPEG
#define STBI_ONLY_PNG
#define STBI_ONLY_BMP
#define STBI_ONLY_GIF
#define STBI_NO_STDIO
#include "stb_image.h"

namespace basalt::vision {

namespace {

const char* image_failure_reason() {
    const char* reason = stbi_failure_reason();
    return (reason && reason[0] != '\0') ? reason : "unreadable image";
}

bool image_header(const uint8_t* data, size_t len, int64_t max_pixels, int& w, int& h, int& c, std::string& err) {
    if (data == nullptr || len == 0) { err = "empty image"; return false; }
    const int n = (int) std::min<size_t>(len, 0x7fffffff);
    if (!stbi_info_from_memory(data, n, &w, &h, &c) || w <= 0 || h <= 0) {
        err = image_failure_reason();
        return false;
    }
    if (max_pixels <= 0 || (int64_t) w * (int64_t) h > max_pixels) {
        const std::string limit = max_pixels >= (1 << 20) ? std::to_string(max_pixels >> 20) + " megapixels"
                                                          : std::to_string(max_pixels) + " pixels";
        err = "the image is " + std::to_string(w) + "x" + std::to_string(h) + " pixels; the limit is " + limit;
        return false;
    }
    return true;
}

// The turn of a JPEG that begins with an EXIF block of one tag, its Orientation, as serve/engine/vision.py writes it.
Turn orientation(const uint8_t* data, size_t len) {
    static constexpr uint8_t kBlock[] = {0xff, 0xd8, 0xff, 0xe1, 0, 34, 'E', 'x', 'i', 'f', 0, 0, 'M', 'M', 0, 42, 0, 0, 0, 8,
                                         0, 1, 0x01, 0x12, 0, 3, 0, 0, 0, 1, 0};
    const int o = len > sizeof kBlock && std::memcmp(data, kBlock, sizeof kBlock) == 0 ? data[sizeof kBlock] : 1;
    return {o >= 5 && o <= 8, o == 2 || o == 3 || o == 7 || o == 8, o == 3 || o == 4 || o == 6 || o == 7};
}

}  // namespace

Image upright(Image c, const Turn& t) {
    if (!t.transpose && !t.flip_x && !t.flip_y) return c;
    Image u;
    u.w = t.transpose ? c.h : c.w;
    u.h = t.transpose ? c.w : c.h;
    u.rgb.resize(c.rgb.size());
    const ptrdiff_t across = t.flip_x ? -3 : 3, along = (ptrdiff_t) c.w * (t.flip_y ? -3 : 3);
    const uint8_t* first = &c.rgb[((size_t) (t.flip_y ? c.h - 1 : 0) * c.w + (t.flip_x ? c.w - 1 : 0)) * 3];
    const ptrdiff_t right = t.transpose ? along : across, down = t.transpose ? across : along;
    // A row of a picture that lies on its side is a column of the stored one, each pixel in another cache line: in small squares.
    const int side = t.transpose ? 64 : std::max(u.w, u.h);
    for (int y0 = 0; y0 < u.h; y0 += side)
        for (int x0 = 0; x0 < u.w; x0 += side)
            for (int y = y0; y < std::min(y0 + side, u.h); ++y)
                for (int x = x0; x < std::min(x0 + side, u.w); ++x)
                    std::memcpy(&u.rgb[((size_t) y * u.w + x) * 3], first + y * down + x * right, 3);
    return u;
}

bool image_dimensions(const uint8_t* data, size_t len, Size& out, std::string& err, int64_t max_pixels) {
    int w = 0, h = 0, c = 0;
    if (!image_header(data, len, max_pixels, w, h, c, err)) return false;
    out = orientation(data, len).transpose ? Size{h, w} : Size{w, h};
    return true;
}

bool decode_image(const uint8_t* data, size_t len, Image& out, std::string& err, int64_t max_pixels, std::vector<uint8_t>* alpha) {
    const int n = (int) std::min<size_t>(len, 0x7fffffff);
    int w = 0, h = 0, c = 0;
    // The header first: a file that claims more pixels than the guard allows is refused before the decode allocates
    // anything.  stb's own size checks still apply afterwards.
    if (!image_header(data, len, max_pixels, w, h, c, err)) return false;
    if (alpha) alpha->clear();
    const bool keep = alpha && (c == 2 || c == 4);   // grey or colour with an alpha channel (or a transparent colour)
    std::unique_ptr<uint8_t, decltype(&stbi_image_free)> px(
        stbi_load_from_memory(data, n, &w, &h, &c, keep ? 4 : 3), &stbi_image_free);
    if (!px) {
        err = image_failure_reason();
        return false;
    }
    out.w = w;
    out.h = h;
    if (keep) {
        const size_t np = (size_t) w * h;
        out.rgb.resize(np * 3);
        alpha->resize(np);
        const uint8_t* p = px.get();
        for (size_t i = 0; i < np; ++i) {
            out.rgb[i * 3] = p[i * 4];
            out.rgb[i * 3 + 1] = p[i * 4 + 1];
            out.rgb[i * 3 + 2] = p[i * 4 + 2];
            (*alpha)[i] = p[i * 4 + 3];
        }
    } else {
        out.rgb.assign(px.get(), px.get() + (size_t) w * h * 3);
        px.reset();
        out = upright(std::move(out), orientation(data, len));
    }
    return true;
}

void over_white(Image& img, const std::vector<uint8_t>& alpha) {
    for (size_t i = 0; i < alpha.size(); ++i)
        for (int c = 0; c < 3; ++c) {
            const int a = alpha[i], s = img.rgb[i * 3 + c];
            const int t = 255 * (255 - a) + s * a + 128;
            img.rgb[i * 3 + c] = (uint8_t) (((t >> 8) + t) >> 8);
        }
}

Size fit_size(int w, int h, const Geometry& g) {
    if (w <= 0 || h <= 0 || g.patch <= 0 || g.merge <= 0 || g.max_tokens <= 0) return {0, 0};
    const int64_t f = (int64_t) g.patch * g.merge;
    const int64_t min_px = (int64_t) std::max(0, g.min_tokens) * f * f, max_px = (int64_t) g.max_tokens * f * f;
    // the reference smart_resize's arithmetic: doubles, and Python round() (nearbyint rounds half to even in the
    // default rounding mode)
    auto round_f = [f](double x) { return (int64_t) std::nearbyint(x / (double) f) * f; };
    auto ceil_f = [f](double x) { return (int64_t) std::ceil(x / (double) f) * f; };
    auto floor_f = [f](double x) { return (int64_t) std::floor(x / (double) f) * f; };
    int64_t wb = round_f((double) w), hb = round_f((double) h);
    if (hb * wb > max_px) {
        const double beta = std::sqrt((double) h * (double) w / (double) max_px);
        hb = std::max(f, floor_f((double) h / beta));
        wb = std::max(f, floor_f((double) w / beta));
    } else if (hb * wb < min_px) {
        const double beta = std::sqrt((double) min_px / ((double) h * (double) w));
        hb = ceil_f((double) h * beta);
        wb = ceil_f((double) w * beta);
    }
    hb = std::max(f, hb);
    wb = std::max(f, wb);
    // Clamping one axis up to `f` (or extreme aspect ratios) can push the product past max_tokens; shrink until it fits.
    while ((hb / f) * (wb / f) > g.max_tokens) {
        if (hb == f && wb == f) break;
        if (hb == f) {
            wb = std::max(f, (int64_t) g.max_tokens * f);
        } else if (wb == f) {
            hb = std::max(f, (int64_t) g.max_tokens * f);
        } else {
            const double beta = std::sqrt((double) hb * (double) wb / (double) max_px);
            const int64_t h2 = std::max(f, floor_f((double) hb / beta));
            const int64_t w2 = std::max(f, floor_f((double) wb / beta));
            if (h2 == hb && w2 == wb) {
                if (hb > wb) hb -= f; else wb -= f;
            } else {
                hb = h2;
                wb = w2;
            }
        }
    }
    return {(int) wb, (int) hb};
}

namespace {

double cubic(double x) {
    constexpr double a = -0.5;
    x = std::fabs(x);
    if (x < 1.0) return ((a + 2.0) * x - (a + 3.0)) * x * x + 1;
    if (x < 2.0) return (((x - 5) * x + 8) * x - 4) * a;
    return 0.0;
}

inline uint8_t clip8(int v) { return (uint8_t) (v < 0 ? 0 : v > 255 ? 255 : v); }

#if defined(BASALT_ARCH_X86)
bool use_avx2() {
    static const bool ok = basalt::platform::cpu_has_avx2();
    return ok;
}
#endif

}  // namespace

namespace detail {

Taps make_taps(int in, int out) {
    const double scale = (double) in / out;
    const double fscale = std::max(1.0, scale);
    const double support = 2.0 * fscale;
    Taps t;
    t.ksize = (int) std::ceil(support) * 2 + 1;
    t.start.resize(out);
    t.count.resize(out);
    t.w.assign((size_t) out * t.ksize, 0);
    std::vector<double> tmp(t.ksize);
    int max_cnt = 0;
    for (int o = 0; o < out; ++o) {
        const double center = (o + 0.5) * scale;
        int lo = (int) (center - support + 0.5);
        int hi = (int) (center + support + 0.5);
        lo = std::max(lo, 0);
        hi = std::min(hi, in) - lo;
        const double ss = 1.0 / fscale;
        double sum = 0.0;
        for (int i = 0; i < hi; ++i) {
            tmp[i] = cubic((i + lo - center + 0.5) * ss);
            sum += tmp[i];
        }
        for (int i = 0; i < hi; ++i) {
            const double v = sum != 0.0 ? tmp[i] / sum : tmp[i];
            const double s = v * (double) (1 << kBicubicBits);
            t.w[(size_t) o * t.ksize + i] = (int32_t) (s + (v < 0 ? -0.5 : 0.5));
        }
        t.start[o] = lo;
        t.count[o] = hi;
        if (hi > max_cnt) max_cnt = hi;
    }
    t.max_count = max_cnt;
    return t;
}

void resample_x_scalar(const uint8_t* src, uint8_t* dst, int iw, int ih, int ow, const Taps& t) {
    for (int y = 0; y < ih; ++y) {
        const uint8_t* row = src + (size_t) y * iw * 3;
        uint8_t* d = dst + (size_t) y * ow * 3;
        for (int x = 0; x < ow; ++x) {
            const int32_t* k = &t.w[(size_t) x * t.ksize];
            const uint8_t* p = row + (size_t) t.start[x] * 3;
            int32_t s0 = 1 << (kBicubicBits - 1), s1 = s0, s2 = s0;
            for (int i = 0; i < t.count[x]; ++i, p += 3) {
                const int32_t w = k[i];
                s0 += p[0] * w;
                s1 += p[1] * w;
                s2 += p[2] * w;
            }
            d[x * 3] = clip8(s0 >> kBicubicBits);
            d[x * 3 + 1] = clip8(s1 >> kBicubicBits);
            d[x * 3 + 2] = clip8(s2 >> kBicubicBits);
        }
    }
}

void resample_y_row_ring_scalar(const uint8_t* ring, int ring_cap, int start_slot, int cnt,
                                const int32_t* k, uint8_t* dst_row, size_t row_bytes) {
    constexpr size_t kTile = 256;
    const int n0 = std::min(cnt, ring_cap - start_slot);
    const int n1 = cnt - n0;
    const uint8_t* base0 = ring + (size_t) start_slot * row_bytes;
    int32_t acc[kTile];
    for (size_t j0 = 0; j0 < row_bytes; j0 += kTile) {
        const size_t len = std::min(kTile, row_bytes - j0);
        for (size_t j = 0; j < len; ++j) acc[j] = 1 << (kBicubicBits - 1);
        auto accum_seg = [&](const uint8_t* base, const int32_t* ks, int n) {
            int i = 0;
            for (; i + 4 <= n; i += 4) {
                const uint8_t* s0 = base + (size_t) i * row_bytes + j0;
                const uint8_t* s1 = s0 + row_bytes;
                const uint8_t* s2 = s1 + row_bytes;
                const uint8_t* s3 = s2 + row_bytes;
                const int32_t k0 = ks[i], k1 = ks[i + 1], k2 = ks[i + 2], k3 = ks[i + 3];
                for (size_t j = 0; j < len; ++j)
                    acc[j] += s0[j] * k0 + s1[j] * k1 + s2[j] * k2 + s3[j] * k3;
            }
            for (; i < n; ++i) {
                const uint8_t* s = base + (size_t) i * row_bytes + j0;
                const int32_t ki = ks[i];
                for (size_t j = 0; j < len; ++j) acc[j] += s[j] * ki;
            }
        };
        accum_seg(base0, k, n0);
        if (n1 > 0) accum_seg(ring, k + n0, n1);
        for (size_t j = 0; j < len; ++j) dst_row[j0 + j] = clip8(acc[j] >> kBicubicBits);
    }
}

void resample_y_scalar(const uint8_t* src, uint8_t* dst, int iw, int oh, const Taps& t) {
    const size_t row = (size_t) iw * 3;
    for (int y = 0; y < oh; ++y) {
        const uint8_t* base = src + (size_t) t.start[y] * row;
        resample_y_row_ring_scalar(base, t.count[y], 0, t.count[y],
                                   &t.w[(size_t) y * t.ksize], dst + (size_t) y * row, row);
    }
}

}  // namespace detail

namespace {

void resample_x(const uint8_t* src, uint8_t* dst, int iw, int ih, int ow, const Taps& t) {
#if defined(BASALT_ARCH_X86)
    if (use_avx2()) { detail::resample_x_avx2(src, dst, iw, ih, ow, t); return; }
#endif
    detail::resample_x_scalar(src, dst, iw, ih, ow, t);
}

void resample_y(const uint8_t* src, uint8_t* dst, int iw, int oh, const Taps& t) {
#if defined(BASALT_ARCH_X86)
    if (use_avx2()) { detail::resample_y_avx2(src, dst, iw, oh, t); return; }
#endif
    detail::resample_y_scalar(src, dst, iw, oh, t);
}

void resample_y_row_ring(const uint8_t* ring, int ring_cap, int start_slot, int cnt,
                         const int32_t* k, uint8_t* dst_row, size_t row_bytes) {
#if defined(BASALT_ARCH_X86)
    if (use_avx2()) {
        detail::resample_y_row_ring_avx2(ring, ring_cap, start_slot, cnt, k, dst_row, row_bytes);
        return;
    }
#endif
    detail::resample_y_row_ring_scalar(ring, ring_cap, start_slot, cnt, k, dst_row, row_bytes);
}

}  // namespace

Image resample(const Image& s, int ow, int oh, const std::function<Taps(int in, int out)>& taps) {
    Image d;
    d.w = ow;
    d.h = oh;
    const bool hx = ow != s.w, hy = oh != s.h;
    if (hx && hy) {
        // horizontal pass first, as torchvision's resize (the processors' own) and Pillow up to 12.3 do; Pillow 13 runs
        // the vertical pass first when the height shrinks by more than twice what the width does.
        // Stream 8-row horizontal batches through an L2-resident ring buffer instead of materialising the full ow x s.h
        // intermediate image, keeping the exact same uint8 intermediate values byte for byte.
        const Taps tx = taps(s.w, ow), ty = taps(s.h, oh);
        d.rgb.resize((size_t) ow * oh * 3);
        if (s.w <= 0 || s.h <= 0 || ow <= 0 || oh <= 0) return d;
        const int ring_cap = std::min(s.h, (ty.max_count + 15) & ~7);
        const size_t src_row = (size_t) s.w * 3;
        const size_t mid_row = (size_t) ow * 3;
        auto ring = std::make_unique_for_overwrite<uint8_t[]>((size_t) ring_cap * mid_row);
        int produced = 0;
        for (int y = 0; y < oh; ++y) {
            const int need = ty.start[y] + ty.count[y];
            while (produced < need) {
                const int batch = std::min(8, s.h - produced);
                const int slot = produced % ring_cap;
                resample_x(s.rgb.data() + (size_t) produced * src_row,
                           ring.get() + (size_t) slot * mid_row, s.w, batch, ow, tx);
                produced += batch;
            }
            resample_y_row_ring(ring.get(), ring_cap, ty.start[y] % ring_cap, ty.count[y],
                                &ty.w[(size_t) y * ty.ksize], d.rgb.data() + (size_t) y * mid_row, mid_row);
        }
    } else if (hx) {
        d.rgb.resize((size_t) ow * s.h * 3);
        resample_x(s.rgb.data(), d.rgb.data(), s.w, s.h, ow, taps(s.w, ow));
    } else if (hy) {
        d.rgb.resize((size_t) s.w * oh * 3);
        resample_y(s.rgb.data(), d.rgb.data(), s.w, oh, taps(s.h, oh));
    } else {
        d.rgb = s.rgb;
    }
    return d;
}

Image resize_bicubic_to(const Image& src, int w, int h) { return resample(src, w, h, detail::make_taps); }

Image to_canvas(const Image& src, Size target) { return resize_bicubic_to(src, target.w, target.h); }

void normalize_planar(const Image& c, std::vector<float>& out) {
    const size_t n = (size_t) c.w * c.h;
    out.resize(n * 3);
    for (size_t i = 0; i < n; ++i)
        for (int ch = 0; ch < 3; ++ch) out[ch * n + i] = ((float) c.rgb[i * 3 + ch] - 127.5f) / 127.5f;
}

void patchify(const std::vector<float>& planar, Size canvas, const Geometry& g, std::vector<float>& out) {
    const int P = g.patch, gx = canvas.w / P, gy = canvas.h / P, m = g.merge;
    const size_t plane = (size_t) canvas.w * canvas.h, row = (size_t) 3 * P * P;
    out.resize((size_t) gx * gy * row);
    size_t n = 0;
    for (int yb = 0; yb < gy; yb += m)
        for (int xb = 0; xb < gx; xb += m)
            for (int dy = 0; dy < m; ++dy)
                for (int dx = 0; dx < m; ++dx, ++n) {
                    float* d = &out[n * row];
                    for (int c = 0; c < 3; ++c)
                        for (int ky = 0; ky < P; ++ky)
                            std::copy_n(&planar[c * plane + (size_t) ((yb + dy) * P + ky) * canvas.w + (xb + dx) * P], P,
                                        d + ((size_t) c * P + ky) * P);
                }
}

Size padded_canvas(int w, int h, const Geometry& g) {
    const int f = g.patch * g.merge;
    return {(w + f - 1) / f * f, (h + f - 1) / f * f};
}

void patchify_padded(const Image& img, const Geometry& g, const float mean[3], const float std[3], std::vector<float>& out) {
    const Size canvas = padded_canvas(img.w, img.h, g);
    const int P = g.patch, gx = canvas.w / P, gy = canvas.h / P, m = g.merge;
    const size_t row = (size_t) 3 * P * P;
    // round to nearest even bf16, as the device's __float2bfloat16_rn (no NaN reaches here)
    const auto bf16 = [](float f) {
        uint32_t u;
        std::memcpy(&u, &f, 4);
        u = (u + 0x7FFFu + ((u >> 16) & 1u)) & 0xFFFF0000u;
        std::memcpy(&f, &u, 4);
        return f;
    };
    float cm[3], cs[3];
    for (int c = 0; c < 3; ++c) { cm[c] = bf16(kClipMean[c]); cs[c] = bf16(kClipStd[c]); }
    out.resize((size_t) gx * gy * row);
    size_t n = 0;
    for (int yb = 0; yb < gy; yb += m)
        for (int xb = 0; xb < gx; xb += m)
            for (int dy = 0; dy < m; ++dy)
                for (int dx = 0; dx < m; ++dx, ++n) {
                    float* d = &out[n * row];
                    for (int c = 0; c < 3; ++c)
                        for (int ky = 0; ky < P; ++ky)
                            for (int kx = 0; kx < P; ++kx) {
                                const int X = (xb + dx) * P + kx, Y = (yb + dy) * P + ky;
                                const float v = X < img.w && Y < img.h ? (float) img.rgb[((size_t) Y * img.w + X) * 3 + c] : -1.0f;
                                const float x = bf16((v / 255.0f - kClipMean[c]) / kClipStd[c]);
                                d[((size_t) c * P + ky) * P + kx] = bf16((x * cs[c] + cm[c] - mean[c]) / std[c]);
                            }
                }
}

}  // namespace basalt::vision
