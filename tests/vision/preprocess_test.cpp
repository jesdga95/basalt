// The image grid and canvas against the reference processor: sizes from transformers v4.57.1 smart_resize (Python
// round() ties to even, double arithmetic, no 32-pixel floor before the area check) and pixels from Pillow 13.0.0
// Image.resize(BICUBIC) of the same source, straight to the canvas with no padding.
#include "basalt/vision/preprocess.hpp"

#include "basalt/platform/compiler.hpp"
#include "preprocess_internal.hpp"

#include <algorithm>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstring>
#include <vector>
#include <stdexcept>

using namespace basalt::vision;

int main() {
    int failures = 0;
    // Odd dimensions and row padding must not become visible pixels.
    {
        const uint8_t y[] = {0, 127, 255, 42, 9, 18, 27, 42, 8, 16, 24, 42};
        const uint8_t uv[] = {128, 128, 128, 128, 0, 0, 128, 128, 128, 128, 0, 0};
        const auto rgb = detail::jpeg_nv12_rgb(3, 3, y, 4, uv, 6);
        if (rgb.size() != 27) return 1;
        for (size_t i = 0; i < rgb.size(); ++i)
            if (rgb[i] != y[(i / 9) * 4 + (i / 3) % 3]) ++failures;
        try {
            (void) detail::jpeg_nv12_rgb(3, 3, y, 4, uv, 3);
            ++failures;
        } catch (const std::invalid_argument&) {}
    }
    struct Case { int w, h, ow, oh; };
    const Case cases[] = {
        {1280, 720, 1280, 704},
        {720, 1280, 704, 1280},
        {784, 784, 768, 768},
        {752, 752, 768, 768},
        {400, 400, 384, 384},
        {1920, 1080, 1920, 1088},
        {3840, 2160, 2720, 1536},
        {67, 47, 128, 96},
        {1000, 10, 928, 32},
        {2872, 16, 1216, 32},
        {2721, 1595, 2656, 1536},
        {90, 5, 384, 32},
    };
    const Geometry g{16, 2, 8, 4096};
    for (const Case& c : cases) {
        const Size got = fit_size(c.w, c.h, g);
        if (got.w != c.ow || got.h != c.oh) {
            std::fprintf(stderr, "FAIL fit_size %dx%d (%d..%d tokens): %dx%d, want %dx%d\n", c.w, c.h, g.min_tokens,
                         g.max_tokens, got.w, got.h, c.ow, c.oh);
            ++failures;
        }
    }
    // the default geometry is the Qwen3-VL processors' (65,536 to 16,777,216 pixels, here capped at 4096 tokens): a picture
    // under the minimum is scaled up to it (grids from transformers 5.26's Qwen2VLImageProcessor, 16-pixel patches)
    {
        struct Small { int w, h, ow, oh; };
        const Small small[] = {{224, 224, 256, 256}, {67, 47, 320, 224}, {1000, 10, 2560, 32}, {640, 480, 640, 480}};
        for (const Small& c : small) {
            const Size got = fit_size(c.w, c.h, Geometry{});
            if (got.w != c.ow || got.h != c.oh) {
                std::fprintf(stderr, "FAIL fit_size %dx%d (default geometry): %dx%d, want %dx%d\n", c.w, c.h, got.w, got.h, c.ow, c.oh);
                ++failures;
            }
        }
        // the processor's fused rescale and normalise: (v - 127.5) / 127.5
        Image px{2, 1, {0, 128, 255, 255, 1, 127}};
        std::vector<float> planar;
        normalize_planar(px, planar);
        if (planar.size() != 6 || planar[0] != -1.0f || planar[1] != 1.0f || planar[2] != (128.0f - 127.5f) / 127.5f ||
            planar[3] != (1.0f - 127.5f) / 127.5f || planar[4] != 1.0f || planar[5] != (127.0f - 127.5f) / 127.5f) {
            std::fprintf(stderr, "FAIL normalize_planar: not (v - 127.5) / 127.5\n");
            ++failures;
        }
    }

    // Extreme aspect ratio must still stay within max_tokens, and min_tokens == 0 must not leave a zero side.
    {
        const Size extreme = fit_size(300000, 20, g);
        if (extreme.w <= 0 || extreme.h <= 0 || extreme.w % 32 != 0 || extreme.h % 32 != 0 ||
            (int64_t) (extreme.w / 32) * (extreme.h / 32) > g.max_tokens) {
            std::fprintf(stderr, "FAIL fit_size 300000x20 exceeded max_tokens: %dx%d\n", extreme.w, extreme.h);
            ++failures;
        }
        const Geometry g0{16, 2, 0, 4096};
        const Size thin = fit_size(100, 10, g0);
        if (thin.w < 32 || thin.h < 32 || thin.w % 32 != 0 || thin.h % 32 != 0) {
            std::fprintf(stderr, "FAIL fit_size 100x10 with min_tokens=0: %dx%d\n", thin.w, thin.h);
            ++failures;
        }
        const Geometry gbad{0, 2, 8, 4096};
        if (!(fit_size(100, 100, gbad) == Size{0, 0})) {
            std::fprintf(stderr, "FAIL fit_size accepted patch == 0\n");
            ++failures;
        }
    }

    // a source that is neither constant nor separable, one side down and one up; one canvas row per line
    Image src{13, 7, std::vector<uint8_t>(13 * 7 * 3)};
    for (int y = 0; y < src.h; ++y)
        for (int x = 0; x < src.w; ++x)
            for (int ch = 0; ch < 3; ++ch)
                src.rgb[((size_t) y * src.w + x) * 3 + ch] =
                    (uint8_t) ((x * 7 + y * 13 + ch * 50 + (x * y) % 31) & 255);
    const std::vector<uint8_t> want = {
          3,  53, 103,  18,  68, 118,  33,  83, 133,  49,  99, 149,  64, 114, 164,  79, 129, 179,
         11,  61, 111,  27,  77, 127,  42,  92, 142,  59, 109, 159,  75, 125, 175,  91, 141, 191,
         22,  72, 122,  39,  89, 139,  57, 107, 157,  75, 125, 175,  93, 143, 193, 111, 161, 211,
         31,  81, 131,  49,  99, 149,  69, 119, 169,  89, 139, 189, 109, 159, 209, 127, 177, 227,
         40,  90, 140,  60, 110, 160,  82, 132, 182, 104, 154, 204, 126, 176, 226, 126, 176, 226,
         50, 100, 150,  72, 122, 172,  95, 145, 195, 114, 164, 214, 129, 179, 229, 131, 181, 240,
         60, 110, 160,  83, 133, 183, 108, 158, 208, 120, 170, 220, 122, 172, 222, 147, 197, 241,
         70, 120, 170,  94, 144, 194, 121, 171, 221, 124, 174, 226, 139, 189, 244, 166, 216,  91,
         80, 130, 180, 107, 157, 207, 131, 181, 231, 132, 182, 234, 157, 207, 151, 171, 221,  15,
         87, 137, 187, 115, 165, 215, 136, 186, 236, 139, 189, 240, 168, 218,  43, 168, 218,   2,
    };
    const Image got = to_canvas(src, {6, 10});
    if (got.w != 6 || got.h != 10 || got.rgb != want) {
        std::fprintf(stderr, "FAIL to_canvas 13x7 -> 6x10: %dx%d, %zu bytes, not Pillow's pixels\n", got.w, got.h,
                     got.rgb.size());
        ++failures;
    }

    // a picture at the top left of whole merge groups (4-pixel patches, 8-pixel groups: 11 x 5 on 16 x 8), -1 past it on the
    // 0-255 scale, each value (v - 255 mean) / (255 std); rows in merge order, each channel, row, column
    {
        Image pic{11, 5, std::vector<uint8_t>(11 * 5 * 3)};
        for (size_t i = 0; i < pic.rgb.size(); ++i) pic.rgb[i] = (uint8_t) ((i * 37) % 256);
        const Geometry pg{4, 2, 1, 4096};
        const float mean[3] = {0.5f, 0.25f, 0.5f}, sd[3] = {0.5f, 0.5f, 0.25f};
        std::vector<float> rows;
        patchify_padded(pic, pg, mean, sd, rows);
        const Size c = padded_canvas(pic.w, pic.h, pg);
        auto value = [&](int x, int y, int ch) {   // where pixel (x, y) of channel ch sits in the rows
            const int px = x / 4, py = y / 4, grp = (py / 2) * 2 + px / 2, n = grp * 4 + (py % 2) * 2 + px % 2;
            return rows[(size_t) n * 48 + (size_t) (ch * 4 + y % 4) * 4 + x % 4];
        };
        const auto bf16 = [](float f) {
            uint32_t u;
            std::memcpy(&u, &f, 4);
            u = (u + 0x7FFFu + ((u >> 16) & 1u)) & 0xFFFF0000u;
            std::memcpy(&f, &u, 4);
            return f;
        };
        // the reference's pixel: CLIP-normalised to bf16, then the encoder's mean and std (0-1 scale), rounded again;
        // within bf16 rounding of the one affine step (v - 255 mean) / (255 std)
        bool near = true;
        const auto ref = [&](float v, int ch) {
            const float x = bf16((v / 255.0f - kClipMean[ch]) / kClipStd[ch]);
            const float out = bf16((x * bf16(kClipStd[ch]) + bf16(kClipMean[ch]) - mean[ch]) / sd[ch]);
            near = near && std::fabs(out - (v - 255.0f * mean[ch]) / (255.0f * sd[ch])) <= 4.0f / 64;
            return out;
        };
        const float in = ref((float) pic.rgb[((size_t) 1 * 11 + 5) * 3 + 2], 2);   // pixel (5, 1), channel 2
        if (c.w != 16 || c.h != 8 || rows.size() != (size_t) 8 * 48 || value(5, 1, 2) != in ||
            value(12, 1, 0) != ref(-1.0f, 0) || value(3, 6, 1) != ref(-1.0f, 1) || value(15, 7, 2) != ref(-1.0f, 2) ||
            !near) {
            std::fprintf(stderr, "FAIL patchify_padded 11x5 on 16x8: the canvas, a pixel or the padding\n");
            ++failures;
        }
    }

    // Direct scalar vs AVX2 bit-exactness (0 byte diffs) across upscale, downscale, odd dimensions,
    // horizontal-only, vertical-only, L1/ring tile boundaries, extreme >512-tap shrink, and 0/255 checkerboards
    // that trigger bicubic overshoot (>255) and undershoot (<0) clamping.
    {
        auto make_pattern = [](int w, int h, int mode) {
            Image img{w, h, std::vector<uint8_t>((size_t) w * h * 3)};
            for (int y = 0; y < h; ++y) {
                for (int x = 0; x < w; ++x) {
                    const size_t idx = ((size_t) y * w + x) * 3;
                    if (mode == 0) {
                        // Extreme 0/255 1px & 2px checkerboards + sharp stripes for maximum cubic ringing.
                        const bool c1 = ((x ^ y) & 1) != 0;
                        const bool c2 = (((x >> 1) ^ (y >> 1)) & 1) != 0;
                        img.rgb[idx] = c1 ? 255 : 0;
                        img.rgb[idx + 1] = c2 ? 0 : 255;
                        img.rgb[idx + 2] = (((x / 3) + (y / 3)) & 1) ? 255 : 0;
                    } else {
                        // Rich non-separable pattern spanning all 0..255 values.
                        const uint32_t h32 = (uint32_t) (x * 73856093u ^ y * 19349663u ^ 0x9e3779b9u);
                        img.rgb[idx] = (uint8_t) ((x * 7 + y * 13 + (h32 & 63)) & 255);
                        img.rgb[idx + 1] = (uint8_t) ((x * 11 + y * 5 + ((h32 >> 8) & 127)) & 255);
                        img.rgb[idx + 2] = (uint8_t) ((x * 19 + y * 17 + ((h32 >> 16) & 255)) & 255);
                    }
                }
            }
            return img;
        };

        auto ref_resize_2pass_scalar = [](const Image& s, int ow, int oh) {
            std::vector<uint8_t> out;
            const bool hx = ow != s.w, hy = oh != s.h;
            if (hx && hy) {
                std::vector<uint8_t> mid((size_t) ow * s.h * 3);
                detail::resample_x_scalar(s.rgb.data(), mid.data(), s.w, s.h, ow, detail::make_taps(s.w, ow));
                out.resize((size_t) ow * oh * 3);
                detail::resample_y_scalar(mid.data(), out.data(), ow, oh, detail::make_taps(s.h, oh));
            } else if (hx) {
                out.resize((size_t) ow * s.h * 3);
                detail::resample_x_scalar(s.rgb.data(), out.data(), s.w, s.h, ow, detail::make_taps(s.w, ow));
            } else if (hy) {
                out.resize((size_t) s.w * oh * 3);
                detail::resample_y_scalar(s.rgb.data(), out.data(), s.w, oh, detail::make_taps(s.h, oh));
            } else {
                out = s.rgb;
            }
            return out;
        };

        struct ResizeCase { int iw, ih, ow, oh; const char* tag; };
        const ResizeCase rcases[] = {
            {1, 1, 1, 1, "id_1x1"},
            {1, 1, 5, 7, "up_1x1"},
            {5, 5, 1, 1, "down_to_1x1"},
            {2, 3, 7, 11, "up_tiny"},
            {5, 7, 3, 4, "down_tiny"},
            {17, 1, 9, 1, "horiz_1row"},
            {1, 17, 1, 9, "vert_1col"},
            {11, 17, 11, 7, "vert_row33"},
            {19, 17, 19, 9, "vert_row57"},
            {23, 17, 23, 9, "vert_row69"},
            {31, 17, 31, 9, "vert_row93"},
            {37, 17, 37, 9, "vert_row111"},
            {37, 29, 113, 89, "up_odd_2d"},
            {64, 64, 128, 128, "up_2x"},
            {53, 41, 159, 41, "horiz_up_3x"},
            {41, 53, 41, 159, "vert_up_3x"},
            {600, 120, 300, 60, "down_2x_tiles"},
            {700, 140, 137, 53, "down_heavy_odd"},
            {601, 25, 283, 25, "horiz_down_tiles"},
            {97, 211, 289, 83, "upx_downy"},
            {613, 43, 197, 91, "downx_upy"},
            {1200, 17, 2, 17, "horiz_heap_tile"},
        };

        bool saw_clamped_zero = false, saw_clamped_255 = false;
        for (const ResizeCase& rc : rcases) {
            for (int mode = 0; mode < 2; ++mode) {
                const Image in = make_pattern(rc.iw, rc.ih, mode);
                const std::vector<uint8_t> ref = ref_resize_2pass_scalar(in, rc.ow, rc.oh);
                const Image got_api = resize_bicubic_to(in, rc.ow, rc.oh);
                if (got_api.w != rc.ow || got_api.h != rc.oh || got_api.rgb != ref) {
                    size_t diffs = 0;
                    for (size_t i = 0; i < std::min(ref.size(), got_api.rgb.size()); ++i)
                        if (ref[i] != got_api.rgb[i]) ++diffs;
                    std::fprintf(stderr, "FAIL resize_bicubic_to %s (mode %d) %dx%d->%dx%d: %zu byte diffs\n",
                                 rc.tag, mode, rc.iw, rc.ih, rc.ow, rc.oh, diffs);
                    ++failures;
                }
                if (mode == 0) {
                    for (uint8_t b : got_api.rgb) {
                        if (b == 0) saw_clamped_zero = true;
                        if (b == 255) saw_clamped_255 = true;
                    }
                }
#if defined(BASALT_ARCH_X86)
                if (basalt::platform::cpu_has_avx2()) {
                    if (rc.ow != rc.iw) {
                        const auto tx = detail::make_taps(rc.iw, rc.ow);
                        std::vector<uint8_t> sx((size_t) rc.ow * rc.ih * 3), ax((size_t) rc.ow * rc.ih * 3);
                        detail::resample_x_scalar(in.rgb.data(), sx.data(), rc.iw, rc.ih, rc.ow, tx);
                        detail::resample_x_avx2(in.rgb.data(), ax.data(), rc.iw, rc.ih, rc.ow, tx);
                        if (sx != ax) {
                            std::fprintf(stderr, "FAIL resample_x scalar vs avx2 %s (mode %d) %dx%d->%d\n",
                                         rc.tag, mode, rc.iw, rc.ih, rc.ow);
                            ++failures;
                        }
                    }
                    if (rc.oh != rc.ih) {
                        const auto ty = detail::make_taps(rc.ih, rc.oh);
                        std::vector<uint8_t> sy((size_t) rc.iw * rc.oh * 3), ay((size_t) rc.iw * rc.oh * 3);
                        detail::resample_y_scalar(in.rgb.data(), sy.data(), rc.iw, rc.oh, ty);
                        detail::resample_y_avx2(in.rgb.data(), ay.data(), rc.iw, rc.oh, ty);
                        if (sy != ay) {
                            std::fprintf(stderr, "FAIL resample_y scalar vs avx2 %s (mode %d) %dx%d->%d\n",
                                         rc.tag, mode, rc.iw, rc.ih, rc.oh);
                            ++failures;
                        }
                    }
                }
#endif
            }
        }
        if (!saw_clamped_zero || !saw_clamped_255) {
            std::fprintf(stderr, "FAIL checkerboard test did not exercise both 0 and 255 clamping\n");
            ++failures;
        }
    }

    // another kernel's taps, the sizes of a sample's weights summing to 1.95: black and white pixels give what 64-bit sums do
    {
        const double k[5] = {-0.2375, 0.4, 0.675, 0.4, -0.2375};
        const auto five = [&](int in, int out) {
            Taps t;
            t.ksize = t.max_count = 5;
            for (int o = 0; o < out; ++o) {
                t.start.push_back(std::min(o * in / out, in - 5));
                t.count.push_back(5);
                for (const double v : k) t.w.push_back((int32_t) std::lround(v * (1 << Taps::kBits)));
            }
            return t;
        };
        struct Case { int iw, ih, ow, oh; };
        for (const Case& c : {Case{61, 43, 97, 29}, Case{61, 43, 40, 90}, Case{61, 43, 61, 29}, Case{61, 43, 97, 43}}) {
            Image in{c.iw, c.ih, std::vector<uint8_t>((size_t) c.iw * c.ih * 3)};
            for (size_t i = 0; i < in.rgb.size(); ++i) in.rgb[i] = (i * 2654435761u >> 13 & 3) != 0 ? 255 : 0;
            std::vector<uint8_t> want = in.rgb;
            int w = c.iw, h = c.ih;
            for (const bool across : {true, false}) {
                if (across ? c.ow == c.iw : c.oh == c.ih) continue;
                const Taps t = across ? five(c.iw, c.ow) : five(c.ih, c.oh);
                const int W = across ? c.ow : w, H = across ? h : c.oh;
                std::vector<uint8_t> next((size_t) W * H * 3);
                for (int y = 0; y < H; ++y)
                    for (int x = 0; x < W; ++x)
                        for (int ch = 0; ch < 3; ++ch) {
                            const int o = across ? x : y;
                            int64_t sum = 1 << (Taps::kBits - 1);
                            for (int j = t.start[o]; j < t.start[o] + 5; ++j)
                                sum += (int64_t) want[((size_t) (across ? y : j) * w + (across ? j : x)) * 3 + ch] * t.w[o * 5 + j - t.start[o]];
                            next[((size_t) y * W + x) * 3 + ch] = (uint8_t) std::clamp<int64_t>(sum >> Taps::kBits, 0, 255);
                        }
                want = std::move(next);
                w = W;
                h = H;
            }
            if (resample(in, c.ow, c.oh, five).rgb != want) {
                std::fprintf(stderr, "FAIL resample %dx%d->%dx%d with five taps a sample\n", c.iw, c.ih, c.ow, c.oh);
                ++failures;
            }
        }
    }

    if (failures) {
        std::fprintf(stderr, "preprocess_test: %d failures\n", failures);
        return 1;
    }
    std::puts("preprocess_test: passed");
}
