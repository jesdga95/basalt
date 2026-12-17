// src/models/mistral5/vision_test.cpp - a picture's plan and preprocessing against mistral_common 1.13.1's ImageEncoder
// (its cell grid, its block of tokens, and the processed array's sums and three sampled values) for three synthetic
// pictures: one upscaled to its cells, one within the limit, one shrunk to 1,540 pixels.
#include "models/mistral5/vision.hpp"

#include <cmath>
#include <cstdio>
#include <vector>

namespace {
using namespace basalt::models::mistral5;

basalt::vision::Image synth(int w, int h) {
    basalt::vision::Image im;
    im.w = w;
    im.h = h;
    im.rgb.resize((size_t) w * h * 3);
    for (int y = 0; y < h; ++y)
        for (int x = 0; x < w; ++x) {
            uint8_t* p = im.rgb.data() + ((size_t) y * w + x) * 3;
            p[0] = (uint8_t) ((x * 7 + y * 3) % 256);
            p[1] = (uint8_t) ((x * x + 5 * y) % 256);
            p[2] = (uint8_t) (((x ^ y) * 11) % 256);
        }
    return im;
}

struct Want {
    int w, h, ph, pw, tokens;
    double sum, abs, s0, s1, s2;
};

}  // namespace

int main() {
    // python: ImageEncoder(ImageConfig(14, 1540, spatial_merge_size=2), ...)(ImageChunk(image=PIL synth(w, h)))
    const Want wants[] = {
        {61, 37, 56, 84, 8, 2087.954102, 11963.003900, -1.803921, 1.271495, -1.560959},
        {900, 300, 308, 924, 374, 159636.004689, 762272.083145, -1.793648, 0.111563, -0.686893},
        {2000, 1000, 784, 1540, 1568, 678059.727529, 3233894.769391, -1.776178, 0.143664, 1.164397},
    };
    int fail = 0;
    for (const Want& t : wants) {
        const ImagePlan p = plan_image(t.w, t.h, 1540);
        std::vector<float> img;
        preprocess(synth(t.w, t.h), p, img);
        const int H = p.h(), W = p.w();
        double sum = 0, abs = 0;
        for (float v : img) {
            sum += v;
            abs += std::fabs(v);
        }
        const double s0 = img[0], s1 = img[(size_t) H * W + (size_t) (H / 2) * W + W / 3], s2 = img[(size_t) 3 * H * W - 1];
        const bool ok = H == t.ph && W == t.pw && p.block_rows() == t.tokens && img.size() == (size_t) 3 * H * W &&
                        std::fabs(abs - t.abs) < 1e-4 * t.abs && std::fabs(sum - t.sum) < 1e-4 * t.abs &&
                        std::fabs(s0 - t.s0) < 2e-3 && std::fabs(s1 - t.s1) < 2e-3 && std::fabs(s2 - t.s2) < 2e-3;
        std::printf("%s %dx%d: %dx%d, %d rows, sum %.4f (want %.4f), abs %.4f (want %.4f), samples %.5f %.5f %.5f\n",
                    ok ? "ok" : "FAIL", t.w, t.h, W, H, p.block_rows(), sum, t.sum, abs, t.abs, s0, s1, s2);
        fail += !ok;
    }
    return fail ? 1 : 0;
}
