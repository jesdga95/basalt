// src/models/mistral5/vision_test.cpp - a picture's plan and preprocessing against mistral_common 1.13.1's ImageEncoder
// (its cell grid, its block of tokens, and the processed array's sums and three sampled values) for three synthetic
// pictures: one upscaled to its cells, one within the limit, one shrunk to 1,540 pixels.
#include "basalt/platform/memory.hpp"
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

bool test_weights() {
    // Includes both halfway cases at the bottom of the scaled FP16 range, signed zeros and its largest normal binade.
    std::vector<uint16_t> w = {0, 0x8000, 0x2c00, 0xac80, 0x2cc0, 0x3f80, 0xbf80, 0x4044};
    const std::vector<uint16_t> want = {0, 0x8000, 0, 0x8001, 2, 0x7400, 0xf400, 0x7a20};
    float scale = 0.f;
    if (!stage_vision_weights(w.data(), w.size(), scale) || scale != std::ldexp(1.f, -14) || w != want) return false;
    uint16_t peak = 0xff7f;
    if (!stage_vision_weights(&peak, 1, scale) || scale != std::ldexp(1.f, 112) || peak != 0xfbf8) return false;
    uint16_t tiny = 0x3380;
    if (!stage_vision_weights(&tiny, 1, scale) || scale != std::ldexp(1.f, -24) || tiny != 0x3c00) return false;
    // Both signs, a small weight in the middle and a peak in the tail. All blocks must use the same scale.
    std::vector<uint16_t> mixed(2051, 0x3f80), converted(2051, 0x7400);
    mixed[7] = 0xbf80;
    converted[7] = 0xf400;
    mixed[1200] = 0x2cc0;
    converted[1200] = 2;
    mixed.back() = 0x4044;
    converted.back() = 0x7a20;
    if (!stage_vision_weights(mixed.data(), mixed.size(), scale) || mixed != converted) return false;
    for (uint16_t bad : {0x7f80, 0xff80, 0x7fc0}) {
        if (stage_vision_weights(&bad, 1, scale)) return false;
    }
    return true;
}

}  // namespace

int main() {
    // python: ImageEncoder(ImageConfig(14, 1540, spatial_merge_size=2), ...)(ImageChunk(image=PIL synth(w, h)))
    const Want wants[] = {
        {61, 37, 56, 84, 8, 2087.954102, 11963.003900, -1.803921, 1.271495, -1.560959},
        {900, 300, 308, 924, 374, 159636.004689, 762272.083145, -1.793648, 0.111563, -0.686893},
        {2000, 1000, 784, 1540, 1568, 678059.727529, 3233894.769391, -1.776178, 0.143664, 1.164397},
    };
    int fail = !test_weights();
    if (fail) std::printf("FAIL vision weight scaling\n");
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
    // Verify shared planner/loader decision for full-pin vs. 2-layer streaming ring.
    {
        Geometry g;
        g.n_embd = 3072;
        g.v_layers = 30;
        g.v_width = 2048;
        g.v_ff = 6144;
        g.v_patch = 14;
        const uint64_t full = ImageEncoder::staged_bytes_full(g);
        const uint64_t ring = ImageEncoder::staged_bytes_ring(g);
        const uint64_t kGiB = 1ull << 30;

        basalt::platform::HostMemory ample;
        ample.host_available = ample.host_pinnable = 16 * kGiB;
        ample.cgroup_available = ample.cgroup_limit = 16 * kGiB;
        ample.available = ample.pinnable = 16 * kGiB;
        const bool ok_ample = ImageEncoder::can_pin_all(g, ample, 4 * kGiB) &&
                              ImageEncoder::staged_bytes(g, ample, 4 * kGiB) == full;

        basalt::platform::HostMemory tight_leaf;
        tight_leaf.host_available = tight_leaf.host_pinnable = 16 * kGiB;
        tight_leaf.cgroup_available = tight_leaf.cgroup_limit = 1 * kGiB;
        tight_leaf.available = tight_leaf.pinnable = 1 * kGiB;
        const bool ok_leaf = !ImageEncoder::can_pin_all(g, tight_leaf, 0) &&
                             ImageEncoder::staged_bytes(g, tight_leaf, 0) == ring;

        basalt::platform::HostMemory tight_res;
        tight_res.host_available = tight_res.host_pinnable = 10 * kGiB;
        tight_res.cgroup_available = tight_res.cgroup_limit = 10 * kGiB;
        tight_res.available = tight_res.pinnable = 10 * kGiB;
        const bool ok_res = !ImageEncoder::can_pin_all(g, tight_res, 4 * kGiB) &&
                            ImageEncoder::staged_bytes(g, tight_res, 4 * kGiB) == ring;

        const bool ok_pin = full > ring && ok_ample && ok_leaf && ok_res;
        std::printf("%s pin budget: full=%.2f MiB ring=%.2f MiB ample=%d tight_leaf=%d tight_res=%d\n",
                    ok_pin ? "ok" : "FAIL", full / 1048576.0, ring / 1048576.0, ok_ample, ok_leaf, ok_res);
        fail += !ok_pin;
    }
    // the temporary device region sized from a picture's cells, for the Mistral 5 Nano vision geometry
    Geometry g{};
    g.n_embd = 3072;
    g.v_layers = 30;
    g.v_width = 2048;
    g.v_ff = 6144;
    g.v_heads = 16;
    g.v_patch = 14;
    g.v_image = 1540;
    g.v_merge = 2;
    struct Room {
        int w, h, cols, rows;
        uint64_t bytes;
    };
    const Room rooms[] = {
        {1540, 1540, 55, 55, 916275200ull},
        {1024, 1024, 37, 37, 590692352ull},
        {1280, 720, 46, 26, 556679168ull},
        {512, 512, 19, 19, 392511488ull},
    };
    const uint64_t most = ImageEncoder::region_bytes(g);
    for (const Room& t : rooms) {
        const ImagePlan p = plan_image(t.w, t.h, g.v_image);
        const uint64_t b = ImageEncoder::region_bytes(g, p.cols, p.rows);
        const bool ok = p.cols == t.cols && p.rows == t.rows && b == t.bytes && b <= most;
        std::printf("%s %dx%d: %dx%d cells, region %llu bytes\n", ok ? "ok" : "FAIL", t.w, t.h, p.cols, p.rows,
                    (unsigned long long) b);
        fail += !ok;
    }
    if (ImageEncoder::region_bytes(g, 55, 55) != most) {
        std::printf("FAIL largest plan: region %llu != %llu\n", (unsigned long long) ImageEncoder::region_bytes(g, 55, 55),
                    (unsigned long long) most);
        ++fail;
    }
    return fail ? 1 : 0;
}
