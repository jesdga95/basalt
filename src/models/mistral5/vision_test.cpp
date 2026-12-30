// src/models/mistral5/vision_test.cpp - a picture's plan and preprocessing against mistral_common 1.13.1's ImageEncoder
// (its cell grid, its block of tokens, and the processed array's sums and three sampled values) for three synthetic
// pictures: one upscaled to its cells, one within the limit, one shrunk to 1,540 pixels.
#include "basalt/platform/memory.hpp"
#include "models/mistral5/vision.hpp"

#include <cmath>
#include <cstdio>
#include <cstring>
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
    // Q8_0 blocks at the end of the buffer become BF16 over it
    std::vector<uint8_t> buf(3 * 64);
    const uint16_t scale[3] = {0x3c00, 0x2000, 0xc000};   // 1, 2^-7, -2
    const float d[3] = {1.f, 0.0078125f, -2.f};
    auto code = [](int b, int i) { return (int8_t) (i == 0 ? -127 : i == 1 ? 127 : i * 4 - 60 + b); };
    for (int b = 0; b < 3; ++b) {
        uint8_t* q = buf.data() + 3 * 64 - 3 * 34 + b * 34;
        std::memcpy(q, &scale[b], 2);
        for (int i = 0; i < 32; ++i) q[2 + i] = (uint8_t) code(b, i);
    }
    q8_0_tail_to_bf16(buf.data(), 96);
    int wrong = 0;
    for (int b = 0; b < 3; ++b)
        for (int i = 0; i < 32; ++i) {
            uint16_t got;
            std::memcpy(&got, buf.data() + (b * 32 + i) * 2, 2);
            const float want = d[b] * (float) code(b, i);   // seven bits and a sign: exact in BF16
            uint32_t u;
            std::memcpy(&u, &want, 4);
            wrong += got != (uint16_t) (u >> 16) || (u & 0xffffu);
        }
    // Halfway between adjacent BF16 values, round toward the even mantissa on either side of zero.
    for (const uint16_t h : {0x3c04, 0x3c0c}) {
        uint8_t block[64] = {};
        std::memcpy(block + 30, &h, 2);
        block[32] = 1;
        block[33] = 0xff;
        q8_0_tail_to_bf16(block, 32);
        uint16_t pair[2];
        std::memcpy(pair, block, sizeof pair);
        const uint16_t even = h == 0x3c04 ? 0x3f80 : 0x3f82;
        wrong += pair[0] != even || pair[1] != (even | 0x8000);
    }
    std::printf("%s Q8_0 matrix to BF16 in place: %d wrong\n", wrong ? "FAIL" : "ok", wrong);
    fail += wrong != 0;
    return fail ? 1 : 0;
}
