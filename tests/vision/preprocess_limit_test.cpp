// tests/vision/preprocess_limit_test.cpp - the decode guard refuses a picture past the pixel budget before decoding.
//
// A PNG's IHDR alone says how many pixels the file claims, so the refusal happens without allocating a pixel buffer.
// The IDAT below is a stored deflate block of the one row a 1x1 image has, which keeps the accepted case a real
// decode rather than a header-only file.
#include "basalt/platform/file.hpp"
#include "basalt/vision/encoder_cpu.hpp"
#include "basalt/vision/mmproj.hpp"
#include "basalt/vision/preprocess.hpp"

#include <cstdint>
#include <cstdio>
#include <cstring>
#include <string>
#include <vector>

using namespace basalt::vision;

namespace {

uint32_t crc32(const uint8_t* p, size_t n) {
    uint32_t c = 0xffffffffu;
    while (n-- > 0) {
        c ^= *p++;
        for (int k = 0; k < 8; ++k) {
            const uint32_t low = c & 1u;
            c >>= 1;
            if (low != 0) c ^= 0xedb88320u;
        }
    }
    return ~c;
}

uint32_t adler32(const uint8_t* p, size_t n) {
    uint32_t a = 1, b = 0;
    while (n-- > 0) {
        a = (a + *p++) % 65521;
        b = (b + a) % 65521;
    }
    return (b << 16) | a;
}

struct Writer {
    std::vector<uint8_t> bytes;

    void be32(uint32_t v) {
        bytes.push_back((uint8_t) (v >> 24));
        bytes.push_back((uint8_t) (v >> 16));
        bytes.push_back((uint8_t) (v >> 8));
        bytes.push_back((uint8_t) v);
    }

    void chunk(const char* type, const std::vector<uint8_t>& data) {
        be32((uint32_t) data.size());
        const size_t start = bytes.size();
        bytes.insert(bytes.end(), type, type + 4);
        bytes.insert(bytes.end(), data.begin(), data.end());
        be32(crc32(bytes.data() + start, data.size() + 4));
    }
};

std::vector<uint8_t> png(int w, int h, const std::vector<uint8_t>& idat, uint8_t colour = 2) {
    Writer p;
    const uint8_t sig[8] = {0x89, 'P', 'N', 'G', 0x0d, 0x0a, 0x1a, 0x0a};
    p.bytes.assign(sig, sig + 8);
    const std::vector<uint8_t> ihdr = {(uint8_t) (w >> 24), (uint8_t) (w >> 16), (uint8_t) (w >> 8), (uint8_t) w,
                                       (uint8_t) (h >> 24), (uint8_t) (h >> 16), (uint8_t) (h >> 8), (uint8_t) h,
                                       8, colour, 0, 0, 0};
    p.chunk("IHDR", ihdr);
    p.chunk("IDAT", idat);
    p.chunk("IEND", {});
    return p.bytes;
}

/// One filter-0 row in a stored deflate block, with its adler32.
std::vector<uint8_t> stored(const std::vector<uint8_t>& row) {
    const uint8_t n = (uint8_t) row.size();
    std::vector<uint8_t> idat = {0x78, 0x01, 0x01, n, 0x00, (uint8_t) ~n, 0xff};
    idat.insert(idat.end(), row.begin(), row.end());
    const uint32_t sum = adler32(row.data(), row.size());
    idat.push_back((uint8_t) (sum >> 24));
    idat.push_back((uint8_t) (sum >> 16));
    idat.push_back((uint8_t) (sum >> 8));
    idat.push_back((uint8_t) sum);
    return idat;
}

/// A 1x1 red RGB PNG.
std::vector<uint8_t> one_pixel() { return png(1, 1, stored({0x00, 0xff, 0x00, 0x00})); }

// A 9x1 progressive grayscale JPEG, eight black pixels and one white pixel in the next block.
// The scan marker can be read ahead while the bit buffer still holds the second block.
constexpr uint8_t kProgressiveJpeg[] = {
    0xff, 0xd8, 0xff, 0xe0, 0x00, 0x10, 0x4a, 0x46, 0x49, 0x46, 0x00, 0x01, 0x01, 0x00, 0x00, 0x01,
    0x00, 0x01, 0x00, 0x00, 0xff, 0xdb, 0x00, 0x43, 0x00, 0x01, 0x01, 0x01, 0x01, 0x01, 0x01, 0x01,
    0x01, 0x01, 0x01, 0x01, 0x01, 0x01, 0x01, 0x01, 0x01, 0x01, 0x01, 0x01, 0x01, 0x01, 0x01, 0x01,
    0x01, 0x01, 0x01, 0x01, 0x01, 0x01, 0x01, 0x01, 0x01, 0x01, 0x01, 0x01, 0x01, 0x01, 0x01, 0x01,
    0x01, 0x01, 0x01, 0x01, 0x01, 0x01, 0x01, 0x01, 0x01, 0x01, 0x01, 0x01, 0x01, 0x01, 0x01, 0x01,
    0x01, 0x01, 0x01, 0x01, 0x01, 0x01, 0x01, 0x01, 0x01, 0xff, 0xc2, 0x00, 0x0b, 0x08, 0x00, 0x01,
    0x00, 0x09, 0x01, 0x01, 0x11, 0x00, 0xff, 0xc4, 0x00, 0x14, 0x00, 0x01, 0x00, 0x00, 0x00, 0x00,
    0x00, 0x00, 0x00, 0x00, 0x00, 0x00, 0x00, 0x00, 0x00, 0x00, 0x00, 0x0a, 0xff, 0xda, 0x00, 0x08,
    0x01, 0x01, 0x00, 0x00, 0x00, 0x01, 0x3f, 0xef, 0xf3, 0xff, 0xc4, 0x00, 0x14, 0x10, 0x01, 0x00,
    0x00, 0x00, 0x00, 0x00, 0x00, 0x00, 0x00, 0x00, 0x00, 0x00, 0x00, 0x00, 0x00, 0x00, 0x10, 0xff,
    0xda, 0x00, 0x08, 0x01, 0x01, 0x00, 0x01, 0x05, 0x02, 0x3f, 0xff, 0xc4, 0x00, 0x14, 0x10, 0x01,
    0x00, 0x00, 0x00, 0x00, 0x00, 0x00, 0x00, 0x00, 0x00, 0x00, 0x00, 0x00, 0x00, 0x00, 0x00, 0x10,
    0xff, 0xda, 0x00, 0x08, 0x01, 0x01, 0x00, 0x06, 0x3f, 0x02, 0x3f, 0xff, 0xc4, 0x00, 0x14, 0x10,
    0x01, 0x00, 0x00, 0x00, 0x00, 0x00, 0x00, 0x00, 0x00, 0x00, 0x00, 0x00, 0x00, 0x00, 0x00, 0x00,
    0x10, 0xff, 0xda, 0x00, 0x08, 0x01, 0x01, 0x00, 0x01, 0x3f, 0x21, 0x3f, 0xff, 0xda, 0x00, 0x08,
    0x01, 0x01, 0x00, 0x00, 0x00, 0x10, 0x3f, 0xff, 0xc4, 0x00, 0x14, 0x10, 0x01, 0x00, 0x00, 0x00,
    0x00, 0x00, 0x00, 0x00, 0x00, 0x00, 0x00, 0x00, 0x00, 0x00, 0x00, 0x00, 0x10, 0xff, 0xda, 0x00,
    0x08, 0x01, 0x01, 0x00, 0x01, 0x3f, 0x10, 0x3f, 0xff, 0xd9,
};

int failures = 0;

void check(bool ok, const char* what) {
    if (!ok) {
        std::printf("FAIL: %s\n", what);
        ++failures;
    }
}

}  // namespace

int main() {
    Image img;
    Size source_size;
    std::string err;

    // 100 MP is past the 64 MP default; the header is enough to refuse it.
    const std::vector<uint8_t> big = png(10000, 10000, {});
    check(!decode_image(big.data(), big.size(), img, err), "a header past the budget is refused");
    check(err.find("megapixels") != std::string::npos, "the refusal names the pixel limit");
    std::printf("oversized: %s\n", err.c_str());

    // A budget below the picture's pixel count refuses it too, and names that limit.
    const std::vector<uint8_t> small = png(64, 64, {});
    err.clear();
    check(!decode_image(small.data(), small.size(), img, err, 1024), "a smaller budget refuses the image");
    check(err.find("the limit is 1024 pixels") != std::string::npos, "the budget's own limit is named");
    std::printf("budget:    %s\n", err.c_str());

    // The header passes, but the malformed PNG leaves stb's failure reason empty.
    const uint8_t malformed[] = {
        0x89, 0x50, 0x4e, 0x47, 0x0d, 0x0a, 0x1a, 0x0a, 0x00, 0x00, 0x00, 0x0d, 0x49, 0x48,
        0x44, 0x52, 0x00, 0x00, 0x00, 0x10, 0x00, 0x00, 0x00, 0x10, 0x08, 0x02, 0x00, 0x00,
        0x00, 0x90, 0x91, 0x68, 0x36, 0x00, 0x00, 0x00, 0x16, 0x49, 0x44, 0x41, 0x54, 0x78,
        0xda, 0x63, 0xfc, 0xcf, 0xc0, 0x40, 0x12, 0x62, 0x18, 0xd5, 0x30, 0xaa, 0x61, 0x04,
        0x03, 0x01, 0x00, 0x00, 0xff, 0xff, 0x02, 0x00, 0xff, 0x00, 0xff, 0x11, 0xbe, 0x1b,
        0xa6, 0x00, 0x00, 0x00, 0x00, 0x49, 0x45, 0x4e, 0x44, 0xae, 0x42, 0x60, 0x82,
    };
    err.clear();
    check(!decode_image(malformed, sizeof malformed, img, err), "a malformed PNG fails decode");
    check(!err.empty(), "a failed PNG decode reports an error");

    // A real 1x1 image decodes: the guard does not refuse ordinary pictures.
    const std::vector<uint8_t> one = one_pixel();
    err.clear();
    check(image_dimensions(one.data(), one.size(), source_size, err) && source_size == Size{1, 1},
          "the header-only path reports validated source dimensions");
    check(decode_image(one.data(), one.size(), img, err), "a 1x1 image decodes");
    check(img.w == 1 && img.h == 1 && img.rgb.size() == 3 && img.rgb[0] == 255 && img.rgb[1] == 0,
          "the decoded pixels are the image's");
    check(err.empty(), "a decoded image has no error");

    std::vector<uint8_t> expected(8 * 3, 0);
    expected.insert(expected.end(), 3, 255);
    err.clear();
    check(decode_image(kProgressiveJpeg, sizeof kProgressiveJpeg, img, err) &&
              img.w == 9 && img.h == 1 && img.rgb == expected,
          "a progressive JPEG keeps its last block after marker read-ahead");

    // A 4x1 RGBA PNG: clear black, opaque black, a half-clear colour and clear white. Over white the clear pixels are
    // white whatever colour the file stores in them, and the half-clear one is what Pillow's paste gives.
    const std::vector<uint8_t> clear = png(4, 1, stored({0x00, 0, 0, 0, 0, 0, 0, 0, 255, 10, 20, 30, 128, 255, 255, 255, 0}), 6);
    std::vector<uint8_t> alpha;
    err.clear();
    check(decode_image(clear.data(), clear.size(), img, err, kMaxImagePixels, &alpha) &&
              alpha == std::vector<uint8_t>({0, 255, 128, 0}), "an RGBA image decodes with its alpha");
    over_white(img, alpha);
    check(img.rgb == std::vector<uint8_t>({255, 255, 255, 0, 0, 0, 132, 137, 142, 255, 255, 255}), "a transparent picture over white");
    check(decode_image(one.data(), one.size(), img, err, kMaxImagePixels, &alpha) && alpha.empty(), "an RGB image has no alpha");
    over_white(img, alpha);
    check(img.rgb == std::vector<uint8_t>({255, 0, 0}), "a picture without alpha stays as it is");

    // Malformed GGUF projector files must be refused cleanly (no div-by-zero, wraparound OOB, or stack overflow).
    auto write_gguf = [](const std::string& path, const std::vector<uint8_t>& data) {
        std::FILE* f = basalt::platform::open_file_utf8(path, "wb");
        if (!f) return false;
        const bool ok = std::fwrite(data.data(), 1, data.size(), f) == data.size();
        std::fclose(f);
        return ok;
    };
    auto append_u32 = [](std::vector<uint8_t>& b, uint32_t v) {
        const size_t p = b.size(); b.resize(p + 4); std::memcpy(b.data() + p, &v, 4);
    };
    auto append_u64 = [](std::vector<uint8_t>& b, uint64_t v) {
        const size_t p = b.size(); b.resize(p + 8); std::memcpy(b.data() + p, &v, 8);
    };
    auto append_f32 = [](std::vector<uint8_t>& b, float v) {
        const size_t p = b.size(); b.resize(p + 4); std::memcpy(b.data() + p, &v, 4);
    };
    auto append_str = [&](std::vector<uint8_t>& b, const std::string& s) {
        append_u64(b, (uint64_t) s.size());
        b.insert(b.end(), s.begin(), s.end());
    };
    auto make_base_gguf = [&](uint64_t n_tensors, uint64_t extra_kv, float std0 = 0.5f) {
        std::vector<uint8_t> b;
        append_u32(b, 0x46554747u);
        append_u32(b, 3u);
        append_u64(b, n_tensors);
        append_u64(b, 11u + extra_kv);
        auto kv_str = [&](const char* k, const char* v) { append_str(b, k); append_u32(b, 8u); append_str(b, v); };
        auto kv_u32 = [&](const char* k, uint32_t v) { append_str(b, k); append_u32(b, 4u); append_u32(b, v); };
        auto kv_f32_3 = [&](const char* k, float a, float c, float d) {
            append_str(b, k); append_u32(b, 9u); append_u32(b, 6u); append_u64(b, 3u);
            append_f32(b, a); append_f32(b, c); append_f32(b, d);
        };
        kv_str("general.architecture", "clip");
        kv_str("clip.projector_type", "qwen3vl_merger");
        kv_u32("clip.vision.image_size", 224);
        kv_u32("clip.vision.patch_size", 16);
        kv_u32("clip.vision.embedding_length", 1152);
        kv_u32("clip.vision.feed_forward_length", 4304);
        kv_u32("clip.vision.block_count", 1);
        kv_u32("clip.vision.attention.head_count", 16);
        kv_u32("clip.vision.projection_dim", 2560);
        kv_f32_3("clip.vision.image_mean", 0.5f, 0.5f, 0.5f);
        kv_f32_3("clip.vision.image_std", std0, 0.5f, 0.5f);
        return b;
    };
    const std::string tmp = basalt::platform::temp_dir() + "/basalt_mmproj_bad_test.gguf";
    {
        // Case 1: general.alignment == 0
        auto b = make_base_gguf(0, 1);
        append_str(b, "general.alignment"); append_u32(b, 4u); append_u32(b, 0u);
        b.resize(b.size() + 64, 0);
        check(write_gguf(tmp, b), "wrote alignment=0 fixture");
        Mmproj mp;
        err.clear();
        check(!mp.open(basalt::core::FileRange(tmp), err) && !err.empty(), "mmproj refuses alignment == 0");
    }
    {
        // Case 2: tensor offset 64-bit wraparound
        auto b = make_base_gguf(1, 0);
        append_str(b, "t0"); append_u32(b, 1u); append_u64(b, 1u); append_u32(b, 0u); append_u64(b, UINT64_MAX - 8);
        b.resize(b.size() + 64, 0);
        check(write_gguf(tmp, b), "wrote wraparound tensor fixture");
        Mmproj mp;
        err.clear();
        check(!mp.open(basalt::core::FileRange(tmp), err) && !err.empty(), "mmproj refuses wrapping tensor offset");
    }
    {
        // Case 3: deeply nested metadata array
        std::vector<uint8_t> b;
        append_u32(b, 0x46554747u); append_u32(b, 3u); append_u64(b, 0u); append_u64(b, 1u);
        append_str(b, "deep");
        for (int d = 0; d < 20; ++d) { append_u32(b, 9u); append_u32(b, 9u); append_u64(b, 1u); }
        append_u32(b, 4u); append_u32(b, 1u);
        check(write_gguf(tmp, b), "wrote nested array fixture");
        Mmproj mp;
        err.clear();
        check(!mp.open(basalt::core::FileRange(tmp), err) && !err.empty(), "mmproj refuses deeply nested arrays");
    }
    {
        // Case 4: zero image_std
        auto b = make_base_gguf(0, 0, 0.0f);
        b.resize(b.size() + 64, 0);
        check(write_gguf(tmp, b), "wrote zero std fixture");
        Mmproj mp;
        err.clear();
        check(!mp.open(basalt::core::FileRange(tmp), err) && !err.empty(), "mmproj refuses zero image_std");
    }
    {
        // Case 5: an F16 projector tensor served as BF16 and F32 copies, made once and kept until release().
        const std::vector<uint16_t> h = {
            0x3C00u,   // 1.0
            0x8000u,   // -0.0
            0x0001u,   // the smallest subnormal, 2^-24
            0x7BFFu,   // the largest finite half, 65504
            0x7C00u,   // +inf
            0xFC00u,   // -inf
            0x7E00u,   // a quiet NaN
            0x3C04u,   // 1 + 2^-8: a BF16 tie, rounds down to the even 1.0
            0x3C0Cu,   // 1 + 3 * 2^-8: a BF16 tie, rounds up to the even 1 + 2^-6
        };
        auto b = make_base_gguf(2, 0);
        append_str(b, "f16.weight"); append_u32(b, 1u); append_u64(b, h.size()); append_u32(b, 1u); append_u64(b, 0u);
        append_str(b, "f32.weight"); append_u32(b, 1u); append_u64(b, 1u); append_u32(b, 0u); append_u64(b, 32u);
        b.resize((b.size() + 31) / 32 * 32, 0);
        const size_t data0 = b.size();
        for (uint16_t v : h) { b.push_back((uint8_t) v); b.push_back((uint8_t) (v >> 8)); }
        b.resize(data0 + 32, 0);
        append_f32(b, 2.0f);
        b.resize(b.size() + 28, 0);
        check(write_gguf(tmp, b), "wrote F16 tensor fixture");
        Mmproj mp;
        err.clear();
        check(mp.open(basalt::core::FileRange(tmp), err), "mmproj opens an F16 projector");
        const int64_t n = (int64_t) h.size();
        const TensorRef* bf = mp.need("f16.weight", 30u, n, err);
        const TensorRef* f32 = mp.need("f16.weight", 0u, n, err);
        check(bf != nullptr && bf->type == 30u && bf->bytes == h.size() * 2, "F16 tensor served as BF16");
        check(f32 != nullptr && f32->type == 0u && f32->bytes == h.size() * 4, "F16 tensor served as F32");
        if (bf != nullptr && f32 != nullptr) {
            const uint16_t* bv = static_cast<const uint16_t*>(bf->data);
            const float* fv = static_cast<const float*>(f32->data);
            const uint16_t want_bf[] = {0x3F80u, 0x8000u, 0x3380u, 0x4780u, 0x7F80u, 0xFF80u, 0x7FC0u, 0x3F80u, 0x3F82u};
            bool bf_ok = true, f32_ok = true;
            for (size_t i = 0; i < h.size(); ++i) {
                bf_ok = bf_ok && bv[i] == want_bf[i];
                uint32_t fb = 0;
                std::memcpy(&fb, &fv[i], 4);
                const uint32_t want_f32[] = {0x3F800000u, 0x80000000u, 0x33800000u, 0x477FE000u, 0x7F800000u,
                                             0xFF800000u, 0x7FC00000u, 0x3F808000u, 0x3F818000u};
                f32_ok = f32_ok && fb == want_f32[i];
            }
            check(bf_ok, "BF16 copy: exact bits, ties to even, specials kept");
            check(f32_ok, "F32 copy: exact bits for every class");
        }
        check(mp.need("f16.weight", 30u, n, err) == bf && mp.need("f16.weight", 0u, n, err) == f32,
              "the converted views are reused, not rebuilt");
        const TensorRef* raw = mp.need("f16.weight", 1u, n, err);
        check(raw != nullptr && raw->type == 1u && raw->data != (bf ? bf->data : nullptr), "an F16 request still gets the file's tensor");
        err.clear();
        check(mp.need("f16.weight", 30u, n + 1, err) == nullptr && !err.empty(), "a wrong element count is refused");
        err.clear();
        check(mp.need("f16.weight", 8u, n, err) == nullptr && !err.empty(), "another type is refused");
        err.clear();
        check(mp.need("f32.weight", 30u, 1, err) == nullptr && !err.empty(), "an F32 tensor is not converted to BF16");
        mp.release();
        check(mp.find("f16.weight") == nullptr, "release() drops the tensors and their copies");
    }
    std::remove(tmp.c_str());

    // CpuEncoder must refuse uninitialized or odd/zero canvas grids cleanly.
    {
        CpuEncoder enc;
        std::vector<float> out;
        check(!enc.encode({}, {0, 0}, out), "uninitialized CpuEncoder refuses encode");
        check(!enc.encode(std::vector<float>(4 * 768, 0.f), {16, 64}, out), "CpuEncoder refuses gx == 1");
        check(!enc.encode(std::vector<float>(4 * 768, 0.f), {64, 16}, out), "CpuEncoder refuses gy == 1");
        check(!enc.encode_padded(img, out), "uninitialized CpuEncoder refuses encode_padded");
    }

    if (failures == 0) std::printf("preprocess limit: ok\n");
    return failures == 0 ? 0 : 1;
}
