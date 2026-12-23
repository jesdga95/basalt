// src/models/deepseek41/engram_rows_test.cpp - Engram table rows as floats against the formats' definitions: MXFP4 (OCP
// microscaling: E2M1 codes times 2^(e - 127) per 32 values; low nibble value j, high nibble j + 16) for every scale
// exponent and code, Q4_K, Q5_K and Q6_K super-blocks bit-exact against ports of ggml's dequantize_row_q4_K,
// dequantize_row_q5_K and dequantize_row_q6_K, Q2_0 and MXFP8 blocks against their definitions, and IQ4_NL rows equal
// to the block dequantizer they always took. No GPU.
#include "models/deepseek41/engram_rows.hpp"
#include "models/deepseek41/engram_external.hpp"

#include <cmath>
#include <cstdio>
#include <cstring>
#include <filesystem>
#include <fstream>
#include <random>
#include <string>
#include <vector>

using namespace basalt::models::deepseek41;

namespace {

uint16_t read_u16(const uint8_t* p) { return (uint16_t) (p[0] | (uint16_t) (p[1] << 8)); }

/// ggml's get_scale_min_k4 (ggml-quants.c, 3cf03257): the 12 scale bytes hold 16 6-bit scale/min pairs, the second
/// eight of them split between the low nibble of q[j+4] and the top two bits of q[j-4] / q[j].
void ref_scale_min_k4(int j, const uint8_t* q, uint8_t& d, uint8_t& m) {
    if (j < 4) {
        d = q[j] & 63;
        m = q[j + 4] & 63;
    } else {
        d = (uint8_t) ((q[j + 4] & 0xF) | ((q[j - 4] >> 6) << 4));
        m = (uint8_t) ((q[j + 4] >> 4) | ((q[j - 0] >> 6) << 4));
    }
}

/// One ggml Q4_K super-block (144 bytes: `fp16 d`, `fp16 dmin`, `scales[12]`, `q[128]`) as 256 floats.
/// Ported from dequantize_row_q4_K (ggml-quants.c, 3cf03257), as a reference for the rows.
void ref_dequantize_row_q4_K(const uint8_t* x, float* y) {
    const uint8_t* q = x + 16;
    const float d = basalt::fp16_to_fp32(read_u16(x));
    const float mn = basalt::fp16_to_fp32(read_u16(x + 2));
    int is = 0;
    for (int j = 0; j < 256; j += 64) {
        uint8_t sc, m;
        ref_scale_min_k4(is + 0, x + 4, sc, m);
        const float d1 = d * (float) sc, m1 = mn * (float) m;
        ref_scale_min_k4(is + 1, x + 4, sc, m);
        const float d2 = d * (float) sc, m2 = mn * (float) m;
        for (int l = 0; l < 32; ++l) *y++ = d1 * (float) (q[l] & 0x0F) - m1;
        for (int l = 0; l < 32; ++l) *y++ = d2 * (float) (q[l] >> 4) - m2;
        q += 32;
        is += 2;
    }
}

/// One ggml Q5_K super-block (176 bytes: `fp16 d`, `fp16 dmin`, `scales[12]`, `qh[32]`, `qs[128]`) as 256 floats.
/// Ported from dequantize_row_q5_K (ggml-quants.c, 3cf03257), block for block, as the reference for the rows.
void ref_dequantize_row_q5_K(const uint8_t* x, float* y) {
    const uint8_t* ql = x + 48;        // x->qs
    const uint8_t* qh = x + 16;        // x->qh
    const float d = basalt::fp16_to_fp32(read_u16(x));
    const float min = basalt::fp16_to_fp32(read_u16(x + 2));
    int is = 0;
    uint8_t sc, m;
    uint8_t u1 = 1, u2 = 2;
    for (int j = 0; j < 256; j += 64) {
        ref_scale_min_k4(is + 0, x + 4, sc, m);
        const float d1 = d * (float) sc, m1 = min * (float) m;
        ref_scale_min_k4(is + 1, x + 4, sc, m);
        const float d2 = d * (float) sc, m2 = min * (float) m;
        for (int l = 0; l < 32; ++l) *y++ = d1 * (float) ((ql[l] & 0xF) + ((qh[l] & u1) ? 16 : 0)) - m1;
        for (int l = 0; l < 32; ++l) *y++ = d2 * (float) ((ql[l] >> 4) + ((qh[l] & u2) ? 16 : 0)) - m2;
        ql += 32;
        is += 2;
        u1 = (uint8_t) (u1 << 2);
        u2 = (uint8_t) (u2 << 2);
    }
}

/// One ggml Q6_K super-block (210 bytes: `ql[128]`, `qh[64]`, `int8 scales[16]`, `fp16 d`) as 256 floats.
/// Ported from dequantize_row_q6_K (ggml-quants.c, 3cf03257), as the reference for the rows.
void ref_dequantize_row_q6_K(const uint8_t* x, float* y) {
    const uint8_t* ql = x;
    const uint8_t* qh = x + 128;
    const int8_t* sc = (const int8_t*) (x + 192);
    const float d = basalt::fp16_to_fp32(read_u16(x + 208));
    for (int n = 0; n < 256; n += 128) {
        for (int l = 0; l < 32; ++l) {
            const int is = l / 16;
            const int q1 = ((ql[l] & 0xF) | (((qh[l] >> 0) & 3) << 4)) - 32;
            const int q2 = ((ql[l + 32] & 0xF) | (((qh[l] >> 2) & 3) << 4)) - 32;
            const int q3 = ((ql[l] >> 4) | (((qh[l] >> 4) & 3) << 4)) - 32;
            const int q4 = ((ql[l + 32] >> 4) | (((qh[l] >> 6) & 3) << 4)) - 32;
            y[n + l] = d * sc[is + 0] * q1;
            y[n + l + 32] = d * sc[is + 2] * q2;
            y[n + l + 64] = d * sc[is + 4] * q3;
            y[n + l + 96] = d * sc[is + 6] * q4;
        }
        ql += 64;
        qh += 32;
        sc += 8;
    }
}

struct TestTensor {
    std::string name;
    uint32_t type;
    std::vector<uint64_t> shape;
    uint64_t offset;
};

uint64_t write_test_gguf(const std::filesystem::path& path, const std::vector<TestTensor>& tensors,
                         uint64_t payload_bytes) {
    std::vector<uint8_t> buf;
    auto put_u32 = [&](uint32_t v) {
        for (int i = 0; i < 4; ++i) buf.push_back((uint8_t) (v >> (i * 8)));
    };
    auto put_u64 = [&](uint64_t v) {
        for (int i = 0; i < 8; ++i) buf.push_back((uint8_t) (v >> (i * 8)));
    };
    buf.insert(buf.end(), {'G', 'G', 'U', 'F'});
    put_u32(3);
    put_u64((uint64_t) tensors.size());
    put_u64(0);
    for (const auto& t : tensors) {
        put_u64((uint64_t) t.name.size());
        buf.insert(buf.end(), t.name.begin(), t.name.end());
        put_u32((uint32_t) t.shape.size());
        for (uint64_t d : t.shape) put_u64(d);
        put_u32(t.type);
        put_u64(t.offset);
    }
    while (buf.size() % 32 != 0) buf.push_back(0);
    const uint64_t data_start = (uint64_t) buf.size();
    buf.resize(buf.size() + (size_t) payload_bytes, 0);
    std::ofstream f(path, std::ios::binary | std::ios::trunc);
    f.write((const char*) buf.data(), (std::streamsize) buf.size());
    return data_start;
}

bool test_external_engram_gguf() {
    const std::vector<int> layers{1, 14};
    const std::vector<uint64_t> offsets{0, 3, 8, 13}, primes{3, 5, 5, 7};
    const auto tmp = std::filesystem::temp_directory_path() / "basalt_engram_ext_test.gguf";
    struct Cleanup {
        std::filesystem::path p;
        ~Cleanup() {
            std::error_code ec;
            std::filesystem::remove(p, ec);
        }
    } cleanup{tmp};

    // All 7 supported Engram row types must pass validation with exact data_start.
    const int types[7] = {kEngramQ4K, kEngramQ5K, kEngramQ6K, kEngramIq4Nl, kEngramMxfp4, kEngramQ2_0, kEngramMxfp8};
    for (int ty : types) {
        const uint32_t rb = (uint32_t) engram_row_bytes(ty, 256);
        const uint64_t ds = write_test_gguf(
            tmp,
            {{"blk.1.engram_embd.weight", (uint32_t) ty, {256, 8}, 0},
             {"blk.14.engram_embd.weight", (uint32_t) ty, {256, 12}, 8ULL * rb}},
            20ULL * rb);
        uint64_t got_off = 0;
        std::string err;
        if (!external_engram_offset(tmp.string(), 20, rb, 256, ty, layers, offsets, primes, 2, got_off, err) ||
            got_off != ds) {
            std::printf("external GGUF type %d: FAIL (%s)\n", ty, err.c_str());
            return false;
        }
    }

    const uint32_t rb = (uint32_t) engram_row_bytes(kEngramIq4Nl, 256);
    uint64_t off = 0;
    std::string err;

    // Wrong tensor type vs pack metadata.
    write_test_gguf(tmp,
                    {{"blk.1.engram_embd.weight", (uint32_t) kEngramMxfp4, {256, 8}, 0},
                     {"blk.14.engram_embd.weight", (uint32_t) kEngramMxfp4, {256, 12}, 8ULL * rb}},
                    20ULL * rb);
    if (external_engram_offset(tmp.string(), 20, rb, 256, kEngramIq4Nl, layers, offsets, primes, 2, off, err))
        return false;

    // Unsupported type id (8 = Q8_0).
    write_test_gguf(tmp,
                    {{"blk.1.engram_embd.weight", 8, {256, 8}, 0},
                     {"blk.14.engram_embd.weight", 8, {256, 12}, 8ULL * 272}},
                    20ULL * 272);
    if (external_engram_offset(tmp.string(), 20, 272, 256, 8, layers, offsets, primes, 2, off, err)) return false;

    // Wrong layer tensor name.
    write_test_gguf(tmp,
                    {{"blk.1.engram_embd.weight", (uint32_t) kEngramIq4Nl, {256, 8}, 0},
                     {"blk.2.engram_embd.weight", (uint32_t) kEngramIq4Nl, {256, 12}, 8ULL * rb}},
                    20ULL * rb);
    if (external_engram_offset(tmp.string(), 20, rb, 256, kEngramIq4Nl, layers, offsets, primes, 2, off, err))
        return false;

    // Non-adjacent second tensor offset.
    write_test_gguf(tmp,
                    {{"blk.1.engram_embd.weight", (uint32_t) kEngramIq4Nl, {256, 8}, 0},
                     {"blk.14.engram_embd.weight", (uint32_t) kEngramIq4Nl, {256, 12}, 8ULL * rb + 32}},
                    20ULL * rb + 32);
    if (external_engram_offset(tmp.string(), 20, rb, 256, kEngramIq4Nl, layers, offsets, primes, 2, off, err))
        return false;

    // Trailing unexpected byte.
    write_test_gguf(tmp,
                    {{"blk.1.engram_embd.weight", (uint32_t) kEngramIq4Nl, {256, 8}, 0},
                     {"blk.14.engram_embd.weight", (uint32_t) kEngramIq4Nl, {256, 12}, 8ULL * rb}},
                    20ULL * rb + 1);
    if (external_engram_offset(tmp.string(), 20, rb, 256, kEngramIq4Nl, layers, offsets, primes, 2, off, err))
        return false;

    // Truncated payload.
    write_test_gguf(tmp,
                    {{"blk.1.engram_embd.weight", (uint32_t) kEngramIq4Nl, {256, 8}, 0},
                     {"blk.14.engram_embd.weight", (uint32_t) kEngramIq4Nl, {256, 12}, 8ULL * rb}},
                    20ULL * rb - 1);
    if (external_engram_offset(tmp.string(), 20, rb, 256, kEngramIq4Nl, layers, offsets, primes, 2, off, err))
        return false;

    // Missing file.
    if (external_engram_offset((tmp.string() + ".missing"), 20, rb, 256, kEngramIq4Nl, layers, offsets, primes, 2, off,
                               err))
        return false;

    // Standard 32-byte trailing GGUF alignment padding on the last tensor (MXFP8: 8 + 10 = 18 rows -> 4752 B, pad 16 B).
    {
        const uint32_t mrb = (uint32_t) engram_row_bytes(kEngramMxfp8, 256);
        const std::vector<uint64_t> moff{0, 3, 8, 13}, mpri{3, 5, 5, 5};
        const uint64_t mbytes = 18ULL * mrb;
        const std::vector<TestTensor> mt = {{"blk.1.engram_embd.weight", (uint32_t) kEngramMxfp8, {256, 8}, 0},
                                            {"blk.14.engram_embd.weight", (uint32_t) kEngramMxfp8, {256, 10}, 8ULL * mrb}};
        const uint64_t ds_exact = write_test_gguf(tmp, mt, mbytes);
        if (!external_engram_offset(tmp.string(), 18, mrb, 256, kEngramMxfp8, layers, moff, mpri, 2, off, err) ||
            off != ds_exact)
            return false;
        const uint64_t ds_pad = write_test_gguf(tmp, mt, mbytes + 16);
        if (!external_engram_offset(tmp.string(), 18, mrb, 256, kEngramMxfp8, layers, moff, mpri, 2, off, err) ||
            off != ds_pad)
            return false;
        write_test_gguf(tmp, mt, mbytes + 1);
        if (external_engram_offset(tmp.string(), 18, mrb, 256, kEngramMxfp8, layers, moff, mpri, 2, off, err))
            return false;
        write_test_gguf(tmp, mt, mbytes + 32);
        if (external_engram_offset(tmp.string(), 18, mrb, 256, kEngramMxfp8, layers, moff, mpri, 2, off, err))
            return false;
    }

    std::printf("external GGUF validation (all 7 types + alignment padding + 9 rejections): ok\n");
    return true;
}

}  // namespace

int main() {
    const std::vector<uint64_t> offsets{0, 3, 8, 13}, primes{3, 5, 5, 7};
    if (!external_layer_span(0, 8, offsets, primes, 0, 2) ||
        !external_layer_span(8, 12, offsets, primes, 1, 2) ||
        external_layer_span(0, 10, offsets, primes, 0, 2) ||
        external_layer_span(10, 10, offsets, primes, 1, 2) ||
        external_layer_span(0, 8, {0, 4}, {3, 5}, 0, 2)) return 1;
    int bad = 0, bad_q20 = 0, bad_q4k_lit = 0;
    const float e2m1[16] = {0.f, .5f, 1.f, 1.5f, 2.f, 3.f, 4.f, 6.f, -0.f, -.5f, -1.f, -1.5f, -2.f, -3.f, -4.f, -6.f};
    std::mt19937 rng(3);
    // MXFP4: a row of 8 blocks per scale exponent 0..254 (255 is NaN), random codes covering all 16
    for (int e = 0; e < 255; ++e) {
        std::vector<uint8_t> row(8 * 17);
        std::vector<float> want(256), got(256);
        for (int b = 0; b < 8; ++b) {
            uint8_t* blk = row.data() + b * 17;
            blk[0] = (uint8_t) e;
            for (int j = 0; j < 16; ++j) {
                const int lo = (b * 16 + j) & 15, hi = (int) (rng() & 15);
                blk[1 + j] = (uint8_t) (lo | hi << 4);
                want[(size_t) b * 32 + j] = e2m1[lo] * std::ldexp(1.f, e - 127);
                want[(size_t) b * 32 + j + 16] = e2m1[hi] * std::ldexp(1.f, e - 127);
            }
        }
        engram_row_f32(kEngramMxfp4, 256, row.data(), got.data());
        for (int i = 0; i < 256; ++i) bad += got[(size_t) i] != want[(size_t) i];
    }
    std::printf("MXFP4 rows, scale exponents 0..254, all codes: %s\n", bad ? "FAIL" : "exact");
    // Q5_K: rows of 176-byte super-blocks (one per model row, two to cover the stride) bit-exact against the reference.
    // Both fp16 scales stay finite (exponent < 31) so the compare is on values, not on NaN payloads.
    int bad3 = 0;
    for (int trial = 0; trial < 512; ++trial) {
        const int values = trial % 2 ? 512 : 256;
        const int blocks = values / 256;
        std::vector<uint8_t> row((size_t) blocks * 176);
        for (auto& c : row) c = (uint8_t) rng();
        for (int b = 0; b < blocks; ++b)
            for (int w = 0; w < 2; ++w) {
                const uint16_t h = (uint16_t) (rng() & 0x7bff);
                std::memcpy(row.data() + (size_t) b * 176 + w * 2, &h, 2);
            }
        std::vector<float> want(values), got(values);
        for (int b = 0; b < blocks; ++b)
            ref_dequantize_row_q5_K(row.data() + (size_t) b * 176, want.data() + (size_t) b * 256);
        engram_row_f32(kEngramQ5K, values, row.data(), got.data());
        bad3 += std::memcmp(got.data(), want.data(), (size_t) values * sizeof(float)) != 0;
    }
    std::printf("Q5_K rows, 512 random super-blocks: %s\n", bad3 ? "FAIL" : "bit-exact with ggml");
    // Q6_K: the same against dequantize_row_q6_K; the fp16 scale stays finite
    int bad4 = 0;
    for (int trial = 0; trial < 512; ++trial) {
        const int values = trial % 2 ? 512 : 256;
        const int blocks = values / 256;
        std::vector<uint8_t> row((size_t) blocks * 210);
        for (auto& c : row) c = (uint8_t) rng();
        for (int b = 0; b < blocks; ++b) {
            const uint16_t h = (uint16_t) (rng() & 0x7bff);
            std::memcpy(row.data() + (size_t) b * 210 + 208, &h, 2);
        }
        std::vector<float> want(values), got(values);
        for (int b = 0; b < blocks; ++b)
            ref_dequantize_row_q6_K(row.data() + (size_t) b * 210, want.data() + (size_t) b * 256);
        engram_row_f32(kEngramQ6K, values, row.data(), got.data());
        bad4 += std::memcmp(got.data(), want.data(), (size_t) values * sizeof(float)) != 0;
    }
    std::printf("Q6_K rows, 512 random super-blocks: %s\n", bad4 ? "FAIL" : "bit-exact with ggml");
    // E4M3 lookup table: all 256 codes bit-exact against the ldexp definition (including -0.0 and NaN -> 0.0).
    int bad_e4m3 = 0;
    for (int c = 0; c < 256; ++c) {
        const int e = (c >> 3) & 15, m = c & 7;
        float want = 0.f;
        if (!(e == 15 && m == 7)) {
            want = e == 0 ? std::ldexp((float) m, -9) : std::ldexp(1.f + (float) m * 0.125f, e - 7);
            if (c & 0x80) want = -want;
        }
        const float got_v = basalt::e4m3_to_fp32((uint8_t) c);
        bad_e4m3 += std::memcmp(&got_v, &want, sizeof(float)) != 0;
    }
    std::printf("E4M3 LUT, all 256 codes: %s\n", bad_e4m3 ? "FAIL" : "bit-exact");
    // MXFP8: 512 random rows against the definition (an E4M3 code times 2^(scale - 127) per 32 values). The scales keep
    // every product finite; the reserved NaN code reads as 0.
    int bad5 = 0;
    for (int trial = 0; trial < 512; ++trial) {
        const int values = trial % 2 ? 512 : 256;
        const int blocks = values / 32;
        std::vector<uint8_t> row((size_t) blocks * 33), scales((size_t) blocks);
        for (auto& c : row) c = (uint8_t) rng();
        for (int b = 0; b < blocks; ++b) row[(size_t) b * 33] = scales[(size_t) b] = (uint8_t) (100 + rng() % 21);
        std::vector<float> got(values), want(values);
        engram_row_f32(kEngramMxfp8, values, row.data(), got.data());
        for (int b = 0; b < blocks; ++b)
            for (int j = 0; j < 32; ++j) {
                const uint8_t c = row[(size_t) b * 33 + 1 + j];
                const int e = c >> 3 & 15, m = c & 7;
                float v;
                if (e == 15 && m == 7) v = 0.f;
                else {
                    v = e == 0 ? std::ldexp((float) m, -9) : std::ldexp(1.f + m * 0.125f, e - 7);
                    if (c & 0x80) v = -v;
                }
                want[(size_t) b * 32 + j] = v * std::ldexp(1.f, scales[(size_t) b] - 127);
            }
        bad5 += std::memcmp(got.data(), want.data(), (size_t) values * sizeof(float)) != 0;
    }
    std::printf("MXFP8 rows, 512 random rows: %s\n", bad5 ? "FAIL" : "exact");
    // Q2_0: literal ground truth independent of dequantize_q2_0. Each 18-byte block is an fp16 scale `d` and 16 bytes
    // of four 2-bit codes {0,1,2,3} -> {-1,0,+1,+2} * d, low bits first. Four blocks of d = 1.5, 0.5, 2, 1 and
    // code bytes 0xe4 (codes 0,1,2,3), 0x1b (3,2,1,0), 0x00, 0xff decode to the four literal patterns below.
    {
        uint8_t row[4 * 18] = {};
        const uint16_t ds[4] = {0x3e00, 0x3800, 0x4000, 0x3c00};   // fp16 1.5, 0.5, 2, 1
        const uint8_t qs[4] = {0xe4, 0x1b, 0x00, 0xff};
        const float pat[4][4] = {{-1.5f, 0.f, 1.5f, 3.f}, {1.f, 0.5f, 0.f, -0.5f},
                                 {-2.f, -2.f, -2.f, -2.f}, {2.f, 2.f, 2.f, 2.f}};
        float want[256], got[256];
        for (int b = 0; b < 4; ++b) {
            std::memcpy(row + b * 18, &ds[b], 2);
            for (int j = 2; j < 18; ++j) row[b * 18 + j] = qs[b];
            for (int j = 0; j < 64; ++j) want[b * 64 + j] = pat[b][j % 4];
        }
        engram_row_f32(kEngramQ2_0, 256, row, got);
        const bool ok = std::memcmp(got, want, sizeof want) == 0;
        std::printf("Q2_0 row, 4 literal 18-byte blocks: %s\n", ok ? "exact" : "FAIL");
        bad_q20 += !ok;
    }
    // Q4_K: a literal super-block (d = 1, dmin = 0, scales[0] = 4, scales[1] = 5, scales[6] = 2, q[0] = 0x73,
    // q[1] = 0x08, q[2] = 0xf0) gives y[0] = 4*3 = 12, y[1] = 4*8 = 32, y[2] = 4*0 = 0, y[32] = 5*7 = 35,
    // y[33] = 5*0 = 0, y[34] = 5*15 = 75; a second block with d = 0.5, scales[0] = 2, scales[1] = 6, q[0] = 0x41
    // gives y[256] = 1 and y[288] = 12, with everything else zero.
    {
        uint8_t row[2 * 144] = {};
        const uint16_t d0 = 0x3c00;   // fp16 1
        std::memcpy(row, &d0, 2);
        row[4] = 4;
        row[5] = 5;
        row[10] = 2;
        row[16] = 0x73;
        row[17] = 0x08;
        row[18] = 0xf0;
        const uint16_t d1 = 0x3800;   // fp16 0.5
        std::memcpy(row + 144, &d1, 2);
        row[144 + 4] = 2;
        row[144 + 5] = 6;
        row[144 + 16] = 0x41;
        std::vector<float> want(512, 0.f), got(512, 0.f);
        want[0] = 12.f; want[1] = 32.f; want[2] = 0.f; want[32] = 35.f; want[33] = 0.f; want[34] = 75.f;
        want[256] = 1.f; want[288] = 12.f;
        engram_row_f32(kEngramQ4K, 512, row, got.data());
        const bool ok = std::memcmp(got.data(), want.data(), want.size() * sizeof(float)) == 0;
        std::printf("Q4_K rows, 2 literal super-blocks: %s\n", ok ? "exact" : "FAIL");
        bad_q4k_lit += !ok;
    }
    // Q4_K: 512 random super-blocks (finite fp16 d and dmin) bit-exact against the ggml reference.
    int bad_q4k = 0;
    for (int trial = 0; trial < 512; ++trial) {
        const int values = trial % 2 ? 512 : 256;
        const int blocks = values / 256;
        std::vector<uint8_t> row((size_t) blocks * 144);
        for (auto& c : row) c = (uint8_t) rng();
        for (int b = 0; b < blocks; ++b)
            for (int w = 0; w < 2; ++w) {
                const uint16_t h = (uint16_t) (rng() & 0x7bff);
                std::memcpy(row.data() + (size_t) b * 144 + w * 2, &h, 2);
            }
        std::vector<float> want(values), got(values);
        for (int b = 0; b < blocks; ++b)
            ref_dequantize_row_q4_K(row.data() + (size_t) b * 144, want.data() + (size_t) b * 256);
        engram_row_f32(kEngramQ4K, values, row.data(), got.data());
        bad_q4k += std::memcmp(got.data(), want.data(), (size_t) values * sizeof(float)) != 0;
    }
    std::printf("Q4_K rows, 512 random super-blocks: %s\n", bad_q4k ? "FAIL" : "bit-exact with ggml");
    // IQ4_NL: the row is its eight blocks through dequantize_iq4_nl
    int bad2 = 0;
    std::vector<uint8_t> row(8 * 18);
    for (auto& c : row) c = (uint8_t) rng();
    for (int b = 0; b < 8; ++b) {
        const uint16_t h = (uint16_t) (0x2000 + (rng() & 0x0fff));   // a finite fp16 scale
        std::memcpy(row.data() + b * 18, &h, 2);
    }
    std::vector<float> got(256), want(256);
    engram_row_f32(kEngramIq4Nl, 256, row.data(), got.data());
    for (int b = 0; b < 8; ++b) basalt::dequantize_iq4_nl(row.data() + b * 18, want.data() + b * 32);
    bad2 = std::memcmp(got.data(), want.data(), 256 * sizeof(float)) != 0;
    std::printf("IQ4_NL rows: %s\n", bad2 ? "FAIL" : "same as the block dequantizer");
    // the row geometry the pack's meta must agree with: 256 values a row, whole blocks only, 0 otherwise
    const bool sizes = engram_row_bytes(kEngramIq4Nl, 256) == 144 && engram_row_bytes(kEngramMxfp4, 256) == 136 &&
                       engram_row_bytes(kEngramQ5K, 256) == 176 && engram_row_bytes(kEngramQ5K, 512) == 352 &&
                       engram_row_bytes(kEngramQ6K, 256) == 210 && engram_row_bytes(kEngramQ6K, 128) == 0 &&
                       engram_row_bytes(kEngramMxfp8, 256) == 264 && engram_row_bytes(kEngramMxfp8, 512) == 528 &&
                       engram_row_bytes(kEngramMxfp8, 33) == 0 && engram_row_bytes(kEngramQ5K, 128) == 0 &&
                       engram_row_bytes(kEngramIq4Nl, 33) == 0 && engram_row_bytes(kEngramQ5K, 0) == 0 &&
                       engram_row_bytes(kEngramQ2_0, 256) == 72 && engram_row_bytes(kEngramQ2_0, 512) == 144 &&
                       engram_row_bytes(kEngramQ2_0, 63) == 0 && engram_row_bytes(kEngramQ2_0, 65) == 0 &&
                       engram_row_bytes(kEngramQ2_0, 0) == 0 && engram_row_bytes(kEngramQ4K, 256) == 144 &&
                       engram_row_bytes(kEngramQ4K, 512) == 288 && engram_row_bytes(kEngramQ4K, 128) == 0 &&
                       engram_row_bytes(kEngramQ4K, 33) == 0 && engram_row_bytes(kEngramQ4K, 0) == 0 &&
                       engram_row_bytes(8, 256) == 0;
    std::printf("row sizes: %s\n", sizes ? "ok" : "FAIL");
    const bool ext_ok = test_external_engram_gguf();
    return bad || bad2 || bad3 || bad4 || bad5 || bad_e4m3 || bad_q20 || bad_q4k_lit || bad_q4k || !sizes || !ext_ok ? 1 : 0;
}
