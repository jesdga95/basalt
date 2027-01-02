// Private layout for a resident 768 x 4096 MXFP4 down matrix. The pack on disk is always canonical.
#pragma once
#include <cstdint>
#include <cstddef>
#include <cstring>
namespace basalt::kernels::cpu::sectors {
inline constexpr size_t kPlane = 1671168;
inline constexpr size_t kTile = 139264;
inline constexpr size_t kParity = kTile / 2;
inline constexpr int kStride = 2176;
inline constexpr int kTiles = 12;
static_assert(kStride * 768 == kPlane && kTile * kTiles == kPlane);

// A tile spans 64 outputs. Each block parity stores 4096 exponent
// bytes followed by 64 blocks of codes. A cache line holds one input
// pair for all 64 outputs. Rows separated by 16 share a byte. Adjacent
// halfwords are eight rows apart so tensor tiles can read aligned words.
inline const uint8_t* stripe(const uint8_t* w, int row, int b) {
    return w + (row >> 6) * kTile + (b & 1) * kParity;
}
inline uint8_t power(const uint8_t* lane, int row, int b) {
    return lane[(b >> 1) * 64 + (row & 63)];
}
inline const uint8_t* word(const uint8_t* lane, int row, int b) {
    return lane + 4096 + (b >> 1) * 1024 + (row & 32) + (row & 7) * 4 + ((row & 8) >> 2);
}
inline uint32_t load32(const uint8_t* p) {
    uint32_t w;
    std::memcpy(&w, p, sizeof(w));
    return w;
}
inline uint32_t quartet(const uint8_t* p) {
    uint16_t lo, hi;
    std::memcpy(&lo, p, sizeof(lo));
    std::memcpy(&hi, p + 512, sizeof(hi));
    return lo | (uint32_t(hi) << 16);
}
// Restore the original 16 bytes. Byte i holds the nibbles for i and i + 16.
inline void codes(const uint8_t* p, int row, uint8_t* dst) {
    const unsigned shift = (row & 16) >> 2;
    for (int k = 0; k < 4; ++k) {
        const uint32_t a = quartet(p + k * 64) >> shift;
        const uint32_t b = quartet(p + (k + 4) * 64) >> shift;
        const uint32_t u = (a & 0x0f0f0f0fU) | ((b & 0x0f0f0f0fU) << 4);
        std::memcpy(dst + 4 * k, &u, sizeof(u));
    }
}
inline void restore_row(const uint8_t* plane, int row, uint8_t* dst) {
    for (int b = 0; b < 128; ++b) {
        const auto* lane = stripe(plane, row, b);
        dst[0] = power(lane, row, b);
        codes(word(lane, row, b), row, dst + 1);
        dst += 17;
    }
}
inline void revert(uint8_t* plane) {
    alignas(64) uint8_t tmp[kTile];
    for (int tile = 0; tile < kTiles; ++tile, plane += kTile) {
        for (int r = 0; r < 64; ++r) restore_row(plane, r, tmp + r * kStride);
        std::memcpy(plane, tmp, kTile);
    }
}

struct Entry { uint32_t index, input, adjust; };
struct alignas(64) Plan {
    Entry terms[2][8][64];
    int used[2][8];
    bool valid;
};

// A worker can quantize any whole range of Q8_0 blocks independently.
inline constexpr int kQ8Block = 32, kQ8Bytes = 34;
void quantize(const float* hidden, uint8_t* dst, int lo, int hi);

// Only the AVX-512 translation unit contains the vector instructions.
bool arrange(uint8_t* plane);
void prepare(const uint8_t* input, Plan& plan);
void apply(const uint8_t* plane, const Plan& plan, float* dst, int lo, int hi);
} // namespace basalt::kernels::cpu::sectors
