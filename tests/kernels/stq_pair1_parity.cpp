// tests/kernels/stq_pair1_parity.cpp - the STQ-Trellis (PAIR1) codec and rows: the shipped fixture tiles at every even
// rate (Sushi's exl3_pair1_tiles.safetensors, decoded checksums), exhaustive codebook overflow-bound check across all
// 21 rates, SIMD ISA parity (AVX2 / AVX2-VNNI / AVX-512 / NEON bit-exact with scalar),
// the expert against a double-precision reference, and every token position of every group size.
#include "exl3_reference.hpp"
#include "basalt/kernels/cpu/expert_layout.hpp"

#include <algorithm>
#include <climits>
#include <chrono>
#include <cmath>
#include <cstdio>
#include <cstring>
#include <random>
#include <string>
#include <vector>

namespace cpu = basalt::kernels::cpu;
namespace k = basalt::kernels;
using namespace exl3_reference;

namespace {

constexpr double kRelTol = 1e-3;
constexpr double kRowTol = 1e-2;
constexpr cpu::Exl3Isa kIsas[] = {cpu::Exl3Isa::scalar, cpu::Exl3Isa::avx2, cpu::Exl3Isa::avx512, cpu::Exl3Isa::neon};

// Sushi's src/exl3/fixtures/exl3_pair1_tiles.safetensors (tests/dump_pair1_fixtures.py, rng seed 0xCA27): three random
// packed tiles per even rate, and the checksum sum (t + 1) * w of their decoded 256 weights each, as fp16 bits.
struct Rate {
    int n;
    uint32_t sum;
};
constexpr Rate kPairRates[] = {
    {24, 0xb3b4f92eu}, {26, 0xb31f0f66u}, {28, 0xb1c5fb9eu}, {30, 0xb44409b6u}, {32, 0xaf93d558u}, {34, 0xb8ba0ce4u},
    {36, 0xbe61249du}, {38, 0xb6068cb1u}, {40, 0xb7dddd99u}, {42, 0xaf9cf3e8u}, {44, 0xaed49668u}, {46, 0xadaf6d85u},
    {48, 0xb4eaf569u}, {50, 0xba11eb04u}, {52, 0xb889cf84u}, {54, 0xb906cb0eu}, {56, 0xbb2b918bu}, {58, 0xb3356dc4u},
    {60, 0xb01f97d6u}, {62, 0xb81ff31fu}, {64, 0xb80e8521u},
};

// the same three fixture tiles per rate decoded with the 18-bit W18 window (rates 44 .. 64), checksummed the same way
constexpr Rate kPairW18Rates[] = {
    {44, 0xafce0808u}, {46, 0xabdec2d6u}, {48, 0xb459fac7u}, {50, 0xb6fb91a8u}, {52, 0xb6446104u}, {54, 0xb5a4201du},
    {56, 0xbd796f65u}, {58, 0xb013d75eu}, {60, 0xaeccb880u}, {62, 0xb7cd87aeu}, {64, 0xb7f58fe4u},
};

inline int pair_type_of(int n, int window) {
    return window == cpu::kStqPairW18Window ? cpu::kStqPairW18TypeBase + (n - cpu::kStqPairW18MinN) / 2
                                             : cpu::stq_pair_type_from_n(n);
}

// the three tiles of each rate, back to back (3 n uint16 each)
constexpr uint16_t kPairTiles[] = {
    // n = 24
    0x70aa, 0x18eb, 0x11d1, 0x57f5, 0x8d9e, 0x5aac, 0x96a4, 0xc272, 0x3ace, 0xf26c, 0x3de3, 0x1dda,
    0xbbd2, 0x2c2e, 0x26de, 0x9231, 0xeb27, 0xb897, 0x9ea0, 0xcc40, 0x01a3, 0xe481, 0x32c8, 0x0ab9,
    0xd665, 0x1193, 0x634e, 0xa511, 0xf59b, 0xf3d6, 0x35ab, 0x61f8, 0xd45f, 0x7617, 0x8067, 0x1c3b,
    0x674a, 0x6860, 0x5fa1, 0x1dea, 0xe06e, 0xc39e, 0x30b3, 0xd673, 0xe17c, 0xa902, 0x8729, 0x575f,
    0x60c2, 0x03ff, 0x9b53, 0x06f5, 0xbdf1, 0xfdca, 0x5ad5, 0x3967, 0xfcf1, 0xb9dc, 0x381e, 0x9795,
    0x9efd, 0x82d5, 0xe6ec, 0xebf6, 0x5b65, 0x4aba, 0x34c0, 0xff69, 0xd37f, 0x9d61, 0x455a, 0xd1ab,
    // n = 26
    0xfdec, 0xd661, 0x745f, 0x2509, 0x3f95, 0xdd03, 0xe0c8, 0x5586, 0x8f88, 0x94b0, 0xe7af, 0x7c87,
    0x348c, 0xd48e, 0xba09, 0x05ec, 0x23c2, 0xf1dd, 0xd164, 0x89b8, 0xd9f3, 0x40ba, 0x252f, 0x28c9,
    0xf82d, 0xa338, 0x7e78, 0x4f8e, 0x0bc8, 0xac8e, 0x0ddd, 0xa9cf, 0xa815, 0xc093, 0x0059, 0xcc88,
    0x7f4a, 0xe54f, 0xaa4e, 0xd062, 0x248e, 0x687e, 0x24fb, 0x0e93, 0x4e65, 0x7914, 0x0ac0, 0xdf85,
    0x00dd, 0xd1ab, 0xf319, 0x0d98, 0x2973, 0xc792, 0x2eba, 0x4141, 0x794e, 0xd000, 0xcc43, 0x0189,
    0x0c0d, 0xfedb, 0xc809, 0x8149, 0x5372, 0xa92a, 0xf65b, 0x1571, 0x0a0d, 0x4b7e, 0x6155, 0x98d3,
    0xae0d, 0xf08c, 0x4349, 0x0942, 0x11a0, 0x5973,
    // n = 28
    0xf0b3, 0xdb13, 0x6eab, 0xc728, 0x5880, 0xf9c3, 0x0aaa, 0x769a, 0xd3ff, 0x51b6, 0x46bf, 0xbaf8,
    0xd6cd, 0x43e1, 0x7b25, 0x4314, 0x0e2a, 0xb746, 0x0ea8, 0x4c77, 0xf183, 0xc7e7, 0x3d81, 0x9880,
    0xc5b3, 0x3920, 0x37df, 0x9219, 0x3811, 0x79e5, 0x3c9b, 0x27ce, 0x8e1c, 0x57d9, 0x75ee, 0xbb8b,
    0x3cbd, 0xbf64, 0xffcf, 0x2ebb, 0xbb1d, 0x69d7, 0xcc3d, 0x9ab6, 0xb465, 0x758d, 0xdd63, 0x66b7,
    0x311b, 0x29c9, 0xc951, 0xef2a, 0x9e02, 0x758f, 0xa2f7, 0xd739, 0xe394, 0xf24d, 0xa3e8, 0x159f,
    0xa2c8, 0x7318, 0xd913, 0xa1ec, 0x0c08, 0x3c2c, 0xa53e, 0xcbe4, 0x711d, 0xa5c7, 0xd242, 0xd4fe,
    0xb833, 0xad30, 0xb0f1, 0xb4bb, 0x4f60, 0x0292, 0xe5ec, 0xb93a, 0xb372, 0x13b9, 0x55bb, 0x40f4,
    // n = 30
    0x51d9, 0x1273, 0xbb0e, 0xafb1, 0x4b75, 0x2dbd, 0xf9c7, 0x98bf, 0x68d4, 0x5859, 0xcbde, 0x9e43,
    0x5f85, 0x8146, 0xdaed, 0x1372, 0x96e5, 0x43de, 0x8b3f, 0x0a6f, 0x96fb, 0x80d4, 0xb18a, 0x7281,
    0x2562, 0x26a1, 0x1c62, 0xb600, 0x5562, 0xce73, 0xe459, 0x7007, 0x276f, 0xff32, 0x6d33, 0xeb0a,
    0x8256, 0x9156, 0xb8bf, 0x88b7, 0x1ab8, 0xecc5, 0xb1c7, 0x10b3, 0xe820, 0xd997, 0x60e5, 0x6153,
    0xd5eb, 0x1f1e, 0x8d27, 0xec21, 0xd43a, 0x1c28, 0x57ea, 0x99c9, 0xe30b, 0x9ebb, 0x0d9c, 0xe8c6,
    0xc88f, 0x5093, 0x04a0, 0xe80f, 0x636c, 0xe03a, 0x4d16, 0x6c07, 0x4be3, 0x8e4b, 0x5e13, 0xba8e,
    0x41a0, 0x2393, 0x7d7a, 0x2a54, 0x16fa, 0x3721, 0xaba9, 0xc810, 0xafe9, 0x4ca9, 0xbc70, 0x31c8,
    0xd0de, 0xbd8a, 0x9b03, 0x87b1, 0x4a2e, 0x3164,
    // n = 32
    0xe75b, 0xd29d, 0x891e, 0x350c, 0x7654, 0xe823, 0x6f83, 0x4ba4, 0x1bcc, 0xadea, 0x8214, 0xb093,
    0x2709, 0x6c14, 0x8104, 0xc2f3, 0xfc1f, 0x735e, 0x6a35, 0x1d04, 0xbb27, 0x15ba, 0x2b3e, 0xdefa,
    0x3650, 0x79b3, 0x89ae, 0xd834, 0xd6a2, 0x66d5, 0x2f00, 0x9f67, 0x04eb, 0x3a88, 0xe48f, 0xd67f,
    0xdc54, 0x1421, 0xc9db, 0x28ca, 0x0254, 0x084c, 0xcca7, 0x7ff8, 0x66ac, 0x7d71, 0x6214, 0x577e,
    0x205d, 0x5754, 0x6777, 0x96d9, 0x267c, 0xa545, 0x884d, 0x31e6, 0xffd6, 0x13bb, 0xff6e, 0xbe11,
    0xb204, 0x3e77, 0x8a3e, 0x89a7, 0xfffe, 0x5d70, 0x03a5, 0xa412, 0x922f, 0x4e67, 0xfc0f, 0xc7ee,
    0xf31a, 0x35d7, 0xc40b, 0x58ac, 0xc1ba, 0xf195, 0x5290, 0xfb71, 0xfef8, 0xc236, 0xa9d8, 0x8263,
    0xe511, 0xe248, 0x7eea, 0x7e90, 0x7c8f, 0x0d43, 0x7fc5, 0x4e09, 0xe832, 0xc32b, 0xae33, 0xb7cb,
    // n = 34
    0x7e06, 0xe605, 0xd149, 0x86d3, 0xaae7, 0xd13e, 0xfadc, 0xb942, 0x6d0a, 0x1e9c, 0x4ea8, 0x7cb7,
    0x01f1, 0xd722, 0xed36, 0xd727, 0xf6df, 0x0cbf, 0x2bd1, 0x2e25, 0x7c36, 0x5de0, 0xf5bb, 0xfef2,
    0x9d61, 0x43fe, 0x0c41, 0x31d9, 0xedbc, 0xc4ec, 0x6e4c, 0x136c, 0xe35e, 0x0afe, 0xbcf9, 0xbb73,
    0xbef8, 0xced8, 0xd09c, 0xe31f, 0x24fe, 0x97b7, 0x3467, 0x1a95, 0x9073, 0x3291, 0x7fec, 0x0e21,
    0x11c6, 0xc805, 0xbfd7, 0x269a, 0x8ea6, 0x69dc, 0xd750, 0x8163, 0x70d6, 0xe8ae, 0xca9a, 0xbe7f,
    0x6682, 0xeb78, 0x4479, 0xc145, 0x5ae4, 0x1dd9, 0x7471, 0x0347, 0x490a, 0x3da8, 0xcbea, 0xd389,
    0xcc28, 0xc4a2, 0xc8bb, 0x99ab, 0xaafd, 0xdbe3, 0x0894, 0x61a6, 0xaa02, 0x97b3, 0x713e, 0x4263,
    0xfd75, 0x77b1, 0x8e0e, 0x29ce, 0x721f, 0xd70c, 0x05c6, 0x9456, 0xafdc, 0x6729, 0x87f9, 0x7ebb,
    0xdb44, 0x735e, 0x0b79, 0xefd3, 0x17d7, 0xf788,
    // n = 36
    0x1f83, 0x7ac8, 0xd159, 0x647d, 0x4999, 0x7372, 0xffe5, 0x5fd9, 0x4778, 0xe655, 0x587c, 0x3ff1,
    0xc357, 0x0101, 0x79a8, 0xe8d1, 0x623c, 0x27d9, 0x3f6e, 0x215e, 0xa121, 0xe677, 0x94ee, 0x1394,
    0xc6a0, 0x614f, 0x49c8, 0xa415, 0x40a6, 0xfa8b, 0x999b, 0x5461, 0x2c32, 0x6c48, 0x788b, 0xd73e,
    0x63af, 0xab54, 0x00a9, 0x1c57, 0x90ee, 0xc7f0, 0xa272, 0x438e, 0x6e39, 0x2963, 0x5a39, 0xcadf,
    0x6d43, 0xe09f, 0x6253, 0xf9b0, 0xe6a1, 0x1db1, 0x2a7b, 0xc5c5, 0xe151, 0xf29b, 0x65ad, 0x0f78,
    0xe8a0, 0x7e99, 0x06f9, 0x4953, 0xf938, 0x41fb, 0x8b57, 0x2e0c, 0x29f6, 0xf808, 0xe404, 0x1824,
    0x357f, 0xe91c, 0x81cc, 0x1b84, 0x728b, 0x9626, 0x78c0, 0x1783, 0x22b7, 0xd17a, 0x070c, 0xd215,
    0xc98d, 0x0bbd, 0x0cb2, 0x23b1, 0x15a3, 0x3c53, 0x7d3e, 0x62f4, 0x0630, 0xd7dc, 0xe3d0, 0xce7c,
    0x06b5, 0xa437, 0xe3be, 0xed23, 0xa70b, 0x7000, 0x5ccc, 0x99a1, 0x8ad2, 0xc02a, 0x925f, 0x719d,
    // n = 38
    0xfdbc, 0xd263, 0xc3e5, 0xfabf, 0x5eab, 0x04aa, 0x23b1, 0x58d0, 0xeb70, 0x4f2d, 0x6cd7, 0x56d3,
    0x0950, 0x43c6, 0x5f2c, 0x6a37, 0x8eb4, 0x75fb, 0x63eb, 0x1b4d, 0x537b, 0x0676, 0x3991, 0x7a09,
    0x6622, 0x1c8f, 0xc0ee, 0x8057, 0x12af, 0xce52, 0xf556, 0x2420, 0x1079, 0xa8d2, 0xb89c, 0xb105,
    0x97e5, 0x4a3e, 0x811e, 0x41b8, 0x5212, 0xc90a, 0x400c, 0x208c, 0x4302, 0xc625, 0x1c20, 0x7c57,
    0x4ccb, 0x1971, 0xc568, 0x7b58, 0xcb86, 0x0528, 0xd3ac, 0x1741, 0x7edb, 0x34dc, 0xb415, 0x5fd6,
    0xbc01, 0x628b, 0xdf25, 0x05e8, 0xc630, 0xfa48, 0x67a4, 0xf300, 0x6441, 0x7824, 0xcec0, 0xa439,
    0xfbe1, 0x595d, 0x1ea2, 0xd47c, 0x4902, 0x179d, 0xd58e, 0x3e83, 0x69bb, 0xa675, 0xc0a9, 0xd52d,
    0x3602, 0x1379, 0x0405, 0x5bd2, 0x6044, 0x12ee, 0x497b, 0x77aa, 0xee4b, 0x9fea, 0x4346, 0x4aad,
    0x23bb, 0x5641, 0x3a1b, 0xff66, 0xcaf7, 0x0995, 0xa649, 0xac44, 0x2060, 0x7698, 0xacf2, 0xec0d,
    0x222b, 0xa0b5, 0x4f09, 0xfd93, 0x7a63, 0xcd9b,
    // n = 40
    0xbb55, 0xd7e7, 0x88ca, 0x2925, 0xbd90, 0xcd8f, 0xb762, 0xaf65, 0x5f35, 0x6316, 0x1a08, 0x9b0a,
    0xec6e, 0xd206, 0x0285, 0x31f0, 0x637d, 0x2b12, 0x91e3, 0xc848, 0x8004, 0x29a6, 0x8474, 0xa31f,
    0xbce8, 0x841b, 0x1552, 0x59e2, 0xb326, 0x2cbe, 0x9dd6, 0x45da, 0x1260, 0xc079, 0xc2aa, 0xee9b,
    0xd2ff, 0xde29, 0x6a87, 0xfd24, 0x813e, 0x9747, 0x1537, 0x9cc1, 0x1c86, 0xf9f8, 0x1e0b, 0x3045,
    0x6ee8, 0x0561, 0xc637, 0x7f4a, 0xb908, 0x4c6b, 0x1cdd, 0x3cee, 0xfc09, 0xecf5, 0x9740, 0x7f5a,
    0xb866, 0x6e3b, 0x4cb1, 0xba1a, 0x9928, 0x9686, 0x8020, 0xd04d, 0xf822, 0x17d7, 0x1b6e, 0x7f99,
    0x3452, 0x52e2, 0x9569, 0x6daa, 0xc933, 0xb69c, 0x5c0a, 0x1be0, 0xb9bb, 0xd6f9, 0x60fb, 0x92ee,
    0xef22, 0x8f60, 0x4a6a, 0x1085, 0xad4b, 0x160c, 0xc8bf, 0x84e4, 0x9eb0, 0xce9d, 0xb916, 0x6ac2,
    0xab99, 0x9668, 0xe8fb, 0x3939, 0x6595, 0x74fe, 0xa4b7, 0xb9a5, 0xe57d, 0x0e81, 0xe74e, 0x3e65,
    0xfb52, 0x9001, 0x6e4b, 0x05a8, 0x219e, 0x3936, 0x16f9, 0x8554, 0x0249, 0xd52e, 0xb467, 0xb46e,
    // n = 42
    0xd5e6, 0x2048, 0xb926, 0x0e9a, 0x7308, 0x7eee, 0xa60a, 0x4706, 0xea48, 0x0ef5, 0x657d, 0x7d9d,
    0x14cd, 0x927f, 0x33f0, 0xa480, 0xaa3d, 0x6f14, 0x3200, 0x45ec, 0xff0f, 0x32d2, 0x7c2b, 0x0f9b,
    0x9258, 0xefd7, 0x3214, 0xa0dc, 0x4ea3, 0x3e65, 0x58e1, 0xe24a, 0x93cc, 0x0eae, 0xd9b2, 0x076b,
    0xc1db, 0x504f, 0x1280, 0x6767, 0xfca1, 0xd70a, 0x8988, 0x2e87, 0x62c1, 0x003b, 0xdb6c, 0xeb92,
    0xf273, 0x2c92, 0x98fd, 0x3408, 0x8c0d, 0x9df6, 0x5043, 0x8a4a, 0xae4b, 0x5b76, 0xac5b, 0x02a9,
    0xd039, 0xbb9b, 0xf9c1, 0x8d11, 0xc55a, 0xa484, 0xe1b7, 0x9655, 0x79c7, 0xb1b7, 0x4661, 0xae5a,
    0x2068, 0xbff7, 0xc82d, 0x4099, 0x78e6, 0x2d84, 0x13d1, 0x408f, 0x79c5, 0x0823, 0xff91, 0x471c,
    0x6cdd, 0xa7f9, 0x17ae, 0x3cf3, 0x8eaf, 0xa9d5, 0x0de9, 0x26e9, 0x868f, 0x306a, 0xc159, 0x8369,
    0x8ecb, 0x0fa4, 0x0315, 0xe081, 0x93e1, 0xc7f1, 0xeaca, 0x24fb, 0x6880, 0x6eb6, 0x7c3c, 0xd7d2,
    0x6fd5, 0xfd21, 0xd11b, 0xc5a6, 0x2573, 0x3bc1, 0x442c, 0xbafe, 0x39d5, 0xd0d7, 0x55f7, 0x65db,
    0xe6d7, 0xa15d, 0x38b9, 0x9b4b, 0xace5, 0xc335,
    // n = 44
    0x2b11, 0xf90a, 0x78b7, 0x5c3e, 0x91a1, 0xff0e, 0xcf1f, 0xf4d8, 0x152b, 0xde42, 0xa2ce, 0xa88e,
    0x9f65, 0x71e7, 0x633b, 0x99f0, 0xc622, 0x2b79, 0x237e, 0x20c2, 0xed98, 0xe1e7, 0x086d, 0x0067,
    0xf738, 0x55d8, 0x1176, 0x2043, 0xf73a, 0x81cd, 0xd1a4, 0x8579, 0x5f7d, 0x963e, 0x1959, 0xc98e,
    0x2b85, 0xa55a, 0x3dbe, 0x48ca, 0x5103, 0xd286, 0x63a0, 0xb2bd, 0xf7c0, 0x6f74, 0xedf1, 0x0b40,
    0xb050, 0x8557, 0x707d, 0x169e, 0xdde0, 0x1e61, 0x5a7f, 0x146f, 0xb2ea, 0xf792, 0x6c69, 0xd188,
    0x9244, 0x9822, 0x98b7, 0xed5d, 0xe7d8, 0xd4ec, 0xcd23, 0x313c, 0x34d9, 0x81d1, 0x6d49, 0x0a4e,
    0x2fe2, 0x10a3, 0x5bb5, 0x7064, 0xa0d8, 0xf14a, 0xdf8b, 0x7889, 0xd6a9, 0xf6df, 0x0b4a, 0xd58b,
    0x1aad, 0x330c, 0x4dd2, 0x3c26, 0x369c, 0x9730, 0xefd9, 0x080b, 0x02c4, 0xed1b, 0xa8c5, 0x1a4a,
    0x3a87, 0x31b4, 0xa7e9, 0x6da5, 0xc137, 0x997c, 0x14ed, 0x5b0a, 0x6d73, 0x62e8, 0x9e52, 0x0832,
    0xe359, 0x25b8, 0x2b1d, 0x16f4, 0x573e, 0xc4ce, 0x56ee, 0x746e, 0xc3dd, 0x4b11, 0x9510, 0xd232,
    0xb632, 0x57ff, 0xf6f3, 0xcbef, 0x2cd9, 0x4913, 0x26b4, 0x2d7d, 0x9478, 0x760e, 0xb3eb, 0x39aa,
    // n = 46
    0xd9e8, 0x3670, 0xdd38, 0xf971, 0xb9c9, 0x89b4, 0x0ef9, 0x4218, 0xed9c, 0x74da, 0x2826, 0xc65f,
    0x4f0a, 0x3b2a, 0xb713, 0xac1f, 0xa9b6, 0x9df3, 0x0942, 0x9ea9, 0xe614, 0xe5ae, 0x016b, 0x6375,
    0x2835, 0xc8f1, 0xea02, 0x400b, 0x3f11, 0x2d01, 0xdee6, 0x1285, 0x0d40, 0x7f85, 0xad6f, 0x7112,
    0x1263, 0x67e9, 0x2de8, 0x718b, 0x1a60, 0x363f, 0x5db0, 0xf885, 0x1291, 0x480b, 0x81c7, 0xa570,
    0x7458, 0x8d3f, 0x5587, 0xea4a, 0x81e4, 0x0931, 0x67f6, 0x32f8, 0x2770, 0x5626, 0x2b86, 0x3d10,
    0x232d, 0x37a8, 0xce0c, 0x5b69, 0xb4ae, 0xd6ae, 0xed24, 0x7a7b, 0xdd3d, 0x68b9, 0xd313, 0x7b82,
    0x0fe6, 0x3877, 0x23d0, 0x01ba, 0xf9d4, 0xb65c, 0xb737, 0xe067, 0x2a9e, 0x3fb0, 0x1a44, 0x5644,
    0x394c, 0xc9aa, 0xa8ef, 0x869c, 0x4a08, 0xb1fa, 0xf2ec, 0xf1d9, 0xe9da, 0x468f, 0x8573, 0x5bbd,
    0xbf5f, 0xe753, 0x6cc4, 0x3894, 0xff07, 0x500e, 0x2c31, 0x2119, 0x7eb7, 0x780e, 0xd201, 0xeb4b,
    0x7418, 0x0032, 0x3058, 0x121a, 0x53b0, 0x516b, 0x3bbe, 0x72a3, 0xcde5, 0x375e, 0xf380, 0x9c4d,
    0x35aa, 0x9881, 0x96de, 0x51a1, 0x17f8, 0x4e0d, 0x65ab, 0xc87d, 0x17d5, 0xbe47, 0xbee7, 0x3649,
    0x1f79, 0xdaa3, 0xe911, 0xca87, 0x6f5e, 0x9a18,
    // n = 48
    0x7715, 0xbb10, 0xbdf4, 0xddd1, 0x6356, 0xb716, 0xfad5, 0x7719, 0xe9e3, 0x9ff3, 0xe354, 0xafa1,
    0x6b51, 0x6d16, 0xec7f, 0x7012, 0xd276, 0xd2a2, 0xe159, 0x56d0, 0x4f26, 0xc5fa, 0x8827, 0x291e,
    0x8c78, 0xac2f, 0x2293, 0xe6c5, 0x5642, 0x158d, 0x0732, 0x6743, 0x3f80, 0x4345, 0x9f87, 0x8ae1,
    0xb715, 0xa53d, 0xe654, 0xb921, 0xb493, 0x49ca, 0x1d3c, 0x0edd, 0x2484, 0xe217, 0xdd43, 0xdfde,
    0xbeb9, 0xf6cf, 0x75aa, 0xc94e, 0x5a4b, 0xef50, 0x533e, 0x4105, 0xcdbe, 0x20a0, 0x1527, 0x5890,
    0x2b51, 0x9f2f, 0x23d9, 0xd202, 0xdbfc, 0x7089, 0x6784, 0x8269, 0xe7be, 0x6dfd, 0x6a1c, 0xd6e6,
    0xce19, 0xa866, 0xed1a, 0x2603, 0xa78f, 0x2484, 0xc70c, 0xce97, 0xfb6d, 0xaa4c, 0xbce9, 0x4f09,
    0x4904, 0x8871, 0x8da3, 0x20be, 0x140b, 0xaac5, 0x4bfe, 0x1998, 0xb129, 0x4fbd, 0x7efb, 0x1ce2,
    0x222f, 0xadce, 0xd4f6, 0x7f0b, 0x6d6a, 0xe3b9, 0xa980, 0x106f, 0x19da, 0xb5d8, 0x33ab, 0x9c98,
    0xa594, 0x8a32, 0xbd89, 0xab55, 0x0f40, 0x809f, 0x49b9, 0x4369, 0x04f9, 0xdd50, 0xd1cd, 0x6a54,
    0x461a, 0xc80a, 0x07b9, 0x96fe, 0xedb5, 0x412b, 0xc9ef, 0x4978, 0x378f, 0x25a2, 0x72b1, 0x90d9,
    0x95d2, 0x4ecf, 0x9096, 0x4e3b, 0x7983, 0xce54, 0xaa75, 0xb138, 0x9232, 0xb909, 0xfedb, 0x37db,
    // n = 50
    0x1032, 0xa628, 0x76be, 0x8863, 0xafaf, 0xec7c, 0x3d70, 0xb1c8, 0x0eb8, 0xe8c5, 0x4063, 0xfdf5,
    0x7f07, 0x032d, 0x074c, 0x9065, 0x65cf, 0xf8f1, 0x982c, 0xa767, 0x1c6d, 0xf022, 0x9034, 0xef49,
    0xb0e5, 0xc3a9, 0xa979, 0x342c, 0xc1ab, 0x7573, 0xf11f, 0x68f3, 0x199f, 0x5488, 0x6407, 0xa00e,
    0xf76c, 0x0f43, 0x18de, 0x7422, 0x1892, 0x3561, 0xe89d, 0xac85, 0x5abd, 0x0537, 0x71a8, 0xbdfb,
    0xbccc, 0x6429, 0xfc2d, 0xac9f, 0x56b2, 0x7071, 0xcdad, 0xfd85, 0xc304, 0x68fa, 0xcdc2, 0x3a38,
    0x0e27, 0x5cd9, 0xe5fa, 0x4ade, 0xf4a8, 0xc534, 0x42ef, 0x3934, 0xf3a0, 0xea58, 0x1b05, 0xb214,
    0x0dc1, 0x0233, 0x434d, 0xad72, 0x64cf, 0x18e8, 0x1f88, 0x5137, 0xe8e6, 0x70e2, 0xcaa3, 0x61a1,
    0x0d7b, 0x350a, 0x6db6, 0x3cc8, 0x92f6, 0xfca0, 0xf6e8, 0x3da3, 0xcd41, 0xc2ab, 0x674a, 0x7a2e,
    0x7e23, 0x433d, 0xf259, 0xd3af, 0x7e84, 0x36ed, 0x1884, 0x536b, 0x50e0, 0x2679, 0x136c, 0x9c8d,
    0x4a59, 0xb143, 0x9d75, 0x881b, 0x205e, 0x61ab, 0x6eea, 0xdfe0, 0x277c, 0xce74, 0xee3b, 0xf9a9,
    0x9e3b, 0x2c5e, 0xb835, 0x90bc, 0xf439, 0x26e8, 0x3b2e, 0x0986, 0x4d00, 0x1ec3, 0x8008, 0xf097,
    0x6633, 0xad39, 0x004c, 0x0480, 0x6dd5, 0x1d68, 0xefde, 0xc5a8, 0x5088, 0x5ec1, 0x50a5, 0xc221,
    0x08a8, 0x18d1, 0x0b7f, 0xb43e, 0x4235, 0x174f,
    // n = 52
    0x09bf, 0x7b82, 0x7901, 0x5baf, 0x9e3d, 0xe2d0, 0xd0d9, 0x449f, 0x30c8, 0x5d1a, 0x38ab, 0x03c7,
    0x9d89, 0x6e88, 0x6096, 0x0753, 0xee67, 0xa236, 0xc702, 0x398a, 0xc381, 0x9422, 0xa30d, 0x1157,
    0x4f45, 0x80e2, 0xbb33, 0x9c4d, 0xa8c2, 0x47bf, 0x4acb, 0x6fcb, 0xcbc9, 0x0daa, 0x13fc, 0xc57e,
    0x35e3, 0xa0f0, 0x6ddd, 0xf9f8, 0x9b96, 0x616f, 0x0d3b, 0xfdec, 0xb9d1, 0x387f, 0xa505, 0x5979,
    0x7a25, 0xd005, 0xb7ce, 0x686b, 0xd1d4, 0x7011, 0xea6c, 0xf263, 0xd8df, 0x2def, 0x0b06, 0x40ea,
    0x1e6d, 0xe2c9, 0xaf43, 0x4edf, 0x6382, 0x1a5c, 0xb0b1, 0x42a2, 0x1a95, 0x4fff, 0x6348, 0x4a33,
    0x117d, 0x8b19, 0x7a48, 0xddf6, 0xf448, 0xb1a3, 0x474b, 0xa141, 0x2294, 0x688c, 0xa8d7, 0x57d9,
    0x3c0f, 0x5098, 0x51d7, 0x6d6d, 0xe3cc, 0xc5ed, 0xa5d0, 0x6a66, 0x927c, 0x00d0, 0x603d, 0xbcf1,
    0x64b7, 0x9622, 0xbcd1, 0x2d01, 0x0d03, 0x9a11, 0xa6cf, 0xefec, 0xb098, 0xca3a, 0x20cc, 0x6a3f,
    0xfd62, 0x19d4, 0x8623, 0x232c, 0x4bc9, 0xe2bd, 0x99cb, 0xc627, 0x113c, 0xae59, 0x7f3d, 0x46b2,
    0xe895, 0x62a3, 0xbbf8, 0x6e30, 0xa3cf, 0x8226, 0x3d7e, 0x7461, 0x8d66, 0x419f, 0xfe73, 0x50d4,
    0x938a, 0xf8be, 0x3bb8, 0x84ce, 0x192b, 0xa1ae, 0x1d7b, 0xec89, 0xcc18, 0xfcbd, 0x0d33, 0x1854,
    0xc9e4, 0xf029, 0xe57f, 0x8bc6, 0xe772, 0xe30e, 0x3cd3, 0xda07, 0x98f6, 0x0608, 0x5064, 0x4e28,
    // n = 54
    0x7635, 0x269c, 0x85a4, 0xa415, 0x86b0, 0x41ee, 0xcac2, 0x5701, 0xc5bb, 0x8a14, 0xe9ef, 0xc760,
    0xa6c6, 0x8701, 0xe971, 0xf051, 0x4f42, 0xbbb9, 0xb0f4, 0x2d36, 0x5144, 0x0ac1, 0xf723, 0x3b33,
    0x65d8, 0xb529, 0xea7b, 0x7857, 0x495c, 0x3a63, 0x36c4, 0x2ee9, 0x1782, 0xa8b3, 0xb7f4, 0xf375,
    0x2dbd, 0x64ef, 0x58c0, 0xf15a, 0xf466, 0x5f18, 0x4510, 0x2bbd, 0x2478, 0x1eff, 0x155e, 0x4b84,
    0xf07a, 0x347f, 0xd28c, 0x7bf5, 0x167c, 0x5d69, 0x588c, 0xadb9, 0x2f49, 0x2699, 0xe978, 0xd501,
    0x7df8, 0x4968, 0x5334, 0x1844, 0x2d53, 0xc05b, 0x81da, 0xecfc, 0xabd8, 0x3dcb, 0xbaac, 0x4cc2,
    0x1b8c, 0x9932, 0x88a6, 0xa80b, 0xdc81, 0x2a04, 0x704b, 0xf846, 0x745c, 0xcec5, 0x20c3, 0x2717,
    0xca6b, 0x439f, 0xf9de, 0x57d5, 0xd758, 0x46c0, 0x8da9, 0xb43d, 0x7634, 0x0850, 0x66ae, 0x7b7c,
    0x3835, 0x830a, 0xb1ee, 0xbf3d, 0xbb16, 0x4a8b, 0xdbdc, 0xb009, 0x8a89, 0xa0cf, 0x491a, 0xb2fc,
    0xb8f8, 0x2e88, 0x9912, 0xa057, 0xe9d4, 0xf9d9, 0xeb52, 0x306e, 0x64a0, 0x59aa, 0x7982, 0x62db,
    0x7994, 0xd842, 0xd461, 0xa00d, 0xa128, 0xfbb1, 0xd312, 0xf8e6, 0x03ac, 0xddae, 0x6c14, 0xb68c,
    0x4750, 0xa380, 0x6e20, 0xabf2, 0x7c26, 0x3538, 0x454e, 0x8368, 0x2321, 0xa213, 0x0c44, 0x7d55,
    0x2c77, 0x67aa, 0x204f, 0x9150, 0x17f6, 0x3dd1, 0x193c, 0xed00, 0xc291, 0xe081, 0x1fd5, 0x5787,
    0xaa45, 0x45a6, 0xa4fb, 0xd8fa, 0x7e6c, 0x1d9e,
    // n = 56
    0x7213, 0xbf93, 0xe45b, 0x6216, 0x41fe, 0xce6a, 0xdd7b, 0xd117, 0x8d96, 0x2dfd, 0x6d85, 0x01de,
    0xe4b8, 0x4f7d, 0x65e9, 0x5c06, 0x8385, 0x78c7, 0x1281, 0x89ea, 0xe220, 0x77e1, 0xbdfe, 0xeadb,
    0xc6ad, 0x75b5, 0x8f57, 0xfd7b, 0x4160, 0x62b7, 0x4210, 0x3395, 0x78b3, 0xf137, 0xb297, 0xe420,
    0xe210, 0x9ce9, 0x80f8, 0x40e5, 0x5ba2, 0xa9c1, 0x060b, 0x82ee, 0x3f87, 0x2d7e, 0x0e46, 0x0e74,
    0x7dd7, 0xba26, 0xce86, 0xce48, 0xa4a4, 0xc6da, 0x95fb, 0x6739, 0x4f45, 0x7f8d, 0xc460, 0x0927,
    0xb662, 0x0861, 0x1e06, 0xfca8, 0xf0ba, 0x5219, 0x6f59, 0xc49f, 0x6db1, 0x1a6e, 0x67e5, 0x9705,
    0x75d0, 0x249f, 0x9a77, 0x363d, 0x9885, 0x0c8a, 0x0bc8, 0x198c, 0x3c6a, 0xef8a, 0xf8d8, 0x96b6,
    0x25aa, 0x1902, 0x36c8, 0x84a7, 0xfcbd, 0xa7e8, 0x044d, 0x97d2, 0x0fa4, 0x5dea, 0x5371, 0x2cf7,
    0xca68, 0x38ca, 0x9a01, 0x73c2, 0x4819, 0x3e2a, 0x425b, 0x1722, 0x71e4, 0x43e3, 0x42a0, 0x8cab,
    0xf49a, 0x4f18, 0xaba4, 0x8ce2, 0x2a2e, 0xfeb9, 0xbd2b, 0xcd51, 0x3550, 0xcc77, 0x3b3a, 0xfc0a,
    0x64cd, 0x71aa, 0x366f, 0xa566, 0x506b, 0x20f7, 0x5264, 0x3603, 0x1585, 0x2baf, 0xd132, 0x4788,
    0x80bf, 0xc0e2, 0x6aac, 0x81b1, 0x7eba, 0x50f4, 0x1157, 0x4c9e, 0x8ff9, 0xf7c1, 0x1eb8, 0x24eb,
    0x0e3c, 0x992a, 0xb143, 0xa919, 0xf002, 0x7223, 0xdd69, 0x8272, 0xa50a, 0x545f, 0xa67a, 0x90a8,
    0x007a, 0xc622, 0x9222, 0xbb7a, 0x88dd, 0x1110, 0x346f, 0x6677, 0x2a4e, 0xf7ec, 0x1fc1, 0xd940,
    // n = 58
    0x87b3, 0x20f8, 0xdb0a, 0x682c, 0x4d65, 0x011a, 0xc7fa, 0xbe0e, 0x8ce0, 0x27f0, 0x3797, 0x70e8,
    0x59ba, 0xf58a, 0xa34a, 0xcf74, 0x09fd, 0x3a7b, 0x00fe, 0xfa0e, 0xa5f8, 0x0de3, 0x8c75, 0x890a,
    0xdeb0, 0x52c5, 0x534b, 0x9e51, 0xd397, 0x3b63, 0xbd87, 0xe276, 0xb501, 0x731c, 0xee0a, 0x7e2e,
    0xe228, 0x64eb, 0x6ff5, 0xca69, 0xb6f3, 0x9e62, 0x752f, 0xe163, 0xdd21, 0xf771, 0xfc6e, 0x5bbb,
    0x4590, 0xd2d6, 0xfd4b, 0xff10, 0xde9e, 0xd250, 0xfc01, 0x317b, 0xf70a, 0x3e4d, 0x11f0, 0x2be8,
    0xa071, 0xee36, 0x3dda, 0x4db7, 0xd4f5, 0x4436, 0x2b33, 0x5539, 0xd7a0, 0xbb12, 0x1548, 0x975a,
    0xba5c, 0x70b0, 0xfae5, 0xdd4d, 0xf8ac, 0x59c7, 0x99b5, 0x2691, 0x121b, 0xbafe, 0x3648, 0xcbc7,
    0xcdb0, 0x8aee, 0xe71b, 0x0b0f, 0xbafe, 0x8f9f, 0x14fd, 0x687c, 0x218e, 0xa38d, 0x5e17, 0xdcf7,
    0xace4, 0x5da2, 0x84bd, 0x7631, 0xde62, 0x055c, 0xb960, 0x077f, 0xad7c, 0x63da, 0x86e3, 0x56de,
    0xfaff, 0x90fb, 0xdbb0, 0xbf44, 0xea58, 0xaf2f, 0x893c, 0xf891, 0xce21, 0x7636, 0x2a38, 0xb69e,
    0xdb33, 0xe962, 0x2be3, 0x044b, 0x1847, 0x70d4, 0x3675, 0xee3c, 0x62c3, 0xdda9, 0x1308, 0xd832,
    0x6eb4, 0xd2ad, 0x3f57, 0xf147, 0x6b9b, 0xc674, 0xee9f, 0x841b, 0x8d8d, 0xe79f, 0x103a, 0x64bb,
    0x88d9, 0xae69, 0xb184, 0x3987, 0x55d2, 0x8ddf, 0x32fb, 0x23ec, 0x01be, 0xde36, 0x3c92, 0x2fea,
    0xbad7, 0xe808, 0xd9e9, 0x9167, 0xa6bb, 0x7b89, 0x29c4, 0x1814, 0x6d40, 0xaab2, 0x54da, 0x366e,
    0xb22d, 0x64c6, 0xafa9, 0x749d, 0x3392, 0x47cd,
    // n = 60
    0x311e, 0xc61c, 0x3f34, 0xb714, 0x0ab9, 0x2066, 0x38e0, 0x6cd9, 0x4e21, 0x4340, 0x834b, 0x6a7c,
    0x024f, 0xb5bf, 0xe106, 0x1663, 0x16f2, 0x38ee, 0x6f42, 0x666d, 0xd811, 0x6bfe, 0x6459, 0x50f1,
    0xbb18, 0x7891, 0x1ff8, 0xb0de, 0x511c, 0x0180, 0xe484, 0xa9a8, 0x601a, 0x30c8, 0x5655, 0x8fa9,
    0x4863, 0x10d9, 0x0af8, 0xe65e, 0xcc4b, 0xa1a3, 0xe210, 0xb1f5, 0x7891, 0x3541, 0xcddc, 0x599c,
    0x2ef0, 0x01a9, 0xad64, 0x7a44, 0x5719, 0x4ce1, 0x8ab3, 0xc49a, 0x8c5e, 0x2c3d, 0x7376, 0x59f8,
    0x72e4, 0x587f, 0xee35, 0xc3e3, 0x64b6, 0x35b4, 0xbb54, 0x88ab, 0xca42, 0xea55, 0x6486, 0x0d60,
    0x1d4e, 0xd5e0, 0xc6e0, 0x25ac, 0x1d8e, 0xa3d2, 0x973c, 0x0b66, 0x4c87, 0x2f44, 0x7fd5, 0xb21e,
    0x851a, 0xc7be, 0x3780, 0xb193, 0x9181, 0xe6c6, 0x45ce, 0x5001, 0xe097, 0x41c2, 0x1037, 0x046f,
    0xb813, 0x4b01, 0x0d1e, 0xa45f, 0x0e61, 0xb47d, 0x9b50, 0xdd42, 0x86df, 0x4296, 0xdbb8, 0x207d,
    0x6e22, 0xe973, 0x5416, 0x38e8, 0x7041, 0x3eb7, 0xbc87, 0xed5c, 0x488c, 0x4384, 0x4d5e, 0x517c,
    0xc8dd, 0xfc85, 0x7643, 0x7039, 0x48f6, 0x31ce, 0x90f2, 0x774c, 0xe4e5, 0x4bb0, 0x5d80, 0x5dc0,
    0xae9c, 0x5214, 0x1348, 0x9b25, 0xdce4, 0x71d8, 0x3ef4, 0xd7ab, 0xb644, 0xa336, 0x9d54, 0x5d00,
    0xf9ba, 0x08fa, 0x56f7, 0xdb59, 0x7c1f, 0x121c, 0x06fe, 0xfa5b, 0x70f5, 0x8da9, 0x66c8, 0xc421,
    0x429a, 0x1ff7, 0x7a2c, 0x78ba, 0x0841, 0xf8e5, 0x152d, 0x85cd, 0x2158, 0x5e39, 0x300d, 0xdbe8,
    0x90a4, 0xd21b, 0x8543, 0xbb49, 0xfa86, 0x856d, 0xdbd3, 0xdc2e, 0xda60, 0xd186, 0x908f, 0xc484,
    // n = 62
    0x4970, 0xcc78, 0x0435, 0x9b1a, 0xbe8f, 0xe931, 0xad6a, 0xed23, 0x39e6, 0xa6f8, 0x7de4, 0x075b,
    0x4d7d, 0x16c0, 0x76e5, 0x880b, 0x7bc5, 0xa4b7, 0x0316, 0x5e0e, 0x64c7, 0xe11c, 0xc292, 0x591e,
    0x2d93, 0x0868, 0x0f8c, 0xb963, 0xdc78, 0xee70, 0xc6b1, 0xad61, 0xc6cb, 0xe32b, 0x7c69, 0x9cca,
    0x8c77, 0x9017, 0xfa15, 0xcfad, 0xdf60, 0xfd17, 0x706f, 0x0302, 0x844a, 0x4b37, 0x6997, 0x68fc,
    0xec59, 0x3402, 0x1662, 0x4932, 0x21c8, 0xe009, 0xb26f, 0x5282, 0x24f1, 0x2b1f, 0x3b28, 0x947e,
    0x8727, 0x7e2e, 0xd0bd, 0xaca5, 0x75cf, 0x92d9, 0xa628, 0xeb13, 0x6e4f, 0x435c, 0xa0f7, 0xddbd,
    0x30d3, 0x0676, 0x7ad2, 0xdb15, 0x82b4, 0xa1dc, 0xd802, 0x7386, 0x1bfe, 0x8378, 0x663c, 0x2dc5,
    0x10c8, 0xa508, 0x948f, 0x1d82, 0x8c87, 0x39b1, 0x9923, 0x6458, 0x90c0, 0xc8ff, 0xc7fb, 0x531f,
    0x56f1, 0x3f39, 0xa362, 0x7a5e, 0x22bf, 0x145f, 0x806e, 0x4db4, 0xc853, 0x0e5c, 0xe734, 0x6627,
    0x2b05, 0xa6c5, 0x911c, 0xe7c9, 0x7bba, 0xe794, 0x8fb9, 0xbd22, 0xd0f9, 0xdd72, 0x6d98, 0xec6e,
    0xe6d7, 0xd851, 0xba0f, 0x9ca0, 0x8f71, 0xad59, 0x2eba, 0xfdc6, 0x84a2, 0x5b4b, 0xbe6d, 0xaa73,
    0xfe17, 0xbcc4, 0x0dee, 0xc6a6, 0x84e6, 0x32a0, 0xe8fa, 0xbfad, 0xdfc0, 0x9d26, 0xbbb9, 0x3459,
    0x9553, 0xfdb3, 0xb836, 0x6518, 0xfe4a, 0x9671, 0x5378, 0x6d4f, 0xbf05, 0x20bf, 0x926e, 0xf80f,
    0x3c24, 0x12c9, 0xbd70, 0x5062, 0x7736, 0xb7e7, 0x39eb, 0x1ddb, 0x57c0, 0x5fbf, 0xe5fb, 0xff05,
    0x6f64, 0x5650, 0xde72, 0xf580, 0x0389, 0x25a8, 0x3cd4, 0x2b8e, 0x1022, 0x0063, 0xd5ee, 0x9541,
    0x3b91, 0x766b, 0x537f, 0x5ee9, 0x6bc4, 0x9f28,
    // n = 64
    0x8f54, 0x5cf1, 0xb9a1, 0xfdd7, 0xaea7, 0x3787, 0xbf5f, 0x4329, 0xdfb9, 0xd9c8, 0xe6fe, 0xd186,
    0x4e38, 0x79e6, 0x7dfd, 0x8a23, 0xb41d, 0xa4e9, 0x9b03, 0x4366, 0x81b4, 0xf269, 0x4afd, 0xabbf,
    0xb7fb, 0xd157, 0x52c0, 0x086f, 0x3790, 0x7ce0, 0x171a, 0xac20, 0x7d87, 0x3237, 0x8e32, 0x9cc3,
    0x848a, 0x95c2, 0x894a, 0x9593, 0x0539, 0x15dd, 0x5e1c, 0x9d70, 0x8244, 0xcf4d, 0x2154, 0xd5a2,
    0x86d3, 0xe9f7, 0xbcf2, 0x0b41, 0x5359, 0x234a, 0x13cf, 0x104b, 0x4cae, 0xc2f0, 0xa26a, 0xf5bc,
    0xa7b7, 0xd426, 0xd902, 0xbc67, 0x8191, 0x4a9d, 0xc4f2, 0x3a40, 0x02d1, 0x2c2a, 0xf604, 0xf905,
    0x5700, 0x8bbc, 0x8ad7, 0xf0e8, 0x16f9, 0x7ae5, 0xc66f, 0xcffb, 0xa74b, 0x7519, 0x3add, 0x023b,
    0x9099, 0xb973, 0x46f2, 0xbf26, 0xbc75, 0x8dd5, 0xdeab, 0x3848, 0x36e9, 0x6fc8, 0x9b0c, 0xc266,
    0x3c5f, 0xe3c1, 0xe019, 0x9d54, 0xdb7a, 0x631d, 0xb20b, 0x0dff, 0xcc3a, 0xa625, 0xf9a0, 0xae67,
    0x25c6, 0x06fc, 0x2011, 0x5a8f, 0xf6fa, 0xb12a, 0xea0f, 0x4dfb, 0x5564, 0x8e10, 0x1a4f, 0x53c3,
    0x2893, 0x50ab, 0x9e22, 0xf2e1, 0x5ab4, 0x749c, 0x9114, 0x44cf, 0xc984, 0xd991, 0xfeb7, 0x595a,
    0x5935, 0x78af, 0xe526, 0x3f7b, 0x31d6, 0x6422, 0xb86d, 0xc71e, 0x90fa, 0x9ffd, 0xe451, 0x902f,
    0xc078, 0x9a6e, 0xa519, 0x35a9, 0x8951, 0x2ae2, 0x8bfb, 0x154d, 0x66df, 0x8af5, 0xf76c, 0x6d49,
    0x3ca9, 0xb7bf, 0xad56, 0xb0ca, 0x52ad, 0x0b6a, 0x2d49, 0xc388, 0xc0db, 0x25b4, 0x0b30, 0x6189,
    0x1cbf, 0xbb8f, 0xd97a, 0x9b07, 0x6be3, 0x6756, 0xee16, 0xbb8b, 0xb134, 0xeee8, 0x61bb, 0x55fc,
    0x19be, 0xe373, 0xe458, 0xcb42, 0x7980, 0xc0f0, 0x057a, 0x31e5, 0xd6c6, 0x0999, 0x01ec, 0x6426,
};

struct Err {
    double max_abs = 0, rel = 0, row = 0;
};
Err err_of(const std::vector<float>& a, const std::vector<double>& b, size_t row_len = H) {
    Err e;
    double n = 0, d = 0;
    for (size_t i = 0; i < a.size(); ++i) {
        const double x = std::fabs((double) a[i] - b[i]);
        if (x > e.max_abs) e.max_abs = x;
        n += x;
        d += std::fabs(b[i]);
    }
    e.rel = n / (d + 1e-30);
    for (size_t t0 = 0; t0 < a.size(); t0 += row_len) {
        double mean = 0;
        for (size_t i = t0; i < t0 + row_len; ++i) mean += std::fabs(b[i]) / (double) row_len;
        for (size_t i = t0; i < t0 + row_len; ++i) {
            const double r = std::fabs((double) a[i] - b[i]) / std::fmax(std::fabs(b[i]), mean + 1e-30);
            if (r > e.row) e.row = r;
        }
    }
    return e;
}

// the PAIR1 expert on `nt` tokens of x, gate/up rows in `parts` ranges and down rows in parts + 1
void cpu_expert(const cpu::NativeFmt& f, cpu::Exl3Isa isa, const uint8_t* blob, const float* x, int nt, int parts,
                std::vector<float>& out) {
    std::vector<std::vector<float>> ff((size_t) nt, std::vector<float>((size_t) FF));
    const float* xp[cpu::kExl3MaxTokens];
    const float* hp[cpu::kExl3MaxTokens];
    float* fp[cpu::kExl3MaxTokens];
    float* op[cpu::kExl3MaxTokens];
    out.assign((size_t) nt * H, 0.f);
    for (int t = 0; t < nt; ++t) {
        xp[t] = x + (size_t) t * H;
        fp[t] = ff[(size_t) t].data();
        hp[t] = fp[t];
        op[t] = out.data() + (size_t) t * H;
    }
    for (int p = 0; p < parts; ++p) cpu::stq_gu_rows(isa, f, blob, xp, nt, fp, FF * p / parts, FF * (p + 1) / parts);
    for (int p = 0; p <= parts; ++p) cpu::stq_down_rows(isa, f, blob, hp, nt, op, H * p / (parts + 1), H * (p + 1) / (parts + 1));
}

// the fixture tiles at rates 44 .. 64 decoded with the 18-bit window, checksummed
int fixture_w18_checks() {
    int failures = 0;
    size_t at = 0;
    for (const Rate& r : kPairRates) {
        if (r.n < 44) {
            at += (size_t) 3 * r.n;
            continue;
        }
        uint32_t sum = 0;
        for (int t = 0; t < 3; ++t) {
            std::vector<uint8_t> tile((size_t) 2 * r.n);
            for (int i = 0; i < r.n; ++i) {
                const uint16_t w = kPairTiles[at + (size_t) t * r.n + i];
                std::memcpy(tile.data() + 2 * i, &w, 2);
            }
            float wv[256];
            const cpu::StqPair& p = cpu::stq_pair_row(r.n);
            uint32_t cw[128];
            cpu::stq_tile_codewords(tile.data(), r.n, cpu::kStqPairW18Window, cw);
            for (int j = 0; j < 128; ++j) {
                uint16_t w0, w1;
                cpu::stq_decode_pair(cw[j], p, w0, w1);
                const int in = 2 * ((j / 4) % 4) + 8 * (j % 2), out = j / 16 + 8 * ((j % 4) / 2);
                wv[16 * in + out] = k::f32_from_f16(w0);
                wv[16 * (in + 1) + out] = k::f32_from_f16(w1);
            }
            for (int i = 0; i < 256; ++i) sum += (uint32_t) (i + 1) * k::f16_from_f32(wv[i]);
        }
        uint32_t want = 0;
        for (const Rate& w : kPairW18Rates)
            if (w.n == r.n) want = w.sum;
        if (sum != want) {
            std::printf("  fixture W18 n %d: checksum %08x, expected %08x\n", r.n, sum, want);
            ++failures;
        }
        at += (size_t) 3 * r.n;
    }
    std::printf("fixture tiles at rates 44..64 with the W18 window: %s\n", failures ? "DIFFER" : "equal");
    return failures;
}

// the PAIR1 type/window helpers and the W16/W18 id tables
int type_window_checks() {
    int failures = 0;
    auto expect = [&](bool cond, const char* what) {
        if (!cond) {
            std::printf("  type/window: %s\n", what);
            ++failures;
        }
    };
    for (int n = cpu::kStqPairMinN; n <= cpu::kStqPairMaxN; n += 2) {
        const int t = pair_type_of(n, 16);
        expect(cpu::stq_pair_supported(t), "W16 id not supported");
        expect(cpu::stq_pair_n(t) == n, "W16 n mismatch");
        expect(cpu::stq_pair_window(t) == 16, "W16 window mismatch");
        expect(!cpu::stq_pair_is_w18(t), "W16 flagged as W18");
    }
    expect(cpu::stq_pair_n(213) == 16 && cpu::stq_pair_n(214) == 18 && cpu::stq_pair_n(215) == 20 &&
               cpu::stq_pair_n(216) == 22 && cpu::stq_pair_type_from_n(16) == 213 &&
               cpu::stq_pair_type_from_n(22) == 216 && cpu::stq_pair_type_from_n(24) == 192 &&
               cpu::stq_pair_type_from_n(64) == 212 && cpu::stq_pair_type_from_n(17) == 0 &&
               cpu::stq_pair_type_from_n(66) == 0 && cpu::stq_pair_supported(213) &&
               cpu::stq_pair_supported(214) && cpu::stq_pair_supported(215) && cpu::stq_pair_supported(216),
           "sub-24 type/n mapping");
    for (int n = 44; n <= 64; n += 2) {
        const int t = pair_type_of(n, 18);
        expect(cpu::stq_pair_supported(t), "W18 id not supported");
        expect(cpu::stq_pair_n(t) == n, "W18 n mismatch");
        expect(cpu::stq_pair_window(t) == 18, "W18 window mismatch");
        expect(cpu::stq_pair_is_w18(t), "W18 not flagged as W18");
        expect(cpu::stq_pair_matrix_bytes(t, H, FF) == cpu::stq_pair_matrix_bytes(pair_type_of(n, 16), H, FF),
               "W18 and W16 trellis bytes differ");
    }
    expect(!cpu::stq_pair_supported(191) && !cpu::stq_pair_supported(228) && !cpu::stq_pair_supported(0),
           "out-of-range ids accepted");
    expect(cpu::stq_pair_n(191) == 0 && cpu::stq_pair_n(228) == 0 && cpu::stq_pair_window(191) == 0 &&
               cpu::stq_pair_window(228) == 0 && !cpu::stq_pair_is_w18(191) && !cpu::stq_pair_is_w18(228),
           "out-of-range id helpers not zero");
    // W16 ids are 192..216, W18 ids are 217..227, no overlap
    expect(cpu::stq_pair_window(212) == 16 && cpu::stq_pair_window(213) == 16 &&
               cpu::stq_pair_window(216) == 16 && cpu::stq_pair_window(217) == 18,
           "type id boundary 212/213/216/217");
    // a mixed W16 gate/up with a W18 down (and the reverse) is a valid native_fmt layer
    cpu::NativeFmt f;
    std::string err;
    const int gu16 = pair_type_of(46, 16), d18 = pair_type_of(48, 18);
    expect(cpu::native_fmt(gu16, d18, H, FF, f, err) && f.gu_type == gu16 && f.d_type == d18,
           "native_fmt refused W16 gate/up + W18 down");
    expect(cpu::native_fmt(pair_type_of(48, 18), pair_type_of(44, 16), H, FF, f, err),
           "native_fmt refused W18 gate/up + W16 down");
    std::printf("PAIR1 type/window helpers (W16 192..216, W18 217..227, mixed native_fmt): %s\n",
                failures ? "FAIL" : "ok");
    return failures;
}

// the fixture tiles decoded, checksummed
int fixture_checks() {
    int failures = 0;
    size_t at = 0;
    for (const Rate& r : kPairRates) {
        const size_t words = (size_t) 3 * r.n;
        std::vector<uint8_t> tile((size_t) 2 * r.n);
        uint32_t sum = 0;
        for (int t = 0; t < 3; ++t) {
            for (int i = 0; i < r.n; ++i) {
                const uint16_t w = kPairTiles[at + (size_t) t * r.n + i];
                std::memcpy(tile.data() + 2 * i, &w, 2);
            }
            float wv[256];
            const cpu::StqPair& p = cpu::stq_pair_row(r.n);
            uint16_t cw[128];
            cpu::stq_tile_codewords(tile.data(), r.n, cw);
            for (int j = 0; j < 128; ++j) {
                uint16_t w0, w1;
                cpu::stq_decode_pair(cw[j], p, w0, w1);
                const int in = 2 * ((j / 4) % 4) + 8 * (j % 2), out = j / 16 + 8 * ((j % 4) / 2);
                wv[16 * in + out] = k::f32_from_f16(w0);
                wv[16 * (in + 1) + out] = k::f32_from_f16(w1);
            }
            for (int i = 0; i < 256; ++i) sum += (uint32_t) (i + 1) * k::f16_from_f32(wv[i]);
        }
        if (sum != r.sum) {
            std::printf("  fixture n %d: checksum %08x, expected %08x\n", r.n, sum, r.sum);
            ++failures;
        }
        at += words;
    }
    std::printf("fixture tiles at 21 even rates (Sushi's exl3_pair1_tiles): %s\n", failures ? "DIFFER" : "equal");
    return failures;
}

// the dequantizer against the fixture's row-major weights (the same decode, through stq_dequant_inner)
int dequant_checks() {
    int failures = 0;
    size_t at = 0;
    for (const Rate& r : kPairRates) {
        std::vector<uint8_t> w((size_t) 2 * r.n);   // one 16 x 16 tile
        for (int i = 0; i < r.n; ++i) {
            const uint16_t v = kPairTiles[at + i];
            std::memcpy(w.data() + 2 * i, &v, 2);
        }
        std::vector<float> inner((size_t) 16 * 16);
        cpu::stq_dequant_inner(cpu::stq_pair_type_from_n(r.n), w.data(), 16, 16, inner.data());
        // the reference: each pair's two fp16 weights at (in, out) and (in + 1, out), out-major
        uint16_t cw[128];
        cpu::stq_tile_codewords(w.data(), r.n, cw);
        const cpu::StqPair& p = cpu::stq_pair_row(r.n);
        for (int j = 0; j < 128; ++j) {
            uint16_t w0, w1;
            cpu::stq_decode_pair(cw[j], p, w0, w1);
            const int in = 2 * ((j / 4) % 4) + 8 * (j % 2), out = j / 16 + 8 * ((j % 4) / 2);
            if (k::f16_from_f32(inner[(size_t) out * 16 + in]) != w0 ||
                k::f16_from_f32(inner[(size_t) out * 16 + in + 1]) != w1) {
                std::printf("  dequant n %d pair %d: DIFFER\n", r.n, j);
                ++failures;
            }
        }
        at += (size_t) 3 * r.n;
    }
    std::printf("stq_dequant_inner at 21 even rates: %s\n", failures ? "DIFFER" : "equal");
    return failures;
}

// the W18 dequantizer against the 18-bit reference decode of the fixture tiles (rates 44..64)
int dequant_w18_checks() {
    int failures = 0;
    size_t at = 0;
    for (const Rate& r : kPairRates) {
        if (r.n < 44) {
            at += (size_t) 3 * r.n;
            continue;
        }
        std::vector<uint8_t> w((size_t) 2 * r.n);
        for (int i = 0; i < r.n; ++i) {
            const uint16_t v = kPairTiles[at + i];
            std::memcpy(w.data() + 2 * i, &v, 2);
        }
        const int type = pair_type_of(r.n, 18);
        std::vector<float> inner((size_t) 16 * 16);
        cpu::stq_dequant_inner(type, w.data(), 16, 16, inner.data());
        uint32_t cw[128];
        cpu::stq_tile_codewords(w.data(), r.n, cpu::kStqPairW18Window, cw);
        const cpu::StqPair& p = cpu::stq_pair_row(r.n);
        for (int j = 0; j < 128; ++j) {
            uint16_t w0, w1;
            cpu::stq_decode_pair(cw[j], p, w0, w1);
            const int in = 2 * ((j / 4) % 4) + 8 * (j % 2), out = j / 16 + 8 * ((j % 4) / 2);
            if (k::f16_from_f32(inner[(size_t) out * 16 + in]) != w0 ||
                k::f16_from_f32(inner[(size_t) out * 16 + in + 1]) != w1) {
                std::printf("  dequant W18 n %d pair %d: DIFFER\n", r.n, j);
                ++failures;
            }
        }
        at += (size_t) 3 * r.n;
    }
    std::printf("stq_dequant_inner W18 at rates 44..64: %s\n", failures ? "DIFFER" : "equal");
    return failures;
}

// Sub-24 rates have no shipped fixture tiles: a deterministic synthetic tile through the type id (213..216) must
// decode exactly as the manual pair decode of stq_pair_row(n).
int sub24_dequant_checks() {
    int failures = 0;
    for (const int n : {16, 18, 20, 22}) {
        std::vector<uint8_t> w((size_t) 2 * n);
        uint32_t s = 0x9e3779b9u ^ (uint32_t) n;
        for (uint8_t& b : w) { s = s * 1664525u + 1013904223u; b = (uint8_t) (s >> 24); }
        std::vector<float> inner((size_t) 16 * 16);
        cpu::stq_dequant_inner(cpu::stq_pair_type_from_n(n), w.data(), 16, 16, inner.data());
        uint16_t cw[128];
        cpu::stq_tile_codewords(w.data(), n, cw);
        const cpu::StqPair& p = cpu::stq_pair_row(n);
        for (int j = 0; j < 128; ++j) {
            uint16_t w0, w1;
            cpu::stq_decode_pair(cw[j], p, w0, w1);
            const int in = 2 * ((j / 4) % 4) + 8 * (j % 2), out = j / 16 + 8 * ((j % 4) / 2);
            if (k::f16_from_f32(inner[(size_t) out * 16 + in]) != w0 ||
                k::f16_from_f32(inner[(size_t) out * 16 + in + 1]) != w1) {
                std::printf("  sub24 dequant n %d pair %d: DIFFER\n", n, j);
                ++failures;
            }
        }
        if (cpu::stq_pair_row(n).mult != 0x58F41BF3u || cpu::stq_pair_row(n).rot != 3u ||
            cpu::stq_pair_row(n).mask0 != 0x8ED78C13u || cpu::stq_pair_row(n).mask1 != 0x8EEE8C03u) {
            std::printf("  sub24 n %d: codebook row does not reuse the n24/n26 row\n", n);
            ++failures;
        }
    }
    std::printf("stq_dequant_inner at sub-24 rates 16,18,20,22 (types 213..216): %s\n", failures ? "DIFFER" : "equal");
    return failures;
}

// the refusals native_fmt makes for PAIR1 types
int fmt_checks() {
    int failures = 0;
    cpu::NativeFmt f;
    std::string err;
    const int t = cpu::kStqPairTypeBase + 20;   // n = 64
    auto refuses = [&](const char* what, bool refused) {
        if (!refused) { std::printf("  native_fmt accepted %s\n", what); ++failures; }
    };
    const bool clamp_ok = cpu::native_fmt(t, t, H, FF, f, err, 10.f) && f.swiglu_limit == 10.f;
    if (!clamp_ok) { std::printf("  native_fmt refused SwiGLU limit: %s\n", err.c_str()); ++failures; }
    // DeepSeek-V4.1 geometry (5120 x 2304) with clamped SwiGLU must be accepted
    const bool ds_ok = cpu::native_fmt(t, t, 5120, 2304, f, err, 10.f) && f.swiglu_limit == 10.f &&
                       f.act_bytes == 5120 * 4 && f.h_bytes == 2304 * 4;
    if (!ds_ok) { std::printf("  native_fmt refused 5120x2304 clamped PAIR1: %s\n", err.c_str()); ++failures; }
    refuses("mixed gate/up types", !cpu::native_fmt(t, t, H, FF, f, err, 0.f, t + 1));
    refuses("a PAIR1 gate with a ggml down", !cpu::native_fmt(t, 8, H, FF, f, err));
    refuses("a PAIR1 gate with an EXL3 down", !cpu::native_fmt(t, cpu::kExl3TypeBase + 4, H, FF, f, err));
    refuses("a width that is not whole blocks", !cpu::native_fmt(t, t, H + 64, FF, f, err));
    refuses("a zero n_ff", !cpu::native_fmt(t, t, H, 0, f, err));
    refuses("a negative n_embd", !cpu::native_fmt(t, t, -128, FF, f, err));
    refuses("an odd rate type", !cpu::stq_pair_supported(cpu::kStqPairTypeBase - 1) &&
                                    !cpu::stq_pair_supported(cpu::kStqPairW18TypeBase + 11) &&
                                    cpu::stq_pair_supported(cpu::kStqPairExtTypeBase) && cpu::stq_pair_supported(t));
    // 192..212 keep their n >= 24 meaning; 213..216 are appended for n = 16, 18, 20, 22.
    const bool map_ok = cpu::stq_pair_n(192) == 24 && cpu::stq_pair_n(212) == 64 && cpu::stq_pair_n(213) == 16 &&
                        cpu::stq_pair_n(214) == 18 && cpu::stq_pair_n(215) == 20 && cpu::stq_pair_n(216) == 22 &&
                        cpu::stq_pair_type_from_n(16) == 213 && cpu::stq_pair_type_from_n(22) == 216 &&
                        cpu::stq_pair_type_from_n(24) == 192 && cpu::stq_pair_type_from_n(64) == 212 &&
                        cpu::stq_pair_type_from_n(17) == 0 && cpu::stq_pair_type_from_n(66) == 0 &&
                        cpu::stq_pair_supported(213) && cpu::stq_pair_supported(214) && cpu::stq_pair_supported(215) &&
                        cpu::stq_pair_supported(216);
    if (!map_ok) { std::printf("  PAIR1 type<->n mapping for 192..212 / 213..216: FAIL\n"); ++failures; }
    // Hand-computed: 5120 * 2304 * n / 128 (n16: *1/8, n18: *9/64, n20: *5/32, n22: *11/64).
    const bool bytes_ok = cpu::stq_pair_matrix_bytes(213, 5120, 2304) == (size_t) 1474560 &&
                          cpu::stq_pair_matrix_bytes(214, 5120, 2304) == (size_t) 1658880 &&
                          cpu::stq_pair_matrix_bytes(215, 5120, 2304) == (size_t) 1843200 &&
                          cpu::stq_pair_matrix_bytes(216, 5120, 2304) == (size_t) 2027520;
    if (!bytes_ok) { std::printf("  PAIR1 sub-24 matrix_bytes literals at 5120x2304: FAIL\n"); ++failures; }
    const bool ok = cpu::native_fmt(t, t, H, FF, f, err) && f.gu_act == cpu::kNativeActF32 && f.d_act == cpu::kNativeActF32 &&
                    f.act_bytes == 4 * (size_t) H && f.h_bytes == 4 * (size_t) FF &&
                    f.gu_row == cpu::stq_pair_matrix_bytes(t, H, 1) && f.d_row == cpu::stq_pair_matrix_bytes(t, FF, 1) &&
                    cpu::stq_pair_matrix_bytes(cpu::kStqPairTypeBase + (40 - 24) / 2, 5120, 2304) ==
                        (size_t) 72 * 320 * 2 * 40 * 2;
    if (!ok) { std::printf("  native_fmt of a PAIR1 layer: %s\n", err.c_str()); ++failures; }
    std::printf("native_fmt PAIR1 refusals and the F32 activation form: %s\n", failures ? "FAIL" : "ok");
    return failures;
}

// the whole expert: every ISA bit for bit the scalar one, against a double reference, and every token position
int parity(int n, int window = 16) {
    const int type = pair_type_of(n, window);
    cpu::NativeFmt f;
    std::string err;
    if (!cpu::native_fmt(type, type, H, FF, f, err)) {
        std::printf("n %d w%d: %s\n", n, window, err.c_str());
        return 1;
    }
    int failures = 0;
    std::mt19937 rng(200 + (unsigned) n + (window == 18 ? 1000u : 0u));
    std::vector<uint8_t> blob(f.bytes);
    random_blob(f, blob.data(), rng);
    std::vector<float> x;
    inputs(x, NT, rng);

    // the double reference: the pair-major inner matrices, then the same Hadamard transforms as EXL3
    std::vector<float> g((size_t) H * FF), u((size_t) H * FF), d((size_t) H * FF);
    cpu::stq_dequant_inner(f.gu_type, blob.data(), H, FF, g.data());
    cpu::stq_dequant_inner(f.gu_type, blob.data() + f.up_off, H, FF, u.data());
    cpu::stq_dequant_inner(f.d_type, blob.data() + f.down_off, FF, H, d.data());
    const uint8_t* v = blob.data() + f.bytes - f.tail;
    std::vector<double> want((size_t) NT * H);
    for (int t = 0; t < NT; ++t) {
        std::vector<double> xd(x.begin() + (size_t) t * H, x.begin() + (size_t) (t + 1) * H), gg((size_t) FF),
            uu((size_t) FF), hh((size_t) FF);
        matrix_d(g, v, v + 2 * H, H, FF, xd.data(), gg.data());
        matrix_d(u, v + 2 * (H + FF), v + 2 * (2 * H + FF), H, FF, xd.data(), uu.data());
        for (int r = 0; r < FF; ++r) hh[(size_t) r] = gg[(size_t) r] / (1.0 + std::exp(-gg[(size_t) r])) * uu[(size_t) r];
        matrix_d(d, v + 4 * (H + FF), v + 4 * (H + FF) + 2 * FF, FF, H, hh.data(), want.data() + (size_t) t * H);
    }

    std::vector<float> sc, got;
    cpu_expert(f, cpu::Exl3Isa::scalar, blob.data(), x.data(), NT, 1, sc);
    auto same = [&](const std::string& what, const std::vector<float>& a, const float* b) {
        if (std::memcmp(a.data(), b, a.size() * sizeof(float)) != 0) {
            std::printf("  n %d %s: DIFFER\n", n, what.c_str());
            ++failures;
        }
    };
    std::vector<float> pool;
    inputs(pool, cpu::kExl3MaxTokens, rng);
    std::memcpy(pool.data(), x.data(), (size_t) H * sizeof(float));
    for (const cpu::Exl3Isa isa : kIsas) {
        const std::string name = cpu::exl3_isa_name(isa);
        if (!cpu::exl3_isa_ok(isa)) { std::printf("n %d w%d %-6s not on this CPU\n", n, window, name.c_str()); continue; }
        cpu_expert(f, isa, blob.data(), x.data(), NT, 1, got);
        const Err e = err_of(got, want);
        const bool ok = e.rel < kRelTol && e.row < kRowTol;
        std::printf("n %-2d w%d %-6s vs double reference: max abs %.3e rel %.3e worst row %.3e %s\n", n, window,
                    name.c_str(), e.max_abs, e.rel, e.row, ok ? "ok" : "FAIL");
        failures += !ok;
        // Scalar, AVX2, AVX2-VNNI, and AVX-512 all use the same q15 stq_prep and 4-quarter integer accumulation,
        // so every ISA must be bit-exact with scalar.
        same(name + " vs scalar", got, sc.data());
        std::vector<float> got_ranges;
        cpu_expert(f, isa, blob.data(), x.data(), NT, 4, got_ranges);
        same(name + " in row ranges vs whole", got_ranges, got.data());
        std::vector<float> alone;
        cpu_expert(f, isa, blob.data(), pool.data(), 1, 1, alone);
        // a token's row in every group size, at the group's first, middle and last place
        for (int nt = 1; nt <= cpu::kExl3MaxTokens; ++nt)
            for (int p = 0; p < nt; ++p) {
                if (p != 0 && p != nt / 2 && p != nt - 1) continue;
                std::vector<float> grp((size_t) nt * H);
                for (int t = 0; t < nt; ++t)
                    std::memcpy(grp.data() + (size_t) t * H, pool.data() + (size_t) (t == p ? 0 : (t < p ? t + 1 : t)) * H,
                                (size_t) H * sizeof(float));
                cpu_expert(f, isa, blob.data(), grp.data(), nt, 1, got);
                if (std::memcmp(got.data() + (size_t) p * H, alone.data(), (size_t) H * sizeof(float)) != 0) {
                    std::printf("  n %d %s token alone vs at %d of %d: DIFFER\n", n, name.c_str(), p, nt);
                    ++failures;
                }
            }
    }
    // NT = 1..8: every group width is bit-exact with the scalar kernel at the same width
    for (const cpu::Exl3Isa isa : kIsas) {
        if (!cpu::exl3_isa_ok(isa)) continue;
        for (int nt = 1; nt <= cpu::kExl3MaxTokens; ++nt) {
            std::vector<float> a, b;
            cpu_expert(f, cpu::Exl3Isa::scalar, blob.data(), pool.data(), nt, 1, a);
            cpu_expert(f, isa, blob.data(), pool.data(), nt, 1, b);
            if (std::memcmp(a.data(), b.data(), a.size() * sizeof(float)) != 0) {
                std::printf("  n %d %s NT=%d: DIFFER\n", n, cpu::exl3_isa_name(isa), nt);
                ++failures;
            }
        }
    }
    return failures;
}

// One expert of arbitrary PAIR1 (gu_type, d_type) — including mixed W16/W18 windows: scalar against the double
// reference, every CPU ISA bit-exact with scalar, and gate/up/down row ranges bit-exact with the whole pass.
int type_pair_parity(int gu_type, int d_type, unsigned seed, const std::string& label) {
    cpu::NativeFmt f;
    std::string err;
    if (!cpu::native_fmt(gu_type, d_type, H, FF, f, err)) {
        std::printf("%s: %s\n", label.c_str(), err.c_str());
        return 1;
    }
    int failures = 0;
    std::mt19937 rng(seed);
    std::vector<uint8_t> blob(f.bytes);
    random_blob(f, blob.data(), rng);
    std::vector<float> x;
    inputs(x, NT, rng);

    std::vector<float> g((size_t) H * FF), u((size_t) H * FF), d((size_t) H * FF);
    cpu::stq_dequant_inner(f.gu_type, blob.data(), H, FF, g.data());
    cpu::stq_dequant_inner(f.gu_type, blob.data() + f.up_off, H, FF, u.data());
    cpu::stq_dequant_inner(f.d_type, blob.data() + f.down_off, FF, H, d.data());
    const uint8_t* v = blob.data() + f.bytes - f.tail;
    std::vector<double> want((size_t) NT * H);
    for (int t = 0; t < NT; ++t) {
        std::vector<double> xd(x.begin() + (size_t) t * H, x.begin() + (size_t) (t + 1) * H), gg((size_t) FF),
            uu((size_t) FF), hh((size_t) FF);
        matrix_d(g, v, v + 2 * H, H, FF, xd.data(), gg.data());
        matrix_d(u, v + 2 * (H + FF), v + 2 * (2 * H + FF), H, FF, xd.data(), uu.data());
        for (int r = 0; r < FF; ++r) hh[(size_t) r] = gg[(size_t) r] / (1.0 + std::exp(-gg[(size_t) r])) * uu[(size_t) r];
        matrix_d(d, v + 4 * (H + FF), v + 4 * (H + FF) + 2 * FF, FF, H, hh.data(), want.data() + (size_t) t * H);
    }
    std::vector<float> sc, got;
    cpu_expert(f, cpu::Exl3Isa::scalar, blob.data(), x.data(), NT, 1, sc);
    const Err e = err_of(sc, want);
    const bool ok = e.rel < kRelTol && e.row < kRowTol;
    if (!ok) {
        std::printf("  %s scalar vs double reference: rel %.3e worst %.3e FAIL\n", label.c_str(), e.rel, e.row);
        ++failures;
    }
    for (const cpu::Exl3Isa isa : kIsas) {
        if (!cpu::exl3_isa_ok(isa)) continue;
        cpu_expert(f, isa, blob.data(), x.data(), NT, 1, got);
        if (std::memcmp(got.data(), sc.data(), got.size() * sizeof(float)) != 0) {
            std::printf("  %s %s vs scalar: DIFFER\n", label.c_str(), cpu::exl3_isa_name(isa));
            ++failures;
        }
        std::vector<float> got_ranges;
        cpu_expert(f, isa, blob.data(), x.data(), NT, 4, got_ranges);
        if (std::memcmp(got_ranges.data(), got.data(), got.size() * sizeof(float)) != 0) {
            std::printf("  %s %s row ranges vs whole: DIFFER\n", label.c_str(), cpu::exl3_isa_name(isa));
            ++failures;
        }
    }
    std::printf("%-38s scalar vs double: rel %.3e worst %.3e %s, ISAs bit-exact %s\n", label.c_str(), e.rel, e.row,
                ok ? "ok" : "FAIL", failures ? "FAIL" : "ok");
    return failures;
}

int parity_w18(int n) {
    char b[48];
    std::snprintf(b, sizeof b, "W18 n%d", n);
    return type_pair_parity(pair_type_of(n, 18), pair_type_of(n, 18), 2000u + (unsigned) n, b);
}

int mixed_parity() {
    int failures = 0;
    failures += type_pair_parity(pair_type_of(46, 16), pair_type_of(48, 18), 5001u, "mixed W16 gu n46 + W18 d n48");
    failures += type_pair_parity(pair_type_of(48, 18), pair_type_of(46, 16), 5002u, "mixed W18 gu n48 + W16 d n46");
    failures += type_pair_parity(pair_type_of(50, 18), pair_type_of(44, 16), 5003u, "mixed W18 gu n50 + W16 d n44");
    failures += type_pair_parity(pair_type_of(44, 18), pair_type_of(64, 18), 5004u, "W18 gu n44 + W18 d n64");
    return failures;
}

// Clamped SwiGLU on PAIR1 (DeepSeek-V4.1 uses limit = 10.0f; test tight limit = 0.5f so clamping actually triggers)
int clamp_checks() {
    const int t40 = cpu::kStqPairTypeBase + (40 - 24) / 2;
    const int t26 = cpu::kStqPairTypeBase + (26 - 24) / 2;
    constexpr float kLim = 0.5f;
    cpu::NativeFmt f_clamp, f_plain;
    std::string err;
    if (!cpu::native_fmt(t40, t26, H, FF, f_clamp, err, kLim) || !cpu::native_fmt(t40, t26, H, FF, f_plain, err, 0.f)) {
        std::printf("clamp_checks: native_fmt failed: %s\n", err.c_str());
        return 1;
    }
    int failures = 0;
    std::mt19937 rng(999);
    std::vector<uint8_t> blob(f_clamp.bytes);
    random_blob(f_clamp, blob.data(), rng);
    std::vector<float> x;
    inputs(x, 2, rng);
    for (float& v : x) v *= 4.0f;   // push gate/up values well past +-0.5 so clamping must trigger

    std::vector<float> g((size_t) H * FF), u((size_t) H * FF), d((size_t) H * FF);
    cpu::stq_dequant_inner(f_clamp.gu_type, blob.data(), H, FF, g.data());
    cpu::stq_dequant_inner(f_clamp.gu_type, blob.data() + f_clamp.up_off, H, FF, u.data());
    cpu::stq_dequant_inner(f_clamp.d_type, blob.data() + f_clamp.down_off, FF, H, d.data());
    const uint8_t* v = blob.data() + f_clamp.bytes - f_clamp.tail;
    std::vector<double> want((size_t) 2 * H);
    for (int t = 0; t < 2; ++t) {
        std::vector<double> xd(x.begin() + (size_t) t * H, x.begin() + (size_t) (t + 1) * H), gg((size_t) FF),
            uu((size_t) FF), hh((size_t) FF);
        matrix_d(g, v, v + 2 * H, H, FF, xd.data(), gg.data());
        matrix_d(u, v + 2 * (H + FF), v + 2 * (2 * H + FF), H, FF, xd.data(), uu.data());
        for (int r = 0; r < FF; ++r) {
            const double gc = std::min(gg[(size_t) r], (double) kLim);
            const double uc = std::max(std::min(uu[(size_t) r], (double) kLim), -(double) kLim);
            hh[(size_t) r] = gc / (1.0 + std::exp(-gc)) * uc;
        }
        matrix_d(d, v + 4 * (H + FF), v + 4 * (H + FF) + 2 * FF, FF, H, hh.data(), want.data() + (size_t) t * H);
    }
    std::vector<float> sc, plain, got;
    cpu_expert(f_clamp, cpu::Exl3Isa::scalar, blob.data(), x.data(), 2, 1, sc);
    cpu_expert(f_plain, cpu::Exl3Isa::scalar, blob.data(), x.data(), 2, 1, plain);
    if (std::memcmp(sc.data(), plain.data(), sc.size() * sizeof(float)) == 0) {
        std::printf("  clamp_checks: clamped output matched unclamped (clamp did not trigger)\n");
        ++failures;
    }
    for (const cpu::Exl3Isa isa : kIsas) {
        if (!cpu::exl3_isa_ok(isa)) continue;
        cpu_expert(f_clamp, isa, blob.data(), x.data(), 2, 1, got);
        const Err e = err_of(got, want);
        const bool exact = std::memcmp(got.data(), sc.data(), got.size() * sizeof(float)) == 0;
        const bool ok = e.rel < kRelTol && e.row < kRowTol && exact;
        std::printf("clamped PAIR1 n40/n26 %-6s (lim=%.1f): rel %.3e worst %.3e vs-scalar %s %s\n",
                    cpu::exl3_isa_name(isa), kLim, e.rel, e.row, exact ? "BIT-EXACT" : "DIFFER", ok ? "ok" : "FAIL");
        failures += !ok;
    }
    return failures;
}

int vnni_bit_exact_check() {
    if (!cpu::cpu_avxvnni_ok()) return 0;
    std::mt19937 rng(42);
    std::vector<float> x;
    inputs(x, 6, rng);
    std::vector<uint8_t> suh((size_t) 2 * H);
    for (int i = 0; i < H; ++i) {
        const uint16_t bits = basalt::kernels::f16_from_f32(i % 2 ? 1.0f : -1.0f);
        std::memcpy(suh.data() + 2 * i, &bits, 2);
    }
    cpu::Exl3Act acts[6];
    const cpu::Exl3Act* ap[6];
    for (int t = 0; t < 6; ++t) {
        cpu::stq_prep(cpu::Exl3Isa::avx2, x.data() + (size_t) t * H, suh.data(), H, acts[t]);
        ap[t] = &acts[t];
    }
    int failures = 0;
    for (const int n : {16, 18, 20, 22, 26, 40, 48, 60}) {
        const int type = cpu::stq_pair_type_from_n(n);
        std::vector<uint8_t> w(cpu::stq_pair_matrix_bytes(type, H, FF));
        for (uint8_t& b : w) b = (uint8_t) (rng() & 0xffu);
        for (const int nt : {1, 6}) {
            std::vector<float> o_base((size_t) nt * FF), o_vnni((size_t) nt * FF);
            float* p_base[6];
            float* p_vnni[6];
            for (int t = 0; t < nt; ++t) {
                p_base[t] = o_base.data() + (size_t) t * FF;
                p_vnni[t] = o_vnni.data() + (size_t) t * FF;
            }
            cpu::exl3_detail::stq_rows_avx2(n, w.data(), H, ap, nt, p_base, 0, FF);
            cpu::exl3_detail::stq_rows_avx2_vnni(n, w.data(), H, ap, nt, p_vnni, 0, FF);
            if (std::memcmp(o_base.data(), o_vnni.data(), o_base.size() * sizeof(float)) != 0) {
                std::printf("  vnni_bit_exact_check: MISMATCH at n=%d nt=%d\n", n, nt);
                ++failures;
            }
        }
    }
    std::printf("stq_rows_avx2 vs stq_rows_avx2_vnni (n=16,18,20,22,26,40,48,60; nt=1,6): %s\n", failures ? "FAIL" : "BIT-EXACT ok");
    return failures;
}

// Direct SIMD PAIR1 rows check for every W16/W18 rate: AVX2, AVX2-VNNI and AVX-512 against scalar, bit for bit.
// (NEON is reached through stq_rows in the ISA parity loop on Arm builds.)
int simd_direct_check() {
    int failures = 0;
    constexpr int NIN = 256, NOUT = 256, kNT = 2;
    std::mt19937 rng(4242);
    std::vector<float> x;
    inputs(x, kNT, rng);   // H-wide; use the first NIN values
    std::vector<uint8_t> suh((size_t) 2 * NIN);
    for (int i = 0; i < NIN; ++i) put_f16(suh.data() + 2 * i, 0.007f * ((i % 7) - 3));
    cpu::Exl3Act act[kNT];
    const cpu::Exl3Act* ap[kNT];
    for (int t = 0; t < kNT; ++t) {
        cpu::stq_prep(cpu::Exl3Isa::avx2, x.data() + (size_t) t * H, suh.data(), NIN, act[t]);
        ap[t] = &act[t];
    }
    for (const int window : {16, 18}) {
        const int n_lo = window == 18 ? cpu::kStqPairW18MinN : cpu::kStqPairMinN;
        for (int n = n_lo; n <= cpu::kStqPairMaxN; n += 2) {
            const int type = pair_type_of(n, window);
            const size_t bytes = cpu::stq_pair_matrix_bytes(type, NIN, NOUT);
            std::vector<uint8_t> w(bytes);
            for (uint8_t& b : w) b = (uint8_t) rng();
            std::vector<float> ref((size_t) kNT * NOUT), got(ref.size());
            float* rp[kNT];
            float* gp[kNT];
            for (int t = 0; t < kNT; ++t) {
                rp[t] = ref.data() + (size_t) t * NOUT;
                gp[t] = got.data() + (size_t) t * NOUT;
            }
            cpu::stq_rows(cpu::Exl3Isa::scalar, type, w.data(), NIN, ap, kNT, rp, 0, NOUT);
            auto cmp = [&](const char* name) {
                if (std::memcmp(got.data(), ref.data(), got.size() * sizeof(float)) != 0) {
                    std::printf("  direct W%d n%d %s vs scalar: DIFFER\n", window, n, name);
                    ++failures;
                }
            };
            if (cpu::exl3_isa_ok(cpu::Exl3Isa::avx2)) {
                cpu::exl3_detail::stq_rows_avx2(n, w.data(), NIN, ap, kNT, gp, 0, NOUT, window);
                cmp("avx2");
                cpu::exl3_detail::stq_rows_avx2_vnni(n, w.data(), NIN, ap, kNT, gp, 0, NOUT, window);
                cmp("avx2-vnni");
            }
            if (cpu::exl3_isa_ok(cpu::Exl3Isa::avx512)) {
                cpu::exl3_detail::stq_rows_avx512(n, w.data(), NIN, ap, kNT, gp, 0, NOUT, window);
                cmp("avx512");
            }
        }
    }
    std::printf("direct SIMD PAIR1 rows bit-exact vs scalar (21 W16 + 11 W18 rates, AVX2/VNNI/AVX-512): %s\n",
                failures ? "FAIL" : "ok");
    return failures;
}

// Exhaustive codebook bound check across all 21 PAIR1 rates x 65,536 16-bit codewords: verifies the exact int16 weight
// bound |w * 4096| <= 15464 and that 8 products/lane against |q15| <= 16384 strictly never overflow int32 (`vpdpwssd`).
int codebook_bound_check() {
    constexpr int64_t kMaxWeightQ = 15464;
    constexpr int64_t kMaxActQ15 = 16384;
    static_assert(8LL * kMaxWeightQ * kMaxActQ15 < (int64_t) INT32_MAX, "PAIR1 quarter accumulator must fit int32");
    int failures = 0;
    int64_t worst_q = 0;
    for (int n = cpu::kStqPairMinN; n <= cpu::kStqPairMaxN; n += 2) {
        const cpu::StqPair& p = cpu::stq_pair_row(n);
        if ((p.mask0 & 0xf000f000u) != 0x80008000u || (p.mask1 & 0xf000f000u) != 0x80008000u ||
            (p.rot != 3u && p.rot != 19u)) {
            std::printf("  codebook_bound_check: n=%d violates pure-int mask/rot invariant\n", n);
            ++failures;
            continue;
        }
        auto int_half = [](uint16_t raw, uint16_t mask_abs) -> int64_t {
            const int64_t x = (int64_t) (raw & mask_abs);
            const int64_t u = x + (x > 2048 ? x - 2048 : 0);
            const int64_t mag = u + (u > 4096 ? u - 4096 : 0);
            return (raw & 0x8000u) ? -mag : mag;
        };
        int64_t rate_max = 0;
        for (uint32_t cw = 0; cw < 65536u; ++cw) {
            uint16_t w0 = 0, w1 = 0;
            cpu::stq_decode_pair((uint16_t) cw, p, w0, w1);
            const double f0 = std::fabs((double) basalt::kernels::f32_from_f16(w0) * 4096.0);
            const double f1 = std::fabs((double) basalt::kernels::f32_from_f16(w1) * 4096.0);
            const int64_t q0 = (int64_t) std::llround(f0);
            const int64_t q1 = (int64_t) std::llround(f1);
            if (std::fabs(f0 - (double) q0) > 1e-6 || std::fabs(f1 - (double) q1) > 1e-6) {
                std::printf("  codebook_bound_check: n=%d cw=%u non-exact integer weight\n", n, cw);
                ++failures;
                break;
            }
            const uint32_t prod = cw * p.mult;
            const uint32_t rot = (prod << p.rot) | (prod >> (32u - p.rot));
            const int64_t iq0 = std::llabs(int_half((uint16_t) prod, (uint16_t) (p.mask0 & 0x0fffu)) +
                                           int_half((uint16_t) (prod >> 16), (uint16_t) ((p.mask0 >> 16) & 0x0fffu)));
            const int64_t iq1 = std::llabs(int_half((uint16_t) rot, (uint16_t) (p.mask1 & 0x0fffu)) +
                                           int_half((uint16_t) (rot >> 16), (uint16_t) ((p.mask1 >> 16) & 0x0fffu)));
            rate_max = std::max(rate_max, std::max(std::max(q0, q1), std::max(iq0, iq1)));
        }
        worst_q = std::max(worst_q, rate_max);
        if (rate_max > kMaxWeightQ) {
            std::printf("  codebook_bound_check: n=%d max |w*4096| = %lld > %lld\n", n, (long long) rate_max,
                        (long long) kMaxWeightQ);
            ++failures;
        }
    }
    std::printf("PAIR1 codebook bound check (25 rates x 65536 cw): max |w*4096| = %lld <= %lld (8*max*16384 = %lld < INT32_MAX) %s\n",
                (long long) worst_q, (long long) kMaxWeightQ, (long long) (8LL * worst_q * kMaxActQ15),
                failures ? "FAIL" : "ok");
    return failures;
}

// The same exactness and weight bound across all 11 W18 rates x 262,144 18-bit codewords.
int codebook_bound_w18_check() {
    constexpr int64_t kMaxWeightQ = 15464;
    constexpr int64_t kMaxActQ15 = 16384;
    static_assert(8LL * kMaxWeightQ * kMaxActQ15 < (int64_t) INT32_MAX, "PAIR1 quarter accumulator must fit int32");
    int failures = 0;
    int64_t worst_q = 0;
    for (const Rate& r : kPairW18Rates) {
        const cpu::StqPair& p = cpu::stq_pair_row(r.n);
        if ((p.mask0 & 0xf000f000u) != 0x80008000u || (p.mask1 & 0xf000f000u) != 0x80008000u ||
            (p.rot != 3u && p.rot != 19u)) {
            std::printf("  codebook_bound_w18_check: n=%d violates pure-int mask/rot invariant\n", r.n);
            ++failures;
            continue;
        }
        auto int_half = [](uint16_t raw, uint16_t mask_abs) -> int64_t {
            const int64_t x = (int64_t) (raw & mask_abs);
            const int64_t u = x + (x > 2048 ? x - 2048 : 0);
            const int64_t mag = u + (u > 4096 ? u - 4096 : 0);
            return (raw & 0x8000u) ? -mag : mag;
        };
        int64_t rate_max = 0;
        for (uint32_t cw = 0; cw < (1u << 18); ++cw) {
            uint16_t w0 = 0, w1 = 0;
            cpu::stq_decode_pair(cw, p, w0, w1);
            const double f0 = std::fabs((double) basalt::kernels::f32_from_f16(w0) * 4096.0);
            const double f1 = std::fabs((double) basalt::kernels::f32_from_f16(w1) * 4096.0);
            const int64_t q0 = (int64_t) std::llround(f0);
            const int64_t q1 = (int64_t) std::llround(f1);
            if (std::fabs(f0 - (double) q0) > 1e-6 || std::fabs(f1 - (double) q1) > 1e-6) {
                std::printf("  codebook_bound_w18_check: n=%d cw=%u non-exact integer weight\n", r.n, cw);
                ++failures;
                break;
            }
            const uint32_t prod = cw * p.mult;
            const uint32_t rot = (prod << p.rot) | (prod >> (32u - p.rot));
            const int64_t iq0 = std::llabs(int_half((uint16_t) prod, (uint16_t) (p.mask0 & 0x0fffu)) +
                                           int_half((uint16_t) (prod >> 16), (uint16_t) ((p.mask0 >> 16) & 0x0fffu)));
            const int64_t iq1 = std::llabs(int_half((uint16_t) rot, (uint16_t) (p.mask1 & 0x0fffu)) +
                                           int_half((uint16_t) (rot >> 16), (uint16_t) ((p.mask1 >> 16) & 0x0fffu)));
            rate_max = std::max(rate_max, std::max(std::max(q0, q1), std::max(iq0, iq1)));
        }
        worst_q = std::max(worst_q, rate_max);
        if (rate_max > kMaxWeightQ) {
            std::printf("  codebook_bound_w18_check: n=%d max |w*4096| = %lld > %lld\n", r.n, (long long) rate_max,
                        (long long) kMaxWeightQ);
            ++failures;
        }
    }
    std::printf("PAIR1 W18 codebook bound check (11 rates x 262144 cw): max |w*4096| = %lld <= %lld %s\n",
                (long long) worst_q, (long long) kMaxWeightQ, failures ? "FAIL" : "ok");
    return failures;
}

}  // namespace

// Median of `runs` timings (µs) of one call, after a warm-up call.
template <typename Fn>
static double median_us(Fn&& fn, int runs = 15) {
    fn();
    std::vector<double> us;
    us.reserve((size_t) runs);
    for (int i = 0; i < runs; ++i) {
        const auto t0 = std::chrono::steady_clock::now();
        fn();
        us.push_back(std::chrono::duration<double, std::micro>(std::chrono::steady_clock::now() - t0).count());
    }
    std::sort(us.begin(), us.end());
    return us[us.size() / 2];
}

// stq_rows over the DeepSeek-V4.1 geometry (5120 x 2304) at n = 28, 16 experts, NT = 1..8: the spill gate for the
// NT >= 5 quarter split. Off the normal test path.
static int bench_stq_rows() {
    constexpr int BH = 5120, BF = 2304, kExperts = 16, kN = 28;
    const int type = cpu::kStqPairTypeBase + (kN - 24) / 2;
    cpu::NativeFmt f;
    std::string err;
    if (!cpu::native_fmt(type, type, BH, BF, f, err)) {
        std::printf("bench: %s\n", err.c_str());
        return 1;
    }
    std::mt19937 rng(7);
    std::vector<uint8_t> w((size_t) f.bytes * kExperts);
    const int dims[6] = {BH, BF, BH, BF, BF, BH};
    for (int e = 0; e < kExperts; ++e) {
        uint8_t* blob = w.data() + (size_t) f.bytes * e;
        for (size_t i = 0; i < f.bytes - f.tail; ++i) blob[i] = (uint8_t) rng();
        uint8_t* v = blob + f.bytes - f.tail;
        for (int m = 0; m < 6; ++m)
            for (int i = 0; i < dims[m]; ++i, v += 2)
                put_f16(v, ((rng() & 1) ? -1.f : 1.f) * (m % 2 ? 1.0f : 0.01f));
    }
    std::vector<float> x((size_t) cpu::kExl3MaxTokens * BH);
    std::uniform_real_distribution<float> ux(-1.f, 1.f);
    for (float& v : x) v = ux(rng);
    std::printf("bench stq_rows n=%d (%dx%d), %d experts, median of 15 runs\n", kN, BH, BF, kExperts);
    for (const int nt : {1, 2, 3, 4, 5, 6, 7, 8}) {
        std::vector<std::vector<float>> ff((size_t) nt, std::vector<float>((size_t) BF));
        std::vector<float> out((size_t) nt * BH);
        const float* xp[cpu::kExl3MaxTokens];
        float* fp[cpu::kExl3MaxTokens];
        float* op[cpu::kExl3MaxTokens];
        for (int t = 0; t < nt; ++t) {
            xp[t] = x.data() + (size_t) t * BH;
            fp[t] = ff[(size_t) t].data();
            op[t] = out.data() + (size_t) t * BH;
        }
        for (const cpu::Exl3Isa isa : kIsas) {
            if (!cpu::exl3_isa_ok(isa) || (nt > 1 && isa == cpu::Exl3Isa::scalar)) continue;
            const double us = median_us([&] {
                for (int e = 0; e < kExperts; ++e) {
                    const uint8_t* blob = w.data() + (size_t) f.bytes * e;
                    cpu::stq_gu_rows(isa, f, blob, xp, nt, fp, 0, BF);
                    cpu::stq_down_rows(isa, f, blob, fp, nt, op, 0, BH);
                }
            });
            const double per = us / kExperts;
            std::printf("  nt=%d %-6s: %.1f us per expert, %.2f GB/s of weights\n", nt, cpu::exl3_isa_name(isa), per,
                        (double) f.bytes / (per * 1e3));
        }
    }
    return 0;
}

// W16 vs W18 PAIR1 rows throughput on the DeepSeek-V4.1 matrix shape (5120 x 2304, n = 48, 56, 64), NT = 1 and 4:
// median of 15 runs per (window, ISA), GB/s of trellis bytes.
static int bench_stq_w16_w18() {
    constexpr int BH = 5120, BF = 2304, kNT = 4;
    std::mt19937 rng(19);
    std::uniform_real_distribution<float> ux(-1.f, 1.f);
    std::vector<float> x((size_t) kNT * BH);
    for (float& v : x) v = ux(rng);
    std::vector<uint8_t> suh((size_t) 2 * BH);
    for (int i = 0; i < BH; ++i) put_f16(suh.data() + 2 * i, ((i % 5) - 2) * 0.01f);
    std::vector<cpu::Exl3Act> acts((size_t) kNT);
    const cpu::Exl3Act* ap[kNT];
    for (int t = 0; t < kNT; ++t) {
        cpu::stq_prep(cpu::Exl3Isa::avx2, x.data() + (size_t) t * BH, suh.data(), BH, acts[(size_t) t]);
        ap[t] = &acts[(size_t) t];
    }
    std::printf("bench PAIR1 rows W16 vs W18 (%dx%d, median of 15 runs, GB/s of trellis weights)\n", BH, BF);
    for (const int n : {48, 56, 64}) {
        const int t16 = pair_type_of(n, 16), t18 = pair_type_of(n, 18);
        std::vector<uint8_t> w16(cpu::stq_pair_matrix_bytes(t16, BH, BF));
        std::vector<uint8_t> w18(cpu::stq_pair_matrix_bytes(t18, BH, BF));
        for (uint8_t& b : w16) b = (uint8_t) rng();
        for (uint8_t& b : w18) b = (uint8_t) rng();
        const double bytes = (double) w16.size();
        for (const int nt : {1, 4}) {
            std::vector<float> out((size_t) nt * BF);
            float* op[cpu::kExl3MaxTokens];
            for (int t = 0; t < nt; ++t) op[t] = out.data() + (size_t) t * BF;
            for (const cpu::Exl3Isa isa : kIsas) {
                if (!cpu::exl3_isa_ok(isa)) continue;
                const double us16 = median_us([&] { cpu::stq_rows(isa, t16, w16.data(), BH, ap, nt, op, 0, BF); });
                const double us18 = median_us([&] { cpu::stq_rows(isa, t18, w18.data(), BH, ap, nt, op, 0, BF); });
                std::printf("  n=%d nt=%d %-6s: W16 %6.1f us (%5.2f GB/s)  W18 %6.1f us (%5.2f GB/s)  W18/W16 %.2fx\n",
                            n, nt, cpu::exl3_isa_name(isa), us16, bytes / (us16 * 1e3), us18,
                            bytes / (us18 * 1e3), us18 / us16);
            }
        }
    }
    return 0;
}

int main(int argc, char** argv) {
    if (argc > 1 && std::string(argv[1]) == "--bench") return bench_stq_rows();
    if (argc > 1 && std::string(argv[1]) == "--bench-w18") return bench_stq_w16_w18();
    int failures = fixture_checks() + fixture_w18_checks() + type_window_checks() + dequant_checks() +
                   sub24_dequant_checks() + dequant_w18_checks() + fmt_checks() + clamp_checks() +
                   vnni_bit_exact_check() + simd_direct_check() + codebook_bound_check() + codebook_bound_w18_check() +
                   mixed_parity();
    for (int n = cpu::kStqPairMinN; n <= cpu::kStqPairMaxN; n += 2) failures += parity(n);
    for (int n = cpu::kStqPairW18MinN; n <= cpu::kStqPairW18MaxN; n += 2) failures += parity_w18(n);
    std::printf("stq_pair1_parity: %d failures\n", failures);
    return failures ? 1 : 0;
}
