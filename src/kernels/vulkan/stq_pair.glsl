layout(push_constant) uniform StqShape {
    uint rows, cols, inner, n, window, mult, rot, mask0, mask1;
} p;

layout(binding = 1, std430) readonly buffer Trellis { uint words[]; };
layout(binding = 2, std430) writeonly buffer Output { float y[]; };

// Each pair of output tiles interleaves its 16-input tiles. A tile contains n halfwords.
vec2 stq_pair(uint col, uint k) {
    uint tile = ((col >> 5) * (p.inner >> 4) + (k >> 4)) * 2 + ((col >> 4) & 1);
    uint base = tile * (p.n >> 1);
    // Undo the pair permutation for output col and consecutive inputs k, k + 1.
    uint j = (col & 7) * 16 + (k & 6) * 2 + ((col & 8) >> 2) + ((k & 8) >> 3);
    uint end = ((j + 1) * p.n) >> 3;
    uint hi = (end - 1) >> 5;
    uint shift = (hi + 1) * 32 - end;
    uint cw = words[base + hi] >> shift;
    if (shift + p.window > 32) {
        // Tail-biting windows wrap to the last word of this tile.
        uint lo = hi == 0 ? (p.n >> 1) - 1 : hi - 1;
        cw |= words[base + lo] << (32 - shift);
    }
    uint product = (cw & ((1u << p.window) - 1)) * p.mult;
    uint rotated = (product << p.rot) | (product >> (32 - p.rot));
    vec2 a = unpackHalf2x16(product & p.mask0);
    vec2 b = unpackHalf2x16(rotated & p.mask1);
    // Scaled sums are multiples of 2^-12, so every nonzero result is normal in half.
    // Round the mantissa to nearest-even explicitly. Half packing can truncate.
    precise vec2 scaled = vec2(a.x + a.y, b.x + b.y) * 4096.0;
    uvec2 bits = floatBitsToUint(scaled);
    return uintBitsToFloat((bits + 0xfffu + ((bits >> 13) & 1u)) & 0xffffe000u);
}
