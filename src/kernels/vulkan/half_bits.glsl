// packHalf2x16 can truncate on RADV. Round ties to even as in f16_bits.hpp.
uint half_bits(float x) {
    uint bits = floatBitsToUint(x);
    uint sign = (bits >> 16) & 32768u;
    int exponent = int((bits >> 23) & 255u) - 127;
    if (exponent < -25) return sign;
    if (exponent > 15) return sign | 0x7c00u;
    uint mantissa = (bits & 0x7fffffu) | 0x800000u;
    uint drop = 13u + uint(max(-14 - exponent, 0));
    uint rounded = (mantissa + (1u << (drop - 1)) - 1u + ((mantissa >> drop) & 1u)) >> drop;
    return sign | ((uint(max(exponent + 14, 0)) << 10) + rounded);
}
