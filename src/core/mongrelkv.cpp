// src/core/mongrelkv.cpp - Engine-level MongrelKV fail-closed security, hardware-accelerated SHA-256 &
// slicing-by-8 CRC32, zero-copy wire staging, RoPE rebasing, and prefix-cache isolation salting.
#include "basalt/core/mongrelkv.hpp"
#include "basalt/core/mongrelkv_parallel.hpp"

#include <algorithm>
#include <array>
#include <cmath>
#include <cstring>
#include <limits>

#if defined(__x86_64__) || defined(_M_X64)
#include <immintrin.h>
#if defined(_MSC_VER)
#include <intrin.h>
#else
#include <cpuid.h>
#endif
#elif defined(__aarch64__)
#include <arm_neon.h>
#if defined(__linux__)
#include <sys/auxv.h>
#ifndef HWCAP_SHA2
#define HWCAP_SHA2 (1UL << 6)
#endif
#elif defined(__APPLE__)
#include <sys/sysctl.h>
#endif
#endif

namespace basalt::core {
namespace {

constexpr uint8_t kMkScopeGenericGlobal = 8u;
constexpr uint16_t kMkGenericGlobalMaxLayers = 64u;

mk_status_t validate_mkkv_tensor_raw_compat(const uint8_t* data, size_t data_len,
                                            const uint8_t* scales_f16, size_t scales_len,
                                            mk_mkkv_quant_t quant, size_t n_elements) noexcept {
    if (quant == MK_MKKV_QUANT_BF16) {
        if (scales_len != 0u || data_len != n_elements * 2u) return MK_ERR_BAD_HEADER;
        for (size_t i = 0u; i < n_elements; ++i) {
            const uint16_t bits = static_cast<uint16_t>(data[i * 2u]) |
                                  (static_cast<uint16_t>(data[i * 2u + 1u]) << 8u);
            if ((bits & 0x7F80u) == 0x7F80u) return MK_ERR_NON_FINITE;
        }
        return MK_OK;
    }
    if ((n_elements % 32u) != 0u) return MK_ERR_BAD_HEADER;
    const size_t n_groups = n_elements / 32u;
    if (scales_len != n_groups * 2u) return MK_ERR_BAD_HEADER;
    if (quant == MK_MKKV_QUANT_INT8_G32) {
        if (data_len != n_elements) return MK_ERR_BAD_HEADER;
        for (size_t g = 0u; g < n_groups; ++g) {
            const uint16_t sb = static_cast<uint16_t>(scales_f16[g * 2u]) |
                                (static_cast<uint16_t>(scales_f16[g * 2u + 1u]) << 8u);
            if ((sb & 0x7C00u) == 0x7C00u) return MK_ERR_NON_FINITE;
            if ((sb & 0x8000u) != 0u) return MK_ERR_BAD_QUANT;
            const int8_t* q = reinterpret_cast<const int8_t*>(data + g * 32u);
            for (size_t j = 0u; j < 32u; ++j) {
                if (q[j] == -128) return MK_ERR_BAD_QUANT;
                if (sb == 0u && q[j] != 0) return MK_ERR_BAD_QUANT;
            }
        }
        return MK_OK;
    }
    if (quant == MK_MKKV_QUANT_INT4_G32) {
        if (data_len != n_elements / 2u) return MK_ERR_BAD_HEADER;
        for (size_t g = 0u; g < n_groups; ++g) {
            const uint16_t sb = static_cast<uint16_t>(scales_f16[g * 2u]) |
                                (static_cast<uint16_t>(scales_f16[g * 2u + 1u]) << 8u);
            if ((sb & 0x7C00u) == 0x7C00u) return MK_ERR_NON_FINITE;
        }
        return MK_OK;
    }
    return MK_ERR_BAD_QUANT;
}

mk_status_t mk_mkkv_parse_compat(const uint8_t* data, size_t len, int strict_bolt_geometry,
                                 mk_mkkv_page_t* out) noexcept {
    if (out != nullptr) std::memset(out, 0, sizeof(*out));
    if (data == nullptr || out == nullptr) return MK_ERR_INVALID_ARG;
    if (len < MK_MKKV_HEADER_BYTES || std::memcmp(data, "MKKV", 4u) != 0 ||
        data[6u] != kMkScopeGenericGlobal) {
        return mk_mkkv_parse(data, len, strict_bolt_geometry, out);
    }
    size_t max_blob_bytes = static_cast<size_t>(1024ull * 1024ull * 1024ull);
    uint64_t max_decoded_bytes = 4ull * 1024ull * 1024ull * 1024ull;
#ifdef MK_MAX_DECODED_BYTES
    {
        size_t mb = 0u, md = 0u;
        mk_status_t lst = mk_resolve_max_page_bytes(&mb);
        if (lst != MK_OK) return lst;
        lst = mk_resolve_max_decoded_bytes(&md);
        if (lst != MK_OK) return lst;
        max_blob_bytes = mb;
        max_decoded_bytes = static_cast<uint64_t>(md);
    }
#endif
    if (len > max_blob_bytes) return MK_ERR_SIZE_LIMIT;
    if (strict_bolt_geometry != 0) return MK_ERR_BAD_HEADER;

    const auto rd16 = [](const uint8_t* p) noexcept -> uint16_t {
        return static_cast<uint16_t>(static_cast<uint16_t>(p[0]) | (static_cast<uint16_t>(p[1]) << 8u));
    };
    const auto rd32 = [](const uint8_t* p) noexcept -> uint32_t {
        return static_cast<uint32_t>(p[0]) | (static_cast<uint32_t>(p[1]) << 8u) |
               (static_cast<uint32_t>(p[2]) << 16u) | (static_cast<uint32_t>(p[3]) << 24u);
    };

    const uint16_t version = rd16(data + 4u);
    const uint8_t quant_byte = data[7u];
    const uint16_t group_size = rd16(data + 8u);
    const uint16_t n_kv_heads = rd16(data + 10u);
    const uint32_t n_tokens = rd32(data + 12u);
    const uint16_t n_layers = rd16(data + 16u);
    const uint16_t flags = rd16(data + 18u);

    if (flags != 0u) return MK_ERR_BAD_FLAGS;
    if (n_tokens == 0u || n_kv_heads == 0u) return MK_ERR_BAD_HEADER;
    if (n_layers == 0u || n_layers > kMkGenericGlobalMaxLayers) return MK_ERR_BAD_HEADER;

    mk_mkkv_quant_t page_quant = MK_MKKV_QUANT_BF16;
    uint8_t is_mixed_v2 = 0u;
    size_t desc_bytes = 0u;
    if (version == MK_MKKV_VERSION_V1) {
        if (quant_byte == 0u) page_quant = MK_MKKV_QUANT_BF16;
        else if (quant_byte == 1u) page_quant = MK_MKKV_QUANT_INT8_G32;
        else if (quant_byte == 2u) page_quant = MK_MKKV_QUANT_INT4_G32;
        else return MK_ERR_BAD_QUANT;
        const uint16_t exp_gs = (page_quant == MK_MKKV_QUANT_BF16) ? 0u : MK_MKKV_GROUP_SIZE;
        if (group_size != exp_gs) return MK_ERR_BAD_HEADER;
        desc_bytes = MK_MKKV_V1_LAYER_DESC_BYTES;
    } else if (version == MK_MKKV_VERSION_V2) {
        if (quant_byte != MK_MKKV_QUANT_MIXED_V2) return MK_ERR_BAD_QUANT;
        if (group_size != 0u) return MK_ERR_BAD_HEADER;
        is_mixed_v2 = 1u;
        desc_bytes = MK_MKKV_V2_LAYER_DESC_BYTES;
    } else {
        return MK_ERR_UNSUPPORTED_VERSION;
    }

    auto* layers = static_cast<mk_mkkv_layer_view_t*>(std::calloc(n_layers, sizeof(mk_mkkv_layer_view_t)));
    if (layers == nullptr) return MK_ERR_ALLOC;

    size_t pos = MK_MKKV_HEADER_BYTES;
    uint64_t expanded_fp32_bytes = 0u;
    uint16_t prev_lid = 0u;
    for (uint16_t i = 0u; i < n_layers; ++i) {
        if (desc_bytes > len - pos) { std::free(layers); return MK_ERR_TRUNCATED; }
        const uint8_t* d = data + pos;
        pos += desc_bytes;

        const uint16_t lid = rd16(d);
        const uint16_t head_dim = rd16(d + 2u);
        if (i > 0u && lid <= prev_lid) { std::free(layers); return MK_ERR_BAD_HEADER; }
        prev_lid = lid;
        if (head_dim == 0u) { std::free(layers); return MK_ERR_BAD_HEADER; }

        mk_mkkv_quant_t lq = page_quant;
        uint32_t k_len = 0u, v_len = 0u, ks_len = 0u, vs_len = 0u;
        if (version == MK_MKKV_VERSION_V1) {
            if (d[4u] != 1u) { std::free(layers); return MK_ERR_BAD_HEADER; }
            if (d[5u] != 0u) { std::free(layers); return MK_ERR_BAD_FLAGS; }
            k_len = rd32(d + 6u);
            v_len = rd32(d + 10u);
            ks_len = rd32(d + 14u);
            vs_len = rd32(d + 18u);
        } else {
            if (d[4u] == 1u) lq = MK_MKKV_QUANT_BF16;
            else if (d[4u] == 2u) lq = MK_MKKV_QUANT_INT8_G32;
            else if (d[4u] == 3u) lq = MK_MKKV_QUANT_INT4_G32;
            else { std::free(layers); return MK_ERR_BAD_QUANT; }
            const uint8_t exp_gs = (lq == MK_MKKV_QUANT_BF16) ? 0u : static_cast<uint8_t>(MK_MKKV_GROUP_SIZE);
            if (d[5u] != exp_gs) { std::free(layers); return MK_ERR_BAD_HEADER; }
            if (d[6u] != 0u || d[7u] != 0u) { std::free(layers); return MK_ERR_BAD_FLAGS; }
            k_len = rd32(d + 8u);
            v_len = rd32(d + 12u);
            ks_len = rd32(d + 16u);
            vs_len = rd32(d + 20u);
        }

        const uint64_t n_el64 = static_cast<uint64_t>(n_tokens) * n_kv_heads * head_dim;
        if (n_el64 == 0u || n_el64 > max_decoded_bytes / 8u) { std::free(layers); return MK_ERR_SIZE_LIMIT; }
        const uint64_t layer_fp32 = n_el64 * 8u;
        if (layer_fp32 > max_decoded_bytes - expanded_fp32_bytes) { std::free(layers); return MK_ERR_SIZE_LIMIT; }
        expanded_fp32_bytes += layer_fp32;
        const size_t n_el = static_cast<size_t>(n_el64);
        size_t exp_dlen = 0u, exp_slen = 0u;
        if (lq == MK_MKKV_QUANT_BF16) {
            exp_dlen = n_el * 2u;
        } else {
            if ((head_dim % 32u) != 0u) { std::free(layers); return MK_ERR_BAD_HEADER; }
            exp_slen = (n_el / 32u) * 2u;
            if (lq == MK_MKKV_QUANT_INT8_G32) {
                exp_dlen = n_el;
            } else {
                if ((n_el % 2u) != 0u) { std::free(layers); return MK_ERR_BAD_HEADER; }
                exp_dlen = n_el / 2u;
            }
        }
        if (k_len != exp_dlen || v_len != exp_dlen || ks_len != exp_slen || vs_len != exp_slen) {
            std::free(layers);
            return MK_ERR_BAD_HEADER;
        }
        const size_t need = exp_dlen * 2u + exp_slen * 2u;
        if (need > len - pos) { std::free(layers); return MK_ERR_TRUNCATED; }
        const uint8_t* k_ptr = data + pos; pos += exp_dlen;
        const uint8_t* v_ptr = data + pos; pos += exp_dlen;
        const uint8_t* ks_ptr = exp_slen ? (data + pos) : nullptr; pos += exp_slen;
        const uint8_t* vs_ptr = exp_slen ? (data + pos) : nullptr; pos += exp_slen;

        const mk_status_t kst = validate_mkkv_tensor_raw_compat(k_ptr, exp_dlen, ks_ptr, exp_slen, lq, n_el);
        if (kst != MK_OK) { std::free(layers); return kst; }
        const mk_status_t vst = validate_mkkv_tensor_raw_compat(v_ptr, exp_dlen, vs_ptr, exp_slen, lq, n_el);
        if (vst != MK_OK) { std::free(layers); return vst; }

        layers[i].layer_id = lid;
        layers[i].head_dim = head_dim;
        layers[i].is_global = 1u;
        layers[i].quant = lq;
        layers[i].k_data = k_ptr;
        layers[i].k_data_len = exp_dlen;
        layers[i].v_data = v_ptr;
        layers[i].v_data_len = exp_dlen;
        layers[i].k_scales_f16 = ks_ptr;
        layers[i].k_scales_len = exp_slen;
        layers[i].v_scales_f16 = vs_ptr;
        layers[i].v_scales_len = exp_slen;
    }
    if (pos != len) { std::free(layers); return MK_ERR_TRAILING_BYTES; }

    out->version = version;
    out->scope = static_cast<mk_mkkv_scope_t>(kMkScopeGenericGlobal);
    out->page_quant = page_quant;
    out->group_size = group_size;
    out->n_kv_heads = n_kv_heads;
    out->n_tokens = n_tokens;
    out->n_layers = n_layers;
    out->is_mixed_v2 = is_mixed_v2;
    out->layers = layers;
    return MK_OK;
}

mk_status_t mk_mkkv_encode_generic_global_compat(bool version2_mixed, mk_mkkv_quant_t v1_quant,
                                                 uint32_t n_tokens, uint16_t n_kv_heads,
                                                 const mk_mkkv_layer_input_t* layers, size_t n_layers,
                                                 int strict_bolt_geometry,
                                                 uint8_t** out_bytes, size_t* out_len) {
    if (out_bytes) *out_bytes = nullptr;
    if (out_len) *out_len = 0u;
    if (!layers || !out_bytes || !out_len) return MK_ERR_INVALID_ARG;
    if (strict_bolt_geometry != 0) return MK_ERR_BAD_HEADER;
    if (n_tokens == 0u || n_kv_heads == 0u || n_layers == 0u || n_layers > kMkGenericGlobalMaxLayers) {
        return MK_ERR_BAD_HEADER;
    }
    auto wr16 = [](std::vector<uint8_t>& b, uint16_t v) {
        b.push_back(static_cast<uint8_t>(v & 0xFFu));
        b.push_back(static_cast<uint8_t>((v >> 8u) & 0xFFu));
    };
    auto wr32 = [](std::vector<uint8_t>& b, uint32_t v) {
        b.push_back(static_cast<uint8_t>(v & 0xFFu));
        b.push_back(static_cast<uint8_t>((v >> 8u) & 0xFFu));
        b.push_back(static_cast<uint8_t>((v >> 16u) & 0xFFu));
        b.push_back(static_cast<uint8_t>((v >> 24u) & 0xFFu));
    };

    std::vector<uint8_t> buf;
    buf.reserve(MK_MKKV_HEADER_BYTES + n_layers * 64u);
    buf.insert(buf.end(), {'M', 'K', 'K', 'V'});
    wr16(buf, version2_mixed ? MK_MKKV_VERSION_V2 : MK_MKKV_VERSION_V1);
    buf.push_back(kMkScopeGenericGlobal);
    const uint8_t hdr_quant = version2_mixed ? MK_MKKV_QUANT_MIXED_V2 : static_cast<uint8_t>(v1_quant);
    const uint16_t hdr_gs = version2_mixed ? 0u : ((v1_quant == MK_MKKV_QUANT_BF16) ? 0u : MK_MKKV_GROUP_SIZE);
    buf.push_back(hdr_quant);
    wr16(buf, hdr_gs);
    wr16(buf, n_kv_heads);
    wr32(buf, n_tokens);
    wr16(buf, static_cast<uint16_t>(n_layers));
    wr16(buf, 0u);

    size_t max_blob_bytes = static_cast<size_t>(1024ull * 1024ull * 1024ull);
    uint64_t max_decoded_bytes = 4ull * 1024ull * 1024ull * 1024ull;
#ifdef MK_MAX_DECODED_BYTES
    {
        size_t mb = 0u, md = 0u;
        mk_status_t lst = mk_resolve_max_page_bytes(&mb);
        if (lst != MK_OK) return lst;
        lst = mk_resolve_max_decoded_bytes(&md);
        if (lst != MK_OK) return lst;
        max_blob_bytes = mb;
        max_decoded_bytes = static_cast<uint64_t>(md);
    }
#endif
    uint64_t expanded_fp32 = 0u;
    for (size_t i = 0u; i < n_layers; ++i) {
        const mk_mkkv_layer_input_t& li = layers[i];
        if (i > 0u && li.layer_id <= layers[i - 1u].layer_id) return MK_ERR_BAD_HEADER;
        if (!li.is_global || li.head_dim == 0u || !li.k_f32 || !li.v_f32) return MK_ERR_BAD_HEADER;
        const mk_mkkv_quant_t lq = version2_mixed ? li.quant : v1_quant;
        const uint64_t n_el64 = static_cast<uint64_t>(n_tokens) * n_kv_heads * li.head_dim;
        if (n_el64 == 0u || n_el64 > max_decoded_bytes / 8u) return MK_ERR_SIZE_LIMIT;
        const uint64_t layer_fp32 = n_el64 * 8u;
        if (layer_fp32 > max_decoded_bytes - expanded_fp32) return MK_ERR_SIZE_LIMIT;
        expanded_fp32 += layer_fp32;
        const size_t n_el = static_cast<size_t>(n_el64);
        if (lq != MK_MKKV_QUANT_BF16 && (li.head_dim % 32u) != 0u) return MK_ERR_BAD_HEADER;

        uint8_t *kd = nullptr, *vd = nullptr, *ks = nullptr, *vs = nullptr;
        size_t kd_len = 0u, vd_len = 0u, ks_len = 0u, vs_len = 0u;
        const mk_status_t kst = mk_mkkv_quantize_tensor(li.k_f32, n_el, lq, &kd, &kd_len, &ks, &ks_len);
        if (kst != MK_OK) { mk_free(kd); mk_free(ks); return kst; }
        const mk_status_t vst = mk_mkkv_quantize_tensor(li.v_f32, n_el, lq, &vd, &vd_len, &vs, &vs_len);
        if (vst != MK_OK) { mk_free(kd); mk_free(ks); mk_free(vd); mk_free(vs); return vst; }

        wr16(buf, li.layer_id);
        wr16(buf, li.head_dim);
        if (!version2_mixed) {
            buf.push_back(1u);
            buf.push_back(0u);
        } else {
            const uint8_t v2_q = static_cast<uint8_t>(static_cast<uint8_t>(lq) + 1u);
            const uint8_t v2_gs = (lq == MK_MKKV_QUANT_BF16) ? 0u : static_cast<uint8_t>(MK_MKKV_GROUP_SIZE);
            buf.push_back(v2_q);
            buf.push_back(v2_gs);
            buf.push_back(0u);
            buf.push_back(0u);
        }
        wr32(buf, static_cast<uint32_t>(kd_len));
        wr32(buf, static_cast<uint32_t>(vd_len));
        wr32(buf, static_cast<uint32_t>(ks_len));
        wr32(buf, static_cast<uint32_t>(vs_len));
        if (kd_len) buf.insert(buf.end(), kd, kd + kd_len);
        if (vd_len) buf.insert(buf.end(), vd, vd + vd_len);
        if (ks_len) buf.insert(buf.end(), ks, ks + ks_len);
        if (vs_len) buf.insert(buf.end(), vs, vs + vs_len);
        mk_free(kd); mk_free(ks); mk_free(vd); mk_free(vs);
        if (buf.size() > max_blob_bytes) return MK_ERR_SIZE_LIMIT;
    }

    auto* out = static_cast<uint8_t*>(std::malloc(buf.size()));
    if (!out) return MK_ERR_ALLOC;
    std::memcpy(out, buf.data(), buf.size());
    *out_bytes = out;
    *out_len = buf.size();
    return MK_OK;
}

constexpr uint32_t kSha256K[64] = {
    0x428a2f98u, 0x71374491u, 0xb5c0fbcfu, 0xe9b5dba5u, 0x3956c25bu, 0x59f111f1u, 0x923f82a4u, 0xab1c5ed5u,
    0xd807aa98u, 0x12835b01u, 0x243185beu, 0x550c7dc3u, 0x72be5d74u, 0x80deb1feu, 0x9bdc06a7u, 0xc19bf174u,
    0xe49b69c1u, 0xefbe4786u, 0x0fc19dc6u, 0x240ca1ccu, 0x2de92c6fu, 0x4a7484aau, 0x5cb0a9dcu, 0x76f988dau,
    0x983e5152u, 0xa831c66du, 0xb00327c8u, 0xbf597fc7u, 0xc6e00bf3u, 0xd5a79147u, 0x06ca6351u, 0x14292967u,
    0x27b70a85u, 0x2e1b2138u, 0x4d2c6dfcu, 0x53380d13u, 0x650a7354u, 0x766a0abbu, 0x81c2c92eu, 0x92722c85u,
    0xa2bfe8a1u, 0xa81a664bu, 0xc24b8b70u, 0xc76c51a3u, 0xd192e819u, 0xd6990624u, 0xf40e3585u, 0x106aa070u,
    0x19a4c116u, 0x1e376c08u, 0x2748774cu, 0x34b0bcb5u, 0x391c0cb3u, 0x4ed8aa4au, 0x5b9cca4fu, 0x682e6ff3u,
    0x748f82eeu, 0x78a5636fu, 0x84c87814u, 0x8cc70208u, 0x90befffau, 0xa4506cebu, 0xbef9a3f7u, 0xc67178f2u,
};

inline uint32_t rotr32(uint32_t x, unsigned n) { return (x >> n) | (x << (32u - n)); }

void sha256_transform_scalar(uint32_t state[8], const uint8_t* data, size_t n_blocks) {
    for (size_t blk = 0u; blk < n_blocks; ++blk, data += 64u) {
        uint32_t w[64];
        for (unsigned i = 0u; i < 16u; ++i) {
            w[i] = (static_cast<uint32_t>(data[i * 4u]) << 24u) |
                   (static_cast<uint32_t>(data[i * 4u + 1u]) << 16u) |
                   (static_cast<uint32_t>(data[i * 4u + 2u]) << 8u) |
                   static_cast<uint32_t>(data[i * 4u + 3u]);
        }
        for (unsigned i = 16u; i < 64u; ++i) {
            const uint32_t s0 = rotr32(w[i - 15u], 7u) ^ rotr32(w[i - 15u], 18u) ^ (w[i - 15u] >> 3u);
            const uint32_t s1 = rotr32(w[i - 2u], 17u) ^ rotr32(w[i - 2u], 19u) ^ (w[i - 2u] >> 10u);
            w[i] = w[i - 16u] + s0 + w[i - 7u] + s1;
        }
        uint32_t a = state[0], b = state[1], c = state[2], d = state[3];
        uint32_t e = state[4], f = state[5], g = state[6], h = state[7];
        for (unsigned i = 0u; i < 64u; ++i) {
            const uint32_t S1 = rotr32(e, 6u) ^ rotr32(e, 11u) ^ rotr32(e, 25u);
            const uint32_t ch = (e & f) ^ ((~e) & g);
            const uint32_t t1 = h + S1 + ch + kSha256K[i] + w[i];
            const uint32_t S0 = rotr32(a, 2u) ^ rotr32(a, 13u) ^ rotr32(a, 22u);
            const uint32_t maj = (a & b) ^ (a & c) ^ (b & c);
            const uint32_t t2 = S0 + maj;
            h = g; g = f; f = e; e = d + t1;
            d = c; c = b; b = a; a = t1 + t2;
        }
        state[0] += a; state[1] += b; state[2] += c; state[3] += d;
        state[4] += e; state[5] += f; state[6] += g; state[7] += h;
    }
}

#if defined(__x86_64__) || defined(_M_X64)
bool detect_x86_shani() {
#if defined(_MSC_VER)
    int info1[4] = {}, info7[4] = {};
    __cpuid(info1, 1);
    const bool has_ssse3 = (info1[2] & (1 << 9)) != 0;
    const bool has_sse41 = (info1[2] & (1 << 19)) != 0;
    if (!has_ssse3 || !has_sse41) return false;
    __cpuidex(info7, 7, 0);
    return (info7[1] & (1 << 29)) != 0;
#else
    unsigned eax = 0u, ebx = 0u, ecx = 0u, edx = 0u;
    if (__get_cpuid(1, &eax, &ebx, &ecx, &edx) == 0) return false;
    const bool has_ssse3 = (ecx & (1u << 9u)) != 0u;
    const bool has_sse41 = (ecx & (1u << 19u)) != 0u;
    if (!has_ssse3 || !has_sse41) return false;
    if (__get_cpuid_count(7, 0, &eax, &ebx, &ecx, &edx) == 0) return false;
    return (ebx & (1u << 29u)) != 0u;
#endif
}

#if defined(__GNUC__) || defined(__clang__)
__attribute__((target("sha,sse4.1")))
#endif
void sha256_transform_shani(uint32_t state[8], const uint8_t* data, size_t n_blocks) {
    const __m128i shuf_mask = _mm_set_epi64x(0x0c0d0e0f08090a0bLL, 0x0405060700010203LL);
    __m128i state0 = _mm_set_epi32(static_cast<int>(state[0]), static_cast<int>(state[1]),
                                   static_cast<int>(state[4]), static_cast<int>(state[5]));
    __m128i state1 = _mm_set_epi32(static_cast<int>(state[2]), static_cast<int>(state[3]),
                                   static_cast<int>(state[6]), static_cast<int>(state[7]));

    #define MK_SHANI_ROUNDS4(MSG_VEC, R_IDX)                                                                         \
        do {                                                                                                         \
            __m128i tmp_ = _mm_add_epi32(                                                                            \
                (MSG_VEC),                                                                                           \
                _mm_setr_epi32(static_cast<int>(kSha256K[(R_IDX)]), static_cast<int>(kSha256K[(R_IDX) + 1u]),        \
                               static_cast<int>(kSha256K[(R_IDX) + 2u]), static_cast<int>(kSha256K[(R_IDX) + 3u]))); \
            state1 = _mm_sha256rnds2_epu32(state1, state0, tmp_);                                                    \
            tmp_ = _mm_shuffle_epi32(tmp_, 0x0E);                                                                    \
            state0 = _mm_sha256rnds2_epu32(state0, state1, tmp_);                                                    \
        } while (0)

    for (size_t blk = 0u; blk < n_blocks; ++blk, data += 64u) {
        const __m128i abef_save = state0;
        const __m128i cdgh_save = state1;

        __m128i msg0 = _mm_shuffle_epi8(_mm_loadu_si128(reinterpret_cast<const __m128i*>(data + 0u)), shuf_mask);
        MK_SHANI_ROUNDS4(msg0, 0u);
        __m128i msg1 = _mm_shuffle_epi8(_mm_loadu_si128(reinterpret_cast<const __m128i*>(data + 16u)), shuf_mask);
        MK_SHANI_ROUNDS4(msg1, 4u);
        msg0 = _mm_sha256msg1_epu32(msg0, msg1);
        __m128i msg2 = _mm_shuffle_epi8(_mm_loadu_si128(reinterpret_cast<const __m128i*>(data + 32u)), shuf_mask);
        MK_SHANI_ROUNDS4(msg2, 8u);
        msg1 = _mm_sha256msg1_epu32(msg1, msg2);
        __m128i msg3 = _mm_shuffle_epi8(_mm_loadu_si128(reinterpret_cast<const __m128i*>(data + 48u)), shuf_mask);
        MK_SHANI_ROUNDS4(msg3, 12u);

        msg0 = _mm_add_epi32(msg0, _mm_alignr_epi8(msg3, msg2, 4));
        msg0 = _mm_sha256msg2_epu32(msg0, msg3);
        MK_SHANI_ROUNDS4(msg0, 16u);
        msg2 = _mm_sha256msg1_epu32(msg2, msg3);

        msg1 = _mm_add_epi32(msg1, _mm_alignr_epi8(msg0, msg3, 4));
        msg1 = _mm_sha256msg2_epu32(msg1, msg0);
        MK_SHANI_ROUNDS4(msg1, 20u);
        msg3 = _mm_sha256msg1_epu32(msg3, msg0);

        msg2 = _mm_add_epi32(msg2, _mm_alignr_epi8(msg1, msg0, 4));
        msg2 = _mm_sha256msg2_epu32(msg2, msg1);
        MK_SHANI_ROUNDS4(msg2, 24u);
        msg0 = _mm_sha256msg1_epu32(msg0, msg1);

        msg3 = _mm_add_epi32(msg3, _mm_alignr_epi8(msg2, msg1, 4));
        msg3 = _mm_sha256msg2_epu32(msg3, msg2);
        MK_SHANI_ROUNDS4(msg3, 28u);
        msg1 = _mm_sha256msg1_epu32(msg1, msg2);

        msg0 = _mm_add_epi32(msg0, _mm_alignr_epi8(msg3, msg2, 4));
        msg0 = _mm_sha256msg2_epu32(msg0, msg3);
        MK_SHANI_ROUNDS4(msg0, 32u);
        msg2 = _mm_sha256msg1_epu32(msg2, msg3);

        msg1 = _mm_add_epi32(msg1, _mm_alignr_epi8(msg0, msg3, 4));
        msg1 = _mm_sha256msg2_epu32(msg1, msg0);
        MK_SHANI_ROUNDS4(msg1, 36u);
        msg3 = _mm_sha256msg1_epu32(msg3, msg0);

        msg2 = _mm_add_epi32(msg2, _mm_alignr_epi8(msg1, msg0, 4));
        msg2 = _mm_sha256msg2_epu32(msg2, msg1);
        MK_SHANI_ROUNDS4(msg2, 40u);
        msg0 = _mm_sha256msg1_epu32(msg0, msg1);

        msg3 = _mm_add_epi32(msg3, _mm_alignr_epi8(msg2, msg1, 4));
        msg3 = _mm_sha256msg2_epu32(msg3, msg2);
        MK_SHANI_ROUNDS4(msg3, 44u);
        msg1 = _mm_sha256msg1_epu32(msg1, msg2);

        msg0 = _mm_add_epi32(msg0, _mm_alignr_epi8(msg3, msg2, 4));
        msg0 = _mm_sha256msg2_epu32(msg0, msg3);
        MK_SHANI_ROUNDS4(msg0, 48u);
        msg2 = _mm_sha256msg1_epu32(msg2, msg3);

        msg1 = _mm_add_epi32(msg1, _mm_alignr_epi8(msg0, msg3, 4));
        msg1 = _mm_sha256msg2_epu32(msg1, msg0);
        MK_SHANI_ROUNDS4(msg1, 52u);
        msg3 = _mm_sha256msg1_epu32(msg3, msg0);

        msg2 = _mm_add_epi32(msg2, _mm_alignr_epi8(msg1, msg0, 4));
        msg2 = _mm_sha256msg2_epu32(msg2, msg1);
        MK_SHANI_ROUNDS4(msg2, 56u);

        msg3 = _mm_add_epi32(msg3, _mm_alignr_epi8(msg2, msg1, 4));
        msg3 = _mm_sha256msg2_epu32(msg3, msg2);
        MK_SHANI_ROUNDS4(msg3, 60u);

        state0 = _mm_add_epi32(state0, abef_save);
        state1 = _mm_add_epi32(state1, cdgh_save);
    }
    #undef MK_SHANI_ROUNDS4

    alignas(16) uint32_t s0[4], s1[4];
    _mm_store_si128(reinterpret_cast<__m128i*>(s0), state0);
    _mm_store_si128(reinterpret_cast<__m128i*>(s1), state1);
    state[0] = s0[3]; state[1] = s0[2]; state[2] = s1[3]; state[3] = s1[2];
    state[4] = s0[1]; state[5] = s0[0]; state[6] = s1[1]; state[7] = s1[0];
}
#elif defined(__aarch64__)
bool detect_arm64_sha2() {
#if defined(__linux__)
    return (getauxval(AT_HWCAP) & HWCAP_SHA2) != 0u;
#elif defined(__APPLE__)
    int val = 0;
    size_t len = sizeof(val);
    return sysctlbyname("hw.optional.arm.FEAT_SHA256", &val, &len, nullptr, 0) == 0 && val != 0;
#elif defined(__ARM_FEATURE_CRYPTO) || defined(__ARM_FEATURE_SHA2)
    return true;
#else
    return false;
#endif
}

#if defined(__GNUC__) || defined(__clang__)
__attribute__((target("+crypto")))
#endif
void sha256_transform_arm64(uint32_t state[8], const uint8_t* data, size_t n_blocks) {
    uint32x4_t s0 = vld1q_u32(state);
    uint32x4_t s1 = vld1q_u32(state + 4);
    for (size_t blk = 0u; blk < n_blocks; ++blk, data += 64u) {
        uint32x4_t m0 = vreinterpretq_u32_u8(vrev32q_u8(vld1q_u8(data + 0u)));
        uint32x4_t m1 = vreinterpretq_u32_u8(vrev32q_u8(vld1q_u8(data + 16u)));
        uint32x4_t m2 = vreinterpretq_u32_u8(vrev32q_u8(vld1q_u8(data + 32u)));
        uint32x4_t m3 = vreinterpretq_u32_u8(vrev32q_u8(vld1q_u8(data + 48u)));

        const uint32x4_t a0 = s0;
        const uint32x4_t a1 = s1;
        #define MK_ARM_STEP(M_VEC, R_IDX)                                         \
            do {                                                                  \
                const uint32x4_t wk_ = vaddq_u32((M_VEC), vld1q_u32(kSha256K + (R_IDX))); \
                const uint32x4_t t_ = s0;                                         \
                s0 = vsha256hq_u32(s0, s1, wk_);                                  \
                s1 = vsha256h2q_u32(s1, t_, wk_);                                 \
            } while (0)
        #define MK_ARM_SCHED(W0, W1, W2, W3) \
            do { (W0) = vsha256su1q_u32(vsha256su0q_u32((W0), (W1)), (W2), (W3)); } while (0)

        MK_ARM_STEP(m0, 0u);  MK_ARM_SCHED(m0, m1, m2, m3);
        MK_ARM_STEP(m1, 4u);  MK_ARM_SCHED(m1, m2, m3, m0);
        MK_ARM_STEP(m2, 8u);  MK_ARM_SCHED(m2, m3, m0, m1);
        MK_ARM_STEP(m3, 12u); MK_ARM_SCHED(m3, m0, m1, m2);

        MK_ARM_STEP(m0, 16u); MK_ARM_SCHED(m0, m1, m2, m3);
        MK_ARM_STEP(m1, 20u); MK_ARM_SCHED(m1, m2, m3, m0);
        MK_ARM_STEP(m2, 24u); MK_ARM_SCHED(m2, m3, m0, m1);
        MK_ARM_STEP(m3, 28u); MK_ARM_SCHED(m3, m0, m1, m2);

        MK_ARM_STEP(m0, 32u); MK_ARM_SCHED(m0, m1, m2, m3);
        MK_ARM_STEP(m1, 36u); MK_ARM_SCHED(m1, m2, m3, m0);
        MK_ARM_STEP(m2, 40u); MK_ARM_SCHED(m2, m3, m0, m1);
        MK_ARM_STEP(m3, 44u); MK_ARM_SCHED(m3, m0, m1, m2);

        MK_ARM_STEP(m0, 48u);
        MK_ARM_STEP(m1, 52u);
        MK_ARM_STEP(m2, 56u);
        MK_ARM_STEP(m3, 60u);
        #undef MK_ARM_STEP
        #undef MK_ARM_SCHED

        s0 = vaddq_u32(s0, a0);
        s1 = vaddq_u32(s1, a1);
    }
    vst1q_u32(state, s0);
    vst1q_u32(state + 4, s1);
}
#endif

using Sha256TransformFn = void (*)(uint32_t[8], const uint8_t*, size_t);

Sha256TransformFn select_sha256_transform(bool* is_hw_out = nullptr) {
#if defined(__x86_64__) || defined(_M_X64)
    static const bool has_hw = detect_x86_shani();
    if (is_hw_out) *is_hw_out = has_hw;
    return has_hw ? &sha256_transform_shani : &sha256_transform_scalar;
#elif defined(__aarch64__)
    static const bool has_hw = detect_arm64_sha2();
    if (is_hw_out) *is_hw_out = has_hw;
    return has_hw ? &sha256_transform_arm64 : &sha256_transform_scalar;
#else
    if (is_hw_out) *is_hw_out = false;
    return &sha256_transform_scalar;
#endif
}

void sha256_update_impl(MongrelKvSha256Ctx& ctx, const uint8_t* data, size_t len, Sha256TransformFn xform) {
    if (data == nullptr || len == 0u) return;
    ctx.total_bits += static_cast<uint64_t>(len) * 8u;
    size_t off = 0u;
    if (ctx.buf_len > 0u) {
        const size_t need = 64u - ctx.buf_len;
        const size_t take = std::min(len, need);
        std::memcpy(ctx.buf + ctx.buf_len, data, take);
        ctx.buf_len += take;
        off += take;
        if (ctx.buf_len == 64u) {
            xform(ctx.state, ctx.buf, 1u);
            ctx.buf_len = 0u;
        }
    }
    const size_t rem = len - off;
    const size_t full_blocks = rem / 64u;
    if (full_blocks > 0u) {
        xform(ctx.state, data + off, full_blocks);
        off += full_blocks * 64u;
    }
    if (off < len) {
        ctx.buf_len = len - off;
        std::memcpy(ctx.buf, data + off, ctx.buf_len);
    }
}

void sha256_final_impl(MongrelKvSha256Ctx& ctx, uint8_t out_digest[MK_SHA256_BYTES], Sha256TransformFn xform) {
    if (out_digest == nullptr) return;
    ctx.buf[ctx.buf_len++] = 0x80u;
    if (ctx.buf_len > 56u) {
        std::memset(ctx.buf + ctx.buf_len, 0, 64u - ctx.buf_len);
        xform(ctx.state, ctx.buf, 1u);
        ctx.buf_len = 0u;
    }
    std::memset(ctx.buf + ctx.buf_len, 0, 56u - ctx.buf_len);
    for (unsigned i = 0u; i < 8u; ++i) {
        ctx.buf[56u + i] = static_cast<uint8_t>((ctx.total_bits >> ((7u - i) * 8u)) & 0xFFu);
    }
    xform(ctx.state, ctx.buf, 1u);
    for (unsigned i = 0u; i < 8u; ++i) {
        out_digest[i * 4u + 0u] = static_cast<uint8_t>((ctx.state[i] >> 24u) & 0xFFu);
        out_digest[i * 4u + 1u] = static_cast<uint8_t>((ctx.state[i] >> 16u) & 0xFFu);
        out_digest[i * 4u + 2u] = static_cast<uint8_t>((ctx.state[i] >> 8u) & 0xFFu);
        out_digest[i * 4u + 3u] = static_cast<uint8_t>(ctx.state[i] & 0xFFu);
    }
    volatile uint8_t* p = reinterpret_cast<volatile uint8_t*>(&ctx);
    for (size_t i = 0u; i < sizeof(ctx); ++i) p[i] = 0u;
}

struct Crc32Tables {
    uint32_t t[8][256];
    Crc32Tables() {
        for (uint32_t i = 0u; i < 256u; ++i) {
            uint32_t c = i;
            for (int bit = 0; bit < 8; ++bit) {
                c = (c & 1u) ? ((c >> 1u) ^ 0xEDB88320u) : (c >> 1u);
            }
            t[0][i] = c;
        }
        for (int k = 1; k < 8; ++k) {
            for (uint32_t i = 0u; i < 256u; ++i) {
                const uint32_t prev = t[k - 1][i];
                t[k][i] = (prev >> 8u) ^ t[0][prev & 0xFFu];
            }
        }
    }
};

const Crc32Tables& crc32_tables() {
    static const Crc32Tables tbl;
    return tbl;
}

inline bool is_little_endian_host() {
    const uint16_t x = 1u;
    uint8_t b = 0u;
    std::memcpy(&b, &x, 1u);
    return b == 1u;
}

bool normalize_hex64(const std::string& in, std::string& out) {
    if (in.size() != MK_SHA256_HEX_LEN) return false;
    out.resize(MK_SHA256_HEX_LEN);
    for (size_t i = 0u; i < MK_SHA256_HEX_LEN; ++i) {
        unsigned char c = static_cast<unsigned char>(in[i]);
        if (c >= 'A' && c <= 'F') c = static_cast<unsigned char>(c - 'A' + 'a');
        if (!((c >= '0' && c <= '9') || (c >= 'a' && c <= 'f'))) return false;
        out[i] = static_cast<char>(c);
    }
    return true;
}

bool decode_mk_str_hex32(const mk_str_t& s, uint8_t out_dig[MK_SHA256_BYTES]) {
    if (!s.ptr || s.len == 0u) return false;
    size_t start = 0u, end = s.len;
    auto is_ws = [](unsigned char c) { return c == ' ' || c == '\t' || c == '\r' || c == '\n'; };
    while (start < end && is_ws(static_cast<unsigned char>(s.ptr[start]))) ++start;
    while (end > start && is_ws(static_cast<unsigned char>(s.ptr[end - 1u]))) --end;
    if ((end - start) != MK_SHA256_HEX_LEN) return false;
    std::string tmp(s.ptr + start, MK_SHA256_HEX_LEN);
    return mk_hex_decode_32(tmp.c_str(), out_dig) == MK_OK;
}

bool has_nul(const std::string& s) {
    return s.find('\0') != std::string::npos;
}

bool read_file_from_dir(const std::string& dir, const std::string& path, size_t max_bytes,
                        std::vector<uint8_t>& out, mk_status_t& st_out) {
    uint8_t* raw = nullptr;
    size_t raw_len = 0u;
    st_out = mk_read_file_confined(dir.c_str(), path.c_str(), max_bytes, &raw, &raw_len);
    if (st_out != MK_OK) {
        mk_free(raw);
        return false;
    }
    out.assign(raw, raw + raw_len);
    mk_free(raw);
    return true;
}

void split_parent_and_name(const std::string& path, std::string& dir, std::string& name) {
    const size_t slash = path.find_last_of('/');
    if (slash == std::string::npos) {
        dir.clear();
        name = path;
    } else if (slash == 0u) {
        dir = "/";
        name = path.substr(1u);
    } else {
        dir = path.substr(0u, slash);
        name = path.substr(slash + 1u);
    }
}

std::string mk_str_to_string(const mk_str_t& s) {
    return (s.ptr && s.len > 0u) ? std::string(s.ptr, s.len) : std::string();
}

bool manifest_from_mk(const mk_manifest_t& m, MongrelKvManifest& out, std::string& err) {
    out = {};
    if (m.has_enable_thinking) {
        if (m.enable_thinking != 0u) {
            err = "mongrelkv: manifest enable_thinking=true is forbidden";
            return false;
        }
        out.enable_thinking = false;
    }
    auto opt_hex64 = [&](const mk_str_t& s, const char* k, std::string& dst) -> bool {
        const std::string v = mk_str_to_string(s);
        if (!v.empty() && !normalize_hex64(v, dst)) {
            err = std::string("mongrelkv: invalid manifest.") + k;
            return false;
        }
        return true;
    };
    if (!opt_hex64(m.content_hash, "content_hash", out.content_hash) ||
        !opt_hex64(m.checksum, "checksum", out.checksum)) {
        return false;
    }
    if (m.has_system_prompt_sha256 &&
        !opt_hex64(m.system_prompt_sha256, "system_prompt_sha256", out.system_prompt_sha256)) {
        return false;
    }
    if (m.has_manifest_hmac_hex &&
        !opt_hex64(m.manifest_hmac_hex, "manifest_hmac_hex", out.manifest_hmac_hex)) {
        return false;
    }
    out.payload_reference = mk_str_to_string(m.payload_reference);
    if (m.has_captured_token_origin) out.captured_token_origin = static_cast<int64_t>(m.captured_token_origin);
    if (m.has_base_fingerprint) {
        if (!m.base_fingerprint.has_vo_basis_sha256 || !m.base_fingerprint.has_is_oscar_rv_folded ||
            !normalize_hex64(mk_str_to_string(m.base_fingerprint.vo_basis_sha256), out.vo_basis_sha256)) {
            err = "mongrelkv: invalid manifest.base_fingerprint provenance";
            return false;
        }
        out.is_oscar_rv_folded = m.base_fingerprint.is_oscar_rv_folded != 0u;
        out.has_base_fingerprint = true;
    }
    return true;
}

void secure_zero_bytes(void* ptr, size_t n) {
    volatile uint8_t* p = static_cast<volatile uint8_t*>(ptr);
    for (size_t i = 0u; i < n; ++i) p[i] = 0u;
}

}  // namespace

void mongrelkv_sha256_init(MongrelKvSha256Ctx& ctx) {
    ctx.state[0] = 0x6a09e667u;
    ctx.state[1] = 0xbb67ae85u;
    ctx.state[2] = 0x3c6ef372u;
    ctx.state[3] = 0xa54ff53au;
    ctx.state[4] = 0x510e527fu;
    ctx.state[5] = 0x9b05688cu;
    ctx.state[6] = 0x1f83d9abu;
    ctx.state[7] = 0x5be0cd19u;
    ctx.total_bits = 0u;
    ctx.buf_len = 0u;
}

void mongrelkv_sha256_update(MongrelKvSha256Ctx& ctx, const uint8_t* data, size_t len) {
    sha256_update_impl(ctx, data, len, select_sha256_transform());
}

void mongrelkv_sha256_final(MongrelKvSha256Ctx& ctx, uint8_t out_digest[MK_SHA256_BYTES]) {
    sha256_final_impl(ctx, out_digest, select_sha256_transform());
}

void mongrelkv_sha256(const uint8_t* data, size_t len, uint8_t out_digest[MK_SHA256_BYTES]) {
    MongrelKvSha256Ctx ctx;
    mongrelkv_sha256_init(ctx);
    const Sha256TransformFn xform = select_sha256_transform();
    sha256_update_impl(ctx, data, len, xform);
    sha256_final_impl(ctx, out_digest, xform);
}

void mongrelkv_sha256_scalar(const uint8_t* data, size_t len, uint8_t out_digest[MK_SHA256_BYTES]) {
    MongrelKvSha256Ctx ctx;
    mongrelkv_sha256_init(ctx);
    sha256_update_impl(ctx, data, len, &sha256_transform_scalar);
    sha256_final_impl(ctx, out_digest, &sha256_transform_scalar);
}

bool mongrelkv_has_hw_sha256() {
    bool is_hw = false;
    (void) select_sha256_transform(&is_hw);
    return is_hw;
}

uint32_t mongrelkv_crc32_update(uint32_t crc, const uint8_t* data, size_t len) {
    if (data == nullptr || len == 0u) return crc;
    const auto& t = crc32_tables().t;
    uint32_t c = crc ^ 0xFFFFFFFFu;
    size_t i = 0u;
    if (is_little_endian_host()) {
        while (i + 8u <= len) {
            uint32_t lo = 0u, hi = 0u;
            std::memcpy(&lo, data + i, 4u);
            std::memcpy(&hi, data + i + 4u, 4u);
            c ^= lo;
            c = t[7][c & 0xFFu] ^ t[6][(c >> 8u) & 0xFFu] ^ t[5][(c >> 16u) & 0xFFu] ^ t[4][c >> 24u] ^
                t[3][hi & 0xFFu] ^ t[2][(hi >> 8u) & 0xFFu] ^ t[1][(hi >> 16u) & 0xFFu] ^ t[0][hi >> 24u];
            i += 8u;
        }
    }
    while (i < len) {
        c = t[0][(c ^ data[i]) & 0xFFu] ^ (c >> 8u);
        ++i;
    }
    return c ^ 0xFFFFFFFFu;
}

uint32_t mongrelkv_crc32(const uint8_t* data, size_t len) {
    return mongrelkv_crc32_update(0u, data, len);
}

bool mongrelkv_read_confined_multi(const std::vector<std::string>& allowed_dirs, const std::string& req_path,
                                   size_t max_bytes, std::vector<uint8_t>& out, std::string& err,
                                   std::string* matched_dir) {
    out.clear();
    if (matched_dir) matched_dir->clear();
    if (allowed_dirs.empty()) {
        err = "mongrelkv: disk loading is disabled (--enable-mongrel-kv-dir not configured)";
        return false;
    }
    if (req_path.empty() || has_nul(req_path)) {
        err = "mongrelkv: invalid or NUL-containing path";
        return false;
    }
    if (max_bytes == 0u || max_bytes > kMongrelKvMaxPageBytes) {
        err = "mongrelkv: invalid confined read byte limit";
        return false;
    }
    mk_status_t last_st = MK_ERR_SECURITY;
    for (const std::string& dir : allowed_dirs) {
        if (dir.empty() || has_nul(dir)) continue;
        mk_status_t st = MK_OK;
        if (read_file_from_dir(dir, req_path, max_bytes, out, st)) {
            if (matched_dir) *matched_dir = dir;
            return true;
        }
        // Size limit or non-regular/symlink escape within a matched root must fail closed immediately.
        if (st == MK_ERR_SIZE_LIMIT) {
            err = "mongrelkv: file exceeds maximum allowed byte ceiling";
            return false;
        }
        last_st = st;
    }
    err = std::string("mongrelkv: confined read refused for '") + req_path + "' (" + mk_status_str(last_st) + ")";
    return false;
}

bool mongrelkv_decode_base64(const std::string& b64, size_t max_out_bytes, std::vector<uint8_t>& out,
                             std::string& err) {
    out.clear();
    if (b64.empty() || (b64.size() % 4u) != 0u) { err = "mongrelkv: invalid base64 payload length"; return false; }
    const size_t groups = b64.size() / 4u;
    const size_t pad = (b64[b64.size() - 1u] == '=' ? 1u : 0u) + (b64[b64.size() - 2u] == '=' ? 1u : 0u);
    if (pad > 2u) { err = "mongrelkv: invalid base64 padding"; return false; }
    if (groups > (std::numeric_limits<size_t>::max() / 3u)) { err = "mongrelkv: base64 length overflow"; return false; }
    const size_t decoded_len = groups * 3u - pad;
    if (decoded_len == 0u || decoded_len > max_out_bytes || decoded_len > kMongrelKvMaxPageBytes) {
        err = "mongrelkv: inline payload exceeds max_inline_bytes";
        return false;
    }
    static constexpr std::array<int8_t, 256> kDec = [] {
        std::array<int8_t, 256> t{};
        t.fill(-1);
        for (int c = 'A'; c <= 'Z'; ++c) t[static_cast<size_t>(c)] = static_cast<int8_t>(c - 'A');
        for (int c = 'a'; c <= 'z'; ++c) t[static_cast<size_t>(c)] = static_cast<int8_t>(c - 'a' + 26);
        for (int c = '0'; c <= '9'; ++c) t[static_cast<size_t>(c)] = static_cast<int8_t>(c - '0' + 52);
        t[static_cast<size_t>('+')] = 62;
        t[static_cast<size_t>('/')] = 63;
        return t;
    }();
    out.resize(decoded_len);
    size_t wpos = 0u;
    for (size_t i = 0u; i < b64.size(); i += 4u) {
        const bool last = (i + 4u == b64.size());
        const int a = kDec[static_cast<unsigned char>(b64[i])];
        const int b = kDec[static_cast<unsigned char>(b64[i + 1u])];
        const bool eq2 = b64[i + 2u] == '=', eq3 = b64[i + 3u] == '=';
        if (a < 0 || b < 0) { err = "mongrelkv: invalid base64 character"; out.clear(); return false; }
        if (((eq2 || eq3) && !last) || (eq2 && !eq3)) { err = "mongrelkv: malformed base64 padding"; out.clear(); return false; }
        const int c = eq2 ? 0 : kDec[static_cast<unsigned char>(b64[i + 2u])];
        const int d = eq3 ? 0 : kDec[static_cast<unsigned char>(b64[i + 3u])];
        if (c < 0 || d < 0) { err = "mongrelkv: invalid base64 character"; out.clear(); return false; }
        const uint32_t triple = (static_cast<uint32_t>(a) << 18u) | (static_cast<uint32_t>(b) << 12u) |
                                (static_cast<uint32_t>(c) << 6u) | static_cast<uint32_t>(d);
        out[wpos++] = static_cast<uint8_t>((triple >> 16u) & 0xFFu);
        if (!eq2) out[wpos++] = static_cast<uint8_t>((triple >> 8u) & 0xFFu);
        if (!eq3) out[wpos++] = static_cast<uint8_t>(triple & 0xFFu);
    }
    return true;
}

bool mongrelkv_parse_base_fingerprint_json(const std::string& json_text, MongrelKvBaseFingerprint& out,
                                           std::string& err) {
    out = {};
    mk_base_fingerprint_t bf{};
    const mk_status_t st = mk_base_fingerprint_parse(
        reinterpret_cast<const uint8_t*>(json_text.data()), json_text.size(), /*require_schema=*/1, &bf);
    if (st != MK_OK) {
        err = std::string("mongrelkv: invalid base_fingerprint JSON (") + mk_status_str(st) + ")";
        return false;
    }
    struct Guard {
        mk_base_fingerprint_t* p;
        ~Guard() { mk_base_fingerprint_free(p); }
    } guard{&bf};
    if (!bf.has_schema || !bf.has_vo_basis_sha256 || !bf.has_is_oscar_rv_folded) {
        err = "mongrelkv: base_fingerprint missing required schema, vo_basis_sha256, or is_oscar_rv_folded";
        return false;
    }
    std::string norm_vo;
    if (!normalize_hex64(mk_str_to_string(bf.vo_basis_sha256), norm_vo)) {
        err = "mongrelkv: invalid vo_basis_sha256 in base_fingerprint";
        return false;
    }
    out.schema = mk_str_to_string(bf.schema);
    out.vo_basis_sha256 = std::move(norm_vo);
    out.is_oscar_rv_folded = bf.is_oscar_rv_folded != 0u;
    return true;
}

bool mongrelkv_parse_manifest_json(const std::string& json_text, MongrelKvManifest& out, std::string& err) {
    out = {};
    mk_manifest_t m{};
    const mk_status_t st = mk_manifest_parse(
        reinterpret_cast<const uint8_t*>(json_text.data()), json_text.size(), &m);
    if (st != MK_OK) {
        err = std::string("mongrelkv: invalid manifest JSON (") + mk_status_str(st) + ")";
        return false;
    }
    struct Guard {
        mk_manifest_t* p;
        ~Guard() { mk_manifest_free(p); }
    } guard{&m};
    return manifest_from_mk(m, out, err);
}

std::string mongrelkv_compute_cache_salt(const std::string& tenant_id, uint32_t pos_offset,
                                         const std::string& system_prompt_sha256,
                                         const std::string& base_fingerprint,
                                         const std::vector<std::string>& page_sha256s) {
    std::vector<const char*> ptrs;
    ptrs.reserve(page_sha256s.size());
    for (const std::string& d : page_sha256s) ptrs.push_back(d.c_str());
    char salt[MK_CACHE_SALT_BUF_LEN] = {};
    const mk_status_t st = mk_derive_cache_salt(
        tenant_id.c_str(), pos_offset, system_prompt_sha256.c_str(), base_fingerprint.c_str(),
        ptrs.empty() ? nullptr : ptrs.data(), ptrs.size(), salt);
    return st == MK_OK ? std::string(salt) : std::string();
}

std::string mongrelkv_escape_standard_cache_salt(const std::string& caller_salt) {
    std::string out(caller_salt.size() + 16u, '\0');
    size_t written = 0u;
    if (mk_escape_standard_cache_salt(caller_salt.c_str(), out.data(), out.size(), &written) != MK_OK) {
        return "standard:" + caller_salt;
    }
    out.resize(written);
    return out;
}

bool mongrelkv_load_and_stage(const MongrelKvConfig& cfg, const MongrelKvRequest& req,
                              StagedMongrelKv& out, std::string& err) {
    out = {};
    if (!req.active()) {
        err = "mongrelkv: request carries neither page_path nor inline_b64";
        return false;
    }
    if (!req.page_path.empty() && !req.inline_b64.empty()) {
        err = "mongrelkv: specify either page_path or inline_b64, not both";
        return false;
    }
    if (req.pos_offset < 0 || req.pos_offset > static_cast<int64_t>(UINT32_MAX)) {
        err = "mongrelkv: pos_offset out of range";
        return false;
    }
    if (has_nul(req.tenant_id) || has_nul(req.expected_system_prompt_sha256) ||
        has_nul(req.expected_base_fingerprint_hex)) {
        err = "mongrelkv: embedded NUL byte forbidden in request metadata";
        return false;
    }

    // Load optional server-level base_fingerprint and HMAC key (fail closed on misconfiguration).
    std::string effective_expected_vo = cfg.expected_vo_basis_sha256;
    std::optional<bool> effective_expected_folded = cfg.expected_is_oscar_rv_folded;
    if (!cfg.base_fingerprint_file.empty()) {
        std::vector<uint8_t> bf_bytes;
        std::string bf_dir, bf_name;
        split_parent_and_name(cfg.base_fingerprint_file, bf_dir, bf_name);
        const std::vector<std::string> bf_roots = bf_dir.empty() ? cfg.allowed_dirs : std::vector<std::string>{bf_dir};
        if (!mongrelkv_read_confined_multi(bf_roots, bf_name, kMongrelKvMaxManifestBytes, bf_bytes, err)) return false;
        MongrelKvBaseFingerprint bf;
        if (!mongrelkv_parse_base_fingerprint_json(std::string(bf_bytes.begin(), bf_bytes.end()), bf, err)) return false;
        effective_expected_vo = bf.vo_basis_sha256;
        effective_expected_folded = bf.is_oscar_rv_folded;
    }

    std::string hmac_key = cfg.hmac_key_raw;
    if (!cfg.hmac_key_file.empty()) {
        std::vector<uint8_t> key_bytes;
        std::string kdir, kname;
        split_parent_and_name(cfg.hmac_key_file, kdir, kname);
        const std::vector<std::string> kroots = kdir.empty() ? cfg.allowed_dirs : std::vector<std::string>{kdir};
        if (!mongrelkv_read_confined_multi(kroots, kname, 65536u, key_bytes, err)) return false;
        hmac_key.assign(key_bytes.begin(), key_bytes.end());
        while (!hmac_key.empty() && (hmac_key.back() == '\n' || hmac_key.back() == '\r')) hmac_key.pop_back();
        if (hmac_key.empty()) {
            err = "mongrelkv: configured HMAC key file is empty";
            return false;
        }
    }

    // Step 1: Load page + sidecar bundle (single-pinned-dirfd POSIX bundle OR opt-in bounded inline payload).
    std::vector<uint8_t> raw, manifest_bytes, sidecar_raw;
    bool has_raw_sidecar = false;
    std::string matched_dir;
    if (!req.page_path.empty()) {
        if (cfg.allowed_dirs.empty()) { err = "mongrelkv: disk loading is disabled (--enable-mongrel-kv-dir not configured)"; return false; }
        if (has_nul(req.page_path)) { err = "mongrelkv: invalid or NUL-containing path"; return false; }
        mk_status_t last_st = MK_ERR_SECURITY;
        bool loaded_bundle = false;
        for (const std::string& dir : cfg.allowed_dirs) {
            if (dir.empty() || has_nul(dir)) continue;
            mk_confined_bundle_t bundle{};
            const mk_status_t bst = mk_read_confined_bundle(dir.c_str(), req.page_path.c_str(), kMongrelKvMaxPageBytes, &bundle);
            if (bst == MK_OK) {
                raw.assign(bundle.page_bytes, bundle.page_bytes + bundle.page_len);
                if (bundle.has_manifest && bundle.manifest_json && bundle.manifest_len > 0u)
                    manifest_bytes.assign(bundle.manifest_json, bundle.manifest_json + bundle.manifest_len);
                if (bundle.has_raw && bundle.raw_bytes) {
                    sidecar_raw.assign(bundle.raw_bytes, bundle.raw_bytes + bundle.raw_len);
                    has_raw_sidecar = true;
                }
                mk_confined_bundle_free(&bundle);
                matched_dir = dir;
                loaded_bundle = true;
                break;
            }
            mk_confined_bundle_free(&bundle);
            if (bst == MK_ERR_SIZE_LIMIT || bst == MK_ERR_SECURITY) {
                err = std::string("mongrelkv: confined bundle read refused (") + mk_status_str(bst) + ")";
                return false;
            }
            last_st = bst;
        }
        if (!loaded_bundle) {
            err = std::string("mongrelkv: confined read refused for '") + req.page_path + "' (" + mk_status_str(last_st) + ")";
            return false;
        }
    } else {
        if (!cfg.allow_inline) { err = "mongrelkv: inline page payloads are disabled (--mongrel-kv-allow-inline required)"; return false; }
        if (!mongrelkv_decode_base64(req.inline_b64, cfg.max_inline_bytes, raw, err)) return false;
    }

    if (!req.manifest_path.empty()) {
        manifest_bytes.clear();
        const std::vector<std::string> mroots = matched_dir.empty() ? cfg.allowed_dirs : std::vector<std::string>{matched_dir};
        if (!mongrelkv_read_confined_multi(mroots, req.manifest_path, kMongrelKvMaxManifestBytes, manifest_bytes, err)) return false;
    }

    // Step 2: Single-pass slicing-by-8 CRC32 + hardware SHA-256 and TOCTOU verification (once per blob).
    // Overlap CRC32 and SHA-256 on 2 threads for >= 1 MiB blobs so CRC32 hides behind SHA-256.
    uint8_t sha_dig[MK_SHA256_BYTES] = {};
    if (raw.size() >= 1024u * 1024u) {
        std::string hash_err;
        (void) mongrelkv_parallel_for(
            2u, 2u,
            [&](size_t task, std::string&) -> bool {
                if (task == 0u) {
                    out.crc32 = mongrelkv_crc32(raw.data(), raw.size());
                } else {
                    mongrelkv_sha256(raw.data(), raw.size(), sha_dig);
                }
                return true;
            },
            hash_err);
    } else {
        out.crc32 = mongrelkv_crc32(raw.data(), raw.size());
        mongrelkv_sha256(raw.data(), raw.size(), sha_dig);
    }
    if (req.expected_crc32.has_value() && out.crc32 != *req.expected_crc32) {
        err = "mongrelkv: bundle verification failed (CRC32 mismatch)";
        return false;
    }
    char sha_hex[MK_SHA256_HEX_LEN + 1];
    mk_hex_encode(sha_dig, MK_SHA256_BYTES, sha_hex);
    out.page_sha256_hex = sha_hex;
    out.pos_offset = req.pos_offset;
    if (!req.expected_sha256_hex.empty()) {
        std::string norm_req_sha;
        uint8_t exp_sha_dig[MK_SHA256_BYTES];
        if (!normalize_hex64(req.expected_sha256_hex, norm_req_sha) ||
            mk_hex_decode_32(norm_req_sha.c_str(), exp_sha_dig) != MK_OK) {
            err = "mongrelkv: invalid expected page SHA-256";
            return false;
        }
        if (!mk_ct_eq(sha_dig, exp_sha_dig, MK_SHA256_BYTES)) {
            err = "mongrelkv: bundle verification failed (SHA-256 mismatch)";
            return false;
        }
    }

    // Step 3: Single-parse authenticated bundle verification (using HW SHA-256 for .raw & combined checksum,
    // zero duplicate manifest JSON parsing, and full hybrid envelope <-> manifest cross-checks).
    const mk_format_t detected_fmt = mk_detect_format(raw.data(), raw.size());
    const bool is_hybrid_page = (detected_fmt == MK_FORMAT_MHSP || detected_fmt == MK_FORMAT_CHSP);
    mk_hybrid_envelope_t hyb_env{};
    if (is_hybrid_page) {
        const mk_status_t est = mk_hybrid_envelope_decode(raw.data(), raw.size(), &hyb_env);
        if (est != MK_OK) {
            err = std::string("mongrelkv: bundle verification failed (") + mk_status_str(est) + ")";
            return false;
        }
    }

    const bool need_sys = cfg.require_system_prompt_sha256 || !cfg.expected_system_prompt_sha256.empty() ||
                          !req.expected_system_prompt_sha256.empty();
    const bool need_bf = cfg.require_base_fingerprint || !effective_expected_vo.empty() ||
                         !req.expected_base_fingerprint_hex.empty() || effective_expected_folded.has_value() ||
                         req.expected_is_oscar_rv_folded.has_value();
    const bool need_manifest = !hmac_key.empty() || need_sys || need_bf;

    if (manifest_bytes.empty()) {
        if (need_manifest) {
            err = "mongrelkv: bundle verification failed (required sidecar manifest missing)";
            return false;
        }
    } else {
        mk_manifest_t parsed_mf{};
        const mk_status_t mst = mk_manifest_parse(manifest_bytes.data(), manifest_bytes.size(), &parsed_mf);
        if (mst != MK_OK) {
            err = std::string("mongrelkv: invalid manifest JSON (") + mk_status_str(mst) + ")";
            return false;
        }
        struct ManifestGuard {
            mk_manifest_t* p;
            ~ManifestGuard() { mk_manifest_free(p); }
        } mf_guard{&parsed_mf};

        if (parsed_mf.has_enable_thinking && parsed_mf.enable_thinking != 0u) {
            err = "mongrelkv: manifest enable_thinking=true is forbidden";
            return false;
        }
        if (is_hybrid_page && parsed_mf.has_captured_token_origin && parsed_mf.captured_token_origin != 0u) {
            err = "mongrelkv: hybrid manifest requires captured_token_origin == 0";
            return false;
        }
        if (!hmac_key.empty()) {
            uint8_t tag_d[MK_SHA256_BYTES] = {};
            uint8_t act_mac[MK_SHA256_BYTES] = {};
            if (!parsed_mf.has_manifest_hmac_hex || !decode_mk_str_hex32(parsed_mf.manifest_hmac_hex, tag_d)) {
                err = "mongrelkv: bundle verification failed (manifest HMAC missing or malformed)";
                return false;
            }
            uint8_t* canon = nullptr;
            size_t canon_len = 0u;
            const mk_status_t cst = mk_manifest_canonical_signing_json(&parsed_mf, &canon, &canon_len);
            if (cst != MK_OK) {
                secure_zero_bytes(tag_d, sizeof(tag_d));
                err = std::string("mongrelkv: manifest canonicalization failed (") + mk_status_str(cst) + ")";
                return false;
            }
            const mk_status_t hst = mk_hmac_sha256(reinterpret_cast<const uint8_t*>(hmac_key.data()),
                                                   hmac_key.size(), canon, canon_len, act_mac);
            mk_free(canon);
            const bool mac_ok = (hst == MK_OK) && (mk_ct_eq(act_mac, tag_d, MK_SHA256_BYTES) != 0);
            secure_zero_bytes(tag_d, sizeof(tag_d));
            secure_zero_bytes(act_mac, sizeof(act_mac));
            if (!mac_ok) {
                err = "mongrelkv: bundle verification failed (HMAC mismatch)";
                return false;
            }
        }

        const bool require_binding = !hmac_key.empty();
        const bool has_ch = parsed_mf.content_hash.len > 0u;
        const bool has_cs = parsed_mf.checksum.len > 0u;
        if (require_binding || has_ch || has_cs) {
            if (!has_raw_sidecar) {
                err = "mongrelkv: bundle verification failed (missing .raw sidecar for bound manifest)";
                return false;
            }
            if (require_binding || has_ch) {
                uint8_t exp_ch[MK_SHA256_BYTES] = {};
                uint8_t act_raw[MK_SHA256_BYTES] = {};
                if (!decode_mk_str_hex32(parsed_mf.content_hash, exp_ch)) {
                    err = "mongrelkv: bundle verification failed (invalid manifest.content_hash)";
                    return false;
                }
                mongrelkv_sha256(sidecar_raw.data(), sidecar_raw.size(), act_raw);
                if (!mk_ct_eq(act_raw, exp_ch, MK_SHA256_BYTES)) {
                    err = "mongrelkv: bundle verification failed (.raw content_hash mismatch)";
                    return false;
                }
            }
            if (require_binding || has_cs) {
                uint8_t exp_cs[MK_SHA256_BYTES] = {};
                uint8_t act_comb[MK_SHA256_BYTES] = {};
                if (!decode_mk_str_hex32(parsed_mf.checksum, exp_cs)) {
                    err = "mongrelkv: bundle verification failed (invalid manifest.checksum)";
                    return false;
                }
                // Normative mk_combined_page_checksum: SHA256(raw || 0x01 || page)
                const uint8_t sep = 0x01u;
                MongrelKvSha256Ctx cctx;
                mongrelkv_sha256_init(cctx);
                if (!sidecar_raw.empty()) mongrelkv_sha256_update(cctx, sidecar_raw.data(), sidecar_raw.size());
                mongrelkv_sha256_update(cctx, &sep, 1u);
                if (!raw.empty()) mongrelkv_sha256_update(cctx, raw.data(), raw.size());
                mongrelkv_sha256_final(cctx, act_comb);
                if (!mk_ct_eq(act_comb, exp_cs, MK_SHA256_BYTES)) {
                    err = "mongrelkv: bundle verification failed (combined checksum mismatch)";
                    return false;
                }
            }
        }

        // Cross-check manifest fields against binary hybrid envelope (spec/SECURITY.md §2).
        if (is_hybrid_page) {
            uint8_t m_d[MK_FINGERPRINT_BYTES] = {};
            if (parsed_mf.has_n_pos && parsed_mf.n_pos != hyb_env.n_pos) {
                err = "mongrelkv: hybrid manifest n_pos mismatch with envelope";
                return false;
            }
            if (parsed_mf.has_tmax && parsed_mf.tmax != hyb_env.tmax) {
                err = "mongrelkv: hybrid manifest tmax mismatch with envelope";
                return false;
            }
            if (parsed_mf.has_family) {
                const char* exp_fam = (std::memcmp(hyb_env.magic, "MHSP", 4u) == 0) ? "qwen4" : "cascade";
                const size_t exp_len = std::strlen(exp_fam);
                if (!parsed_mf.family.ptr || parsed_mf.family.len != exp_len ||
                    !mk_ct_eq(parsed_mf.family.ptr, exp_fam, exp_len)) {
                    err = "mongrelkv: hybrid manifest family mismatch with envelope";
                    return false;
                }
            }
            if (parsed_mf.model_fingerprint.len > 0u &&
                (!decode_mk_str_hex32(parsed_mf.model_fingerprint, m_d) ||
                 !mk_ct_eq(hyb_env.model_fingerprint, m_d, MK_FINGERPRINT_BYTES))) {
                err = "mongrelkv: hybrid manifest model_fingerprint mismatch with envelope";
                return false;
            }
            if (parsed_mf.tokenizer_fingerprint.len > 0u &&
                (!decode_mk_str_hex32(parsed_mf.tokenizer_fingerprint, m_d) ||
                 !mk_ct_eq(hyb_env.tokenizer_fingerprint, m_d, MK_FINGERPRINT_BYTES))) {
                err = "mongrelkv: hybrid manifest tokenizer_fingerprint mismatch with envelope";
                return false;
            }
            if (parsed_mf.has_adapter_fingerprint && parsed_mf.adapter_fingerprint.len > 0u &&
                (!decode_mk_str_hex32(parsed_mf.adapter_fingerprint, m_d) ||
                 !mk_ct_eq(hyb_env.adapter_fingerprint, m_d, MK_FINGERPRINT_BYTES))) {
                err = "mongrelkv: hybrid manifest adapter_fingerprint mismatch with envelope";
                return false;
            }
            if (parsed_mf.has_prefix_token_sha256 &&
                (!decode_mk_str_hex32(parsed_mf.prefix_token_sha256, m_d) ||
                 !mk_ct_eq(hyb_env.prefix_token_sha256, m_d, MK_FINGERPRINT_BYTES))) {
                err = "mongrelkv: hybrid manifest prefix_token_sha256 mismatch with envelope";
                return false;
            }
        }

        // Convert the already-parsed mk_manifest_t directly (zero duplicate JSON parse).
        MongrelKvManifest mf;
        if (!manifest_from_mk(parsed_mf, mf, err)) return false;
        out.manifest = std::move(mf);
    }

    // Step 4: Mandatory provenance checks (manifest-less bypass attempts MUST fail closed, spec/SECURITY.md §2).
    // When both server policy and request supply an expectation, BOTH are enforced so neither can shadow a mismatch.
    if (need_sys) {
        if (!out.manifest.has_value() || out.manifest->system_prompt_sha256.empty()) {
            err = "mongrelkv: missing verified manifest system_prompt_sha256 provenance";
            return false;
        }
        auto check_sys = [&](const std::string& exp_s) -> bool {
            if (exp_s.empty()) return true;
            std::string norm;
            if (!normalize_hex64(exp_s, norm) ||
                !mk_ct_eq_hex32(out.manifest->system_prompt_sha256.c_str(), norm.c_str())) {
                err = "mongrelkv: system_prompt_sha256 mismatch";
                return false;
            }
            return true;
        };
        if (!check_sys(cfg.expected_system_prompt_sha256) || !check_sys(req.expected_system_prompt_sha256)) {
            return false;
        }
    }

    if (need_bf) {
        if (!out.manifest.has_value() || !out.manifest->has_base_fingerprint) {
            err = "mongrelkv: missing verified manifest base_fingerprint provenance";
            return false;
        }
        auto check_vo = [&](const std::string& exp_v) -> bool {
            if (exp_v.empty()) return true;
            std::string norm;
            if (!normalize_hex64(exp_v, norm) ||
                !mk_ct_eq_hex32(out.manifest->vo_basis_sha256.c_str(), norm.c_str())) {
                err = "mongrelkv: base_fingerprint vo_basis_sha256 mismatch";
                return false;
            }
            return true;
        };
        if (!check_vo(effective_expected_vo) || !check_vo(req.expected_base_fingerprint_hex)) {
            return false;
        }
        if ((effective_expected_folded.has_value() &&
             out.manifest->is_oscar_rv_folded != effective_expected_folded) ||
            (req.expected_is_oscar_rv_folded.has_value() &&
             out.manifest->is_oscar_rv_folded != req.expected_is_oscar_rv_folded)) {
            err = "mongrelkv: base_fingerprint is_oscar_rv_folded mismatch";
            return false;
        }
    }

    // Step 5: Resolve canonical salt inputs (salt finalized once format is decoded below).
    const std::string salt_sys = !req.expected_system_prompt_sha256.empty()
                                     ? req.expected_system_prompt_sha256
                                     : (out.manifest ? out.manifest->system_prompt_sha256 : std::string());
    std::string salt_bf = !effective_expected_vo.empty()
                              ? effective_expected_vo
                              : (!req.expected_base_fingerprint_hex.empty()
                                     ? req.expected_base_fingerprint_hex
                                     : (out.manifest ? out.manifest->vo_basis_sha256 : std::string()));

    // Step 6: Detect wire magic and validate/stage strictly via canonical <mongrelkv.h>.
    out.format = detected_fmt;
    if (out.format == MK_FORMAT_MKKV) {
        mk_mkkv_page_t page{};
        // Validate headers, descriptors, 256 MiB ceiling, trailing bytes, and tensor finiteness/canonicality.
        // Supports canonical scope_id = 8 ("generic_global") in addition to legacy scopes 0..=7.
        const mk_status_t pst = mk_mkkv_parse_compat(raw.data(), raw.size(), /*strict_bolt_geometry=*/0, &page);
        if (pst != MK_OK) {
            err = std::string("mongrelkv: invalid MKKV page (") + mk_status_str(pst) + ")";
            return false;
        }
        struct PageGuard {
            mk_mkkv_page_t* p;
            ~PageGuard() { mk_mkkv_page_free(p); }
        } guard{&page};

        out.mkkv.version = page.version;
        out.mkkv.scope = page.scope;
        out.mkkv.n_kv_heads = page.n_kv_heads;
        out.mkkv.n_tokens = page.n_tokens;
        out.mkkv.captured_token_origin = out.manifest ? out.manifest->captured_token_origin : 0;
        out.mkkv.layers.reserve(page.n_layers);

        const uint8_t* base_ptr = raw.data();
        bool any_local = false;
        size_t total_f32_bytes = 0u;
        for (size_t i = 0u; i < page.n_layers; ++i) {
            const mk_mkkv_layer_view_t& lv = page.layers[i];
            if (!lv.is_global) any_local = true;
            const uint64_t elems64 =
                static_cast<uint64_t>(page.n_tokens) * page.n_kv_heads * lv.head_dim;
            if (elems64 == 0u || elems64 > kMongrelKvMaxPageBytes / (2u * sizeof(float))) {
                err = "mongrelkv: MKKV layer expanded FP32 size exceeds 256 MiB ceiling";
                return false;
            }
            const size_t elems = static_cast<size_t>(elems64);
            const size_t layer_f32_bytes = elems * 2u * sizeof(float);
            if (layer_f32_bytes > kMongrelKvMaxPageBytes - total_f32_bytes) {
                err = "mongrelkv: MKKV total expanded FP32 size exceeds 256 MiB ceiling";
                return false;
            }
            total_f32_bytes += layer_f32_bytes;

            StagedMkkvLayer sl;
            sl.layer_id = lv.layer_id;
            sl.head_dim = lv.head_dim;
            sl.is_global = lv.is_global != 0u;
            sl.quant = lv.quant;
            sl.k_data_off = static_cast<size_t>(lv.k_data - base_ptr);
            sl.k_data_len = lv.k_data_len;
            sl.v_data_off = static_cast<size_t>(lv.v_data - base_ptr);
            sl.v_data_len = lv.v_data_len;
            sl.k_scales_off = lv.k_scales_f16 ? static_cast<size_t>(lv.k_scales_f16 - base_ptr) : 0u;
            sl.k_scales_len = lv.k_scales_len;
            sl.v_scales_off = lv.v_scales_f16 ? static_cast<size_t>(lv.v_scales_f16 - base_ptr) : 0u;
            sl.v_scales_len = lv.v_scales_len;
            out.mkkv.layers.push_back(std::move(sl));
        }
        out.mkkv.has_local_swa_layers = any_local;
        out.mkkv.is_sparse_global_only = !any_local && page.n_layers > 0u;
        if (any_local && (req.pos_offset > 0 || out.mkkv.captured_token_origin != 0)) {
            err = "mongrelkv: MKKV pages containing local SWA layers require pos_offset == 0 and captured_token_origin == 0";
            return false;
        }
        out.mkkv.raw_wire = std::move(raw);
        out.cache_salt = mongrelkv_compute_cache_salt(
            req.tenant_id, static_cast<uint32_t>(req.pos_offset), salt_sys, salt_bf, {out.page_sha256_hex});
        return true;
    }

    if (out.format == MK_FORMAT_MHSP) {
        if (req.pos_offset != 0 || (out.manifest && out.manifest->captured_token_origin != 0)) {
            err = "mongrelkv: MHSP pages require pos_offset == 0 and captured_token_origin == 0";
            return false;
        }
        mk_mhsp_page_t page{};
        const mk_status_t mst = mk_mhsp_decode(raw.data(), raw.size(), &page);
        if (mst != MK_OK) {
            err = std::string("mongrelkv: invalid MHSP page (") + mk_status_str(mst) + ")";
            return false;
        }
        struct PageGuard {
            mk_mhsp_page_t* p;
            ~PageGuard() { mk_mhsp_page_free(p); }
        } guard{&page};

        if (req.expected_model_fp.has_value() && req.expected_tokenizer_fp.has_value()) {
            const uint8_t* exp_a = req.expected_adapter_fp ? req.expected_adapter_fp->data() : nullptr;
            const mk_status_t fst = mk_hybrid_envelope_verify_fingerprints(
                &page.envelope, req.expected_model_fp->data(), req.expected_tokenizer_fp->data(), exp_a);
            if (fst != MK_OK) {
                err = std::string("mongrelkv: MHSP envelope fingerprint mismatch (") + mk_status_str(fst) + ")";
                return false;
            }
        } else {
            if (req.expected_model_fp.has_value() &&
                !mk_ct_eq(page.envelope.model_fingerprint, req.expected_model_fp->data(), MK_FINGERPRINT_BYTES)) {
                err = "mongrelkv: MHSP envelope model_fingerprint mismatch";
                return false;
            }
            if (req.expected_tokenizer_fp.has_value() &&
                !mk_ct_eq(page.envelope.tokenizer_fingerprint, req.expected_tokenizer_fp->data(),
                          MK_FINGERPRINT_BYTES)) {
                err = "mongrelkv: MHSP envelope tokenizer_fingerprint mismatch";
                return false;
            }
            if (req.expected_adapter_fp.has_value() &&
                !mk_ct_eq(page.envelope.adapter_fingerprint, req.expected_adapter_fp->data(), MK_FINGERPRINT_BYTES)) {
                err = "mongrelkv: MHSP envelope adapter_fingerprint mismatch";
                return false;
            }
        }
        if (out.manifest && out.manifest->captured_token_origin != 0) {
            err = "mongrelkv: MHSP hybrid manifest requires captured_token_origin == 0";
            return false;
        }
        // mk_mhsp_decode already verified SHA256(le32(page.tok_hist)) == page.envelope.prefix_token_sha256.
        // Avoid redundant tok_hist re-hashing; verify request prefix_tokens directly against validated tok_hist.
        if (page.tok_hist_len != page.envelope.n_pos || (page.envelope.n_pos > 0u && page.tok_hist == nullptr)) {
            err = "mongrelkv: MHSP tok_hist length mismatch with envelope.n_pos";
            return false;
        }
        if (!req.prefix_tokens.empty()) {
            if (req.prefix_tokens.size() < page.envelope.n_pos ||
                (page.envelope.n_pos > 0u &&
                 std::memcmp(req.prefix_tokens.data(), page.tok_hist,
                             static_cast<size_t>(page.envelope.n_pos) * sizeof(int32_t)) != 0)) {
                err = "mongrelkv: MHSP prefix_token_sha256 mismatch";
                return false;
            }
        }

        out.mhsp.envelope = page.envelope;
        out.mhsp.header = page.header;
        out.mhsp.layers.reserve(page.n_layer_rows);
        for (size_t i = 0u; i < page.n_layer_rows; ++i) {
            const mk_mhsp_layer_t& src = page.layers[i];
            StagedMhspLayer dst;
            dst.row = src.row;
            if (src.k_bytes && src.kv_bytes_len) dst.k_bytes.assign(src.k_bytes, src.k_bytes + src.kv_bytes_len);
            if (src.v_bytes && src.kv_bytes_len) dst.v_bytes.assign(src.v_bytes, src.v_bytes + src.kv_bytes_len);
            if (src.indexer_ring && src.indexer_ring_len)
                dst.indexer_ring.assign(src.indexer_ring, src.indexer_ring + src.indexer_ring_len);
            if (src.indexer_pooled_keys && src.indexer_pooled_len)
                dst.indexer_pooled_keys.assign(src.indexer_pooled_keys,
                                               src.indexer_pooled_keys + src.indexer_pooled_len);
            if (src.gdn_conv_state && src.gdn_conv_len)
                dst.gdn_conv_state.assign(src.gdn_conv_state, src.gdn_conv_state + src.gdn_conv_len);
            if (src.gdn_state && src.gdn_state_len)
                dst.gdn_state.assign(src.gdn_state, src.gdn_state + src.gdn_state_len);
            out.mhsp.layers.push_back(std::move(dst));
        }
        if (page.ple_conv && page.ple_conv_len)
            out.mhsp.ple_conv.assign(page.ple_conv, page.ple_conv + page.ple_conv_len);
        if (page.tok_hist && page.tok_hist_len)
            out.mhsp.tok_hist.assign(page.tok_hist, page.tok_hist + page.tok_hist_len);
        if (page.last_h_nextn && page.last_h_nextn_len)
            out.mhsp.last_h_nextn.assign(page.last_h_nextn, page.last_h_nextn + page.last_h_nextn_len);
        if (salt_bf.empty()) {
            char mfp_hex[MK_SHA256_HEX_LEN + 1];
            mk_hex_encode(page.envelope.model_fingerprint, MK_FINGERPRINT_BYTES, mfp_hex);
            salt_bf = mfp_hex;
        }
        out.cache_salt = mongrelkv_compute_cache_salt(
            req.tenant_id, static_cast<uint32_t>(req.pos_offset), salt_sys, salt_bf, {out.page_sha256_hex});
        return true;
    }

    if (out.format == MK_FORMAT_CHSP) {
        // Validate wire framing/finiteness first, then fail closed as UnsupportedArchitecture on Basalt.
        mk_chsp_page_t page{};
        const mk_status_t cst = mk_chsp_decode(raw.data(), raw.size(), &page);
        if (cst != MK_OK) {
            err = std::string("mongrelkv: invalid CHSP page (") + mk_status_str(cst) + ")";
            return false;
        }
        mk_chsp_page_free(&page);
        err = "mongrelkv: unsupported architecture: CHSP (Cascade 3 Mamba-2) is not supported by Basalt";
        return false;
    }

    err = "mongrelkv: unknown or unsupported binary page magic";
    return false;
}

bool mongrelkv_materialize_mkkv_f32(StagedMkkvPage& page, std::string& err) {
    bool any_needed = false;
    for (const StagedMkkvLayer& lv : page.layers) {
        const size_t need = static_cast<size_t>(page.n_tokens) * page.n_kv_heads * lv.head_dim;
        if (lv.k_f32.size() != need || lv.v_f32.size() != need) {
            any_needed = true;
            break;
        }
    }
    if (!any_needed) return true;
    if (page.raw_wire.empty()) {
        err = "mongrelkv: MKKV layer missing both FP32 tensors and backing wire bytes";
        return false;
    }
    const size_t wire_sz = page.raw_wire.size();
    for (StagedMkkvLayer& lv : page.layers) {
        const size_t need = static_cast<size_t>(page.n_tokens) * page.n_kv_heads * lv.head_dim;
        if (lv.k_f32.size() == need && lv.v_f32.size() == need) continue;
        if (!lv.has_wire() || lv.k_data_off > wire_sz || lv.k_data_len > wire_sz - lv.k_data_off ||
            lv.v_data_off > wire_sz || lv.v_data_len > wire_sz - lv.v_data_off ||
            lv.k_scales_off > wire_sz || lv.k_scales_len > wire_sz - lv.k_scales_off ||
            lv.v_scales_off > wire_sz || lv.v_scales_len > wire_sz - lv.v_scales_off) {
            err = "mongrelkv: MKKV layer wire span out of bounds";
            return false;
        }
        lv.k_f32.resize(need);
        lv.v_f32.resize(need);
    }
    return mongrelkv_parallel_for(
        page.layers.size(), 0u,
        [&](size_t idx, std::string& lerr) -> bool {
            StagedMkkvLayer& lv = page.layers[idx];
            if (!lv.has_wire()) return true;
            const size_t need = static_cast<size_t>(page.n_tokens) * page.n_kv_heads * lv.head_dim;
            const uint8_t* w = page.raw_wire.data();
            const mk_status_t kst = mk_mkkv_dequantize_tensor(
                w + lv.k_data_off, lv.k_data_len,
                lv.k_scales_len ? (w + lv.k_scales_off) : nullptr, lv.k_scales_len,
                lv.quant, need, lv.k_f32.data());
            if (kst != MK_OK) {
                lerr = std::string("mongrelkv: MKKV K dequantize failed (") + mk_status_str(kst) + ")";
                return false;
            }
            const mk_status_t vst = mk_mkkv_dequantize_tensor(
                w + lv.v_data_off, lv.v_data_len,
                lv.v_scales_len ? (w + lv.v_scales_off) : nullptr, lv.v_scales_len,
                lv.quant, need, lv.v_f32.data());
            if (vst != MK_OK) {
                lerr = std::string("mongrelkv: MKKV V dequantize failed (") + mk_status_str(vst) + ")";
                return false;
            }
            return true;
        },
        err);
}

bool mongrelkv_validate_mkkv_rope_contract(const StagedMkkvPage& page, int64_t pos_offset,
                                           bool has_k_norm_after_rope, double yarn_ext_factor,
                                           std::string& err) {
    const int64_t delta_pos = pos_offset - page.captured_token_origin;
    if (delta_pos == 0) return true;
    if (page.has_local_swa_layers) {
        err = "mongrelkv: non-zero RoPE delta_pos is forbidden for pages containing local SWA layers";
        return false;
    }
    if (has_k_norm_after_rope) {
        err = "mongrelkv: non-zero RoPE delta_pos is forbidden when K-norm is applied after RoPE";
        return false;
    }
    if (yarn_ext_factor != 0.0) {
        err = "mongrelkv: non-zero RoPE delta_pos is forbidden under YaRN (ext_factor != 0)";
        return false;
    }
    return true;
}

bool mongrelkv_rebase_mkkv_rope(StagedMkkvPage& page, int64_t pos_offset, mk_rope_style_t style,
                                size_t rope_dim, double rope_base, double freq_scale,
                                bool has_k_norm_after_rope, double yarn_ext_factor, std::string& err) {
    const int64_t delta_pos = pos_offset - page.captured_token_origin;
    if (delta_pos == 0) return true;
    if (!mongrelkv_validate_mkkv_rope_contract(page, pos_offset, has_k_norm_after_rope, yarn_ext_factor, err)) {
        return false;
    }
    if (!mongrelkv_materialize_mkkv_f32(page, err)) return false;
    const size_t n_vecs = static_cast<size_t>(page.n_tokens) * page.n_kv_heads;
    return mongrelkv_parallel_for(
        page.layers.size(), 0u,
        [&](size_t idx, std::string& lerr) -> bool {
            StagedMkkvLayer& layer = page.layers[idx];
            mk_rope_params_t params{};
            params.style = style;
            params.head_dim = layer.head_dim;
            params.rope_dim = rope_dim;
            params.rope_base = rope_base;
            params.freq_scale = freq_scale;
            params.has_k_norm_after_rope = has_k_norm_after_rope ? 1 : 0;
            const mk_status_t st = mk_rope_rebase_keys_f32(layer.k_f32.data(), n_vecs, delta_pos, &params);
            if (st != MK_OK) {
                lerr = std::string("mongrelkv: RoPE rebase failed (") + mk_status_str(st) + ")";
                return false;
            }
            return true;
        },
        err);
}

bool mongrelkv_encode_mkkv_page(const StagedMkkvPage& page, bool version2_mixed, mk_mkkv_quant_t v1_quant,
                                bool strict_bolt_geometry, std::vector<uint8_t>& out_bytes, std::string& err) {
    out_bytes.clear();
    StagedMkkvPage materialized;
    const StagedMkkvPage* src_page = &page;
    bool need_mat = false;
    for (const StagedMkkvLayer& l : page.layers) {
        const size_t need = static_cast<size_t>(page.n_tokens) * page.n_kv_heads * l.head_dim;
        if ((l.k_f32.size() != need || l.v_f32.size() != need) && l.has_wire()) {
            need_mat = true;
            break;
        }
    }
    if (need_mat) {
        materialized = page;
        if (!mongrelkv_materialize_mkkv_f32(materialized, err)) return false;
        src_page = &materialized;
    }

    std::vector<mk_mkkv_layer_input_t> in;
    in.reserve(src_page->layers.size());
    for (const StagedMkkvLayer& l : src_page->layers) {
        const size_t need = static_cast<size_t>(src_page->n_tokens) * src_page->n_kv_heads * l.head_dim;
        if (l.k_f32.size() != need || l.v_f32.size() != need) { err = "mongrelkv: MKKV encode K/V size mismatch"; return false; }
        in.push_back({l.layer_id, l.head_dim, static_cast<uint8_t>(l.is_global ? 1 : 0),
                      version2_mixed ? l.quant : v1_quant, l.k_f32.data(), l.v_f32.data()});
    }
    uint8_t* raw = nullptr;
    size_t raw_len = 0u;
    const mk_status_t st =
        (static_cast<uint8_t>(src_page->scope) == kMkScopeGenericGlobal)
            ? mk_mkkv_encode_generic_global_compat(
                  version2_mixed, v1_quant, src_page->n_tokens, src_page->n_kv_heads,
                  in.data(), in.size(), strict_bolt_geometry ? 1 : 0, &raw, &raw_len)
            : (version2_mixed
                   ? mk_mkkv_encode_v2(src_page->scope, src_page->n_tokens, src_page->n_kv_heads,
                                       in.data(), in.size(), strict_bolt_geometry ? 1 : 0, &raw, &raw_len)
                   : mk_mkkv_encode_v1(src_page->scope, v1_quant, src_page->n_tokens, src_page->n_kv_heads,
                                       in.data(), in.size(), strict_bolt_geometry ? 1 : 0, &raw, &raw_len));
    if (st != MK_OK) { mk_free(raw); err = std::string("mongrelkv: MKKV encode failed (") + mk_status_str(st) + ")"; return false; }
    out_bytes.assign(raw, raw + raw_len);
    mk_free(raw);
    return true;
}

bool mongrelkv_encode_mhsp_page(const StagedMhspPage& page, mk_hybrid_recurrent_quant_t rec_quant,
                                std::vector<uint8_t>& out_bytes, std::string& err) {
    out_bytes.clear();
    mk_mhsp_page_t cpage{};
    cpage.envelope = page.envelope;
    cpage.header = page.header;
    std::vector<mk_mhsp_layer_t> clayers(page.layers.size());
    for (size_t i = 0u; i < page.layers.size(); ++i) {
        const StagedMhspLayer& s = page.layers[i];
        mk_mhsp_layer_t& d = clayers[i];
        d.row = s.row;
        if (!s.k_bytes.empty()) {
            if (s.k_bytes.size() != s.v_bytes.size()) { err = "mongrelkv: MHSP K/V size mismatch"; return false; }
            d.k_bytes = const_cast<uint8_t*>(s.k_bytes.data());
            d.v_bytes = const_cast<uint8_t*>(s.v_bytes.data());
            d.kv_bytes_len = s.k_bytes.size();
        }
        if (!s.indexer_ring.empty()) { d.indexer_ring = const_cast<float*>(s.indexer_ring.data()); d.indexer_ring_len = s.indexer_ring.size(); }
        if (!s.indexer_pooled_keys.empty()) { d.indexer_pooled_keys = const_cast<float*>(s.indexer_pooled_keys.data()); d.indexer_pooled_len = s.indexer_pooled_keys.size(); }
        if (!s.gdn_conv_state.empty()) { d.gdn_conv_state = const_cast<float*>(s.gdn_conv_state.data()); d.gdn_conv_len = s.gdn_conv_state.size(); }
        if (!s.gdn_state.empty()) { d.gdn_state = const_cast<float*>(s.gdn_state.data()); d.gdn_state_len = s.gdn_state.size(); }
    }
    cpage.layers = clayers.empty() ? nullptr : clayers.data();
    cpage.n_layer_rows = clayers.size();
    cpage.ple_conv = page.ple_conv.empty() ? nullptr : const_cast<float*>(page.ple_conv.data());
    cpage.ple_conv_len = page.ple_conv.size();
    cpage.tok_hist = page.tok_hist.empty() ? nullptr : const_cast<int32_t*>(page.tok_hist.data());
    cpage.tok_hist_len = page.tok_hist.size();
    cpage.last_h_nextn = page.last_h_nextn.empty() ? nullptr : const_cast<float*>(page.last_h_nextn.data());
    cpage.last_h_nextn_len = page.last_h_nextn.size();
    uint8_t* raw = nullptr;
    size_t raw_len = 0u;
    const mk_status_t st = mk_mhsp_encode(&cpage, rec_quant, &raw, &raw_len);
    if (st != MK_OK) { mk_free(raw); err = std::string("mongrelkv: MHSP encode failed (") + mk_status_str(st) + ")"; return false; }
    out_bytes.assign(raw, raw + raw_len);
    mk_free(raw);
    return true;
}

}  // namespace basalt::core
