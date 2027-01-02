// src/core/mongrelkv_ops.cpp - MongrelKV SHA-256/CRC32 wrappers, base64 decode, cache salting,
// lazy MKKV FP32 materialization, RoPE rebasing, and MKKV/MHSP encoding via <mongrelkv.h> (v1.2.1).
#include "basalt/core/mongrelkv.hpp"
#include "basalt/core/mongrelkv_parallel.hpp"
#include "basalt/platform/compiler.hpp"
#include "basalt/platform/cpu.hpp"

#include <array>
#include <cstring>
#include <limits>
#include <string>
#include <vector>

namespace basalt::core {
namespace {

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

bool detect_hw_sha256() {
    if constexpr (basalt::platform::kX86) {
        unsigned r[4] = {};
        basalt::platform::cpuid(0u, 0u, r);
        if (r[0] < 7u) return false;
        basalt::platform::cpuid(1u, 0u, r);
        const bool has_ssse3 = (r[2] & (1u << 9u)) != 0u;
        const bool has_sse41 = (r[2] & (1u << 19u)) != 0u;
        if (!has_ssse3 || !has_sse41) return false;
        basalt::platform::cpuid(7u, 0u, r);
        return (r[1] & (1u << 29u)) != 0u;
    } else if constexpr (basalt::platform::kArm64) {
        return basalt::platform::cpu_has_arm_sha2();
    } else {
        return false;
    }
}

void secure_zero_bytes(void* ptr, size_t n) {
    volatile uint8_t* p = static_cast<volatile uint8_t*>(ptr);
    for (size_t i = 0u; i < n; ++i) p[i] = 0u;
}

size_t resolve_effective_max_page_bytes() {
    size_t lim = kMongrelKvMaxPageBytes;
    if (mk_resolve_max_page_bytes(&lim) != MK_OK || lim == 0u) return kMongrelKvMaxPageBytes;
    return lim;
}

}  // namespace

void mongrelkv_sha256_init(MongrelKvSha256Ctx& ctx) { mk_sha256_init(&ctx.inner); }

void mongrelkv_sha256_update(MongrelKvSha256Ctx& ctx, const uint8_t* data, size_t len) {
    mk_sha256_update(&ctx.inner, data, len);
}

void mongrelkv_sha256_final(MongrelKvSha256Ctx& ctx, uint8_t out_digest[MK_SHA256_BYTES]) {
    mk_sha256_final(&ctx.inner, out_digest);
}

void mongrelkv_sha256(const uint8_t* data, size_t len, uint8_t out_digest[MK_SHA256_BYTES]) {
    mk_sha256(data, len, out_digest);
}

void mongrelkv_sha256_scalar(const uint8_t* data, size_t len, uint8_t out_digest[MK_SHA256_BYTES]) {
    if (out_digest == nullptr) return;
    uint32_t state[8] = {
        0x6a09e667u, 0xbb67ae85u, 0x3c6ef372u, 0xa54ff53au,
        0x510e527fu, 0x9b05688cu, 0x1f83d9abu, 0x5be0cd19u,
    };
    const uint64_t total_bits = static_cast<uint64_t>(len) * 8u;
    size_t off = 0u;
    if (data != nullptr && len >= 64u) {
        const size_t full_blocks = len / 64u;
        sha256_transform_scalar(state, data, full_blocks);
        off = full_blocks * 64u;
    }
    uint8_t tail[64] = {};
    size_t tail_len = (data != nullptr && off < len) ? (len - off) : 0u;
    if (tail_len > 0u) std::memcpy(tail, data + off, tail_len);
    tail[tail_len++] = 0x80u;
    if (tail_len > 56u) {
        std::memset(tail + tail_len, 0, 64u - tail_len);
        sha256_transform_scalar(state, tail, 1u);
        tail_len = 0u;
    }
    std::memset(tail + tail_len, 0, 56u - tail_len);
    for (unsigned i = 0u; i < 8u; ++i) {
        tail[56u + i] = static_cast<uint8_t>((total_bits >> ((7u - i) * 8u)) & 0xFFu);
    }
    sha256_transform_scalar(state, tail, 1u);
    for (unsigned i = 0u; i < 8u; ++i) {
        out_digest[i * 4u + 0u] = static_cast<uint8_t>((state[i] >> 24u) & 0xFFu);
        out_digest[i * 4u + 1u] = static_cast<uint8_t>((state[i] >> 16u) & 0xFFu);
        out_digest[i * 4u + 2u] = static_cast<uint8_t>((state[i] >> 8u) & 0xFFu);
        out_digest[i * 4u + 3u] = static_cast<uint8_t>(state[i] & 0xFFu);
    }
    secure_zero_bytes(tail, sizeof(tail));
    secure_zero_bytes(state, sizeof(state));
}

bool mongrelkv_has_hw_sha256() {
    static const bool has_hw = detect_hw_sha256();
    return has_hw;
}

uint32_t mongrelkv_crc32_update(uint32_t crc, const uint8_t* data, size_t len) {
    return mk_crc32_update(crc, data, len);
}

uint32_t mongrelkv_crc32(const uint8_t* data, size_t len) {
    return mk_crc32(data, len);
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
    const size_t max_page = resolve_effective_max_page_bytes();
    if (decoded_len == 0u || decoded_len > max_out_bytes || decoded_len > max_page) {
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

bool mongrelkv_materialize_mkkv_f32(StagedMkkvPage& page, std::string& err) {
    const bool is_mla = page.is_mla || page.scope == MK_SCOPE_GENERIC_MLA;
    bool any_needed = false;
    for (const StagedMkkvLayer& lv : page.layers) {
        const size_t need = static_cast<size_t>(page.n_tokens) * page.n_kv_heads * lv.head_dim;
        if (lv.k_f32.size() != need || (!is_mla && lv.v_f32.size() != need)) {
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
    const uint8_t* w = page.raw_wire.data();
    std::vector<mk_mkkv_layer_view_t> views(page.layers.size());
    for (size_t i = 0u; i < page.layers.size(); ++i) {
        StagedMkkvLayer& lv = page.layers[i];
        const size_t need = static_cast<size_t>(page.n_tokens) * page.n_kv_heads * lv.head_dim;
        const bool already = (lv.k_f32.size() == need) && (is_mla || lv.v_f32.size() == need);
        if (already) continue;
        if (!lv.has_wire() || lv.k_data_off > wire_sz || lv.k_data_len > wire_sz - lv.k_data_off ||
            lv.v_data_off > wire_sz || lv.v_data_len > wire_sz - lv.v_data_off ||
            lv.k_scales_off > wire_sz || lv.k_scales_len > wire_sz - lv.k_scales_off ||
            lv.v_scales_off > wire_sz || lv.v_scales_len > wire_sz - lv.v_scales_off) {
            err = "mongrelkv: MKKV layer wire span out of bounds";
            return false;
        }
        lv.k_f32.resize(need);
        if (is_mla) lv.v_f32.clear();
        else lv.v_f32.resize(need);

        mk_mkkv_layer_view_t& v = views[i];
        v.layer_id = lv.layer_id;
        v.head_dim = lv.head_dim;
        v.is_global = static_cast<uint8_t>(lv.is_global ? 1u : 0u);
        v.quant = lv.quant;
        v.k_data = lv.k_data_len ? (w + lv.k_data_off) : nullptr;
        v.k_data_len = lv.k_data_len;
        v.v_data = lv.v_data_len ? (w + lv.v_data_off) : nullptr;
        v.v_data_len = lv.v_data_len;
        v.k_scales_f16 = lv.k_scales_len ? (w + lv.k_scales_off) : nullptr;
        v.k_scales_len = lv.k_scales_len;
        v.v_scales_f16 = lv.v_scales_len ? (w + lv.v_scales_off) : nullptr;
        v.v_scales_len = lv.v_scales_len;
    }

    mk_mkkv_page_t cpage{};
    cpage.version = page.version;
    cpage.scope = page.scope;
    cpage.n_kv_heads = page.n_kv_heads;
    cpage.n_tokens = page.n_tokens;
    cpage.n_layers = static_cast<uint16_t>(page.layers.size());
    cpage.is_mixed_v2 = (page.version == MK_MKKV_VERSION_V2) ? 1u : 0u;
    cpage.layers = views.empty() ? nullptr : views.data();

    return mongrelkv_parallel_for(
        page.layers.size(), 0u,
        [&](size_t idx, std::string& lerr) -> bool {
            StagedMkkvLayer& lv = page.layers[idx];
            if (!views[idx].k_data) return true;
            const size_t need = static_cast<size_t>(page.n_tokens) * page.n_kv_heads * lv.head_dim;
            const mk_status_t st = mk_mkkv_dequantize_layer(
                &cpage, idx, lv.k_f32.data(), is_mla ? nullptr : lv.v_f32.data(), need);
            if (st != MK_OK) {
                lerr = std::string("mongrelkv: MKKV layer dequantize failed (") + mk_status_str(st) + ")";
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
    const bool is_mla = page.is_mla || page.scope == MK_SCOPE_GENERIC_MLA;
    StagedMkkvPage materialized;
    const StagedMkkvPage* src_page = &page;
    bool need_mat = false;
    for (const StagedMkkvLayer& l : page.layers) {
        const size_t need = static_cast<size_t>(page.n_tokens) * page.n_kv_heads * l.head_dim;
        if ((l.k_f32.size() != need || (!is_mla && l.v_f32.size() != need)) && l.has_wire()) {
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
        if (l.k_f32.size() != need || (!is_mla && l.v_f32.size() != need) || (is_mla && !l.v_f32.empty())) {
            err = "mongrelkv: MKKV encode K/V size mismatch";
            return false;
        }
        in.push_back({l.layer_id, l.head_dim, static_cast<uint8_t>(l.is_global ? 1 : 0),
                      version2_mixed ? l.quant : v1_quant, l.k_f32.data(), is_mla ? nullptr : l.v_f32.data()});
    }
    uint8_t* raw = nullptr;
    size_t raw_len = 0u;
    const mk_status_t st =
        version2_mixed
            ? mk_mkkv_encode_v2(src_page->scope, src_page->n_tokens, src_page->n_kv_heads,
                                in.data(), in.size(), strict_bolt_geometry ? 1 : 0, &raw, &raw_len)
            : mk_mkkv_encode_v1(src_page->scope, v1_quant, src_page->n_tokens, src_page->n_kv_heads,
                                in.data(), in.size(), strict_bolt_geometry ? 1 : 0, &raw, &raw_len);
    if (st != MK_OK) {
        mk_free(raw);
        err = std::string("mongrelkv: MKKV encode failed (") + mk_status_str(st) + ")";
        return false;
    }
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
